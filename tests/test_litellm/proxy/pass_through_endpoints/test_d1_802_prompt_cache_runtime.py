"""D1-802 prepared-body claim and transport-binding integration."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import httpx
import pytest
from starlette.requests import Request

from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
    codex_prompt_cache_native as native,
)
from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
    codex_prompt_cache_runtime as runtime,
)
from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
    codex_prompt_cache_transport as transport,
)
from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.provider_call_ledger import (
    ProviderCallLedger,
)
from litellm.proxy.pass_through_endpoints.aawm_codex_prompt_cache import (
    BaselineClaim,
    ClaimState,
    ComparisonUnavailableReason,
    ConfigResolutionState,
    PromptCacheConfigResolution,
    PromptCacheKeyConfig,
    build_comparison,
    build_snapshot,
    parse_promotion_ticket,
)

_CONFIG = PromptCacheKeyConfig(
    key=bytes(range(32)),
    key_id="d1-runtime-test-key",
    environment="litellm-alpha",
    namespace="d1-802-test",
)
_READY = PromptCacheConfigResolution(
    state=ConfigResolutionState.READY,
    config=_CONFIG,
)


@dataclass
class _Coordinator:
    baseline: Any = None
    predecessor_call_id: str | None = None
    predecessor_ordinal: int | None = None
    claim_count: int = 0
    gap_count: int = 0
    snapshot: Any = None

    async def claim(self, scope: Any, snapshot: Any, **kwargs: Any) -> BaselineClaim:
        self.claim_count += 1
        self.snapshot = snapshot
        return BaselineClaim(
            state=ClaimState.CLAIMED,
            baseline=self.baseline,
            predecessor_litellm_call_id=self.predecessor_call_id,
            predecessor_ordinal=self.predecessor_ordinal,
            comparison=build_comparison(self.baseline, snapshot),
        )

    async def record_unavailable_gap(self, *args: Any, **kwargs: Any) -> bool:
        self.gap_count += 1
        return True


def _request() -> Request:
    return Request({"type": "http", "method": "POST", "path": "/v1/responses"})


def _prepared(body: dict[str, Any]) -> httpx.Request:
    return httpx.Request(
        "POST",
        "https://chatgpt.com/backend-api/codex/responses",
        json=body,
    )


def _body(*, appended: bool = False) -> dict[str, Any]:
    items = [
        {
            "type": "message",
            "role": "user",
            "content": "sensitive prompt must never be retained",
        }
    ]
    if appended:
        items.append(
            {
                "type": "function_call_output",
                "call_id": "call-sensitive",
                "output": "sensitive tool result",
            }
        )
    return {"model": "gpt-6.2-sol", "input": items, "stream": True}


@pytest.mark.asyncio
async def test_disabled_producer_does_not_claim_or_touch_the_prepared_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator = _Coordinator()
    monkeypatch.setattr(
        runtime,
        "load_prompt_cache_config",
        lambda: PromptCacheConfigResolution(state=ConfigResolutionState.DISABLED),
    )
    monkeypatch.setattr(runtime, "get_runtime_coordinator", lambda: coordinator)
    prepared = _prepared(_body())
    original = prepared.content

    claim = await runtime.prepare_prompt_cache_attempt(
        prepared_request=prepared,
        litellm_call_id="call-current",
        ordinal=1,
        logical_request_id="call-current",
        tenant_scope="team:alpha",
        principal_scope="hash:principal",
        canonical_session_id="session-1",
    )

    assert claim is None
    assert coordinator.claim_count == 0
    assert prepared.content == original


@pytest.mark.asyncio
async def test_missing_baseline_issues_only_a_safe_bound_promotion_ticket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator = _Coordinator()
    monkeypatch.setattr(runtime, "load_prompt_cache_config", lambda: _READY)
    monkeypatch.setattr(runtime, "get_runtime_coordinator", lambda: coordinator)
    prepared = _prepared(_body())
    original = prepared.content

    claim = await runtime.prepare_prompt_cache_attempt(
        prepared_request=prepared,
        litellm_call_id="call-current",
        ordinal=2,
        logical_request_id="call-logical",
        tenant_scope="team:alpha",
        principal_scope="hash:principal",
        canonical_session_id="session-1",
    )

    assert claim is not None
    assert claim.comparison["availability"] == "missing"
    assert claim.comparison["unavailable_reason"] == "no_baseline"
    assert claim.predecessor is None
    assert claim.promotion_ticket is not None
    binding = parse_promotion_ticket(
        claim.promotion_ticket,
        key_config=_CONFIG,
    )
    assert (binding.litellm_call_id, binding.ordinal) == ("call-current", 2)
    assert coordinator.claim_count == 1
    assert prepared.content == original
    retained = json.dumps(
        {
            "comparison": claim.comparison,
            "ticket": claim.promotion_ticket,
        }
    )
    assert "sensitive prompt" not in retained
    assert "hash:principal" not in retained


@pytest.mark.asyncio
async def test_append_only_claim_freezes_predecessor_and_reaches_sealed_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prior = build_snapshot(
        _body(),
        scope=runtime.SessionScope(
            environment=_CONFIG.environment,
            tenant="team:alpha",
            principal="hash:principal",
            session_id="session-1",
        ),
        key_config=_CONFIG,
        captured_at_epoch=1_800_000_000.0,
    ).snapshot
    assert prior is not None
    coordinator = _Coordinator(
        baseline=prior,
        predecessor_call_id="call-prior",
        predecessor_ordinal=1,
    )
    monkeypatch.setattr(runtime, "load_prompt_cache_config", lambda: _READY)
    monkeypatch.setattr(runtime, "get_runtime_coordinator", lambda: coordinator)
    request = _request()
    transport.ensure_logical_prompt_cache_context(
        request,
        litellm_call_id="call-current",
        canonical_session_id="session-1",
    )
    ledger = ProviderCallLedger(provider="openai", max_logical_provider_calls=2)
    reservation = ledger.reserve(
        target="https://chatgpt.com/backend-api/codex/responses",
        reason="passthrough_provider_request",
        candidate_context={
            "provider": "openai",
            "model": "gpt-6.2-sol",
            "route_family": "codex_responses",
            "account_hash": "account-hash",
            "lane_key": "lane-key",
        },
        prior_response_closed=True,
    )
    transport.freeze_prompt_cache_attempt(
        request,
        reservation=reservation,
        litellm_call_id="call-current",
        prepared_model="gpt-6.2-sol",
        account_label="primary",
        account_hash="account-hash",
    )
    prepared = _prepared(_body(appended=True))

    claim = await runtime.prepare_prompt_cache_attempt(
        prepared_request=prepared,
        litellm_call_id="call-current",
        ordinal=reservation.ordinal,
        logical_request_id="call-current",
        tenant_scope="team:alpha",
        principal_scope="hash:principal",
        canonical_session_id="session-1",
    )
    assert claim is not None
    transport.bind_prompt_cache_preparation(
        request,
        reservation=reservation,
        comparison=claim.comparison,
        promotion_ticket=claim.promotion_ticket,
        predecessor=claim.predecessor,
    )
    transport.observe_prompt_cache_final_send(
        request,
        reservation=reservation,
        prepared_request=prepared,
    )
    entry = native.seal_prompt_cache_attempt(
        request=request,
        ordinal=reservation.ordinal,
        terminal_outcome="completed",
        projection=native.project_native_response(
            decoded_payload={
                "id": "resp-1",
                "usage": {
                    "input_tokens": 200_000,
                    "input_tokens_details": {"cached_tokens": 150_000},
                },
            },
            observed_at_utc="2026-12-06T12:00:02Z",
        ),
    )

    assert entry is not None
    assert entry["comparison"]["relation"] == "appended"
    assert entry["comparison"]["append_only"] is True
    assert entry["comparison"]["matched_prior_item_count"] == 1
    assert entry["is_follow_up"] is True
    assert entry["promotion_ticket"] == claim.promotion_ticket
    context = transport.get_logical_prompt_cache_context(request)
    assert context is not None
    assert context.to_namespace_mapping()["predecessor"] == {
        "litellm_call_id": "call-prior",
        "ordinal": 1,
    }
    serialized = json.dumps(entry)
    assert "sensitive prompt" not in serialized
    assert "sensitive tool result" not in serialized
    assert "lane-key" not in serialized


@pytest.mark.asyncio
async def test_unbuildable_body_records_a_shared_gap_without_a_claim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator = _Coordinator()
    monkeypatch.setattr(runtime, "load_prompt_cache_config", lambda: _READY)
    monkeypatch.setattr(runtime, "get_runtime_coordinator", lambda: coordinator)

    claim = await runtime.prepare_prompt_cache_attempt(
        prepared_request=httpx.Request(
            "POST",
            "https://chatgpt.com/backend-api/codex/responses",
            content=b"not-json",
        ),
        litellm_call_id="call-current",
        ordinal=1,
        logical_request_id="call-current",
        tenant_scope="team:alpha",
        principal_scope="hash:principal",
        canonical_session_id="session-1",
    )

    assert claim is not None
    assert claim.comparison["unavailable_reason"] == (ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE.value)
    assert coordinator.claim_count == 0
    assert coordinator.gap_count == 1
