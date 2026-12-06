"""Runtime bridge from the exact prepared request to D1-802 shared state.

The bridge performs one bounded diagnostic Redis claim before transport
invocation. It retains no request body or fingerprint vector on request state;
only the safe comparison, exact predecessor locator, and opaque signed
promotion ticket are returned to the transport owner.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from litellm.proxy.pass_through_endpoints.aawm_codex_prompt_cache import (
    ClaimState,
    ComparisonUnavailableReason,
    ConfigResolutionState,
    PromotionTicketBinding,
    SessionScope,
    TicketError,
    build_comparison,
    build_snapshot,
    issue_promotion_ticket,
    load_prompt_cache_config,
)
from litellm.proxy.pass_through_endpoints.aawm_codex_prompt_cache.redis_coordinator import (
    get_runtime_coordinator,
)

from .codex_prompt_cache_transport import PromptCacheAttemptLocator


@dataclass(frozen=True)
class PreparedPromptCacheClaim:
    """Safe claim result bound to one physical attempt."""

    comparison: Mapping[str, Any]
    promotion_ticket: str | None = None
    predecessor: PromptCacheAttemptLocator | None = None


def _cold(reason: ComparisonUnavailableReason) -> PreparedPromptCacheClaim:
    return PreparedPromptCacheClaim(
        comparison=build_comparison(
            None,
            None,
            prior_unavailable_reason=reason,
        ).to_safe_dict()
    )


def prompt_cache_producer_enabled() -> bool:
    """An explicitly enabled producer can report an unavailable key."""
    return load_prompt_cache_config().state is not ConfigResolutionState.DISABLED


def _scope_part(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    candidate = value.strip()
    if not candidate or len(candidate) > 512:
        return None
    if any(ord(char) < 0x20 or ord(char) == 0x7F for char in candidate):
        return None
    return candidate


def _prepared_json_body(prepared_request: Any) -> tuple[Mapping[str, Any] | None, bytes | None]:
    try:
        content = getattr(prepared_request, "content", None)
        if isinstance(content, bytes):
            raw_bytes = content
        elif isinstance(content, str):
            raw_bytes = content.encode("utf-8")
        else:
            return None, None
        decoded = json.loads(raw_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None, None
    return (decoded if isinstance(decoded, Mapping) else None), raw_bytes


async def prepare_prompt_cache_attempt(
    *,
    prepared_request: Any,
    litellm_call_id: str,
    ordinal: int,
    logical_request_id: str,
    tenant_scope: str | None,
    principal_scope: str | None,
    canonical_session_id: str | None,
) -> PreparedPromptCacheClaim | None:
    """Claim/compare the exact final body without affecting provider calls.

    ``None`` means the producer is explicitly disabled. Every enabled failure
    becomes a closed comparison state and never raises into transport.
    Cancellation is preserved so client disconnect/deadline behavior remains
    authoritative.
    """

    try:
        resolution = load_prompt_cache_config()
        if resolution.state is ConfigResolutionState.DISABLED:
            return None
        if resolution.config is None:
            return _cold(ComparisonUnavailableReason.KEY_UNAVAILABLE)

        tenant = _scope_part(tenant_scope)
        principal = _scope_part(principal_scope)
        session_id = _scope_part(canonical_session_id)
        if principal is None:
            return _cold(ComparisonUnavailableReason.AUTH_SCOPE_UNAVAILABLE)
        if tenant is None or session_id is None:
            return _cold(ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE)

        scope = SessionScope(
            environment=resolution.config.environment,
            tenant=tenant,
            principal=principal,
            session_id=session_id,
        )
        captured_at_epoch = time.time()
        body, prepared_body_bytes = _prepared_json_body(prepared_request)
        built = build_snapshot(
            body if body is not None else {},
            scope=scope,
            key_config=resolution.config,
            captured_at_epoch=captured_at_epoch,
            prepared_body_bytes=prepared_body_bytes,
        )
        if built.snapshot is None:
            await get_runtime_coordinator().record_unavailable_gap(
                scope,
                key_config=resolution.config,
                observed_at_epoch=captured_at_epoch,
            )
            return _cold(built.unavailable_reason or ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE)

        claim = await get_runtime_coordinator().claim(
            scope,
            built.snapshot,
            litellm_call_id=litellm_call_id,
            ordinal=ordinal,
            logical_request_id=logical_request_id,
        )
        comparison = claim.comparison or build_comparison(
            None,
            None,
            prior_unavailable_reason=(claim.unavailable_reason or ComparisonUnavailableReason.STORE_UNAVAILABLE),
        )
        predecessor = None
        if (
            isinstance(claim.predecessor_litellm_call_id, str)
            and isinstance(claim.predecessor_ordinal, int)
            and not isinstance(claim.predecessor_ordinal, bool)
        ):
            predecessor = PromptCacheAttemptLocator(
                history_litellm_call_id=claim.predecessor_litellm_call_id,
                ordinal=claim.predecessor_ordinal,
            )
        if claim.state is not ClaimState.CLAIMED:
            return PreparedPromptCacheClaim(
                comparison=comparison.to_safe_dict(),
                predecessor=predecessor,
            )

        generation = str(int(built.snapshot.captured_at_epoch * 1000))
        try:
            ticket = issue_promotion_ticket(
                PromotionTicketBinding(
                    litellm_call_id=litellm_call_id,
                    ordinal=ordinal,
                    generation=generation,
                    key_id=resolution.config.key_id,
                ),
                key_config=resolution.config,
            )
        except TicketError:
            await get_runtime_coordinator().record_unavailable_gap(
                scope,
                key_config=resolution.config,
                observed_at_epoch=captured_at_epoch,
            )
            ticket = None
        return PreparedPromptCacheClaim(
            comparison=comparison.to_safe_dict(),
            promotion_ticket=ticket,
            predecessor=predecessor,
        )
    except asyncio.CancelledError:
        raise
    except Exception:  # noqa: BLE001 - diagnostics never fail the provider send
        return _cold(ComparisonUnavailableReason.STORE_UNAVAILABLE)


__all__ = ["PreparedPromptCacheClaim", "prepare_prompt_cache_attempt", "prompt_cache_producer_enabled"]
