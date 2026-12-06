"""Coordinator-facing protocol and result types for the shared Redis owner.

Nothing in this module performs I/O. The Redis workset implements
:class:`PromptCacheBaselineCoordinator`; transport, postcommit, and query
owners consume only the types defined here, so the Lua/admission/CAS/expiry
implementation can evolve without changing their contracts.
"""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

from .config import PromptCacheKeyConfig
from .types import (
    ComparisonUnavailableReason,
    PromptComparison,
    PromptSnapshot,
    SessionScope,
)


class ClaimState(str, Enum):
    """Outcome of claiming the logical owner/candidate slot for a session."""

    CLAIMED = "claimed"
    FENCED = "fenced"
    AMBIGUOUS = "ambiguous"
    UNAVAILABLE = "unavailable"


class PromotionState(str, Enum):
    """Outcome of submitting a postcommit promotion receipt."""

    PROMOTED = "promoted"
    SKIPPED = "skipped"
    CONFLICT = "conflict"
    EXPIRED = "expired"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class BaselineClaim:
    """Result of admitting one logical request into the shared store."""

    state: ClaimState
    baseline: PromptSnapshot | None = None
    baseline_generation: str | None = None
    predecessor_litellm_call_id: str | None = None
    predecessor_ordinal: int | None = None
    comparison: PromptComparison | None = None
    unavailable_reason: ComparisonUnavailableReason | None = None


@dataclass(frozen=True)
class BaselineContinuity:
    """Frozen cross-request continuity facts carried by the logical context."""

    predecessor_reference: str | None
    baseline_generation: str | None
    key_epoch: str | None
    comparison: PromptComparison


@dataclass(frozen=True)
class PromotionResult:
    """Outcome of one promotion attempt; never raises into transport."""

    state: PromotionState
    unavailable_reason: ComparisonUnavailableReason | None = None


class PromptCacheBaselineCoordinator(Protocol):
    """Shared-Redis coordinator contract implemented by the Redis owner."""

    async def claim(
        self,
        scope: SessionScope,
        snapshot: PromptSnapshot,
        *,
        litellm_call_id: str,
        ordinal: int,
        logical_request_id: str | None = None,
    ) -> BaselineClaim:
        """Atomically reserve the candidate slot and return the live baseline."""
        ...

    async def promote(
        self,
        ticket: str,
        *,
        key_config: PromptCacheKeyConfig,
    ) -> PromotionResult:
        """Apply one postcommit promotion against the live owner/candidate."""
        ...


def build_redis_key_prefix(key_config: PromptCacheKeyConfig, scope: SessionScope) -> str:
    """Build the pure D1 key prefix for one session scope.

    The prefix ends with a keyed scope digest, so Lua and Redis keys never
    carry raw scope identity and cross-environment/namespace comparison is
    impossible even with a shared key ID.
    """
    digest = hmac.new(
        key_config.key,
        b"litellm/aawm/codex-prompt-cache/v1/redis-scope" + _canonical_scope(scope),
        hashlib.sha256,
    ).hexdigest()
    return f"aawm:codex-prompt-cache:{key_config.namespace}:{key_config.environment}:" + digest


def _canonical_scope(scope: SessionScope) -> bytes:
    """Injectively length-frame all scope components for Redis keying."""
    framed: list[bytes] = []
    for value in (scope.environment, scope.tenant, scope.principal, scope.session_id):
        encoded = value.encode("utf-8")
        framed.append(len(encoded).to_bytes(4, "big") + encoded)
    return b"".join(framed)
