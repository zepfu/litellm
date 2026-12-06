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
from typing import Optional, Protocol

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
    baseline: Optional[PromptSnapshot] = None
    baseline_generation: Optional[str] = None
    predecessor_litellm_call_id: Optional[str] = None
    predecessor_ordinal: Optional[int] = None
    comparison: Optional[PromptComparison] = None
    unavailable_reason: Optional[ComparisonUnavailableReason] = None


@dataclass(frozen=True)
class BaselineContinuity:
    """Frozen cross-request continuity facts carried by the logical context."""

    predecessor_reference: Optional[str]
    baseline_generation: Optional[str]
    key_epoch: Optional[str]
    comparison: PromptComparison


@dataclass(frozen=True)
class PromotionResult:
    """Outcome of one promotion attempt; never raises into transport."""

    state: PromotionState
    unavailable_reason: Optional[ComparisonUnavailableReason] = None


class PromptCacheBaselineCoordinator(Protocol):
    """Shared-Redis coordinator contract implemented by the Redis owner."""

    async def claim(
        self,
        scope: SessionScope,
        snapshot: PromptSnapshot,
        *,
        litellm_call_id: str,
        ordinal: int,
        logical_request_id: Optional[str] = None,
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


def build_redis_key_prefix(
    key_config: PromptCacheKeyConfig, scope: SessionScope
) -> str:
    """Build the pure D1 key prefix for one session scope.

    The prefix ends with a keyed scope digest, so Lua and Redis keys never
    carry raw scope identity and cross-environment/namespace comparison is
    impossible even with a shared key ID.
    """
    digest = hmac.new(
        key_config.key,
        b"litellm/aawm/codex-prompt-cache/v1/redis-scope"
        + b"\x00"
        + _canonical_scope(scope).encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return (
        f"aawm:codex-prompt-cache:{key_config.namespace}:{key_config.environment}:"
        + digest
    )


def _canonical_scope(scope: SessionScope) -> str:
    return (
        f"{scope.environment}\x00{scope.tenant}\x00{scope.principal}\x00{scope.session_id}"
    )
