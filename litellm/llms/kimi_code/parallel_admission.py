"""Kimi parallel_limit as an account-scoped concurrency lease.

Observed parallel_limit is enforced by the shared provider-lane admission
table before any provider transport. This module does not keep its own
counter. When Redis is absent, production uses the same process-local
reserve, release, and TTL reclaim that these calls reach.
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass
from typing import Optional

from litellm.llms.kimi_code.quota_identity import (
    KIMI_CODE_QUOTA_PROVIDER,
    identity_key,
    kimi_quota_identity,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing import admission

_RELEASE_EVENTS = frozenset(
    {
        "completion",
        "failure",
        "timeout",
        "cancellation",
        "disconnect",
        "stream_terminal",
    }
)
_TOKEN_CEILING = 2**31


@dataclass(frozen=True)
class ParallelAdmission:
    allowed: bool
    reason: str
    lease: object | None
    provider_contact: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "provider_contact", bool(self.provider_contact))


def lease_release_point(event: str) -> str:
    """When a held concurrency lease may drop.

    Constructing a streaming response is not a release. Process death has no
    explicit release; the shared TTL reclaim drops the lease. A limit update
    retargets the next acquire and does not steal in-flight holders.
    """

    if event in _RELEASE_EVENTS:
        return "release"
    if event == "process_death":
        return "expire"
    if event == "streaming_response_constructed":
        return "keep_until_terminal"
    if event == "limit_update":
        return "retarget_next_acquire"
    raise ValueError(f"unknown kimi parallel lease event: {event}")


class KimiParallelGate:
    """Hold one shared concurrency lease per admitted Kimi transport."""

    def __init__(
        self,
        *,
        limit: int,
        account_hash: str,
        lease_ttl_seconds: float = 30.0,
    ) -> None:
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("kimi parallel_limit must be a positive int")
        if not isinstance(account_hash, str) or not account_hash.strip():
            raise ValueError("kimi account hash is empty")
        if lease_ttl_seconds <= 0:
            raise ValueError("kimi parallel lease ttl must be positive")
        self.limit = limit
        self.account_hash = account_hash.strip()
        self.lease_ttl_seconds = float(lease_ttl_seconds)

    def try_acquire(self, *, now: float, model: str = "k3") -> ParallelAdmission:
        """Reserve one unit on the concurrency identity before transport."""

        identity = kimi_quota_identity(
            model=model,
            account_hash=self.account_hash,
            dimension="concurrency",
        )
        if identity.provider != KIMI_CODE_QUOTA_PROVIDER:
            raise ValueError("kimi parallel admission provider must be kimi_code")
        lane_fingerprint = identity_key(identity)
        decision = admission._local_reserve(
            lane_fingerprint=lane_fingerprint,
            units=1,
            max_in_flight=self.limit,
            reservation_token=uuid.uuid4().hex,
            lease_ttl_seconds=self.lease_ttl_seconds,
            provider=KIMI_CODE_QUOTA_PROVIDER,
            account_hash=self.account_hash,
            input_tokens=0,
            output_tokens=0,
            unified_tokens=0,
            weighted_units=1,
            capacity_class="standard",
            large_context=False,
            reserved_interactive=False,
            max_input_tokens=_TOKEN_CEILING,
            max_output_tokens=_TOKEN_CEILING,
            max_unified_tokens=_TOKEN_CEILING,
            max_large_context_in_flight=_TOKEN_CEILING,
            reserved_interactive_capacity=0,
            now_epoch=now,
        )
        if not decision.allowed:
            return ParallelAdmission(
                allowed=False,
                reason="at_limit",
                lease=None,
                provider_contact=False,
            )
        return ParallelAdmission(
            allowed=True,
            reason="reserved",
            lease=decision.lease,
            provider_contact=False,
        )

    def mark_transport(self, admission_result: ParallelAdmission) -> None:
        """Set provider_contact only when this reservation was allowed."""

        if not admission_result.allowed:
            return
        object.__setattr__(admission_result, "provider_contact", True)

    def release(self, admission_result: Optional[ParallelAdmission]) -> None:
        """Release through the shared public path. Idempotent."""

        if admission_result is None or not admission_result.allowed:
            return
        lease = admission_result.lease
        if lease is None:
            return
        asyncio.run(admission.release_provider_lane_admission(lease))

    def expire_due(self, *, now: float) -> None:
        """Reclaim leases whose TTL has passed. A dead process does not release."""

        admission._reclaim_expired_local_leases(now_epoch=now)

    def update_limit(self, new_limit: int) -> None:
        """Next acquire uses the new max. Current holders stay until release or expiry."""

        if not isinstance(new_limit, int) or isinstance(new_limit, bool) or new_limit < 1:
            raise ValueError("kimi parallel_limit must be a positive int")
        self.limit = new_limit


def run_transport_if_admitted(gate: KimiParallelGate, *, now: float, transport) -> str:
    """Call transport only after a reservation. Does not release the lease."""

    decision = gate.try_acquire(now=now)
    if not decision.allowed:
        return "blocked"
    gate.mark_transport(decision)
    transport()
    return "admitted"
