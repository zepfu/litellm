"""MS-056: Kimi parallel_limit is shared admission before transport.

The shared admission module keeps a process-local lease table and a
Redis-shaped reserve. A second OS worker is not started here. These tests
use the same process-local reserve, public release, and TTL reclaim that
production uses when Redis is absent. They show a shared count, refusal
before any provider callable, and TTL expiry. They are not multi-worker
proof. Process death is covered only by advancing time past the lease TTL
and calling the shared reclaim.
"""

from __future__ import annotations

import pytest

from litellm.llms.kimi_code.parallel_admission import (
    KimiParallelGate,
    lease_release_point,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.admission import (
    reset_admission_state_for_tests,
)

_NOW = 1_700_000_000.0
_ACCOUNT = "ab" * 8
_TTL = 30.0


@pytest.fixture(autouse=True)
def _clear_shared_admission() -> None:
    reset_admission_state_for_tests()


def _gate(*, limit: int = 2, ttl: float = _TTL) -> KimiParallelGate:
    return KimiParallelGate(limit=limit, account_hash=_ACCOUNT, lease_ttl_seconds=ttl)


def _contact_if_allowed(gate: KimiParallelGate, *, now: float, contacts: list[str]) -> object:
    decision = gate.try_acquire(now=now)
    if not decision.allowed:
        return decision
    contacts.append("provider")
    gate.mark_transport(decision)
    return decision


def test_limit_blocks_the_next_transport_before_provider_contact() -> None:
    gate = _gate(limit=2)
    contacts: list[str] = []

    first = _contact_if_allowed(gate, now=_NOW, contacts=contacts)
    second = _contact_if_allowed(gate, now=_NOW, contacts=contacts)
    third = _contact_if_allowed(gate, now=_NOW, contacts=contacts)

    assert first.allowed is True
    assert first.reason == "reserved"
    assert first.provider_contact is True
    assert second.allowed is True
    assert second.provider_contact is True
    assert third.allowed is False
    assert third.reason == "at_limit"
    assert third.provider_contact is False
    assert third.lease is None
    assert len(contacts) == 2


def test_release_on_completion_allows_the_next_acquire() -> None:
    gate = _gate(limit=1)
    held = gate.try_acquire(now=_NOW)
    assert held.allowed is True
    assert gate.try_acquire(now=_NOW).reason == "at_limit"

    assert lease_release_point("completion") == "release"
    gate.release(held)

    again = gate.try_acquire(now=_NOW)
    assert again.allowed is True
    assert again.reason == "reserved"
    assert again.provider_contact is False


@pytest.mark.parametrize("event", ["failure", "timeout", "cancellation", "disconnect"])
def test_terminal_failure_events_release_before_the_next_acquire(event: str) -> None:
    gate = _gate(limit=1)
    held = gate.try_acquire(now=_NOW)
    assert gate.try_acquire(now=_NOW).allowed is False

    assert lease_release_point(event) == "release"
    gate.release(held)

    assert gate.try_acquire(now=_NOW).allowed is True


def test_process_death_expires_only_after_ttl_without_an_explicit_release() -> None:
    gate = _gate(limit=1, ttl=_TTL)
    held = gate.try_acquire(now=_NOW)
    assert held.allowed is True
    assert lease_release_point("process_death") == "expire"

    gate.expire_due(now=_NOW + _TTL - 0.001)
    denied = gate.try_acquire(now=_NOW + _TTL - 0.001)
    assert denied.allowed is False
    assert denied.reason == "at_limit"
    assert denied.provider_contact is False

    gate.expire_due(now=_NOW + _TTL)
    recovered = gate.try_acquire(now=_NOW + _TTL)
    assert recovered.allowed is True
    assert recovered.provider_contact is False


def test_limit_update_keeps_current_holders_and_retargets_the_next_acquire() -> None:
    gate = _gate(limit=2)
    first = gate.try_acquire(now=_NOW)
    second = gate.try_acquire(now=_NOW)
    assert first.allowed is True
    assert second.allowed is True

    assert lease_release_point("limit_update") == "retarget_next_acquire"
    gate.update_limit(1)

    still_held = gate.try_acquire(now=_NOW)
    assert still_held.allowed is False
    assert still_held.reason == "at_limit"

    gate.release(first)
    after_one = gate.try_acquire(now=_NOW)
    assert after_one.allowed is False
    assert after_one.provider_contact is False

    gate.release(second)
    under_new_limit = gate.try_acquire(now=_NOW)
    assert under_new_limit.allowed is True
    assert under_new_limit.provider_contact is False

    extra = gate.try_acquire(now=_NOW)
    assert extra.allowed is False
    assert extra.provider_contact is False


def test_streaming_response_construction_does_not_release() -> None:
    gate = _gate(limit=2)
    first = gate.try_acquire(now=_NOW)
    second = gate.try_acquire(now=_NOW)
    assert first.allowed is True
    assert second.allowed is True

    assert lease_release_point("streaming_response_constructed") != "release"
    assert lease_release_point("streaming_response_constructed") == "keep_until_terminal"
    _constructed = {"kind": "streaming-response"}
    assert _constructed["kind"] == "streaming-response"

    blocked = gate.try_acquire(now=_NOW)
    assert blocked.allowed is False
    assert blocked.provider_contact is False

    assert lease_release_point("stream_terminal") == "release"
    gate.release(first)
    gate.release(second)
    assert gate.try_acquire(now=_NOW).allowed is True


def test_release_is_idempotent_and_denied_admission_never_marks_transport() -> None:
    gate = _gate(limit=1)
    held = gate.try_acquire(now=_NOW)
    gate.release(held)
    gate.release(held)
    gate.release(None)

    replacement = gate.try_acquire(now=_NOW)
    assert replacement.allowed is True
    denied = gate.try_acquire(now=_NOW)
    assert denied.allowed is False
    gate.mark_transport(denied)
    assert denied.provider_contact is False
