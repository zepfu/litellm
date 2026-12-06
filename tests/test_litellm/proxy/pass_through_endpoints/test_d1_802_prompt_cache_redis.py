"""D1-802 Redis coordinator: absolute expiry and replay-no-refresh contract.

No Lua runtime is available in the worktree venv (no fakeredis/lupa), so the
fake below emulates the reserve/promote scripts from the exact ``KEYS`` and
``ARGV`` the coordinator passes. The contract under test is that the
coordinator always derives ``PXAT`` from the *original* capture time and
never re-``SET``s on a duplicate or replayed promotion.
"""

from __future__ import annotations

import dataclasses
import json
from typing import Any

import pytest

from litellm.proxy.pass_through_endpoints.aawm_codex_prompt_cache import (
    ComparisonUnavailableReason,
    ConfigResolutionState,
    PromptCacheConfigResolution,
    PromptCacheKeyConfig,
    SessionScope,
    build_redis_key_prefix,
    build_snapshot,
    issue_promotion_ticket,
)
from litellm.proxy.pass_through_endpoints.aawm_codex_prompt_cache.coordinator import (
    ClaimState,
    PromotionState,
)
from litellm.proxy.pass_through_endpoints.aawm_codex_prompt_cache.redis_coordinator import (
    _FENCE_LUA,
    _OWNER_DIGEST_LUA,
    _PROMOTE_LUA,
    _RESERVE_LUA,
    LIFETIME_MS,
    RedisPromptCacheCoordinator,
    build_owner_key,
    build_slot_tag,
)
from litellm.proxy.pass_through_endpoints.aawm_codex_prompt_cache.tickets import (
    PromotionTicketBinding,
)

_KEY = bytes(range(32))
_CONFIG = PromptCacheKeyConfig(
    key=_KEY,
    key_id="d1-redis-test-key",
    environment="alpha",
    namespace="d1-802",
)
_SCOPE = SessionScope(
    environment="alpha",
    tenant="tenant-a",
    principal="principal-1",
    session_id="session-1",
)
_READY = PromptCacheConfigResolution(state=ConfigResolutionState.READY, config=_CONFIG)
_CAPTURE = 1_800_000_000.0
_EXPIRES = int(_CAPTURE * 1000) + LIFETIME_MS


def _snapshot(at: float = _CAPTURE, scope: SessionScope = _SCOPE):
    result = build_snapshot(
        {
            "model": "gpt-6.2-sol",
            "input": [{"type": "message", "role": "user", "content": "hello"}],
        },
        scope=scope,
        key_config=_CONFIG,
        captured_at_epoch=at,
    )
    assert result.snapshot is not None, result.unavailable_reason
    return result.snapshot


def _scope_digest(scope: SessionScope = _SCOPE) -> str:
    return build_redis_key_prefix(_CONFIG, scope).rpartition(":")[2]


class _AttrDict(dict):
    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


class _FakeRedis:
    """Minimal async emulation of the coordinator's Lua contracts.

    Each handler applies the script's documented contract against the exact
    ``KEYS``/``ARGV`` the coordinator passes and records every write, so a
    test can assert the absolute ``PXAT`` and the absence of refresh writes.
    """

    def __init__(self, *, now_ms: int) -> None:
        self.now_ms = now_ms
        self.strings: dict[str, tuple[str, int]] = {}
        self.cap: dict[str, int] = {}
        self.set_calls: list[tuple[str, int]] = []

    async def eval(self, script: str, numkeys: int, *args: Any) -> str:
        keys = [str(k) for k in args[:numkeys]]
        argv = list(args[numkeys:])
        if script == _RESERVE_LUA:
            return self._reserve(keys, argv)
        if script == _PROMOTE_LUA:
            return self._promote(keys, argv)
        if script == _FENCE_LUA:
            _cap_key, fence_key, base_key, cand_key = keys
            capacity = int(argv[0])
            scope_digest = str(argv[1])
            expires_ms = int(argv[2]) + int(argv[3])
            if expires_ms <= self.now_ms:
                return json.dumps({"state": "expired"})
            self.cap = {d: e for d, e in self.cap.items() if e > self.now_ms}
            if scope_digest not in self.cap and len(self.cap) >= capacity:
                return json.dumps({"state": "capacity"})
            live_expiries = [expires_ms]
            for key in (base_key, cand_key):
                entry = self.strings.get(key)
                if entry is not None and self._live(key) is not None:
                    live_expiries.append(entry[1])
            self.cap[scope_digest] = max(
                self.cap.get(scope_digest, 0),
                *live_expiries,
            )
            self._write(fence_key, "1", expires_ms)
            return json.dumps({"state": "fenced"})
        if script == _OWNER_DIGEST_LUA:
            owner_raw = self._live(keys[0])
            if owner_raw is None:
                return json.dumps({"digest": None})
            return json.dumps({"digest": json.loads(owner_raw)["digest"]})
        raise AssertionError("unexpected script")

    def _live(self, key: str) -> str | None:
        entry = self.strings.get(key)
        if entry is None:
            return None
        if entry[1] <= self.now_ms:
            del self.strings[key]
            return None
        return entry[0]

    def _write(self, key: str, value: str, expires_ms: int) -> None:
        self.strings[key] = (value, expires_ms)
        self.set_calls.append((key, expires_ms))

    def _reserve(self, keys: list[str], argv: list[Any]) -> str:
        _cap_key, base_key, cand_key, owner_key, fence_key = keys
        capacity = int(argv[0])
        candidate_json = argv[1]
        call_id, ordinal, key_epoch, encoding_version = argv[2], argv[3], argv[4], argv[5]
        capture_ms = int(argv[6])
        lifetime_ms = int(argv[7])
        scope_digest = str(argv[8])
        candidate_generation = str(argv[9])
        logical_request_id = str(argv[10])
        expires_ms = capture_ms + lifetime_ms
        if expires_ms <= self.now_ms:
            return json.dumps({"state": "rejected", "reason": "snapshot_expired"})
        if self._live(fence_key) is not None:
            return json.dumps({"state": "fenced", "reason": "predecessor_fenced"})
        base_raw = self._live(base_key)
        base_generation = None
        if base_raw is not None:
            base = json.loads(base_raw)
            if not isinstance(base.get("g"), str):
                return json.dumps({"state": "rejected", "reason": "baseline_unreadable"})
            base_generation = base["g"]
        existing_candidate = self._live(cand_key)
        if existing_candidate is not None:
            try:
                existing_logical = json.loads(existing_candidate).get("logical")
            except (AttributeError, json.JSONDecodeError, TypeError):
                existing_logical = None
            if existing_logical != logical_request_id:
                return json.dumps({"state": "ambiguous", "reason": "overlapping_candidates"})
        self.cap = {d: e for d, e in self.cap.items() if e > self.now_ms}
        if scope_digest not in self.cap:
            self.cap[scope_digest] = expires_ms
            if len(self.cap) > capacity:
                del self.cap[scope_digest]
                return json.dumps({"state": "capacity", "reason": "capacity_exhausted"})
        else:
            self.cap[scope_digest] = max(self.cap[scope_digest], expires_ms)
        self._write(cand_key, candidate_json, expires_ms)
        self._write(
            owner_key,
            json.dumps(
                {
                    "digest": scope_digest,
                    "call_id": call_id,
                    "ordinal": ordinal,
                    "key_epoch": key_epoch,
                    "encoding_version": encoding_version,
                    "capture_ms": str(capture_ms),
                    "base_generation": base_generation,
                    "candidate_generation": candidate_generation,
                    "logical_request_id": logical_request_id,
                }
            ),
            expires_ms,
        )
        return json.dumps({"state": "reserved", "baseline": base_raw})

    def _promote(self, keys: list[str], argv: list[Any]) -> str:
        owner_key, base_key, cand_key, fence_key, _cap_key = keys
        # ARGV mirrors _PROMOTE_LUA (0-based here, 1-based in Lua):
        # [generation, encoding_version, lifetime_ms, call_id, ordinal,
        # key_id, scope_digest]. The generation binds the ticket to both the
        # owner and candidate captured by the reserve script.
        generation = str(argv[0])
        encoding_version, lifetime_ms = argv[1], int(argv[2])
        call_id, ordinal, key_epoch, scope_digest = argv[3], argv[4], argv[5], argv[6]
        owner_raw = self._live(owner_key)
        if owner_raw is None:
            return json.dumps({"state": "expired"})
        owner = json.loads(owner_raw)
        cand_raw = self._live(cand_key)
        if cand_raw is None:
            self.strings.pop(owner_key, None)
            live_expiries = [
                entry[1]
                for key in (base_key, fence_key)
                if (entry := self.strings.get(key)) is not None and self._live(key) is not None
            ]
            if live_expiries:
                self.cap[scope_digest] = max(live_expiries)
            else:
                self.cap.pop(scope_digest, None)
            return json.dumps({"state": "expired"})
        candidate = json.loads(cand_raw)
        if (
            owner["call_id"] != call_id
            or owner["digest"] != scope_digest
            or str(owner["ordinal"]) != ordinal
            or owner["key_epoch"] != key_epoch
            or str(owner["encoding_version"]) != encoding_version
            or owner["candidate_generation"] != generation
            or candidate.get("g") != generation
            or candidate.get("call") != call_id
            or str(candidate.get("ord")) != ordinal
            or self._live(fence_key) is not None
        ):
            return json.dumps({"state": "conflict"})
        base_raw = self._live(base_key)
        frozen = owner["base_generation"]
        if frozen is None:
            if base_raw is not None:
                return json.dumps({"state": "conflict"})
        else:
            if base_raw is None:
                return json.dumps({"state": "conflict"})
            if json.loads(base_raw)["g"] != frozen:
                return json.dumps({"state": "conflict"})
        expires_ms = int(owner["capture_ms"]) + lifetime_ms
        if expires_ms <= self.now_ms:
            del self.strings[cand_key]
            del self.strings[owner_key]
            return json.dumps({"state": "expired"})
        self._write(base_key, cand_raw, expires_ms)
        del self.strings[cand_key]
        del self.strings[owner_key]
        self.cap[scope_digest] = expires_ms
        return json.dumps({"state": "promoted"})


def _coordinator(fake: _FakeRedis) -> RedisPromptCacheCoordinator:
    redis_cache = _AttrDict(
        {
            "init_async_client": lambda: fake,
            "check_and_fix_namespace": lambda key: key,
        }
    )
    dual_cache = _AttrDict({"redis_cache": redis_cache})
    return RedisPromptCacheCoordinator(
        config_loader=lambda: _READY,
        dual_cache_loader=lambda: dual_cache,
    )


@pytest.mark.asyncio
async def test_reserve_and_promote_use_original_capture_expiry_without_refresh() -> None:
    fake = _FakeRedis(now_ms=int(_CAPTURE * 1000) + 1_000)
    coordinator = _coordinator(fake)
    owner_key = build_owner_key(_CONFIG, "call-1", 1)

    claim = await coordinator.claim(
        _SCOPE,
        _snapshot(),
        litellm_call_id="call-1",
        ordinal=1,
    )

    assert claim.state is ClaimState.CLAIMED
    assert claim.comparison is not None
    assert claim.comparison.availability.value == "missing"
    # Candidate and owner both expire exactly at original capture + lifetime.
    assert [pxat for _, pxat in fake.set_calls] == [_EXPIRES, _EXPIRES]

    # Re-reserve the same owner: expiry must not move.
    fake.set_calls.clear()
    replay = await coordinator.claim(
        _SCOPE,
        _snapshot(),
        litellm_call_id="call-1",
        ordinal=1,
    )

    assert replay.state is ClaimState.CLAIMED
    assert all(pxat == _EXPIRES for _, pxat in fake.set_calls)

    # Promote: baseline takes the candidate's original absolute expiry.
    fake.set_calls.clear()
    ticket = issue_promotion_ticket(
        PromotionTicketBinding(
            "call-1",
            1,
            str(int(_CAPTURE * 1000)),
            _CONFIG.key_id,
        ),
        key_config=_CONFIG,
    )
    promoted = await coordinator.promote(ticket, key_config=_CONFIG)

    assert promoted.state is PromotionState.PROMOTED
    assert fake.set_calls == [(build_slot_tag(_CONFIG) + ":base:" + _scope_digest(), _EXPIRES)]

    # Replay of the same ticket: owner is gone, so no second SET and no refresh.
    fake.set_calls.clear()
    again = await coordinator.promote(ticket, key_config=_CONFIG)

    assert again.state is PromotionState.EXPIRED
    assert fake.set_calls == []
    assert owner_key not in fake.strings


@pytest.mark.asyncio
async def test_capacity_is_shared_and_reclaimed_on_expiry() -> None:
    fake = _FakeRedis(now_ms=int(_CAPTURE * 1000) + 1_000)
    coordinator = _coordinator(fake)
    coordinator._capacity = 2

    scope_2 = dataclasses.replace(_SCOPE, session_id="session-2")
    scope_3 = dataclasses.replace(_SCOPE, session_id="session-3")
    first = await coordinator.claim(_SCOPE, _snapshot(), litellm_call_id="c1", ordinal=1)
    second = await coordinator.claim(scope_2, _snapshot(scope=scope_2), litellm_call_id="c2", ordinal=1)
    third = await coordinator.claim(scope_3, _snapshot(scope=scope_3), litellm_call_id="c3", ordinal=1)

    assert first.state is ClaimState.CLAIMED
    assert second.state is ClaimState.CLAIMED
    assert third.state is ClaimState.UNAVAILABLE
    assert third.unavailable_reason is ComparisonUnavailableReason.CAPACITY_EXHAUSTED

    # Advance past expiry: stale members are pruned and admission resumes.
    fake.now_ms = _EXPIRES + 1
    fourth = await coordinator.claim(
        dataclasses.replace(_SCOPE, session_id="session-4"),
        _snapshot(at=_CAPTURE + 100, scope=dataclasses.replace(_SCOPE, session_id="session-4")),
        litellm_call_id="c4",
        ordinal=1,
    )

    assert fourth.state is ClaimState.CLAIMED


@pytest.mark.asyncio
async def test_superseded_ticket_and_fenced_candidate_cannot_promote() -> None:
    fake = _FakeRedis(now_ms=int(_CAPTURE * 1000) + 1_000)
    coordinator = _coordinator(fake)

    async def reserve(ordinal: int) -> str:
        claim = await coordinator.claim(_SCOPE, _snapshot(), litellm_call_id="same-call", ordinal=ordinal)
        assert claim.state is ClaimState.CLAIMED
        return issue_promotion_ticket(
            PromotionTicketBinding("same-call", ordinal, str(int(_CAPTURE * 1000)), _CONFIG.key_id),
            key_config=_CONFIG,
        )

    superseded = await reserve(1)
    current = await reserve(2)
    assert (await coordinator.promote(superseded, key_config=_CONFIG)).state is PromotionState.CONFLICT

    assert await coordinator.record_unavailable_gap(_SCOPE, key_config=_CONFIG, observed_at_epoch=_CAPTURE + 1)
    assert (await coordinator.promote(current, key_config=_CONFIG)).state is PromotionState.CONFLICT
