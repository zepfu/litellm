"""Shared-Redis baseline coordinator for D1-802.

One authoritative shared Redis keyspace per ``namespace:environment`` slot
owns every baseline. There is no process-local cross-request fallback; any
configuration, key, store, capacity, or transport gap produces an explicit
closed state and never affects routing or provider calls.

Key layout -- every key shares one constant hash tag so a single ``EVAL`` is
cluster-slot compatible, and raw scope identity never enters a key name:

``{aawm:codex-prompt-cache:<ns>:<env>}:cap``
    Sorted set of scope digests scored by the session's absolute expiry (ms).
    Admission is capped at 256 distinct live sessions across workers and key
    epochs; rotation adds no allowance. Expired members are removed inside
    the reserve script with ``ZREMRANGEBYSCORE``, so capacity is reclaimed
    exactly when the session's last live key expires and no derived key is
    ever addressed from Lua.
``{aawm:codex-prompt-cache:<ns>:<env>}:base:<digest>``
    Committed baseline payload.
``{aawm:codex-prompt-cache:<ns>:<env>}:cand:<digest>``
    Reserved (unpromoted) candidate payload.
``{aawm:codex-prompt-cache:<ns>:<env>}:owner:<call-id>:<ordinal>``
    Reserved-candidate owner binding; value carries the scope digest and CAS
    fields. ``promote`` receives only the opaque ticket, which carries no
    scope, so this key resolves the ticket binding back to its session.
``{aawm:codex-prompt-cache:<ns>:<env>}:fence:<digest>``
    Continuity fence marker for one session.

Envelope: baseline and candidate values are compact JSON
``{"b": <hex snapshot>, "g": "<generation string>"}``. The generation is the
snapshot's own capture time in ms, carried as a *string* because Redis cjson
decodes numbers to doubles and Lua 5.1 ``tostring`` renders large doubles in
scientific notation, which would break equality CAS.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

from litellm.proxy.aawm_alias_routing_redis import (
    get_dual_cache as _get_alias_routing_dual_cache,
)

from .canonical import decode_snapshot, encode_snapshot
from .comparison import build_comparison
from .config import (
    ConfigResolutionState,
    PromptCacheConfigResolution,
    PromptCacheKeyConfig,
    load_prompt_cache_config,
)
from .coordinator import (
    BaselineClaim,
    ClaimState,
    PromotionResult,
    PromotionState,
    build_redis_key_prefix,
)
from .tickets import TicketError, parse_promotion_ticket
from .types import (
    ENCODING_VERSION,
    MAX_ACTIVE_SESSIONS,
    MAX_INPUT_ITEMS,
    MAX_SNAPSHOT_BYTES,
    SNAPSHOT_LIFETIME_SECONDS,
    ComparisonUnavailableReason,
    PromptSnapshot,
    SessionScope,
    SnapshotBuildError,
)

LIFETIME_MS = SNAPSHOT_LIFETIME_SECONDS * 1000


# ---------------------------------------------------------------------------
# Key constructors
# ---------------------------------------------------------------------------


def build_slot_tag(key_config: PromptCacheKeyConfig) -> str:
    """Constant per-deployment Redis Cluster hash tag.

    ``build_redis_key_prefix`` emits no hash tag. Wrapping only the constant
    ``namespace:environment`` portion keeps every key of one deployment in a
    single slot while the keyed scope digest keeps sessions distinct.
    """
    namespace = key_config.namespace.replace(":", "%3A")
    environment = key_config.environment.replace(":", "%3A")
    return "{aawm:codex-prompt-cache:" + namespace + ":" + environment + "}"


def _scope_digest(key_config: PromptCacheKeyConfig, scope: SessionScope) -> str:
    """Return the keyed scope digest; never raw scope identity."""
    return build_redis_key_prefix(key_config, scope).rpartition(":")[2]


def _key(tag: str, kind: str, ident: str) -> str:
    return tag + ":" + kind + ":" + ident


@dataclass(frozen=True)
class RedisKeys:
    """Per-session key set plus the shared capacity index; one ``EVAL`` may
    address all of them because every key shares the constant hash tag."""

    capacity: str
    baseline: str
    candidate: str
    owner: str
    fence: str


def build_redis_keys(
    key_config: PromptCacheKeyConfig,
    scope: SessionScope,
    *,
    litellm_call_id: str,
    ordinal: int,
) -> RedisKeys:
    """Build the per-session key set under one constant hash tag."""
    tag = build_slot_tag(key_config)
    digest = _scope_digest(key_config, scope)
    return RedisKeys(
        capacity=tag + ":cap",
        baseline=_key(tag, "base", digest),
        candidate=_key(tag, "cand", digest),
        owner=_key(tag, "owner", litellm_call_id + ":" + str(ordinal)),
        fence=_key(tag, "fence", digest),
    )


def build_owner_key(key_config: PromptCacheKeyConfig, litellm_call_id: str, ordinal: int) -> str:
    """Build the ticket-binding index key used by ``promote``."""
    return _key(build_slot_tag(key_config), "owner", litellm_call_id + ":" + str(ordinal))


class RedisCoordinatorMode(str, Enum):
    """Closed runtime mode of the coordinator."""

    READY = "ready"
    DISABLED = "disabled"
    KEY_UNAVAILABLE = "key_unavailable"


def resolve_redis_coordinator_mode() -> RedisCoordinatorMode:
    """Resolve the coordinator mode strictly from the environment.

    Disabled by default. A missing or malformed key is ``key_unavailable``;
    neither state ever produces an unkeyed or per-worker fallback. Whether
    the shared store is attached is decided per call, not at import time.
    """
    resolution = load_prompt_cache_config()
    if resolution.state is ConfigResolutionState.DISABLED:
        return RedisCoordinatorMode.DISABLED
    if resolution.state is ConfigResolutionState.KEY_UNAVAILABLE:
        return RedisCoordinatorMode.KEY_UNAVAILABLE
    return RedisCoordinatorMode.READY


def get_status() -> dict[str, Any]:
    """Return sanitized nonsecret coordinator status."""
    resolution = load_prompt_cache_config()
    try:
        dual_cache = _get_alias_routing_dual_cache()
    except Exception:  # noqa: BLE001 - status must never raise
        dual_cache = None
    return {
        "enabled": resolution.state is ConfigResolutionState.READY,
        "state": resolution.state.value,
        "unavailable_reason": (
            resolution.unavailable_reason.value if resolution.unavailable_reason is not None else None
        ),
        "store": "redis",
        "mode": resolve_redis_coordinator_mode().value,
        "store_attached": dual_cache is not None,
    }


# ---------------------------------------------------------------------------
# Lua contracts
# ---------------------------------------------------------------------------
#
# Every key a script touches is passed in ``KEYS`` (never derived inside
# Lua) so Redis Cluster can verify a single slot; values travel in ARGV.
# ``redis.call('TIME')`` is the only clock -- no client timestamp is trusted
# for expiry. Absolute expiry is ``capture_ms + lifetime`` from the
# candidate's *original* capture time, so no read, duplicate, promotion,
# replay, or rotation can extend it. Scripts never raise for a contract
# outcome: they return JSON with a closed ``state``.
#
# ARGV layouts (the Python call sites below must match exactly):
#   reserve: KEYS = [cap, base, cand, owner, fence]
#           ARGV = [capacity, candidate_json, call_id, ordinal, key_epoch,
#                   encoding_version, capture_ms, lifetime_ms,
#                   scope_digest, candidate_generation, logical_request_id]
#   promote: KEYS = [owner, base, cand, fence, cap]
#           ARGV = [generation, encoding_version, lifetime_ms, call_id,
#                   ordinal, key_id, scope_digest]
#   fence:   KEYS = [cap, fence, base, cand]
#            ARGV = [capacity, scope_digest, capture_ms, lifetime_ms]
#   owner:   KEYS = [owner]; ARGV = []

_RESERVE_LUA = r"""
local cap_key    = KEYS[1]
local base_key   = KEYS[2]
local cand_key   = KEYS[3]
local owner_key  = KEYS[4]
local fence_key  = KEYS[5]

local capacity         = tonumber(ARGV[1])
local candidate_json   = ARGV[2]
local call_id          = ARGV[3]
local ordinal          = ARGV[4]
local key_epoch        = ARGV[5]
local encoding_version = ARGV[6]
local capture_ms       = tonumber(ARGV[7])
local lifetime_ms      = tonumber(ARGV[8])
local scope_digest     = ARGV[9]
local candidate_generation = ARGV[10]
local logical_request_id = ARGV[11]

local parts = redis.call('TIME')
local now_ms = tonumber(parts[1]) * 1000 + math.floor(tonumber(parts[2]) / 1000)
local expires_ms = capture_ms + lifetime_ms
if expires_ms <= now_ms then
  -- An already-expired capture never consumes capacity.
  return cjson.encode({state='rejected', reason='snapshot_expired'})
end

if redis.call('EXISTS', fence_key) == 1 then
  return cjson.encode({state='fenced', reason='predecessor_fenced'})
end

-- Freeze the live baseline generation this candidate is compared against.
-- Built inside the same atomic step that reads it, so promote can CAS
-- against exactly the predecessor the comparison used.
local base_raw = redis.call('GET', base_key)
local base_generation = nil
if base_raw then
  local ok, base = pcall(cjson.decode, base_raw)
  if ok and type(base['g']) == 'string' then
    base_generation = base['g']
  else
    -- An unreadable baseline cannot be compared or superseded safely.
    return cjson.encode({state='rejected', reason='baseline_unreadable'})
  end
end

-- One logical owner/candidate per session. Physical retries in the same
-- logical request may replace the candidate, but another logical request is
-- an overlap and cannot guess ordering.
local existing_candidate = redis.call('GET', cand_key)
if existing_candidate then
  local candidate_ok, candidate = pcall(cjson.decode, existing_candidate)
  if not candidate_ok or candidate['logical'] ~= logical_request_id then
    return cjson.encode({state='ambiguous', reason='overlapping_candidates'})
  end
end

-- Shared cap across workers and key epochs. The sorted set holds every live
-- scope digest scored by absolute expiry; a re-reservation of a known
-- session does not consume another allowance.
redis.call('ZREMRANGEBYSCORE', cap_key, '-inf', now_ms)
if redis.call('ZSCORE', cap_key, scope_digest) == false then
  redis.call('ZADD', cap_key, expires_ms, scope_digest)
  if redis.call('ZCARD', cap_key) > capacity then
    redis.call('ZREM', cap_key, scope_digest)
    return cjson.encode({state='capacity', reason='capacity_exhausted'})
  end
else
  -- Never shorten an entry while an older baseline/fence is still live.
  local current_score = tonumber(redis.call('ZSCORE', cap_key, scope_digest)) or 0
  local cap_expires_ms = expires_ms
  if current_score > cap_expires_ms then
    cap_expires_ms = current_score
  end
  redis.call('ZADD', cap_key, 'XX', cap_expires_ms, scope_digest)
end

redis.call('SET', cand_key, candidate_json, 'PXAT', expires_ms)
redis.call(
  'SET', owner_key,
  cjson.encode({
    digest=scope_digest,
    call_id=call_id,
    ordinal=ordinal,
    key_epoch=key_epoch,
    encoding_version=encoding_version,
    capture_ms=tostring(capture_ms),
    base_generation=base_generation,
    candidate_generation=candidate_generation,
    logical_request_id=logical_request_id
  }),
  'PXAT', expires_ms
)
return cjson.encode({state='reserved', baseline=base_raw or cjson.null})
"""

_PROMOTE_LUA = r"""
local owner_key = KEYS[1]
local base_key  = KEYS[2]
local cand_key  = KEYS[3]
local fence_key = KEYS[4]
local cap_key   = KEYS[5]

local generation       = ARGV[1]
local encoding_version = ARGV[2]
local lifetime_ms      = tonumber(ARGV[3])
local call_id          = ARGV[4]
local ordinal          = ARGV[5]
local key_epoch        = ARGV[6]
local scope_digest     = ARGV[7]

local parts = redis.call('TIME')
local now_ms = tonumber(parts[1]) * 1000 + math.floor(tonumber(parts[2]) / 1000)

local function reconcile_capacity()
  local max_expiry = 0
  for _, key in ipairs({base_key, cand_key, fence_key}) do
    local ttl = redis.call('PTTL', key)
    if ttl > 0 and now_ms + ttl > max_expiry then
      max_expiry = now_ms + ttl
    end
  end
  if max_expiry > 0 then
    redis.call('ZADD', cap_key, max_expiry, scope_digest)
  else
    redis.call('ZREM', cap_key, scope_digest)
  end
end

local owner_raw = redis.call('GET', owner_key)
if not owner_raw then
  return cjson.encode({state='expired'})
end
local owner_ok, owner = pcall(cjson.decode, owner_raw)
if not owner_ok then
  return cjson.encode({state='conflict'})
end

local cand_raw = redis.call('GET', cand_key)
if not cand_raw then
  redis.call('DEL', owner_key)
  reconcile_capacity()
  return cjson.encode({state='expired'})
end
if owner['digest'] ~= scope_digest or owner['call_id'] ~= call_id or tostring(owner['ordinal']) ~= ordinal then
  return cjson.encode({state='conflict'})
end
if owner['key_epoch'] ~= key_epoch then
  return cjson.encode({state='conflict'})
end
if tostring(owner['encoding_version']) ~= encoding_version then
  return cjson.encode({state='conflict'})
end
if owner['candidate_generation'] ~= generation then
  return cjson.encode({state='conflict'})
end
local cand_ok, cand = pcall(cjson.decode, cand_raw)
if not cand_ok or cand['g'] ~= generation or cand['call'] ~= call_id or tostring(cand['ord']) ~= ordinal then
  return cjson.encode({state='conflict'})
end
if redis.call('EXISTS', fence_key) == 1 then
  return cjson.encode({state='conflict'})
end

-- Predecessor CAS: the live baseline must still be the generation this
-- candidate was frozen against, so a superseded baseline cannot be replaced.
local base_raw = redis.call('GET', base_key)
local frozen = owner['base_generation']
if frozen == nil or frozen == cjson.null then
  if base_raw then
    return cjson.encode({state='conflict'})
  end
else
  if not base_raw then
    return cjson.encode({state='conflict'})
  end
  local base_ok, base = pcall(cjson.decode, base_raw)
  if not base_ok or base['g'] ~= frozen then
    return cjson.encode({state='conflict'})
  end
end

-- Age: the candidate must still be within its absolute lifetime. The
-- stored capture time is authoritative; a ticket cannot refresh it.
local capture_ms = tonumber(owner['capture_ms'])
local expires_ms = capture_ms + lifetime_ms
if expires_ms <= now_ms then
  redis.call('DEL', cand_key)
  redis.call('DEL', owner_key)
  reconcile_capacity()
  return cjson.encode({state='expired'})
end

redis.call('SET', base_key, cand_raw, 'PXAT', expires_ms)
redis.call('DEL', cand_key)
redis.call('DEL', owner_key)
redis.call('ZADD', cap_key, expires_ms, scope_digest)
return cjson.encode({state='promoted'})
"""

_FENCE_LUA = r"""
local cap_key = KEYS[1]
local fence_key = KEYS[2]
local base_key = KEYS[3]
local cand_key = KEYS[4]
local capacity = tonumber(ARGV[1])
local scope_digest = ARGV[2]
local capture_ms = tonumber(ARGV[3])
local lifetime_ms = tonumber(ARGV[4])
local parts = redis.call('TIME')
local now_ms = tonumber(parts[1]) * 1000 + math.floor(tonumber(parts[2]) / 1000)
local expires_ms = capture_ms + lifetime_ms
if expires_ms <= now_ms then
  return cjson.encode({state='expired'})
end
redis.call('ZREMRANGEBYSCORE', cap_key, '-inf', now_ms)
if redis.call('ZSCORE', cap_key, scope_digest) == false then
  redis.call('ZADD', cap_key, expires_ms, scope_digest)
  if redis.call('ZCARD', cap_key) > capacity then
    redis.call('ZREM', cap_key, scope_digest)
    return cjson.encode({state='capacity'})
  end
else
  local current_score = tonumber(redis.call('ZSCORE', cap_key, scope_digest)) or 0
  local max_expiry = expires_ms
  for _, key in ipairs({base_key, cand_key}) do
    local ttl = redis.call('PTTL', key)
    if ttl > 0 and now_ms + ttl > max_expiry then
      max_expiry = now_ms + ttl
    end
  end
  if current_score > max_expiry then
    max_expiry = current_score
  end
  redis.call('ZADD', cap_key, 'XX', max_expiry, scope_digest)
end
redis.call('SET', fence_key, '1', 'PXAT', expires_ms)
return cjson.encode({state='fenced'})
"""

_OWNER_DIGEST_LUA = r"""
local owner_raw = redis.call('GET', KEYS[1])
if not owner_raw then
  return cjson.encode({digest=cjson.null})
end
local ok, owner = pcall(cjson.decode, owner_raw)
if not ok or type(owner['digest']) ~= 'string' then
  return cjson.encode({digest=cjson.null})
end
return cjson.encode({digest=owner['digest']})
"""


# ---------------------------------------------------------------------------
# Coordinator
# ---------------------------------------------------------------------------


def _unavailable_claim(reason: ComparisonUnavailableReason) -> BaselineClaim:
    return BaselineClaim(
        state=ClaimState.UNAVAILABLE,
        comparison=build_comparison(None, None, prior_unavailable_reason=reason),
        unavailable_reason=reason,
    )


def _closed_state(reason: ComparisonUnavailableReason) -> BaselineClaim:
    """Build an explicit cold claim that consumed no capacity."""
    if reason is ComparisonUnavailableReason.PREDECESSOR_FENCED:
        state = ClaimState.FENCED
    elif reason is ComparisonUnavailableReason.OVERLAPPING_CANDIDATES:
        state = ClaimState.AMBIGUOUS
    else:
        state = ClaimState.UNAVAILABLE
    return BaselineClaim(
        state=state,
        comparison=build_comparison(None, None, prior_unavailable_reason=reason),
        unavailable_reason=reason,
    )


class _StrictRedisContext:
    """Resolved strict async Redis client; never a legacy shared fallback."""

    __slots__ = ("client", "eval_fn", "redis_cache")

    def __init__(self, client: Any, redis_cache: Any, eval_fn: Any) -> None:
        self.client = client
        self.redis_cache = redis_cache
        self.eval_fn = eval_fn


def _resolve_strict_redis(dual_cache: object) -> _StrictRedisContext:
    """Resolve the manager-owned client or raise ``RuntimeError``.

    Mirrors the alias-routing strict pattern: memory mode, an unattached
    cache, or a backend without ``eval`` is a fail-closed gap, never a silent
    fallback to the legacy shared Redis client.
    """
    redis_cache = getattr(dual_cache, "redis_cache", None)
    if redis_cache is None:
        raise RuntimeError("prompt cache: dual cache has no redis_cache")
    init_async_client = getattr(redis_cache, "init_async_client", None)
    if not callable(init_async_client):
        raise RuntimeError("prompt cache: redis_cache missing init_async_client")  # noqa: TRY004 - fail-closed store gap
    try:
        client = init_async_client()
    except Exception as exc:
        raise RuntimeError(f"prompt cache: failed to init redis client: {exc}") from exc
    if client is None:
        raise RuntimeError("prompt cache: redis client unavailable")
    eval_fn = getattr(client, "eval", None)
    if not callable(eval_fn):
        raise RuntimeError("prompt cache: redis client missing eval")  # noqa: TRY004 - fail-closed store gap
    return _StrictRedisContext(client, redis_cache, eval_fn)


async def _eval_json(eval_fn: Any, script: str, keys: list[str], argv: list[Any]) -> dict[str, Any]:
    """Run one Lua script and decode its JSON result; raises on any gap."""
    raw = await eval_fn(script, len(keys), *keys, *argv)
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    if not isinstance(raw, str):
        raise RuntimeError("prompt cache: lua returned a non-string result")  # noqa: TRY004 - store gap, not caller error
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise RuntimeError("prompt cache: lua returned a non-object result")  # noqa: TRY004 - store gap, not caller error
    return value


def _validate_snapshot_bounds(snapshot: PromptSnapshot) -> ComparisonUnavailableReason | None:
    """Enforce item and encoded-size bounds before any store capacity is used."""
    if len(snapshot.item_fingerprints) > MAX_INPUT_ITEMS:
        return ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE
    try:
        encoded = encode_snapshot(snapshot)
    except SnapshotBuildError:
        return ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE
    if len(encoded) > MAX_SNAPSHOT_BYTES:
        return ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE
    return None


def _encode_envelope(
    snapshot: PromptSnapshot,
    *,
    litellm_call_id: str,
    ordinal: int,
    logical_request_id: str,
) -> str:
    """Encode a snapshot as a compact JSON envelope with a hex snapshot.

    ``g`` is the snapshot's own capture time in ms, carried as a string so
    the Lua CAS compares exact text rather than a double.
    """
    return json.dumps(
        {
            "g": str(int(snapshot.captured_at_epoch * 1000)),
            "b": encode_snapshot(snapshot).hex(),
            "call": litellm_call_id,
            "ord": ordinal,
            "logical": logical_request_id,
        },
        separators=(",", ":"),
        sort_keys=True,
    )


def _decode_envelope(
    raw: Any,
) -> tuple[str | None, PromptSnapshot | None, str | None, int | None]:
    """Decode a stored envelope and its exact accepted attempt locator."""
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", "replace")
    if not isinstance(raw, str):
        return None, None, None, None
    try:
        envelope = json.loads(raw)
        generation = envelope["g"]
        call_id = envelope["call"]
        ordinal = envelope["ord"]
        if (
            not isinstance(generation, str)
            or not isinstance(call_id, str)
            or not call_id
            or len(call_id) > 128
            or not isinstance(ordinal, int)
            or isinstance(ordinal, bool)
            or ordinal < 1
        ):
            return None, None, None, None
        return (
            generation,
            decode_snapshot(bytes.fromhex(envelope["b"])),
            call_id,
            ordinal,
        )
    except Exception:  # noqa: BLE001 - a malformed payload is an explicit gap
        return None, None, None, None


class RedisPromptCacheCoordinator:
    """Shared-Redis implementation of ``PromptCacheBaselineCoordinator``.

    ``claim`` atomically reserves the one logical owner/candidate slot for a
    session and returns the live baseline (or an explicit cold state).
    ``promote`` applies a signed postcommit ticket with a full CAS check.
    Neither method raises into transport; neither touches routing.
    """

    def __init__(
        self,
        *,
        config_loader: Callable[[], PromptCacheConfigResolution] | None = None,
        dual_cache_loader: Callable[[], object | None] | None = None,
        capacity: int = MAX_ACTIVE_SESSIONS,
    ) -> None:
        self._config_loader = config_loader or load_prompt_cache_config
        self._dual_cache_loader = dual_cache_loader or _get_alias_routing_dual_cache
        self._capacity = int(capacity)

    async def record_unavailable_gap(
        self,
        scope: SessionScope,
        *,
        key_config: PromptCacheKeyConfig,
        observed_at_epoch: float | None = None,
    ) -> bool:
        """Atomically record a shared continuity fence for an unavailable request.

        The fence is written immediately to the authoritative Redis namespace;
        there is no process-local replay or fallback. Its absolute expiry is
        measured from the unavailable event, not from a later candidate.
        """
        digest = _scope_digest(key_config, scope)
        tag = build_slot_tag(key_config)
        capture_ms = int((observed_at_epoch if observed_at_epoch is not None else time.time()) * 1000)
        result = await self._run_lua(
            _FENCE_LUA,
            [
                tag + ":cap",
                _key(tag, "fence", digest),
                _key(tag, "base", digest),
                _key(tag, "cand", digest),
            ],
            [self._capacity, digest, str(capture_ms), LIFETIME_MS],
        )
        return bool(result is not None and result.get("state") == "fenced")

    async def _run_lua(self, script: str, keys: list[str], argv: list[Any]) -> dict[str, Any] | None:
        """Resolve the client and run one script; ``None`` means unavailable."""
        try:
            dual_cache = self._dual_cache_loader()
            if dual_cache is None:
                return None
            ctx = _resolve_strict_redis(dual_cache)
            fix_namespace = getattr(ctx.redis_cache, "check_and_fix_namespace", None)
            if callable(fix_namespace):
                keys = [fix_namespace(key=key) for key in keys]
            return await _eval_json(ctx.eval_fn, script, keys, argv)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - fail closed, never into transport
            return None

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
        resolution = self._config_loader()
        if resolution.state is ConfigResolutionState.DISABLED:
            return _unavailable_claim(ComparisonUnavailableReason.STORE_UNAVAILABLE)
        if resolution.state is ConfigResolutionState.KEY_UNAVAILABLE:
            return _unavailable_claim(ComparisonUnavailableReason.KEY_UNAVAILABLE)
        key_config = resolution.config
        assert key_config is not None
        if snapshot.scope != scope:
            return _unavailable_claim(ComparisonUnavailableReason.SCOPE_MISMATCH)
        if snapshot.key_epoch != key_config.key_id:
            return _unavailable_claim(ComparisonUnavailableReason.KEY_EPOCH_MISMATCH)
        over_bound = _validate_snapshot_bounds(snapshot)
        if over_bound is not None:
            return _unavailable_claim(over_bound)

        keys = build_redis_keys(key_config, scope, litellm_call_id=litellm_call_id, ordinal=ordinal)
        digest = _scope_digest(key_config, scope)
        logical_request_id = logical_request_id or litellm_call_id
        candidate_generation = str(int(snapshot.captured_at_epoch * 1000))
        result = await self._run_lua(
            _RESERVE_LUA,
            [keys.capacity, keys.baseline, keys.candidate, keys.owner, keys.fence],
            [
                self._capacity,
                _encode_envelope(
                    snapshot,
                    litellm_call_id=litellm_call_id,
                    ordinal=ordinal,
                    logical_request_id=logical_request_id,
                ),
                litellm_call_id,
                str(ordinal),
                snapshot.key_epoch,
                str(snapshot.encoding_version),
                str(int(snapshot.captured_at_epoch * 1000)),
                LIFETIME_MS,
                digest,
                candidate_generation,
                logical_request_id,
            ],
        )
        if result is None:
            return _unavailable_claim(ComparisonUnavailableReason.STORE_UNAVAILABLE)
        state = result.get("state")
        if state == "rejected":
            if result.get("reason") == "baseline_unreadable":
                return _unavailable_claim(ComparisonUnavailableReason.ENCODING_MISMATCH)
            return _unavailable_claim(ComparisonUnavailableReason.SNAPSHOT_EXPIRED)
        if state == "fenced":
            return _closed_state(ComparisonUnavailableReason.PREDECESSOR_FENCED)
        if state == "ambiguous":
            return _closed_state(ComparisonUnavailableReason.OVERLAPPING_CANDIDATES)
        if state == "capacity":
            return _unavailable_claim(ComparisonUnavailableReason.CAPACITY_EXHAUSTED)
        if state != "reserved":
            return _unavailable_claim(ComparisonUnavailableReason.STORE_UNAVAILABLE)
        baseline = None
        baseline_generation = None
        predecessor_litellm_call_id = None
        predecessor_ordinal = None
        baseline_raw = result.get("baseline")
        if isinstance(baseline_raw, str):
            (
                baseline_generation,
                baseline,
                predecessor_litellm_call_id,
                predecessor_ordinal,
            ) = _decode_envelope(baseline_raw)
            if baseline is None:
                return _unavailable_claim(ComparisonUnavailableReason.ENCODING_MISMATCH)
        comparison = build_comparison(baseline, snapshot)
        return BaselineClaim(
            state=ClaimState.CLAIMED,
            baseline=baseline,
            baseline_generation=baseline_generation,
            predecessor_litellm_call_id=predecessor_litellm_call_id,
            predecessor_ordinal=predecessor_ordinal,
            comparison=comparison,
        )

    async def promote(self, ticket: str, *, key_config: PromptCacheKeyConfig) -> PromotionResult:
        """Apply one postcommit promotion with a full CAS check."""
        try:
            binding = parse_promotion_ticket(ticket, key_config=key_config)
        except TicketError as exc:
            if exc.reason is ComparisonUnavailableReason.KEY_EPOCH_MISMATCH:
                return PromotionResult(state=PromotionState.CONFLICT)
            return PromotionResult(state=PromotionState.UNAVAILABLE, unavailable_reason=exc.reason)
        # The ticket carries no scope. The owner key (deterministic from the
        # validated binding) holds the scope digest; read it, then run the
        # atomic CAS with explicit keys. A stale read only yields conflict or
        # expired, never an unsafe promotion.
        owner_key = build_owner_key(key_config, binding.litellm_call_id, binding.ordinal)
        owner_result = await self._run_lua(_OWNER_DIGEST_LUA, [owner_key], [])
        if owner_result is None:
            return PromotionResult(
                state=PromotionState.UNAVAILABLE,
                unavailable_reason=ComparisonUnavailableReason.STORE_UNAVAILABLE,
            )
        digest = owner_result.get("digest")
        if not isinstance(digest, str) or not digest:
            return PromotionResult(state=PromotionState.EXPIRED)
        tag = build_slot_tag(key_config)
        result = await self._run_lua(
            _PROMOTE_LUA,
            [
                owner_key,
                _key(tag, "base", digest),
                _key(tag, "cand", digest),
                _key(tag, "fence", digest),
                tag + ":cap",
            ],
            [
                binding.generation,
                str(ENCODING_VERSION),
                LIFETIME_MS,
                binding.litellm_call_id,
                str(binding.ordinal),
                binding.key_id,
                digest,
            ],
        )
        if result is None:
            return PromotionResult(
                state=PromotionState.UNAVAILABLE,
                unavailable_reason=ComparisonUnavailableReason.STORE_UNAVAILABLE,
            )
        state = result.get("state")
        if state == "promoted":
            return PromotionResult(state=PromotionState.PROMOTED)
        if state == "expired":
            return PromotionResult(state=PromotionState.EXPIRED)
        if state == "conflict":
            return PromotionResult(state=PromotionState.CONFLICT)
        return PromotionResult(state=PromotionState.UNAVAILABLE)


_runtime_coordinator = RedisPromptCacheCoordinator()


def get_runtime_coordinator() -> RedisPromptCacheCoordinator:
    """Return the process-local facade over the authoritative shared store."""
    return _runtime_coordinator


async def promote_postcommit_receipt(receipt: Mapping[str, Any]) -> PromotionResult:
    """Validate and apply one committed history receipt without retrying."""
    resolution = load_prompt_cache_config()
    if not resolution.enabled or resolution.config is None:
        return PromotionResult(
            state=PromotionState.UNAVAILABLE,
            unavailable_reason=(resolution.unavailable_reason or ComparisonUnavailableReason.STORE_UNAVAILABLE),
        )
    ticket = receipt.get("promotion_ticket")
    call_id = receipt.get("litellm_call_id")
    ordinal = receipt.get("ordinal")
    if (
        not isinstance(ticket, str)
        or not isinstance(call_id, str)
        or not isinstance(ordinal, int)
        or isinstance(ordinal, bool)
    ):
        return PromotionResult(state=PromotionState.CONFLICT)
    try:
        binding = parse_promotion_ticket(ticket, key_config=resolution.config)
    except TicketError:
        return PromotionResult(state=PromotionState.CONFLICT)
    if binding.litellm_call_id != call_id or binding.ordinal != ordinal:
        return PromotionResult(state=PromotionState.CONFLICT)
    return await _runtime_coordinator.promote(
        ticket,
        key_config=resolution.config,
    )
