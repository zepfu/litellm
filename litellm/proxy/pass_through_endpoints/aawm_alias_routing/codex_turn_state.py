"""Codex ``x-codex-turn-state`` affinity for managed OpenAI OAuth egress.

Stock Codex captures the provider-issued ``x-codex-turn-state`` response
header once per turn and replays that exact value on every later request in
the turn to keep the provider's same-turn affinity. Native managed OAuth
routes build their own header set, which dropped the replay. This module
restores it by forwarding the client's replay unchanged.

The issued value's SHA-256 digest is part of the durable key, so the first
value Codex keeps stays valid for the whole turn even when a later response
issues a different one. The payload is only a presence marker with an
expiry. No raw token is logged or persisted, and the opaque cache-key
builder hashes the whole key before it reaches Redis.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from .durable import (
    read_aawm_alias_routing_durable_payload,
    write_aawm_alias_routing_durable_payload,
)
from .lane_keys import _CODEX_AUTO_AGENT_SESSION_AFFINITY_TTL_SECONDS
from .memory import bound_memory_map
from .types import Payload

CODEX_TURN_STATE_HEADER = "x-codex-turn-state"
CODEX_TURN_METADATA_HEADER = "x-codex-turn-metadata"

_STATE_KIND = "codex_turn_state"
_PAYLOAD_SCHEMA = "aawm_codex_turn_state_v1"
# A Codex turn cannot outlive the client session, and session-owner affinity
# is already retained for this long. The same bound keeps a long tool-using
# turn sticky and expires with the session state it belongs to.
_TURN_STATE_TTL_SECONDS = float(_CODEX_AUTO_AGENT_SESSION_AFFINITY_TTL_SECONDS)
_MAX_TURN_METADATA_CHARS = 16 * 1024
_MAX_TURN_ID_CHARS = 256
_MEMORY_MAX_ENTRIES = 4096

# Process-local fallback so a single worker keeps same-turn replay working
# when durable state is unavailable. Reads prefer durable state so other
# workers see a value recorded by this one.
_memory_fallback: dict[str, Payload] = {}


@dataclass(frozen=True)
class CodexTurnScope:
    """Stable scope of one Codex turn for one authenticated caller."""

    caller_scope: str
    session_scope: str
    turn_id: str


def _decode_turn_id(candidate: Any) -> str | None:
    if not isinstance(candidate, str):
        return None
    raw_value = candidate.strip()
    if not raw_value or len(raw_value) > _MAX_TURN_METADATA_CHARS:
        return None
    try:
        decoded = json.loads(raw_value)
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(decoded, dict):
        return None
    raw_turn_id = decoded.get("turn_id")
    if not isinstance(raw_turn_id, str):
        return None
    turn_id = raw_turn_id.strip()
    if not turn_id or len(turn_id) > _MAX_TURN_ID_CHARS:
        return None
    return turn_id


def extract_codex_turn_id(request_headers: Mapping[str, Any]) -> str | None:
    """Return ``turn_id`` from the stock ``x-codex-turn-metadata`` header.

    The header is the one source used for both recording and replay, so the
    two can never disagree about which turn a request belongs to.
    """

    for name, value in request_headers.items():
        if str(name).casefold() == CODEX_TURN_METADATA_HEADER:
            return _decode_turn_id(value)
    return None


def _caller_scope(user_api_key_dict: Any) -> str | None:
    """Return a stable, non-secret authenticated-caller identity.

    ``UserAPIKeyAuth.api_key`` is already hashed for database-backed keys.
    Master and configuration-only keys may arrive as the raw secret, so those
    are hashed before use. Nothing raw is logged or persisted.
    """

    api_key = getattr(user_api_key_dict, "api_key", None)
    if not isinstance(api_key, str) or not api_key.strip():
        return None
    cleaned = api_key.strip()
    if cleaned.startswith("hash:"):
        return cleaned
    return "hash:" + hashlib.sha256(cleaned.encode("utf-8")).hexdigest()


def _session_scope(request: Any, request_body: Mapping[str, Any] | None) -> str:
    """Return the canonical session/thread identity bound to this request.

    An empty result fails closed: turn state is never recorded or replayed
    without a resolvable session identity. ``request_body`` is the route's
    parsed body, so a body ``client_metadata.thread_id`` outranks the
    session headers exactly as it does for the route's own session identity.
    """

    try:
        from .session_affinity import resolve_canonical_session_identity

        session_identity = resolve_canonical_session_identity(
            request,
            request_body,
        )
    except Exception:  # noqa: BLE001
        return ""
    return session_identity or ""


def resolve_codex_turn_scope(
    *,
    request: Any,
    request_body: Mapping[str, Any] | None,
    user_api_key_dict: Any,
) -> CodexTurnScope | None:
    """Resolve the turn scope from the inbound request, or fail closed."""

    caller_scope = _caller_scope(user_api_key_dict)
    if caller_scope is None:
        return None
    turn_id = extract_codex_turn_id(getattr(request, "headers", {}) or {})
    if turn_id is None:
        return None
    session_scope = _session_scope(request, request_body)
    if not session_scope:
        return None
    return CodexTurnScope(
        caller_scope=caller_scope,
        session_scope=session_scope,
        turn_id=turn_id,
    )


def request_codex_turn_state_header(
    request_headers: Mapping[str, Any],
) -> str | None:
    """Return the client's inbound turn-state header, if present."""

    for name, value in request_headers.items():
        if str(name).casefold() == CODEX_TURN_STATE_HEADER:
            return value if isinstance(value, str) and value else None
    return None


def _state_key(
    scope: CodexTurnScope,
    *,
    account_hash: str,
    lane_key: str,
    turn_state: str,
) -> str:
    """Build the durable key for one issued value on one account."""

    digest = hashlib.sha256(turn_state.encode("utf-8")).hexdigest()
    return f"{_PAYLOAD_SCHEMA}\x1f{scope.caller_scope}\x1f{scope.session_scope}\x1f{account_hash}\x1f{lane_key}\x1f{scope.turn_id}\x1f{digest}"


async def record_codex_turn_state(
    *,
    scope: CodexTurnScope,
    account_hash: str,
    lane_key: str,
    turn_state: str,
) -> None:
    """Record that the provider issued ``turn_state`` for this turn."""

    if not turn_state or not account_hash:
        return
    state_key = _state_key(
        scope,
        account_hash=account_hash,
        lane_key=lane_key,
        turn_state=turn_state,
    )
    payload: Payload = {
        "schema": _PAYLOAD_SCHEMA,
        "expires_at_epoch": time.time() + _TURN_STATE_TTL_SECONDS,
    }
    _memory_fallback[state_key] = dict(payload)
    bound_memory_map(_memory_fallback, max_size=_MEMORY_MAX_ENTRIES)
    try:
        await write_aawm_alias_routing_durable_payload(
            alias_family="openai",
            state_kind=_STATE_KIND,
            state_key=state_key,
            payload=payload,
            ttl_seconds=_TURN_STATE_TTL_SECONDS,
        )
    except Exception:  # noqa: BLE001
        return


async def is_verified_codex_turn_state(
    *,
    scope: CodexTurnScope,
    account_hash: str,
    lane_key: str,
    turn_state: str,
) -> bool:
    """Return True only when this exact value was issued for this scope."""

    if not turn_state or not account_hash:
        return False
    state_key = _state_key(
        scope,
        account_hash=account_hash,
        lane_key=lane_key,
        turn_state=turn_state,
    )
    memory_payload = _memory_fallback.get(state_key)
    if isinstance(memory_payload, Mapping):
        expires_at = memory_payload.get("expires_at_epoch")
        if isinstance(expires_at, (int, float)) and expires_at > time.time():
            return True
        _memory_fallback.pop(state_key, None)
    try:
        durable_payload = await read_aawm_alias_routing_durable_payload(
            alias_family="openai",
            state_kind=_STATE_KIND,
            state_key=state_key,
        )
    except Exception:  # noqa: BLE001
        durable_payload = None
    if not isinstance(durable_payload, Mapping):
        return False
    _memory_fallback[state_key] = dict(durable_payload)
    bound_memory_map(_memory_fallback, max_size=_MEMORY_MAX_ENTRIES)
    return True
