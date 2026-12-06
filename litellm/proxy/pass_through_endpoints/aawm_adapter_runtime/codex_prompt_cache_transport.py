"""Native Codex OAuth prompt-cache transport context (D1-802).

This module owns the request-local, immutable correlation context that the
prompt-cache diagnostic attaches to a native Codex OAuth Responses request.
It observes the exact final prepared send; it never changes the payload,
headers, routing, retry policy, reservation budget, or provider-call count,
and it never retains raw prompts, tools, credentials, account dictionaries,
fingerprint vectors, or turn-state values.

Ownership boundaries:

- Owned here: the logical request context, the per-reservation attempt
  context, the ordinal -> history-row call-ID map, the logical predecessor
  slot, turn-state stage facts, account identity projection, and the
  final-send invocation observation / dispatch state.
- Owned by the fingerprint workset: the opaque safe comparison mapping
  produced from the exact prepared body.  It is consumed here only as an
  immutable, already-safe value.
- Owned by the terminal workset: native response projection
  (``project_native_response``), the idempotent attempt sealer
  (``seal_prompt_cache_attempt``), and publication into history metadata
  (``publish_prompt_cache_attempts``).  See ``PromptCacheTerminalProtocol``.

The persisted namespace contract (``codex_prompt_cache_v1``) is validated on
write by ``aawm_session_history.codex_prompt_cache``.  This module supplies
every logical- and attempt-level value that contract requires from the
transport seam; the terminal owner adds the native projection and seals.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from types import MappingProxyType
from typing import Any, Literal, Protocol

from starlette.requests import Request

from .provider_call_ledger import ProviderCallReservation

LOGICAL_PROMPT_CACHE_CONTEXT_STATE_KEY = "aawm_codex_prompt_cache_context"
_REQUEST_STATE_KEY = "_aawm_codex_prompt_cache_transport_state"
ENVIRONMENT_ENV = "AAWM_LITELLM_ENVIRONMENT"

PromptCacheDispatchState = Literal[
    "reserved_not_dispatched",
    "synthetic",
    "pre_send_aborted",
    "dispatched",
    "sealed",
]

TurnStateReceipt = Literal["absent", "received"]
TurnStateVerification = Literal["not_verified", "verified"]


def _now_utc() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _bounded_text(value: Any, *, max_length: int) -> str | None:
    """Return bounded text without control characters, else ``None``."""

    if not isinstance(value, str):
        return None
    text = value.strip()
    if not text or len(text) > max_length:
        return None
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in text):
        return None
    return text


def _bounded_id(value: Any) -> str | None:
    """Return an identifier matching the write validator's ``_SAFE_ID_RE``."""

    text = _bounded_text(value, max_length=128)
    if text is None:
        return None
    for ch in text:
        if not (ch.isascii() and (ch.isalnum() or ch in "._:-")):
            return None
    return text


@dataclass(frozen=True)
class PromptCacheAttemptLocator:
    """Persisted attempt locator ``{history_litellm_call_id, ordinal}``."""

    history_litellm_call_id: str
    ordinal: int

    def to_reference_mapping(self) -> dict[str, Any]:
        """The ``{litellm_call_id, ordinal}`` reference shape the writer uses."""

        return {
            "litellm_call_id": self.history_litellm_call_id,
            "ordinal": self.ordinal,
        }


@dataclass(frozen=True)
class LogicalPromptCacheContext:
    """One native logical request, frozen at native Responses ingress.

    ``logical_request_id`` is the first participating history call ID.  It is
    frozen before candidate selection or retry waits and survives alias
    re-entry, where ``claim_request_call_id`` may mint a new row call ID.
    ``followup_started_at_utc`` is the fixed logical start time used by the
    drop predicate; retry dispatches never move it.

    ``environment`` and ``canonical_session_id`` are the persisted namespace
    scope.  ``predecessor`` is the complete logical predecessor reference; it
    is ``None`` until the logical predecessor owner sets it, and once set it
    is frozen.  ``is_follow_up`` on every attempt derives from it.
    """

    logical_request_id: str
    followup_started_at_utc: str
    history_litellm_call_ids: tuple[str, ...] = ()
    environment: str | None = None
    canonical_session_id: str | None = None
    predecessor: PromptCacheAttemptLocator | None = None

    def to_namespace_mapping(self) -> dict[str, Any]:
        """Project the logical-level namespace fields the terminal owner seals.

        ``attempts`` and ``conflicts`` are the terminal owner's
        responsibility; this supplies the frozen logical scope exactly once
        so the sealer never re-derives it.
        """

        predecessor = self.predecessor
        return {
            "version": 1,
            "logical_request_id": self.logical_request_id,
            "followup_started_at_utc": self.followup_started_at_utc,
            "canonical_session_id": self.canonical_session_id,
            "environment": self.environment,
            "predecessor": (predecessor.to_reference_mapping() if predecessor is not None else None),
        }


@dataclass(frozen=True)
class PromptCacheAttemptContext:
    """Immutable per-reservation attempt context.

    ``parent`` is the complete causal parent reference.  A capacity retry
    resolves it from the ledger authorization's ``prior_ordinal`` through
    the request-local ordinal -> call-ID map; it is never inferred from
    ``ordinal - 1``, row order, or chronology.  ``logical_predecessor`` is
    the logical follow-up predecessor, a separate fact from ``parent``.

    Every value the sealed attempt envelope requires from the transport is
    carried here frozen: account identity (label, hash, ledger fingerprint),
    sent model, follow-up relation, turn-state stages, and dispatch facts.
    """

    logical_request_id: str
    followup_started_at_utc: str
    environment: str | None
    canonical_session_id: str | None
    logical_predecessor: PromptCacheAttemptLocator | None
    history_litellm_call_id: str
    ordinal: int
    parent: PromptCacheAttemptLocator | None
    account_label: str | None
    account_hash: str | None
    account_fingerprint: str | None
    prepared_model: str | None
    is_follow_up: bool
    turn_state_received: TurnStateReceipt
    turn_state_verified: TurnStateVerification
    turn_state_final_header_present: bool
    dispatch_state: PromptCacheDispatchState
    dispatched_at_utc: str | None = None
    comparison: Mapping[str, Any] | None = None
    promotion_ticket: str | None = None
    transport_outcome: str | None = None

    @property
    def locator(self) -> PromptCacheAttemptLocator:
        return PromptCacheAttemptLocator(
            history_litellm_call_id=self.history_litellm_call_id,
            ordinal=self.ordinal,
        )

    def to_safe_mapping(self) -> dict[str, Any]:
        """Project the non-sensitive attempt facts for the terminal owner.

        Keys are stable; the terminal owner maps them onto the sealed
        envelope.  ``model`` and ``prepared_model`` carry the same frozen
        value; ``retry_parent`` and ``logical_predecessor`` are distinct.
        ``parent`` is an alias of ``retry_parent`` so a terminal owner that
        reads either name resolves the same complete causal reference.
        """

        parent = self.parent
        logical_predecessor = self.logical_predecessor
        retry_parent = parent.to_reference_mapping() if parent is not None else None
        return {
            "logical_request_id": self.logical_request_id,
            "followup_started_at_utc": self.followup_started_at_utc,
            "environment": self.environment,
            "canonical_session_id": self.canonical_session_id,
            "logical_predecessor": (
                logical_predecessor.to_reference_mapping() if logical_predecessor is not None else None
            ),
            "history_litellm_call_id": self.history_litellm_call_id,
            "ordinal": self.ordinal,
            "retry_parent": retry_parent,
            "parent": retry_parent,
            "account_label": self.account_label,
            "account_hash": self.account_hash,
            "account_fingerprint": self.account_fingerprint,
            "prepared_model": self.prepared_model,
            "model": self.prepared_model,
            "is_follow_up": self.is_follow_up,
            "turn_state": {
                "received": self.turn_state_received,
                "verified": self.turn_state_verified,
                "final_header_present": self.turn_state_final_header_present,
            },
            "dispatch_state": self.dispatch_state,
            "dispatched_at_utc": self.dispatched_at_utc,
            "comparison": (dict(self.comparison) if isinstance(self.comparison, Mapping) else None),
            "promotion_ticket": self.promotion_ticket,
            "transport_outcome": self.transport_outcome,
        }


@dataclass
class _AttemptRecord:
    """Private mutable record; readers only ever receive frozen copies."""

    reservation: ProviderCallReservation
    history_litellm_call_id: str
    parent: PromptCacheAttemptLocator | None
    account_label: str | None
    account_hash: str | None
    prepared_model: str | None
    is_follow_up: bool
    turn_state_received: TurnStateReceipt
    turn_state_verified: TurnStateVerification
    dispatch_state: PromptCacheDispatchState = "reserved_not_dispatched"
    dispatched_at_utc: str | None = None
    turn_state_final_header_present: bool = False
    comparison: Mapping[str, Any] | None = None
    promotion_ticket: str | None = None
    transport_outcome: str | None = None


@dataclass
class _PromptCacheRequestState:
    """Request-local holder; one per native logical request."""

    context: LogicalPromptCacheContext
    ordinal_call_ids: dict[int, str] = field(default_factory=dict)
    attempts: dict[int, _AttemptRecord] = field(default_factory=dict)
    turn_state_received: bool = False
    turn_state_verified: bool = False


def _request_state(request: Request) -> Any:
    return getattr(request, "state", None)


def _holder(request: Request) -> _PromptCacheRequestState | None:
    state = _request_state(request)
    if state is None:
        return None
    holder = getattr(state, _REQUEST_STATE_KEY, None)
    return holder if isinstance(holder, _PromptCacheRequestState) else None


def _publish_context(
    request: Request,
    context: LogicalPromptCacheContext,
) -> None:
    try:
        state = _request_state(request)
        if state is not None:
            setattr(state, LOGICAL_PROMPT_CACHE_CONTEXT_STATE_KEY, context)
    except Exception:  # noqa: BLE001
        return


def get_logical_prompt_cache_context(
    request: Request,
) -> LogicalPromptCacheContext | None:
    """Return the frozen logical context, or ``None`` off the native route."""

    holder = _holder(request)
    return holder.context if holder is not None else None


def _resolve_environment() -> str | None:
    return _bounded_text(os.environ.get(ENVIRONMENT_ENV), max_length=64)


def ensure_logical_prompt_cache_context(
    request: Request,
    *,
    litellm_call_id: str,
    canonical_session_id: str | None = None,
) -> LogicalPromptCacheContext:
    """Create the logical context once at native Responses ingress.

    The first participating history call ID becomes ``logical_request_id``
    and is frozen.  On alias re-entry the caller may arrive with a newer row
    call ID; that ID is recorded in the bounded history map but never
    replaces the logical ID or the original start time.  Likewise the
    environment and canonical session are frozen on first creation only;
    later arguments are ignored so one logical request has one scope.
    """

    holder = _holder(request)
    if holder is not None:
        context = holder.context
        if (
            litellm_call_id
            and litellm_call_id != context.logical_request_id
            and litellm_call_id not in context.history_litellm_call_ids
        ):
            holder.context = replace(
                context,
                history_litellm_call_ids=(
                    *context.history_litellm_call_ids,
                    litellm_call_id,
                ),
            )
        _publish_context(request, holder.context)
        return holder.context
    context = LogicalPromptCacheContext(
        logical_request_id=litellm_call_id,
        followup_started_at_utc=_now_utc(),
        environment=_resolve_environment(),
        canonical_session_id=_bounded_id(canonical_session_id),
    )
    try:
        state = _request_state(request)
        if state is not None:
            setattr(
                state,
                _REQUEST_STATE_KEY,
                _PromptCacheRequestState(context=context),
            )
            _publish_context(request, context)
    except Exception:  # noqa: BLE001
        return context
    return context


def set_logical_prompt_cache_predecessor(
    request: Request,
    *,
    predecessor: PromptCacheAttemptLocator | None,
) -> bool:
    """Freeze the logical predecessor once; returns whether it was set.

    The predecessor owner (logical/Redis selection) calls this after ingress
    and before the first reservation whenever a resolvable predecessor
    exists.  A second call is a no-op so the value can never be re-derived
    after an await.  Already-frozen attempts are not rewritten; each
    attempt captures ``is_follow_up`` at freeze time.
    """

    try:
        holder = _holder(request)
        if holder is None or holder.context.predecessor is not None:
            return False
        holder.context = replace(holder.context, predecessor=predecessor)
        _publish_context(request, holder.context)
        return True
    except Exception:  # noqa: BLE001
        return False


def freeze_prompt_cache_attempt(
    request: Request,
    *,
    reservation: ProviderCallReservation,
    litellm_call_id: str,
    prepared_model: str | None,
    account_label: str | None = None,
    account_hash: str | None = None,
    capacity_retry_prior_ordinal: int | None = None,
) -> PromptCacheAttemptContext | None:
    """Freeze one reservation's immutable attempt context.

    Called immediately after ``publish_reservation_metadata`` so the
    ordinal -> history-row mapping exists before any dispatch observation.
    The capacity-retry parent comes from the ledger authorization's
    ``prior_ordinal`` and is resolved through that map; when it cannot be
    resolved the parent is ``None`` rather than guessed.  ``account_label``
    and ``account_hash`` are copied as plain bounded strings from the
    selected account context; the dictionary itself is never retained.
    """

    holder = _holder(request)
    if holder is None:
        return None
    record = holder.attempts.get(reservation.ordinal)
    if record is None:
        parent: PromptCacheAttemptLocator | None = None
        if capacity_retry_prior_ordinal is not None:
            parent_call_id = holder.ordinal_call_ids.get(capacity_retry_prior_ordinal)
            if parent_call_id is not None:
                parent = PromptCacheAttemptLocator(
                    history_litellm_call_id=parent_call_id,
                    ordinal=capacity_retry_prior_ordinal,
                )
        record = _AttemptRecord(
            reservation=reservation,
            history_litellm_call_id=litellm_call_id,
            parent=parent,
            account_label=_bounded_text(account_label, max_length=128),
            account_hash=_bounded_id(account_hash),
            prepared_model=_bounded_text(prepared_model, max_length=128),
            is_follow_up=holder.context.predecessor is not None,
            turn_state_received=("received" if holder.turn_state_received else "absent"),
            turn_state_verified=("verified" if holder.turn_state_verified else "not_verified"),
        )
        holder.attempts[reservation.ordinal] = record
        holder.ordinal_call_ids[reservation.ordinal] = litellm_call_id
    return _snapshot(record, holder.context)


def _snapshot(
    record: _AttemptRecord,
    context: LogicalPromptCacheContext,
) -> PromptCacheAttemptContext:
    comparison = record.comparison
    return PromptCacheAttemptContext(
        logical_request_id=context.logical_request_id,
        followup_started_at_utc=context.followup_started_at_utc,
        environment=context.environment,
        canonical_session_id=context.canonical_session_id,
        logical_predecessor=context.predecessor,
        history_litellm_call_id=record.history_litellm_call_id,
        ordinal=record.reservation.ordinal,
        parent=record.parent,
        account_label=record.account_label,
        account_hash=record.account_hash,
        account_fingerprint=record.reservation.account_fingerprint,
        prepared_model=record.prepared_model,
        is_follow_up=record.is_follow_up,
        turn_state_received=record.turn_state_received,
        turn_state_verified=record.turn_state_verified,
        turn_state_final_header_present=record.turn_state_final_header_present,
        dispatch_state=record.dispatch_state,
        dispatched_at_utc=record.dispatched_at_utc,
        comparison=(MappingProxyType(dict(comparison)) if comparison is not None else None),
        promotion_ticket=record.promotion_ticket,
        transport_outcome=record.transport_outcome,
    )


def get_prompt_cache_attempt(
    request: Request,
    ordinal: int,
) -> PromptCacheAttemptContext | None:
    """Read-only accessor for the terminal owner.

    Returns a frozen copy for a known ordinal, else ``None``.  It never
    creates state and never raises for an unknown ordinal.
    """

    holder = _holder(request)
    if holder is None:
        return None
    record = holder.attempts.get(ordinal)
    if record is None:
        return None
    return _snapshot(record, holder.context)


def record_prompt_cache_turn_state(
    request: Request,
    *,
    received: bool,
    verified: bool,
) -> None:
    """Record inbound turn-state receipt and verification as separate facts.

    Empty receipt is not verified; a false verification never invents a
    cause.  The raw value is never retained.  These facts are observed at
    ingress before any reservation, so they are mirrored onto each attempt
    at freeze time.
    """

    try:
        holder = _holder(request)
        if holder is None:
            return
        holder.turn_state_received = received is True
        holder.turn_state_verified = verified is True
    except Exception:  # noqa: BLE001
        return


def bind_prompt_cache_preparation(
    request: Request,
    *,
    reservation: ProviderCallReservation,
    comparison: Mapping[str, Any] | None,
    promotion_ticket: str | None,
    predecessor: PromptCacheAttemptLocator | None,
) -> None:
    """Bind a completed shared-store claim before transport invocation.

    Only the safe comparison and opaque ticket enter request state; the
    snapshot and prepared body remain transient. Binding is first-write-wins
    for each physical attempt.
    """
    try:
        holder = _holder(request)
        if holder is None:
            return
        if predecessor is not None:
            set_logical_prompt_cache_predecessor(
                request,
                predecessor=predecessor,
            )
        record = holder.attempts.get(reservation.ordinal)
        if record is None or record.dispatch_state != "reserved_not_dispatched":
            return
        if record.comparison is None and isinstance(comparison, Mapping):
            record.comparison = MappingProxyType(dict(comparison))
        if record.promotion_ticket is None:
            record.promotion_ticket = _bounded_text(
                promotion_ticket,
                max_length=512,
            )
        record.is_follow_up = holder.context.predecessor is not None
    except Exception:  # noqa: BLE001
        return


def observe_prompt_cache_final_send(
    request: Request,
    *,
    reservation: ProviderCallReservation,
    prepared_request: Any,
    comparison_loader: Callable[[Any], Mapping[str, Any] | None] | None = None,
) -> PromptCacheAttemptContext | None:
    """Observe the exact final prepared request at the send boundary.

    Synchronous, bounded, read-only, and non-raising.  Called after
    ``validate_prepared_request_fn`` and ``ensure_precommit_send_active()``
    at entry to the operation that invokes the awaited send.  A ``None``
    return means the route carries no prompt-cache context; the send must
    proceed unchanged.  Dispatch means transport invocation was entered,
    not provider receipt.
    """

    try:
        holder = _holder(request)
        if holder is None:
            return None
        record = holder.attempts.get(reservation.ordinal)
        if record is None:
            return None
        headers = getattr(prepared_request, "headers", None)
        header_present = False
        if headers is not None:
            header_present = any(str(name).casefold() == "x-codex-turn-state" for name in headers)
        if comparison_loader is not None and record.comparison is None:
            record.comparison = comparison_loader(prepared_request)
        record.turn_state_final_header_present = header_present
        record.dispatch_state = "dispatched"
        record.dispatched_at_utc = _now_utc()
        return _snapshot(record, holder.context)
    except Exception:  # noqa: BLE001
        return None


def mark_prompt_cache_undispatched(
    request: Request,
    *,
    reservation: ProviderCallReservation,
    reason: Literal["synthetic", "pre_send_aborted"],
) -> None:
    """Mark a reserved attempt that never entered transport invocation.

    A no-op once dispatch has been recorded: a post-dispatch exception
    keeps ``dispatched`` with its dispatch time and is sealed by the
    terminal owner under a dispatched outcome, never as pre-send abort.
    """

    try:
        holder = _holder(request)
        if holder is None:
            return
        record = holder.attempts.get(reservation.ordinal)
        if record is None or record.dispatch_state != "reserved_not_dispatched":
            return
        record.dispatch_state = reason
    except Exception:  # noqa: BLE001
        return


def mark_prompt_cache_request_aborted(request: Request) -> None:
    """Mark every still-reserved attempt as pre-send aborted.

    Called from the request-wide failure handlers, where the reservation
    local may be unbound or already retired.  Only attempts still in
    ``reserved_not_dispatched`` are affected; dispatched and already-marked
    attempts are untouched.  Never raises.
    """

    try:
        holder = _holder(request)
        if holder is None:
            return
        for record in holder.attempts.values():
            if record.dispatch_state == "reserved_not_dispatched":
                record.dispatch_state = "pre_send_aborted"
    except Exception:  # noqa: BLE001
        return


def record_prompt_cache_transport_outcome(
    request: Request,
    *,
    reservation: ProviderCallReservation,
    outcome: str,
) -> None:
    """Record the transport return on the attempt for the terminal owner.

    ``response_returned`` and ``connection_error`` are the only observed
    transport outcomes; they never change dispatch semantics.
    """

    try:
        if outcome not in {"response_returned", "connection_error"}:
            return
        holder = _holder(request)
        if holder is None:
            return
        record = holder.attempts.get(reservation.ordinal)
        if record is None:
            return
        record.transport_outcome = outcome
    except Exception:  # noqa: BLE001
        return


class PromptCacheTerminalProtocol(Protocol):
    """Expected terminal-owner integration contract (documentation only).

    The terminal module owns module-scope functions with these keyword
    shapes; this module never calls them.  They consume the frozen
    ``PromptCacheAttemptContext`` returned by ``get_prompt_cache_attempt``
    and must never mutate it.
    """

    def project_native_response(
        self,
        *,
        upstream_response: Any = None,
        decoded_payload: Any = None,
        observed_at_utc: str | None = None,
    ) -> Any: ...

    def seal_prompt_cache_attempt(
        self,
        *,
        request: Request,
        ordinal: int,
        disposition: str,
        projection: Any = None,
        terminal_outcome: str | None = None,
    ) -> dict[str, Any] | None: ...

    def publish_prompt_cache_attempts(
        self,
        *,
        request: Request,
        metadata: dict[str, Any],
        litellm_call_id: str,
    ) -> None: ...


__all__ = [
    "ENVIRONMENT_ENV",
    "LOGICAL_PROMPT_CACHE_CONTEXT_STATE_KEY",
    "LogicalPromptCacheContext",
    "PromptCacheAttemptContext",
    "PromptCacheAttemptLocator",
    "PromptCacheDispatchState",
    "PromptCacheTerminalProtocol",
    "TurnStateReceipt",
    "TurnStateVerification",
    "bind_prompt_cache_preparation",
    "ensure_logical_prompt_cache_context",
    "freeze_prompt_cache_attempt",
    "get_logical_prompt_cache_context",
    "get_prompt_cache_attempt",
    "mark_prompt_cache_request_aborted",
    "mark_prompt_cache_undispatched",
    "observe_prompt_cache_final_send",
    "record_prompt_cache_transport_outcome",
    "record_prompt_cache_turn_state",
    "set_logical_prompt_cache_predecessor",
]
