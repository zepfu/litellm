"""Bounded thread-safe postcommit promotion dispatcher (D1-802).

Owns the handoff between a successfully committed primary
``aawm_tristore`` session-history transaction and the Redis-owning event
loop. It is deliberately transport-agnostic: the history owner's
``_persist_session_history_records_with_receipts`` returns the bounded
receipt list only after its transaction has committed, and the public
``_persist_session_history_records`` wrapper hands that list to
``_dispatch_session_history_postcommit_receipts`` here. An injected async
handler performs the actual Redis CAS.

Frozen invariants:

- Only a fully committed primary transaction may submit receipts. This module
  never touches a connection and is never called from inside a transaction.
  Enqueue and fsync'd spool writes never call into this module.
- The dispatcher is bounded, nonblocking, and never raises into the caller.
  A full queue, a closed dispatcher, a missing loop, or a failing handler
  degrade to rate-limited telemetry only.
- A Redis failure never fails, retries, respools, or relabels the committed
  database write. There is no new durable queue and no distributed
  transaction; a crash between database commit and Redis CAS is an explicit
  diagnostic availability gap. Receipts are opaque mappings and are never
  inspected, logged, or persisted here.
- ``close()`` is nonblocking so it can run inside the existing writer
  shutdown budget.
"""

from __future__ import annotations

import asyncio
import queue
import threading
import time
from collections.abc import Callable, Mapping
from typing import Any

from litellm._logging import verbose_logger

_AAWM_SESSION_HISTORY_POSTCOMMIT_QUEUE_CAPACITY = 256
_AAWM_SESSION_HISTORY_POSTCOMMIT_LOG_INTERVAL_SECONDS = 30.0

PostcommitLoopGetter = Callable[[], asyncio.AbstractEventLoop | None]
PostcommitHandler = Callable[[Mapping[str, Any]], Any]


class _SessionHistoryPostcommitDispatcher:
    """Bounded nonblocking handoff onto the Redis-owning loop.

    ``submit`` is safe to call from any thread and never blocks or raises.
    ``close`` is nonblocking; futures already handed to the loop are left to
    complete or be cancelled by that loop's own shutdown.
    """

    def __init__(
        self,
        *,
        capacity: int = _AAWM_SESSION_HISTORY_POSTCOMMIT_QUEUE_CAPACITY,
        loop_getter: PostcommitLoopGetter | None = None,
        handler: PostcommitHandler | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._queue: queue.Queue[Mapping[str, Any]] = queue.Queue(maxsize=capacity)
        self._lock = threading.Lock()
        self._closed = False
        self._loop_getter = loop_getter
        self._handler = handler
        self._clock = clock
        self._dropped = 0
        self._submitted = 0
        self._failed = 0
        self._log_until = 0.0
        self._pending: set[Any] = set()
        self._drop_reasons: dict[str, int] = {}

    def _configure(
        self,
        *,
        loop_getter: PostcommitLoopGetter | None,
        handler: PostcommitHandler | None,
    ) -> None:
        with self._lock:
            self._loop_getter = loop_getter
            self._handler = handler

    def _resolve(
        self,
    ) -> tuple[asyncio.AbstractEventLoop | None, PostcommitHandler | None]:
        loop_getter = self._loop_getter
        handler = self._handler
        loop: asyncio.AbstractEventLoop | None = None
        if loop_getter is not None:
            try:
                loop = loop_getter()
            except Exception:  # noqa: BLE001 - loop resolution must not raise
                loop = None
        if not isinstance(loop, asyncio.AbstractEventLoop) or loop.is_closed():
            loop = None
        if handler is not None and not callable(handler):
            handler = None
        return loop, handler

    def _note_drop_locked(self, reason: str) -> None:
        self._dropped += 1
        self._drop_reasons[reason] = self._drop_reasons.get(reason, 0) + 1

    def _maybe_log_locked(self) -> None:
        if self._dropped == 0 and self._failed == 0:
            return
        now = self._clock()
        if now < self._log_until:
            return
        self._log_until = now + _AAWM_SESSION_HISTORY_POSTCOMMIT_LOG_INTERVAL_SECONDS
        verbose_logger.warning(
            "AawmAgentIdentity: session_history postcommit promotion degraded "
            "(postcommit_dispatcher=true, submitted=%d, dropped=%d, failed=%d, "
            "drop_reasons=%s); committed history writes are unaffected",
            self._submitted,
            self._dropped,
            self._failed,
            dict(sorted(self._drop_reasons.items())),
        )

    def submit(self, receipt: Mapping[str, Any]) -> bool:
        """Offer one receipt to the Redis-owning loop. Never raises.

        Returns ``True`` only when the receipt was handed to the loop. The
        bounded queue is used purely as a semaphore: a slot is reserved before
        scheduling and released by the future's completion callback.
        """
        if not isinstance(receipt, Mapping):
            return False
        future: Any = None
        try:
            with self._lock:
                if self._closed:
                    self._note_drop_locked("closed")
                    self._maybe_log_locked()
                    return False
                loop, handler = self._resolve()
                if loop is None or handler is None or not loop.is_running():
                    self._note_drop_locked("no_loop")
                    self._maybe_log_locked()
                    return False
                try:
                    self._queue.put_nowait(receipt)
                except queue.Full:
                    self._note_drop_locked("full")
                    self._maybe_log_locked()
                    return False
                try:
                    future = asyncio.run_coroutine_threadsafe(self._run(handler, receipt), loop)
                except Exception:  # noqa: BLE001 - scheduling failure is a drop
                    self._release_slot()
                    self._note_drop_locked("loop_error")
                    self._maybe_log_locked()
                    return False
                self._submitted += 1
                self._pending.add(future)
                self._maybe_log_locked()
        except Exception:  # noqa: BLE001 - never surfaces into the persist caller
            return False
        # ``add_done_callback`` on an already-completed future invokes the
        # callback inline in the calling thread. That callback takes
        # ``self._lock`` (non-reentrant), so it must be attached with the lock
        # released.
        try:
            future.add_done_callback(self._on_done)
        except Exception:  # noqa: BLE001 - completion tracking is optional
            with self._lock:
                self._pending.discard(future)
            self._release_slot()
        return True

    def _release_slot(self) -> None:
        """Return one bounded-queue reservation. Never raises."""
        try:
            self._queue.get_nowait()
        except queue.Empty:
            pass

    async def _run(self, handler: PostcommitHandler, receipt: Mapping[str, Any]) -> Any:
        return await handler(receipt)

    def _on_done(self, future: Any) -> None:
        try:
            with self._lock:
                self._pending.discard(future)
                if future.cancelled():
                    self._failed += 1
                else:
                    exc = future.exception()
                    if exc is not None:
                        self._failed += 1
                self._maybe_log_locked()
        except Exception:  # noqa: BLE001, S110 - completion callback must not raise
            pass
        finally:
            self._release_slot()

    def close(self) -> None:
        """Close the dispatcher without blocking the caller.

        Already-submitted futures are not awaited; their loop owns completion
        or cancellation and each releases its own queue slot on completion.
        """
        try:
            with self._lock:
                self._closed = True
                self._pending.clear()
        except Exception:  # noqa: BLE001, S110 - close must never raise
            pass

    @property
    def closed(self) -> bool:
        return self._closed

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "submitted": self._submitted,
                "dropped": self._dropped,
                "failed": self._failed,
                "pending": len(self._pending),
                "closed": self._closed,
                "drop_reasons": dict(sorted(self._drop_reasons.items())),
            }


_aawm_session_history_postcommit_dispatcher = _SessionHistoryPostcommitDispatcher()


def _resolve_host_callable(name: str) -> Any:
    """Return the attribute *name* from the identity host, or ``None``.

    The postcommit path must never surface lookup failures into the persist
    caller, so every lookup is contained. The host is the single monkeypatch
    surface: tests and the integration owner replace these names on
    ``aawm_agent_identity`` exactly as they do for the other record APIs.
    """
    try:
        from litellm.integrations.aawm_session_history import runtime

        return getattr(runtime._identity_host(), name, None)
    except Exception:  # noqa: BLE001 - diagnostic handoff must never raise
        return None


async def _handle_session_history_postcommit_receipt(
    receipt: Mapping[str, Any],
) -> None:
    """Default no-op handler; the Redis coordinator supplies the real one."""


def _configure_session_history_postcommit(
    *,
    loop_getter: PostcommitLoopGetter | None,
    handler: PostcommitHandler | None,
) -> None:
    """Install the loop getter and async handler for the default dispatcher."""
    _aawm_session_history_postcommit_dispatcher._configure(
        loop_getter=loop_getter,
        handler=handler,
    )


def _submit_session_history_postcommit_receipts(receipts: Any) -> bool:
    """Submit opaque postcommit receipts; never raises into the caller.

    Returns ``True`` only if at least one receipt was handed to the loop.
    """
    if not receipts:
        return False
    try:
        dispatcher = _resolve_host_callable("_aawm_session_history_postcommit_dispatcher")
        if not isinstance(dispatcher, _SessionHistoryPostcommitDispatcher):
            dispatcher = _aawm_session_history_postcommit_dispatcher
        if isinstance(receipts, Mapping):
            receipts = (receipts,)
        submitted_any = False
        for receipt in receipts:
            try:
                if dispatcher.submit(receipt):
                    submitted_any = True
            except Exception:  # noqa: BLE001, S112 - one bad receipt never blocks the rest
                continue
        return submitted_any
    except Exception:  # noqa: BLE001 - never surfaces into the persist caller
        return False


def _dispatch_session_history_postcommit_receipts(receipts: Any) -> bool:
    """Postcommit handoff for already-committed receipts. Never raises.

    Contract A seam (D1-802): the history owner's
    ``_persist_session_history_records_with_receipts`` returns the receipt
    list only after the primary ``aawm_tristore`` transaction exits
    successfully, and the public ``_persist_session_history_records`` wrapper
    calls this with that list. A rollback, exception, checkpoint, skipped, or
    conflicted attempt therefore never reaches this seam. This function takes
    no connection and is never called from inside a transaction.
    """
    try:
        return _submit_session_history_postcommit_receipts(receipts)
    except Exception as exc:  # noqa: BLE001 - never fails a committed DB write
        _log_postcommit_failure(exc)
        return False


def _log_postcommit_failure(exc: BaseException) -> None:
    """Emit one rate-limited diagnostic; logging itself must never raise."""
    try:
        verbose_logger.warning(
            "AawmAgentIdentity: session_history postcommit handoff failed "
            "(postcommit_dispatcher=true, error=%s); committed history "
            "writes are unaffected",
            type(exc).__name__,
        )
    except Exception:  # noqa: BLE001, S110 - telemetry must never raise
        pass


def _close_session_history_postcommit_dispatcher() -> None:
    """Close the default dispatcher; nonblocking and never raises."""
    try:
        _aawm_session_history_postcommit_dispatcher.close()
    except Exception:  # noqa: BLE001, S110 - shutdown must not raise
        pass
