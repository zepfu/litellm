"""D1-802 postcommit promotion dispatcher: bounds, thread safety, containment."""

from __future__ import annotations

import asyncio
import socket
import threading
import time
from typing import Any, Self

import pytest

from litellm.integrations import aawm_agent_identity
from litellm.integrations.aawm_session_history import postcommit


def _receipt(call_id: str = "call-1", ordinal: str = "0") -> dict[str, Any]:
    return {
        "litellm_call_id": call_id,
        "ordinal": ordinal,
        "promotion_ticket": f"ticket-{call_id}-{ordinal}",
    }


def _cross_thread_loop_wakeup_available() -> bool:
    """``run_coroutine_threadsafe`` relies on ``socket.send`` for wakeup.

    Some sandboxes deny it with ``EPERM``; those environments cannot exercise
    a real owner-loop handoff at all, so the dependent tests are skipped
    rather than reported as dispatcher failures.
    """
    left, right = socket.socketpair()
    try:
        right.send(b"x")
        return True
    except OSError:
        return False
    finally:
        left.close()
        right.close()


class _OwnerLoop:
    """Real event loop driven from a non-main thread, as the Redis owner does."""

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, name="postcommit-test-owner", daemon=True)
        self._release: asyncio.Event | None = None

    def blocking_handler(self) -> _BlockingHandler:
        """Create a handler on the owner loop whose release is owner-side."""
        handler = _BlockingHandler(self.loop)
        self._release = handler.release
        return handler

    def release_handlers(self) -> None:
        """Release parked handlers from the owner loop (thread-safe)."""
        assert self._release is not None
        self.loop.call_soon_threadsafe(self._release.set)

    def __enter__(self) -> Self:
        self.thread.start()
        deadline = time.monotonic() + 2.0
        while not self.loop.is_running() and time.monotonic() < deadline:
            time.sleep(0.01)
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(timeout=2.0)
        self.loop.close()


class _BlockingHandler:
    """Async handler that parks until released, so pending state is observable."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self.loop = loop
        self.release = asyncio.Event()
        self.seen: list[Any] = []
        self.entered = threading.Semaphore(0)

    async def __call__(self, receipt: Any) -> None:
        self.seen.append(receipt)
        self.entered.release()
        await self.release.wait()


pytestmark = pytest.mark.asyncio


@pytest.fixture
def restore_default_dispatcher() -> Any:
    """Restore the dispatcher bindings after a test swaps them out.

    ``_submit_session_history_postcommit_receipts`` resolves the dispatcher
    through the identity host first and falls back to the module default, so
    tests that need a fresh dispatcher must swap the host binding.
    """
    original = aawm_agent_identity._aawm_session_history_postcommit_dispatcher
    yield original
    aawm_agent_identity._aawm_session_history_postcommit_dispatcher = original  # type: ignore[misc]
    postcommit._configure_session_history_postcommit(loop_getter=None, handler=None)


async def test_postcommit_dispatches_committed_receipts_on_owner_loop() -> None:
    if not _cross_thread_loop_wakeup_available():
        pytest.skip("sandbox denies socket.send; asyncio cross-thread wakeup unusable")
    with _OwnerLoop() as owner:
        received: list[Any] = []
        done = asyncio.Event()

        async def handler(receipt: Any) -> None:
            received.append(receipt)
            done.set()

        dispatcher = postcommit._SessionHistoryPostcommitDispatcher(loop_getter=lambda: owner.loop, handler=handler)
        receipts = [_receipt("call-1", "0"), _receipt("call-1", "1")]

        # Submit from the main thread while the loop is owned by another thread.
        submitted = await asyncio.get_running_loop().run_in_executor(
            None, lambda: dispatcher.submit(receipts[0]) and dispatcher.submit(receipts[1])
        )
        assert submitted is True
        await asyncio.wait_for(done.wait(), timeout=5.0)
        # Second receipt may still be queued on the owner loop.
        deadline = time.monotonic() + 5.0
        while len(received) < 2 and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert received == receipts
        stats = dispatcher.stats()
        assert stats["submitted"] == 2
        assert stats["dropped"] == 0
        assert stats["failed"] == 0
        # Completion callbacks release the bounded slots.
        deadline = time.monotonic() + 5.0
        while dispatcher.stats()["pending"] and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert dispatcher.stats()["pending"] == 0


async def test_postcommit_submit_does_not_deadlock_on_already_completed_future() -> None:
    """``add_done_callback`` on a done future runs inline; must not re-take the lock."""
    if not _cross_thread_loop_wakeup_available():
        pytest.skip("sandbox denies socket.send; asyncio cross-thread wakeup unusable")
    with _OwnerLoop() as owner:

        async def handler(receipt: Any) -> None:
            return None

        dispatcher = postcommit._SessionHistoryPostcommitDispatcher(loop_getter=lambda: owner.loop, handler=handler)
        assert dispatcher.submit(_receipt()) is True
        deadline = time.monotonic() + 5.0
        while dispatcher.stats()["pending"] and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert dispatcher.stats()["pending"] == 0

        # A future that is already complete when the callback is attached
        # exercises the inline path deterministically.
        ready = asyncio.Event()
        ready.set()
        completed = asyncio.run_coroutine_threadsafe(ready.wait(), owner.loop)
        completed.result(timeout=5.0)
        assert completed.done()
        # Attaching the callback inline must return, not block on the lock.
        in_thread: dict[str, Any] = {}

        def attach() -> None:
            in_thread["ran"] = dispatcher._on_done(completed)

        thread = threading.Thread(target=attach, daemon=True)
        thread.start()
        thread.join(timeout=5.0)
        assert not thread.is_alive()
        assert in_thread["ran"] is None


async def test_postcommit_recycles_bounded_slots_across_many_submits() -> None:
    """Queue is a semaphore; a leak would report ``full`` after ``capacity`` submits."""
    if not _cross_thread_loop_wakeup_available():
        pytest.skip("sandbox denies socket.send; asyncio cross-thread wakeup unusable")
    with _OwnerLoop() as owner:
        handler = owner.blocking_handler()
        seen = handler.seen

        dispatcher = postcommit._SessionHistoryPostcommitDispatcher(
            capacity=2, loop_getter=lambda: owner.loop, handler=handler
        )
        # Two in flight fill the queue; a third must be dropped as ``full``.
        assert dispatcher.submit(_receipt("c", "0")) is True
        assert dispatcher.submit(_receipt("c", "1")) is True
        deadline = time.monotonic() + 5.0
        while len(seen) < 2 and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert len(seen) == 2
        assert dispatcher.submit(_receipt("c", "2")) is False
        assert dispatcher.stats()["drop_reasons"] == {"full": 1}

        owner.release_handlers()
        deadline = time.monotonic() + 5.0
        while len(seen) < 2 and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        # Both handlers have returned; their completion callbacks run on the
        # owner loop and release the slots.
        deadline = time.monotonic() + 5.0
        while dispatcher.stats()["pending"] and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        assert dispatcher.stats()["pending"] == 0
        # Slots are free again: more submissions succeed without ever reporting full.
        for ordinal in range(20):
            assert dispatcher.submit(_receipt("c", str(ordinal))) is True
            deadline = time.monotonic() + 5.0
            while dispatcher.stats()["pending"] and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
        stats = dispatcher.stats()
        assert stats["drop_reasons"] == {"full": 1}
        assert stats["submitted"] == 22
        assert stats["dropped"] == 1


async def test_postcommit_handler_failure_is_counted_and_never_propagates() -> None:
    if not _cross_thread_loop_wakeup_available():
        pytest.skip("sandbox denies socket.send; asyncio cross-thread wakeup unusable")
    with _OwnerLoop() as owner:

        async def boom(receipt: Any) -> None:
            raise RuntimeError("redis cas failed")

        dispatcher = postcommit._SessionHistoryPostcommitDispatcher(
            capacity=1, loop_getter=lambda: owner.loop, handler=boom
        )
        for ordinal in range(3):
            assert dispatcher.submit(_receipt("c", str(ordinal))) is True
            deadline = time.monotonic() + 5.0
            while dispatcher.stats()["pending"] and time.monotonic() < deadline:
                await asyncio.sleep(0.01)
        stats = dispatcher.stats()
        assert stats["submitted"] == 3
        assert stats["failed"] == 3
        assert stats["dropped"] == 0
        assert stats["pending"] == 0


async def test_postcommit_drops_without_loop_or_handler() -> None:
    # Default module dispatcher has no loop or handler configured.
    dispatcher = postcommit._SessionHistoryPostcommitDispatcher()
    assert dispatcher.submit(_receipt()) is False
    assert dispatcher.stats()["drop_reasons"] == {"no_loop": 1}

    closed_loop = asyncio.new_event_loop()
    closed_loop.close()
    dispatcher = postcommit._SessionHistoryPostcommitDispatcher(loop_getter=lambda: closed_loop, handler=lambda r: None)
    assert dispatcher.submit(_receipt()) is False
    assert dispatcher.stats()["drop_reasons"] == {"no_loop": 1}

    # A loop that is not running is equally unusable (no owner to run the CAS).
    idle_loop = asyncio.new_event_loop()
    try:
        dispatcher = postcommit._SessionHistoryPostcommitDispatcher(
            loop_getter=lambda: idle_loop, handler=lambda r: None
        )
        assert dispatcher.submit(_receipt()) is False
        assert dispatcher.stats()["drop_reasons"] == {"no_loop": 1}
    finally:
        idle_loop.close()

    # A raising loop getter degrades to telemetry, never to the caller.
    def exploding_getter() -> Any:
        raise RuntimeError("loop unavailable")

    dispatcher = postcommit._SessionHistoryPostcommitDispatcher(loop_getter=exploding_getter, handler=lambda r: None)
    assert dispatcher.submit(_receipt()) is False
    assert dispatcher.stats()["drop_reasons"] == {"no_loop": 1}

    # Handler present but not callable is treated as absent.
    dispatcher = postcommit._SessionHistoryPostcommitDispatcher(
        loop_getter=lambda: asyncio.get_running_loop(),
        handler="not-callable",  # type: ignore[arg-type]
    )
    assert dispatcher.submit(_receipt()) is False
    assert dispatcher.stats()["drop_reasons"] == {"no_loop": 1}


async def test_postcommit_closed_dispatcher_drops_late_receipts() -> None:
    dispatcher = postcommit._SessionHistoryPostcommitDispatcher()
    dispatcher.close()
    assert dispatcher.closed is True
    assert dispatcher.submit(_receipt()) is False
    assert dispatcher.stats()["drop_reasons"] == {"closed": 1}
    # close is idempotent and nonblocking.
    dispatcher.close()
    assert dispatcher.stats()["closed"] is True


async def test_postcommit_submit_rejects_non_mapping_without_counting_a_drop() -> None:
    dispatcher = postcommit._SessionHistoryPostcommitDispatcher()
    for bad in (None, "receipt", 1, object()):
        assert dispatcher.submit(bad) is False  # type: ignore[arg-type]
    assert dispatcher.stats() == {
        "submitted": 0,
        "dropped": 0,
        "failed": 0,
        "pending": 0,
        "closed": False,
        "drop_reasons": {},
    }


async def test_postcommit_dispatch_entrypoint_never_raises_on_bad_input(
    restore_default_dispatcher: Any,
) -> None:
    fresh = postcommit._SessionHistoryPostcommitDispatcher()
    aawm_agent_identity._aawm_session_history_postcommit_dispatcher = fresh  # type: ignore[misc]
    for bad in (None, [], (), "receipt", 1, object(), [_receipt(), "bad", None]):
        assert postcommit._dispatch_session_history_postcommit_receipts(bad) is False
    # Empty inputs never reach the dispatcher; the list submits its one valid
    # mapping (dropped: no loop) and skips the garbage entries.
    assert fresh.stats()["dropped"] == 1
    # Single mapping is accepted as one receipt (still dropped: no loop).
    assert postcommit._dispatch_session_history_postcommit_receipts(_receipt()) is False
    assert fresh.stats()["drop_reasons"] == {"no_loop": 2}


async def test_postcommit_dispatch_entrypoint_uses_identity_host_dispatcher(
    restore_default_dispatcher: Any,
) -> None:
    """The identity host is the single monkeypatch surface for record APIs."""
    sentinel = postcommit._SessionHistoryPostcommitDispatcher()
    aawm_agent_identity._aawm_session_history_postcommit_dispatcher = sentinel  # type: ignore[misc]
    assert postcommit._dispatch_session_history_postcommit_receipts(_receipt()) is False
    assert sentinel.stats()["dropped"] == 1
    # A non-dispatcher host value falls back to the module default.
    aawm_agent_identity._aawm_session_history_postcommit_dispatcher = "not-a-dispatcher"  # type: ignore[misc]
    module_default = postcommit._aawm_session_history_postcommit_dispatcher
    before = module_default.stats()["dropped"]
    postcommit._dispatch_session_history_postcommit_receipts(_receipt())
    assert module_default.stats()["dropped"] == before + 1


async def test_postcommit_configure_installs_loop_and_handler_on_default(
    restore_default_dispatcher: Any,
) -> None:
    seen: list[Any] = []

    async def handler(receipt: Any) -> None:
        seen.append(receipt)

    loop = asyncio.get_running_loop()
    postcommit._configure_session_history_postcommit(loop_getter=lambda: loop, handler=handler)
    dispatcher = postcommit._aawm_session_history_postcommit_dispatcher
    try:
        assert dispatcher._resolve() == (loop, handler)
    finally:
        postcommit._configure_session_history_postcommit(loop_getter=None, handler=None)


async def test_postcommit_degraded_telemetry_is_rate_limited() -> None:
    now = [100.0]
    warnings: list[Any] = []

    class _Logger:
        def warning(self, message: str, *args: Any) -> None:
            warnings.append(message % args)

    original = postcommit.verbose_logger
    postcommit.verbose_logger = _Logger()  # type: ignore[assignment]
    try:
        dispatcher = postcommit._SessionHistoryPostcommitDispatcher(clock=lambda: now[0])
        assert dispatcher.submit(_receipt()) is False  # first: logged
        for _ in range(10):
            dispatcher.submit(_receipt())  # suppressed within the window
        assert len(warnings) == 1
        assert "drop_reasons={'no_loop': 1}" in warnings[0]
        now[0] += postcommit._AAWM_SESSION_HISTORY_POSTCOMMIT_LOG_INTERVAL_SECONDS
        assert dispatcher.submit(_receipt()) is False  # new window: logged again
        assert len(warnings) == 2
        # Suppressed drops are still counted; the next window reports them.
        assert "dropped=12" in warnings[1]
        assert "drop_reasons={'no_loop': 12}" in warnings[1]
        assert "committed history writes are unaffected" in warnings[1]
    finally:
        postcommit.verbose_logger = original


async def test_postcommit_shutdown_closes_dispatcher_without_blocking(
    restore_default_dispatcher: Any,
) -> None:
    """Writer shutdown must close the dispatcher inside the existing budget."""
    fake = postcommit._SessionHistoryPostcommitDispatcher()
    original_default = postcommit._aawm_session_history_postcommit_dispatcher
    postcommit._aawm_session_history_postcommit_dispatcher = fake
    try:
        started = time.monotonic()
        aawm_agent_identity._shutdown_session_history_worker()
        assert time.monotonic() - started < 2.0
        assert fake.closed is True
    finally:
        postcommit._aawm_session_history_postcommit_dispatcher = original_default
