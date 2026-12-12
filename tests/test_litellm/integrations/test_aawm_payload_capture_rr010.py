"""RR-010 / D1-809: AAWM payload capture async hook executor gating."""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict
from unittest.mock import AsyncMock, patch

import pytest

from litellm import _logging
from litellm.integrations.aawm_payload_capture import AawmPayloadCapture


@pytest.fixture
def info_log_level() -> Iterator[None]:
    """Keep logger-level debug off so only ``set_verbose`` can enable it."""
    original_level = _logging.verbose_logger.level
    _logging.verbose_logger.setLevel(logging.INFO)
    yield
    _logging.verbose_logger.setLevel(original_level)


@pytest.mark.asyncio
async def test_async_logging_hook_offloads_dump_capture_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Enabled capture offloads the dump to the default executor exactly once."""
    monkeypatch.setenv("AAWM_CAPTURE", "1")
    monkeypatch.setattr(_logging, "set_verbose", True)
    logger = AawmPayloadCapture()
    kwargs: Dict[str, Any] = {"model": "test-model", "messages": []}
    result = {"ok": True}

    with (
        patch(
            "litellm.integrations.aawm_payload_capture._dump_capture"
        ) as dump_mock,
        patch(
            "litellm.integrations.aawm_payload_capture.asyncio.to_thread",
            new_callable=AsyncMock,
        ) as to_thread_mock,
    ):
        to_thread_mock.return_value = None
        out_kwargs, out_result = await logger.async_logging_hook(
            kwargs, result, "completion"
        )

    to_thread_mock.assert_awaited_once_with(dump_mock, kwargs)
    dump_mock.assert_not_called()
    assert out_kwargs is kwargs
    assert out_result is result


@pytest.mark.parametrize(
    ("capture_flag", "debug_logging_on"),
    [("0", True), ("1", False)],
    ids=["capture-flag-off", "debug-logging-off"],
)
@pytest.mark.asyncio
async def test_async_logging_hook_skips_busy_executor_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
    info_log_level: None,
    capture_flag: str,
    debug_logging_on: bool,
) -> None:
    """A disabled hook must not wait for the occupied default executor (D1-809).

    The logging worker enforces a per-coroutine deadline. Queuing capture work
    behind a busy thread pool consumed that deadline in production although
    ``_dump_capture`` would have written nothing.
    """
    monkeypatch.setenv("AAWM_CAPTURE", capture_flag)
    monkeypatch.setattr(_logging, "set_verbose", debug_logging_on)
    logger = AawmPayloadCapture()
    kwargs: Dict[str, Any] = {"model": "test-model", "messages": []}
    result = {"ok": True}

    executor = ThreadPoolExecutor(max_workers=1)
    worker_blocker = threading.Event()
    loop = asyncio.get_running_loop()
    original_executor = loop._default_executor
    loop.set_default_executor(executor)
    loop.run_in_executor(None, worker_blocker.wait)
    try:
        out_kwargs, out_result = await asyncio.wait_for(
            logger.async_logging_hook(kwargs, result, "completion"),
            timeout=1.0,
        )
    finally:
        worker_blocker.set()
        executor.shutdown(wait=True)
        loop._default_executor = original_executor

    assert out_kwargs is kwargs
    assert out_result is result


def test_sync_logging_hook_calls_dump_capture_directly() -> None:
    logger = AawmPayloadCapture()
    kwargs: Dict[str, Any] = {"model": "test-model", "messages": []}
    result = {"ok": True}

    with patch(
        "litellm.integrations.aawm_payload_capture._dump_capture"
    ) as dump_mock:
        out_kwargs, out_result = logger.logging_hook(
            kwargs, result, "completion"
        )

    dump_mock.assert_called_once_with(kwargs)
    assert out_kwargs is kwargs
    assert out_result is result
