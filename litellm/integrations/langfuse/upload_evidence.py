"""Retain bounded outcomes for Langfuse v2's actual SDK ingestion attempts."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import time
from datetime import datetime, timezone
from threading import Lock, local
from typing import Any, Callable

import httpx

from litellm._logging import emit_aawm_error_intake_only

_logger = logging.getLogger("langfuse")
_event_id = re.compile(r"[a-f0-9]{8}-[a-f0-9]{4}-4[a-f0-9]{3}-[89ab][a-f0-9]{3}-[a-f0-9]{12}")
_INGESTION_BACKLOG_MIN_AGE_SECONDS = 60
_INGESTION_BACKLOG_SAMPLE_INTERVAL_SECONDS = 60
_INGESTION_BACKLOG_VALUE_MAX = 2_147_483_647
_UPLOAD_TRACE_DIGEST_LIMIT = 15  # Langfuse SDK v2's default flush_at.


def _timestamp_epoch(value: Any) -> float | None:
    if isinstance(value, datetime):
        timestamp = value
    elif isinstance(value, str):
        normalized = value[:-1] + "+00:00" if value.endswith("Z") else value
        try:
            timestamp = datetime.fromisoformat(normalized)
        except ValueError:
            return None
    else:
        return None

    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    try:
        return timestamp.timestamp()
    except (OverflowError, OSError, ValueError):
        return None


def _pending_ingestion_metrics(ingestion_queue: Any) -> dict[str, int] | None:
    try:
        with ingestion_queue.mutex:
            pending = ingestion_queue.queue
            queue_depth = len(pending)
            oldest_event = pending[0] if queue_depth else None
            oldest_timestamp = (
                oldest_event.get("timestamp")
                if isinstance(oldest_event, dict)
                else None
            )
    except Exception:
        return None

    oldest_epoch = _timestamp_epoch(oldest_timestamp)
    if queue_depth <= 0 or oldest_epoch is None:
        return None

    oldest_age_seconds = min(
        _INGESTION_BACKLOG_VALUE_MAX,
        max(0, int(time.time() - oldest_epoch)),
    )
    if oldest_age_seconds < _INGESTION_BACKLOG_MIN_AGE_SECONDS:
        return None

    return {
        "langfuse_ingestion_queue_depth": min(
            _INGESTION_BACKLOG_VALUE_MAX, queue_depth
        ),
        "langfuse_ingestion_oldest_age_seconds": oldest_age_seconds,
    }


def _observe_pending_ingestion_backlog(manager: Any) -> None:
    """Record throttled, content-free snapshots of old pending SDK queue work."""
    try:
        ingestion_queue = manager._ingestion_queue
        queue_put = ingestion_queue.put
    except AttributeError:
        return

    sample_state: dict[str, float | None] = {"last_sample_at": None}
    sample_lock = Lock()

    def record_pending_backlog() -> None:
        metrics = _pending_ingestion_metrics(ingestion_queue)
        if metrics is None:
            return

        now = time.monotonic()
        with sample_lock:
            last_sample_at = sample_state["last_sample_at"]
            if (
                last_sample_at is not None
                and now - last_sample_at < _INGESTION_BACKLOG_SAMPLE_INTERVAL_SECONDS
            ):
                return
            sample_state["last_sample_at"] = now

        _logger.error(
            "Langfuse SDK ingestion queue has a pending backlog",
            extra={
                "source": "langfuse_sdk",
                "callback_name": "langfuse",
                "callback_phase": "sdk_background_ingestion_queue_pending",
                "langfuse_failure_class": "langfuse_sdk_pending_ingestion_backlog",
                "failure_kind": "degraded_langfuse_sdk_ingestion_backlog",
                "langfuse_ingestion_state": "pending_backlog_sample",
                "langfuse_process_pid": os.getpid(),
                **metrics,
            },
        )

    def observed_put(*args: Any, **kwargs: Any) -> Any:
        result = queue_put(*args, **kwargs)
        try:
            record_pending_backlog()
        except Exception:
            # Evidence capture must not change the SDK's enqueue result.
            pass
        return result

    try:
        ingestion_queue.put = observed_put
    except Exception:
        # Keep the SDK path unchanged when its queue cannot be observed.
        pass


def _event_trace_id(event: dict[str, Any]) -> str | None:
    body = event.get("body")
    if not isinstance(body, dict):
        return None
    if event.get("type") == "trace-create":
        trace_id = body.get("id")
    else:
        trace_id = body.get("traceId")
    if not isinstance(trace_id, str) or not trace_id:
        return None
    return trace_id


def _batch_evidence(batch: list[dict[str, Any]]) -> dict[str, Any] | None:
    event_ids = [
        event_id
        for event in batch
        if isinstance(event, dict) and isinstance(event_id := event.get("id"), str) and _event_id.fullmatch(event_id)
    ]
    if not event_ids:
        return None
    trace_ids = {
        trace_id
        for event in batch
        if isinstance(event, dict) and (trace_id := _event_trace_id(event)) is not None
    }
    return {
        "langfuse_upload_batch_id": hashlib.sha256(",".join(sorted(event_ids)).encode("ascii")).hexdigest(),
        "langfuse_upload_batch_size": len(batch),
        "langfuse_upload_event_ids": event_ids[:5],
        "langfuse_upload_trace_digests": [
            hashlib.sha256(trace_id.encode("utf-8")).hexdigest()
            for trace_id in sorted(trace_ids)[:_UPLOAD_TRACE_DIGEST_LIMIT]
        ],
    }


def _observe_terminal_batch(
    upload_batch: Callable[[list[dict[str, Any]]], None], worker: local
) -> Callable[[list[dict[str, Any]]], None]:
    def observed_upload(batch: list[dict[str, Any]]) -> None:
        worker.batch_post_entered = False
        try:
            return upload_batch(batch)
        except Exception as error:
            try:
                evidence = _batch_evidence(batch) or {"langfuse_upload_batch_size": len(batch)}
                _logger.error(
                    "Langfuse SDK ingestion ended with a terminal batch failure",
                    extra={
                        **evidence,
                        "langfuse_upload_outcome": "terminal_sdk_error",
                        "langfuse_upload_exception_type": type(error).__name__[:96],
                        "langfuse_upload_post_entered": worker.batch_post_entered,
                    },
                )
            except Exception:
                # Keep the SDK's terminal exception and queue acknowledgement.
                pass
            raise
        finally:
            worker.batch_post_entered = False

    return observed_upload


def _observe_accepted_batch(
    evidence: dict[str, Any], failed_batch: str, response: httpx.Response
) -> None:
    message = "Langfuse ingestion retry accepted for batch %s (HTTP %d)"
    recovery_context = {
        **evidence,
        "langfuse_upload_outcome": "accepted_after_failure",
        "langfuse_upload_statuses": [response.status_code],
    }
    _logger.warning(
        message,
        failed_batch,
        response.status_code,
        extra=recovery_context,
    )
    # The JSONL intake accepts ERROR records only. Dispatch the same safe receipt
    # there directly so it survives alongside the failed attempt, while runtime
    # logs keep the WARNING above.
    if _logger.isEnabledFor(logging.ERROR):
        emit_aawm_error_intake_only(
            _logger,
            message,
            failed_batch,
            response.status_code,
            extra=recovery_context,
        )


def observe_langfuse_uploads(sdk: Any) -> None:  # noqa: PLR0915
    """Wrap only this SDK instance's ingestion call and preserve its retry policy."""
    # The v2 SDK starts consumers at construction and supplies this callable
    # from their shared, per-instance client. Attach before enqueueing events.
    try:
        from langfuse.request import APIError, APIErrors

        manager = sdk.task_manager
        batch_post = manager._client.batch_post
    except (AttributeError, ImportError):
        _logger.warning("Langfuse SDK ingestion evidence is unavailable for this client")
        return
    worker = local()

    def observed_batch_post(*args: Any, **kwargs: Any) -> httpx.Response:
        worker.batch_post_entered = True
        try:
            response = batch_post(*args, **kwargs)
        except Exception as error:
            try:
                evidence = _batch_evidence(kwargs["batch"])
                if evidence is not None:
                    statuses = set()
                    failures = error.errors if isinstance(error, APIErrors) else [error]
                    for failure in failures:
                        if isinstance(failure, APIError):
                            raw_status = str(failure.status)
                            if re.fullmatch(r"[1-5][0-9]{2}", raw_status):
                                statuses.add(int(raw_status))
                    if isinstance(error, httpx.TimeoutException):
                        outcome = "timeout"
                    elif isinstance(error, httpx.TransportError):
                        outcome = "transport_error"
                    elif isinstance(error, APIErrors):
                        outcome = "batch_item_rejected"
                    elif isinstance(error, APIError):
                        outcome = "http_rejected"
                    else:
                        outcome = "sdk_error"
                    worker.failed_batch = evidence["langfuse_upload_batch_id"]
                    _logger.error(
                        "Langfuse ingestion attempt failed for batch %s (%s)",
                        worker.failed_batch,
                        outcome,
                        extra={
                            **evidence,
                            "langfuse_upload_outcome": outcome,
                            "langfuse_upload_statuses": sorted(statuses),
                        },
                    )
            except Exception:
                # An evidence failure must preserve the SDK's original error.
                pass
            raise

        failed_batch = getattr(worker, "failed_batch", None)
        if failed_batch is not None:
            worker.failed_batch = None
            try:
                evidence = _batch_evidence(kwargs["batch"])
                if evidence is not None and evidence["langfuse_upload_batch_id"] == failed_batch:
                    _observe_accepted_batch(evidence, failed_batch, response)
            except Exception:
                # Evidence emission cannot change an accepted upload.
                pass
        return response

    manager._client.batch_post = observed_batch_post

    for consumer in getattr(manager, "_ingestion_consumers", ()):
        upload_batch = getattr(consumer, "_upload_batch", None)
        if callable(upload_batch):
            consumer._upload_batch = _observe_terminal_batch(upload_batch, worker)

    _observe_pending_ingestion_backlog(manager)
