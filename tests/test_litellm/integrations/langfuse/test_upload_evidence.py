import hashlib
import json
import logging
import os
import queue
import sys
import types
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from packaging.version import Version

import litellm
from litellm.integrations.langfuse import langfuse as integration


def test_batch_trace_digests_persist_without_raw_trace_ids(tmp_path, monkeypatch):
    from litellm._logging import AawmErrorLogFileHandler
    from litellm.integrations.langfuse.upload_evidence import _batch_evidence

    trace_id = str(uuid4())
    custom_trace_id = "my-unique-existing-trace-id"
    generation_id = str(uuid4())
    span_id = str(uuid4())
    batch = [
        {
            "id": str(uuid4()),
            "type": "trace-create",
            "body": {"id": trace_id, "input": "private-trace-content"},
        },
        {
            "id": str(uuid4()),
            "type": "generation-create",
            "body": {
                "id": generation_id,
                "traceId": trace_id,
                "input": "private-generation-content",
            },
        },
        {
            "id": str(uuid4()),
            "type": "span-create",
            "body": {
                "id": span_id,
                "traceId": custom_trace_id,
                "input": "private-span-content",
            },
        },
    ]
    evidence = _batch_evidence(batch)
    assert evidence is not None
    expected_digest = hashlib.sha256(trace_id.encode("ascii")).hexdigest()
    expected_digests = [
        hashlib.sha256(value.encode("utf-8")).hexdigest()
        for value in sorted((trace_id, custom_trace_id))
    ]
    assert evidence["langfuse_upload_trace_digests"] == expected_digests
    assert evidence["langfuse_upload_event_ids"] == [event["id"] for event in batch]
    assert expected_digest not in evidence["langfuse_upload_event_ids"]

    other_trace_ids = [
        f"00000000-0000-4000-8000-{index:012d}" for index in range(16)
    ]
    bounded_evidence = _batch_evidence(
        [
            {
                "id": str(uuid4()),
                "type": "trace-create",
                "body": {"id": trace_id},
            }
            for trace_id in other_trace_ids
        ]
    )
    assert bounded_evidence is not None
    assert len(bounded_evidence["langfuse_upload_trace_digests"]) == 15

    monkeypatch.setenv("LITELLM_AAWM_ERROR_LOG_ENABLED", "1")
    monkeypatch.setenv("LITELLM_AAWM_ERROR_LOG_ENV", "dev")
    monkeypatch.setenv("LITELLM_AAWM_ERROR_LOG_DIR", str(tmp_path))
    handler = AawmErrorLogFileHandler()
    record = logging.LogRecord(
        name="langfuse",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg="Langfuse ingestion attempt failed",
        args=(),
        exc_info=None,
    )
    for field, value in evidence.items():
        setattr(record, field, value)
    try:
        handler.emit(record)
        handler.flush()
    finally:
        handler.close()

    persisted_line = (tmp_path / "dev-error.jsonl").read_text()
    context = json.loads(persisted_line)["context"]
    assert context["langfuse_upload_trace_digests"] == expected_digests
    assert context["langfuse_upload_event_ids"] == [event["id"] for event in batch]
    assert trace_id not in persisted_line
    assert custom_trace_id not in persisted_line
    assert generation_id not in persisted_line
    assert span_id not in persisted_line
    assert "private-trace-content" not in persisted_line
    assert "private-generation-content" not in persisted_line
    assert "private-span-content" not in persisted_line


def test_pending_ingestion_backlog_sample_is_persisted_and_throttled(
    tmp_path, monkeypatch
):
    from litellm._logging import AawmErrorLogFileHandler
    from litellm.integrations.langfuse.upload_evidence import (
        observe_langfuse_uploads,
    )

    class APIError(Exception):
        pass

    class APIErrors(Exception):
        pass

    langfuse_package = types.ModuleType("langfuse")
    langfuse_package.__path__ = []
    langfuse_request = types.ModuleType("langfuse.request")
    langfuse_request.APIError = APIError
    langfuse_request.APIErrors = APIErrors
    monkeypatch.setitem(sys.modules, "langfuse", langfuse_package)
    monkeypatch.setitem(sys.modules, "langfuse.request", langfuse_request)

    monkeypatch.setenv("LITELLM_AAWM_ERROR_LOG_ENABLED", "1")
    monkeypatch.setenv("LITELLM_AAWM_ERROR_LOG_ENV", "dev")
    monkeypatch.setenv("LITELLM_AAWM_ERROR_LOG_DIR", str(tmp_path))

    def make_manager(*, pending_count, oldest_age_minutes):
        ingestion_queue = queue.Queue(maxsize=3)
        oldest_timestamp = (
            datetime.now(timezone.utc) - timedelta(minutes=oldest_age_minutes)
        ).isoformat()
        for _ in range(pending_count):
            ingestion_queue.put(
                {
                    "id": "private-event-id-marker",
                    "input": "private-event-content-marker",
                    "timestamp": oldest_timestamp,
                },
                block=False,
            )

        manager = SimpleNamespace(
            _client=SimpleNamespace(
                batch_post=lambda *_args, **_kwargs: httpx.Response(200)
            ),
            _enabled=True,
            _ingestion_consumers=[],
            _ingestion_queue=ingestion_queue,
        )

        def add_task(event):
            if not manager._enabled:
                return None
            try:
                event["timestamp"] = datetime.now(timezone.utc).isoformat()
                manager._ingestion_queue.put(event, block=False)
            except queue.Full:
                return False
            except Exception:
                return False

        manager.add_task = add_task
        return manager

    manager = make_manager(pending_count=1, oldest_age_minutes=5)
    logger = logging.getLogger("langfuse")
    monkeypatch.setattr(logger, "level", logging.ERROR)
    monkeypatch.setattr(logger, "propagate", False)
    handler = AawmErrorLogFileHandler()
    logger.addHandler(handler)
    try:
        observe_langfuse_uploads(SimpleNamespace(task_manager=manager))

        assert manager.add_task(
            {"id": "private-event-id-marker-2", "input": "private-content-2"}
        ) is None
        assert manager.add_task(
            {"id": "private-event-id-marker-3", "input": "private-content-3"}
        ) is None
        assert manager.add_task(
            {"id": "private-event-id-marker-4", "input": "private-content-4"}
        ) is False
        other_manager = make_manager(pending_count=2, oldest_age_minutes=7)
        observe_langfuse_uploads(SimpleNamespace(task_manager=other_manager))
        assert other_manager.add_task(
            {"id": "private-event-id-marker-5", "input": "private-content-5"}
        ) is None
        handler.flush()
    finally:
        logger.removeHandler(handler)
        handler.close()

    error_log_path = tmp_path / "dev-error.jsonl"
    persisted_lines = error_log_path.read_text().splitlines()
    assert len(persisted_lines) == 2
    records = [json.loads(line) for line in persisted_lines]
    first_context, second_context = [record["context"] for record in records]
    assert first_context["source"] == "langfuse_sdk"
    assert (
        first_context["callback_phase"]
        == "sdk_background_ingestion_queue_pending"
    )
    assert first_context["failure_kind"] == (
        "degraded_langfuse_sdk_ingestion_backlog"
    )
    assert first_context["langfuse_ingestion_state"] == "pending_backlog_sample"
    assert first_context["langfuse_ingestion_queue_depth"] == 2
    assert first_context["langfuse_ingestion_oldest_age_seconds"] >= 299
    assert second_context["langfuse_ingestion_queue_depth"] == 3
    assert second_context["langfuse_ingestion_oldest_age_seconds"] >= 419
    assert first_context["langfuse_process_pid"] == os.getpid()
    assert second_context["langfuse_process_pid"] == os.getpid()
    assert records[0]["fingerprint"] == records[1]["fingerprint"]
    for persisted_line in persisted_lines:
        assert "private-event-id-marker" not in persisted_line
        assert "private-event-content-marker" not in persisted_line
        assert "private-content-" not in persisted_line


@pytest.mark.parametrize(
    "failure_kind, use_config_callback",
    [("http_rejected", False), ("timeout", False), ("timeout", True)],
)
def test_sdk_ingestion_failure_and_recovery_share_batch_identity(  # noqa: PLR0915
    failure_kind, use_config_callback,
    tmp_path, caplog, monkeypatch
):
    from langfuse._task_manager import ingestion_consumer

    from litellm._logging import AawmErrorLogFileHandler

    version = pytest.importorskip("langfuse.version")
    if Version(version.__version__).major != 2:
        pytest.skip("requires Langfuse v2 ingestion")
    sent_batches = []
    monkeypatch.setenv("LITELLM_AAWM_ERROR_LOG_ENABLED", "1")
    monkeypatch.setenv("LITELLM_AAWM_ERROR_LOG_ENV", "dev")
    monkeypatch.setenv("LITELLM_AAWM_ERROR_LOG_DIR", str(tmp_path))

    def send(request):
        if request.url.path != "/api/public/ingestion":
            return httpx.Response(200, json={"data": [{"id": "probe", "name": "Probe"}]})
        sent_batches.append([event["id"] for event in json.loads(request.content)["batch"]])
        if len(sent_batches) == 1:
            if failure_kind == "timeout":
                raise httpx.ReadTimeout("private-timeout-marker", request=request)
            return httpx.Response(503, json={"message": "private-response-marker"})
        return httpx.Response(201, json={})

    monkeypatch.setattr(ingestion_consumer.time, "sleep", lambda _: None)
    monkeypatch.setattr(litellm, "initialized_langfuse_clients", 0)
    monkeypatch.delenv("UPSTREAM_LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_MOCK", raising=False)
    monkeypatch.setenv("LANGFUSE_PROJECT_ID", "prior-project")
    monkeypatch.delenv("LANGFUSE_DEBUG", raising=False)
    monkeypatch.setenv("LANGFUSE_FLUSH_INTERVAL", "1")

    def mocked_send(self, request, **kwargs):
        # The config callback's bare Langfuse(**parameters) owns its httpx
        # client. Route its sends through the same mocked transport.
        response = send(request)
        response.request = request
        return response

    with httpx.Client(transport=httpx.MockTransport(send)) as client:
        sdk_logger = logging.getLogger("langfuse")
        existing_intake_handlers = []
        current_logger = sdk_logger
        while current_logger is not None:
            for existing_handler in current_logger.handlers[:]:
                if isinstance(existing_handler, AawmErrorLogFileHandler):
                    current_logger.removeHandler(existing_handler)
                    existing_intake_handlers.append(
                        (current_logger, existing_handler)
                    )
            current_logger = (
                current_logger.parent if current_logger.propagate else None
            )
        handler = AawmErrorLogFileHandler()
        sdk_logger.addHandler(handler)
        if use_config_callback:
            from litellm.integrations.langfuse import (
                langfuse_prompt_management as langfuse_pm,
            )

            langfuse_pm.langfuse_client_init.cache_clear()
            monkeypatch.setattr(httpx.Client, "send", mocked_send)
            integration_logger = langfuse_pm.LangfusePromptManagement(
                langfuse_public_key="pk-lf-config-probe",
                langfuse_secret="sk-lf-config-private-marker",
                langfuse_host="https://config.langfuse.invalid",
            )
        else:
            monkeypatch.setattr(
                integration, "_get_httpx_client", lambda: SimpleNamespace(client=client)
            )
            monkeypatch.setattr(integration, "should_use_langfuse_mock", lambda: False)
            integration_logger = integration.LangFuseLogger(
                langfuse_public_key="pk-lf-probe",
                langfuse_secret="sk-lf-private-marker",
                langfuse_host="https://langfuse.invalid",
            )
        try:
            with caplog.at_level("WARNING", logger="langfuse"):
                integration_logger.Langfuse.trace(id=str(uuid4()), input="private-input-marker")
                integration_logger.Langfuse.flush()
        finally:
            integration_logger.Langfuse.shutdown()
            if use_config_callback:
                langfuse_pm.langfuse_client_init.cache_clear()
            sdk_logger.removeHandler(handler)
            handler.close()
            for existing_logger, existing_handler in existing_intake_handlers:
                existing_logger.addHandler(existing_handler)

    assert len(sent_batches) == 2
    assert sent_batches[0] == sent_batches[1]
    failure, recovery = [record for record in caplog.records if hasattr(record, "langfuse_upload_batch_id")]
    assert failure.langfuse_upload_outcome == failure_kind
    assert failure.langfuse_upload_statuses == ([503] if failure_kind == "http_rejected" else [])
    assert failure.levelname == "ERROR"
    assert recovery.langfuse_upload_outcome == "accepted_after_failure"
    assert recovery.langfuse_upload_statuses == [201]
    assert recovery.levelname == "WARNING"
    assert failure.langfuse_upload_batch_id == recovery.langfuse_upload_batch_id
    assert failure.langfuse_upload_event_ids == sent_batches[0]
    assert failure.langfuse_upload_batch_size == len(sent_batches[0])
    assert "private-" not in repr([vars(failure), vars(recovery)])

    persisted_lines = (tmp_path / "dev-error.jsonl").read_text().splitlines()
    persisted = [
        json.loads(line)
        for line in persisted_lines
        if "langfuse_upload_batch_id" in json.loads(line)["context"]
    ]
    assert [record["context"]["langfuse_upload_outcome"] for record in persisted] == [
        failure_kind,
        "accepted_after_failure",
    ]
    assert [record["level"] for record in persisted] == ["ERROR", "ERROR"]
    assert persisted[0]["fingerprint"] != persisted[1]["fingerprint"]
    for record in persisted:
        assert record["context"]["langfuse_upload_batch_id"] == failure.langfuse_upload_batch_id
        assert record["context"]["langfuse_upload_event_ids"] == sent_batches[0]
        assert record["context"]["langfuse_upload_trace_digests"] == failure.langfuse_upload_trace_digests
    assert persisted[1]["context"]["langfuse_upload_statuses"] == [201]
    assert all("private-" not in line for line in persisted_lines)


def test_sdk_recovery_respects_logger_threshold(tmp_path, monkeypatch):
    from litellm._logging import AawmErrorLogFileHandler
    from litellm.integrations.langfuse.upload_evidence import observe_langfuse_uploads

    monkeypatch.setenv("LITELLM_AAWM_ERROR_LOG_ENABLED", "1")
    monkeypatch.setenv("LITELLM_AAWM_ERROR_LOG_ENV", "dev")
    monkeypatch.setenv("LITELLM_AAWM_ERROR_LOG_DIR", str(tmp_path))
    batch = [
        {
            "id": str(uuid4()),
            "type": "trace-create",
            "body": {"id": str(uuid4())},
        }
    ]
    responses = iter(
        [httpx.ReadTimeout("private-timeout-marker"), httpx.Response(201)]
    )

    def batch_post(**_kwargs):
        response = next(responses)
        if isinstance(response, Exception):
            raise response
        return response

    sdk = SimpleNamespace(
        task_manager=SimpleNamespace(
            _client=SimpleNamespace(batch_post=batch_post)
        )
    )
    sdk_logger = logging.getLogger("langfuse")
    original_level = sdk_logger.level
    existing_intake_handlers = []
    current_logger = sdk_logger
    while current_logger is not None:
        for existing_handler in current_logger.handlers[:]:
            if isinstance(existing_handler, AawmErrorLogFileHandler):
                current_logger.removeHandler(existing_handler)
                existing_intake_handlers.append((current_logger, existing_handler))
        current_logger = current_logger.parent if current_logger.propagate else None
    handler = AawmErrorLogFileHandler()
    sdk_logger.addHandler(handler)
    sdk_logger.setLevel(logging.CRITICAL)
    try:
        observe_langfuse_uploads(sdk)
        observed_batch_post = sdk.task_manager._client.batch_post
        with pytest.raises(httpx.ReadTimeout):
            observed_batch_post(batch=batch)
        assert observed_batch_post(batch=batch).status_code == 201
        handler.flush()
    finally:
        sdk_logger.removeHandler(handler)
        handler.close()
        sdk_logger.setLevel(original_level)
        for existing_logger, existing_handler in existing_intake_handlers:
            existing_logger.addHandler(existing_handler)

    assert not (tmp_path / "dev-error.jsonl").exists()


def test_sdk_terminal_failure_before_http_retains_batch_evidence(caplog, monkeypatch):
    version = pytest.importorskip("langfuse.version")
    if Version(version.__version__).major != 2:
        pytest.skip("requires Langfuse v2 ingestion")
    from langfuse._task_manager import ingestion_consumer

    paths = []

    def send(request):
        paths.append(request.url.path)
        return httpx.Response(200, json={"data": [{"id": "probe", "name": "Probe"}]})

    def fail_before_post(**_):
        raise RuntimeError("private-pre-upload-marker")

    monkeypatch.setattr(litellm, "initialized_langfuse_clients", 0)
    monkeypatch.setattr(integration, "should_use_langfuse_mock", lambda: False)
    monkeypatch.delenv("UPSTREAM_LANGFUSE_SECRET_KEY", raising=False)
    monkeypatch.setattr(ingestion_consumer, "IngestionMetadata", fail_before_post)
    with httpx.Client(transport=httpx.MockTransport(send)) as client:
        monkeypatch.setattr(integration, "_get_httpx_client", lambda: SimpleNamespace(client=client))
        logger = integration.LangFuseLogger(
            langfuse_public_key="pk-lf-probe",
            langfuse_secret="sk-lf-private-marker",
            langfuse_host="https://langfuse.invalid",
        )
        try:
            logger.Langfuse.trace(id=str(uuid4()), input="private-input-marker")
            logger.Langfuse.flush()
        finally:
            logger.Langfuse.shutdown()

    assert "/api/public/ingestion" not in paths
    record, = [
        row for row in caplog.records
        if getattr(row, "langfuse_upload_outcome", None) == "terminal_sdk_error"
    ]
    assert record.langfuse_upload_batch_size == len(record.langfuse_upload_event_ids) == 1
    assert len(record.langfuse_upload_batch_id) == 64
    assert record.langfuse_upload_exception_type == "RuntimeError"
    assert record.langfuse_upload_post_entered is False
    assert "private-" not in repr(vars(record))
