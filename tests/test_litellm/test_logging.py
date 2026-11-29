import asyncio
import io
import json
import os
import sys
import types
from typing import List

import pytest

sys.path.insert(
    0, os.path.abspath("../../..")
)  # Adds the parent directory to the system-path
import logging
import sys

import litellm
from litellm._logging import (
    ALL_LOGGERS,
    JsonFormatter,
    LangfuseSupportStringDiagnosticFilter,
    _LANGFUSE_SUPPORT_STRING,
    _initialize_loggers_with_handler,
    _turn_on_json,
    clear_langfuse_enqueue_size_audits,
    clear_langfuse_support_string_coalesce_state,
    record_langfuse_enqueue_size_audit,
    verbose_logger,
    verbose_proxy_logger,
    verbose_router_logger,
)
from litellm.integrations.custom_logger import CustomLogger
from litellm.types.utils import StandardLoggingPayload


class CacheHitCustomLogger(CustomLogger):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.logged_standard_logging_payloads: List[StandardLoggingPayload] = []

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        standard_logging_payload = kwargs.get("standard_logging_object", None)
        if standard_logging_payload:
            self.logged_standard_logging_payloads.append(standard_logging_payload)


def test_json_mode_emits_one_record_per_logger(capfd):
    # Turn on JSON logging
    _turn_on_json()
    # Make sure our loggers will emit INFO-level records
    for lg in (verbose_logger, verbose_router_logger, verbose_proxy_logger):
        lg.setLevel(logging.INFO)

    # Log one message from each logger at different levels
    verbose_logger.info("first info")
    verbose_router_logger.info("second info from router")
    verbose_proxy_logger.info("third info from proxy")

    # Capture stdout
    out, err = capfd.readouterr()
    assert out == ""
    lines = [line for line in err.splitlines() if line.strip()]

    # Expect exactly three JSON lines
    assert len(lines) == 3, f"got {len(lines)} lines, want 3: {lines!r}"

    # Each line must be valid JSON with the required fields
    for line in lines:
        obj = json.loads(line)
        assert "message" in obj, "`message` key missing"
        assert "level" in obj, "`level` key missing"
        assert "timestamp" in obj, "`timestamp` key missing"


def test_json_formatter_parses_embedded_json_message():
    """
    Test that JsonFormatter parses embedded JSON in the message field and promotes
    sub-fields to first-class JSON properties for downstream querying.
    """
    formatter = JsonFormatter()
    record = logging.LogRecord(
        name="LiteLLM",
        level=logging.DEBUG,
        pathname="",
        lineno=0,
        msg='{"event": "giveup", "exception": "Connection failed", "model_name": "gpt-4"}',
        args=(),
        exc_info=None,
    )
    output = formatter.format(record)
    obj = json.loads(output)
    # Standard fields preserved
    assert "message" in obj
    assert obj["level"] == "DEBUG"
    assert "timestamp" in obj
    # Embedded JSON fields promoted to top-level for querying
    assert obj["event"] == "giveup"
    assert obj["exception"] == "Connection failed"
    assert obj["model_name"] == "gpt-4"


def test_json_formatter_includes_extra_attributes():
    """
    Test that JsonFormatter includes extra attributes from logger.debug("msg", extra={...}).
    """
    formatter = JsonFormatter()
    record = logging.LogRecord(
        name="LiteLLM",
        level=logging.DEBUG,
        pathname="",
        lineno=0,
        msg="POST Request Sent from LiteLLM",
        args=(),
        exc_info=None,
    )
    record.api_base = "https://api.openai.com"
    record.authorization = "Bearer sk-***"
    output = formatter.format(record)
    obj = json.loads(output)
    assert obj["message"] == "POST Request Sent from LiteLLM"
    assert obj["api_base"] == "https://api.openai.com"
    assert obj["authorization"] == "Bearer sk-***"


def test_json_formatter_plain_message_unchanged():
    """
    Test that non-JSON messages are passed through as-is in the message field.
    """
    formatter = JsonFormatter()
    record = logging.LogRecord(
        name="LiteLLM",
        level=logging.INFO,
        pathname="",
        lineno=0,
        msg="Cache hit!",
        args=(),
        exc_info=None,
    )
    output = formatter.format(record)
    obj = json.loads(output)
    assert obj["message"] == "Cache hit!"
    assert "event" not in obj
    assert "exception" not in obj


def test_json_formatter_includes_logger_name():
    formatter = JsonFormatter()
    record = logging.LogRecord(
        name="LiteLLM Router",
        level=logging.INFO,
        pathname="",
        lineno=0,
        msg="Cache hit!",
        args=(),
        exc_info=None,
    )
    output = formatter.format(record)
    obj = json.loads(output)
    assert obj["logger"] == "LiteLLM Router"


def test_json_formatter_adds_langfuse_support_string_diagnostics():
    clear_langfuse_enqueue_size_audits()
    formatter = JsonFormatter()
    record = logging.LogRecord(
        name="langfuse",
        level=logging.ERROR,
        pathname="",
        lineno=0,
        msg=_LANGFUSE_SUPPORT_STRING,
        args=(),
        exc_info=None,
    )
    output = formatter.format(record)
    obj = json.loads(output)
    assert obj["logger"] == "langfuse"
    assert obj["message"] == _LANGFUSE_SUPPORT_STRING
    assert obj["source"] == "langfuse_sdk"
    assert obj["callback_name"] == "langfuse"
    assert obj["callback_phase"] == "sdk_background_ingestion_upload"
    assert obj["langfuse_support_string"] is True
    assert obj["langfuse_sdk_background_ingestion_failure"] is True
    assert obj["langfuse_failure_class"] == (
        "langfuse_sdk_background_ingestion_upload_failure"
    )
    assert obj["failure_kind"] == "degraded_langfuse_sdk_background_ingestion"
    assert obj["langfuse_payload_size_state"] == (
        "enqueued_but_sdk_failed_no_recent_audit"
    )
    assert "recommended_operator_action" in obj
    assert "Telemetry-only Langfuse SDK background upload failed" in obj[
        "recommended_operator_action"
    ]


def test_langfuse_support_string_filter_preserves_message_for_plain_formatter():
    log_filter = LangfuseSupportStringDiagnosticFilter()
    record = logging.LogRecord(
        name="langfuse",
        level=logging.ERROR,
        pathname="",
        lineno=0,
        msg=_LANGFUSE_SUPPORT_STRING,
        args=(),
        exc_info=None,
    )
    plain_formatter = logging.Formatter("%(message)s")

    assert log_filter.filter(record) is True
    assert record.getMessage() == _LANGFUSE_SUPPORT_STRING
    assert plain_formatter.format(record) == _LANGFUSE_SUPPORT_STRING


def test_initialize_loggers_routes_langfuse_support_string_diagnostics(
    monkeypatch, tmp_path
):
    original_success_callback = litellm.success_callback.copy()
    original_failure_callback = litellm.failure_callback.copy()
    langfuse_logger = logging.getLogger("langfuse")
    original_handlers = langfuse_logger.handlers[:]
    original_filters = langfuse_logger.filters[:]
    original_propagate = langfuse_logger.propagate
    original_level = langfuse_logger.level
    stream = io.StringIO()
    test_handler = logging.StreamHandler(stream)
    test_handler.setFormatter(JsonFormatter())

    try:
        clear_langfuse_enqueue_size_audits()
        monkeypatch.setenv("LITELLM_AAWM_ERROR_LOG_ENABLED", "1")
        monkeypatch.setenv("LITELLM_AAWM_ERROR_LOG_ENV", "dev")
        monkeypatch.setenv("LITELLM_AAWM_ERROR_LOG_DIR", str(tmp_path))
        litellm.success_callback = ["langfuse"]
        litellm.failure_callback = []
        _initialize_loggers_with_handler(test_handler)

        langfuse_logger.error(_LANGFUSE_SUPPORT_STRING)

        output = stream.getvalue().strip()
        obj = json.loads(output)
        assert obj["logger"] == "langfuse"
        assert obj["message"] == _LANGFUSE_SUPPORT_STRING
        assert obj["source"] == "langfuse_sdk"
        assert obj["callback_phase"] == "sdk_background_ingestion_upload"
        assert obj["langfuse_support_string"] is True
        assert obj["langfuse_failure_class"] == (
            "langfuse_sdk_background_ingestion_upload_failure"
        )

        from litellm._logging import flush_aawm_error_log_handlers

        flush_aawm_error_log_handlers()
        error_log_path = tmp_path / "dev-error.jsonl"
        error_record = json.loads(error_log_path.read_text().strip())
        assert error_record["logger"] == "langfuse"
        assert error_record["message"] == _LANGFUSE_SUPPORT_STRING
        assert error_record["context"]["source"] == "langfuse_sdk"
        assert (
            error_record["context"]["callback_phase"]
            == "sdk_background_ingestion_upload"
        )
        assert (
            error_record["context"]["langfuse_failure_class"]
            == "langfuse_sdk_background_ingestion_upload_failure"
        )
        assert error_record["context"]["failure_kind"] == (
            "degraded_langfuse_sdk_background_ingestion"
        )
        assert error_record["context"]["langfuse_payload_size_state"] == (
            "enqueued_but_sdk_failed_no_recent_audit"
        )
    finally:
        litellm.success_callback = original_success_callback
        litellm.failure_callback = original_failure_callback
        langfuse_logger.handlers = original_handlers
        langfuse_logger.filters = original_filters
        langfuse_logger.propagate = original_propagate
        langfuse_logger.setLevel(original_level)




def test_json_formatter_adds_langfuse_support_string_diagnostics_with_recent_audit():
    clear_langfuse_enqueue_size_audits()
    record_langfuse_enqueue_size_audit(
        {
            "trace_id": "trace-over",
            "generation_id": "generation-over",
            "generation_name": "aawm.large",
            "model": "gpt-test",
            "call_type": "completion",
            "total_size_bytes": 1_100_000,
            "max_event_size_bytes": 1_000_000,
            "warning_threshold_bytes": 900_000,
            "event_fit_failed": False,
        }
    )
    formatter = JsonFormatter()
    record = logging.LogRecord(
        name="langfuse",
        level=logging.ERROR,
        pathname="",
        lineno=0,
        msg=_LANGFUSE_SUPPORT_STRING,
        args=(),
        exc_info=None,
    )
    output = formatter.format(record)
    obj = json.loads(output)
    assert obj["langfuse_payload_size_state"] == "over_limit_before_enqueue"
    assert obj["trace_id"] == "trace-over"
    assert obj["langfuse_generation_id"] == "generation-over"
    assert obj["langfuse_total_size_bytes"] == 1_100_000
    assert obj["langfuse_max_event_size_bytes"] == 1_000_000
    assert "oversized event" in obj["recommended_operator_action"]


def test_aawm_error_log_includes_langfuse_support_string_context(tmp_path, monkeypatch):
    clear_langfuse_enqueue_size_audits()
    record_langfuse_enqueue_size_audit(
        {
            "trace_id": "trace-near",
            "generation_id": "generation-near",
            "generation_name": "aawm.near",
            "model": "gpt-test",
            "call_type": "completion",
            "total_size_bytes": 950_000,
            "max_event_size_bytes": 1_000_000,
            "warning_threshold_bytes": 900_000,
            "event_fit_failed": False,
        }
    )
    monkeypatch.setenv("LITELLM_AAWM_ERROR_LOG_ENABLED", "1")
    monkeypatch.setenv("LITELLM_AAWM_ERROR_LOG_ENV", "dev")
    monkeypatch.setenv("LITELLM_AAWM_ERROR_LOG_DIR", str(tmp_path))

    from litellm._logging import AawmErrorLogFileHandler

    handler = AawmErrorLogFileHandler()
    record = logging.LogRecord(
        name="langfuse",
        level=logging.ERROR,
        pathname="/private/site-packages/langfuse/parse_error.py",
        lineno=73,
        msg=_LANGFUSE_SUPPORT_STRING,
        args=(),
        exc_info=None,
        func="handle_exception",
    )
    def handle_exception():
        private_local = "private local sentinel"
        assert private_local
        raise ValueError("private exception sentinel")

    sdk_frame = types.FunctionType(
        handle_exception.__code__,
        {"__name__": "langfuse.parse_error", "__builtins__": __builtins__},
    )
    try:
        sdk_frame()
    except ValueError:
        # Match Langfuse's logger call inside an except block without exc_info.
        handler.emit(record)
    handler.flush()

    error_log_path = tmp_path / "dev-error.jsonl"
    persisted_line = error_log_path.read_text().strip()
    error_record = json.loads(persisted_line)
    context = error_record["context"]
    assert error_record["message"] == _LANGFUSE_SUPPORT_STRING
    assert error_record["traceback"] is None
    assert error_record["context"]["source"] == "langfuse_sdk"
    assert error_record["context"]["callback_phase"] == "sdk_background_ingestion_upload"
    assert (
        error_record["context"]["langfuse_failure_class"]
        == "langfuse_sdk_background_ingestion_upload_failure"
    )
    assert error_record["context"]["failure_kind"] == (
        "degraded_langfuse_sdk_background_ingestion"
    )
    assert error_record["context"]["langfuse_payload_size_state"] == (
        "near_limit_before_enqueue"
    )
    assert error_record["context"]["trace_id"] == "trace-near"
    assert error_record["context"]["langfuse_generation_id"] == "generation-near"
    assert error_record["context"]["langfuse_total_size_bytes"] == 950_000
    assert context["langfuse_sdk_emitter"] == "parse_error.handle_exception"
    assert context["langfuse_sdk_emitter_line"] == 73
    assert context["langfuse_sdk_exception_type"] == "ValueError"
    assert context["langfuse_sdk_exception_frame"] == (
        "langfuse.parse_error.handle_exception"
    )
    assert context["langfuse_sdk_exception_line"] > 0
    assert "/private/site-packages" not in persisted_line
    assert "private exception sentinel" not in persisted_line
    assert "private local sentinel" not in persisted_line



def test_aawm_error_log_coalesces_duplicate_langfuse_support_string_rows(
    tmp_path, monkeypatch
):
    clear_langfuse_enqueue_size_audits()
    clear_langfuse_support_string_coalesce_state()
    record_langfuse_enqueue_size_audit(
        {
            "trace_id": "trace-coalesce",
            "generation_id": "generation-coalesce",
            "generation_name": "aawm.coalesce",
            "model": "gpt-test",
            "call_type": "completion",
            "total_size_bytes": 950_000,
            "max_event_size_bytes": 1_000_000,
            "warning_threshold_bytes": 900_000,
            "event_fit_failed": False,
        }
    )
    monkeypatch.setenv("LITELLM_AAWM_ERROR_LOG_ENABLED", "1")
    monkeypatch.setenv("LITELLM_AAWM_ERROR_LOG_ENV", "dev")
    monkeypatch.setenv("LITELLM_AAWM_ERROR_LOG_DIR", str(tmp_path))
    monkeypatch.setenv(
        "LITELLM_AAWM_ERROR_LOG_LANGFUSE_SUPPORT_STRING_COALESCE_TTL_SECONDS",
        "300",
    )

    from litellm._logging import AawmErrorLogFileHandler

    handler = AawmErrorLogFileHandler()
    record = logging.LogRecord(
        name="langfuse",
        level=logging.ERROR,
        pathname="",
        lineno=0,
        msg=_LANGFUSE_SUPPORT_STRING,
        args=(),
        exc_info=None,
    )
    handler.emit(record)
    # Provenance must not split a repeated support-string row's coalesce key.
    record.langfuse_sdk_emitter = "worker.handle_exception"
    record.langfuse_sdk_emitter_line = 91
    record.langfuse_sdk_exception_type = "RuntimeError"
    record.langfuse_sdk_exception_frame = "langfuse.worker.handle_exception"
    record.langfuse_sdk_exception_line = 92
    handler.emit(record)
    handler.flush()

    error_log_path = tmp_path / "dev-error.jsonl"
    lines = [line for line in error_log_path.read_text().splitlines() if line.strip()]
    assert len(lines) == 1
    error_record = json.loads(lines[0])
    assert error_record["context"]["trace_id"] == "trace-coalesce"
    assert error_record["context"]["langfuse_generation_id"] == "generation-coalesce"


def test_aawm_error_log_still_appends_non_langfuse_errors(tmp_path, monkeypatch):
    clear_langfuse_support_string_coalesce_state()
    monkeypatch.setenv("LITELLM_AAWM_ERROR_LOG_ENABLED", "1")
    monkeypatch.setenv("LITELLM_AAWM_ERROR_LOG_ENV", "dev")
    monkeypatch.setenv("LITELLM_AAWM_ERROR_LOG_DIR", str(tmp_path))

    from litellm._logging import AawmErrorLogFileHandler

    handler = AawmErrorLogFileHandler()
    record = logging.LogRecord(
        name="LiteLLM",
        level=logging.ERROR,
        pathname="",
        lineno=0,
        msg="provider exploded",
        args=(),
        exc_info=None,
    )
    handler.emit(record)
    handler.emit(record)
    handler.flush()

    error_log_path = tmp_path / "dev-error.jsonl"
    lines = [line for line in error_log_path.read_text().splitlines() if line.strip()]
    assert len(lines) == 2


def test_aawm_error_log_reopens_langfuse_support_string_after_ttl(
    tmp_path, monkeypatch
):
    clear_langfuse_enqueue_size_audits()
    clear_langfuse_support_string_coalesce_state()
    record_langfuse_enqueue_size_audit(
        {
            "trace_id": "trace-ttl",
            "generation_id": "generation-ttl",
            "generation_name": "aawm.ttl",
            "model": "gpt-test",
            "call_type": "completion",
            "total_size_bytes": 950_000,
            "max_event_size_bytes": 1_000_000,
            "warning_threshold_bytes": 900_000,
            "event_fit_failed": False,
        }
    )
    monkeypatch.setenv("LITELLM_AAWM_ERROR_LOG_ENABLED", "1")
    monkeypatch.setenv("LITELLM_AAWM_ERROR_LOG_ENV", "dev")
    monkeypatch.setenv("LITELLM_AAWM_ERROR_LOG_DIR", str(tmp_path))
    monkeypatch.setenv(
        "LITELLM_AAWM_ERROR_LOG_LANGFUSE_SUPPORT_STRING_COALESCE_TTL_SECONDS",
        "1",
    )

    from litellm._logging import AawmErrorLogFileHandler

    handler = AawmErrorLogFileHandler()
    record = logging.LogRecord(
        name="langfuse",
        level=logging.ERROR,
        pathname="",
        lineno=0,
        msg=_LANGFUSE_SUPPORT_STRING,
        args=(),
        exc_info=None,
    )
    handler.emit(record)
    import time

    time.sleep(1.1)
    handler.emit(record)
    handler.flush()

    error_log_path = tmp_path / "dev-error.jsonl"
    lines = [line for line in error_log_path.read_text().splitlines() if line.strip()]
    assert len(lines) == 2
def test_json_formatter_parses_embedded_python_dict_repr():
    """
    Test that JsonFormatter parses Python dict repr (str/deployment) embedded in
    plain text, e.g. from get_available_deployment logs.
    Reproduces Roni's reported case.
    """
    formatter = JsonFormatter()
    msg = (
        "get_available_deployment for model: text-embedding-3-large, "
        "Selected deployment: {'model_name': 'text-embedding-3-large', "
        "'litellm_params': {'api_key': 'sk**********', 'tpm': 1000000, 'rpm': 2000, "
        "'use_in_pass_through': False, 'use_litellm_proxy': False, "
        "'merge_reasoning_content_in_choices': False, 'model': 'text-embedding-3-large'}, "
        "'model_info': {'id': 'a624b057aec64ada48311', 'db_model': False}} "
        "for model: text-embedding-3-large"
    )
    record = logging.LogRecord(
        name="LiteLLM Router",
        level=logging.INFO,
        pathname="",
        lineno=0,
        msg=msg,
        args=(),
        exc_info=None,
    )
    output = formatter.format(record)
    obj = json.loads(output)
    assert "message" in obj
    assert obj["level"] == "INFO"
    # Python dict parsed and promoted to first-class properties
    assert obj["model_name"] == "text-embedding-3-large"
    assert "litellm_params" in obj
    assert obj["litellm_params"]["api_key"] == "sk**********"
    assert obj["litellm_params"]["tpm"] == 1000000
    assert obj["litellm_params"]["use_in_pass_through"] is False
    assert "model_info" in obj
    assert obj["model_info"]["id"] == "a624b057aec64ada48311"
    assert obj["model_info"]["db_model"] is False


def test_initialize_loggers_with_handler_sets_propagate_false():
    """
    Test that the initialize_loggers_with_handler function sets propagate to False for all loggers
    """
    # Initialize loggers with the test handler
    _initialize_loggers_with_handler(logging.StreamHandler())

    # Check that propagate is set to False for all loggers
    for logger in ALL_LOGGERS:
        assert (
            logger.propagate is False
        ), f"Logger {logger.name} has propagate set to {logger.propagate}, expected False"


@pytest.mark.asyncio
async def test_cache_hit_includes_custom_llm_provider():
    """
    Test that when there's a cache hit, the standard logging payload includes the custom_llm_provider
    """
    # Set up caching and custom logger
    litellm.cache = litellm.Cache()
    test_custom_logger = CacheHitCustomLogger()
    original_callbacks = litellm.callbacks.copy() if litellm.callbacks else []
    litellm.callbacks = [test_custom_logger]

    try:
        # First call - should be a cache miss
        await litellm.acompletion(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "test cache hit message"}],
            mock_response="test response",
            caching=True,
        )

        # Wait for logging to complete
        await asyncio.sleep(0.5)

        # Second identical call - should be a cache hit
        await litellm.acompletion(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "test cache hit message"}],
            mock_response="test response",
            caching=True,
        )

        # Wait for logging to complete
        await asyncio.sleep(0.5)

        # Verify we have logged events
        assert (
            len(test_custom_logger.logged_standard_logging_payloads) >= 2
        ), f"Expected at least 2 logged events, got {len(test_custom_logger.logged_standard_logging_payloads)}"

        # Find the cache hit event (should be the second call)
        cache_hit_payload = None
        for payload in test_custom_logger.logged_standard_logging_payloads:
            if payload.get("cache_hit") is True:
                cache_hit_payload = payload
                break

        # Verify cache hit event was found
        assert (
            cache_hit_payload is not None
        ), "No cache hit event found in logged payloads"

        # Verify custom_llm_provider is included in the cache hit payload
        assert (
            "custom_llm_provider" in cache_hit_payload
        ), "custom_llm_provider missing from cache hit standard logging payload"

        # Verify custom_llm_provider has a valid value (should be "openai" for gpt-3.5-turbo)
        custom_llm_provider = cache_hit_payload["custom_llm_provider"]
        assert (
            custom_llm_provider is not None and custom_llm_provider != ""
        ), f"custom_llm_provider should not be None or empty, got: {custom_llm_provider}"

    finally:
        # Clean up
        litellm.callbacks = original_callbacks
        litellm.cache = None
