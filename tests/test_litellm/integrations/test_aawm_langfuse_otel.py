"""Exercise the callback on the OTLP wire without a running proxy or credentials."""

import gzip
import hashlib
import json
import logging
from datetime import datetime, timezone
from unittest.mock import Mock

import httpx
import pytest

from litellm.integrations.langfuse.aawm_otel import OtlpLangfuse, otlp_span_id, otlp_trace_id
from litellm.integrations.langfuse.langfuse import LangFuseLogger

TRACE = "ee7fe928-5b4a-4711-b234-276bec9ea960"
START = datetime(2026, 12, 20, 1, 2, 3, 123456, tzinfo=timezone.utc)


def exporter(handler):
    return OtlpLangfuse(
        Mock(),
        host="https://langfuse.invalid/",
        public_key="public",
        secret_key="private",
        httpx_client=httpx.Client(transport=httpx.MockTransport(handler)),
        flush_interval=20,
    )


RECEIPT_LOGGER = "litellm.proxy.aawm_route_rollup_observation"


@pytest.fixture
def receipt_channel(caplog):
    # This runtime logger does not propagate; attach capture directly so the
    # test sees exactly what the Docker log handler receives.
    logger = logging.getLogger(RECEIPT_LOGGER)
    logger.addHandler(caplog.handler)
    try:
        yield caplog
    finally:
        logger.removeHandler(caplog.handler)


def receipt_records(caplog, outcome):
    return [
        r
        for r in caplog.records
        if r.name == RECEIPT_LOGGER and json.loads(r.getMessage()).get("langfuse_upload_outcome") == outcome
    ]


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def send(logger, **extra):
    logger._log_langfuse_v2(
        user_id="operator",
        metadata={
            "trace_id": TRACE,
            "generation_id": "original-generation",
            "tags": ["alpha", "test"],
            "session_id": "session",
            "repository": "repo",
            "langfuse_spans": [{"name": "cache", "metadata": {"cached": 3}}],
            **extra,
        },
        litellm_params={},
        input={"prompt": "only-once"},
        output="response",
        start_time=START,
        end_time=START,
        kwargs={
            "call_type": "responses",
            "model": "test-model",
            "response_cost": 0.02,
            "standard_logging_object": {"metadata": {}, "prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11},
        },
        optional_params={},
        response_obj=None,
        level="DEFAULT",
        litellm_call_id="original-call",
    )


def test_logger_preserves_identity_content_cost_and_diagnostic_links(monkeypatch):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={})

    logger = LangFuseLogger.__new__(LangFuseLogger)
    logger.langfuse_sdk_version = "2.59.7"
    monkeypatch.setattr(logger, "_supports_prompt", lambda: False)
    logger.Langfuse = exporter(handler)
    try:
        send(logger)
        send(
            logger,
            existing_trace_id=TRACE,
            generation_id="next",
            parent_observation_id="original-generation",
            mask_input=True,
            mask_output=True,
        )
        logger.Langfuse.flush()
    finally:
        logger.Langfuse.shutdown()
    assert len(requests) == 1
    request = requests[0]
    assert request.url.path == "/api/public/otel/v1/traces"
    assert request.headers["x-langfuse-ingestion-version"] == "4"
    raw = gzip.decompress(request.content)
    assert raw.count(b"only-once") == 1
    root, child, continuation, diagnostic = json.loads(raw)["resourceSpans"][0]["scopeSpans"][0]["spans"]
    assert root["traceId"] == TRACE.replace("-", "") == child["traceId"]
    assert root["spanId"] == otlp_span_id(TRACE, "original-generation")
    assert root["spanId"] == child["parentSpanId"] == continuation["parentSpanId"]
    assert diagnostic["parentSpanId"] == continuation["spanId"]
    assert child["spanId"] != diagnostic["spanId"]
    assert root["startTimeUnixNano"].endswith("123456000")
    attrs = {a["key"]: a["value"] for a in root["attributes"]}
    meta = json.loads(attrs["langfuse.observation.metadata"]["stringValue"])
    assert meta["aawm_original_trace_id"] == TRACE
    assert meta["aawm_original_generation_id"] == "original-generation"
    assert meta["litellm_call_id"] == "original-call"
    assert attrs["session.id"]["stringValue"] == "session"
    assert json.loads(attrs["langfuse.observation.usage_details"]["stringValue"])["total"] == 11
    assert json.loads(attrs["langfuse.observation.cost_details"]["stringValue"])["total"] == 0.02
    masked = {a["key"]: a["value"] for a in continuation["attributes"]}
    assert masked["session.id"]["stringValue"] == "session"
    for key in ("input", "output"):
        assert masked["langfuse.observation." + key]["stringValue"] == "redacted-by-litellm"


def test_arbitrary_ids_are_deterministic_and_trace_scoped():
    trace = otlp_trace_id("session/turn")
    assert len(trace) == 32 and int(trace, 16)
    first = otlp_span_id("session/turn", "attempt")
    assert len(first) == 16 and int(first, 16)
    assert otlp_span_id(trace, "attempt") == first == otlp_span_id(trace, first)
    assert first != otlp_span_id("another", "attempt")
    assert int(otlp_trace_id("0" * 32), 16) and int(otlp_span_id(trace, "0" * 16), 16)


@pytest.mark.parametrize(
    "code,body",
    [
        (200, {"partialSuccess": {"rejectedSpans": "1", "errorMessage": "private response"}}),
        (207, {"errors": [{"message": "private response"}]}),
        (200, {"errors": [{"message": "private response"}]}),
    ],
)
def test_shutdown_retries_transient_error_without_replaying_partial_rejection(code, body, caplog):
    attempts = []

    def handler(request):
        attempts.append(request.content)
        if len(attempts) == 1:
            return httpx.Response(503)
        return httpx.Response(code, json=body)

    client = exporter(handler)
    with caplog.at_level(logging.ERROR, logger="langfuse"):
        client.trace(id=TRACE).generation(name="generation", id="original", input="sensitive input", start_time=START)
        client.shutdown()
    assert len(attempts) == 2 and attempts[0] == attempts[1]
    assert "delivery failed" in caplog.text
    assert "private response" not in caplog.text and "sensitive input" not in caplog.text and TRACE not in caplog.text


@pytest.mark.parametrize("recovers", [True, False])
def test_web_restart_retries_unconnected_batch_with_a_finite_budget(monkeypatch, caplog, recovers):
    delays = []
    attempts = []

    def receive(request):
        attempts.append(request.content)
        if recovers and sum(delays) >= 30:
            return httpx.Response(200, json={})
        raise httpx.ConnectError("private failure")

    monkeypatch.setattr("litellm.integrations.langfuse.aawm_otel.time.sleep", delays.append)
    client = exporter(receive)
    with caplog.at_level(logging.ERROR, logger="langfuse"):
        client.trace(id=TRACE).generation(name="test", input="sensitive", start_time=START)
        client.flush()
        client.shutdown()
    assert 30 <= sum(delays) <= 65
    assert len(set(attempts)) == 1
    assert ("delivery failed" in caplog.text) is not recovers
    assert "private failure" not in caplog.text and "sensitive" not in caplog.text


def test_failure_has_distinct_attempt_identity_and_redacted_status():
    bodies = []

    def receive(request):
        bodies.append(gzip.decompress(request.content))
        return httpx.Response(200, json={})

    client = exporter(receive)
    for offset, duration in ((1, 2), (1, 26), (2, 5)):
        trace = client.trace(id=TRACE)
        trace.span(name="diagnostic", start_time=START, end_time=START)
        trace.generation(
            name="failed",
            level="ERROR",
            output="upstream 429 Authorization: Bearer private-value",
            status_message="upstream 429 Authorization: Bearer private-value",
            start_time=START.replace(second=offset),
            end_time=START.replace(second=offset, microsecond=START.microsecond + duration * 1000),
            metadata={"litellm_call_id": "same-call"},
        )
    client.shutdown()
    assert b"private-value" not in bodies[0]
    spans = json.loads(bodies[0])["resourceSpans"][0]["scopeSpans"][0]["spans"]
    assert len(spans) == 4
    attempts = spans[::2]
    assert [s["parentSpanId"] for s in spans[1::2]] == [s["spanId"] for s in attempts]
    assert int(attempts[0]["endTimeUnixNano"]) - int(attempts[0]["startTimeUnixNano"]) == 26_000_000
    assert attempts[0]["spanId"] != attempts[1]["spanId"]
    assert all(a["status"]["code"] == 2 for a in attempts)
    assert b"upstream 429" in bodies[0]


def test_failed_generation_exports_nested_tuple_key_metadata():
    bodies = []

    def receive(request):
        bodies.append(gzip.decompress(request.content))
        return httpx.Response(200, json={})

    client = exporter(receive)
    client.trace(id=TRACE).generation(
        name="failed",
        level="ERROR",
        output="upstream 429 Authorization: Bearer private-value",
        start_time=START,
        metadata={
            "litellm_call_id": "failed-call",
            "hidden_params": {
                "attempts": {("model", "provider"): {"status": 429}},
                "history": [{("model", "provider"): "retry"}],
                "valid": {None: "null", True: "true", 2: "int"},
            },
        },
    )
    client.shutdown()
    assert len(bodies) == 1
    assert b"private-value" not in bodies[0]
    span = json.loads(bodies[0])["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
    assert span["status"]["code"] == 2
    attrs = {a["key"]: a["value"] for a in span["attributes"]}
    metadata = json.loads(attrs["langfuse.observation.metadata"]["stringValue"])
    assert metadata["hidden_params"]["attempts"]["('model', 'provider')"]["status"] == 429
    assert metadata["hidden_params"]["history"] == [{"('model', 'provider')": "retry"}]
    assert metadata["hidden_params"]["valid"] == {"null": "null", "true": "true", "2": "int"}


def test_generation_exports_shared_and_circular_references_without_losing_sibling_metadata():
    bodies = []

    def receive(request):
        bodies.append(gzip.decompress(request.content))
        return httpx.Response(200, json={})

    client = exporter(receive)
    shared = {"model": "test-model", "status": 429}
    circular = {"attempts": [shared, shared]}
    circular["attempts"].append({"parent": circular})
    client.trace(id=TRACE).generation(
        name="failed",
        level="ERROR",
        output="upstream 429 Authorization: Bearer private-value",
        start_time=START,
        metadata={
            "litellm_call_id": "failed-call",
            "hidden_params": {("model", "provider"): circular, "sibling": {"kept": True}},
        },
        model_parameters={"temperature": 0.5, "shared": shared},
    )
    client.shutdown()
    assert len(bodies) == 1
    assert b"private-value" not in bodies[0]
    spans = json.loads(bodies[0])["resourceSpans"][0]["scopeSpans"][0]["spans"]
    assert len(spans) == 1
    attrs = {a["key"]: a["value"] for a in spans[0]["attributes"]}
    metadata = json.loads(attrs["langfuse.observation.metadata"]["stringValue"])
    hidden = metadata["hidden_params"]
    attempts = hidden["('model', 'provider')"]["attempts"]
    assert attempts[0] == attempts[1] == shared
    assert attempts[2] == {"parent": "[circular reference]"}
    assert hidden["sibling"] == {"kept": True}
    assert metadata["litellm_call_id"] == "failed-call"
    parameters = json.loads(attrs["langfuse.observation.model.parameters"]["stringValue"])
    assert parameters["temperature"] == 0.5
    assert parameters["shared"] == shared


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_generation_still_rejects_non_finite_attribute_values(value):
    bodies = []

    def receive(request):
        bodies.append(request.content)
        return httpx.Response(200, json={})

    client = exporter(receive)
    with pytest.raises(ValueError, match="Out of range float values are not JSON compliant"):
        client.trace(id=TRACE).generation(
            name="failed",
            level="ERROR",
            start_time=START,
            metadata={"litellm_call_id": "failed-call", "usage": {"total": value}},
        )
    client.shutdown()
    assert bodies == []


def test_registered_proxy_callback_selects_transport_after_prompt_initialization(monkeypatch):
    import asyncio
    import sys
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from litellm.integrations.langfuse import langfuse, langfuse_prompt_management

    sdk = MagicMock()
    sdk.version.__version__ = "2.59.7"
    monkeypatch.setitem(sys.modules, "langfuse", sdk)
    requests = []

    def receive(request):
        requests.append(request)
        return httpx.Response(200, json={})

    http = httpx.Client(transport=httpx.MockTransport(receive))
    monkeypatch.setattr(langfuse, "_get_httpx_client", lambda: SimpleNamespace(client=http))
    monkeypatch.setattr(LangFuseLogger, "_supports_prompt", lambda self: False)
    monkeypatch.delenv("AAWM_LANGFUSE_OTLP", raising=False)
    callback = langfuse_prompt_management.LangfusePromptManagement
    args = ("fixture-public", "fixture-private", "https://langfuse.invalid")
    cache = langfuse_prompt_management.langfuse_client_init
    cache.cache_clear()
    original = callback(*args)
    monkeypatch.setenv("AAWM_LANGFUSE_OTLP", "1")
    active = callback(*args)
    try:
        assert callback(*args).Langfuse is active.Langfuse
        asyncio.run(
            active.async_log_failure_event(
                {
                    "model": "test",
                    "call_type": "completion",
                    "litellm_call_id": TRACE,
                    "litellm_params": {"metadata": {"aawm_route_rollup_context": {"session_id": "error-session"}}},
                    "exception": "fixture failure",
                },
                None,
                START,
                START,
            )
        )
        active.Langfuse.flush()
        assert [r.url.path for r in requests] == ["/api/public/otel/v1/traces"]
        raw = gzip.decompress(requests[0].content)
        assert b"fixture failure" in raw
        failed = json.loads(raw)["resourceSpans"][0]["scopeSpans"][0]["spans"][0]
        attrs = {item["key"]: item["value"] for item in failed["attributes"]}
        assert attrs["session.id"]["stringValue"] == "error-session"
        monkeypatch.delenv("AAWM_LANGFUSE_OTLP")
        assert callback(*args).Langfuse is original.Langfuse
    finally:
        active.Langfuse.shutdown()
        cache.cache_clear()
        http.close()


def test_stalled_upload_drains_compressible_backlog_without_oversizing_batches(monkeypatch):
    from threading import Event

    from litellm.integrations.langfuse import aawm_otel

    monkeypatch.setattr(aawm_otel, "_MAX_PENDING_BYTES", 32 * 1024)
    monkeypatch.setattr(aawm_otel, "_MAX_BATCH_BYTES", 8 * 1024)
    monkeypatch.setenv("LANGFUSE_FLUSH_AT", "4")
    blocked, release = Event(), Event()
    received = []

    def receive(request):
        spans = json.loads(gzip.decompress(request.content))["resourceSpans"][0]["scopeSpans"][0]["spans"]
        received.append([s["spanId"] for s in spans])
        if len(received) == 1:
            blocked.set()
            assert release.wait(10)
        return httpx.Response(200, json={})

    client = exporter(receive)
    try:
        for index in range(17):
            client.trace(id=TRACE).generation(name="generation", id=str(index), input="x" * 5000, start_time=START)
            if index == 1:
                assert blocked.wait(10)
    finally:
        release.set()
        client.shutdown()
    assert received == [[otlp_span_id(TRACE, str(index))] for index in range(17)]


def test_accepted_batch_receipt_is_info_only_and_contains_normalized_digests(caplog, receipt_channel):
    from litellm._logging import AawmErrorLogFileHandler

    bodies = []

    def receive(request):
        bodies.append(gzip.decompress(request.content))
        return httpx.Response(200, json={})

    intake = AawmErrorLogFileHandler()
    intake.setLevel(logging.WARNING)
    receipt_logger = logging.getLogger(RECEIPT_LOGGER)
    receipt_logger.addHandler(intake)
    client = exporter(receive)
    with caplog.at_level(logging.INFO, logger=RECEIPT_LOGGER):
        client.trace(id=TRACE).generation(name="test", id="original", input="sensitive input", start_time=START)
        client.shutdown()
        intake.flush()
    receipt_logger.removeHandler(intake)
    intake.close()
    assert len(bodies) == 1
    receipts = receipt_records(caplog, "http_accepted")
    assert len(receipts) == 1
    record = receipts[0]
    assert record.levelname == "INFO"
    payload = json.loads(record.getMessage())
    assert payload["langfuse_upload_outcome"] == "http_accepted"
    assert payload["langfuse_upload_trace_digests"] == [digest(otlp_trace_id(TRACE))]
    assert TRACE not in caplog.text and "sensitive input" not in caplog.text
    assert "http_accepted" in caplog.text


@pytest.mark.parametrize("receipt,posts", [("complete", 1), ("partial", 1), ("unknown", 1), ("absent", 2)])
def test_timeout_reconciles_spans_before_retry(monkeypatch, caplog, receipt, posts):
    monkeypatch.setattr("litellm.integrations.langfuse.aawm_otel.time.sleep", lambda _: None)
    attempts = []
    reads = []
    trace = otlp_trace_id(TRACE)
    rows = [{"traceId": trace, "id": otlp_span_id(trace, value)} for value in ("first", "second")]

    def receive(request):
        if request.method == "POST":
            attempts.append(request.content)
            if len(attempts) == 1:
                raise httpx.ReadTimeout("sensitive")
            return httpx.Response(200, json={})
        reads.append(request.url)
        assert request.url.path == "/api/public/v2/observations"
        if receipt == "unknown":
            return httpx.Response(503)
        data = {"complete": rows, "partial": rows[:1], "absent": []}[receipt]
        return httpx.Response(200, json={"data": data, "meta": {}})

    client = exporter(receive)
    with caplog.at_level(logging.ERROR, logger="langfuse"):
        for value in ("first", "second"):
            client.trace(id=TRACE).generation(name="test", id=value, start_time=START)
        client.flush()
        client.shutdown()
    assert len(attempts) == posts and attempts[0] == attempts[-1]
    assert reads and (receipt != "absent" or len(reads) == 2)
    assert ("delivery failed" in caplog.text) == (receipt in {"partial", "unknown"})
    assert "sensitive" not in caplog.text and trace not in caplog.text


def test_timeout_confirmation_receipt_distinguishes_observation_from_http_acceptance(
    monkeypatch, caplog, receipt_channel
):
    monkeypatch.setattr("litellm.integrations.langfuse.aawm_otel.time.sleep", lambda _: None)
    attempts = []
    trace = otlp_trace_id(TRACE)

    def receive(request):
        if request.method == "POST":
            attempts.append(request.content)
            raise httpx.ReadTimeout("sensitive")
        return httpx.Response(
            200,
            json={
                "data": [{"traceId": trace, "id": otlp_span_id(trace, "only")}],
                "meta": {},
            },
        )

    client = exporter(receive)
    with caplog.at_level(logging.INFO, logger=RECEIPT_LOGGER):
        client.trace(id=TRACE).generation(name="test", id="only", start_time=START)
        client.flush()
        client.shutdown()
    assert len(attempts) == 1
    receipts = receipt_records(caplog, "observation_confirmed_after_timeout")
    assert len(receipts) == 1
    record = receipts[0]
    assert record.levelname == "INFO"
    payload = json.loads(record.getMessage())
    assert payload["langfuse_upload_outcome"] == "observation_confirmed_after_timeout"
    assert payload["langfuse_upload_trace_digests"] == [digest(trace)]
    assert "delivery failed" not in caplog.text
    assert "sensitive" not in caplog.text and trace not in caplog.text
