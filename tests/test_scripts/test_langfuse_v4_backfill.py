"""Public recovery and writeback behavior with classic Langfuse routes unavailable."""

import io
import json
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest

from litellm.integrations.langfuse import aawm_v4 as v4
from scripts import backfill_rate_limit_observations as quota
from scripts import backfill_session_history as history
from scripts import backfill_session_history_runtime_identity as identity
from scripts import score_agent_trace_quality as quality


@pytest.fixture
def generation(monkeypatch):
    monkeypatch.setenv("LANGFUSE_V4_READS", "true")
    monkeypatch.setenv("LANGFUSE_PROJECT_ID", "demo")
    trace = v4.otlp_trace_id("historical")
    return {
        "traceId": trace,
        "projectId": "demo",
        "id": v4.otlp_span_id(trace, "first"),
        "type": "GENERATION",
        "startTime": "2026-12-23T15:00:00.000Z",
        "sessionId": "session",
        "tags": ["existing"],
        "name": "completion",
        "model": "gpt-4o",
        "environment": "alpha",
        "input": '{"messages":["[MASKED]"]}',
        "output": "[MASKED]",
        "metadata": {
            "aawm_original_trace_id": "historical",
            "aawm_original_generation_id": "first",
            "litellm_call_id": "1234",
            "client_name": "codex",
            "requester_metadata.nested": "true",
        },
        "usageDetails": {"input": 10, "output": 2, "total": 12},
        "totalCost": 0,
    }


def test_recover_call_and_runtime_identity_without_losing_physical_score_subject(generation):
    trace, observation = v4.history_pair(generation)
    record = history._build_session_history_record_from_langfuse_trace_observation(trace, observation)
    assert record["litellm_call_id"] == "1234"
    assert record["session_id"] == "session"
    assert record["trace_id"] == "historical"
    assert record["metadata"]["source_observation_id"] == generation["id"]
    assert (record["total_tokens"], record["response_cost_usd"]) == (12, 0)
    assert observation["metadata"]["requester_metadata"] == {"nested": True}
    assert observation["input"] == {"messages": ["[MASKED]"]}
    assert observation["output"] == "[MASKED]"
    item = identity._observation_identity_from_row(
        {
            "observation_id": generation["id"],
            "trace_id": generation["traceId"],
            "observation_metadata": generation["metadata"],
            "trace_environment": "alpha",
        },
        derive_environment_from_port=False,
        correct_default_environment_from_port=False,
    )
    assert (item.call_id, item.trace_id, item.client_name, item.litellm_environment) == (
        "1234",
        "historical",
        "codex",
        "alpha",
    )


def test_runtime_identity_keeps_reused_spans_in_distinct_traces(generation, monkeypatch):
    traces = [generation["traceId"], v4.otlp_trace_id("another")]
    rows = [
        {
            "observation_id": generation["id"],
            "trace_id": trace,
            "trace_environment": environment,
        }
        for trace, environment in zip(traces, ("alpha", "dev"))
    ]
    args = SimpleNamespace(
        clickhouse_page_size=2,
        clickhouse_max_pages=1,
        clickhouse_timeout_seconds=10,
        derive_environment_from_port=False,
        correct_default_environment_from_port=False,
    )
    monkeypatch.setattr(identity, "_request_clickhouse_rows", lambda *a, **kw: rows)
    result = identity._fetch_observation_identities(args, {})
    assert [(r.trace_id, r.litellm_environment) for r in result] == [
        (traces[0], "alpha"),
        (traces[1], "dev"),
    ]


def test_observation_page_scope_cursor_and_disabled_endpoint(generation, monkeypatch):
    def read(path, params):
        assert path == "/api/public/v2/observations"
        filters = {f["column"]: f["value"] for f in json.loads(params["filter"])}
        assert set(filters["traceId"]) == {"historical", generation["traceId"]}
        assert filters["sessionId"] == ["session"]
        return {"data": [generation], "meta": {"cursor": "next"}}

    args = {"trace_id": "historical", "session_id": "session"}
    assert v4.api_page(read, **args)["meta"]["cursor"] == "next"
    with pytest.raises(ValueError, match="cursor"):
        v4.api_page(read, **args, cursor="next")
    monkeypatch.setenv("LANGFUSE_PROJECT_ID", "other")
    with pytest.raises(ValueError, match="scope"):
        v4.api_page(read, **args)

    def disabled(*args, **kwargs):
        raise HTTPError("test", 404, "disabled", {}, None)

    monkeypatch.setattr(history, "urlopen", disabled)
    source = history.LangfuseTraceSource(host="http://example.invalid", public_key="stub", secret_key="stub")
    with pytest.raises(RuntimeError, match="unavailable"):
        v4.api_page(source._request_json)


def test_additive_event_keeps_original_generation_and_is_idempotent(generation, monkeypatch):
    rows = [generation]

    def read(path, params):
        assert path == "/api/public/v2/observations"
        return {"data": [r for r in rows if r["traceId"] == params["traceId"]], "meta": {}}

    def accept(data):
        (event,) = data["resourceSpans"][0]["scopeSpans"][0]["spans"]
        attrs = {a["key"]: a["value"] for a in event["attributes"]}
        tags = [v["stringValue"] for v in attrs["langfuse.trace.tags"]["arrayValue"]["values"]]
        assert tags == ["added", "existing"]
        assert event["parentSpanId"] == generation["id"]
        assert event["startTimeUnixNano"] == event["endTimeUnixNano"]
        rows.append(
            {
                "type": "EVENT",
                "traceId": event["traceId"],
                "id": event["spanId"],
                "projectId": "demo",
                "sessionId": attrs["session.id"]["stringValue"],
                "parentObservationId": event["parentSpanId"],
                "tags": tags,
            }
        )

    monkeypatch.setattr(v4.time, "sleep", lambda _: None)
    assert v4.patch_tags(read, accept, "historical", ["added"]) == {"status": "patched", "added": 1}
    assert v4.patch_tags(read, accept, "historical", ["added"])["status"] == "unchanged"
    assert len(rows) == 2 and generation["tags"] == ["existing"]
    with pytest.raises(RuntimeError, match="not confirmed"):
        v4.patch_tags(read, lambda _: None, "historical", ["lost"])


def test_writers_reject_partial_receipts_and_wrong_score_subjects(generation, monkeypatch):
    creds = {"host": "http://example.invalid", "public_key": "stub", "secret_key": "stub"}
    client = quality.LangfuseScoreClient(**creds, timeout_seconds=1)
    score = quality.LangfuseScore("quality", 1, "NUMERIC", generation["traceId"], generation["id"], None, "test")

    def response(payload, status=200):
        body = io.BytesIO(json.dumps(payload).encode())
        body.status = status
        return body

    monkeypatch.setattr(quality, "urlopen", lambda *a, **kw: response({"id": score.payload()["id"]}, 207))
    with pytest.raises(RuntimeError, match="confirm"):
        client.create_score(score)
    monkeypatch.setattr(history, "urlopen", lambda *a, **kw: response({"partialSuccess": {"rejectedSpans": "1"}}))
    with pytest.raises(RuntimeError, match="rejected"):
        history.LangfuseTraceTagBackfiller(**creds)._post_event({})
    row = {
        **score.payload(),
        "projectId": "demo",
        "subject": {"kind": "observation", "id": "wrong", "traceId": generation["traceId"]},
    }
    monkeypatch.setattr(quality.time, "sleep", lambda _: None)
    monkeypatch.setattr(client, "_read_page", lambda *a: {"data": [generation], "meta": {}})
    client.check_subjects([score])
    monkeypatch.setattr(client, "_read_page", lambda *a: {"data": [], "meta": {}})
    with pytest.raises(RuntimeError, match="Unverified"):
        client.check_subjects([score])
    monkeypatch.setattr(client, "_read_page", lambda *a: {"data": [row], "meta": {}})
    with pytest.raises(RuntimeError, match="subject"):
        client.verify_scores([score])


def test_score_targets_distinguish_calls_and_exclude_ambiguous_generations(generation):
    def row(span, call):
        return {
            "id": span,
            "trace_id": generation["traceId"],
            "start_time": generation["startTime"],
            "end_time": None,
            "name": "completion",
            "metadata": {**generation["metadata"], "litellm_call_id": call},
            "input": "masked",
            "output": "OK",
            "provided_model_name": "model",
            "environment": "alpha",
        }

    rows = [row("one", "call-a"), row("two", "call-b"), row("three", "call-c"), row("four", "call-c")]
    candidates = [
        SimpleNamespace(row_id=n, trace_id="historical", source_observation_id=call, litellm_call_id=call)
        for n, call in enumerate(("call-b", "call-a", "call-c", "missing"))
    ]
    payloads = quality._v4_score_payloads(
        SimpleNamespace(source_mode="clickhouse"), SimpleNamespace(request_rows=lambda _: rows), candidates
    )
    targets = [quality._payload_for_candidate(payloads, candidate) for candidate in candidates]
    assert [p.observation_id if p else None for p in targets] == ["two", "one", None, None]


def test_quota_matches_one_generation_in_shared_garage_upload(generation):
    output = {
        "rate_limits": {
            "limit_id": "codex_bengalfox",
            "limit_name": "GPT-5.3-Codex-Spark",
            "primary": {"used_percent": 80.0, "window_minutes": 300, "resets_at": 1778000000},
        }
    }
    attrs = {
        "langfuse.observation.type": "generation",
        "session.id": "session",
        "langfuse.observation.model.name": "gpt-5.3-codex-spark",
        "langfuse.observation.output": json.dumps(output),
        "langfuse.observation.metadata": json.dumps(
            {**generation["metadata"], "passthrough_route_family": "codex_responses"}
        ),
    }
    span = {
        "traceId": generation["traceId"],
        "spanId": generation["id"],
        "name": "litellm-pass_through_endpoint",
        "startTimeUnixNano": "1777993200000000000",
        "endTimeUnixNano": "1777993201000000000",
        "attributes": [{"key": key, "value": {"stringValue": value}} for key, value in attrs.items()],
    }
    blob = [{"scopeSpans": [{"spans": [{**span, "traceId": "other"}, span]}]}]
    (body,) = v4.matching_generations(blob, generation["traceId"], generation["id"])
    record = quota.build_record_from_langfuse_event({"type": "generation-create", "body": body})
    assert (record["litellm_call_id"], record["session_id"]) == ("1234", "session")
    (observation,) = record["rate_limit_observations"]
    assert (observation["trace_id"], observation["used_percentage"]) == ("historical", 80)


def test_dual_repair_includes_classic_only_tags_and_never_replays_an_unconfirmed_post(generation, monkeypatch):
    monkeypatch.setenv("LANGFUSE_V4_READS", "false")
    writer = history.LangfuseTraceTagBackfiller(host="http://example.invalid", public_key="stub", secret_key="stub")
    monkeypatch.setattr(writer, "_fetch_trace", lambda _: {"tags": ["classic-only"]})
    monkeypatch.setattr(v4.time, "sleep", lambda _: None)
    posts = []

    def read(*_args):
        if posts:
            raise v4.PreviewUnavailable("readback unavailable")
        return {"data": [generation], "meta": {}}

    monkeypatch.setattr(writer._reader, "_request_json", read)
    monkeypatch.setattr(writer, "_post_event", posts.append)
    with pytest.raises(RuntimeError, match="unconfirmed"):
        writer.patch_tags(generation["traceId"], ["added"])
    (event,) = posts[0]["resourceSpans"][0]["scopeSpans"][0]["spans"]
    tags = next(a["value"] for a in event["attributes"] if a["key"] == "langfuse.trace.tags")
    assert [v["stringValue"] for v in tags["arrayValue"]["values"]] == ["added", "classic-only", "existing"]
    assert len(posts) == 1
