"""Shared Langfuse 4 readers for the Thoth recovery and scoring scripts."""

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone
from typing import Any

from litellm.integrations.langfuse.aawm_otel import _attributes, _nano, otlp_span_id, otlp_trace_id


class PreviewUnavailable(RuntimeError):
    """The server has no v2 observation endpoint available to this project."""


def enabled() -> bool:
    return os.getenv("LANGFUSE_V4_READS", "").lower() in {"true", "1"}


def project_id() -> str:
    project = os.getenv("LANGFUSE_PROJECT_ID") or "aawm-thoth"
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", project):
        raise ValueError("Invalid LANGFUSE_PROJECT_ID")
    return project


def observations_sql() -> str:
    """Keep the physical span key for keyset pagination and score subjects."""
    if not enabled():
        return "observations"
    return f"""(
        SELECT *, total_cost, span_id AS id, parent_span_id AS parent_observation_id,
               model_id AS internal_model_id, mapFromArrays(arrayReverse(metadata_names), arrayReverse(metadata_values)) AS metadata
        FROM default.events_full
        WHERE project_id = '{project_id()}'
    )"""


def newest() -> str:
    return ", o.event_ts DESC LIMIT 1 BY o.trace_id, o.id, o.start_time" if enabled() else ""


def decode(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def metadata(values: dict) -> dict:
    """Expand the dotted attribute paths produced by the direct OTLP worker."""
    result: dict = {}
    for key, value in values.items():
        if "." not in key or "aawm_original_trace_id" not in values:
            result[key] = (
                value
                if key
                in {
                    "aawm_original_trace_id",
                    "aawm_original_generation_id",
                    "aawm_original_parent_id",
                    "litellm_call_id",
                }
                else decode(value)
            )
    for key, value in values.items():
        if key in result:
            continue
        *parts, leaf = key.split(".")
        current = result
        for part in parts:
            if not isinstance(current.setdefault(part, {}), dict):
                result[key] = decode(value)
                break
            current = current[part]
        else:
            current[leaf] = decode(value)
    return result


def original_trace(trace: str, attrs: dict) -> str:
    original = attrs.get("aawm_original_trace_id")
    if isinstance(original, str) and otlp_trace_id(original) == trace:
        return original
    return trace


def original_span(trace: str, span: str, attrs: dict, key: str = "aawm_original_generation_id") -> str:
    value = attrs.get(key)
    if isinstance(value, str) and otlp_span_id(trace, value) == span:
        return value
    return span


def history_pair(row: dict) -> tuple[dict, dict]:
    """Adapt a v2 observation to the history normalizer, retaining the span for scores."""
    attrs = metadata(row.get("metadata") or {})
    trace = original_trace(row["traceId"], attrs)
    observation = {
        **row,
        "traceId": trace,
        "metadata": attrs,
        "input": decode(row.get("input")),
        "output": decode(row.get("output")),
        "model": row.get("model") or row.get("providedModelName"),
        "calculatedTotalCost": row.get("totalCost"),
    }
    if not attrs.get("litellm_call_id"):
        observation["id"] = original_span(trace, row["id"], attrs)
    if row.get("level") == "ERROR" and not row.get("statusMessage"):
        observation["statusMessage"] = "ERROR"
    if row.get("parentObservationId"):
        observation["parentObservationId"] = original_span(
            trace, row["parentObservationId"], attrs, "aawm_original_parent_id"
        )
    context = {k: row.get(k) for k in ("sessionId", "userId", "tags", "release", "version", "environment", "projectId")}
    context.update(id=trace, timestamp=row["startTime"], name=row.get("traceName") or row["name"], metadata=attrs)
    return context, observation


def api_page(read, *, trace_id=None, session_id=None, cursor=None, limit=100, start=None, end=None) -> dict:
    params = {
        "type": "GENERATION",
        "fields": "core,basic,trace_context,time,io,metadata,model,usage,prompt,metrics",
        "sessionId": session_id,
        "limit": limit,
        "cursor": cursor,
        "fromStartTime": start,
        "toStartTime": end,
    }
    if trace_id:
        ids = sorted({trace_id, otlp_trace_id(trace_id)})
        filters = [{"type": "stringOptions", "column": "traceId", "operator": "any of", "value": ids}]
        # A filter overrides the simple query parameters on Langfuse 4.10.
        filters.append({"type": "stringOptions", "column": "type", "operator": "any of", "value": ["GENERATION"]})
        if session_id:
            filters.append(
                {"type": "stringOptions", "column": "sessionId", "operator": "any of", "value": [session_id]}
            )
        for bound, op in ((start, ">="), (end, "<=")):
            if bound:
                filters.append({"type": "datetime", "column": "startTime", "operator": op, "value": bound})
        params["filter"] = json.dumps(filters)
    page = read("/api/public/v2/observations", params)
    if not isinstance(page.get("data"), list) or not isinstance(page.get("meta"), dict):
        raise TypeError("Langfuse returned an invalid observation page")
    if cursor and page["meta"].get("cursor") == cursor:
        raise ValueError("Langfuse repeated the observation cursor")
    if any(
        row["projectId"] != project_id()
        or row["type"] != "GENERATION"
        or (trace_id and row["traceId"] not in ids)
        or (session_id and row.get("sessionId") != session_id)
        for row in page["data"]
    ):
        raise ValueError("Langfuse returned observations outside the requested scope")
    return page


def _read_trace(read, requested: str) -> list[dict]:
    """An exact historic ID takes precedence over its OTLP spelling."""
    for trace_id in dict.fromkeys((requested, otlp_trace_id(requested))):
        rows = []
        params = {"traceId": trace_id, "fields": "core,basic,trace_context,time", "limit": 500}
        seen = set()
        while True:
            page = read("/api/public/v2/observations", params)
            for row in page["data"]:
                if row["traceId"] != trace_id or row["projectId"] != project_id():
                    raise ValueError("Langfuse returned a different project or trace")
                rows.append(row)
            cursor = page["meta"].get("cursor")
            if not cursor:
                break
            if cursor in seen:
                raise ValueError("Langfuse repeated the observation cursor")
            seen.add(cursor)
            params["cursor"] = cursor
        if rows:
            return rows
    return []


def patch_tags(read, post, requested: str, tags: list[str]) -> dict:
    """Add a child event. Langfuse aggregates the newest nonempty tags on the trace."""
    rows = _read_trace(read, requested)
    if not rows:
        return {"status": "missing_trace", "added": 0}
    existing = {tag for row in rows for tag in row.get("tags") or []}
    merged = sorted(existing.union(tag for tag in tags if tag.strip()))
    added = len(merged) - len(existing)
    if not added:
        return {"status": "unchanged", "added": 0}

    generations = [row for row in rows if row["type"] == "GENERATION"]
    if not generations or len({row.get("sessionId") for row in generations if row.get("sessionId")}) > 1:
        raise ValueError("Missing generation or ambiguous trace session")
    parent = min(generations, key=lambda r: (not r.get("sessionId"), r["startTime"], r["id"]))
    trace = parent["traceId"]
    session = parent.get("sessionId")
    at = _nano(datetime.fromisoformat(parent["startTime"].replace("Z", "+00:00")))
    event_id = otlp_span_id(trace, "aawm.trace.tags:" + json.dumps(merged))
    event = {
        "traceId": trace,
        "spanId": event_id,
        "parentSpanId": parent["id"],
        "startTimeUnixNano": at,
        "endTimeUnixNano": at,
        "name": "aawm.trace.tags",
        "attributes": _attributes(
            {
                "langfuse.observation.type": "event",
                "langfuse.trace.tags": merged,
                "langfuse.trace.name": parent.get("traceName"),
                "session.id": session,
                "user.id": parent.get("userId"),
                "langfuse.environment": parent.get("environment"),
                "langfuse.release": parent.get("release"),
            }
        ),
    }
    post({"resourceSpans": [{"scopeSpans": [{"scope": {"name": "litellm.aawm"}, "spans": [event]}]}]})
    for delay in (1, 2, 4, 8, 15):
        time.sleep(delay)
        try:
            received = _read_trace(read, trace)
        except PreviewUnavailable as exc:
            raise RuntimeError("Tag delivery is unconfirmed after preview became unavailable") from exc
        for row in received:
            if (
                row["id"] == event_id
                and row["type"] == "EVENT"
                and row.get("parentObservationId") == parent["id"]
                and row.get("sessionId") == session
                and set(merged) <= set(row.get("tags") or [])
            ):
                return {"status": "patched", "added": added}
    raise RuntimeError("Tag event not confirmed after processing delay. Check delivery before rerunning")


def blob_generations(resource: dict):
    """Select generation spans from one Garage resource, preserving their physical IDs."""

    def timestamp(value):
        return datetime.fromtimestamp(int(value) / 1_000_000_000, tz=timezone.utc).isoformat()

    for group in resource.get("scopeSpans", []):
        for span in group.get("spans", []):
            fields = {a["key"]: a["value"].get("stringValue") for a in span.get("attributes", [])}
            if fields.get("langfuse.observation.type", "").lower() != "generation":
                continue
            attrs = decode(fields.get("langfuse.observation.metadata")) or {}
            if fields.get("session.id"):
                attrs.setdefault("session_id", fields["session.id"])
            yield {
                "type": "GENERATION",
                "traceId": span["traceId"],
                "id": span["spanId"],
                "name": span["name"],
                "startTime": timestamp(span["startTimeUnixNano"]),
                "endTime": timestamp(span["endTimeUnixNano"]),
                "metadata": attrs,
                "model": fields.get("langfuse.observation.model.name"),
                "environment": fields.get("langfuse.environment"),
                "input": decode(fields.get("langfuse.observation.input")),
                "output": decode(fields.get("langfuse.observation.output")),
            }


def matching_generations(raw: Any, trace: str, span: str):
    for resource in raw if isinstance(raw, list) else [raw]:
        if not isinstance(resource, dict):
            continue
        if "scopeSpans" in resource:
            candidates = blob_generations(resource)
        else:
            candidates = [resource.get("body", resource)]
        for item in candidates:
            if item.get("id") == span and item.get("traceId") == trace:
                yield item
