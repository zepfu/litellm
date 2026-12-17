"""Fixture-database coverage for the PC16 prompt-cache report.

The tests execute scripts/prompt_cache_report.sql through
scripts/query_prompt_cache.py. They never insert into aawm_tristore.
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.query_prompt_cache import (
    SQL_PATH,
    _psql_script,
    build_report_parameters,
    fetch_prompt_cache_report,
    fetch_prompt_cache_report_text,
    main,
)

CONTAINER = "aawm-dev-postgresql"
ENV = "pc16-report-test"
SINCE = "2026-12-15T00:00:00Z"
UNTIL = "2026-12-16T00:00:00Z"
REVISION = "05cb8c45d7561ad1b4ce1490b371310b55bed0f8"
DIGEST = "ab" * 32
SECRET = "sk-test-secret-value"
RAW_PROMPT = "raw prompt text should not leak"

_TIME_COLUMNS = {"start_time", "end_time", "created_at"}
_BOOL_COLUMNS = {
    "provider_cache_miss",
    "empty_completion_failure",
    "is_compact_summary",
}
_NUM_COLUMNS = {
    "input_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
    "response_cost_usd",
    "llm_upstream_elapsed_ms",
}
_COLUMNS = (
    "litellm_call_id",
    "session_id",
    "provider",
    "model",
    "inbound_model_alias",
    "call_type",
    "start_time",
    "end_time",
    "created_at",
    "input_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
    "provider_cache_status",
    "provider_cache_miss",
    "provider_cache_miss_reason",
    "response_cost_usd",
    "litellm_environment",
    "litellm_fork_version",
    "client_name",
    "client_user_agent",
    "metadata",
    "llm_upstream_elapsed_ms",
    "empty_completion_failure",
    "is_compact_summary",
)


def _psql(database: str, sql: str, *, user: str = "aawm") -> str:
    completed = subprocess.run(
        [
            "docker",
            "exec",
            "-i",
            CONTAINER,
            "psql",
            "-U",
            user,
            "-d",
            database,
            "-v",
            "ON_ERROR_STOP=1",
            "-X",
            "-q",
            "-A",
            "-t",
        ],
        input=sql,
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr or completed.stdout)
    return completed.stdout


def _sql_text(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _quote_ident(name: str) -> str:
    if re.fullmatch(r"pc16_report_fixture_[A-Za-z0-9_]+", name) is None:
        raise RuntimeError("refusing to quote an unexpected database name")
    return '"' + name + '"'


def _literal(column: str, value: Any) -> str:
    if value is None:
        return "NULL"
    if column in _TIME_COLUMNS:
        return _sql_text(str(value)) + "::timestamptz"
    if column == "metadata":
        payload = json.dumps(value)
        tag = "meta"
        while f"${tag}$" in payload:
            tag += "x"
        return f"${tag}${payload}${tag}$::jsonb"
    if column in _BOOL_COLUMNS:
        return "TRUE" if value else "FALSE"
    if column in _NUM_COLUMNS:
        return str(value)
    return _sql_text(str(value))


def _insert(database: str, rows: list[dict[str, Any]]) -> None:
    values: list[str] = []
    for raw in rows:
        row = dict(raw)
        if "end_time" not in row and row.get("start_time"):
            row["end_time"] = row["start_time"]
        row.setdefault("litellm_environment", ENV)
        row.setdefault("metadata", {})
        values.append("(" + ", ".join(_literal(column, row.get(column)) for column in _COLUMNS) + ")")
    _psql(
        database,
        "INSERT INTO public.session_history (" + ", ".join(_COLUMNS) + ") VALUES\n" + ",\n".join(values),
    )


def _count(state: str, count: int | None = None, presence: str | None = None) -> dict[str, Any]:
    if presence is None:
        if state == "explicit_zero":
            presence = "present"
            count = 0
        elif state == "positive":
            presence = "present"
        elif state == "missing":
            presence = "missing"
            count = None
        elif state in {"unsupported", "ineligible"}:
            presence = state
            count = None
        else:
            presence = state
            count = None
    return {
        "count": count,
        "presence": presence,
        "state": state,
        "semantic_source": "provider_usage",
    }


def _evidence(
    *,
    attempt_id: str,
    cached_read: dict[str, Any],
    input_count: dict[str, Any] | None = None,
    workload: str = "ordinary",
    workload_source: str = "trusted_launch",
    phase: str | None = "cold",
    first_followup: bool | None = False,
    workload_reason: str | None = None,
    workload_confidence: str | None = None,
    comparison: dict[str, Any] | None = None,
    write: dict[str, Any] | None = None,
    provider: str = "openai",
    model: str = "gpt-5.4",
    endpoint: str = "responses",
    alias: str | None = None,
    digest: str | None = DIGEST,
) -> dict[str, Any]:
    classification: dict[str, Any] = {
        "workload": workload,
        "workload_source": workload_source,
    }
    if phase is not None:
        classification["phase"] = phase
    if first_followup is not None:
        classification["first_followup"] = first_followup
    if workload_reason is not None:
        classification["workload_reason"] = workload_reason
    if workload_confidence is not None:
        classification["workload_confidence"] = workload_confidence
    evidence: dict[str, Any] = {
        "schema_version": 1,
        "attempt_id": attempt_id,
        "logical_call_id": attempt_id,
        "dispatch_kind": "primary",
        "terminal_outcome": "completed",
        "resolved_provider": provider,
        "wire_model": model,
        "endpoint": endpoint,
        "alias": alias,
        "deployed_revision": REVISION,
        "mirrored_observation": False,
        "input": input_count if input_count is not None else _count("positive", 100),
        "cached_read": cached_read,
        "cache_write": write if write is not None else _count("explicit_zero"),
        "classification": classification,
        "messages": [{"role": "user", "content": RAW_PROMPT}],
        "api_key": SECRET,
    }
    if digest is not None:
        evidence["account_scope"] = {"status": "trustworthy", "scope_digest": digest}
    else:
        evidence["account_scope"] = {"status": "unavailable", "scope_digest": None}
    if comparison is not None:
        evidence["comparison"] = comparison
    return evidence


def _row(call_id: str, session_id: str, start: str, **extra: Any) -> dict[str, Any]:
    row = {
        "litellm_call_id": call_id,
        "session_id": session_id,
        "provider": "openai",
        "model": "gpt-5.4",
        "call_type": "responses",
        "start_time": start,
        "input_tokens": 0,
        "cache_read_input_tokens": 0,
    }
    row.update(extra)
    return row


def _parameters(**overrides: Any) -> dict[str, Any]:
    payload = {
        "since": SINCE,
        "until": UNTIL,
        "environment": ENV,
        "details": False,
        "limit": 50,
    }
    payload.update(overrides)
    return build_report_parameters(**payload)


def _report(database: str, **overrides: Any) -> dict[str, Any]:
    return fetch_prompt_cache_report(
        _parameters(**overrides),
        container=CONTAINER,
        database=database,
    )


def _assert_contract(report: dict[str, Any]) -> None:
    assert report["schema_version"] == 1
    coverage = report["coverage"]
    assert coverage["ordinary_baseline_workloads"] == ["ordinary"]
    assert coverage["comparison_gap_is_provider_ttl"] is False
    assert coverage["producer_field_source"] == "metadata.pc16_cache_evidence_v1"
    assert coverage["excluded_from_ordinary_baseline"] == [
        "validation",
        "synthetic",
        "unknown",
        "inferred",
        "retry",
        "fallback",
        "failed",
        "incomplete",
        "unconfirmed",
        "proxy",
        "timing_only",
        "non_generation",
        "unsent",
    ]
    assert coverage["completeness"] in {"complete", "truncated", "gapped"}
    assert coverage["lookbehind_seconds"] == 1800
    assert coverage["comparison_gap_seconds"] == 600
    for group in report["groups"]:
        for key in ("hit_rate", "token_reuse"):
            value = group[key]
            assert value is None or 0 <= value <= 1
        assert group["estimated_cost_usd"] is None
        prefix = group["prefix_change_measured"]
        unexplained = group["unexplained_prefix_changes"]
        if prefix is None:
            assert unexplained is None
        else:
            assert prefix >= 0
            assert unexplained is not None
            assert unexplained <= prefix
        assert "history_reason" in group
        if group["estimate_quality"] == "historical":
            assert group["history_reason"] in {"missing_producer_evidence", "inferred_session_order"}
            assert group["history_confidence"] == "low"
        if group["baseline"]:
            assert group["workload"] == "ordinary"
            assert group["attempt_class"] == "sent"
            assert group["workload_source"] in {"trusted_launch", "ingress"}
    group_refs = [group["group_ref"] for group in report["groups"]]
    assert len(group_refs) == len(set(group_refs))
    reference = coverage["group_reference"]
    assert reference["algorithm"] == "md5-postgresql-jsonb-text-v1"
    assert reference["join"] == "group_ref"
    assert "provider" in reference["fields"]
    assert "alias" in reference["fields"]
    assert "account_scope" in reference["fields"]
    assert "revision" in reference["fields"]
    for group_ref in group_refs:
        assert re.fullmatch(r"[0-9a-f]{32}", group_ref)
    if not coverage["truncation"]["groups"]:
        for detail in report["details"]:
            assert detail["group_ref"] in group_refs
    else:
        for detail in report["details"]:
            assert re.fullmatch(r"[0-9a-f]{32}", detail["group_ref"])
    summary = report["summary"]
    assert summary["conflict_attempts"] >= 0
    assert summary["groups_total"] >= len(report["groups"])
    assert summary["groups_returned"] == len(report["groups"])
    assert summary["attempts"] >= sum(group["attempts"] for group in report["groups"])
    serialized = json.dumps(report)
    assert SECRET not in serialized
    assert RAW_PROMPT not in serialized


def _group(report: dict[str, Any], **expected: Any) -> dict[str, Any]:
    matches = [group for group in report["groups"] if all(group.get(key) == value for key, value in expected.items())]
    assert len(matches) == 1, report["groups"]
    return matches[0]


def _database_owner(name: str) -> str:
    return _psql(
        "postgres",
        "SELECT pg_get_userbyid(datdba) FROM pg_database WHERE datname = " + _sql_text(name),
        user="postgres",
    ).strip()


@pytest.fixture(scope="module")
def fixture_database() -> Any:
    name = "pc16_report_fixture_" + uuid.uuid4().hex
    if _database_owner(name):
        raise RuntimeError("refusing to reuse an existing fixture database")
    _psql("postgres", f"CREATE DATABASE {name} OWNER aawm", user="postgres")
    if _database_owner(name) != "aawm":
        raise RuntimeError("fixture database owner is not aawm")
    try:
        _psql(
            name,
            """
            CREATE TABLE public.session_history (
                id bigserial PRIMARY KEY,
                litellm_call_id text,
                session_id text,
                provider text,
                model text,
                inbound_model_alias text,
                call_type text,
                start_time timestamptz,
                end_time timestamptz,
                created_at timestamptz,
                input_tokens integer,
                cache_read_input_tokens integer,
                cache_creation_input_tokens integer,
                provider_cache_status text,
                provider_cache_miss boolean,
                provider_cache_miss_reason text,
                response_cost_usd double precision,
                litellm_environment text,
                litellm_fork_version text,
                client_name text,
                client_user_agent text,
                metadata jsonb,
                llm_upstream_elapsed_ms double precision,
                empty_completion_failure boolean,
                is_compact_summary boolean
            )
            """,
        )
        yield name
    finally:
        if _database_owner(name) != "aawm":
            raise RuntimeError("refusing to drop a fixture database that aawm does not own")
        connected = _psql(
            "postgres",
            "SELECT count(*) FROM pg_stat_activity WHERE datname = " + _sql_text(name),
            user="postgres",
        ).strip()
        if connected != "0":
            raise RuntimeError("refusing to drop a fixture database that still has connections")
        _psql("postgres", "DROP DATABASE " + _quote_ident(name), user="postgres")


@pytest.fixture
def database(fixture_database: str) -> str:
    _psql(fixture_database, "TRUNCATE public.session_history")
    return fixture_database


def test_sql_file_is_one_read_only_select() -> None:
    sql = SQL_PATH.read_text(encoding="utf-8")
    assert ";" not in sql
    assert "$1::jsonb" in sql
    lowered = sql.lower()
    assert " as report" in lowered
    for forbidden in ("create ", "insert ", "update ", "delete ", "alter ", "drop "):
        assert forbidden not in lowered
    for line in sql.splitlines():
        if "where" in line.lower():
            assert "end_time" not in line.lower()
    source = (ROOT / "scripts" / "query_prompt_cache.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.append(node.module or "")
    assert not any("aawm_session_history" in name or name.endswith("writer") for name in imported)
    script = _psql_script("SELECT 1 AS report", "{}", 15)
    assert "SET LOCAL jit = off;" in script
    assert "SET LOCAL statement_timeout = '15s';" in script
    assert "ALTER SYSTEM" not in script
    assert "jit = on" not in script


def test_cli_rejects_bad_bounds_without_querying() -> None:
    with pytest.raises(SystemExit, match="timezone-aware"):
        build_report_parameters(since="2026-12-15T00:00:00", until=UNTIL, environment=ENV)
    with pytest.raises(SystemExit, match="earlier"):
        build_report_parameters(since=UNTIL, until=SINCE, environment=ENV)
    with pytest.raises(SystemExit, match="31 days"):
        build_report_parameters(
            since="2026-11-01T00:00:00Z",
            until="2026-12-02T00:00:01Z",
            environment=ENV,
        )
    with pytest.raises(SystemExit, match="cannot be combined"):
        build_report_parameters(since=SINCE, until=UNTIL, environment=ENV, preset="1h")
    with pytest.raises(SystemExit, match="--group-limit"):
        build_report_parameters(since=SINCE, until=UNTIL, environment=ENV, group_limit=2001)
    exact = build_report_parameters(
        since="2026-12-14T17:00:00Z",
        until="2026-12-16T17:00:00Z",
        environment=ENV,
    )
    assert exact["statement_timeout_seconds"] == 45
    just_under = build_report_parameters(
        since="2026-12-14T17:00:01Z",
        until="2026-12-16T17:00:00Z",
        environment=ENV,
    )
    assert just_under["statement_timeout_seconds"] == 15
    hour = build_report_parameters(preset="1h", until="2026-12-16T17:00:00Z", environment=ENV)
    assert hour["statement_timeout_seconds"] == 15
    day = build_report_parameters(preset="24h", until="2026-12-16T17:00:00Z", environment=ENV)
    assert day["statement_timeout_seconds"] == 15
    preset_48 = build_report_parameters(preset="48h", until="2026-12-16T17:00:00Z", environment=ENV)
    assert preset_48["statement_timeout_seconds"] == 45
    week = build_report_parameters(
        since="2026-12-09T17:00:00Z",
        until="2026-12-16T17:00:00Z",
        environment=ENV,
    )
    assert week["statement_timeout_seconds"] == 45
    preset = build_report_parameters(preset="7d", until="2026-12-16T17:00:00Z", environment=ENV)
    assert preset["statement_timeout_seconds"] == 45
    explicit = build_report_parameters(
        since="2026-12-09T17:00:00Z",
        until="2026-12-16T17:00:00Z",
        environment=ENV,
        statement_timeout_seconds=20,
    )
    assert explicit["statement_timeout_seconds"] == 20
    explicit_15 = build_report_parameters(
        since="2026-12-09T17:00:00Z",
        until="2026-12-16T17:00:00Z",
        environment=ENV,
        statement_timeout_seconds=15,
    )
    assert explicit_15["statement_timeout_seconds"] == 15
    explicit_14 = build_report_parameters(
        since="2026-12-09T17:00:00Z",
        until="2026-12-16T17:00:00Z",
        environment=ENV,
        statement_timeout_seconds=14,
    )
    assert explicit_14["statement_timeout_seconds"] == 14
    explicit_16 = build_report_parameters(
        since="2026-12-09T17:00:00Z",
        until="2026-12-16T17:00:00Z",
        environment=ENV,
        statement_timeout_seconds=16,
    )
    assert explicit_16["statement_timeout_seconds"] == 16
    with pytest.raises(SystemExit, match="--session-id"):
        build_report_parameters(since=SINCE, until=UNTIL, environment=ENV, session_id="  ")
    with pytest.raises(SystemExit, match="aawm_tristore"):
        main(
            [
                "--since",
                SINCE,
                "--until",
                UNTIL,
                "--environment",
                ENV,
                "--format",
                "json",
                "--via-docker",
                CONTAINER,
                "--fixture-database",
                "litellm",
            ]
        )


def test_no_traffic_is_complete_and_empty(database: str) -> None:
    report = _report(database)
    _assert_contract(report)
    assert report["groups"] == []
    assert report["details"] == []
    assert report["coverage"]["completeness"] == "complete"
    assert report["coverage"]["scanned_in_window"] == 0
    assert report["coverage"]["counted_sends"] == 0
    assert report["coverage"]["predecessor_context_rows"] == 0
    assert report["coverage"]["gaps"] == []
    assert report["since"] == SINCE
    assert report["until"] == UNTIL
    assert report["environment"] == ENV


def test_missing_bounds_match_no_rows_and_are_gapped(database: str) -> None:
    _insert(database, [_row("present", "sess", "2026-12-15T01:00:00Z")])
    report = _report(database, since=None, until=None, environment=None)
    _assert_contract(report)
    assert report["groups"] == []
    assert report["coverage"]["completeness"] == "gapped"
    assert report["coverage"]["counted_sends"] == 0
    assert report["coverage"]["gaps"] == [{"kind": "missing_bounds"}]
    assert report["since"] is None


def test_missing_counters_are_unknown_and_explicit_zero_is_a_miss(database: str) -> None:
    comparison = {
        "availability": "available",
        "reason": None,
        "predecessor_attempt_id": "missing-pred",
        "append_only": False,
        "first_changed_position": 12,
        "fields": {"tools": "changed", "instructions": "equal"},
        "provider_reported_cause": None,
    }
    _insert(
        database,
        [
            _row(
                "explicit-zero",
                "prod",
                "2026-12-15T01:00:00Z",
                metadata={
                    "pc16_cache_evidence_v1": _evidence(
                        attempt_id="explicit-zero",
                        cached_read=_count("explicit_zero"),
                        input_count=_count("positive", 1000),
                        comparison=comparison,
                    )
                },
            ),
            _row(
                "missing-counter",
                "prod",
                "2026-12-15T01:01:00Z",
                metadata={
                    "pc16_cache_evidence_v1": _evidence(
                        attempt_id="missing-counter",
                        cached_read=_count("missing"),
                        input_count=_count("missing"),
                    )
                },
            ),
            _row(
                "ineligible",
                "prod",
                "2026-12-15T01:02:00Z",
                metadata={
                    "pc16_cache_evidence_v1": _evidence(
                        attempt_id="ineligible",
                        cached_read=_count("unsupported"),
                    )
                },
            ),
            _row(
                "historical-zero",
                "hist-zero",
                "2026-12-15T02:00:00Z",
                input_tokens=999,
                cache_read_input_tokens=0,
            ),
            _row(
                "historical-miss",
                "hist-miss",
                "2026-12-15T02:05:00Z",
                input_tokens=100,
                cache_read_input_tokens=0,
                provider_cache_status="miss",
                provider_cache_miss=True,
                provider_cache_miss_reason="ttl_expired",
            ),
        ],
    )
    report = _report(database, details=True)
    _assert_contract(report)
    producer_groups = [
        group
        for group in report["groups"]
        if group["estimate_quality"] == "producer" and group["workload"] == "ordinary"
    ]
    assert producer_groups
    assert all(group["baseline"] is True for group in producer_groups)
    assert sum(group["attempts"] for group in producer_groups) == 3
    assert sum(group["measured"] for group in producer_groups) == 1
    assert sum(group["hits"] for group in producer_groups) == 0
    assert sum(group["misses"] for group in producer_groups) == 1
    assert sum(group["unknown"] for group in producer_groups) == 1
    assert sum(group["ineligible"] for group in producer_groups) == 1
    measured_group = _group(report, estimate_quality="producer", misses=1)
    assert measured_group["hit_rate"] == 0
    assert measured_group["input_tokens"] == 1000
    assert measured_group["cached_tokens"] == 0
    assert measured_group["token_reuse"] == 0
    assert measured_group["prefix_change_measured"] == 1
    assert measured_group["unexplained_prefix_changes"] == 1
    historical = _group(report, estimate_quality="historical")
    assert historical["workload"] == "unknown"
    assert historical["workload_source"] is None
    assert historical["history_confidence"] == "low"
    assert historical["baseline"] is False
    assert historical["misses"] == 1
    assert historical["unknown"] == 1
    assert historical["measured"] == 1
    assert historical["input_tokens"] == 100
    assert historical["cached_tokens"] == 0
    assert historical["prefix_change_measured"] is None
    assert historical["unexplained_prefix_changes"] is None
    assert {detail["outcome"] for detail in report["details"]} == {"miss"}
    reasons = {detail["miss_reason"] for detail in report["details"]}
    assert reasons == {"explicit_zero", "ttl_expired"}
    explicit = next(detail for detail in report["details"] if detail["miss_reason"] == "explicit_zero")
    assert explicit["settings_changed"] == ["tools"]
    assert explicit["first_divergence_index"] == 12
    assert explicit["evidence_limits"] == ["no_raw_content", "no_credentials", "no_arbitrary_sql"]
    assert explicit["current"]["cached_tokens"] == 0
    assert explicit["current"]["input_tokens"] == 1000


def test_validation_and_missing_tags_are_not_ordinary_baselines(database: str) -> None:
    _insert(
        database,
        [
            _row(
                "ordinary",
                "s-ord",
                "2026-12-15T03:00:00Z",
                metadata={
                    "pc16_cache_evidence_v1": _evidence(
                        attempt_id="ordinary",
                        cached_read=_count("positive", 10),
                        phase="warm",
                    )
                },
            ),
            _row(
                "validation",
                "s-val",
                "2026-12-15T03:05:00Z",
                metadata={
                    "pc16_cache_evidence_v1": _evidence(
                        attempt_id="validation",
                        cached_read=_count("explicit_zero"),
                        workload="validation",
                        workload_source="ingress",
                    )
                },
            ),
            _row(
                "inferred",
                "s-inf",
                "2026-12-15T03:06:00Z",
                metadata={
                    "pc16_cache_evidence_v1": _evidence(
                        attempt_id="inferred",
                        cached_read=_count("explicit_zero"),
                        workload="ordinary",
                        workload_source="inferred",
                        workload_reason=None,
                    )
                },
            ),
            _row(
                "historical",
                "s-hist",
                "2026-12-15T03:07:00Z",
                cache_read_input_tokens=0,
            ),
            _row(
                "embedding",
                "s-emb",
                "2026-12-15T03:08:00Z",
                call_type="embedding",
                cache_read_input_tokens=40,
                input_tokens=40,
                metadata={
                    "pc16_cache_evidence_v1": _evidence(
                        attempt_id="embedding",
                        cached_read=_count("positive", 40),
                    )
                },
            ),
            _row(
                "retry",
                "s-retry",
                "2026-12-15T03:09:00Z",
                metadata={
                    "pc16_cache_evidence_v1": {
                        **_evidence(attempt_id="retry", cached_read=_count("positive", 5)),
                        "dispatch_kind": "retry",
                    }
                },
            ),
        ],
    )
    report = _report(database)
    _assert_contract(report)
    ordinary = _group(report, workload="ordinary", attempt_class="sent")
    assert ordinary["baseline"] is True
    assert ordinary["phase"] == "warm"
    validation = _group(report, workload="validation")
    assert validation["baseline"] is False
    assert validation["workload_source"] == "ingress"
    inferred = _group(report, attempt_class="sent", estimate_quality="producer", workload="unknown")
    assert inferred["baseline"] is False
    assert inferred["workload_source"] is None
    historical = _group(report, estimate_quality="historical")
    assert historical["workload"] == "unknown"
    assert historical["workload_source"] is None
    assert historical["baseline"] is False
    embedding = _group(report, attempt_class="non_generation")
    assert embedding["baseline"] is False
    assert embedding["measured"] == 0
    assert embedding["hits"] == 0
    retry = _group(report, attempt_class="retry")
    assert retry["baseline"] is False
    assert retry["measured"] == 0
    assert not any(group["workload"] == "validation" and group["baseline"] for group in report["groups"])


def test_phase_history_separates_new_idle_and_unknown(database: str) -> None:
    _insert(
        database,
        [
            _row("warm-1", "warm", "2026-12-15T04:00:00Z"),
            _row("warm-2", "warm", "2026-12-15T04:00:10Z"),
            _row("warm-3", "warm", "2026-12-15T04:00:20Z"),
            _row("idle-1", "idle", "2026-12-15T05:00:00Z"),
            _row("idle-2", "idle", "2026-12-15T05:16:40Z"),
            _row("scope-1", "scope", "2026-12-15T06:00:00Z", provider="openai"),
            _row("scope-2", "scope", "2026-12-15T06:00:10Z", provider="anthropic"),
            _row("fresh", "fresh", "2026-12-15T07:00:00Z"),
            _row("older-than-lookbehind", "later", "2026-12-14T12:00:00Z"),
            _row("after-gap", "later", "2026-12-15T07:30:00Z"),
        ],
    )
    report = _report(database)
    _assert_contract(report)
    first = _group(report, history_kind="continuing", phase="warm", first_followup=True)
    second = _group(report, history_kind="continuing", phase="warm", first_followup=False)
    assert first["attempts"] == 1
    assert first["history_reason"] == "inferred_session_order"
    assert second["attempts"] == 1
    assert second["history_reason"] == "inferred_session_order"
    idle = _group(report, history_kind="idle")
    assert idle["phase"] == "cold"
    assert idle["scope_break"] is False
    unknown = _group(report, history_kind="unknown", provider="anthropic")
    assert unknown["phase"] == "unknown"
    assert unknown["scope_break"] is True
    assert any(
        group["history_kind"] == "new"
        and group["phase"] == "cold"
        and group["history_reason"] == "missing_producer_evidence"
        for group in report["groups"]
    )
    later = _group(report, history_kind="unknown", phase="unknown", provider="openai")
    assert later["attempts"] == 1
    assert later["scope_break"] is False


def test_deduplicates_mirrored_and_duplicate_attempt_ids(database: str) -> None:
    shared_account = {"codex_prompt_cache_v1": {"account_hash": "c" * 32}}
    _insert(
        database,
        [
            _row(
                "real-early",
                "dup",
                "2026-12-15T08:00:00Z",
                input_tokens=10,
                cache_read_input_tokens=10,
                metadata={"attempt_id": "same-attempt", **shared_account},
            ),
            _row(
                "real-late",
                "dup",
                "2026-12-15T08:00:05Z",
                input_tokens=999,
                cache_read_input_tokens=0,
                metadata={"attempt_id": "same-attempt", **shared_account},
            ),
            _row(
                "open-early",
                "open",
                "2026-12-15T08:10:00Z",
                input_tokens=4,
                cache_read_input_tokens=4,
                metadata={"attempt_id": "unverified-attempt"},
            ),
            _row(
                "open-late",
                "open",
                "2026-12-15T08:10:05Z",
                input_tokens=7,
                cache_read_input_tokens=0,
                provider_cache_status="miss",
                provider_cache_miss=True,
                provider_cache_miss_reason="ttl_expired",
                metadata={"attempt_id": "unverified-attempt"},
            ),
            _row(
                "mirrored",
                "dup",
                "2026-12-15T08:00:06Z",
                input_tokens=999,
                cache_read_input_tokens=999,
                metadata={"attempt_id": "other-attempt", "mirrored_observation": True},
            ),
        ],
    )
    report = _report(database)
    _assert_contract(report)
    assert report["coverage"]["scanned_in_window"] == 5
    assert report["coverage"]["counted_sends"] == 3
    verified = _group(report, account_scope="c" * 32)
    assert verified["attempts"] == 1
    assert verified["hits"] == 1
    assert verified["input_tokens"] == 10
    assert verified["cached_tokens"] == 10
    unverified = [group for group in report["groups"] if group["account_scope"] is None]
    assert sum(group["attempts"] for group in unverified) == 2


def test_lookbehind_is_context_and_not_counted(database: str) -> None:
    evidence = _evidence(
        attempt_id="follow",
        cached_read=_count("positive", 10),
        input_count=_count("positive", 10),
        phase=None,
        first_followup=None,
        comparison={
            "availability": "available",
            "reason": None,
            "predecessor_attempt_id": "context-attempt",
            "append_only": True,
            "first_changed_position": None,
            "fields": {"tools": "equal"},
        },
    )
    context = _evidence(
        attempt_id="context-attempt",
        cached_read=_count("positive", 999),
        input_count=_count("positive", 999),
        phase="cold",
        first_followup=False,
    )
    _insert(
        database,
        [
            _row(
                "context",
                "kept",
                "2026-12-14T23:50:00Z",
                end_time="2026-12-15T00:09:50Z",
                input_tokens=999,
                cache_read_input_tokens=999,
                metadata={"pc16_cache_evidence_v1": context},
            ),
            _row(
                "follow",
                "kept",
                "2026-12-15T00:10:00Z",
                input_tokens=10,
                cache_read_input_tokens=10,
                metadata={"pc16_cache_evidence_v1": evidence},
            ),
            _row(
                "outside-only",
                "other",
                "2026-12-14T23:40:00Z",
                input_tokens=50,
                cache_read_input_tokens=50,
            ),
        ],
    )
    report = _report(database)
    _assert_contract(report)
    assert report["coverage"]["scanned_in_window"] == 1
    assert report["coverage"]["counted_sends"] == 1
    assert report["coverage"]["predecessor_context_rows"] == 1
    group = _group(report, history_kind="continuing")
    assert group["phase"] == "warm"
    assert group["attempts"] == 1
    assert group["input_tokens"] == 10
    assert group["cached_tokens"] == 10


def test_window_is_open_on_since_and_closed_on_until(database: str) -> None:
    _insert(
        database,
        [
            _row("at-since", "bounds", SINCE, input_tokens=1, cache_read_input_tokens=1),
            _row(
                "inside",
                "bounds",
                "2026-12-15T12:00:00Z",
                end_time="2026-12-17T00:00:00Z",
                input_tokens=2,
                cache_read_input_tokens=2,
            ),
            _row("at-until", "bounds", UNTIL, input_tokens=3, cache_read_input_tokens=3),
            _row("after", "bounds", "2026-12-16T00:00:01Z", input_tokens=4, cache_read_input_tokens=4),
        ],
    )
    report = _report(database)
    _assert_contract(report)
    assert report["coverage"]["scanned_in_window"] == 2
    assert report["coverage"]["counted_sends"] == 2
    assert report["coverage"]["predecessor_context_rows"] == 1
    assert sum(group["input_tokens"] for group in report["groups"]) == 5


def test_rates_are_sums_and_null_when_unmeasurable(database: str) -> None:
    def linked(attempt_id: str, cached: dict[str, Any], input_count: dict[str, Any], **extra: Any) -> dict[str, Any]:
        cause = extra.pop("cause", None)
        changed = extra.pop("changed", False)
        row = _row(
            attempt_id,
            "rates",
            extra.pop("start"),
            metadata={
                "pc16_cache_evidence_v1": _evidence(
                    attempt_id=attempt_id,
                    cached_read=cached,
                    input_count=input_count,
                    phase="warm",
                    first_followup=True,
                    comparison={
                        "availability": "available",
                        "reason": None,
                        "predecessor_attempt_id": "rates-context",
                        "append_only": not changed,
                        "first_changed_position": 4 if changed else None,
                        "fields": {"tools": "changed" if changed else "equal"},
                        "provider_reported_cause": cause,
                    },
                )
            },
            **extra,
        )
        return row

    _insert(
        database,
        [
            _row(
                "rates-context",
                "rates",
                "2026-12-14T23:50:00Z",
                end_time="2026-12-15T09:00:00Z",
                metadata={
                    "pc16_cache_evidence_v1": _evidence(
                        attempt_id="rates-context",
                        cached_read=_count("positive", 1),
                        input_count=_count("positive", 1),
                        phase="cold",
                    )
                },
            ),
            linked(
                "hit-a",
                _count("positive", 100),
                _count("positive", 200),
                start="2026-12-15T09:00:10Z",
                llm_upstream_elapsed_ms=10,
                response_cost_usd=1,
                changed=True,
                cause=None,
            ),
            linked(
                "hit-b",
                _count("positive", 50),
                _count("positive", 100),
                start="2026-12-15T09:00:20Z",
                llm_upstream_elapsed_ms=20,
                response_cost_usd=1,
                changed=True,
                cause="evicted",
            ),
            linked(
                "miss",
                _count("explicit_zero"),
                _count("positive", 100),
                start="2026-12-15T09:00:30Z",
                response_cost_usd=1,
                changed=False,
            ),
            linked(
                "unknown",
                _count("missing"),
                _count("missing"),
                start="2026-12-15T09:00:40Z",
                response_cost_usd=999,
            ),
            _row(
                "no-input",
                "other",
                "2026-12-15T09:10:00Z",
                provider="openrouter",
                model="openrouter/demo",
                metadata={
                    "pc16_cache_evidence_v1": _evidence(
                        attempt_id="no-input",
                        provider="openrouter",
                        model="openrouter/demo",
                        cached_read=_count("positive", 10),
                        input_count=_count("missing"),
                        phase="cold",
                    )
                },
            ),
        ],
    )
    report = _report(database)
    _assert_contract(report)
    rates = _group(report, provider="openai", phase="warm")
    assert rates["attempts"] == 4
    assert rates["measured"] == 3
    assert rates["hits"] == 2
    assert rates["misses"] == 1
    assert rates["unknown"] == 1
    assert rates["hit_rate_numerator"] == 2
    assert rates["hit_rate_denominator"] == 3
    assert rates["hit_rate"] == 0.666667
    assert rates["input_tokens"] == 400
    assert rates["cached_tokens"] == 150
    assert rates["uncached_input_tokens"] == 250
    assert rates["token_reuse_numerator"] == 150
    assert rates["token_reuse_denominator"] == 400
    assert rates["token_reuse"] == 0.375
    assert rates["prefix_change_measured"] == 3
    assert rates["unexplained_prefix_changes"] == 2
    assert rates["latency_ms"] == 30
    assert rates["latency_samples"] == 2
    assert rates["observed_cost_usd"] == 3
    assert rates["price_basis"] == "observed_response_cost"
    assert rates["write_tokens"] == 0
    assert rates["baseline"] is True
    assert rates["route"] == {
        "paid": None,
        "free": False,
        "direct": True,
        "aliased": False,
        "codex_via_grok": False,
    }
    incomplete = _group(report, provider="openrouter")
    assert incomplete["measured"] == 1
    assert incomplete["hits"] == 1
    assert incomplete["hit_rate"] == 1
    assert incomplete["input_tokens"] is None
    assert incomplete["cached_tokens"] is None
    assert incomplete["uncached_input_tokens"] is None
    assert incomplete["token_reuse"] is None
    assert incomplete["token_reuse_numerator"] is None
    assert incomplete["token_reuse_denominator"] is None


def test_truncation_wins_over_a_complete_scan(database: str) -> None:
    _insert(
        database,
        [
            _row("a", "a", "2026-12-15T10:00:00Z", provider="a"),
            _row("b", "b", "2026-12-15T10:00:00Z", provider="b"),
            _row("c", "c", "2026-12-15T10:00:00Z", provider="c"),
        ],
    )
    report = _report(database, group_limit=1)
    _assert_contract(report)
    assert report["coverage"]["completeness"] == "truncated"
    assert report["coverage"]["truncation"] == {"groups": True, "details": False}
    assert len(report["groups"]) == 1
    assert report["summary"]["groups_total"] == 3
    assert report["coverage"]["counted_sends"] == 3
    complete_groups = _report(database, limit=1)
    assert complete_groups["coverage"]["truncation"] == {"groups": False, "details": False}
    assert len(complete_groups["groups"]) == 3
    assert complete_groups["summary"]["groups_total"] == 3


def test_top_level_evidence_fields_establish_an_ordinary_baseline(database: str) -> None:
    def top_level(attempt_id: str, schema_version: object, workload_reason: str | None = None) -> dict[str, Any]:
        evidence: dict[str, Any] = {
            "schema_version": schema_version,
            "attempt_id": attempt_id,
            "dispatch_kind": "primary",
            "terminal_outcome": "completed",
            "resolved_provider": "openai",
            "wire_model": "gpt-5.4",
            "endpoint": "responses",
            "mirrored_observation": False,
            "workload": "ordinary",
            "workload_source": "trusted_launch",
            "phase": "cold",
            "input": _count("positive", 20),
            "cached_read": _count("positive", 4),
            "cache_write": _count("explicit_zero"),
        }
        if workload_reason is not None:
            evidence["workload_reason"] = workload_reason
        return evidence

    _insert(
        database,
        [
            _row(
                "top-level",
                "top",
                "2026-12-15T08:00:00Z",
                metadata={"pc16_cache_evidence_v1": top_level("top-level", 1)},
            ),
            _row(
                "top-level-text",
                "top-text",
                "2026-12-15T08:01:00Z",
                metadata={"pc16_cache_evidence_v1": top_level("top-level-text", "1", "launch_note")},
            ),
            _row(
                "wrong-schema",
                "stale",
                "2026-12-15T08:02:00Z",
                metadata={"pc16_cache_evidence_v1": top_level("wrong-schema", 2)},
            ),
        ],
    )
    report = _report(database)
    _assert_contract(report)
    numeric = _group(report, estimate_quality="producer", history_reason=None)
    assert numeric["baseline"] is True
    assert numeric["workload"] == "ordinary"
    assert numeric["workload_source"] == "trusted_launch"
    assert numeric["attempts"] == 1
    labeled = _group(report, history_reason="launch_note")
    assert labeled["baseline"] is True
    assert labeled["workload_source"] == "trusted_launch"
    stale = _group(report, estimate_quality="historical")
    assert stale["baseline"] is False
    assert stale["workload"] == "unknown"
    assert stale["workload_source"] is None
    assert stale["history_reason"] == "missing_producer_evidence"


def test_null_start_time_is_a_gap_and_not_a_send(database: str) -> None:
    _insert(
        database,
        [
            _row(
                "null-start",
                "gap",
                None,
                start_time=None,
                end_time=None,
                created_at="2026-12-15T11:00:00Z",
            ),
            _row(
                "null-before",
                "before",
                None,
                start_time=None,
                end_time=None,
                created_at=SINCE,
            ),
            _row(
                "null-after",
                "after",
                None,
                start_time=None,
                end_time=None,
                created_at="2026-12-16T00:00:01Z",
            ),
            _row("real", "gap", "2026-12-15T11:00:00Z", input_tokens=4, cache_read_input_tokens=1),
        ],
    )
    report = _report(database)
    _assert_contract(report)
    assert report["coverage"]["completeness"] == "gapped"
    assert report["coverage"]["counted_sends"] == 1
    assert report["coverage"]["scanned_in_window"] == 2
    assert report["coverage"]["gaps"] == [{"kind": "null_start_time", "count": 1}]
    assert "call_id" not in report["coverage"]["gaps"][0]
    assert "session_id" not in report["coverage"]["gaps"][0]
    assert sum(group["attempts"] for group in report["groups"]) == 1
    filtered = _report(database, provider="anthropic", details=True, session_id="other-session")
    assert json.dumps(filtered["coverage"]["gaps"]) == "[]"
    unrelated = _report(database, provider="anthropic", details=True)
    gap_text = json.dumps(unrelated["coverage"]["gaps"])
    assert "null-start" not in gap_text
    assert "call_id" not in gap_text
    assert "session_id" not in gap_text


def test_cli_matches_sql_and_repeat_calls_are_identical(database: str) -> None:
    _insert(
        database,
        [_row("once", "cli", "2026-12-15T12:30:00Z", input_tokens=8, cache_read_input_tokens=2)],
    )
    parameters = _parameters()
    first = fetch_prompt_cache_report_text(parameters, container=CONTAINER, database=database)
    second = fetch_prompt_cache_report_text(parameters, container=CONTAINER, database=database)
    assert first == second
    parsed = fetch_prompt_cache_report(parameters, container=CONTAINER, database=database)
    assert json.loads(first) == parsed
    command = [
        sys.executable,
        str(ROOT / "scripts" / "query_prompt_cache.py"),
        "--since",
        SINCE,
        "--until",
        UNTIL,
        "--environment",
        ENV,
        "--format",
        "json",
        "--via-docker",
        CONTAINER,
        "--fixture-database",
        database,
    ]
    cli_first = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=False)
    cli_second = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=False)
    assert cli_first.returncode == 0, cli_first.stderr
    assert cli_second.returncode == 0, cli_second.stderr
    assert cli_first.stdout == cli_second.stdout
    assert json.loads(cli_first.stdout) == parsed
    _assert_contract(parsed)
    assert parsed["coverage"]["counted_sends"] == 1


def test_distinct_attempts_on_one_logical_call_stay_separate(database: str) -> None:
    primary = _evidence(attempt_id="attempt-primary", cached_read=_count("positive", 10))
    primary["logical_call_id"] = "logical-1"
    primary["attempt_ordinal"] = 1
    fallback = _evidence(attempt_id="attempt-fallback", cached_read=_count("positive", 4))
    fallback["logical_call_id"] = "logical-1"
    fallback["attempt_ordinal"] = 2
    fallback["dispatch_kind"] = "fallback"
    mirrored = _evidence(attempt_id="attempt-primary", cached_read=_count("positive", 99))
    mirrored["logical_call_id"] = "logical-1"
    mirrored["mirrored_observation"] = True
    ordinal_primary = {
        "schema_version": 1,
        "logical_call_id": "logical-2",
        "attempt_ordinal": 1,
        "dispatch_kind": "primary",
        "terminal_outcome": "completed",
        "resolved_provider": "openai",
        "wire_model": "gpt-5.4",
        "endpoint": "responses",
        "workload": "ordinary",
        "workload_source": "trusted_launch",
        "phase": "cold",
        "input": _count("positive", 20),
        "cached_read": _count("positive", 5),
        "cache_write": _count("explicit_zero"),
    }
    ordinal_retry = {
        **ordinal_primary,
        "attempt_ordinal": 2,
        "dispatch_kind": "retry",
        "cached_read": _count("positive", 1),
    }
    _insert(
        database,
        [
            _row(
                "call-primary",
                "attempts",
                "2026-12-15T13:00:00Z",
                input_tokens=20,
                cache_read_input_tokens=10,
                metadata={"pc16_cache_evidence_v1": primary},
            ),
            _row(
                "call-fallback",
                "attempts",
                "2026-12-15T13:00:05Z",
                input_tokens=20,
                cache_read_input_tokens=4,
                metadata={"pc16_cache_evidence_v1": fallback},
            ),
            _row(
                "call-mirror",
                "attempts",
                "2026-12-15T13:00:06Z",
                input_tokens=20,
                cache_read_input_tokens=99,
                metadata={"pc16_cache_evidence_v1": mirrored},
            ),
            _row(
                "ordinal-primary",
                "ordinals",
                "2026-12-15T13:10:00Z",
                metadata={"pc16_cache_evidence_v1": ordinal_primary},
            ),
            _row(
                "ordinal-retry",
                "ordinals",
                "2026-12-15T13:10:05Z",
                metadata={"pc16_cache_evidence_v1": ordinal_retry},
            ),
        ],
    )
    report = _report(database)
    _assert_contract(report)
    sent_groups = [
        group
        for group in report["groups"]
        if group["attempt_class"] == "sent" and group["workload"] == "ordinary"
    ]
    assert sum(group["attempts"] for group in sent_groups) == 2
    assert sum(group["hits"] for group in sent_groups) == 2
    fallback_group = _group(report, attempt_class="fallback")
    assert fallback_group["attempts"] == 1
    assert fallback_group["measured"] == 0
    retry = _group(report, attempt_class="retry")
    assert retry["attempts"] == 1
    assert retry["measured"] == 0
    assert report["summary"]["attempts"] == 4


def test_partial_cache_hit_with_positive_reads_is_a_hit(database: str) -> None:
    evidence = _evidence(
        attempt_id="partial-xai",
        provider="xai",
        model="grok-4",
        cached_read=_count("missing"),
        input_count=_count("positive", 999),
    )
    _insert(
        database,
        [
            _row(
                "partial-xai",
                "xai",
                "2026-12-15T14:00:00Z",
                provider="xai",
                model="grok-4",
                input_tokens=200,
                cache_read_input_tokens=128,
                provider_cache_status="partial_cache_hit",
                provider_cache_miss=True,
                provider_cache_miss_reason="partial",
                metadata={"pc16_cache_evidence_v1": evidence},
            )
        ],
    )
    report = _report(database)
    _assert_contract(report)
    group = _group(report, provider="xai")
    assert group["attempts"] == 1
    assert group["measured"] == 1
    assert group["hits"] == 1
    assert group["misses"] == 0
    assert group["unknown"] == 0
    assert group["input_tokens"] == 200
    assert group["cached_tokens"] == 128
    assert group["token_reuse_numerator"] == 128
    assert group["token_reuse_denominator"] == 200
    assert group["token_reuse"] == 0.64


def test_xai_writer_partial_hit_uses_column_when_native_read_is_absent(database: str) -> None:
    evidence = _evidence(
        attempt_id="writer-partial-xai",
        provider="xai",
        model="grok-4",
        cached_read=_count("absent"),
        input_count=_count("positive", 999),
    )
    _insert(
        database,
        [
            _row(
                "writer-partial-xai",
                "xai-writer",
                "2026-12-15T14:05:00Z",
                provider="xai",
                model="grok-4",
                input_tokens=200,
                cache_read_input_tokens=128,
                provider_cache_status="hit",
                provider_cache_miss=True,
                provider_cache_miss_reason="partial_cache_hit",
                metadata={"pc16_cache_evidence_v1": evidence},
            )
        ],
    )
    report = _report(database)
    _assert_contract(report)
    group = _group(report, provider="xai")
    assert report["summary"]["hits"] == 1
    assert report["summary"]["misses"] == 0
    assert report["summary"]["unknown"] == 0
    assert report["summary"]["measured"] == 1
    assert group["input_tokens"] == 200
    assert group["cached_tokens"] == 128
    assert group["token_reuse"] == 0.64


def test_xai_partial_reason_does_not_promote_other_cache_shapes(database: str) -> None:
    def absent_row(
        call_id: str,
        *,
        provider: str = "xai",
        status: str,
        miss: bool,
        reason: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        evidence = _evidence(
            attempt_id=call_id,
            provider=provider,
            model="grok-4",
            cached_read=_count("absent"),
            input_count=_count("positive", 999),
        )
        return _row(
            call_id,
            "xai-guards",
            "2026-12-15T14:10:00Z",
            provider=provider,
            model="grok-4",
            input_tokens=200,
            cache_read_input_tokens=128,
            provider_cache_status=status,
            provider_cache_miss=miss,
            provider_cache_miss_reason=reason,
            metadata=metadata if metadata is not None else {"pc16_cache_evidence_v1": evidence},
        )

    sibling = _evidence(
        attempt_id="writer-map-b",
        provider="xai",
        model="grok-4",
        cached_read=_count("absent"),
        input_count=_count("positive", 999),
    )
    primary = _evidence(
        attempt_id="writer-map-a",
        provider="xai",
        model="grok-4",
        cached_read=_count("absent"),
        input_count=_count("positive", 999),
    )
    _insert(
        database,
        [
            absent_row("writer-other-reason", status="hit", miss=True, reason="missing"),
            absent_row("writer-status-miss", status="miss", miss=True, reason="partial_cache_hit"),
            absent_row("writer-miss-false", status="hit", miss=False, reason="partial_cache_hit"),
            absent_row(
                "writer-not-xai",
                provider="openai",
                status="hit",
                miss=True,
                reason="partial_cache_hit",
            ),
            absent_row(
                "writer-map",
                status="hit",
                miss=True,
                reason="partial_cache_hit",
                metadata={
                    "pc16_cache_evidence_v1": {
                        "schema_version": 1,
                        "attempts": {"writer-map-a": primary, "writer-map-b": sibling},
                    }
                },
            ),
        ],
    )
    report = _report(database)
    _assert_contract(report)
    assert report["summary"]["hits"] == 0
    assert report["summary"]["measured"] == 0
    assert report["summary"]["unknown"] == 6


def test_upsert_attempt_object_counts_each_dispatch_once(database: str) -> None:
    primary = _evidence(
        attempt_id="logical-merged:primary:1",
        cached_read=_count("positive", 8),
        input_count=_count("positive", 20),
    )
    primary["logical_call_id"] = "logical-merged"
    primary["attempt_ordinal"] = 1
    retry = _evidence(
        attempt_id="logical-merged:retry:2",
        cached_read=_count("explicit_zero"),
        input_count=_count("positive", 20),
        comparison={
            "availability": "available",
            "reason": None,
            "predecessor_attempt_id": "logical-merged:primary:1",
            "append_only": True,
            "first_changed_position": None,
            "fields": {"tools": "equal"},
            "provider_reported_cause": None,
        },
    )
    retry["logical_call_id"] = "logical-merged"
    retry["attempt_ordinal"] = 2
    retry["dispatch_kind"] = "retry"
    primary_snapshot = {key: value for key, value in primary.items() if key not in {"attempts", "conflicts"}}
    retry_snapshot = {key: value for key, value in retry.items() if key not in {"attempts", "conflicts"}}
    stored = {
        **primary,
        "attempts": {
            "logical-merged:primary:1": primary_snapshot,
            "logical-merged:retry:2": retry_snapshot,
        },
        "conflicts": {"logical-merged:retry:2": True},
    }
    _insert(
        database,
        [
            _row(
                "one-history-row",
                "merged",
                "2026-12-15T15:00:00Z",
                input_tokens=20,
                cache_read_input_tokens=8,
                metadata={"pc16_cache_evidence_v1": stored},
            )
        ],
    )
    report = _report(database, details=True)
    _assert_contract(report)
    assert report["summary"]["attempts"] == 2, {
        "groups": [
            (group["attempt_class"], group["attempts"], group.get("history_kind")) for group in report["groups"]
        ],
        "details": [item.get("call_id") for item in report["details"]],
    }
    assert report["summary"]["conflict_attempts"] == 1
    sent = _group(report, attempt_class="sent")
    assert sent["attempts"] == 1
    assert sent["hits"] == 1
    retry_group = _group(report, attempt_class="retry")
    assert retry_group["attempts"] == 1
    assert retry_group["measured"] == 0
    assert report["coverage"]["counted_sends"] == 2


def test_non_sends_stay_out_of_counted_sends_and_predecessor_chains(database: str) -> None:
    _insert(
        database,
        [
            _row(
                "send-1",
                "chain",
                "2026-12-15T16:00:00Z",
                end_time="2026-12-15T16:00:01Z",
                input_tokens=10,
                cache_read_input_tokens=1,
            ),
            _row(
                "side",
                "chain",
                "2026-12-15T16:00:02Z",
                end_time="2026-12-15T16:00:03Z",
                input_tokens=10,
                cache_read_input_tokens=0,
                metadata={"grok_side_channel": True},
            ),
            _row(
                "send-2",
                "chain",
                "2026-12-15T16:00:04Z",
                end_time="2026-12-15T16:00:05Z",
                input_tokens=10,
                cache_read_input_tokens=0,
                provider_cache_status="miss",
                provider_cache_miss=True,
                provider_cache_miss_reason="ttl_expired",
            ),
            _row(
                "embed",
                "other",
                "2026-12-15T16:01:00Z",
                call_type="embedding",
                input_tokens=4,
                cache_read_input_tokens=0,
            ),
        ],
    )
    report = _report(database, details=True)
    _assert_contract(report)
    assert report["coverage"]["counted_sends"] == 2
    assert _group(report, attempt_class="timing_only")["attempts"] == 1
    assert _group(report, attempt_class="non_generation")["attempts"] == 1
    assert report["summary"]["attempts"] == 4
    detail = next(item for item in report["details"] if item["call_id"] == "send-2")
    assert detail["predecessor_call_id"] is None
    assert detail["predecessor"] == {"input_tokens": None, "cached_tokens": None, "write_tokens": None}
    assert detail["timing"]["predecessor_end_time"] is None
    assert detail["comparison_reason"] == "unknown"
    assert detail["observed_difference"] == "unknown"
    assert detail["attributed_cause"] == "unknown"


def test_identity_unavailable_is_a_gap_not_a_scope_break(database: str) -> None:
    evidence = _evidence(
        attempt_id="no-identity",
        cached_read=_count("explicit_zero"),
        phase=None,
        comparison={
            "availability": "unavailable",
            "reason": "identity_unavailable",
            "predecessor_attempt_id": None,
            "fields": {},
        },
    )
    _insert(
        database,
        [
            _row(
                "no-identity",
                "ident",
                "2026-12-15T16:10:00Z",
                metadata={"pc16_cache_evidence_v1": evidence},
            )
        ],
    )
    report = _report(database)
    _assert_contract(report)
    group = _group(report, attempt_class="sent")
    assert group["scope_break"] is False
    assert group["history_kind"] == "unknown"
    assert group["phase"] == "unknown"
    assert report["coverage"]["completeness"] == "gapped"
    assert report["coverage"]["gaps"] == [{"kind": "identity_unavailable", "count": 1}]
    assert "call_id" not in report["coverage"]["gaps"][0]


def test_lookbehind_does_not_drop_the_in_window_attempt(database: str) -> None:
    shared = _evidence(
        attempt_id="same-attempt",
        cached_read=_count("positive", 5),
        input_count=_count("positive", 10),
    )
    earlier = _evidence(
        attempt_id="same-attempt",
        cached_read=_count("positive", 1),
        input_count=_count("positive", 1),
    )
    _insert(
        database,
        [
            _row(
                "lookbehind-copy",
                "keep",
                "2026-12-14T23:40:00Z",
                input_tokens=1,
                cache_read_input_tokens=1,
                metadata={"pc16_cache_evidence_v1": earlier},
            ),
            _row(
                "window-copy",
                "keep",
                "2026-12-15T01:00:00Z",
                input_tokens=10,
                cache_read_input_tokens=5,
                metadata={"pc16_cache_evidence_v1": shared},
            ),
        ],
    )
    report = _report(database)
    _assert_contract(report)
    assert report["coverage"]["counted_sends"] == 1
    assert report["summary"]["attempts"] == 1
    assert report["summary"]["hits"] == 1


def test_removed_tool_field_is_a_prefix_change(database: str) -> None:
    evidence = _evidence(
        attempt_id="removed-tools",
        cached_read=_count("explicit_zero"),
        comparison={
            "availability": "available",
            "reason": "first_request",
            "predecessor_attempt_id": None,
            "append_only": True,
            "first_changed_position": None,
            "fields": {"tools": "removed"},
            "provider_reported_cause": None,
        },
    )
    _insert(
        database,
        [
            _row(
                "removed-tools",
                "tools",
                "2026-12-15T16:20:00Z",
                metadata={"pc16_cache_evidence_v1": evidence},
            )
        ],
    )
    report = _report(database, details=True)
    _assert_contract(report)
    group = _group(report, attempt_class="sent")
    assert group["prefix_change_measured"] == 1
    assert group["unexplained_prefix_changes"] == 1
    assert report["details"][0]["settings_changed"] == ["tools"]
    assert report["details"][0]["group_ref"] == group["group_ref"]


def test_group_ref_associates_a_miss_without_using_nullable_dimensions(database: str) -> None:
    _insert(
        database,
        [
            _row(
                "miss-plain",
                "refs",
                "2026-12-15T19:00:00Z",
                provider_cache_status="miss",
                provider_cache_miss=True,
                provider_cache_miss_reason="explicit_zero",
                input_tokens=10,
                cache_read_input_tokens=0,
            ),
            _row(
                "miss-aliased",
                "refs",
                "2026-12-15T19:01:00Z",
                inbound_model_alias="alias-a",
                provider_cache_status="miss",
                provider_cache_miss=True,
                provider_cache_miss_reason="explicit_zero",
                input_tokens=10,
                cache_read_input_tokens=0,
            ),
            _row(
                "hit-other",
                "refs",
                "2026-12-15T19:02:00Z",
                provider="anthropic",
                input_tokens=10,
                cache_read_input_tokens=4,
            ),
        ],
    )
    report = _report(database, details=True, limit=1)
    _assert_contract(report)
    assert report["coverage"]["truncation"] == {"groups": False, "details": True}
    assert report["summary"]["groups_total"] == 3
    assert len(report["groups"]) == 3
    assert report["summary"]["details_total"] == 2
    assert len(report["details"]) == 1
    plain = _group(report, alias=None, provider="openai")
    aliased = _group(report, alias="alias-a")
    hit = _group(report, provider="anthropic")
    assert plain["group_ref"] != aliased["group_ref"]
    assert hit["group_ref"] not in {plain["group_ref"], aliased["group_ref"]}
    assert report["details"][0]["group_ref"] in {plain["group_ref"], aliased["group_ref"]}
    assert "session_id" not in report["details"][0]["group_ref"]


def test_missing_end_time_is_unconfirmed_or_incomplete_not_a_send(database: str) -> None:
    _insert(
        database,
        [
            _row(
                "bare-open",
                "open-end",
                "2026-12-15T20:00:00Z",
                end_time=None,
                call_type=None,
                provider=None,
            ),
            _row(
                "known-open",
                "open-end",
                "2026-12-15T20:01:00Z",
                end_time=None,
                call_type="responses",
            ),
            _row(
                "failed-open",
                "open-end",
                "2026-12-15T20:02:00Z",
                end_time=None,
                call_type="responses",
                metadata={"terminal_outcome": "failed"},
            ),
            _row(
                "later-miss",
                "open-end",
                "2026-12-15T20:03:00Z",
                provider_cache_status="miss",
                provider_cache_miss=True,
                provider_cache_miss_reason="explicit_zero",
                input_tokens=12,
                cache_read_input_tokens=0,
            ),
        ],
    )
    report = _report(database, details=True)
    _assert_contract(report)
    assert _group(report, attempt_class="unconfirmed")["attempts"] == 1
    assert _group(report, attempt_class="incomplete")["attempts"] == 1
    assert _group(report, attempt_class="failed")["attempts"] == 1
    assert _group(report, attempt_class="sent")["attempts"] == 1
    assert report["coverage"]["counted_sends"] == 2
    detail = next(item for item in report["details"] if item["call_id"] == "later-miss")
    assert detail["predecessor_call_id"] is None
    assert detail["group_ref"] == _group(report, attempt_class="sent")["group_ref"]


def test_native_explicit_zero_is_not_overridden_by_the_row_column(database: str) -> None:
    evidence = _evidence(
        attempt_id="native-zero",
        cached_read=_count("explicit_zero"),
        input_count=_count("positive", 10),
    )
    _insert(
        database,
        [
            _row(
                "native-zero",
                "native",
                "2026-12-15T18:00:00Z",
                input_tokens=10,
                cache_read_input_tokens=50,
                metadata={"pc16_cache_evidence_v1": evidence},
            )
        ],
    )
    report = _report(database, details=True)
    _assert_contract(report)
    group = _group(report, attempt_class="sent")
    assert group["hits"] == 0
    assert group["misses"] == 1
    assert group["cached_tokens"] == 0
    assert group["input_tokens"] == 10
    detail = report["details"][0]
    assert detail["token_source"] == "native"
    assert detail["current"]["cached_tokens"] == 0
    assert detail["current"]["input_tokens"] == 10


def test_terminal_incomplete_and_nonsend_precede_retry(database: str) -> None:
    proxy = _evidence(attempt_id="proxy-retry", cached_read=_count("proxy_response_cache"))
    proxy["dispatch_kind"] = "retry"
    _insert(
        database,
        [
            _row(
                "still-open",
                "class-order",
                "2026-12-15T18:10:00Z",
                metadata={"terminal_outcome": "incomplete", "dispatch_kind": "retry"},
            ),
            _row(
                "proxy-retry",
                "class-order",
                "2026-12-15T18:11:00Z",
                metadata={"pc16_cache_evidence_v1": proxy},
            ),
            _row(
                "embed-async",
                "class-order",
                "2026-12-15T18:12:00Z",
                call_type="aembedding",
            ),
            _row(
                "rerank-async",
                "class-order",
                "2026-12-15T18:13:00Z",
                call_type="arerank",
            ),
        ],
    )
    report = _report(database)
    _assert_contract(report)
    assert _group(report, attempt_class="incomplete")["attempts"] == 1
    assert _group(report, attempt_class="proxy")["attempts"] == 1
    nongen = [group for group in report["groups"] if group["attempt_class"] == "non_generation"]
    assert sum(group["attempts"] for group in nongen) == 2
    assert report["coverage"]["counted_sends"] == 0
    assert not any(group["attempt_class"] == "retry" for group in report["groups"])


def test_attempt_dispatch_time_splits_one_row_across_the_window(database: str) -> None:
    inside = int(datetime(2026, 12, 15, 12, tzinfo=UTC).timestamp())
    before = int(datetime(2026, 12, 14, 23, tzinfo=UTC).timestamp())
    early = _evidence(attempt_id="early-dispatch", cached_read=_count("positive", 4))
    late = _evidence(attempt_id="late-dispatch", cached_read=_count("positive", 4))
    early["started_at"] = before
    early["completed_at"] = before + 1
    late["started_at"] = inside
    late["completed_at"] = inside + 1
    early_snapshot = {key: value for key, value in early.items() if key not in {"attempts", "conflicts"}}
    late_snapshot = {key: value for key, value in late.items() if key not in {"attempts", "conflicts"}}
    stored = {
        **late,
        "attempts": {
            "early-dispatch": early_snapshot,
            "late-dispatch": late_snapshot,
        },
    }
    _insert(
        database,
        [
            _row(
                "split-row",
                "dispatch",
                "2026-12-15T12:00:00Z",
                input_tokens=4,
                cache_read_input_tokens=4,
                metadata={"pc16_cache_evidence_v1": stored},
            )
        ],
    )
    report = _report(database)
    _assert_contract(report)
    assert report["summary"]["attempts"] == 1
    assert report["summary"]["hits"] == 1


def test_post_compaction_is_not_first_followup(database: str) -> None:
    _insert(
        database,
        [
            _row("compacted", "compact", "2026-12-15T19:00:00Z", is_compact_summary=True),
            _row("after-compact", "compact", "2026-12-15T19:00:10Z"),
        ],
    )
    report = _report(database)
    _assert_contract(report)
    follow = _group(report, phase="post_compaction")
    assert follow["first_followup"] is False
    assert follow["attempts"] == 1


def test_untrusted_predecessor_does_not_leak_and_codex_link_can(database: str) -> None:
    proxy = _evidence(attempt_id="proxy-pred", cached_read=_count("proxy_response_cache"), phase=None)
    sent = _evidence(
        attempt_id="after-proxy",
        cached_read=_count("explicit_zero"),
        phase="warm",
        comparison={
            "availability": "available",
            "reason": None,
            "predecessor_attempt_id": "proxy-pred",
            "fields": {"tools": "removed"},
            "observed_difference": "free text that must not be copied",
            "provider_reported_cause": "this is raw prompt text " + RAW_PROMPT,
        },
    )
    _insert(
        database,
        [
            _row(
                "proxy-pred",
                "leak",
                "2026-12-15T19:20:00Z",
                metadata={"pc16_cache_evidence_v1": proxy},
            ),
            _row(
                "after-proxy",
                "leak",
                "2026-12-15T19:20:10Z",
                metadata={"pc16_cache_evidence_v1": sent},
            ),
            _row(
                "codex-prior",
                "codex",
                "2026-12-15T19:30:00Z",
                input_tokens=9,
                cache_read_input_tokens=1,
                metadata={
                    "codex_prompt_cache_v1": {
                        "account_hash": "a" * 32,
                        "attempts": {"1": {"account_hash": "a" * 32, "litellm_call_id": "codex-prior"}},
                    }
                },
            ),
            _row(
                "codex-next",
                "codex",
                "2026-12-15T19:30:20Z",
                input_tokens=9,
                cache_read_input_tokens=0,
                provider_cache_status="miss",
                provider_cache_miss=True,
                provider_cache_miss_reason="ttl_expired",
                metadata={
                    "codex_prompt_cache_v1": {
                        "account_hash": "a" * 32,
                        "predecessor": {"litellm_call_id": "codex-prior", "ordinal": 1},
                        "attempts": {"1": {"account_hash": "a" * 32, "litellm_call_id": "codex-next"}},
                    }
                },
            ),
        ],
    )
    report = _report(database, details=True)
    _assert_contract(report)
    leaked = next(item for item in report["details"] if item["call_id"] == "after-proxy")
    assert leaked["predecessor_call_id"] is None
    assert leaked["predecessor"]["cached_tokens"] is None
    assert leaked["gap_seconds"] is None
    assert leaked["timing"]["predecessor_end_time"] is None
    assert leaked["observed_difference"] == "removed"
    assert leaked["attributed_cause"] == "unknown"
    assert RAW_PROMPT not in json.dumps(leaked)
    leaked_group = _group(report, group_ref=leaked["group_ref"])
    assert leaked_group["phase"] == "unknown"
    assert leaked_group["history_kind"] == "unknown"
    assert leaked_group["unexplained_prefix_changes"] == 1
    trusted = next(item for item in report["details"] if item["call_id"] == "codex-next")
    assert trusted["predecessor_call_id"] == "codex-prior"
    assert trusted["predecessor"]["input_tokens"] == 9


def test_sql_rejects_blank_filters_and_unbounded_windows(database: str) -> None:
    _insert(database, [_row("visible", "broad", "2026-12-15T21:00:00Z", input_tokens=3, cache_read_input_tokens=1)])
    payload = build_report_parameters(since=SINCE, until=UNTIL, environment=ENV)
    payload["session_id"] = " "
    blank = fetch_prompt_cache_report(payload, container=CONTAINER, database=database)
    assert blank["coverage"]["completeness"] == "gapped"
    assert blank["summary"]["attempts"] == 0
    wide = build_report_parameters(since=SINCE, until=UNTIL, environment=ENV)
    wide["since"] = "2026-10-01T00:00:00Z"
    wide_report = fetch_prompt_cache_report(wide, container=CONTAINER, database=database)
    assert wide_report["coverage"]["completeness"] == "gapped"
    assert wide_report["summary"]["attempts"] == 0
    long_look = build_report_parameters(since=SINCE, until=UNTIL, environment=ENV)
    long_look["lookbehind_seconds"] = 40 * 86400
    look_report = fetch_prompt_cache_report(long_look, container=CONTAINER, database=database)
    assert look_report["coverage"]["completeness"] == "gapped"
    assert look_report["summary"]["attempts"] == 0


def _epoch(text: str) -> float:
    return datetime.fromisoformat(text).timestamp()


def test_prewindow_attempt_counts_without_a_later_session_seed(database: str) -> None:
    evidence = _evidence(
        attempt_id="late-dispatch",
        cached_read=_count("positive", 4),
        input_count=_count("positive", 8),
        phase="cold",
    )
    evidence["started_at"] = _epoch("2026-12-15T12:00:00Z")
    evidence["completed_at"] = _epoch("2026-12-15T12:00:01Z")
    _insert(
        database,
        [
            _row(
                "stored-early",
                "lonely",
                "2026-12-14T23:40:00Z",
                metadata={"pc16_cache_evidence_v1": evidence},
            ),
            _row(
                "other-session",
                "noise",
                "2026-12-14T23:40:00Z",
                input_tokens=5,
                cache_read_input_tokens=5,
            ),
        ],
    )
    report = _report(database)
    _assert_contract(report)
    assert report["coverage"]["scanned_in_window"] == 0
    assert report["coverage"]["predecessor_context_rows"] == 1
    assert report["summary"]["attempts"] == 1
    assert report["summary"]["hits"] == 1
    assert _group(report, attempt_class="sent")["input_tokens"] == 8


def test_explicit_null_clock_is_a_gap_and_merged_cost_is_not_shared(database: str) -> None:
    absent = _evidence(
        attempt_id="legacy-clock",
        cached_read=_count("positive", 3),
        input_count=_count("positive", 6),
    )
    explicit = _evidence(
        attempt_id="null-clock",
        cached_read=_count("positive", 3),
        input_count=_count("positive", 6),
    )
    explicit["started_at"] = None
    explicit["completed_at"] = None
    primary = _evidence(
        attempt_id="merged-a",
        cached_read=_count("positive", 2),
        input_count=_count("positive", 4),
    )
    retry = _evidence(
        attempt_id="merged-b",
        cached_read=_count("explicit_zero"),
        input_count=_count("positive", 4),
    )
    retry["dispatch_kind"] = "retry"
    stored = {
        "schema_version": 1,
        "attempts": {"merged-a": primary, "merged-b": retry},
    }
    _insert(
        database,
        [
            _row(
                "legacy-clock",
                "clocks",
                "2026-12-15T11:00:00Z",
                llm_upstream_elapsed_ms=9,
                response_cost_usd=1.25,
                metadata={"pc16_cache_evidence_v1": absent},
            ),
            _row(
                "null-clock",
                "clocks",
                "2026-12-15T11:05:00Z",
                metadata={"pc16_cache_evidence_v1": explicit},
            ),
            _row(
                "merged-clock",
                "clocks",
                "2026-12-15T11:10:00Z",
                llm_upstream_elapsed_ms=40,
                response_cost_usd=3.5,
                metadata={"pc16_cache_evidence_v1": stored},
            ),
        ],
    )
    report = _report(database)
    _assert_contract(report)
    assert report["summary"]["attempts"] == 3
    assert report["coverage"]["completeness"] == "gapped"
    assert {"kind": "unobservable_dispatch", "count": 1} in report["coverage"]["gaps"]
    legacy = _group(report, attempt_class="sent", latency_ms=9)
    assert legacy["latency_ms"] == 9
    assert legacy["observed_cost_usd"] == 1.25
    merged = [group for group in report["groups"] if group["attempts"] == 1 and group["latency_ms"] is None]
    assert len(merged) == 2
    assert all(group["observed_cost_usd"] is None for group in merged)


def test_sibling_account_and_unmatched_codex_link_do_not_leak(database: str) -> None:
    first = _evidence(
        attempt_id="only-first",
        cached_read=_count("positive", 1),
        input_count=_count("positive", 2),
        digest=None,
    )
    second = _evidence(
        attempt_id="second-attempt",
        cached_read=_count("explicit_zero"),
        input_count=_count("positive", 2),
        digest=None,
    )
    second["attempt_ordinal"] = 2
    first["attempt_ordinal"] = 1
    _insert(
        database,
        [
            _row(
                "shared-row",
                "hashes",
                "2026-12-15T13:00:00Z",
                metadata={
                    "pc16_cache_evidence_v1": {
                        "schema_version": 1,
                        "attempts": {"only-first": first, "second-attempt": second},
                    },
                    "codex_prompt_cache_v1": {
                        "account_hash": "d" * 32,
                        "attempts": {
                            "1": {
                                "account_hash": "e" * 32,
                                "litellm_call_id": "shared-row",
                                "ordinal": 1,
                            },
                            "2": {
                                "litellm_call_id": "shared-row",
                                "ordinal": 2,
                            },
                        },
                    },
                },
            ),
            _row(
                "codex-prior",
                "codex-scope",
                "2026-12-15T13:10:00Z",
                input_tokens=9,
                cache_read_input_tokens=1,
                metadata={
                    "codex_prompt_cache_v1": {
                        "attempts": {"1": {"account_hash": "f" * 32, "litellm_call_id": "codex-prior"}},
                    }
                },
            ),
            _row(
                "codex-next",
                "codex-scope",
                "2026-12-15T13:10:20Z",
                input_tokens=9,
                cache_read_input_tokens=0,
                provider_cache_status="miss",
                provider_cache_miss=True,
                provider_cache_miss_reason="ttl_expired",
                metadata={
                    "codex_prompt_cache_v1": {
                        "attempts": {"1": {"account_hash": "f" * 32, "litellm_call_id": "codex-next"}},
                        "predecessor": {"litellm_call_id": "codex-prior", "ordinal": 9},
                    }
                },
            ),
        ],
    )
    report = _report(database, details=True)
    _assert_contract(report)
    assert _group(report, account_scope="e" * 32)["attempts"] == 1
    assert _group(report, account_scope=None, attempt_class="sent")["attempts"] == 1
    detail = next(item for item in report["details"] if item["call_id"] == "codex-next")
    assert detail["predecessor_call_id"] is None
    assert detail["predecessor"]["input_tokens"] is None
    assert detail["gap_seconds"] is None
    assert detail["timing"]["predecessor_end_time"] is None
    assert _group(report, group_ref=detail["group_ref"])["history_kind"] == "unknown"


def test_attempt_filter_matches_legacy_call_id_only_without_attempt_id(database: str) -> None:
    primary = _evidence(attempt_id="logical-a", cached_read=_count("positive", 1), input_count=_count("positive", 2))
    retry = _evidence(attempt_id="logical-b", cached_read=_count("explicit_zero"), input_count=_count("positive", 2))
    retry["dispatch_kind"] = "retry"
    _insert(
        database,
        [
            _row(
                "parent-call",
                "filter",
                "2026-12-15T14:00:00Z",
                metadata={
                    "pc16_cache_evidence_v1": {
                        "schema_version": 1,
                        "attempts": {"logical-a": primary, "logical-b": retry},
                    }
                },
            )
        ],
    )
    by_parent = _report(database, attempt_id="parent-call")
    assert by_parent["summary"]["attempts"] == 0
    by_retry = _report(database, attempt_id="logical-b")
    assert by_retry["summary"]["attempts"] == 1
    assert _group(by_retry, attempt_class="retry")["attempts"] == 1


def test_partial_column_fallback_requires_absent_xai_evidence(database: str) -> None:
    rows = []
    for state in ("invalid", "error", "unknown"):
        evidence = _evidence(
            attempt_id=f"partial-{state}",
            provider="xai",
            model="grok-4",
            cached_read=_count(state),
            input_count=_count("positive", 999),
        )
        rows.append(
            _row(
                f"partial-{state}",
                "partials",
                "2026-12-15T15:00:00Z",
                provider="xai",
                model="grok-4",
                input_tokens=200,
                cache_read_input_tokens=128,
                provider_cache_status="partial_cache_hit",
                provider_cache_miss=True,
                provider_cache_miss_reason=state,
                metadata={"pc16_cache_evidence_v1": evidence},
            )
        )
    _insert(database, rows)
    report = _report(database, details=True)
    _assert_contract(report)
    assert report["summary"]["hits"] == 0
    assert report["summary"]["measured"] == 0
    assert all(item["token_source"] is None for item in report["details"]) or report["details"] == []


def test_session_relation_new_and_idle_survive_a_missing_lookbehind(database: str) -> None:
    fresh = _evidence(
        attempt_id="relation-new",
        cached_read=_count("explicit_zero"),
        phase=None,
        first_followup=None,
    )
    fresh["classification"]["session_relation"] = "new_session"
    idle = _evidence(
        attempt_id="relation-idle",
        cached_read=_count("explicit_zero"),
        phase=None,
        first_followup=None,
    )
    idle["classification"]["session_relation"] = "idle_gap"
    plain = _evidence(
        attempt_id="relation-plain",
        cached_read=_count("explicit_zero"),
        phase=None,
        first_followup=None,
    )
    _insert(
        database,
        [
            _row("old-new", "rel-new", "2026-12-14T12:00:00Z"),
            _row("old-idle", "rel-idle", "2026-12-14T12:00:00Z"),
            _row("old-plain", "rel-plain", "2026-12-14T12:00:00Z"),
            _row("relation-new", "rel-new", "2026-12-15T16:00:00Z", metadata={"pc16_cache_evidence_v1": fresh}),
            _row("relation-idle", "rel-idle", "2026-12-15T16:10:00Z", metadata={"pc16_cache_evidence_v1": idle}),
            _row("relation-plain", "rel-plain", "2026-12-15T16:20:00Z", metadata={"pc16_cache_evidence_v1": plain}),
        ],
    )
    report = _report(database)
    _assert_contract(report)
    assert _group(report, history_kind="new")["phase"] == "cold"
    assert _group(report, history_kind="idle")["phase"] == "cold"
    assert _group(report, history_kind="unknown", phase="unknown")["attempts"] == 1


def test_mixed_phase_row_uses_dispatch_order_for_first_warm(database: str) -> None:
    cold = _evidence(
        attempt_id="cold-first",
        cached_read=_count("positive", 2),
        input_count=_count("positive", 4),
        phase="cold",
        first_followup=None,
    )
    cold["attempt_ordinal"] = 1
    cold["started_at"] = _epoch("2026-12-15T18:00:00Z")
    cold["completed_at"] = _epoch("2026-12-15T18:00:01Z")
    warm = _evidence(
        attempt_id="warm-next",
        cached_read=_count("positive", 2),
        input_count=_count("positive", 4),
        phase="warm",
        first_followup=None,
        comparison={
            "availability": "available",
            "reason": None,
            "predecessor_attempt_id": "cold-first",
            "append_only": True,
            "fields": {"tools": "equal"},
        },
    )
    warm["attempt_ordinal"] = 2
    warm["started_at"] = _epoch("2026-12-15T18:00:10Z")
    warm["completed_at"] = _epoch("2026-12-15T18:00:11Z")
    later = _evidence(
        attempt_id="warm-later",
        cached_read=_count("positive", 2),
        input_count=_count("positive", 4),
        phase="warm",
        first_followup=None,
        comparison={
            "availability": "available",
            "reason": None,
            "predecessor_attempt_id": "warm-next",
            "append_only": True,
            "fields": {"tools": "equal"},
        },
    )
    later["attempt_ordinal"] = 1
    later["started_at"] = _epoch("2026-12-15T18:00:20Z")
    later["completed_at"] = _epoch("2026-12-15T18:00:21Z")
    proxy = _evidence(attempt_id="proxy-between", cached_read=_count("proxy_response_cache"), phase=None)
    _insert(
        database,
        [
            _row(
                "mixed-row",
                "order",
                "2026-12-15T18:00:00Z",
                metadata={
                    "pc16_cache_evidence_v1": {
                        "schema_version": 1,
                        "attempts": {"cold-first": cold, "warm-next": warm},
                    }
                },
            ),
            _row(
                "proxy-between",
                "order",
                "2026-12-15T18:00:05Z",
                metadata={"pc16_cache_evidence_v1": proxy},
            ),
            _row(
                "warm-later",
                "order",
                "2026-12-15T18:00:20Z",
                metadata={"pc16_cache_evidence_v1": later},
            ),
        ],
    )
    report = _report(database)
    _assert_contract(report)
    assert _group(report, phase="cold")["first_followup"] is False
    assert _group(report, phase="warm", first_followup=True)["attempts"] == 1
    assert _group(report, phase="warm", first_followup=False)["attempts"] == 1
    assert _group(report, attempt_class="proxy")["first_followup"] is False


def test_explicit_null_completion_does_not_borrow_row_end_time(database: str) -> None:
    evidence = _evidence(
        attempt_id="null-complete",
        cached_read=_count("positive", 4),
        input_count=_count("positive", 8),
        phase="cold",
    )
    evidence["completed_at"] = None
    _insert(
        database,
        [
            _row(
                "null-complete",
                "null-complete",
                "2026-12-15T11:20:00Z",
                end_time="2026-12-15T11:20:05Z",
                metadata={"pc16_cache_evidence_v1": evidence},
            )
        ],
    )
    report = _report(database)
    _assert_contract(report)
    assert report["summary"]["measured"] == 0
    assert report["coverage"]["counted_sends"] == 0
    assert report["coverage"]["completeness"] == "complete"
    assert report["coverage"]["gaps"] == []
    incomplete = _group(report, attempt_class="incomplete")
    assert incomplete["attempts"] == 1
    assert incomplete["measured"] == 0


def test_sealed_unsent_null_clock_is_visible_and_not_a_gap(database: str) -> None:
    evidence = _evidence(
        attempt_id="reserved",
        cached_read=_count("missing"),
        phase=None,
        first_followup=None,
    )
    evidence["dispatch_kind"] = "reservation"
    evidence["terminal_outcome"] = "unsent"
    evidence["started_at"] = None
    evidence["completed_at"] = None
    _insert(
        database,
        [
            _row(
                "reserved",
                "reserved",
                "2026-12-15T11:30:00Z",
                end_time="2026-12-15T11:30:05Z",
                metadata={"pc16_cache_evidence_v1": evidence},
            )
        ],
    )
    report = _report(database)
    _assert_contract(report)
    assert report["coverage"]["completeness"] == "complete"
    assert report["coverage"]["gaps"] == []
    assert report["coverage"]["counted_sends"] == 0
    assert report["summary"]["measured"] == 0
    unsent = _group(report, attempt_class="unsent")
    assert unsent["attempts"] == 1
    assert unsent["baseline"] is False


def test_same_attempt_id_does_not_collapse_across_sessions(database: str) -> None:
    evidence = _evidence(
        attempt_id="shared-attempt",
        cached_read=_count("positive", 3),
        input_count=_count("positive", 6),
        phase="cold",
    )
    _insert(
        database,
        [
            _row(
                "call-a",
                "session-a",
                "2026-12-15T12:40:00Z",
                metadata={"pc16_cache_evidence_v1": evidence},
            ),
            _row(
                "call-b",
                "session-b",
                "2026-12-15T12:40:10Z",
                metadata={"pc16_cache_evidence_v1": evidence},
            ),
        ],
    )
    report = _report(database)
    _assert_contract(report)
    assert report["summary"]["attempts"] == 2
    assert report["coverage"]["counted_sends"] == 2
    assert report["summary"]["hits"] == 2


def test_session_relation_survives_an_unresolved_explicit_link(database: str) -> None:
    idle = _evidence(
        attempt_id="idle-linked",
        cached_read=_count("explicit_zero"),
        phase="warm",
        first_followup=True,
        comparison={
            "availability": "available",
            "reason": None,
            "predecessor_attempt_id": "not-in-lookbehind",
        },
    )
    idle["classification"]["session_relation"] = "idle_gap"
    fresh = _evidence(
        attempt_id="new-linked",
        cached_read=_count("explicit_zero"),
        phase="warm",
        first_followup=True,
        comparison={
            "availability": "available",
            "reason": None,
            "predecessor_attempt_id": "also-missing",
        },
    )
    fresh["classification"]["session_relation"] = "new_session"
    _insert(
        database,
        [
            _row("idle-linked", "rel-idle-link", "2026-12-15T16:40:00Z", metadata={"pc16_cache_evidence_v1": idle}),
            _row("new-linked", "rel-new-link", "2026-12-15T16:50:00Z", metadata={"pc16_cache_evidence_v1": fresh}),
        ],
    )
    report = _report(database)
    _assert_contract(report)
    assert _group(report, history_kind="idle")["phase"] == "cold"
    assert _group(report, history_kind="idle")["first_followup"] is False
    assert _group(report, history_kind="new")["phase"] == "cold"
    assert _group(report, history_kind="new")["first_followup"] is False


def test_found_predecessor_without_an_account_is_not_warm(database: str) -> None:
    prior = _evidence(
        attempt_id="bare-prior",
        cached_read=_count("positive", 2),
        input_count=_count("positive", 4),
        phase="cold",
        digest=None,
    )
    current = _evidence(
        attempt_id="bare-next",
        cached_read=_count("explicit_zero"),
        input_count=_count("positive", 4),
        phase="warm",
        first_followup=True,
        digest=None,
        comparison={
            "availability": "available",
            "reason": None,
            "predecessor_attempt_id": "bare-prior",
            "fields": {"tools": "equal"},
        },
    )
    _insert(
        database,
        [
            _row(
                "bare-prior",
                "bare",
                "2026-12-15T17:00:00Z",
                metadata={"pc16_cache_evidence_v1": prior},
            ),
            _row(
                "bare-next",
                "bare",
                "2026-12-15T17:00:20Z",
                metadata={"pc16_cache_evidence_v1": current},
            ),
        ],
    )
    report = _report(database, details=True)
    _assert_contract(report)
    group = _group(report, attempt_class="sent", misses=1)
    assert group["phase"] == "unknown"
    assert group["history_kind"] == "unknown"
    assert group["first_followup"] is False
    detail = next(item for item in report["details"] if item["call_id"] == "bare-next")
    assert detail["predecessor_call_id"] is None
    assert detail["gap_seconds"] is None
    assert detail["timing"]["predecessor_end_time"] is None
    assert detail["predecessor"]["input_tokens"] is None


def test_post_compaction_stays_when_history_is_idle(database: str) -> None:
    idle_after = _evidence(
        attempt_id="after-boundary",
        cached_read=_count("explicit_zero"),
        input_count=_count("positive", 4),
        phase="post_compaction",
        first_followup=False,
        comparison={
            "availability": "available",
            "reason": "compaction_boundary",
        },
    )
    idle_after["classification"]["session_relation"] = "idle_gap"
    _insert(
        database,
        [
            _row(
                "after-boundary",
                "compact-idle",
                "2026-12-15T10:12:00Z",
                metadata={"pc16_cache_evidence_v1": idle_after},
            ),
            _row("historical-after", "compact-hist", "2026-12-15T11:12:00Z"),
            _row("historical-compact", "compact-hist", "2026-12-15T11:00:00Z", is_compact_summary=True),
        ],
    )
    report = _report(database, details=True)
    _assert_contract(report)
    produced = _group(report, phase="post_compaction", history_kind="idle", estimate_quality="producer")
    assert produced["attempts"] == 1
    assert produced["first_followup"] is False
    detail = next(item for item in report["details"] if item["call_id"] == "after-boundary")
    assert detail["predecessor_call_id"] is None
    assert detail["comparison_reason"] == "compaction_boundary"
    historical = _group(report, phase="post_compaction", estimate_quality="historical")
    assert historical["history_kind"] == "idle"
    assert historical["first_followup"] is False


def test_measured_miss_details_keep_final_wire_unavailable(database: str) -> None:
    reasons = ("final_wire_unavailable", "diagnostic_failure", "not-a-closed-reason")
    _insert(
        database,
        [
            _row(
                reason,
                "closed-reasons",
                f"2026-12-15T18:00:0{index}Z",
                metadata={
                    "pc16_cache_evidence_v1": _evidence(
                        attempt_id=reason,
                        cached_read=_count("explicit_zero"),
                        comparison={"availability": "unavailable", "reason": reason},
                    )
                },
            )
            for index, reason in enumerate(reasons)
        ],
    )
    report = _report(database, details=True)
    _assert_contract(report)
    assert report["summary"]["attempts"] == 3
    assert report["summary"]["measured"] == 3
    assert report["summary"]["hits"] == 0
    assert report["summary"]["misses"] == 3
    by_call = {item["call_id"]: item["comparison_reason"] for item in report["details"]}
    assert by_call == {
        "final_wire_unavailable": "final_wire_unavailable",
        "diagnostic_failure": "diagnostic_failure",
        "not-a-closed-reason": "unknown",
    }


def test_unused_prompt_body_stays_out_of_the_report(database: str) -> None:
    sentinel = "unused-prompt-body-sentinel-pc16-r46"
    evidence = _evidence(
        attempt_id="projected-body",
        cached_read=_count("positive", 40),
        input_count=_count("positive", 100),
    )
    _insert(
        database,
        [
            _row(
                "projected-body",
                "projected-body",
                "2026-12-15T09:30:00Z",
                metadata={
                    "pc16_cache_evidence_v1": evidence,
                    "unused_prompt_body": sentinel,
                },
            )
        ],
    )
    report = _report(database)
    _assert_contract(report)
    assert sentinel not in json.dumps(report)
    assert report["summary"]["measured"] == 1
    assert report["summary"]["hits"] == 1
    assert report["summary"]["misses"] == 0
    group = _group(report, estimate_quality="producer")
    assert group["hits"] == 1
    assert group["misses"] == 0
    assert group["input_tokens"] == 100
    assert group["cached_tokens"] == 40
