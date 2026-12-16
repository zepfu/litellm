"""Read-only PC16 prompt-cache report CLI.

Validates the requested window, binds it as one jsonb parameter, and prints
the ``report`` column from ``scripts/prompt_cache_report.sql``. Classification
and rates stay in that statement. This module does not open a DSN and never
prints database credentials.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

SQL_PATH = Path(__file__).resolve().parent / "prompt_cache_report.sql"
_REQUIRED_DATABASE = "aawm_tristore"
_FIXTURE_DATABASE_RE = re.compile(r"\Apc16_report_fixture_[A-Za-z0-9_]+\Z")
_CONTAINER_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")
_PRESETS = {"1h": 3600, "24h": 86400, "48h": 172800, "7d": 604800}
_MAX_WINDOW = timedelta(days=31)
_DEFAULT_TIMEOUT_SECONDS = 15
_LONG_WINDOW_TIMEOUT_SECONDS = 45
_LONG_WINDOW = timedelta(hours=48)
_MAX_TIMEOUT_SECONDS = 60
_DEFAULT_LIMIT = 50
_MAX_LIMIT = 200
_DEFAULT_GROUP_LIMIT = 1000
_MAX_GROUP_LIMIT = 2000


def _parse_utc_instant(value: str, *, field: str) -> datetime:
    text = str(value).strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise SystemExit(f"--{field} must be an ISO-8601 instant") from exc
    if parsed.tzinfo is None:
        raise SystemExit(f"--{field} must be a timezone-aware ISO-8601 instant")
    return parsed.astimezone(UTC)


def _format_utc(value: datetime) -> str:
    utc_value = value.astimezone(UTC).replace(tzinfo=None)
    text = utc_value.isoformat(timespec="microseconds").removesuffix(".000000")
    return text + "Z"


def _optional_text(value: str | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _filter_text(value: str | None, flag: str) -> str | None:
    """Keep an omitted filter empty. A blank explicit filter must not broaden."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        raise SystemExit(f"--{flag} must not be blank")
    return text


def _scrub(text: str) -> str:
    redacted: list[str] = []
    for line in text.splitlines():
        lowered = line.lower()
        if "password" in lowered or "://" in line or "pgpass" in lowered or "credential" in lowered:
            redacted.append("redacted")
        else:
            redacted.append(line)
    return "\n".join(redacted)


def resolve_database(fixture_database: str | None) -> str:
    """Return aawm_tristore, or a throwaway fixture name. Never echo a DSN."""
    if fixture_database is None or not str(fixture_database).strip():
        return _REQUIRED_DATABASE
    name = str(fixture_database).strip()
    if _FIXTURE_DATABASE_RE.fullmatch(name):
        return name
    raise SystemExit("refusing database other than aawm_tristore")


def resolve_container(container: str) -> str:
    name = str(container).strip()
    if _CONTAINER_RE.fullmatch(name):
        return name
    raise SystemExit("refusing container name")


def build_report_parameters(
    *,
    since: str | None = None,
    until: str | None = None,
    environment: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    endpoint: str | None = None,
    alias: str | None = None,
    account_scope: str | None = None,
    revision: str | None = None,
    workload: str | None = None,
    phase: str | None = None,
    session_id: str | None = None,
    attempt_id: str | None = None,
    details: bool = False,
    limit: int = _DEFAULT_LIMIT,
    group_limit: int = _DEFAULT_GROUP_LIMIT,
    preset: str | None = None,
    statement_timeout_seconds: int | None = None,
) -> dict[str, Any]:
    """Validate CLI bounds and return the jsonb payload. Does not query."""
    if preset is not None and preset not in _PRESETS:
        raise SystemExit("--preset must be one of 1h, 24h, 48h, 7d")
    if preset is not None and since is not None:
        raise SystemExit("--preset cannot be combined with --since")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit > _MAX_LIMIT:
        raise SystemExit(f"--limit must be an integer from 1 to {_MAX_LIMIT}")
    if (
        isinstance(group_limit, bool)
        or not isinstance(group_limit, int)
        or group_limit < 1
        or group_limit > _MAX_GROUP_LIMIT
    ):
        raise SystemExit(f"--group-limit must be an integer from 1 to {_MAX_GROUP_LIMIT}")
    explicit_timeout = statement_timeout_seconds is not None
    if explicit_timeout and (
        isinstance(statement_timeout_seconds, bool)
        or not isinstance(statement_timeout_seconds, int)
        or statement_timeout_seconds < 1
        or statement_timeout_seconds > _MAX_TIMEOUT_SECONDS
    ):
        raise SystemExit(f"--statement-timeout-seconds must be an integer from 1 to {_MAX_TIMEOUT_SECONDS}")
    if not explicit_timeout:
        statement_timeout_seconds = _DEFAULT_TIMEOUT_SECONDS

    since_value = _optional_text(since)
    until_value = _optional_text(until)
    if preset is not None:
        until_dt = _parse_utc_instant(until_value, field="until") if until_value is not None else datetime.now(UTC)
        since_dt = until_dt - timedelta(seconds=_PRESETS[preset])
        since_value = _format_utc(since_dt)
        until_value = _format_utc(until_dt)
    else:
        since_dt = _parse_utc_instant(since_value, field="since") if since_value is not None else None
        until_dt = _parse_utc_instant(until_value, field="until") if until_value is not None else None
        if since_dt is not None:
            since_value = _format_utc(since_dt)
        if until_dt is not None:
            until_value = _format_utc(until_dt)

    if since_dt is not None and until_dt is not None:
        if since_dt >= until_dt:
            raise SystemExit("--since must be earlier than --until")
        if until_dt - since_dt > _MAX_WINDOW:
            raise SystemExit("window must not exceed 31 days")
        if until_dt - since_dt >= _LONG_WINDOW and not explicit_timeout:
            statement_timeout_seconds = _LONG_WINDOW_TIMEOUT_SECONDS

    return {
        "since": since_value,
        "until": until_value,
        "environment": _filter_text(environment, "--environment"),
        "provider": _filter_text(provider, "--provider"),
        "model": _filter_text(model, "--model"),
        "endpoint": _filter_text(endpoint, "--endpoint"),
        "alias": _filter_text(alias, "--alias"),
        "account_scope": _filter_text(account_scope, "--account-scope"),
        "revision": _filter_text(revision, "--revision"),
        "workload": _filter_text(workload, "--workload"),
        "phase": _filter_text(phase, "--phase"),
        "session_id": _filter_text(session_id, "--session-id"),
        "attempt_id": _filter_text(attempt_id, "--attempt-id"),
        "details": bool(details),
        "limit": limit,
        "group_limit": group_limit,
        "statement_timeout_seconds": statement_timeout_seconds,
    }


def _psql_script(sql: str, payload: str, timeout_seconds: int) -> str:
    tag = "pc16json"
    while f"${tag}$" in payload or f"${tag}$" in sql:
        tag += "x"
    statement = sql.strip()
    if statement.endswith(";"):
        statement = statement[:-1].rstrip()
    return (
        "BEGIN TRANSACTION READ ONLY;\n"
        f"SET LOCAL statement_timeout = '{int(timeout_seconds)}s';\n"
        "SET LOCAL jit = off;\n"
        "PREPARE pc16_prompt_cache_report (jsonb) AS\n"
        f"{statement}\n"
        ";\n"
        f"EXECUTE pc16_prompt_cache_report (${tag}${payload}${tag}$);\n"
        "COMMIT;\n"
    )


def fetch_prompt_cache_report_text(
    parameters: Mapping[str, Any],
    *,
    container: str,
    database: str,
) -> str:
    """Execute the shipped SQL file and return the report column text."""
    container_name = resolve_container(container)
    if database == _REQUIRED_DATABASE or database is None or database == "":
        database_name = _REQUIRED_DATABASE
    else:
        database_name = resolve_database(str(database))

    timeout_seconds = int(parameters.get("statement_timeout_seconds") or _DEFAULT_TIMEOUT_SECONDS)
    if timeout_seconds < 1 or timeout_seconds > _MAX_TIMEOUT_SECONDS:
        raise SystemExit(f"--statement-timeout-seconds must be an integer from 1 to {_MAX_TIMEOUT_SECONDS}")
    payload_values = {
        key: parameters.get(key)
        for key in (
            "since",
            "until",
            "environment",
            "provider",
            "model",
            "endpoint",
            "alias",
            "account_scope",
            "revision",
            "workload",
            "phase",
            "session_id",
            "attempt_id",
            "details",
            "limit",
            "group_limit",
            "lookbehind_seconds",
            "comparison_gap_seconds",
        )
    }
    payload = json.dumps(payload_values, sort_keys=True, separators=(",", ":"))
    sql = SQL_PATH.read_text(encoding="utf-8")
    script = _psql_script(sql, payload, timeout_seconds)
    completed = subprocess.run(
        [
            "docker",
            "exec",
            "-i",
            container_name,
            "psql",
            "-U",
            "aawm",
            "-d",
            database_name,
            "-v",
            "ON_ERROR_STOP=1",
            "-X",
            "-q",
            "-A",
            "-t",
        ],
        input=script,
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        detail = _scrub(completed.stderr or completed.stdout or "psql failed")
        raise SystemExit(detail or "psql failed")
    report_text = completed.stdout.strip()
    if not report_text.startswith("{"):
        detail = _scrub(completed.stderr or completed.stdout or "report was empty")
        raise SystemExit(detail or "report was empty")
    return report_text


def fetch_prompt_cache_report(
    parameters: Mapping[str, Any],
    *,
    container: str,
    database: str,
) -> dict[str, Any]:
    """Return the shipped report parsed as JSON. Rates are not recomputed."""
    report = json.loads(fetch_prompt_cache_report_text(parameters, container=container, database=database))
    if not isinstance(report, dict):
        raise SystemExit("report must be a JSON object")
    return report


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Print the read-only PC16 prompt-cache report from public.session_history. "
            "The SQL file classifies rows and computes rates."
        )
    )
    parser.add_argument("--since", help="Window start, exclusive, timezone-aware ISO-8601.")
    parser.add_argument("--until", help="Window end, inclusive, timezone-aware ISO-8601.")
    parser.add_argument("--environment", help="Exact litellm_environment value.")
    parser.add_argument("--format", choices=("json",), default="json")
    parser.add_argument("--provider")
    parser.add_argument("--model")
    parser.add_argument("--endpoint")
    parser.add_argument("--alias")
    parser.add_argument("--account-scope")
    parser.add_argument("--revision")
    parser.add_argument("--workload")
    parser.add_argument("--phase")
    parser.add_argument("--session-id")
    parser.add_argument("--attempt-id")
    parser.add_argument("--details", action="store_true")
    parser.add_argument("--limit", type=int, default=_DEFAULT_LIMIT)
    parser.add_argument("--group-limit", type=int, default=_DEFAULT_GROUP_LIMIT)
    parser.add_argument("--preset", choices=tuple(_PRESETS))
    parser.add_argument("--via-docker", required=True, help="Postgres container name, for example aawm-dev-postgresql.")
    parser.add_argument("--fixture-database", help="Throwaway database named pc16_report_fixture_*.")
    parser.add_argument("--statement-timeout-seconds", type=int, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Validate arguments, run the shipped SQL, and print its report column."""
    args = _build_arg_parser().parse_args(list(argv) if argv is not None else None)
    parameters = build_report_parameters(
        since=args.since,
        until=args.until,
        environment=args.environment,
        provider=args.provider,
        model=args.model,
        endpoint=args.endpoint,
        alias=args.alias,
        account_scope=args.account_scope,
        revision=args.revision,
        workload=args.workload,
        phase=args.phase,
        session_id=args.session_id,
        attempt_id=args.attempt_id,
        details=bool(args.details),
        limit=args.limit,
        group_limit=args.group_limit,
        preset=args.preset,
        statement_timeout_seconds=args.statement_timeout_seconds,
    )
    database = resolve_database(args.fixture_database)
    report_text = fetch_prompt_cache_report_text(
        parameters,
        container=args.via_docker,
        database=database,
    )
    print(report_text)  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
