"""Execute the shipped PC16 cache-evidence upsert against PostgreSQL 18.

The attempts expression used to concatenate an unparenthesized jsonb ``->``
with ``-``. PostgreSQL then parsed two unknown literals as subtraction.
"""

import json
import subprocess
import sys
import uuid
from typing import Any

from litellm.integrations.aawm_session_history.pc16_cache_comparison import (
    clear_pc16_predecessor_registry,
)
from litellm.integrations.aawm_session_history.record import (
    _pc16_retained_evidence_from_rows,
)
from litellm.integrations.aawm_session_history.sql import (
    _AAWM_SESSION_HISTORY_INSERT_SQL,
    _AAWM_SESSION_HISTORY_PC16_EVIDENCE_READBACK_SQL,
    _AAWM_SESSION_HISTORY_TABLE_SQL,
    _PC16_INCOMING_ATTEMPTS,
    _PC16_STORED_ATTEMPTS,
)
from litellm.integrations.aawm_session_history.writer import (
    _pc16_records_for_durable_acceptance,
)

_ADMIN_DATABASE = "postgres"
_DB_PREFIX = "pc16_upsert_fixture_"
_PSQL = ("docker", "exec", "-i", "aawm-dev-postgresql", "psql")
_SESSION_ID = "pc16-upsert"
_MODEL = "gpt-test"
_STARTED_AT = "2026-12-16 00:00:00+00"
_ENDED_AT = "2026-12-16 00:00:01+00"

_FIRST_ATTEMPT = {
    "schema_version": 1,
    "attempt_id": "attempt-1",
    "terminal_outcome": "completed",
    "dispatch_kind": "initial",
    "marker": "sealed-body",
}
_SECOND_ATTEMPT = {
    "schema_version": 1,
    "attempt_id": "attempt-2",
    "terminal_outcome": "failed",
    "dispatch_kind": "retry",
    "marker": "other-body",
}
_CONTRADICTION = {
    "schema_version": 1,
    "attempt_id": "attempt-1",
    "terminal_outcome": "failed",
    "dispatch_kind": "initial",
    "marker": "rewritten-body",
}
_NO_ATTEMPT = {"schema_version": 1, "cached_read": {"count": 0}}


def _sql_text(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _require_fixture_name(name: str) -> None:
    suffix = name[len(_DB_PREFIX) :]
    if (
        not name.startswith(_DB_PREFIX)
        or len(suffix) != 32
        or any(character not in "0123456789abcdef" for character in suffix)
    ):
        raise AssertionError("refusing unexpected database name " + name)


def _psql(database: str, sql: str) -> str:
    if database == "aawm_tristore":
        raise AssertionError("refusing to connect to aawm_tristore")
    completed = subprocess.run(
        [
            *_PSQL,
            "-U",
            "postgres",
            "-d",
            database,
            "-v",
            "ON_ERROR_STOP=1",
            "-X",
            "-A",
            "-t",
            "-q",
        ],
        input=sql,
        text=True,
        capture_output=True,
        check=False,
    )
    if completed.returncode != 0:
        raise AssertionError(
            "psql failed on " + database + ":\n" + completed.stderr + completed.stdout
        )
    return completed.stdout.strip()


def _database_owner(name: str) -> str:
    _require_fixture_name(name)
    return _psql(
        _ADMIN_DATABASE,
        "SELECT pg_get_userbyid(datdba) FROM pg_database WHERE datname = " + _sql_text(name) + ";",
    )


def _create_fixture_database(name: str) -> str:
    _require_fixture_name(name)
    exists = _psql(
        _ADMIN_DATABASE,
        "SELECT CASE WHEN EXISTS (SELECT 1 FROM pg_database WHERE datname = "
        + _sql_text(name)
        + ") THEN 'yes' ELSE 'no' END;",
    )
    if exists != "no":
        raise AssertionError("refusing to create existing database " + name)
    _psql(
        _ADMIN_DATABASE,
        "CREATE DATABASE " + name + " OWNER aawm;",
    )
    owner = _database_owner(name)
    if owner != "aawm":
        raise AssertionError("leaving " + name + " in place; owner is " + owner)
    version = _psql(_ADMIN_DATABASE, "SELECT version();")
    sys.stderr.write("pc16_postgres_version=" + version + "\n")
    sys.stderr.write("pc16_upsert_fixture_database=" + name + "\n")
    return version


def _drop_fixture_database(name: str) -> None:
    _require_fixture_name(name)
    owner = _database_owner(name)
    activity = _psql(
        _ADMIN_DATABASE,
        "SELECT count(*) FROM pg_stat_activity WHERE datname = " + _sql_text(name) + ";",
    )
    if owner != "aawm" or activity != "0":
        raise AssertionError(
            "refusing to drop " + name + "; owner=" + owner + " activity=" + activity
        )
    _psql(_ADMIN_DATABASE, "DROP DATABASE " + name + ";")


def _split_sql_commas(text: str) -> list[str]:
    parts: list[str] = []
    chunk: list[str] = []
    depth = 0
    for character in text:
        if character == "(":
            depth += 1
        elif character == ")":
            depth -= 1
        if character == "," and depth == 0:
            parts.append("".join(chunk).strip())
            chunk = []
            continue
        chunk.append(character)
    if chunk:
        parts.append("".join(chunk).strip())
    return parts


def _create_table_types() -> dict[str, str]:
    statement = _AAWM_SESSION_HISTORY_TABLE_SQL.strip()
    body = statement[statement.index("(") + 1 : statement.rindex(")")]
    types: dict[str, str] = {}
    for part in _split_sql_commas(body):
        if not part:
            continue
        name, type_sql = part.split(" ", 1)
        if name.upper() in {"CONSTRAINT", "PRIMARY", "UNIQUE", "CHECK", "FOREIGN"}:
            continue
        types[name] = type_sql
    return types


def _insert_columns_and_slots() -> Any:
    statement = _AAWM_SESSION_HISTORY_INSERT_SQL
    column_text = statement.split(") VALUES (", 1)[0]
    column_text = column_text.split("(", 1)[1]
    values_text = statement.split(") VALUES (", 1)[1]
    values_text = values_text.split("ON CONFLICT", 1)[0].strip().removesuffix(")")
    columns = [part.strip() for part in _split_sql_commas(column_text) if part.strip()]
    slots = _split_sql_commas(values_text)
    return columns, slots


def _not_null_literal(column: str, type_sql: str) -> str | None:
    if "NOT NULL" not in type_sql.upper():
        return None
    upper = type_sql.upper()
    if upper.startswith("JSONB"):
        if column == "tool_names":
            return "'[]'"
        return "'{}'"
    if upper.startswith("BOOLEAN"):
        return "FALSE"
    if upper.startswith(("INTEGER", "DOUBLE")):
        return "0"
    raise AssertionError("unsupported NOT NULL column " + column + " " + type_sql)


def _upsert_literals(call_id: str, metadata: dict[str, Any]) -> list[str]:
    types = _create_table_types()
    columns, slots = _insert_columns_and_slots()
    if len(columns) != len(slots):
        raise AssertionError("insert column and value counts differ")
    overrides = {
        "litellm_call_id": _sql_text(call_id),
        "session_id": _sql_text(_SESSION_ID),
        "provider": _sql_text("openai"),
        "model": _sql_text(_MODEL),
        "call_type": _sql_text("responses"),
        "start_time": _sql_text(_STARTED_AT),
        "end_time": _sql_text(_ENDED_AT),
        "metadata": _sql_text(json.dumps(metadata, sort_keys=True)),
    }
    literals = [""] * 130
    assigned = set()
    for column, slot in zip(columns, slots):
        if column not in types:
            raise AssertionError("insert column missing from shipped CREATE TABLE: " + column)
        if not slot.startswith("$"):
            continue
        number_text = slot[1:].split(":", 1)[0]
        number = int(number_text)
        if column in overrides:
            literal = overrides[column]
        else:
            literal = _not_null_literal(column, types[column])
            if literal is None:
                literal = "NULL"
        literals[number] = literal
        assigned.add(number)
    missing = [number for number in range(1, 130) if number not in assigned]
    if missing:
        raise AssertionError("insert placeholders were not assigned: " + str(missing))
    return literals[1:]


def _execute_upsert(database: str, call_id: str, metadata: dict[str, Any]) -> None:
    literals = _upsert_literals(call_id, metadata)
    _psql(
        database,
        "PREPARE pc16_upsert AS\n" + _AAWM_SESSION_HISTORY_INSERT_SQL + ";\n"
        "EXECUTE pc16_upsert (" + ", ".join(literals) + ");\n"
        "DEALLOCATE pc16_upsert;\n",
    )


def _metadata_for(evidence: dict[str, Any]) -> dict[str, Any]:
    return {"note": "keep", "pc16_cache_evidence_v1": evidence}


def _attempt_body(evidence: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in evidence.items() if key not in {"attempts", "conflicts"}}


def _select_attempts(database: str, expression: str, evidence: dict[str, Any], alias: str) -> Any:
    if alias not in {"session_history", "excluded"}:
        raise AssertionError("unexpected attempts alias " + alias)
    payload = json.dumps(evidence, sort_keys=True)
    if "$pc16$" in payload:
        raise AssertionError("evidence payload collides with the dollar quote")
    row = _psql(
        database,
        "SELECT (" + expression + ")::text FROM ("
        "SELECT jsonb_build_object('pc16_cache_evidence_v1', $pc16$"
        + payload
        + "$pc16$::jsonb) AS metadata) AS "
        + alias
        + ";",
    )
    return json.loads(row)


def _row_json(database: str, call_id: str) -> Any:
    return json.loads(
        _psql(
            database,
            "SELECT to_jsonb(session_history)::text FROM public.session_history "
            "WHERE litellm_call_id = " + _sql_text(call_id) + ";",
        )
    )


def _stored_evidence(database: str, call_id: str) -> Any:
    return json.loads(
        _psql(
            database,
            "SELECT (metadata -> 'pc16_cache_evidence_v1')::text FROM public.session_history "
            "WHERE litellm_call_id = " + _sql_text(call_id) + ";",
        )
    )


def _assert_attempts_expression(database: str) -> None:
    sealed = dict(_FIRST_ATTEMPT)
    sealed["conflicts"] = {"attempt-1": True}
    assert _select_attempts(database, _PC16_STORED_ATTEMPTS, sealed, "session_history") == {
        "attempt-1": _FIRST_ATTEMPT
    }
    assert _select_attempts(database, _PC16_INCOMING_ATTEMPTS, sealed, "excluded") == {
        "attempt-1": _FIRST_ATTEMPT
    }
    nested = {"schema_version": 1, "attempts": {"attempt-1": _attempt_body(_FIRST_ATTEMPT)}}
    assert _select_attempts(database, _PC16_STORED_ATTEMPTS, nested, "session_history") == nested["attempts"]
    assert _select_attempts(database, _PC16_STORED_ATTEMPTS, _NO_ATTEMPT, "session_history") == {}


def _assert_equal_replay_is_unchanged(database: str) -> None:
    call_id = "call-equal"
    metadata = _metadata_for(_FIRST_ATTEMPT)
    _execute_upsert(database, call_id, metadata)
    table_attempts = json.loads(
        _psql(
            database,
            "SELECT (" + _PC16_STORED_ATTEMPTS + ")::text FROM public.session_history "
            "WHERE litellm_call_id = " + _sql_text(call_id) + ";",
        )
    )
    assert table_attempts == {"attempt-1": _FIRST_ATTEMPT}
    before = _row_json(database, call_id)
    _execute_upsert(database, call_id, metadata)
    assert _row_json(database, call_id) == before
    assert _stored_evidence(database, call_id) == _FIRST_ATTEMPT


def _assert_second_attempt_is_kept(database: str) -> None:
    call_id = "call-second"
    _execute_upsert(database, call_id, _metadata_for(_FIRST_ATTEMPT))
    _execute_upsert(database, call_id, _metadata_for(_SECOND_ATTEMPT))
    evidence = _stored_evidence(database, call_id)
    assert evidence["schema_version"] == 1
    assert evidence["attempts"]["attempt-1"] == _FIRST_ATTEMPT
    assert evidence["attempts"]["attempt-2"] == _SECOND_ATTEMPT
    assert "conflicts" not in evidence


def _assert_contradiction_keeps_first_and_sticky_conflict(database: str) -> None:
    call_id = "call-conflict"
    _execute_upsert(database, call_id, _metadata_for(_FIRST_ATTEMPT))
    _execute_upsert(database, call_id, _metadata_for(_CONTRADICTION))
    evidence = _stored_evidence(database, call_id)
    assert evidence["attempts"]["attempt-1"] == _FIRST_ATTEMPT
    assert evidence["conflicts"]["attempt-1"] is True
    assert "rewritten-body" not in json.dumps(evidence)
    _execute_upsert(database, call_id, _metadata_for(_FIRST_ATTEMPT))
    replayed = _stored_evidence(database, call_id)
    assert replayed["attempts"]["attempt-1"] == _FIRST_ATTEMPT
    assert replayed["conflicts"]["attempt-1"] is True


def _assert_missing_attempt_id_does_not_erase(database: str) -> None:
    call_id = "call-no-attempt"
    _execute_upsert(database, call_id, _metadata_for(_FIRST_ATTEMPT))
    _execute_upsert(database, call_id, _metadata_for(_SECOND_ATTEMPT))
    before = _stored_evidence(database, call_id)
    assert set(before["attempts"]) == {"attempt-1", "attempt-2"}
    _execute_upsert(database, call_id, _metadata_for(_NO_ATTEMPT))
    assert _stored_evidence(database, call_id) == before


def test_pc16_cache_evidence_upsert_executes_parenthesized_jsonb_minus() -> None:
    name = _DB_PREFIX + uuid.uuid4().hex
    owned = False
    try:
        _create_fixture_database(name)
        owned = True
        _psql(name, _AAWM_SESSION_HISTORY_TABLE_SQL.strip() + ";")
        _assert_attempts_expression(name)
        _assert_equal_replay_is_unchanged(name)
        _assert_second_attempt_is_kept(name)
        _assert_contradiction_keeps_first_and_sticky_conflict(name)
        _assert_missing_attempt_id_does_not_erase(name)
        _assert_cold_conflict_replay_keeps_the_stored_attempt(name)
    finally:
        if owned:
            _drop_fixture_database(name)


def _readback_rows(database: str, call_id: str) -> list[tuple[str, str]]:
    text = _psql(
        database,
        "PREPARE pc16_read AS\n"
        + _AAWM_SESSION_HISTORY_PC16_EVIDENCE_READBACK_SQL
        + ";\nEXECUTE pc16_read (ARRAY["
        + _sql_text(call_id)
        + "]::text[]);\nDEALLOCATE pc16_read;\n",
    )
    rows = []
    for line in text.splitlines():
        call, raw = line.split("|", 1)
        rows.append((call, raw))
    return rows


def _assert_cold_conflict_replay_keeps_the_stored_attempt(database: str) -> None:
    call_id = "call-cold-conflict"
    clear_pc16_predecessor_registry()
    try:
        _execute_upsert(database, call_id, _metadata_for(_FIRST_ATTEMPT))
        stored = _pc16_retained_evidence_from_rows(_readback_rows(database, call_id))
        first_record = {
            "litellm_call_id": call_id,
            "metadata": _metadata_for(_FIRST_ATTEMPT),
        }
        assert _pc16_records_for_durable_acceptance(
            [first_record],
            {"pc16_retained_evidence": stored},
        ) == [first_record]

        _execute_upsert(database, call_id, _metadata_for(_CONTRADICTION))
        clear_pc16_predecessor_registry()
        conflicted = _pc16_retained_evidence_from_rows(_readback_rows(database, call_id))
        contradictory_record = {
            "litellm_call_id": call_id,
            "metadata": _metadata_for(_CONTRADICTION),
        }
        assert _pc16_records_for_durable_acceptance(
            [contradictory_record],
            {"pc16_retained_evidence": conflicted},
        ) == []
        assert _pc16_records_for_durable_acceptance(
            [first_record],
            {"pc16_retained_evidence": conflicted},
        ) == [first_record]
        retained = conflicted[call_id]
        assert retained["attempts"]["attempt-1"]["marker"] == "sealed-body"
        assert retained["conflicts"]["attempt-1"] is True
        assert _pc16_records_for_durable_acceptance([contradictory_record], None) == []
    finally:
        clear_pc16_predecessor_registry()
