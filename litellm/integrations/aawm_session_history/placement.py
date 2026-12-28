"""Choose the session history write contract inside the writer transaction."""

from functools import lru_cache
from typing import Any

# Referencing the table takes an AccessShare lock until commit. An atomic
# schema swap cannot invalidate the selected conflict target between queries.
CHECK = """
SELECT relkind = 'p'
FROM pg_catalog.pg_class
WHERE oid = 'public.session_history'::regclass
  AND NOT EXISTS (SELECT FROM ONLY public.session_history LIMIT 0)
"""


async def partitioned(conn: Any) -> bool:
    return await conn.fetchval(CHECK) is True


@lru_cache(maxsize=4)
def upsert(sql: str, call: str, timestamp: str) -> str:
    """Keep the same merge expressions and parameter order on either schema."""
    header = "INSERT INTO public.session_history ("
    values = ") VALUES ("
    conflict = "ON CONFLICT (litellm_call_id)"
    if any(sql.count(marker) != 1 for marker in (header, values, conflict)):
        raise ValueError("Unexpected history upsert shape")
    return (
        sql.replace(header, header + "history_month,", 1)
        .replace(values, values + f"history_stage.month_for({call}, {timestamp}),", 1)
        .replace(conflict, "ON CONFLICT (litellm_call_id, history_month)", 1)
    )


def readback(sql: str, routed: bool) -> str:
    if not routed:
        return sql
    return sql.replace(
        "FROM public.session_history",
        "FROM history_stage.route r JOIN public.session_history h "
        "USING (litellm_call_id, history_month)",
        1,
    )


# Find the two affected neighbours locally, including month-boundary gaps.
UPDATE_GAPS = """
WITH inserted AS (
    SELECT
        id,
        session_id,
        started AS current_started_at
    FROM history_stage.route
    WHERE litellm_call_id = ANY($1::text[])
),
affected AS (
    SELECT id
    FROM inserted
    UNION
    SELECT next_sh.id
    FROM inserted
    JOIN LATERAL (
        SELECT sh.id
        FROM history_stage.route sh
        WHERE sh.session_id = inserted.session_id
          AND NOT sh.waiting
          AND (sh.started, sh.id)
              > (inserted.current_started_at, inserted.id)
        ORDER BY sh.started ASC, sh.id ASC
        LIMIT 1
    ) next_sh ON TRUE
),
target AS (
    SELECT
        sh.id, sh.history_month,
        sh.session_id,
        sh.started AS current_started_at
    FROM history_stage.route sh
    JOIN affected ON affected.id = sh.id
),
derived AS (
    SELECT
        target.id, target.history_month,
        CASE
            WHEN previous.end_time IS NULL THEN NULL
            WHEN target.current_started_at >= previous.end_time THEN
                EXTRACT(EPOCH FROM (target.current_started_at - previous.end_time)) * 1000.0
            ELSE NULL
        END AS previous_response_to_current_request_ms
    FROM target
    LEFT JOIN LATERAL (
        SELECT sh.end_time
        FROM history_stage.route sh
        WHERE sh.session_id = target.session_id
          AND NOT sh.waiting
          AND (sh.started, sh.id)
              < (target.current_started_at, target.id)
        ORDER BY sh.started DESC, sh.id DESC
        LIMIT 1
    ) previous ON TRUE
)
update public.session_history sh set previous_response_to_current_request_ms=derived.previous_response_to_current_request_ms
from derived where sh.id=derived.id and sh.history_month=derived.history_month and sh.previous_response_to_current_request_ms is distinct from derived.previous_response_to_current_request_ms
"""


ACTIVITY = "session_history_tool_activity"
SNAPSHOTS = "session_history_tool_definition_snapshots"
AUDIT = "aawm_alias_routing_audit"

_RELATED = {
    ACTIVITY: ("litellm_call_id, tool_index", "activity_time($1, $7, now())"),
    SNAPSHOTS: ("session_id, snapshot_hash", "snapshot_time($1, $2, now())"),
    AUDIT: ("event_key", "audit_time($1, now())"),
}


def related_check(table: str) -> str:
    if table not in _RELATED:
        raise ValueError("Unknown session table")
    return CHECK.replace("public.session_history", "public." + table)


@lru_cache(maxsize=4)
def related_upsert(table: str, sql: str, *, backfill: bool = False) -> str:
    """Reuse the first creation timestamp when a tool or audit event retries."""
    keys, lookup = _RELATED[table]
    conflict = f"ON CONFLICT ({keys})"
    header = f"INSERT INTO public.{table} ("
    if any(sql.count(part) != 1 for part in (header, ") VALUES (", conflict)):
        raise ValueError("Unexpected related history upsert shape")
    sql = sql.replace(conflict, f"ON CONFLICT ({keys}, created_at)", 1)
    if backfill:
        # This statement already supplies created_at as its first argument.
        return sql.replace("%s", "history_stage.activity_time(%s, %s, %s)", 1)
    return sql.replace(header, header + "created_at,", 1).replace(
        ") VALUES (", ") VALUES (history_stage." + lookup + ",", 1
    )


async def write_related(conn: Any, table: str, sql: str, payloads: Any) -> None:
    if await conn.fetchval(related_check(table)) is True:
        sql = related_upsert(table, sql)
    await conn.executemany(sql, payloads)
