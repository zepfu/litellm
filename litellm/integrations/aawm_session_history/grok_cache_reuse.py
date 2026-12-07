"""Read-only D1-806 Grok cache-reuse share reporter.

One bounded ``SELECT`` of ``provider='xai'`` inference rows in
``[since, until)`` for one environment. The statement has no window
function. Share math stays in ``summarize_cache_reuse``; this module
only adapts the selected columns onto that row shape.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

from litellm.integrations.aawm_session_history.codex_prompt_cache_drops import (
    _REQUIRED_DATABASE_NAME,
    validate_limit_and_timeout,
)
from litellm.integrations.aawm_session_history.grok_prompt_cache import (
    summarize_cache_reuse,
)
from litellm.integrations.aawm_session_history.writer import (
    _get_aawm_session_history_pool,
)

# Parameters: $1 since, $2 until, $3 environment.
# Side-channel flags match the drop query. Rows are returned; the share
# predicate is applied in Python by ``summarize_cache_reuse``.
GROK_CACHE_REUSE_ROWS_SQL = """
SELECT
    sh.input_tokens,
    sh.cache_read_input_tokens,
    sh.provider_cache_miss,
    sh.provider_cache_miss_reason,
    (COALESCE(sh.metadata ->> 'grok_side_channel', 'false') = 'true'
        OR COALESCE(sh.metadata -> 'grok_prompt_cache_v1' ->> 'side_channel', 'false') = 'true'
    ) AS side_channel
FROM public.session_history AS sh
WHERE sh.provider = 'xai'
  AND sh.litellm_environment = $3::text
  AND sh.start_time >= $1::timestamptz
  AND sh.start_time < $2::timestamptz
  AND COALESCE(sh.call_type, '') <> 'wait_accounting'
ORDER BY sh.start_time ASC, sh.id ASC
"""

_CURRENT_DATABASE_SQL = "SELECT current_database()"


def _side_channel(value: Any) -> bool:
    if value is True:
        return True
    return isinstance(value, str) and value.strip().lower() == "true"


def row_to_reuse_summary_input(record: Mapping[str, Any]) -> dict[str, Any]:
    """Adapt one SELECT-shaped row onto ``summarize_cache_reuse`` inputs.

    A present ``cache_read_input_tokens`` (including an explicit ``0``) is
    reported usage. SQL ``NULL`` stays absent and is not a reported zero.
    Side-channel flags already used by the drop query are preserved.
    """
    cached = record.get("cache_read_input_tokens")
    if cached is None and "cached_tokens" in record:
        cached = record.get("cached_tokens")
    usage_present = cached is not None
    return {
        "input_tokens": record.get("input_tokens"),
        "cached_tokens": cached,
        "cache_read_input_tokens": cached,
        "usage_present": usage_present,
        "provider_cache_miss": record.get("provider_cache_miss")
        if isinstance(record.get("provider_cache_miss"), bool)
        else None,
        "provider_cache_miss_reason": record.get("provider_cache_miss_reason")
        if isinstance(record.get("provider_cache_miss_reason"), str)
        else None,
        "side_channel": _side_channel(record.get("side_channel")) or _side_channel(record.get("grok_side_channel")),
    }


def rows_to_reuse_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Project SELECT rows and call the shipped share calculator."""
    return summarize_cache_reuse([row_to_reuse_summary_input(record) for record in records])


async def report_grok_cache_reuse(
    *,
    since: datetime,
    until: datetime,
    environment: str,
    timeout_ms: int = 5_000,
) -> dict[str, Any]:
    """Fetch bounded xAI rows and return the shipped reuse-share summary."""
    if since >= until:
        raise ValueError("since must be earlier than until")
    if not isinstance(environment, str) or not environment.strip():
        raise ValueError("environment is required")
    validate_limit_and_timeout(limit=1, timeout_ms=timeout_ms)
    pool = await _get_aawm_session_history_pool()
    async with pool.acquire() as conn:
        database_name = await conn.fetchval(_CURRENT_DATABASE_SQL)
        if database_name != _REQUIRED_DATABASE_NAME:
            raise RuntimeError(
                "Grok cache-reuse queries require database "
                f"{_REQUIRED_DATABASE_NAME!r}; connected database is {database_name!r}"
            )
        async with conn.transaction():
            await conn.execute("SET TRANSACTION READ ONLY")
            await conn.execute("SELECT set_config('statement_timeout', $1::text, true)", f"{timeout_ms}ms")
            rows = await conn.fetch(
                GROK_CACHE_REUSE_ROWS_SQL,
                since,
                until,
                environment.strip(),
            )
    records = [dict(row) for row in rows]
    summary = rows_to_reuse_summary(records)
    return {
        "database": database_name,
        "provider": "grok",
        "report": "shares",
        "since": since,
        "until": until,
        "environment": environment.strip(),
        "timeout_ms": timeout_ms,
        "rows": len(records),
        "summary": summary,
    }


def summary_as_json(result: Mapping[str, Any]) -> str:
    """JSON rendering used by the share CLI. Datetimes become ISO-8601."""
    payload = dict(result)
    for key in ("since", "until"):
        value = payload.get(key)
        if isinstance(value, datetime):
            payload[key] = value.isoformat()
    return json.dumps(payload, indent=2, sort_keys=True, default=str)


__all__ = [
    "GROK_CACHE_REUSE_ROWS_SQL",
    "report_grok_cache_reuse",
    "row_to_reuse_summary_input",
    "rows_to_reuse_summary",
    "summary_as_json",
]
