"""Recent native Grok Build prompt-cache drops (XAI-059).

Sibling of ``codex_prompt_cache_drops``. The Codex query keeps its
100,000-input floor. This query uses the cached-token-loss predicate:

- loss of at least 10,000 previously cached tokens
- gap of 0..10 seconds
- predecessor cached share strictly above 75%
- current cached share strictly below 10%
- no input-token floor
- side-channel rows (``metadata.grok_side_channel``) excluded

Missing cached-token telemetry is SQL ``NULL`` and is re-checked in Python
as ``None``. It is not a reported zero. Output is an allowlist: prompts,
fingerprints, credentials, and raw session identifiers are not projected.
Continuity is equality flags and keyed digests already stored under
``metadata.grok_prompt_cache_v1``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any

from litellm.integrations.aawm_session_history.codex_prompt_cache_drops import (
    _REQUIRED_DATABASE_NAME,
    validate_limit_and_timeout,
)
from litellm.integrations.aawm_session_history.grok_prompt_cache import (
    GROK_DROP_MAX_GAP_SECONDS_INCLUSIVE,
    GROK_DROP_MIN_CACHED_TOKEN_LOSS_INCLUSIVE,
    evaluate_grok_drop_predicate,
    project_grok_drop,
)
from litellm.integrations.aawm_session_history.writer import (
    _get_aawm_session_history_pool,
)

# Parameters: $1 since, $2 until, $3 environment, $4 limit.
# The loss and share bounds are inlined as integer literals matching the
# pure predicate. NULL usage fails the comparisons and is not coerced to 0.
# The first filter is a ``start_time`` range so
# ``session_history_start_time_idx`` can bound the scan. There is no
# ``end_time`` index, and filtering the environment on ``end_time`` scans
# every row. A predecessor that started before the 10-second edge is found
# by a 30-minute lookback limited to session ids that already have a row in
# the requested window. The outer filter still returns only current rows
# inside ``[since, until)`` and keeps the 0..10 second gap predicate.
GROK_PROMPT_CACHE_RECENT_DROPS_SQL = """
WITH in_window AS (
    SELECT
        sh.id AS row_id,
        sh.litellm_call_id,
        sh.session_id,
        sh.provider_response_id,
        sh.model,
        sh.litellm_environment,
        sh.client_name,
        sh.start_time,
        sh.end_time,
        sh.input_tokens,
        sh.cache_read_input_tokens,
        sh.provider_cache_status,
        sh.provider_cache_miss,
        sh.provider_cache_miss_reason,
        sh.metadata
    FROM public.session_history AS sh
    WHERE sh.start_time >= $1::timestamptz - INTERVAL '10 seconds'
      AND sh.start_time < $2::timestamptz
      AND sh.litellm_environment = $3::text
      AND COALESCE(sh.metadata ->> 'grok_side_channel', 'false') <> 'true'
      AND COALESCE(sh.metadata -> 'grok_prompt_cache_v1' ->> 'side_channel', 'false') <> 'true'
      AND (
            sh.client_name = 'grok-build'
         OR sh.metadata ->> 'passthrough_route_family' = 'grok_cli_chat_proxy'
         OR sh.metadata -> 'grok_prompt_cache_v1' IS NOT NULL
      )
),
session_ids AS (
    SELECT DISTINCT session_id
    FROM in_window
    WHERE session_id IS NOT NULL
),
ordered AS (
    SELECT
        sh.id AS row_id,
        sh.litellm_call_id,
        sh.session_id,
        sh.provider_response_id,
        sh.model,
        sh.litellm_environment,
        sh.client_name,
        sh.start_time,
        sh.end_time,
        sh.input_tokens,
        sh.cache_read_input_tokens,
        sh.provider_cache_status,
        sh.provider_cache_miss,
        sh.provider_cache_miss_reason,
        sh.metadata,
        LAG(sh.input_tokens) OVER (
            PARTITION BY sh.session_id ORDER BY sh.start_time, sh.id
        ) AS prior_input_tokens,
        LAG(sh.cache_read_input_tokens) OVER (
            PARTITION BY sh.session_id ORDER BY sh.start_time, sh.id
        ) AS prior_cached_tokens,
        LAG(sh.end_time) OVER (
            PARTITION BY sh.session_id ORDER BY sh.start_time, sh.id
        ) AS prior_end_time,
        LAG(sh.provider_response_id) OVER (
            PARTITION BY sh.session_id ORDER BY sh.start_time, sh.id
        ) AS prior_provider_response_id,
        LAG(sh.metadata -> 'grok_prompt_cache_v1') OVER (
            PARTITION BY sh.session_id ORDER BY sh.start_time, sh.id
        ) AS prior_continuity
    FROM public.session_history AS sh
    WHERE sh.session_id IN (SELECT session_id FROM session_ids)
      AND sh.start_time >= $1::timestamptz - INTERVAL '30 minutes'
      AND sh.start_time < $2::timestamptz
      AND sh.litellm_environment = $3::text
      AND COALESCE(sh.metadata ->> 'grok_side_channel', 'false') <> 'true'
      AND COALESCE(sh.metadata -> 'grok_prompt_cache_v1' ->> 'side_channel', 'false') <> 'true'
      AND (
            sh.client_name = 'grok-build'
         OR sh.metadata ->> 'passthrough_route_family' = 'grok_cli_chat_proxy'
         OR sh.metadata -> 'grok_prompt_cache_v1' IS NOT NULL
      )
)
SELECT
    row_id,
    litellm_call_id,
    session_id,
    provider_response_id,
    model,
    litellm_environment,
    start_time,
    end_time,
    input_tokens,
    cache_read_input_tokens,
    provider_cache_status,
    provider_cache_miss,
    provider_cache_miss_reason,
    metadata -> 'grok_prompt_cache_v1' AS continuity,
    metadata -> 'grok_prompt_cache_v1' ->> 'selected_route' AS selected_route,
    metadata -> 'grok_prompt_cache_v1' ->> 'upstream_request_id' AS upstream_request_id,
    metadata -> 'grok_prompt_cache_v1' ->> 'provider_diagnostic' AS provider_diagnostic,
    prior_input_tokens,
    prior_cached_tokens,
    prior_end_time,
    prior_provider_response_id,
    prior_continuity,
    EXTRACT(EPOCH FROM (start_time - prior_end_time)) AS gap_seconds
FROM ordered
WHERE start_time >= $1::timestamptz
  AND start_time < $2::timestamptz
  AND prior_end_time IS NOT NULL
  AND prior_cached_tokens IS NOT NULL
  AND cache_read_input_tokens IS NOT NULL
  AND input_tokens IS NOT NULL
  AND prior_input_tokens IS NOT NULL
  AND prior_cached_tokens - cache_read_input_tokens >= 10000
  AND start_time >= prior_end_time
  AND start_time <= prior_end_time + INTERVAL '10 seconds'
  AND prior_input_tokens > 0
  AND input_tokens > 0
  AND 4 * prior_cached_tokens > 3 * prior_input_tokens
  AND 10 * cache_read_input_tokens < input_tokens
ORDER BY start_time DESC, litellm_call_id ASC
LIMIT $4::int
"""


def _gap_seconds(value: Any) -> float | None:
    """Gap from SQL ``EXTRACT(EPOCH FROM ...)``.

    asyncpg returns that expression as ``decimal.Decimal``. Any finite
    ``__float__`` is accepted, including ``int`` and ``float``. ``bool``
    is numeric in Python but is not a gap. Non-numeric values stay ``None``.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float, Decimal)):
        candidate = float(value)
    elif hasattr(value, "__float__"):
        try:
            candidate = float(value)
        except (TypeError, ValueError):
            return None
    else:
        return None
    if not math.isfinite(candidate):
        return None
    return candidate


def _json_object(value: Any) -> dict[str, Any] | None:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return None
    if isinstance(value, Mapping):
        return dict(value)
    return None


def _prefix_lists(continuity: Mapping[str, Any] | None) -> tuple[list[str] | None, list[str] | None]:
    if not isinstance(continuity, Mapping):
        return None, None
    fingerprints = continuity.get("prefix_item_fingerprints")
    types = continuity.get("prefix_item_types")
    if not isinstance(fingerprints, list):
        return None, None
    return [item for item in fingerprints if isinstance(item, str)], (
        [item for item in types if isinstance(item, str)] if isinstance(types, list) else None
    )


def _affinity_digest(continuity: Mapping[str, Any] | None) -> str | None:
    if not isinstance(continuity, Mapping):
        return None
    digests = continuity.get("continuity_digests")
    if not isinstance(digests, Mapping):
        return None
    value = digests.get("requested_cache_key")
    return value if isinstance(value, str) else None


def _setting_digest(continuity: Mapping[str, Any] | None, field: str) -> str | None:
    """Keyed model or tools digest stored on the continuity record. Absent is ``None``."""
    if not isinstance(continuity, Mapping):
        return None
    value = continuity.get(field)
    return value if isinstance(value, str) else None


def _route_from_continuity(continuity: Mapping[str, Any] | None, *, fallback: str | None) -> str | None:
    if isinstance(continuity, Mapping):
        route = continuity.get("selected_route")
        if isinstance(route, str) and route.strip():
            return route.strip()
    return fallback


def _comparison_from_continuity(
    prior: Mapping[str, Any] | None,
    current: Mapping[str, Any] | None,
    *,
    current_route: str | None,
) -> dict[str, Any] | None:
    """Build prefix comparison when the row did not already carry one.

    No prior prefix list stays a missing baseline. ``compare_prefix_and_routing``
    owns that cold state; this helper does not invent a relation.
    """
    from litellm.integrations.aawm_session_history.grok_prompt_cache import (
        compare_prefix_and_routing,
    )

    prior_fingerprints, prior_types = _prefix_lists(prior)
    current_fingerprints, current_types = _prefix_lists(current)
    if prior_fingerprints is None and current_fingerprints is None:
        return None
    return compare_prefix_and_routing(
        prior_item_fingerprints=prior_fingerprints,
        current_item_fingerprints=current_fingerprints,
        prior_item_types=prior_types,
        current_item_types=current_types,
        prior_route=_route_from_continuity(prior, fallback=None),
        current_route=_route_from_continuity(current, fallback=current_route),
        prior_affinity_digest=_affinity_digest(prior),
        current_affinity_digest=_affinity_digest(current),
        prior_model_digest=_setting_digest(prior, "model_digest"),
        current_model_digest=_setting_digest(current, "model_digest"),
        prior_tools_digest=_setting_digest(prior, "tools_digest"),
        current_tools_digest=_setting_digest(current, "tools_digest"),
    )


def project_grok_drop_row(record: Mapping[str, Any]) -> dict[str, Any] | None:
    """Re-validate one fetched row with the pure predicate.

    Returns ``None`` when the row does not match, including when telemetry
    that the SQL treated as present is missing or side-channel after
    re-read. The caller records that as an exclusion, not a silent drop.
    """
    continuity = _json_object(record.get("continuity"))
    prior_continuity = _json_object(record.get("prior_continuity"))
    side_channel = False
    if isinstance(continuity, Mapping) and continuity.get("side_channel") is True:
        side_channel = True
    supplied_comparison = record.get("comparison") if isinstance(record.get("comparison"), Mapping) else None
    comparison = supplied_comparison or _comparison_from_continuity(
        prior_continuity,
        continuity,
        current_route=record.get("selected_route") if isinstance(record.get("selected_route"), str) else None,
    )
    projected = project_grok_drop(
        prior_input=record.get("prior_input_tokens"),
        prior_cached=record.get("prior_cached_tokens"),
        current_input=record.get("input_tokens"),
        current_cached=record.get("cache_read_input_tokens"),
        gap_seconds=_gap_seconds(record.get("gap_seconds")),
        side_channel=side_channel,
        comparison=comparison,
        continuity=None,
        provider_diagnostic=record.get("provider_diagnostic")
        if isinstance(record.get("provider_diagnostic"), str)
        else None,
        upstream_request_id=record.get("upstream_request_id")
        if isinstance(record.get("upstream_request_id"), str)
        else None,
        provider_response_id=record.get("provider_response_id")
        if isinstance(record.get("provider_response_id"), str)
        else None,
        selected_route=record.get("selected_route") if isinstance(record.get("selected_route"), str) else None,
    )
    if not projected["matches"]:
        return None
    from litellm.integrations.aawm_session_history.grok_prompt_cache import (
        compare_continuity,
    )

    projected["litellm_call_id"] = record.get("litellm_call_id")
    projected["model"] = record.get("model")
    projected["environment"] = record.get("litellm_environment")
    projected["predecessor_provider_response_id"] = record.get("prior_provider_response_id")
    projected["continuity"] = compare_continuity(prior_continuity, continuity)
    projected["provider_cache_status"] = record.get("provider_cache_status")
    projected["provider_cache_miss_reason"] = record.get("provider_cache_miss_reason")
    # Session identifiers are not projected. The SQL partitions on them and
    # then discards the value.
    projected.pop("session_id", None)
    return projected


def project_grok_drop_rows(
    records: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    matches: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    for record in records:
        projected = project_grok_drop_row(record)
        if projected is None:
            _matches, failures = evaluate_grok_drop_predicate(
                prior_input=record.get("prior_input_tokens")
                if isinstance(record.get("prior_input_tokens"), int)
                else None,
                prior_cached=record.get("prior_cached_tokens")
                if isinstance(record.get("prior_cached_tokens"), int)
                else None,
                current_input=record.get("input_tokens") if isinstance(record.get("input_tokens"), int) else None,
                current_cached=record.get("cache_read_input_tokens")
                if isinstance(record.get("cache_read_input_tokens"), int)
                else None,
                gap_seconds=_gap_seconds(record.get("gap_seconds")),
                side_channel=bool(
                    isinstance(record.get("continuity"), Mapping) and record["continuity"].get("side_channel") is True
                ),
            )
            exclusions.append(
                {
                    "reason": "predicate_not_met",
                    "failures": failures,
                    "litellm_call_id": record.get("litellm_call_id"),
                    "matched": _matches,
                }
            )
            continue
        matches.append(projected)
    return matches, exclusions


_CURRENT_DATABASE_SQL = "SELECT current_database()"


async def fetch_recent_grok_prompt_cache_drops(
    *,
    since: datetime,
    until: datetime,
    environment: str,
    limit: int = 50,
    timeout_ms: int = 5_000,
) -> dict[str, Any]:
    """Run the bounded read-only Grok drop SELECT and project allowlisted rows."""
    if since >= until:
        raise ValueError("since must be earlier than until")
    if not isinstance(environment, str) or not environment.strip():
        raise ValueError("environment is required")
    validate_limit_and_timeout(limit=limit, timeout_ms=timeout_ms)
    pool = await _get_aawm_session_history_pool()
    async with pool.acquire() as conn:
        database_name = await conn.fetchval(_CURRENT_DATABASE_SQL)
        if database_name != _REQUIRED_DATABASE_NAME:
            raise RuntimeError(
                "Grok prompt-cache drop queries require database "
                f"{_REQUIRED_DATABASE_NAME!r}; connected database is {database_name!r}"
            )
        async with conn.transaction():
            await conn.execute("SET TRANSACTION READ ONLY")
            await conn.execute("SELECT set_config('statement_timeout', $1::text, true)", f"{timeout_ms}ms")
            rows = await conn.fetch(
                GROK_PROMPT_CACHE_RECENT_DROPS_SQL,
                since,
                until,
                environment.strip(),
                limit,
            )
    records: list[dict[str, Any]] = []
    for row in rows:
        projected = dict(row)
        for field in ("continuity", "prior_continuity"):
            value = projected.get(field)
            if isinstance(value, str):
                projected[field] = json.loads(value)
        records.append(projected)
    matches, exclusions = project_grok_drop_rows(records)
    return {
        "database": database_name,
        "provider": "grok",
        "predicate": "cached_token_loss",
        "min_cached_token_loss": GROK_DROP_MIN_CACHED_TOKEN_LOSS_INCLUSIVE,
        "max_gap": timedelta(seconds=GROK_DROP_MAX_GAP_SECONDS_INCLUSIVE),
        "since": since,
        "until": until,
        "environment": environment.strip(),
        "limit": limit,
        "timeout_ms": timeout_ms,
        "truncated": len(records) >= limit,
        "matches": matches,
        "exclusions": exclusions,
    }


__all__ = [
    "GROK_PROMPT_CACHE_RECENT_DROPS_SQL",
    "fetch_recent_grok_prompt_cache_drops",
    "project_grok_drop_row",
    "project_grok_drop_rows",
]
