"""Read-only recent Codex prompt-cache drop query (D1-802).

Thin CLI over one bounded parameterized ``SELECT`` against
``aawm_tristore.public.session_history``. Expands validated
``metadata.codex_prompt_cache_v1`` attempts by ``{litellm_call_id, ordinal}``,
joins the exact recorded predecessor, and applies the frozen conjunctive drop
predicate:

- current native Codex OAuth follow-up
- current reported input tokens > 100,000
- 0 <= (logical follow-up start - predecessor native terminal observed) <= 10 s
- predecessor reported input tokens > 0
- predecessor cached share strictly above 75%
- current cached share strictly below 10%

Missing/invalid usage never qualifies; reported zero cached tokens can.
Output is an explicit allowlist: raw bodies, fingerprints, credentials,
turn-state values, promotion tickets, and arbitrary metadata never appear.

The CLI is read-only (``SET TRANSACTION READ ONLY``), applies a finite
transaction-local statement timeout, refuses any database other than
``aawm_tristore``, and issues no DDL.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_repo_dotenv() -> None:
    dotenv_path = REPO_ROOT / ".env"
    if not dotenv_path.exists():
        return
    for raw_line in dotenv_path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key or key in os.environ:
            continue
        cleaned_value = value.strip()
        if len(cleaned_value) >= 2 and cleaned_value[0] == cleaned_value[-1] and cleaned_value[0] in {'"', "'"}:
            cleaned_value = cleaned_value[1:-1]
        os.environ[key] = cleaned_value


_load_repo_dotenv()

from litellm.integrations.aawm_session_history.codex_prompt_cache_drops import (
    _MAX_LIMIT,
    _MAX_TIMEOUT_MS,
    DEFAULT_LIMIT,
    DEFAULT_TIMEOUT_MS,
    fetch_recent_codex_prompt_cache_drops,
)
from litellm.integrations.aawm_session_history.grok_cache_reuse import (
    report_grok_cache_reuse,
)
from litellm.integrations.aawm_session_history.grok_prompt_cache_drops import (
    fetch_recent_grok_prompt_cache_drops,
)


def _parse_utc_instant(value: str, *, field: str) -> datetime:
    text = str(value).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise SystemExit(f"--{field} must be an ISO-8601 instant: {value!r}") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _optional_text(value: str | None, *, field: str) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return text


def _table_cell(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _render_table(result: dict[str, Any]) -> str:
    """Deterministic monospaced table over the allowlisted projection."""
    columns: tuple[tuple[str, str], ...] = (
        ("observed_at", "native_terminal_observed_at_utc"),
        ("call_id", "litellm_call_id"),
        ("ord", "ordinal"),
        ("model", "model"),
        ("account_hash", "account_hash"),
        ("gap_s", "gap_seconds"),
        ("prior_req_id", "predecessor.upstream_request_id"),
        ("current_req_id", "upstream_request_id"),
        ("prior_in_tok", "predecessor.input_tokens"),
        ("prior_cached", "predecessor.cached_tokens"),
        ("in_tok", "input_tokens"),
        ("cached", "cached_tokens"),
        ("share", "cached_share"),
        ("classification", "classification"),
        ("relation", "comparison.relation"),
        ("comparison_gap", "comparison.unavailable_reason"),
        ("provider_reason", "provider_diagnostic"),
    )
    display_rows: list[tuple[str, ...]] = [
        tuple(_table_cell(_table_value(row, key)) for _, key in columns) for row in result["matches"]
    ]
    widths = [
        max(
            [len(header), *(len(row[index]) for row in display_rows)],
        )
        for index, (header, _) in enumerate(columns)
    ]
    lines: list[str] = []
    meta = (
        f"database={result['database']} environment={result['environment']} "
        f"since={result['since'].isoformat()} until={result['until'].isoformat()} "
        f"limit={result['limit']} timeout_ms={result['timeout_ms']} "
        f"truncated={str(result['truncated']).lower()}"
    )
    lines.append(meta)
    lines.append("")
    lines.append("  ".join(header.ljust(width) for (header, _), width in zip(columns, widths)).rstrip())
    for cells in display_rows:
        lines.append("  ".join(cell.ljust(width) for cell, width in zip(cells, widths)).rstrip())
    if not result["matches"]:
        lines.append("(no matching drops)")
    if result["exclusions"]:
        lines.append("")
        lines.append(f"excluded={len(result['exclusions'])} (see JSON output for reasons)")
    return "\n".join(lines) + "\n"


def _table_value(row: dict[str, Any], key: str) -> Any:
    field, separator, child = key.partition(".")
    value = row.get(field)
    if separator:
        return value.get(child) if isinstance(value, dict) else None
    return value


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "List recent Codex prompt-cache drops from "
            "aawm_tristore.public.session_history (read-only). Applies the "
            "frozen D1-802 predicate: native Codex OAuth follow-up, current "
            "input > 100000 tokens, gap 0..10 s, cached share falling from "
            ">75% to <10%. Output excludes raw bodies, fingerprints, "
            "credentials, turn-state values, and promotion tickets."
        )
    )
    parser.add_argument(
        "--since",
        required=True,
        help="Start of the [since, until) window on the sealed native terminal observation time (ISO-8601).",
    )
    parser.add_argument(
        "--until",
        required=True,
        help="End (exclusive) of the window (ISO-8601).",
    )
    parser.add_argument(
        "--environment",
        required=True,
        help="Exact litellm_environment to query (for example litellm-alpha).",
    )
    parser.add_argument("--account-hash", help="Optional exact account hash filter.")
    parser.add_argument("--model", help="Optional actual sent model filter.")
    parser.add_argument(
        "--session-id",
        help="Optional canonical session ID filter.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIMIT,
        help=f"Maximum matches (1..{_MAX_LIMIT}, default {DEFAULT_LIMIT}).",
    )
    parser.add_argument(
        "--timeout-ms",
        type=int,
        default=DEFAULT_TIMEOUT_MS,
        help=f"Statement timeout in milliseconds (1..{_MAX_TIMEOUT_MS}, default {DEFAULT_TIMEOUT_MS}).",
    )
    parser.add_argument(
        "--format",
        choices=("json", "table"),
        default="json",
        help="Output format (default json).",
    )
    parser.add_argument(
        "--provider",
        choices=("codex", "grok"),
        default="codex",
        help=(
            "Drop predicate. codex keeps the D1-802 100000-input floor. "
            "grok uses the XAI-059 cached-token-loss predicate (at least "
            "10000 previously cached tokens lost within 10s, from above 75%% "
            "reuse to below 10%%, no input floor) and excludes side-channel rows."
        ),
    )
    parser.add_argument(
        "--report",
        choices=("drops", "shares"),
        default="drops",
        help=(
            "drops (default) lists the provider drop predicate. "
            "shares is only valid with --provider grok and prints the "
            "D1-806 cache-reuse share summary as JSON."
        ),
    )
    return parser


async def _run_query(args: argparse.Namespace) -> dict[str, Any]:
    since = _parse_utc_instant(args.since, field="since")
    until = _parse_utc_instant(args.until, field="until")
    if getattr(args, "provider", "codex") == "grok":
        if getattr(args, "report", "drops") == "shares":
            return await report_grok_cache_reuse(
                since=since,
                until=until,
                environment=str(args.environment).strip(),
                timeout_ms=args.timeout_ms,
            )
        return await fetch_recent_grok_prompt_cache_drops(
            since=since,
            until=until,
            environment=str(args.environment).strip(),
            limit=args.limit,
            timeout_ms=args.timeout_ms,
        )
    if getattr(args, "report", "drops") == "shares":
        raise ValueError("--report shares requires --provider grok")
    return await fetch_recent_codex_prompt_cache_drops(
        since=since,
        until=until,
        environment=str(args.environment).strip(),
        account_hash=_optional_text(args.account_hash, field="account-hash"),
        model=_optional_text(args.model, field="model"),
        canonical_session_id=_optional_text(args.session_id, field="session-id"),
        limit=args.limit,
        timeout_ms=args.timeout_ms,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    try:
        result = asyncio.run(_run_query(args))
    except (RuntimeError, TypeError, ValueError) as exc:
        print(json.dumps({"error": str(exc)}, indent=2))  # noqa: T201
        return 1
    if args.format == "table":
        sys.stdout.write(_render_table(result))
        return 0
    payload = dict(result)
    for key in ("since", "until"):
        payload[key] = payload[key].isoformat()
    print(json.dumps(payload, indent=2, sort_keys=True, default=str))  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
