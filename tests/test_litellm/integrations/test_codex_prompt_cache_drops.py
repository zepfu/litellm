"""Focused D1-802 coverage for the recent Codex prompt-cache drop query."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from types import TracebackType
from typing import Any, Self

import pytest

import scripts.query_codex_prompt_cache_drops as cli
from litellm.integrations.aawm_session_history import codex_prompt_cache_drops as drops

SINCE = datetime(2026, 12, 6, 12, 0, tzinfo=UTC)
UNTIL = datetime(2026, 12, 6, 13, 0, tzinfo=UTC)
T0 = datetime(2026, 12, 6, 12, 30, tzinfo=UTC)


def _reported(tokens: int) -> dict[str, Any]:
    return {"state": "reported", "value": tokens, "source": "usage.input_tokens"}


def _comparison(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "availability": "available",
        "unavailable_reason": None,
        "matched_prior_item_count": 3,
        "relation": "identical",
        "append_only": True,
        "first_changed_index": None,
        "prior_item_type": None,
        "current_item_type": None,
        "settings_changed": [],
    }
    base.update(overrides)
    if base["relation"] == "appended" and "first_changed_index" not in overrides:
        base.update(
            first_changed_index=base["matched_prior_item_count"],
            prior_item_type="end_of_input",
            current_item_type="message",
        )
    elif base["relation"] == "truncated" and "first_changed_index" not in overrides:
        base.update(
            append_only=False,
            first_changed_index=base["matched_prior_item_count"],
            prior_item_type="message",
            current_item_type="end_of_input",
        )
    return base


def _row(**overrides: Any) -> dict[str, Any]:
    """One fully formed fetched row that satisfies every drop predicate."""
    row: dict[str, Any] = {
        "row_id": 1,
        "litellm_call_id": "call-current",
        "session_id": "sess-1",
        "row_model": "gpt-5.3-codex",
        "litellm_environment": "litellm-alpha",
        "namespace_version": 1,
        "provider_cache_status": "miss",
        "provider_cache_miss_reason": None,
        "logical_request_id": "lreq-2",
        "canonical_session_id": "cxsess-1",
        "attempt_key": "1",
        "attempt_ordinal": 1,
        "attempt_call_id": "call-current",
        "attempt_conflict": False,
        "is_follow_up": True,
        "attempt_state": "sealed",
        "terminal_outcome": "completed",
        "followup_started_at_utc": "2026-12-06T12:30:05Z",
        "dispatched_at_utc": "2026-12-06T12:30:05.100000Z",
        "account_label": "codex-oauth-primary",
        "account_hash": "acct_abc123",
        "sent_model": "gpt-5.3-codex",
        "turn_state_stages": {
            "received": True,
            "verified": True,
            "final_header_present": True,
            "forwarded": True,
        },
        "upstream_request_id": "req_abc123",
        "upstream_request_id_source": "response.id",
        "attempt_provider_response_id": "resp_abc123",
        "native_terminal_observed_at_utc": "2026-12-06T12:30:09Z",
        "input_tokens": _reported(200_000),
        "cached_tokens": _reported(0),
        "provider_diagnostic": None,
        "comparison": _comparison(),
        "retry_parent": None,
        "predecessor_ref": {"litellm_call_id": "call-prior", "ordinal": 2},
        "predecessor_call_id": "call-prior",
        "predecessor_ordinal": 2,
        "predecessor_native_terminal_observed_at_utc": "2026-12-06T12:30:00Z",
        "predecessor_input_tokens": _reported(150_000),
        "predecessor_cached_tokens": _reported(150_000),
        "predecessor_upstream_request_id": "req_prior123",
        "predecessor_provider_response_id": "resp_prior123",
        "predecessor_terminal_outcome": "completed",
        "predecessor_provider_diagnostic": None,
        "predecessor_attempt_conflict": False,
    }
    row.update(overrides)
    return row


class _Transaction:
    def __init__(self) -> None:
        self.entered = False

    async def __aenter__(self) -> Self:
        self.entered = True
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool:
        return False


class _Acquire:
    def __init__(self, conn: _Connection) -> None:
        self.conn = conn

    async def __aenter__(self) -> _Connection:
        return self.conn

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool:
        return False


class _Pool:
    def __init__(self, conn: _Connection) -> None:
        self.conn = conn

    def acquire(self) -> _Acquire:
        return _Acquire(self.conn)


class _Connection:
    def __init__(self, rows: list[dict[str, Any]], *, database_name: str = "aawm_tristore") -> None:
        self.rows = rows
        self.database_name = database_name
        self.transaction_context = _Transaction()
        self.execute_calls: list[tuple[str, tuple[Any, ...]]] = []
        self.fetch_calls: list[tuple[str, tuple[Any, ...]]] = []
        self.fetchval_calls: list[str] = []

    def transaction(self) -> _Transaction:
        return self.transaction_context

    async def fetchval(self, query: str, *args: Any) -> Any:
        self.fetchval_calls.append(query)
        return self.database_name

    async def execute(self, query: str, *args: Any) -> None:
        self.execute_calls.append((query, args))

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        self.fetch_calls.append((query, args))
        return self.rows


def _patch_pool(monkeypatch: pytest.MonkeyPatch, conn: _Connection) -> None:
    monkeypatch.setattr(drops, "_get_aawm_session_history_pool", lambda: _async_pool(conn))


async def _async_pool(conn: _Connection) -> _Pool:
    return _Pool(conn)


# ---------------------------------------------------------------------------
# SQL shape: one bounded SELECT with the frozen predicate and no inferred
# predecessor. This is the only place the SQL text is asserted.
# ---------------------------------------------------------------------------


def test_should_bind_window_filters_and_predicate_in_one_parameterized_select() -> None:
    sql = drops.CODEX_PROMPT_CACHE_RECENT_DROPS_SQL
    # Window is [since, until) on the current attempt's sealed observation time.
    assert "native_terminal_observed_at_utc')::timestamptz >= $1::timestamptz" in sql
    assert "native_terminal_observed_at_utc')::timestamptz < $2::timestamptz" in sql
    assert "litellm_environment = $3::text" in sql
    assert "attempt_entry ->> 'account_hash' = $4::text" in sql
    assert "attempt_entry ->> 'model' = $5::text" in sql
    assert "canonical_session_id' = $6::text" in sql
    assert "current_input > $7::int" in sql
    assert "gap_seconds <= EXTRACT(EPOCH FROM $8::interval)" in sql
    assert "LIMIT $9::int" in sql
    # Exact integer share predicate; no float rounding at the boundaries.
    assert "4 * prior_cached > 3 * prior_input" in sql
    assert "10 * current_cached < current_input" in sql
    assert "prior_input > 0" in sql
    assert "gap_seconds >= 0" in sql
    assert "is_follow_up IS TRUE" in sql
    # Predecessor is the exact recorded reference; never LAG/nearest-row logic.
    assert "LAG" not in sql
    assert "previous_response_to_current_request_ms" not in sql
    assert "pa.predecessor_call_id = ca.predecessor_call_id" in sql
    assert "pa.predecessor_ordinal = ca.predecessor_ordinal" in sql
    # Presence-bearing usage only; bare default-zero columns are never read.
    assert "r.input_tokens ->> 'state' = 'reported'" in sql
    assert "cache_read_input_tokens" not in sql
    assert "prompt_tokens" not in sql
    # Stable order with a true chronological sort, then a final LIMIT.
    assert (
        "ORDER BY\n    native_terminal_observed_at_utc::timestamptz DESC,\n"
        "    litellm_call_id ASC,\n    attempt_ordinal ASC\nLIMIT $9::int"
    ) in sql
    # Pre-version rows cannot be selected: the namespace version is pinned.
    assert "->> 'version') = '1'" in sql


async def test_should_run_read_only_with_transaction_local_timeout_and_bound_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conn = _Connection([_row()])
    _patch_pool(monkeypatch, conn)

    result = await drops.fetch_recent_codex_prompt_cache_drops(
        since=SINCE,
        until=UNTIL,
        environment="litellm-alpha",
        account_hash="acct_abc123",
        model="gpt-5.3-codex",
        canonical_session_id="cxsess-1",
        limit=25,
        timeout_ms=1234,
    )

    assert conn.fetchval_calls == [drops._CURRENT_DATABASE_SQL]
    assert conn.transaction_context.entered is True
    assert conn.execute_calls == [
        ("SET TRANSACTION READ ONLY", ()),
        ("SELECT set_config('statement_timeout', $1::text, true)", ("1234ms",)),
    ]
    assert len(conn.fetch_calls) == 1
    query, args = conn.fetch_calls[0]
    assert query == drops.CODEX_PROMPT_CACHE_RECENT_DROPS_SQL
    assert args == (
        SINCE,
        UNTIL,
        "litellm-alpha",
        "acct_abc123",
        "gpt-5.3-codex",
        "cxsess-1",
        100_000,
        timedelta(seconds=10),
        25,
    )
    assert result["truncated"] is False
    assert result["database"] == "aawm_tristore"
    assert len(result["matches"]) == 1
    assert result["exclusions"] == []


# ---------------------------------------------------------------------------
# Exact predicate boundaries.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"current_input": 100_000}, False),
        ({"current_input": 100_000, "current_cached": 9_999}, False),  # floor <= 100000
        ({"current_input": 100_001, "current_cached": 10_000}, True),  # 9.9999% < 10%
        ({"current_input": 100_000, "current_cached": 10_000}, False),  # exactly 10%
        ({"current_input": 100_001, "current_cached": 10_001}, False),  # > 10%
        ({"gap_seconds": 0}, True),
        ({"gap_seconds": 10}, True),
        ({"gap_seconds": 10.000001}, False),
        ({"gap_seconds": -1}, False),
        ({"prior_input": 100, "prior_cached": 75}, False),  # exactly 75%
        ({"prior_input": 400, "prior_cached": 301}, True),
        ({"prior_input": 0, "prior_cached": 0}, False),
        ({"current_cached": None}, False),
        ({"prior_cached": None}, False),
        ({"is_follow_up": False}, False),
    ],
)
def test_should_apply_exact_inclusive_and_exclusive_thresholds(overrides: dict[str, Any], expected: bool) -> None:
    base: dict[str, Any] = {
        "is_follow_up": True,
        "current_input": 100_001,
        "current_cached": 0,
        "prior_input": 100,
        "prior_cached": 100,
        "gap_seconds": 5.0,
    }
    base.update(overrides)
    matches, failures = drops.evaluate_drop_predicate(**base)
    assert matches is expected
    # Failures are populated exactly when the row does not match.
    assert bool(failures) is not expected


def test_should_compute_gap_from_integer_microseconds() -> None:
    assert (
        drops._exact_gap_seconds(followup_started_at_utc=T0 + timedelta(seconds=10), predecessor_terminal_at_utc=T0)
        == 10
    )
    assert (
        drops._exact_gap_seconds(followup_started_at_utc=T0 + timedelta(microseconds=1), predecessor_terminal_at_utc=T0)
        == 1e-6
    )
    assert drops._exact_gap_seconds(followup_started_at_utc=None, predecessor_terminal_at_utc=T0) is None


# ---------------------------------------------------------------------------
# Comparison validation delegates to the frozen shared contract.
# ---------------------------------------------------------------------------


def test_should_validate_comparison_with_shared_contract_and_canonical_order() -> None:
    projected = drops._comparison(
        _comparison(
            relation="appended",
            settings_changed=["prepared_body", "model"],  # deliberately unsorted
        )
    )
    assert projected is not None
    assert projected["settings_changed"] == ["model", "prepared_body"]
    non_available = drops._comparison(
        {
            "availability": "missing",
            "unavailable_reason": "predecessor_fenced",
            "matched_prior_item_count": None,
            "relation": None,
            "append_only": None,
            "first_changed_index": None,
            "prior_item_type": None,
            "current_item_type": None,
            "settings_changed": [],
        }
    )
    assert non_available is not None
    assert non_available["availability"] == "missing"
    assert non_available["unavailable_reason"] == "predecessor_fenced"


@pytest.mark.parametrize(
    "payload",
    [
        _comparison() | {"reason": "no_baseline"},  # legacy key name rejected
        _comparison() | {"unavailable_reason": "no_baseline"},  # available + reason
        _comparison(relation="changed", append_only=False),  # changed without index
        _comparison(
            relation="changed",
            append_only=False,
            first_changed_index=2,  # must equal matched count (3)
            prior_item_type="message",
            current_item_type="reasoning",
        ),
        _comparison(settings_changed=["items"]),  # not a settings domain
        _comparison(settings_changed=["model", "model"]),  # duplicate
    ],
)
def test_should_reject_malformed_comparison(payload: dict[str, Any]) -> None:
    with pytest.raises(drops.CodexPromptCacheContractError):
        drops._comparison(payload)


@pytest.mark.parametrize(
    ("comparison", "provider_diagnostic", "expected"),
    [
        (_comparison(), None, drops.CLASSIFICATION_UNCHANGED_UNEXPLAINED),
        (_comparison(relation="appended"), None, drops.CLASSIFICATION_UNCHANGED_UNEXPLAINED),
        (
            _comparison(relation="truncated", append_only=False),
            None,
            drops.CLASSIFICATION_CHANGED,
        ),
        (
            # Ordered input reuse and settings changes are independent facts.
            _comparison(relation="appended", append_only=True, settings_changed=["reasoning_effort"]),
            None,
            drops.CLASSIFICATION_CHANGED,
        ),
        (
            # Whole-body domains change on every append; they are reported in
            # settings_changed but are not a cause, so an append-only drop with
            # unchanged cache-affecting settings stays unexplained.
            _comparison(
                relation="appended",
                append_only=True,
                settings_changed=["prepared_body", "residual_envelope"],
            ),
            None,
            drops.CLASSIFICATION_UNCHANGED_UNEXPLAINED,
        ),
        (None, None, drops.CLASSIFICATION_UNAVAILABLE),
        (
            {
                "availability": "missing",
                "unavailable_reason": "no_baseline",
                "matched_prior_item_count": None,
                "relation": None,
                "append_only": None,
                "first_changed_index": None,
                "prior_item_type": None,
                "current_item_type": None,
                "settings_changed": [],
            },
            None,
            drops.CLASSIFICATION_UNAVAILABLE,
        ),
        (_comparison(), "rate_limit_exceeded", drops.CLASSIFICATION_CHANGED),
    ],
)
def test_should_classify_changed_unexplained_and_unavailable(
    comparison: dict[str, Any] | None, provider_diagnostic: str | None, expected: str
) -> None:
    assert (
        drops.classify_drop(
            comparison=drops._comparison(comparison) if comparison is not None else None,
            provider_diagnostic=provider_diagnostic,
        )
        == expected
    )


# ---------------------------------------------------------------------------
# Projection, privacy, and explicit exclusions.
# ---------------------------------------------------------------------------


def test_should_project_allowlisted_fields_and_never_leak_forbidden_material() -> None:
    canaries = {
        "turn_state": "TURN-STATE-SECRET",
        "prompt_cache_key": "PROMPT-KEY-SECRET",
        "request_body": "RAW-BODY-SECRET",
        "fingerprint": "FINGERPRINT-SECRET",
        "promotion_ticket": "TICKET-SECRET",
    }
    # Material the SELECT never reads is present on the row object but must
    # never reach the projection.
    matches, exclusions = drops._project_fetched_rows([_row(**canaries)])
    assert exclusions == []
    assert len(matches) == 1
    serialized = json.dumps(matches[0], sort_keys=True)
    for secret in canaries.values():
        assert secret not in serialized
    match = matches[0]
    assert match["classification"] == drops.CLASSIFICATION_UNCHANGED_UNEXPLAINED
    assert match["input_tokens"] == 200_000
    assert match["cached_tokens"] == 0
    assert match["cached_share"] == 0.0
    assert match["predecessor"]["cached_share"] == 1.0
    assert match["gap_seconds"] == 5.0
    assert match["predecessor"]["litellm_call_id"] == "call-prior"
    assert match["predecessor"]["ordinal"] == 2
    assert match["followup_started_at_utc"] == "2026-12-06T12:30:05Z"
    assert match["native_terminal_observed_at_utc"] == "2026-12-06T12:30:09Z"
    assert match["litellm_cache_label"] == {
        "provider_cache_status": "miss",
        "provider_cache_miss_reason": None,
    }
    # Closed projection: exactly these top-level keys, nothing else.
    assert set(match) == {
        "environment",
        "litellm_call_id",
        "ordinal",
        "logical_request_id",
        "session_id",
        "canonical_session_id",
        "account_label",
        "account_hash",
        "model",
        "followup_started_at_utc",
        "dispatched_at_utc",
        "state",
        "terminal_outcome",
        "upstream_request_id",
        "upstream_request_id_source",
        "provider_response_id",
        "native_terminal_observed_at_utc",
        "input_tokens",
        "cached_tokens",
        "cached_share",
        "provider_diagnostic",
        "turn_state_stages",
        "comparison",
        "retry_parent",
        "litellm_cache_label",
        "predecessor",
        "gap_seconds",
        "attempt_conflict",
        "classification",
    }


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"attempt_conflict": True}, "current_attempt_conflicted"),
        ({"predecessor_attempt_conflict": True}, "predecessor_attempt_conflicted"),
    ],
)
def test_should_exclude_conflicted_attempts_instead_of_matching(overrides: dict[str, Any], reason: str) -> None:
    matches, exclusions = drops._project_fetched_rows([_row(**overrides)])
    assert matches == []
    assert [e["reason"] for e in exclusions] == [reason]
    assert exclusions[0]["litellm_call_id"] == "call-current"


def test_should_report_predicate_failures_as_explicit_exclusions() -> None:
    matches, exclusions = drops._project_fetched_rows([_row(is_follow_up=False)])
    assert matches == []
    assert len(exclusions) == 1
    assert exclusions[0]["reason"] == "predicate_not_met"
    assert exclusions[0]["failures"] == ["not_native_codex_oauth_follow_up"]


def test_should_reject_rows_that_contradict_the_recorded_predecessor() -> None:
    with pytest.raises(drops.CodexPromptCacheContractError, match="recorded reference"):
        drops._project_row(_row(predecessor_call_id="call-OTHER"))


@pytest.mark.parametrize(
    "overrides",
    [
        {"namespace_version": 2},
        {"attempt_call_id": "call-OTHER"},
    ],
)
def test_should_reject_inconsistent_row_identity(overrides: dict[str, Any]) -> None:
    with pytest.raises(drops.CodexPromptCacheContractError):
        drops._project_fetched_rows([_row(**overrides)])


def test_should_reject_forbidden_keys_in_full_namespace_validation() -> None:
    namespace = {
        "version": 1,
        "logical_request_id": "lreq-1",
        "canonical_session_id": "cxsess-1",
        "environment": "litellm-alpha",
        "predecessor": None,
        "attempts": {
            "1": {
                "litellm_call_id": "call-1",
                "ordinal": 1,
                "state": "sealed",
                "terminal_outcome": "completed",
                "is_follow_up": False,
                "input_tokens": {"state": "absent", "value": None, "source": None},
                "cached_tokens": {"state": "absent", "value": None, "source": None},
                "comparison": None,
                "promotion_ticket": "TICKET-SECRET",
            }
        },
        "conflicts": {},
    }
    with pytest.raises(drops.CodexPromptCacheContractError, match="forbidden keys"):
        drops.validate_codex_prompt_cache_v1(namespace, call_id="call-1")


def test_should_return_none_for_legacy_rows_without_namespace() -> None:
    assert drops.validate_codex_prompt_cache_v1(None, call_id="call-1") is None


# ---------------------------------------------------------------------------
# Fetch plumbing.
# ---------------------------------------------------------------------------


async def test_should_refuse_any_database_other_than_aawm_tristore(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conn = _Connection([], database_name="litellm")
    _patch_pool(monkeypatch, conn)
    with pytest.raises(RuntimeError, match="aawm_tristore"):
        await drops.fetch_recent_codex_prompt_cache_drops(since=SINCE, until=UNTIL, environment="litellm-alpha")
    assert conn.fetch_calls == []


async def test_should_reject_inverted_window_before_touching_the_pool() -> None:
    with pytest.raises(ValueError, match="since must be earlier"):
        await drops.fetch_recent_codex_prompt_cache_drops(since=UNTIL, until=SINCE, environment="litellm-alpha")


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"limit": 0}, ValueError),
        ({"limit": drops._MAX_LIMIT + 1}, ValueError),
        ({"limit": True}, TypeError),
        ({"limit": "50"}, TypeError),
        ({"timeout_ms": 0}, ValueError),
        ({"timeout_ms": drops._MAX_TIMEOUT_MS + 1}, ValueError),
        ({"timeout_ms": None}, TypeError),
    ],
)
def test_should_bound_limit_and_timeout(kwargs: dict[str, Any], error: type[Exception]) -> None:
    args: dict[str, Any] = {"limit": 50, "timeout_ms": 5000}
    args.update(kwargs)
    with pytest.raises(error):
        drops.validate_limit_and_timeout(**args)


async def test_should_mark_truncated_when_limit_is_reached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conn = _Connection([_row()])
    _patch_pool(monkeypatch, conn)
    result = await drops.fetch_recent_codex_prompt_cache_drops(
        since=SINCE, until=UNTIL, environment="litellm-alpha", limit=1
    )
    assert result["truncated"] is True
    assert result["limit"] == 1


async def test_should_pass_optional_filters_as_null_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conn = _Connection([])
    _patch_pool(monkeypatch, conn)
    await drops.fetch_recent_codex_prompt_cache_drops(since=SINCE, until=UNTIL, environment="litellm-alpha")
    _query, args = conn.fetch_calls[0]
    assert args[3:6] == (None, None, None)
    assert args[6:] == (100_000, timedelta(seconds=10), drops.DEFAULT_LIMIT)
    assert conn.execute_calls[1][1] == (f"{drops.DEFAULT_TIMEOUT_MS}ms",)


async def test_should_surface_contract_errors_instead_of_empty_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    conn = _Connection([_row(comparison={"availability": "bogus"})])
    _patch_pool(monkeypatch, conn)
    with pytest.raises(drops.CodexPromptCacheContractError):
        await drops.fetch_recent_codex_prompt_cache_drops(since=SINCE, until=UNTIL, environment="litellm-alpha")


# ---------------------------------------------------------------------------
# CLI.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("2026-12-06T12:30:00Z", datetime(2026, 12, 6, 12, 30, tzinfo=UTC)),
        ("2026-12-06T12:30:00", datetime(2026, 12, 6, 12, 30, tzinfo=UTC)),  # naive -> UTC
        ("2026-12-06T07:30:00-05:00", datetime(2026, 12, 6, 12, 30, tzinfo=UTC)),
        ("2026-12-06T12:30:00.123456Z", datetime(2026, 12, 6, 12, 30, 0, 123456, tzinfo=UTC)),
    ],
)
def test_should_parse_utc_instants(value: str, expected: datetime) -> None:
    assert cli._parse_utc_instant(value, field="since") == expected


def test_should_exit_on_invalid_instant() -> None:
    with pytest.raises(SystemExit, match="--since must be an ISO-8601 instant"):
        cli._parse_utc_instant("yesterday", field="since")


def test_should_render_deterministic_table() -> None:
    result: dict[str, Any] = {
        "database": "aawm_tristore",
        "environment": "litellm-alpha",
        "since": SINCE,
        "until": UNTIL,
        "limit": 50,
        "timeout_ms": 5000,
        "truncated": False,
        "matches": [
            {
                "native_terminal_observed_at_utc": "2026-12-06T12:30:09Z",
                "litellm_call_id": "call-current",
                "ordinal": 1,
                "model": "gpt-5.3-codex",
                "account_hash": "acct_abc123",
                "gap_seconds": 5.0,
                "upstream_request_id": "req-current",
                "predecessor": {
                    "upstream_request_id": "req-prior",
                    "input_tokens": 150_000,
                    "cached_tokens": 149_000,
                },
                "input_tokens": 200_000,
                "cached_tokens": 0,
                "cached_share": 0.0,
                "comparison": {"relation": "appended"},
                "classification": drops.CLASSIFICATION_UNCHANGED_UNEXPLAINED,
            }
        ],
        "exclusions": [{"reason": "current_attempt_conflicted"}],
    }
    table = cli._render_table(result)
    lines = table.splitlines()
    header = lines[2]
    data = lines[3]
    assert header.split() == [
        "observed_at",
        "call_id",
        "ord",
        "model",
        "account_hash",
        "gap_s",
        "prior_req_id",
        "current_req_id",
        "prior_in_tok",
        "prior_cached",
        "in_tok",
        "cached",
        "share",
        "classification",
        "relation",
        "comparison_gap",
        "provider_reason",
    ]
    assert data.split() == [
        "2026-12-06T12:30:09Z",
        "call-current",
        "1",
        "gpt-5.3-codex",
        "acct_abc123",
        "5.0000",
        "req-prior",
        "req-current",
        "150000",
        "149000",
        "200000",
        "0",
        "0.0000",
        drops.CLASSIFICATION_UNCHANGED_UNEXPLAINED,
        "appended",
        "-",
        "-",
    ]
    assert "truncated=false" in lines[0]
    assert lines[-1] == "excluded=1 (see JSON output for reasons)"
    assert cli._render_table(result) == table


def test_should_render_empty_table() -> None:
    table = cli._render_table(
        {
            "database": "aawm_tristore",
            "environment": "litellm-alpha",
            "since": SINCE,
            "until": UNTIL,
            "limit": 50,
            "timeout_ms": 5000,
            "truncated": False,
            "matches": [],
            "exclusions": [],
        }
    )
    assert "(no matching drops)" in table


def test_should_emit_deterministic_sorted_json(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    payload: dict[str, Any] = {
        "database": "aawm_tristore",
        "since": SINCE,
        "until": UNTIL,
        "environment": "litellm-alpha",
        "account_hash": None,
        "model": None,
        "canonical_session_id": None,
        "limit": 50,
        "timeout_ms": 5000,
        "truncated": False,
        "matches": [],
        "exclusions": [],
    }

    async def _fake_fetch(**kwargs: Any) -> dict[str, Any]:
        assert kwargs["since"] == SINCE and kwargs["until"] == UNTIL
        assert kwargs["environment"] == "litellm-alpha"
        return payload

    monkeypatch.setattr(cli, "fetch_recent_codex_prompt_cache_drops", _fake_fetch)
    code = cli.main(
        [
            "--since",
            "2026-12-06T12:00:00Z",
            "--until",
            "2026-12-06T13:00:00Z",
            "--environment",
            "litellm-alpha",
        ]
    )
    out = capsys.readouterr().out
    assert code == 0
    parsed = json.loads(out)
    assert parsed["since"] == "2026-12-06T12:00:00+00:00"
    assert parsed["matches"] == []
    assert list(parsed) == sorted(parsed)


def test_should_print_error_json_and_exit_nonzero_on_runtime_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def _boom(**kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("Codex prompt-cache drop queries require database 'aawm_tristore'")

    monkeypatch.setattr(cli, "fetch_recent_codex_prompt_cache_drops", _boom)
    code = cli.main(
        [
            "--since",
            "2026-12-06T12:00:00Z",
            "--until",
            "2026-12-06T13:00:00Z",
            "--environment",
            "litellm-alpha",
        ]
    )
    out = capsys.readouterr().out
    assert code == 1
    assert json.loads(out) == {"error": "Codex prompt-cache drop queries require database 'aawm_tristore'"}
