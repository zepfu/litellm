"""Failing contract tests for Z.AI Coding Plan quota polling (ZAI-012).

These tests encode the sidecar poll contract. They must stay red until
``scripts/run_provider_status_observations_loop.py`` grows the named helpers.
Do not call live ``api.z.ai``. Do not print or persist host ``ZAI_KEY``.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import time
from dataclasses import fields
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from litellm.proxy.pass_through_endpoints.aawm_alias_routing import selection
from scripts import run_provider_status_observations_loop as loop


REPO_ROOT = Path(__file__).resolve().parents[2]
DEV_COMPOSE_PATH = REPO_ROOT / "docker-compose.dev.yml"
WSL_COMPOSE_PATH = REPO_ROOT / "docker-compose.wsl-grok-oidc.yml"

EXPECTED_QUOTA_URL = "https://api.z.ai/api/monitor/usage/quota/limit"
EXPECTED_SUBSCRIPTION_URL = "https://api.z.ai/api/biz/subscription/list"
BARE_USAGE_404_URL = "https://api.z.ai/api/monitor/usage"

FAKE_ZAI_KEY = "test-zai-coding-plan-key"
FAKE_ZAI_CODING_PLAN_API_KEY = "test-zai-coding-plan-alias-key"
FAKE_ORDINARY_ZAI_API_KEY = "ordinary-zai-api-key-must-not-be-used"
CUSTOMER_ID = "56091784974160639"
EXPECTED_ACCOUNT_HASH = hashlib.sha256(
    f"zai_coding_plan|customerId={CUSTOMER_ID}".encode("utf-8")
).hexdigest()

OPENQUOTA_TOKENS_LIMIT_FIXTURE = {
    "code": 200,
    "msg": "Operation successful",
    "data": {
        "limits": [
            {
                "type": "TOKENS_LIMIT",
                "unit": 3,
                "number": 5,
                "percentage": 17,
                "nextResetTime": 1782724971179,
            },
            {
                "type": "TOKENS_LIMIT",
                "unit": 6,
                "number": 1,
                "percentage": 3,
                "nextResetTime": 1783305486997,
            },
            {
                "type": "TIME_LIMIT",
                "unit": 5,
                "number": 1,
                "usage": 1000,
                "currentValue": 0,
                "remaining": 1000,
                "percentage": 0,
                "nextResetTime": 1785292686976,
            },
        ],
        "level": "pro",
    },
    "success": True,
}

LIVE_CREDIT_LIMIT_FIXTURE = {
    "code": 200,
    "msg": "Operation successful",
    "data": {
        "limits": [
            {
                "type": "CREDIT_LIMIT",
                "unit": 3,
                "number": 5,
                "usage": 12000,
                "currentValue": 0,
                "remaining": 12000,
                "percentage": 0,
            },
            {
                "type": "CREDIT_LIMIT",
                "unit": 6,
                "number": 1,
                "usage": 60000,
                "currentValue": 0,
                "remaining": 59999,
                "percentage": 1,
                "nextResetTime": 1787831598997,
            },
        ],
        "level": "pro",
    },
    "success": True,
}

ZERO_USAGE_NO_PERCENTAGE_MIXED_FIXTURE = {
    "code": 200,
    "msg": "Operation successful",
    "data": {
        "limits": [
            {
                "type": "CREDIT_LIMIT",
                "unit": 3,
                "number": 5,
                "usage": 0,
                "currentValue": 0,
                "remaining": 0,
            },
            {
                "type": "TIME_LIMIT",
                "unit": 5,
                "number": 1,
                "usage": 0,
                "currentValue": 0,
                "remaining": 0,
            },
            {
                "type": "CREDIT_LIMIT",
                "unit": 6,
                "number": 1,
                "usage": 60000,
                "currentValue": 0,
                "remaining": 59999,
                "percentage": 1,
            },
        ],
        "level": "pro",
    },
    "success": True,
}

SUBSCRIPTION_FIXTURE = {
    "code": 200,
    "msg": "Operation successful",
    "data": [
        {
            "productName": "GLM Coding Pro",
            "status": "VALID",
            "customerId": CUSTOMER_ID,
            "billingCycle": "quarterly",
            "inCurrentPeriod": True,
        }
    ],
    "success": True,
}

NO_PLAN_FIXTURE = {
    "code": 400,
    "msg": "This account does not have a coding plan subscription",
    "data": None,
    "success": False,
}

MALFORMED_LIMITS_FIXTURE = {
    "code": 200,
    "msg": "Operation successful",
    "data": {
        "limits": [
            {"type": "TOKENS_LIMIT", "unit": 3, "number": 5},
            {"type": "CREDIT_LIMIT", "unit": 6, "number": 1},
        ],
        "level": "pro",
    },
    "success": True,
}

ZERO_USAGE_WITHOUT_PERCENTAGE_FIXTURE = {
    "code": 200,
    "msg": "Operation successful",
    "data": {
        "limits": [
            {
                "type": "CREDIT_LIMIT",
                "unit": 3,
                "number": 5,
                "usage": 0,
                "currentValue": 0,
                "remaining": 0,
            },
            {
                "type": "TIME_LIMIT",
                "unit": 5,
                "number": 1,
                "usage": 0,
                "currentValue": 0,
                "remaining": 1000,
            },
            {
                "type": "CREDIT_LIMIT",
                "unit": 6,
                "number": 1,
                "usage": 60000,
                "currentValue": 0,
                "remaining": 59999,
                "percentage": 1,
                "nextResetTime": 1787831598997,
            },
        ],
        "level": "pro",
    },
    "success": True,
}

OUT_OF_RANGE_QUOTA_FIXTURE = {
    "code": 200,
    "msg": "Operation successful",
    "data": {
        "limits": [
            {
                "type": "CREDIT_LIMIT",
                "unit": 3,
                "number": 5,
                "usage": 12000,
                "currentValue": 0,
                "remaining": 13000,
            },
            {
                "type": "CREDIT_LIMIT",
                "unit": 3,
                "number": 5,
                "usage": -50,
                "remaining": 10,
                "percentage": -25,
            },
            {
                "type": "TIME_LIMIT",
                "unit": 5,
                "number": 1,
                "usage": 1000,
                "remaining": 1000,
                "percentage": 250,
            },
            {
                "type": "CREDIT_LIMIT",
                "unit": 6,
                "number": 1,
                "usage": 60000,
                "remaining": 59999,
                "percentage": 1,
                "nextResetTime": 1787831598997,
            },
        ],
        "level": "pro",
    },
    "success": True,
}


class _FakeHttpResponse:
    def __init__(self, payload: dict, *, status: int = 200) -> None:
        self.status = status
        self._body = json.dumps(payload).encode("utf-8")

    def getcode(self) -> int:
        return self.status

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


def _clear_zai_credential_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "ZAI_KEY",
        "ZAI_CODING_PLAN_API_KEY",
        "ZAI_API_KEY",
        "ZHIPU_API_KEY",
        "AAWM_ZAI_CODING_PLAN_QUOTA_POLL_ENABLED",
        "AAWM_ZAI_CODING_PLAN_QUOTA_URL",
        "AAWM_ZAI_CODING_PLAN_SUBSCRIPTION_URL",
    ):
        monkeypatch.delenv(name, raising=False)


def _base_loop_config(**overrides):
    kwargs = {
        "apply": False,
        "dsn": "postgresql://aawm:aawm_dev@pgbouncer:6432/aawm_tristore",
        "environment": "dev",
        "interval_seconds": 300.0,
        "timeout": 2.0,
        "ping_count": 1,
        "ping_timeout": 2,
        "skip_icmp": False,
        "once": True,
        "setup_schema": False,
        "db_lock_timeout_ms": 1000,
        "db_statement_timeout_ms": 5000,
    }
    kwargs.update(overrides)
    return loop.ProviderStatusLoopConfig(**kwargs)


def _zai_coding_plan_quota_poll_config(**overrides):
    values = {"zai_coding_plan_quota_poll_enabled": True}
    values.update(overrides)
    return _base_loop_config(**values)


def _payload_fields(payload: tuple) -> dict:
    evidence = json.loads(payload[17])
    return {
        "observed_at": payload[0],
        "client": payload[1],
        "client_version": payload[2],
        "account_hash": payload[3],
        "provider": payload[4],
        "model": payload[5],
        "quota_key": payload[6],
        "quota_period": payload[7],
        "quota_type": payload[8],
        "expected_reset_at": payload[9],
        "remaining_pct": payload[10],
        "quota_limit": payload[11],
        "quota_used": payload[12],
        "quota_remaining": payload[13],
        "raw_provider_fields": json.loads(payload[16]),
        "evidence": evidence,
        "environment": evidence.get("environment"),
        "source": payload[18],
    }


def _build_quota_payloads(usage_payload: dict, subscription_payload=None, **kwargs):
    return loop._build_zai_coding_plan_quota_rate_limit_payloads(
        _zai_coding_plan_quota_poll_config(),
        observed_at=datetime(2026, 8, 20, 12, 0, tzinfo=timezone.utc),
        usage_payload=usage_payload,
        subscription_payload=subscription_payload,
        **kwargs,
    )


def _serialized_payloads(payloads: list[tuple]) -> str:
    blobs = []
    for payload in payloads:
        blobs.append(payload[16] if isinstance(payload[16], str) else json.dumps(payload[16]))
        blobs.append(payload[17] if isinstance(payload[17], str) else json.dumps(payload[17]))
    return "\n".join(blobs)


def _assert_no_secret_material(blob: str, extra: tuple[str, ...] = ()) -> None:
    forbidden = (
        FAKE_ZAI_KEY,
        FAKE_ZAI_CODING_PLAN_API_KEY,
        FAKE_ORDINARY_ZAI_API_KEY,
        CUSTOMER_ID,
        *extra,
    )
    for secret in forbidden:
        assert secret not in blob


def test_default_zai_coding_plan_quota_poll_constant_is_off() -> None:
    assert loop.DEFAULT_ZAI_CODING_PLAN_QUOTA_POLL_ENABLED is False


def test_provider_status_loop_config_defaults_zai_coding_plan_quota_poll_off() -> None:
    field_names = {item.name for item in fields(loop.ProviderStatusLoopConfig)}
    assert "zai_coding_plan_quota_poll_enabled" in field_names
    assert _base_loop_config().zai_coding_plan_quota_poll_enabled is False


def test_cli_and_env_default_zai_coding_plan_quota_poll_off(monkeypatch) -> None:
    _clear_zai_credential_env(monkeypatch)
    help_text = loop._build_parser().format_help()
    config = loop.parse_config([])

    assert "AAWM_ZAI_CODING_PLAN_QUOTA_POLL_ENABLED" in help_text
    assert "--zai-coding-plan-quota-poll-enabled" in help_text
    assert "--no-zai-coding-plan-quota-poll" in help_text
    assert config.zai_coding_plan_quota_poll_enabled is False


def test_env_can_enable_zai_coding_plan_quota_poll(monkeypatch) -> None:
    _clear_zai_credential_env(monkeypatch)
    monkeypatch.setenv("AAWM_ZAI_CODING_PLAN_QUOTA_POLL_ENABLED", "1")

    config = loop.parse_config([])

    assert config.zai_coding_plan_quota_poll_enabled is True


def test_cli_can_disable_zai_coding_plan_quota_poll_when_env_is_on(monkeypatch) -> None:
    _clear_zai_credential_env(monkeypatch)
    monkeypatch.setenv("AAWM_ZAI_CODING_PLAN_QUOTA_POLL_ENABLED", "1")

    config = loop.parse_config(["--no-zai-coding-plan-quota-poll"])

    assert config.zai_coding_plan_quota_poll_enabled is False


def test_disabled_zai_coding_plan_quota_poll_task_returns_none_without_http(
    monkeypatch,
) -> None:
    _clear_zai_credential_env(monkeypatch)
    http_calls: list[object] = []

    def fake_urlopen(request, timeout=None):
        http_calls.append((request, timeout))
        raise AssertionError("disabled Z.AI coding-plan quota poll must not HTTP")

    monkeypatch.setattr(loop.urllib_request, "urlopen", fake_urlopen)
    config = _zai_coding_plan_quota_poll_config(
        zai_coding_plan_quota_poll_enabled=False,
    )

    result = loop._run_zai_coding_plan_quota_poll_task(
        config,
        loop.SidecarTaskState(),
        now_monotonic=100.0,
    )

    assert result is None
    assert http_calls == []


def test_default_zai_coding_plan_quota_urls_use_openquota_paths() -> None:
    assert loop.DEFAULT_ZAI_CODING_PLAN_QUOTA_URL == EXPECTED_QUOTA_URL
    assert loop.DEFAULT_ZAI_CODING_PLAN_SUBSCRIPTION_URL == EXPECTED_SUBSCRIPTION_URL
    assert loop.DEFAULT_ZAI_CODING_PLAN_QUOTA_URL != BARE_USAGE_404_URL
    assert not loop.DEFAULT_ZAI_CODING_PLAN_QUOTA_URL.rstrip("/").endswith(
        "/api/monitor/usage"
    )
    loop_src = (
        REPO_ROOT / "scripts" / "run_provider_status_observations_loop.py"
    ).read_text(encoding="utf-8")
    assert EXPECTED_QUOTA_URL in loop_src
    assert EXPECTED_SUBSCRIPTION_URL in loop_src
    assert f'"{BARE_USAGE_404_URL}"' not in loop_src
    assert f"'{BARE_USAGE_404_URL}'" not in loop_src


def test_credential_order_prefers_zai_key_then_coding_plan_alias(monkeypatch) -> None:
    _clear_zai_credential_env(monkeypatch)
    monkeypatch.setenv("ZAI_KEY", FAKE_ZAI_KEY)
    monkeypatch.setenv("ZAI_CODING_PLAN_API_KEY", FAKE_ZAI_CODING_PLAN_API_KEY)
    monkeypatch.setenv("ZAI_API_KEY", FAKE_ORDINARY_ZAI_API_KEY)

    resolved = loop._resolve_zai_coding_plan_quota_api_key()
    assert resolved == FAKE_ZAI_KEY

    monkeypatch.delenv("ZAI_KEY", raising=False)
    resolved_alias = loop._resolve_zai_coding_plan_quota_api_key()
    assert resolved_alias == FAKE_ZAI_CODING_PLAN_API_KEY


def test_credential_resolver_does_not_reuse_ordinary_zai_api_key(monkeypatch) -> None:
    _clear_zai_credential_env(monkeypatch)
    monkeypatch.setenv("ZAI_API_KEY", FAKE_ORDINARY_ZAI_API_KEY)
    resolver = loop._resolve_zai_coding_plan_quota_api_key
    assert callable(resolver)

    with pytest.raises(Exception) as exc_info:
        resolver()

    assert not isinstance(exc_info.value, AttributeError)
    rendered = str(exc_info.value)
    assert FAKE_ORDINARY_ZAI_API_KEY not in rendered
    telemetry_class = getattr(exc_info.value, "telemetry_class", None)
    if telemetry_class is not None:
        assert telemetry_class == "auth"


def test_enabled_poll_sends_bearer_authorization_and_openquota_urls(
    monkeypatch,
) -> None:
    _clear_zai_credential_env(monkeypatch)
    monkeypatch.setenv("ZAI_KEY", FAKE_ZAI_KEY)
    captured: list[object] = []

    def fake_urlopen(request, timeout=None):
        captured.append(request)
        url = getattr(request, "full_url", None) or getattr(request, "url", "")
        if urlsplit(url).path.endswith("/api/biz/subscription/list"):
            return _FakeHttpResponse(SUBSCRIPTION_FIXTURE)
        if urlsplit(url).path.endswith("/api/monitor/usage/quota/limit"):
            return _FakeHttpResponse(LIVE_CREDIT_LIMIT_FIXTURE)
        raise AssertionError(f"unexpected Z.AI poll URL: {url}")

    monkeypatch.setattr(loop.urllib_request, "urlopen", fake_urlopen)
    monkeypatch.setattr(
        loop,
        "_persist_zai_coding_plan_quota_observations",
        lambda *_args, **_kwargs: 0,
    )
    event = loop._run_zai_coding_plan_quota_poll_task(
        _zai_coding_plan_quota_poll_config(),
        loop.SidecarTaskState(),
        now_monotonic=100.0,
    )

    assert event is not None
    assert event["event"] == "zai_coding_plan_quota_poll"
    assert captured
    urls = [
        getattr(request, "full_url", None) or getattr(request, "url", "")
        for request in captured
    ]
    assert EXPECTED_QUOTA_URL in urls
    assert EXPECTED_SUBSCRIPTION_URL in urls
    assert BARE_USAGE_404_URL not in urls
    authorizations = {
        request.get_header("Authorization") or request.headers.get("Authorization")
        for request in captured
    }
    assert authorizations == {f"Bearer {FAKE_ZAI_KEY}"}
    serialized = json.dumps(event)
    _assert_no_secret_material(serialized)


def test_tokens_limit_fixture_emits_5h_and_weekly_percent_windows() -> None:
    payloads = _build_quota_payloads(
        OPENQUOTA_TOKENS_LIMIT_FIXTURE,
        SUBSCRIPTION_FIXTURE,
    )
    rows = [_payload_fields(payload) for payload in payloads]
    by_period = {row["quota_period"]: row for row in rows if row["quota_type"] != "credits"}
    five_hour = next(row for row in rows if row["quota_period"] == "5h")
    weekly = next(row for row in rows if row["quota_period"] == "7d")

    assert five_hour["remaining_pct"] == 83.0
    assert five_hour["quota_limit"] is None
    assert five_hour["quota_used"] is None
    assert five_hour["quota_remaining"] is None
    assert five_hour["provider"] == "zai_coding_plan"
    assert five_hour["source"] == "zai_coding_plan_quota_poll"
    assert weekly["remaining_pct"] == 97.0
    assert weekly["quota_limit"] is None
    assert weekly["quota_used"] is None
    assert weekly["quota_remaining"] is None
    serialized = _serialized_payloads(payloads)
    assert "invoice" not in serialized.lower()
    assert "usd" not in serialized.lower()
    time_limit_rows = [
        row
        for row in rows
        if row["quota_limit"] == 1000
        and row["quota_used"] == 0
        and row["quota_remaining"] == 1000
    ]
    if time_limit_rows:
        assert time_limit_rows[0]["remaining_pct"] == 100.0
    assert five_hour["quota_period"] == "5h"
    assert weekly["quota_period"] == "7d"
    assert five_hour["evidence"]["window"] == five_hour["quota_period"]
    assert weekly["evidence"]["window"] == weekly["quota_period"]
    assert by_period["5h"]["remaining_pct"] == 83.0
    assert by_period["7d"]["remaining_pct"] == 97.0


def test_credit_limit_fixture_emits_absolute_5h_and_weekly_windows() -> None:
    payloads = _build_quota_payloads(
        LIVE_CREDIT_LIMIT_FIXTURE,
        SUBSCRIPTION_FIXTURE,
    )
    rows = [_payload_fields(payload) for payload in payloads]
    five_hour = next(
        row
        for row in rows
        if row["quota_period"] == "5h" and row["quota_type"] == "credits"
    )
    weekly = next(
        row
        for row in rows
        if row["quota_period"] == "7d" and row["quota_type"] == "credits"
    )

    assert five_hour["quota_key"] == "zai_coding_plan_5h:credits"
    assert five_hour["quota_limit"] == 12000
    assert five_hour["quota_used"] == 0
    assert five_hour["quota_remaining"] == 12000
    assert five_hour["remaining_pct"] == 100.0
    assert five_hour["expected_reset_at"] is None
    assert five_hour["provider"] == "zai_coding_plan"
    assert five_hour["source"] == "zai_coding_plan_quota_poll"
    assert weekly["quota_key"] == "zai_coding_plan_7d:credits"
    assert weekly["quota_limit"] == 60000
    assert weekly["quota_used"] == 1
    assert weekly["quota_remaining"] == 59999
    assert weekly["remaining_pct"] == 99.0
    assert weekly["provider"] == "zai_coding_plan"
    assert weekly["source"] == "zai_coding_plan_quota_poll"
    for row in (five_hour, weekly):
        assert row["evidence"]["window"] == row["quota_period"]
        observation = selection._zai_coding_plan_quota_observation_from_row(
            row,
            expected_environment=row["environment"],
            now_epoch=row["observed_at"].timestamp() + 1.0,
        )
        assert observation is not None
        assert observation["quota_period"] == row["quota_period"]
        assert observation["evidence"] == row["evidence"]


def test_zero_usage_without_percentage_skips_unsafe_windows_and_keeps_valid_rows() -> None:
    payloads = _build_quota_payloads(
        ZERO_USAGE_NO_PERCENTAGE_MIXED_FIXTURE,
        SUBSCRIPTION_FIXTURE,
    )
    rows = [_payload_fields(payload) for payload in payloads]

    assert len(rows) == 1
    assert rows[0]["quota_period"] == "7d"
    assert rows[0]["quota_type"] == "credits"
    assert rows[0]["quota_limit"] == 60000
    assert rows[0]["quota_used"] == 1
    assert rows[0]["quota_remaining"] == 59999
    assert rows[0]["remaining_pct"] == 99.0


def test_account_hash_uses_hashed_customer_id_not_plaintext() -> None:
    payloads = _build_quota_payloads(
        LIVE_CREDIT_LIMIT_FIXTURE,
        SUBSCRIPTION_FIXTURE,
    )
    rows = [_payload_fields(payload) for payload in payloads]
    hashes = {row["account_hash"] for row in rows}

    assert hashes == {EXPECTED_ACCOUNT_HASH}
    serialized = _serialized_payloads(payloads)
    _assert_no_secret_material(serialized)
    assert CUSTOMER_ID not in json.dumps(rows, default=str)
    helper_hash = loop._hash_zai_coding_plan_account_identity(
        subscription_payload=SUBSCRIPTION_FIXTURE,
        api_key=FAKE_ZAI_KEY,
    )
    assert helper_hash == EXPECTED_ACCOUNT_HASH
    assert helper_hash != hashlib.sha256(FAKE_ZAI_KEY.encode("utf-8")).hexdigest()


def test_no_plan_response_does_not_invent_full_remaining_payloads() -> None:
    builder = loop._build_zai_coding_plan_quota_rate_limit_payloads
    assert callable(builder)
    try:
        payloads = _build_quota_payloads(NO_PLAN_FIXTURE, SUBSCRIPTION_FIXTURE)
    except Exception as exc:
        assert not isinstance(exc, AttributeError)
        telemetry_class = getattr(exc, "telemetry_class", None)
        assert telemetry_class in {None, "no_plan", "contract_drift"}
        assert "100" not in str(exc)
        return

    assert payloads == []


def test_malformed_limits_do_not_silently_invent_windows() -> None:
    builder = loop._build_zai_coding_plan_quota_rate_limit_payloads
    assert callable(builder)
    try:
        payloads = _build_quota_payloads(
            MALFORMED_LIMITS_FIXTURE,
            SUBSCRIPTION_FIXTURE,
        )
    except Exception as exc:
        assert not isinstance(exc, AttributeError)
        telemetry_class = getattr(exc, "telemetry_class", None)
        assert telemetry_class in {None, "malformed_telemetry", "contract_drift"}
        return

    rows = [_payload_fields(payload) for payload in payloads]
    assert rows == []
    invented = [
        row
        for row in rows
        if row["remaining_pct"] in {0.0, 100.0}
        or row["quota_limit"] not in {None}
    ]
    assert invented == []


def test_missing_coding_plan_credentials_are_auth_without_http(monkeypatch) -> None:
    _clear_zai_credential_env(monkeypatch)
    monkeypatch.setenv("ZAI_API_KEY", FAKE_ORDINARY_ZAI_API_KEY)
    http_calls: list[object] = []

    def fake_urlopen(request, timeout=None):
        http_calls.append((request, timeout))
        raise AssertionError("missing coding-plan credentials must not HTTP")

    monkeypatch.setattr(loop.urllib_request, "urlopen", fake_urlopen)
    event = loop._run_zai_coding_plan_quota_poll_task(
        _zai_coding_plan_quota_poll_config(),
        loop.SidecarTaskState(),
        now_monotonic=100.0,
    )

    assert event is not None
    assert event["event"] == "zai_coding_plan_quota_poll"
    assert event.get("error_class")
    assert event.get("telemetry_class") == "auth" or "auth" in str(
        event.get("error_class", "")
    ).lower()
    assert http_calls == []
    serialized = json.dumps(event)
    _assert_no_secret_material(serialized)


def test_compose_files_default_zai_coding_plan_quota_poll_off() -> None:
    dev_text = DEV_COMPOSE_PATH.read_text(encoding="utf-8")
    wsl_text = WSL_COMPOSE_PATH.read_text(encoding="utf-8")

    assert "AAWM_ZAI_CODING_PLAN_QUOTA_POLL_ENABLED" in dev_text
    assert "AAWM_ZAI_CODING_PLAN_QUOTA_POLL_ENABLED" in wsl_text
    assert (
        "AAWM_ZAI_CODING_PLAN_QUOTA_POLL_ENABLED=${AAWM_ZAI_CODING_PLAN_QUOTA_POLL_ENABLED:-0}"
        in dev_text
    )
    assert "AAWM_ZAI_CODING_PLAN_QUOTA_POLL_ENABLED=0" in wsl_text
    assert (
        "AAWM_ZAI_CODING_PLAN_QUOTA_POLL_ENABLED=${AAWM_ZAI_CODING_PLAN_QUOTA_POLL_ENABLED:-1}"
        not in dev_text
    )


def test_run_due_sidecar_tasks_registers_zai_coding_plan_quota_poll() -> None:
    # run_due_sidecar_tasks is a snapshot wrapper. Registration lives on the
    # inner scheduler it delegates to.
    source = inspect.getsource(loop._run_due_sidecar_tasks)
    assert "_run_zai_coding_plan_quota_poll_task" in source
    assert '"zai_coding_plan_quota_poll"' in source or "'zai_coding_plan_quota_poll'" in source


def test_run_due_sidecar_tasks_invokes_registered_zai_poll(monkeypatch) -> None:
    called = {}

    def fake_task(config, state, *, now_monotonic):
        called["config"] = config
        called["state"] = state
        called["now_monotonic"] = now_monotonic
        return {
            "event": "zai_coding_plan_quota_poll",
            "attempted": True,
            "skipped": True,
        }

    monkeypatch.setattr(loop, "_run_zai_coding_plan_quota_poll_task", fake_task)
    events = loop.run_due_sidecar_tasks(
        _zai_coding_plan_quota_poll_config(),
        loop.SidecarTaskState(),
        now_monotonic=100.0,
    )
    matching = [
        event for event in events if event.get("event") == "zai_coding_plan_quota_poll"
    ]
    assert matching
    assert called["now_monotonic"] == 100.0


def test_zero_usage_without_percentage_does_not_zero_divide_and_keeps_valid_siblings() -> None:
    payloads = _build_quota_payloads(
        ZERO_USAGE_WITHOUT_PERCENTAGE_FIXTURE,
        SUBSCRIPTION_FIXTURE,
    )
    rows = [_payload_fields(payload) for payload in payloads]
    weekly = next(
        row
        for row in rows
        if row["quota_period"] == "7d" and row["quota_type"] == "credits"
    )

    assert weekly["quota_limit"] == 60000
    assert weekly["quota_remaining"] == 59999
    assert weekly["quota_used"] == 1
    assert weekly["remaining_pct"] == 99.0
    for row in rows:
        assert 0.0 <= float(row["remaining_pct"]) <= 100.0
        if row["quota_used"] is not None:
            assert row["quota_used"] >= 0
        if row["quota_limit"] not in {None, 0, 0.0}:
            assert row["quota_remaining"] is None or row["quota_remaining"] >= 0


def test_negative_and_out_of_range_percentages_are_rejected_or_bounded() -> None:
    payloads = _build_quota_payloads(
        OUT_OF_RANGE_QUOTA_FIXTURE,
        SUBSCRIPTION_FIXTURE,
    )
    rows = [_payload_fields(payload) for payload in payloads]
    weekly = next(
        row
        for row in rows
        if row["quota_period"] == "7d" and row["quota_type"] == "credits"
    )

    assert weekly["remaining_pct"] == 99.0
    assert weekly["quota_used"] == 1
    for row in rows:
        assert 0.0 <= float(row["remaining_pct"]) <= 100.0
        if row["quota_used"] is not None:
            assert row["quota_used"] >= 0
        if row["quota_limit"] is not None:
            assert row["quota_limit"] >= 0


def _both_leg_usage(**limit_overrides):
    limits = [
        {
            "type": "CREDIT_LIMIT",
            "unit": 3,
            "number": 5,
            "usage": 100,
            "remaining": 40,
            "percentage": 60,
        },
        {
            "type": "CREDIT_LIMIT",
            "unit": 6,
            "number": 1,
            "usage": 100,
            "remaining": 80,
            "percentage": 20,
        },
    ]
    limits[0].update(limit_overrides.get("five_hour", {}))
    limits[1].update(limit_overrides.get("weekly", {}))
    extra = list(limit_overrides.get("extra", []))
    return {
        "code": 200,
        "msg": "Operation successful",
        "success": True,
        "data": {"limits": limits + extra, "level": "pro"},
    }


def _subscription_with_ids(*customer_ids: str) -> dict:
    return {
        "code": 200,
        "msg": "Operation successful",
        "success": True,
        "data": [{"customerId": customer_id, "status": "VALID"} for customer_id in customer_ids],
    }


def _classify(usage, subscription, **kwargs):
    return loop.classify_zai_coding_plan_poll(
        usage,
        subscription,
        environment=kwargs.pop("environment", "dev"),
        **kwargs,
    )


def _assert_six_outcomes(result) -> None:
    assert result.quota.outcome
    assert result.subscription.outcome
    assert isinstance(result.identity_count, int)
    assert isinstance(result.component_count, int)
    assert isinstance(result.required_windows_complete, bool)
    assert isinstance(result.generation_complete, bool)


def _assert_incomplete_does_not_persist(result, monkeypatch) -> None:
    calls: list[object] = []

    def spy(config, payloads):
        calls.append((config, payloads))
        raise AssertionError("incomplete generation must not open persistence")

    monkeypatch.setattr(loop, "_persist_zai_coding_plan_quota_observations", spy)
    inserted = loop.persist_zai_coding_plan_generation(
        _zai_coding_plan_quota_poll_config(apply=True),
        result,
        [tuple(range(20))],
    )
    assert inserted == 0
    assert calls == []
    assert result.generation_complete is False
    assert result.generation_id is None
    assert result.recovery_bearing is False
    assert loop.zai_coding_plan_poll_can_clear_cooldown(result) is False
    _assert_six_outcomes(result)


def test_http_error_leg_stays_explicit_and_does_not_persist(monkeypatch) -> None:
    quota_leg = loop.ZaiCodingPlanPollLeg(
        name="quota",
        http_status=503,
        outcome="http_error",
        payload=None,
        error_class="HTTPError",
    )
    result = _classify(None, SUBSCRIPTION_FIXTURE, quota_leg=quota_leg)
    assert result.quota.outcome == "http_error"
    assert result.subscription.outcome == "ok"
    assert result.component_count == 0
    _assert_incomplete_does_not_persist(result, monkeypatch)


def test_timeout_leg_is_not_a_zero_observation(monkeypatch) -> None:
    subscription_leg = loop.ZaiCodingPlanPollLeg(
        name="subscription",
        http_status=None,
        outcome="timeout",
        payload=None,
        error_class="TimeoutError",
    )
    result = _classify(LIVE_CREDIT_LIMIT_FIXTURE, None, subscription_leg=subscription_leg)
    assert result.subscription.outcome == "timeout"
    assert result.quota.outcome == "ok"
    assert result.recovery_bearing is False
    _assert_incomplete_does_not_persist(result, monkeypatch)


def test_malformed_json_leg_is_explicit(monkeypatch) -> None:
    quota_leg = loop.ZaiCodingPlanPollLeg(
        name="quota",
        http_status=200,
        outcome="malformed_json",
        payload=None,
        error_class="JSONDecodeError",
    )
    result = _classify(None, SUBSCRIPTION_FIXTURE, quota_leg=quota_leg)
    assert result.quota.outcome == "malformed_json"
    assert result.generation_complete is False
    _assert_incomplete_does_not_persist(result, monkeypatch)


def test_success_false_is_not_a_clean_zero(monkeypatch) -> None:
    result = _classify(NO_PLAN_FIXTURE, SUBSCRIPTION_FIXTURE)
    assert result.quota.outcome == "success_false"
    assert result.generation_complete is False
    assert result.component_count == 0
    _assert_incomplete_does_not_persist(result, monkeypatch)


def test_malformed_limit_structure_is_not_complete(monkeypatch) -> None:
    usage = {"code": 200, "success": True, "data": {"limits": {"type": "CREDIT_LIMIT"}}}
    result = _classify(usage, SUBSCRIPTION_FIXTURE)
    assert result.quota.outcome == "ok"
    assert result.component_count == 0
    assert result.generation_complete is False
    _assert_incomplete_does_not_persist(result, monkeypatch)


def test_zero_customer_ids_are_not_complete(monkeypatch) -> None:
    result = _classify(LIVE_CREDIT_LIMIT_FIXTURE, _subscription_with_ids())
    assert result.identity_count == 0
    assert result.account_hash is None
    assert result.generation_complete is False
    _assert_incomplete_does_not_persist(result, monkeypatch)


def test_multiple_customer_ids_are_not_complete(monkeypatch) -> None:
    result = _classify(
        LIVE_CREDIT_LIMIT_FIXTURE,
        _subscription_with_ids(CUSTOMER_ID, "another-customer"),
    )
    assert result.identity_count == 2
    assert result.account_hash is None
    assert result.generation_complete is False
    _assert_incomplete_does_not_persist(result, monkeypatch)


def test_unsupported_only_limits_are_not_zero_remaining(monkeypatch) -> None:
    usage = {
        "code": 200,
        "success": True,
        "data": {
            "limits": [
                {"type": "SOMETHING_ELSE", "unit": 3, "number": 5, "percentage": 100, "remaining": 0},
                {"type": "CREDIT_LIMIT", "unit": 9, "number": 9, "usage": 10, "remaining": 0},
            ]
        },
    }
    result = _classify(usage, SUBSCRIPTION_FIXTURE)
    assert result.unsupported_only is True
    assert result.generation_complete is False
    assert result.component_count == 0
    assert result.recovery_bearing is False
    _assert_incomplete_does_not_persist(result, monkeypatch)


def test_missing_5h_window_is_not_a_complete_generation(monkeypatch) -> None:
    usage = _both_leg_usage()
    usage["data"]["limits"] = [
        limit for limit in usage["data"]["limits"] if not (limit["unit"] == 3 and limit["number"] == 5)
    ]
    result = _classify(usage, SUBSCRIPTION_FIXTURE)
    assert "7d" in result.windows_present
    assert "5h" not in result.windows_present
    assert result.required_windows_complete is False
    assert result.generation_complete is False
    _assert_incomplete_does_not_persist(result, monkeypatch)


def test_missing_7d_window_is_not_a_complete_generation(monkeypatch) -> None:
    usage = _both_leg_usage()
    usage["data"]["limits"] = [
        limit for limit in usage["data"]["limits"] if not (limit["unit"] == 6 and limit["number"] == 1)
    ]
    result = _classify(usage, SUBSCRIPTION_FIXTURE)
    assert "5h" in result.windows_present
    assert "7d" not in result.windows_present
    assert result.required_windows_complete is False
    assert result.generation_id is None
    _assert_incomplete_does_not_persist(result, monkeypatch)


def test_complete_positive_generation_is_recovery_bearing() -> None:
    result = _classify(_both_leg_usage(), SUBSCRIPTION_FIXTURE)
    _assert_six_outcomes(result)
    assert result.quota.outcome == "ok"
    assert result.subscription.outcome == "ok"
    assert result.identity_count == 1
    assert result.component_count >= 2
    assert result.account_hash == EXPECTED_ACCOUNT_HASH
    assert result.required_windows_complete is True
    assert result.generation_complete is True
    assert isinstance(result.generation_id, str) and result.generation_id
    assert result.recovery_bearing is True
    assert loop.zai_coding_plan_poll_can_clear_cooldown(result) is True
    again = _classify(_both_leg_usage(), SUBSCRIPTION_FIXTURE)
    assert again.generation_id == result.generation_id


def test_non_object_payload_is_not_zero_quota(monkeypatch) -> None:
    result = _classify(["not-an-object"], SUBSCRIPTION_FIXTURE)
    assert result.quota.outcome == "non_object"
    assert result.component_count == 0
    assert result.recovery_bearing is False
    _assert_incomplete_does_not_persist(result, monkeypatch)


def test_transport_failure_is_not_zero_quota(monkeypatch) -> None:
    quota_leg = loop.ZaiCodingPlanPollLeg(
        name="quota",
        http_status=None,
        outcome="transport",
        payload=None,
        error_class="URLError",
    )
    result = _classify(None, SUBSCRIPTION_FIXTURE, quota_leg=quota_leg)
    assert result.quota.outcome == "transport"
    assert result.component_count == 0
    _assert_incomplete_does_not_persist(result, monkeypatch)


def test_complete_exhausted_generation_persists_without_recovery(monkeypatch) -> None:
    usage = _both_leg_usage(five_hour={"usage": 100, "remaining": 0, "percentage": 100})
    result = _classify(usage, SUBSCRIPTION_FIXTURE)
    assert result.generation_complete is True
    assert result.recovery_bearing is False
    calls: list[int] = []

    def spy(_config, payloads):
        calls.append(len(payloads))
        return len(payloads)

    monkeypatch.setattr(loop, "_persist_zai_coding_plan_quota_observations", spy)
    payloads = _build_quota_payloads(
        usage,
        SUBSCRIPTION_FIXTURE,
        generation_id=result.generation_id,
        generation_complete=True,
        recovery_bearing=False,
        poll_quota_outcome="ok",
        poll_subscription_outcome="ok",
    )
    inserted = loop.persist_zai_coding_plan_generation(
        _zai_coding_plan_quota_poll_config(apply=True),
        result,
        payloads,
    )
    assert inserted == len(payloads)
    assert calls == [len(payloads)]
    evidence = json.loads(payloads[0][17])
    assert evidence["complete"] is True
    assert evidence["health_status"] == "healthy"
    assert evidence["generation_complete"] is True
    assert evidence["recovery_bearing"] is False
    assert evidence["generation_id"] == result.generation_id
    assert evidence["poll_quota_outcome"] == "ok"


def test_builder_omits_generation_fields_when_kwargs_absent() -> None:
    payloads = _build_quota_payloads(LIVE_CREDIT_LIMIT_FIXTURE, SUBSCRIPTION_FIXTURE)
    evidence = json.loads(payloads[0][17])
    assert "generation_id" not in evidence
    assert evidence["complete"] is True
    assert evidence["health_status"] == "healthy"


def test_aggregate_mixed_units_uses_min_without_summing_limits() -> None:
    aggregated = loop.aggregate_zai_coding_plan_generation(
        [
            {"quota_period": "5h", "quota_type": "credits", "remaining_pct": 40.0, "quota_limit": 100, "quota_remaining": 40},
            {"quota_period": "5h", "quota_type": "percent", "remaining_pct": 10.0, "quota_limit": None, "quota_remaining": None},
            {"quota_period": "7d", "quota_type": "credits", "remaining_pct": 70.0, "quota_limit": 50, "quota_remaining": 35},
        ]
    )
    five_hour = aggregated["windows"]["5h"]
    assert five_hour["remaining_pct"] == 10.0
    assert five_hour["mixed_units"] is True
    assert five_hour["units"] == ["credits", "percent"]
    assert "total" not in five_hour
    assert five_hour["same_unit_totals"]["credits"]["quota_limit"] == 100.0
    assert five_hour["same_unit_totals"]["percent"]["quota_limit"] == 0.0
    assert five_hour["healthy"] is True
    assert aggregated["healthy_clearance"] is True


def test_aggregate_duplicate_same_unit_keeps_min_and_sums_same_unit() -> None:
    aggregated = loop.aggregate_zai_coding_plan_generation(
        [
            {"quota_period": "5h", "quota_type": "credits", "remaining_pct": 40.0, "quota_limit": 10, "quota_remaining": 4},
            {"quota_period": "5h", "quota_type": "credits", "remaining_pct": 40.0, "quota_limit": 20, "quota_remaining": 8},
            {"quota_period": "7d", "quota_type": "credits", "remaining_pct": 5.0, "quota_limit": 1, "quota_remaining": 1},
        ]
    )
    five_hour = aggregated["windows"]["5h"]
    assert five_hour["remaining_pct"] == 40.0
    assert five_hour["mixed_units"] is False
    assert five_hour["same_unit_totals"]["credits"]["quota_limit"] == 30.0
    assert five_hour["same_unit_totals"]["credits"]["quota_remaining"] == 12.0


def test_aggregate_one_exhausted_component_exhausts_period() -> None:
    aggregated = loop.aggregate_zai_coding_plan_generation(
        [
            {"quota_period": "5h", "quota_type": "credits", "remaining_pct": 0.0, "quota_limit": 10, "quota_remaining": 0},
            {"quota_period": "5h", "quota_type": "credits", "remaining_pct": 90.0, "quota_limit": 10, "quota_remaining": 9},
            {"quota_period": "7d", "quota_type": "percent", "remaining_pct": 90.0, "quota_limit": None, "quota_remaining": None},
        ]
    )
    assert aggregated["windows"]["5h"]["exhausted"] is True
    assert aggregated["windows"]["5h"]["healthy"] is False
    assert aggregated["windows"]["5h"]["remaining_pct"] == 0.0
    assert aggregated["healthy_clearance"] is False


def test_aggregate_small_positive_stays_positive_and_zero_is_exhausted() -> None:
    positive = loop.aggregate_zai_coding_plan_generation(
        [
            {"quota_period": "5h", "quota_type": "percent", "remaining_pct": 0.01, "quota_limit": None, "quota_remaining": None},
            {"quota_period": "7d", "quota_type": "percent", "remaining_pct": 0.01, "quota_limit": None, "quota_remaining": None},
        ]
    )
    assert positive["windows"]["5h"]["exhausted"] is False
    assert positive["windows"]["5h"]["healthy"] is True
    assert positive["windows"]["5h"]["remaining_pct"] == 0.01
    assert positive["healthy_clearance"] is True
    zero = loop.aggregate_zai_coding_plan_generation(
        [
            {"quota_period": "5h", "quota_type": "percent", "remaining_pct": 0.0, "quota_limit": None, "quota_remaining": None},
            {"quota_period": "7d", "quota_type": "percent", "remaining_pct": 1.0, "quota_limit": None, "quota_remaining": None},
        ]
    )
    assert zero["windows"]["5h"]["exhausted"] is True
    assert zero["windows"]["5h"]["remaining_pct"] == 0.0


def test_aggregate_unknown_period_and_unknown_remaining_do_not_invent_zero() -> None:
    aggregated = loop.aggregate_zai_coding_plan_generation(
        [
            {"quota_period": "1d", "quota_type": "count", "remaining_pct": 50.0, "quota_limit": 10, "quota_remaining": 5},
            {"quota_period": "5h", "quota_type": "credits", "remaining_pct": None, "quota_limit": 10, "quota_remaining": None},
            {"quota_period": "7d", "quota_type": "credits", "remaining_pct": 25.0, "quota_limit": 10, "quota_remaining": 2},
        ]
    )
    assert aggregated["unknown_component_count"] == 1
    five_hour = aggregated["windows"]["5h"]
    assert five_hour["complete"] is False
    assert five_hour["remaining_known"] is False
    assert five_hour["exhausted"] is False
    assert five_hour["healthy"] is False
    assert five_hour["remaining_pct"] is None
    assert aggregated["both_periods_complete"] is False
    assert aggregated["windows"]["7d"]["complete"] is True


def _generation_row(
    *,
    generation_id,
    observed_at,
    remaining_pct=40.0,
    period="5h",
    complete=True,
    environment="dev",
    account_hash=EXPECTED_ACCOUNT_HASH,
    quota_type="credits",
):
    evidence = {
        "environment": environment,
        "window": period,
        "complete": True,
        "health_status": "healthy",
    }
    if generation_id is not None:
        evidence["generation_id"] = generation_id
    if complete is not None:
        evidence["generation_complete"] = complete
    return {
        "observed_at": observed_at,
        "account_hash": account_hash,
        "quota_period": period,
        "quota_type": quota_type,
        "remaining_pct": remaining_pct,
        "quota_limit": 100,
        "quota_remaining": remaining_pct,
        "evidence": evidence,
    }


def _complete_pair(generation_id, observed_at, remaining=40.0, **kwargs):
    return [
        _generation_row(
            generation_id=generation_id,
            observed_at=observed_at,
            remaining_pct=remaining,
            period="5h",
            **kwargs,
        ),
        _generation_row(
            generation_id=generation_id,
            observed_at=observed_at,
            remaining_pct=remaining,
            period="7d",
            **kwargs,
        ),
    ]


def test_select_newest_complete_excludes_legacy_partial_and_foreign_rows() -> None:
    newer = datetime(2026, 11, 30, 12, 0, tzinfo=timezone.utc)
    older = newer - timedelta(hours=1)
    rows = [
        *_complete_pair(None, older, complete=None),
        *_complete_pair("partial", newer, complete=True),
        _generation_row(
            generation_id="partial",
            observed_at=newer,
            period="5h",
            complete=False,
            remaining_pct=1.0,
        ),
        *_complete_pair("other-account", newer, account_hash="f" * 64),
        *_complete_pair("other-env", newer, environment="prod"),
        *_complete_pair("older-complete", older, remaining=10.0),
        *_complete_pair("newer-complete", newer, remaining=10.0),
    ]
    rows[0]["evidence"].pop("generation_id", None)
    rows[1]["evidence"].pop("generation_id", None)
    selected = loop.select_newest_complete_zai_generation(
        rows,
        expected_environment="dev",
        account_hash=EXPECTED_ACCOUNT_HASH,
    )
    assert selected is not None
    assert selected["generation_id"] == "newer-complete"
    assert selected["observed_at"] == newer
    assert selected["account_hash"] == EXPECTED_ACCOUNT_HASH
    assert selected["environment"] == "dev"
    assert selected["recovery_bearing"] is True
    assert {row["quota_period"] for row in selected["rows"]} == {"5h", "7d"}


def test_select_newest_complete_prefers_newer_observed_at_when_values_match() -> None:
    older = datetime(2026, 11, 30, 10, 0, tzinfo=timezone.utc)
    newer = older + timedelta(minutes=5)
    selected = loop.select_newest_complete_zai_generation(
        [
            *_complete_pair("gen-a", older, remaining=40.0),
            *_complete_pair("gen-b", newer, remaining=40.0),
        ],
        expected_environment="dev",
        account_hash=EXPECTED_ACCOUNT_HASH,
    )
    assert selected is not None
    assert selected["generation_id"] == "gen-b"
    assert selected["observed_at"] == newer


def test_select_newest_complete_tie_breaks_generation_id_descending() -> None:
    observed_at = datetime(2026, 11, 30, 10, 0, tzinfo=timezone.utc)
    selected = loop.select_newest_complete_zai_generation(
        [
            *_complete_pair("gen-a", observed_at),
            *_complete_pair("gen-b", observed_at),
        ],
        expected_environment="dev",
        account_hash=EXPECTED_ACCOUNT_HASH,
    )
    assert selected is not None
    assert selected["generation_id"] == "gen-b"


def test_select_newest_complete_returns_none_without_a_qualifier() -> None:
    observed_at = datetime(2026, 11, 30, 10, 0, tzinfo=timezone.utc)
    legacy = _generation_row(generation_id=None, observed_at=observed_at, complete=None)
    legacy["evidence"].pop("generation_id", None)
    legacy["evidence"].pop("generation_complete", None)
    assert (
        loop.select_newest_complete_zai_generation(
            [legacy],
            expected_environment="dev",
            account_hash=EXPECTED_ACCOUNT_HASH,
        )
        is None
    )


def test_select_newest_complete_does_not_select_rolled_back_older_generation() -> None:
    older = datetime(2026, 11, 29, 10, 0, tzinfo=timezone.utc)
    newer = datetime(2026, 11, 30, 10, 0, tzinfo=timezone.utc)
    selected = loop.select_newest_complete_zai_generation(
        [
            *_complete_pair("rolled-back", older, remaining=90.0),
            *_complete_pair("current", newer, remaining=5.0),
        ],
        expected_environment="dev",
        account_hash=EXPECTED_ACCOUNT_HASH,
    )
    assert selected is not None
    assert selected["generation_id"] == "current"
    assert selected["observed_at"] == newer


def test_generation_select_sql_names_tristore_and_complete_generation() -> None:
    sql = loop.zai_coding_plan_generation_select_sql()
    assert "aawm_tristore" in sql
    assert "public.rate_limit_observations" in sql
    assert "generation_complete" in sql
    assert "generation_id" in sql
    assert "rate_limit_observations" in sql
    assert "aawm_archive_rate_limit_observations_daily" in sql
    assert "rate_limit_observations_retention_observed_at_id_idx" in sql
    assert "evidence->>'environment'" in sql
    assert "max(observed_at)" in sql
    assert "LIMIT 1" in sql


def test_shared_deadline_cancels_hung_leg_without_a_second_timeout() -> None:
    seen_events = []

    def fetch(url, api_key, timeout_seconds, cancel_event):
        seen_events.append(cancel_event)
        if url.endswith("/quota"):
            if cancel_event.wait(30):
                raise TimeoutError("cancelled")
            raise AssertionError("hung quota leg was not cancelled")
        return {"status_code": 200, "payload": SUBSCRIPTION_FIXTURE}

    started = time.monotonic()
    quota_leg, subscription_leg = loop.run_zai_coding_plan_status_fetch(
        {"quota": "https://example.test/quota", "subscription": "https://example.test/subscription"},
        api_key=FAKE_ZAI_KEY,
        deadline_seconds=0.25,
        fetch=fetch,
    )
    elapsed = time.monotonic() - started
    assert elapsed < 0.8
    assert quota_leg.outcome == "timeout"
    assert quota_leg.payload is None
    assert subscription_leg.outcome == "ok"
    assert seen_events
    assert all(event.is_set() for event in seen_events)


def test_result_finishing_after_deadline_is_not_persisted(monkeypatch) -> None:
    _clear_zai_credential_env(monkeypatch)
    monkeypatch.setenv("ZAI_KEY", FAKE_ZAI_KEY)
    persist_calls: list[object] = []

    def spy(*_args, **_kwargs):
        persist_calls.append(True)
        return 1

    def late_fetch(url, _api_key, _timeout_seconds, _cancel_event):
        time.sleep(0.35)
        if "quota" in url:
            return {"status_code": 200, "payload": _both_leg_usage()}
        return {"status_code": 200, "payload": SUBSCRIPTION_FIXTURE}

    monkeypatch.setattr(loop, "_persist_zai_coding_plan_quota_observations", spy)
    monkeypatch.setattr(loop, "_default_zai_coding_plan_status_fetch", late_fetch)
    started = time.monotonic()
    event = loop._run_zai_coding_plan_quota_poll_task(
        _zai_coding_plan_quota_poll_config(
            apply=True,
            zai_coding_plan_quota_poll_http_timeout_seconds=0.05,
        ),
        loop.SidecarTaskState(),
        now_monotonic=100.0,
    )
    assert time.monotonic() - started < 1.0
    assert event is not None
    assert event["generation_complete"] is False
    assert event["persisted"] is False
    assert event["quota_outcome"] == "timeout"
    assert event["subscription_outcome"] == "timeout"
    assert persist_calls == []
