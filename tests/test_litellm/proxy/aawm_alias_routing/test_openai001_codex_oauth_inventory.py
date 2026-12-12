from __future__ import annotations

import base64
import json
import time
from pathlib import Path
from typing import Any

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from litellm.proxy.pass_through_endpoints.aawm_alias_routing import codex_oauth
from litellm.secret_managers.codex_oauth_inventory import (
    CODEX_OAUTH_ACCOUNT_ENABLE_FILE_ENV,
    CODEX_OAUTH_INVENTORY_ENV,
    CODEX_OAUTH_REDACTED_ACCOUNT_DISPLAY,
    CodexOAuthCredentialError,
    CodexOAuthInventoryError,
    codex_oauth_account_identity_hash,
    codex_oauth_masked_account_display,
    load_codex_oauth_credential,
    load_codex_oauth_inventory,
    resolve_codex_oauth_account_enabled,
)
from scripts import codex_oauth_refresh
from scripts.set_codex_oauth_test_accounts import (
    build_overlay_payload,
    write_overlay,
)


def _jwt(
    account_id: str,
    *,
    expires_at: int,
    email: str | None = None,
    top_level_email: str | None = None,
) -> str:
    auth_claims = {"chatgpt_account_id": account_id}
    if email is not None:
        auth_claims["email"] = email
    payload = {
        "exp": expires_at,
        "https://api.openai.com/auth": auth_claims,
    }
    if top_level_email is not None:
        payload["email"] = top_level_email
    encoded = base64.urlsafe_b64encode(json.dumps(payload).encode()).decode()
    return f"header.{encoded.rstrip('=')}.signature"


def _write_auth(
    path: Path,
    *,
    account_id: str,
    token_name: str = "one",
    id_token_email: str | None = None,
    id_token_top_level_email: str | None = None,
    access_token_email: str | None = None,
    access_token_top_level_email: str | None = None,
    expires_at: int,
) -> str:
    access_token = _jwt(
        account_id,
        expires_at=expires_at,
        email=access_token_email,
        top_level_email=access_token_top_level_email,
    )
    path.write_text(
        json.dumps(
            {
                "tokens": {
                    "access_token": access_token,
                    "refresh_token": f"refresh-{token_name}",
                    "id_token": _jwt(
                        account_id,
                        expires_at=expires_at,
                        email=id_token_email,
                        top_level_email=id_token_top_level_email,
                    ),
                    "account_id": account_id,
                    "expires_at": expires_at,
                }
            }
        ),
        encoding="utf-8",
    )
    path.chmod(0o600)
    return access_token


def _account(
    tmp_path: Path,
    *,
    label: str,
    account_id: str,
    priority: int,
    models: list[str],
    enabled: bool = True,
) -> dict[str, Any]:
    return {
        "label": label,
        "auth_path": str(tmp_path / f"{label}.json"),
        "lock_path": str(tmp_path / f"{label}.lock"),
        "priority": priority,
        "weight": 1.0,
        "enabled": enabled,
        "models": models,
        "expected_account_hash": codex_oauth_account_identity_hash(account_id),
    }


def _inventory_json(
    accounts: list[dict[str, Any]],
    *,
    routing: dict[str, Any] | None = None,
) -> str:
    payload: dict[str, Any] = {"schema_version": 1, "accounts": accounts}
    if routing is not None:
        payload["routing"] = routing
    return json.dumps(payload)


def _request(headers: dict[str, str] | None = None) -> Request:
    raw_headers = [
        (name.lower().encode(), value.encode())
        for name, value in (headers or {}).items()
    ]
    return Request(
        {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/",
            "raw_path": b"/",
            "query_string": b"",
            "headers": raw_headers,
            "client": ("test", 123),
            "server": ("test", 80),
        }
    )


@pytest.fixture(autouse=True)
def _configure_codex_oauth_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(CODEX_OAUTH_ACCOUNT_ENABLE_FILE_ENV, raising=False)
    monkeypatch.delenv("AAWM_CODEX_OAUTH_ACCOUNT1_ENABLED", raising=False)
    monkeypatch.delenv("AAWM_CODEX_OAUTH_ACCOUNT2_ENABLED", raising=False)
    codex_oauth.configure_codex_oauth_runtime(
        get_request_header_or_passthrough_alias=lambda request, name: (
            request.headers.get(name)
            or request.headers.get(f"x-pass-{name}")
        )
    )


def test_codex_oauth_masked_account_display_bounded_by_local_length() -> None:
    assert codex_oauth_masked_account_display("long.local.name@example.com") == (
        "long*name@example.com"
    )
    assert codex_oauth_masked_account_display("ab@example.com") == (
        "a*@example.com"
    )
    assert codex_oauth_masked_account_display("abcdefghi@example.com") == (
        "a*i@example.com"
    )
    assert codex_oauth_masked_account_display("complete@example.com") == (
        "c*e@example.com"
    )
    assert codex_oauth_masked_account_display("c@example.com") == (
        "*@example.com"
    )
    assert codex_oauth_masked_account_display("user@example.com\n") is None
    assert codex_oauth_masked_account_display("us\ter@example.com") is None
    assert codex_oauth_masked_account_display("../etc/passwd@example.com") is None
    assert codex_oauth_masked_account_display("user@../example.com") is None
    assert codex_oauth_masked_account_display("user@-example.com") is None
    assert codex_oauth_masked_account_display("user@example.com.") is None
    assert codex_oauth_masked_account_display("@example.com") is None
    assert codex_oauth_masked_account_display("local@") is None


def test_rollup_account_display_map_keeps_only_validated_entries(
    tmp_path: Path,
) -> None:
    from litellm.proxy import aawm_route_logging

    display_map_path = tmp_path / "codex_oauth_account_display.json"
    display_map_path.write_text(
        json.dumps(
            {
                "000000000001": "first.login@example.com",
                "not-a-hash": "skipped@example.com",
                "000000000002": "not-an-email",
                " 000000000003 ": "third.login@example.com",
            }
        ),
        encoding="utf-8",
    )

    assert aawm_route_logging._load_aawm_route_rollup_account_display_map(
        str(display_map_path)
    ) == {
        "000000000001": "first.login@example.com",
        "000000000003": "third.login@example.com",
    }
    assert (
        aawm_route_logging._load_aawm_route_rollup_account_display_map(
            str(tmp_path / "missing.json")
        )
        == {}
    )


def test_loader_derives_only_masked_account_display(tmp_path: Path) -> None:
    account = _account(
        tmp_path,
        label="account1",
        account_id="acct-one",
        priority=10,
        models=["*"],
    )
    _write_auth(
        Path(account["auth_path"]),
        account_id="acct-one",
        id_token_top_level_email="complete.name@example.com",
        expires_at=int(time.time()) + 3600,
    )
    credential = load_codex_oauth_credential(
        load_codex_oauth_inventory(_inventory_json([account])).records[0]
    )

    assert credential.account_display == "comp*name@example.com"
    assert "complete.name" not in repr(credential)


def test_loader_prefers_valid_top_level_email_claim(tmp_path: Path) -> None:
    account = _account(
        tmp_path,
        label="account1",
        account_id="acct-one",
        priority=10,
        models=["*"],
    )
    _write_auth(
        Path(account["auth_path"]),
        account_id="acct-one",
        id_token_email="nested@example.com",
        id_token_top_level_email="top.level@example.com",
        access_token_top_level_email="access@example.com",
        expires_at=int(time.time()) + 3600,
    )

    credential = load_codex_oauth_credential(
        load_codex_oauth_inventory(_inventory_json([account])).records[0]
    )

    assert credential.account_display == "t*l@example.com"


def test_loader_redacts_nested_id_token_email_claim(tmp_path: Path) -> None:
    account = _account(
        tmp_path,
        label="account1",
        account_id="acct-one",
        priority=10,
        models=["*"],
    )
    _write_auth(
        Path(account["auth_path"]),
        account_id="acct-one",
        id_token_email="nested@example.com",
        id_token_top_level_email="invalid",
        access_token_top_level_email="access@example.com",
        expires_at=int(time.time()) + 3600,
    )

    credential = load_codex_oauth_credential(
        load_codex_oauth_inventory(_inventory_json([account])).records[0]
    )

    assert credential.account_display == CODEX_OAUTH_REDACTED_ACCOUNT_DISPLAY


def test_loader_redacts_access_token_email_claims(tmp_path: Path) -> None:
    account = _account(
        tmp_path,
        label="account1",
        account_id="acct-one",
        priority=10,
        models=["*"],
    )
    _write_auth(
        Path(account["auth_path"]),
        account_id="acct-one",
        access_token_email="nested.access@example.com",
        access_token_top_level_email="access@example.com",
        expires_at=int(time.time()) + 3600,
    )

    credential = load_codex_oauth_credential(
        load_codex_oauth_inventory(_inventory_json([account])).records[0]
    )

    assert credential.account_display == CODEX_OAUTH_REDACTED_ACCOUNT_DISPLAY


def test_loader_redacts_invalid_email_fallback(tmp_path: Path) -> None:
    account = _account(
        tmp_path,
        label="account1",
        account_id="acct-one",
        priority=10,
        models=["*"],
    )
    _write_auth(
        Path(account["auth_path"]),
        account_id="acct-one",
        id_token_email="invalid",
        id_token_top_level_email="also-invalid",
        access_token_top_level_email="access@example.com",
        expires_at=int(time.time()) + 3600,
    )

    credential = load_codex_oauth_credential(
        load_codex_oauth_inventory(_inventory_json([account])).records[0]
    )

    assert credential.account_display == CODEX_OAUTH_REDACTED_ACCOUNT_DISPLAY


def test_loader_degrades_missing_email_without_identity_or_token_leakage(
    tmp_path: Path,
) -> None:
    account = _account(
        tmp_path,
        label="account1",
        account_id="acct-one",
        priority=10,
        models=["*"],
    )
    access_token = _write_auth(
        Path(account["auth_path"]),
        account_id="acct-one",
        token_name="secret-token-marker",
        expires_at=int(time.time()) + 3600,
    )
    credential = load_codex_oauth_credential(
        load_codex_oauth_inventory(_inventory_json([account])).records[0]
    )

    assert credential.account_display == CODEX_OAUTH_REDACTED_ACCOUNT_DISPLAY
    assert "acct-one" not in repr(credential)
    assert "secret-token-marker" not in repr(credential)
    assert access_token not in repr(credential)


def test_inventory_is_explicit_ordered_and_model_eligible(tmp_path: Path) -> None:
    account1 = _account(
        tmp_path,
        label="account1",
        account_id="acct-one",
        priority=20,
        models=["*"],
    )
    account2 = _account(
        tmp_path,
        label="account2",
        account_id="acct-two",
        priority=10,
        models=["gpt-selected"],
    )
    disabled = _account(
        tmp_path,
        label="disabled",
        account_id="acct-disabled",
        priority=0,
        models=["*"],
        enabled=False,
    )

    inventory = load_codex_oauth_inventory(
        _inventory_json([account1, account2, disabled])
    )

    assert [record.label for record in inventory.records] == [
        "account1",
        "account2",
        "disabled",
    ]
    assert [record.label for record in inventory.ordered_records()] == [
        "disabled",
        "account2",
        "account1",
    ]
    assert [
        record.label
        for record in inventory.ordered_records(enabled_only=True)
    ] == ["account2", "account1"]
    assert inventory.select_record(model="gpt-selected").label == "account2"
    assert inventory.select_record(model="other-model").label == "account1"
    assert inventory.records[0].weight == 1.0
    assert str(inventory.records[0].auth_path) not in repr(inventory.records[0])
    assert inventory.routing.credential_affinity == "pinned"


def test_inventory_env_disable_keeps_only_account1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(CODEX_OAUTH_ACCOUNT_ENABLE_FILE_ENV, raising=False)
    monkeypatch.setenv("AAWM_CODEX_OAUTH_ACCOUNT2_ENABLED", "false")
    inventory = load_codex_oauth_inventory(
        _inventory_json(
            [
                _account(
                    tmp_path,
                    label="account1",
                    account_id="acct-one",
                    priority=10,
                    models=["*"],
                ),
                _account(
                    tmp_path,
                    label="account2",
                    account_id="acct-two",
                    priority=20,
                    models=["*"],
                ),
            ]
        )
    )
    assert [
        record.label for record in inventory.ordered_records(enabled_only=True)
    ] == ["account1"]
    assert inventory.select_record().label == "account1"


def test_inventory_overlay_wins_over_env_and_selects_account2(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    overlay = tmp_path / "enable.json"
    overlay.write_text(
        json.dumps({"account1": False, "account2": True}),
        encoding="utf-8",
    )
    monkeypatch.setenv(CODEX_OAUTH_ACCOUNT_ENABLE_FILE_ENV, str(overlay))
    monkeypatch.setenv("AAWM_CODEX_OAUTH_ACCOUNT1_ENABLED", "true")
    inventory = load_codex_oauth_inventory(
        _inventory_json(
            [
                _account(
                    tmp_path,
                    label="account1",
                    account_id="acct-one",
                    priority=10,
                    models=["*"],
                ),
                _account(
                    tmp_path,
                    label="account2",
                    account_id="acct-two",
                    priority=20,
                    models=["*"],
                ),
            ]
        )
    )
    assert resolve_codex_oauth_account_enabled("account1", True) is False
    assert [
        record.label for record in inventory.ordered_records(enabled_only=True)
    ] == ["account2"]
    assert inventory.select_record().label == "account2"


def test_inventory_script_only_account1_overlay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    overlay = tmp_path / "enable.json"
    write_overlay(overlay, build_overlay_payload(only="account1"))
    monkeypatch.setenv(CODEX_OAUTH_ACCOUNT_ENABLE_FILE_ENV, str(overlay))
    inventory = load_codex_oauth_inventory(
        _inventory_json(
            [
                _account(
                    tmp_path,
                    label="account1",
                    account_id="acct-one",
                    priority=10,
                    models=["*"],
                ),
                _account(
                    tmp_path,
                    label="account2",
                    account_id="acct-two",
                    priority=20,
                    models=["*"],
                ),
            ]
        )
    )
    assert json.loads(overlay.read_text(encoding="utf-8")) == {
        "account1": True,
        "account2": False,
    }
    assert [
        record.label for record in inventory.ordered_records(enabled_only=True)
    ] == ["account1"]


def test_inventory_invalid_env_enable_flag_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(CODEX_OAUTH_ACCOUNT_ENABLE_FILE_ENV, raising=False)
    monkeypatch.setenv("AAWM_CODEX_OAUTH_ACCOUNT1_ENABLED", "maybe")
    with pytest.raises(CodexOAuthInventoryError, match="invalid"):
        load_codex_oauth_inventory(
            _inventory_json(
                [
                    _account(
                        tmp_path,
                        label="account1",
                        account_id="acct-one",
                        priority=10,
                        models=["*"],
                    )
                ]
            )
        )


def test_inventory_missing_overlay_file_uses_json_and_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        CODEX_OAUTH_ACCOUNT_ENABLE_FILE_ENV,
        str(tmp_path / "missing.json"),
    )
    inventory = load_codex_oauth_inventory(
        _inventory_json(
            [
                _account(
                    tmp_path,
                    label="account1",
                    account_id="acct-one",
                    priority=10,
                    models=["*"],
                ),
                _account(
                    tmp_path,
                    label="account2",
                    account_id="acct-two",
                    priority=20,
                    models=["*"],
                    enabled=False,
                ),
            ]
        )
    )
    assert [
        record.label for record in inventory.ordered_records(enabled_only=True)
    ] == ["account1"]


def test_compose_exposes_codex_oauth_account_enable_env() -> None:
    repo = Path(__file__).resolve().parents[4]
    for name in ("docker-compose.alpha.yml", "docker-compose.dev.yml"):
        text = (repo / name).read_text(encoding="utf-8")
        assert "AAWM_CODEX_OAUTH_ACCOUNT1_ENABLED=${AAWM_CODEX_OAUTH_ACCOUNT1_ENABLED:-true}" in text
        assert "AAWM_CODEX_OAUTH_ACCOUNT2_ENABLED=${AAWM_CODEX_OAUTH_ACCOUNT2_ENABLED:-true}" in text
        assert "AAWM_CODEX_OAUTH_ACCOUNT_ENABLE_FILE=${AAWM_CODEX_OAUTH_ACCOUNT_ENABLE_FILE:-/app/.analysis/runtime/codex_oauth_account_enable.json}" in text


def test_inventory_parses_interchangeable_priority_policy(
    tmp_path: Path,
) -> None:
    account = _account(
        tmp_path,
        label="account1",
        account_id="acct-one",
        priority=10,
        models=["*"],
    )
    inventory = load_codex_oauth_inventory(
        _inventory_json(
            [account],
            routing={
                "credential_affinity": "interchangeable",
                "strategy": "priority",
            },
        )
    )

    assert inventory.routing.accounts_are_interchangeable is True
    assert inventory.routing.strategy == "priority"


@pytest.mark.parametrize(
    "duplicate_field",
    ["label", "auth_path", "lock_path", "expected_account_hash"],
)
def test_inventory_rejects_duplicate_identity_fields(
    tmp_path: Path,
    duplicate_field: str,
) -> None:
    account1 = _account(
        tmp_path,
        label="account1",
        account_id="acct-one",
        priority=10,
        models=["*"],
    )
    account2 = _account(
        tmp_path,
        label="account2",
        account_id="acct-two",
        priority=20,
        models=["*"],
    )
    account2[duplicate_field] = account1[duplicate_field]

    with pytest.raises(CodexOAuthInventoryError):
        load_codex_oauth_inventory(_inventory_json([account1, account2]))


def test_inventory_rejects_implicit_path_globs(tmp_path: Path) -> None:
    account = _account(
        tmp_path,
        label="account1",
        account_id="acct-one",
        priority=10,
        models=["*"],
    )
    account["auth_path"] = str(tmp_path / "oauth.*.json")

    with pytest.raises(CodexOAuthInventoryError, match="explicit path"):
        load_codex_oauth_inventory(_inventory_json([account]))


@pytest.mark.asyncio
async def test_selected_record_alone_builds_headers_without_writes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = int(time.time())
    account1 = _account(
        tmp_path,
        label="account1",
        account_id="acct-one",
        priority=10,
        models=["gpt-selected"],
    )
    account2 = _account(
        tmp_path,
        label="account2",
        account_id="acct-two",
        priority=20,
        models=["gpt-selected"],
    )
    account1_token = _write_auth(
        Path(account1["auth_path"]),
        account_id="acct-one",
        token_name="one",
        expires_at=now + 3600,
    )
    account2_token = _write_auth(
        Path(account2["auth_path"]),
        account_id="acct-two",
        token_name="two",
        expires_at=now + 3600,
    )
    before = Path(account1["auth_path"]).read_bytes()
    monkeypatch.setenv(
        CODEX_OAUTH_INVENTORY_ENV,
        _inventory_json([account1, account2]),
    )

    selection = await codex_oauth._load_local_codex_auth_selection(
        _request(
            {
                "session_id": "session-1",
                "ChatGPT-Account-Id": "acct-two",
            }
        ),
        account_label="account1",
        model="gpt-selected",
    )

    assert selection.account_label == "account1"
    assert selection.account_hash == account1["expected_account_hash"]
    assert selection.headers["Authorization"] == f"Bearer {account1_token}"
    assert selection.headers["ChatGPT-Account-Id"] == "acct-one"
    assert account2_token not in json.dumps(selection.headers)
    assert Path(account1["auth_path"]).read_bytes() == before
    assert not Path(account1["lock_path"]).exists()
    assert not Path(account2["lock_path"]).exists()


@pytest.mark.asyncio
async def test_identity_swap_fails_with_only_safe_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    account = _account(
        tmp_path,
        label="account1",
        account_id="acct-one",
        priority=10,
        models=["*"],
    )
    leaked_token = _write_auth(
        Path(account["auth_path"]),
        account_id="acct-two",
        token_name="leaked",
        expires_at=int(time.time()) + 3600,
    )
    monkeypatch.setenv(
        CODEX_OAUTH_INVENTORY_ENV,
        _inventory_json([account]),
    )

    with pytest.raises(HTTPException) as exc_info:
        await codex_oauth._load_local_codex_auth_headers(_request())

    detail = str(exc_info.value.detail)
    assert "identity mismatch" in detail
    assert account["expected_account_hash"] in detail
    assert codex_oauth_account_identity_hash("acct-two") in detail
    assert "acct-one" not in detail
    assert "acct-two" not in detail
    assert leaked_token not in detail
    assert str(account["auth_path"]) not in detail


def test_loader_fails_closed_for_missing_malformed_symlink_and_mode(
    tmp_path: Path,
) -> None:
    account = _account(
        tmp_path,
        label="account1",
        account_id="acct-one",
        priority=10,
        models=["*"],
    )
    record = load_codex_oauth_inventory(
        _inventory_json([account])
    ).records[0]
    auth_path = Path(account["auth_path"])

    with pytest.raises(CodexOAuthCredentialError, match="missing"):
        load_codex_oauth_credential(record)

    auth_path.write_text("{", encoding="utf-8")
    auth_path.chmod(0o600)
    with pytest.raises(CodexOAuthCredentialError, match="malformed"):
        load_codex_oauth_credential(record)

    _write_auth(
        auth_path,
        account_id="acct-one",
        token_name="one",
        expires_at=int(time.time()) + 3600,
    )
    auth_path.chmod(0o644)
    with pytest.raises(CodexOAuthCredentialError, match="permissions"):
        load_codex_oauth_credential(record)

    auth_path.unlink()
    target = tmp_path / "target.json"
    _write_auth(
        target,
        account_id="acct-one",
        token_name="one",
        expires_at=int(time.time()) + 3600,
    )
    auth_path.symlink_to(target)
    with pytest.raises(CodexOAuthCredentialError, match="symlink"):
        load_codex_oauth_credential(record)


@pytest.mark.asyncio
async def test_missing_inventory_fails_before_api_key_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    legacy_path = tmp_path / ".codex" / "auth.json"
    legacy_path.parent.mkdir()
    _write_auth(
        legacy_path,
        account_id="acct-legacy",
        token_name="legacy",
        expires_at=int(time.time()) + 3600,
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv(CODEX_OAUTH_INVENTORY_ENV, raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-be-used")

    with pytest.raises(HTTPException) as exc_info:
        await codex_oauth._load_local_codex_auth_headers(_request())

    detail = str(exc_info.value.detail)
    assert CODEX_OAUTH_INVENTORY_ENV in detail
    assert "must-not-be-used" not in detail
    assert "api.openai.com" not in detail


def test_record_refresh_rejects_identity_change_without_publishing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    account = _account(
        tmp_path,
        label="account1",
        account_id="acct-one",
        priority=10,
        models=["*"],
    )
    auth_path = Path(account["auth_path"])
    _write_auth(
        auth_path,
        account_id="acct-one",
        token_name="one",
        expires_at=1,
    )
    before = auth_path.read_bytes()
    record = load_codex_oauth_inventory(
        _inventory_json([account])
    ).records[0]
    replacement_token = _jwt(
        "acct-two",
        expires_at=int(time.time()) + 3600,
    )
    monkeypatch.setattr(
        codex_oauth_refresh,
        "_refresh_token_data",
        lambda *args, **kwargs: {
            "access_token": replacement_token,
            "id_token": replacement_token,
            "refresh_token": "replacement-refresh",
        },
    )

    result = codex_oauth_refresh.refresh_codex_oauth_inventory_record(
        record,
        force=True,
    )

    assert result["refreshed"] is False
    assert result["error_class"] == "CodexOAuthIdentityMismatchError"
    assert result["account_label"] == "account1"
    assert result["account_hash"] == account["expected_account_hash"]
    assert "auth_file" not in result
    assert "account_id" not in result
    assert "acct-one" not in json.dumps(result)
    assert "acct-two" not in json.dumps(result)
    assert str(auth_path) not in json.dumps(result)
    assert auth_path.read_bytes() == before
    assert Path(account["lock_path"]).exists()


@pytest.mark.parametrize("kind", ["fifo", "directory", "oversized", "0400", "0700"])
def test_readiness_rejects_unsafe_file_shapes(tmp_path: Path, kind: str) -> None:
    import os
    from litellm.secret_managers import codex_oauth_inventory as inventory

    account = _account(tmp_path, label="account1", account_id="acct-one",
                       priority=10, models=["*"])
    record = load_codex_oauth_inventory(_inventory_json([account])).records[0]
    path = record.auth_path
    if kind == "fifo":
        os.mkfifo(path, 0o600)
    elif kind == "directory":
        path.mkdir()
    else:
        _write_auth(path, account_id="acct-one", expires_at=int(time.time()) + 3600)
        if kind == "oversized":
            path.write_bytes(b"x" * (inventory.CODEX_OAUTH_AUTH_FILE_MAX_BYTES + 1))
        else:
            path.chmod(int(kind, 8))
    with pytest.raises(CodexOAuthCredentialError):
        inventory.read_codex_oauth_snapshot_sync(record)


def test_readiness_replacement_preserves_held_snapshot(tmp_path: Path) -> None:
    from litellm.secret_managers import codex_oauth_inventory as inventory

    account = _account(tmp_path, label="account1", account_id="acct-one",
                       priority=10, models=["*"])
    record = load_codex_oauth_inventory(_inventory_json([account])).records[0]
    _write_auth(record.auth_path, account_id="acct-one", expires_at=2000000000)
    first = inventory.read_codex_oauth_snapshot_sync(record)
    replacement = tmp_path / "replacement.json"
    _write_auth(replacement, account_id="acct-one", expires_at=2000003600)
    replacement.replace(record.auth_path)
    second = inventory.read_codex_oauth_snapshot_sync(record)
    assert first.expires_at == 2000000000
    assert second.expires_at == 2000003600
    assert first.account_hash == second.account_hash
    with pytest.raises(TypeError):
        first.raw_token_data["access_token"] = "changed"
    _write_auth(replacement, account_id="another-account", expires_at=2000007200)
    replacement.replace(record.auth_path)
    with pytest.raises(CodexOAuthCredentialError):
        inventory.read_codex_oauth_snapshot_sync(record)
    assert first.account_id == second.account_id == "acct-one"


@pytest.mark.asyncio
async def test_request_inventory_failure_is_off_loop_and_reused(monkeypatch) -> None:
    import threading

    main_thread = threading.get_ident()
    called_from = []

    def fail():
        called_from.append(threading.get_ident())
        raise CodexOAuthInventoryError("synthetic inventory failure")

    monkeypatch.setattr(codex_oauth, "load_codex_oauth_inventory", fail)
    request = _request()
    for _ in range(2):
        with pytest.raises(CodexOAuthInventoryError, match="synthetic inventory failure"):
            await codex_oauth._load_request_codex_oauth_inventory(request)
    assert len(called_from) == 1
    assert called_from[0] != main_thread


@pytest.mark.asyncio
@pytest.mark.parametrize("expiry", [None, 1000, 1060, 1061])
async def test_request_readiness_expiry_policy_and_snapshot_reuse(
    tmp_path: Path, monkeypatch, expiry
) -> None:
    import threading
    from litellm.secret_managers import codex_oauth_inventory as inventory

    account = _account(tmp_path, label="account1", account_id="acct-one",
                       priority=10, models=["*"])
    record = load_codex_oauth_inventory(_inventory_json([account])).records[0]
    token = {"access_token": "synthetic-access", "account_id": "acct-one"}
    if expiry is not None:
        token["expires_at"] = expiry
    record.auth_path.write_text(json.dumps({"tokens": token}))
    record.auth_path.chmod(0o600)
    monkeypatch.setattr(codex_oauth.time, "time", lambda: 1000)
    main_thread = threading.get_ident()
    called_from = []
    reader = inventory.read_codex_oauth_snapshot_sync

    def read(selected):
        called_from.append(threading.get_ident())
        return reader(selected)

    monkeypatch.setattr(inventory, "read_codex_oauth_snapshot_sync", read)
    request = _request()
    for _ in range(2):
        if expiry in (1000, 1060):
            with pytest.raises(HTTPException, match="expired or invalid"):
                await codex_oauth._load_codex_oauth_headers_for_record(request, record)
        else:
            result = await codex_oauth._load_codex_oauth_headers_for_record(request, record)
            assert result.headers["Authorization"] == "Bearer synthetic-access"
    assert len(called_from) == 1
    assert called_from[0] != main_thread


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "headers, expected_session",
    [
        ({"session-id": "stock-codex-session"}, "stock-codex-session"),
        (
            {"session_id": "legacy-session", "session-id": "stock-codex-session"},
            "legacy-session",
        ),
    ],
)
async def test_request_session_id_reaches_managed_oauth_headers(
    tmp_path: Path, headers: dict[str, str], expected_session: str
) -> None:
    account = _account(
        tmp_path, label="account1", account_id="acct-one", priority=10, models=["*"]
    )
    record = load_codex_oauth_inventory(_inventory_json([account])).records[0]
    _write_auth(
        record.auth_path, account_id="acct-one", expires_at=int(time.time()) + 600
    )

    async_auth = await codex_oauth._load_codex_oauth_headers_for_record(
        _request(headers), record
    )
    sync_auth = codex_oauth._load_codex_oauth_headers_for_record_sync(
        _request(headers), record
    )

    assert async_auth.headers["session_id"] == expected_session
    assert sync_auth.headers["session_id"] == expected_session


def test_concurrent_replacement_cannot_mix_account_and_token(
    tmp_path: Path, monkeypatch
) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from litellm.secret_managers import codex_oauth_inventory as inventory

    account = _account(tmp_path, label="account1", account_id="acct-one",
                       priority=10, models=["*"])
    record = load_codex_oauth_inventory(_inventory_json([account])).records[0]
    old_token = _write_auth(record.auth_path, account_id="acct-one", expires_at=2000000000)
    replacement = tmp_path / "next.json"
    new_token = _write_auth(replacement, account_id="acct-one", expires_at=2000003600)
    opened = Event()
    resume = Event()
    read_bytes = inventory._read_bounded_bytes

    def paused_read(descriptor, *, label):
        opened.set()
        assert resume.wait(5)
        return read_bytes(descriptor, label=label)

    monkeypatch.setattr(inventory, "_read_bounded_bytes", paused_read)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(inventory.read_codex_oauth_snapshot_sync, record)
        try:
            assert opened.wait(5)
            replacement.replace(record.auth_path)
        finally:
            resume.set()
        try:
            held = pending.result(timeout=5)
        except CodexOAuthCredentialError:
            held = None  # A changed descriptor may fail closed.
    current = inventory.read_codex_oauth_snapshot_sync(record)
    assert current.access_token == new_token
    assert current.account_id == "acct-one"
    if held is not None:
        assert held.access_token == old_token
        assert held.expires_at == 2000000000


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", [{"tokens": {}}, {"tokens": []}])
async def test_failed_credential_read_is_reused_within_request(
    tmp_path: Path, monkeypatch, payload
) -> None:
    from litellm.secret_managers import codex_oauth_inventory as inventory

    account = _account(tmp_path, label="account1", account_id="acct-one",
                       priority=10, models=["*"])
    record = load_codex_oauth_inventory(_inventory_json([account])).records[0]
    record.auth_path.write_text(json.dumps(payload))
    record.auth_path.chmod(0o600)
    reads = []
    reader = inventory.read_codex_oauth_snapshot_sync

    def read(selected):
        reads.append(selected.label)
        return reader(selected)

    monkeypatch.setattr(inventory, "read_codex_oauth_snapshot_sync", read)
    request = _request()
    for _ in range(2):
        with pytest.raises(HTTPException):
            await codex_oauth._load_codex_oauth_headers_for_record(request, record)
    assert reads == ["account1"]
    _write_auth(record.auth_path, account_id="acct-one", expires_at=2000000000)
    result = await codex_oauth._load_codex_oauth_headers_for_record(_request(), record)
    assert result.account_label == "account1"


def test_snapshot_cache_evicts_old_entries_without_mutating_held_facts(
    tmp_path: Path, monkeypatch
) -> None:
    from litellm.secret_managers import codex_oauth_inventory as inventory

    monkeypatch.setattr(inventory, "CODEX_OAUTH_SNAPSHOT_CACHE_MAX_ENTRIES", 2)
    accounts = [_account(tmp_path, label=f"account{i}", account_id=f"acct-{i}",
                         priority=i, models=["*"]) for i in range(3)]
    records = load_codex_oauth_inventory(_inventory_json(accounts)).records
    for i, record in enumerate(records):
        _write_auth(record.auth_path, account_id=f"acct-{i}", expires_at=2000000000)
    reads = []
    reader = inventory._read_bounded_bytes

    def read(descriptor, *, label):
        reads.append(label)
        return reader(descriptor, label=label)

    monkeypatch.setattr(inventory, "_read_bounded_bytes", read)
    held = inventory.read_codex_oauth_snapshot_sync(records[0])
    inventory.read_codex_oauth_snapshot_sync(records[0])
    for record in records[1:]:
        inventory.read_codex_oauth_snapshot_sync(record)
    reread = inventory.read_codex_oauth_snapshot_sync(records[0])
    assert reads == ["account0", "account1", "account2", "account0"]
    assert held.account_id == reread.account_id == "acct-0"
    assert held.access_token == reread.access_token
