"""NOUS-002: read-only Hermes Nous auth loader.

Never writes Hermes state. Never treats xAI/Copilot slots as Nous.
Tests use tmp fixtures only — they must not read ``~/.hermes/auth.json``.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from litellm.secret_managers import hermes_nous_auth

_PROVIDERS_TOKEN = "fixture-nous-providers-access-token"
_PROVIDERS_AGENT_KEY = "fixture-nous-providers-agent-key"
_POOL_TOKEN = "fixture-nous-pool-access-token"
_POOL_AGENT_KEY = "fixture-nous-pool-agent-key"
_XAI_TOKEN = "fixture-xai-oauth-access-token"
_COPILOT_TOKEN = "fixture-copilot-access-token"
_SECRET_FIXTURES = (
    _PROVIDERS_TOKEN,
    _PROVIDERS_AGENT_KEY,
    _POOL_TOKEN,
    _POOL_AGENT_KEY,
    _XAI_TOKEN,
    _COPILOT_TOKEN,
)
_AUTH_PATH_ENV_VARS = (
    "LITELLM_NOUS_OAUTH_AUTH_FILE",
    "LITELLM_HERMES_AUTH_FILE",
    "AAWM_HERMES_AUTH_FILE",
)


def _clear_auth_path_env(monkeypatch) -> None:
    for name in _AUTH_PATH_ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def _write_auth(path: Path, payload: dict[str, Any]) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _providers_slot() -> dict[str, Any]:
    return {
        "access_token": _PROVIDERS_TOKEN,
        "agent_key": _PROVIDERS_AGENT_KEY,
        "refresh_token": "fixture-nous-providers-refresh-token",
    }


def _pool_slot() -> dict[str, Any]:
    return {
        "access_token": _POOL_TOKEN,
        "agent_key": _POOL_AGENT_KEY,
        "refresh_token": "fixture-nous-pool-refresh-token",
    }


def _full_document() -> dict[str, Any]:
    return {
        "providers": {"nous": _providers_slot()},
        "credential_pool": {"nous": _pool_slot()},
        "xai-oauth": {"access_token": _XAI_TOKEN},
        "copilot": {"access_token": _COPILOT_TOKEN},
    }


def test_prefers_providers_nous_over_credential_pool(tmp_path, monkeypatch):
    auth_path = _write_auth(tmp_path / "auth.json", _full_document())
    _clear_auth_path_env(monkeypatch)
    monkeypatch.setenv("LITELLM_HERMES_AUTH_FILE", str(auth_path))

    token = hermes_nous_auth.load_nous_invoke_jwt()
    assert token == _PROVIDERS_TOKEN
    assert token != _POOL_TOKEN


def test_falls_back_to_credential_pool_nous_when_providers_missing(
    tmp_path, monkeypatch
):
    payload = {
        "providers": {},
        "credential_pool": {"nous": _pool_slot()},
        "xai-oauth": {"access_token": _XAI_TOKEN},
        "copilot": {"access_token": _COPILOT_TOKEN},
    }
    auth_path = _write_auth(tmp_path / "auth.json", payload)
    _clear_auth_path_env(monkeypatch)
    monkeypatch.setenv("LITELLM_HERMES_AUTH_FILE", str(auth_path))

    token = hermes_nous_auth.load_nous_invoke_jwt()
    assert token == _POOL_TOKEN


def test_fail_closed_when_neither_slot_usable(tmp_path, monkeypatch):
    payload = {
        "providers": {},
        "credential_pool": {},
        "xai-oauth": {"access_token": _XAI_TOKEN},
        "copilot": {"access_token": _COPILOT_TOKEN},
    }
    auth_path = _write_auth(tmp_path / "auth.json", payload)
    _clear_auth_path_env(monkeypatch)
    monkeypatch.setenv("LITELLM_HERMES_AUTH_FILE", str(auth_path))

    with pytest.raises(Exception):
        hermes_nous_auth.load_nous_invoke_jwt()


def test_does_not_read_xai_oauth_or_copilot_as_nous(tmp_path, monkeypatch):
    payload = {
        "providers": {"xai": {"access_token": _XAI_TOKEN}},
        "credential_pool": {"copilot": {"access_token": _COPILOT_TOKEN}},
        "xai-oauth": {"access_token": _XAI_TOKEN},
        "copilot": {"access_token": _COPILOT_TOKEN},
    }
    auth_path = _write_auth(tmp_path / "auth.json", payload)
    _clear_auth_path_env(monkeypatch)
    monkeypatch.setenv("LITELLM_HERMES_AUTH_FILE", str(auth_path))

    with pytest.raises(Exception) as exc_info:
        hermes_nous_auth.load_nous_invoke_jwt()
    message = str(exc_info.value)
    assert _XAI_TOKEN not in message
    assert _COPILOT_TOKEN not in message


def test_canonical_LITELLM_NOUS_OAUTH_AUTH_FILE_wins(tmp_path, monkeypatch):
    canonical_path = _write_auth(
        tmp_path / "canonical-auth.json",
        {"providers": {"nous": _providers_slot()}},
    )
    litellm_path = _write_auth(
        tmp_path / "litellm-auth.json",
        {"credential_pool": {"nous": _pool_slot()}},
    )
    aawm_path = _write_auth(
        tmp_path / "aawm-auth.json",
        {
            "providers": {
                "nous": {
                    "access_token": "fixture-aawm-nous-access-token",
                    "agent_key": "fixture-aawm-nous-agent-key",
                }
            }
        },
    )
    _clear_auth_path_env(monkeypatch)
    monkeypatch.setenv("LITELLM_NOUS_OAUTH_AUTH_FILE", str(canonical_path))
    monkeypatch.setenv("LITELLM_HERMES_AUTH_FILE", str(litellm_path))
    monkeypatch.setenv("AAWM_HERMES_AUTH_FILE", str(aawm_path))

    assert hermes_nous_auth.resolve_hermes_nous_auth_path() == str(canonical_path)
    assert hermes_nous_auth.load_nous_invoke_jwt() == _PROVIDERS_TOKEN


def test_compatibility_LITELLM_HERMES_AUTH_FILE_when_canonical_unset(
    tmp_path, monkeypatch
):
    litellm_path = _write_auth(
        tmp_path / "litellm-auth.json",
        {"providers": {"nous": _providers_slot()}},
    )
    aawm_path = _write_auth(
        tmp_path / "aawm-auth.json",
        {"credential_pool": {"nous": _pool_slot()}},
    )
    _clear_auth_path_env(monkeypatch)
    monkeypatch.setenv("LITELLM_HERMES_AUTH_FILE", str(litellm_path))
    monkeypatch.setenv("AAWM_HERMES_AUTH_FILE", str(aawm_path))

    assert hermes_nous_auth.resolve_hermes_nous_auth_path() == str(litellm_path)
    assert hermes_nous_auth.load_nous_invoke_jwt() == _PROVIDERS_TOKEN


def test_compatibility_AAWM_HERMES_AUTH_FILE_when_canonical_and_litellm_unset(
    tmp_path, monkeypatch
):
    aawm_path = _write_auth(
        tmp_path / "aawm-auth.json",
        {"credential_pool": {"nous": _pool_slot()}},
    )
    _clear_auth_path_env(monkeypatch)
    monkeypatch.setenv("AAWM_HERMES_AUTH_FILE", str(aawm_path))

    assert hermes_nous_auth.resolve_hermes_nous_auth_path() == str(aawm_path)
    assert hermes_nous_auth.load_nous_invoke_jwt() == _POOL_TOKEN


def test_blank_auth_path_env_vars_fall_through_to_next_nonempty(tmp_path, monkeypatch):
    auth_path = _write_auth(tmp_path / "auth.json", _full_document())
    _clear_auth_path_env(monkeypatch)
    monkeypatch.setenv("LITELLM_NOUS_OAUTH_AUTH_FILE", "  ")
    monkeypatch.setenv("LITELLM_HERMES_AUTH_FILE", "")
    monkeypatch.setenv("AAWM_HERMES_AUTH_FILE", str(auth_path))

    assert hermes_nous_auth.resolve_hermes_nous_auth_path() == str(auth_path)
    assert hermes_nous_auth.load_nous_invoke_jwt() == _PROVIDERS_TOKEN


def test_all_blank_auth_path_env_vars_expand_to_default(monkeypatch):
    _clear_auth_path_env(monkeypatch)
    monkeypatch.setenv("LITELLM_NOUS_OAUTH_AUTH_FILE", " ")
    monkeypatch.setenv("LITELLM_HERMES_AUTH_FILE", "")
    monkeypatch.setenv("AAWM_HERMES_AUTH_FILE", "\t")

    resolved = hermes_nous_auth.resolve_hermes_nous_auth_path()
    assert resolved == os.path.expanduser("~/.hermes/auth.json")


def test_default_expands_user_hermes_auth_json_without_opening(monkeypatch):
    _clear_auth_path_env(monkeypatch)

    resolved = hermes_nous_auth.resolve_hermes_nous_auth_path()
    assert resolved == os.path.expanduser("~/.hermes/auth.json")


def test_reader_never_calls_write_helpers(tmp_path, monkeypatch):
    auth_path = _write_auth(tmp_path / "auth.json", _full_document())
    _clear_auth_path_env(monkeypatch)
    monkeypatch.setenv("LITELLM_NOUS_OAUTH_AUTH_FILE", str(auth_path))

    def _fail_write(*_args: Any, **_kwargs: Any) -> None:
        pytest.fail("write_and_publish_private_text must not be called")

    monkeypatch.setattr(
        hermes_nous_auth,
        "write_and_publish_private_text",
        _fail_write,
        raising=False,
    )
    try:
        import litellm.proxy.auth.aawm_oauth_refresh as oauth_refresh

        monkeypatch.setattr(
            oauth_refresh,
            "write_and_publish_private_text",
            _fail_write,
            raising=False,
        )
    except Exception:
        pass

    token = hermes_nous_auth.load_nous_invoke_jwt()
    assert token == _PROVIDERS_TOKEN
    assert auth_path.read_text(encoding="utf-8") == json.dumps(_full_document())


def test_errors_are_sanitized(tmp_path, monkeypatch):
    payload = {
        "providers": {
            "nous": {
                "access_token": _PROVIDERS_TOKEN,
                "agent_key": _PROVIDERS_AGENT_KEY,
            }
        }
    }
    auth_path = _write_auth(tmp_path / "auth.json", payload)
    _clear_auth_path_env(monkeypatch)
    monkeypatch.setenv("LITELLM_HERMES_AUTH_FILE", str(auth_path))

    original_json_load = json.load

    def _explode(handle: Any) -> Any:
        _ = original_json_load(handle)
        raise RuntimeError(
            f"failed while holding access_token={_PROVIDERS_TOKEN} "
            f"agent_key={_PROVIDERS_AGENT_KEY}"
        )

    monkeypatch.setattr(hermes_nous_auth.json, "load", _explode)

    with pytest.raises(Exception) as exc_info:
        hermes_nous_auth.load_nous_invoke_jwt()
    message = str(exc_info.value)
    for secret in _SECRET_FIXTURES:
        assert secret not in message


def test_known_expired_access_token_is_rejected_locally(tmp_path, monkeypatch):
    now = datetime(2026, 6, 1, tzinfo=timezone.utc)
    payload = _full_document()
    payload["providers"]["nous"]["expires_at"] = (
        now - timedelta(hours=1)
    ).isoformat()
    payload["providers"]["nous"]["agent_key_expires_at"] = payload["providers"]["nous"][
        "expires_at"
    ]
    auth_path = _write_auth(tmp_path / "auth.json", payload)
    _clear_auth_path_env(monkeypatch)
    monkeypatch.setenv("LITELLM_HERMES_AUTH_FILE", str(auth_path))

    with pytest.raises(hermes_nous_auth.NousAccessTokenRejected) as exc_info:
        hermes_nous_auth.load_nous_invoke_selection(now=now)
    assert exc_info.value.attempted_provider_call is False
    assert exc_info.value.phase == "credential_expiry"
    assert exc_info.value.expiry_confidence == "known"
    assert _PROVIDERS_TOKEN not in str(exc_info.value)


def test_near_expiry_inside_skew_is_rejected_locally(tmp_path, monkeypatch):
    now = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)
    payload = _full_document()
    payload["providers"]["nous"]["expires_at"] = (
        now + timedelta(seconds=30)
    ).replace(tzinfo=timezone.utc).isoformat()
    auth_path = _write_auth(tmp_path / "auth.json", payload)
    _clear_auth_path_env(monkeypatch)
    monkeypatch.setenv("LITELLM_HERMES_AUTH_FILE", str(auth_path))

    with pytest.raises(hermes_nous_auth.NousAccessTokenRejected) as exc_info:
        hermes_nous_auth.load_nous_invoke_selection(now=now)
    assert exc_info.value.attempted_provider_call is False
    assert exc_info.value.phase == "credential_expiry"


def test_future_expiry_is_returned_for_transport(tmp_path, monkeypatch):
    payload = _full_document()
    payload["providers"]["nous"]["expires_at"] = "2099-01-01T00:00:00Z"
    auth_path = _write_auth(tmp_path / "auth.json", payload)
    _clear_auth_path_env(monkeypatch)
    monkeypatch.setenv("LITELLM_HERMES_AUTH_FILE", str(auth_path))

    selection = hermes_nous_auth.load_nous_invoke_selection()
    assert selection.token == _PROVIDERS_TOKEN
    assert selection.expiry_confidence == "known"
    assert selection.attempted_provider_call is False
    assert selection.collection == "providers.nous"


def test_missing_expiry_is_unknown_and_still_returned(tmp_path, monkeypatch):
    payload = _full_document()
    payload["providers"]["nous"].pop("expires_at", None)
    auth_path = _write_auth(tmp_path / "auth.json", payload)
    _clear_auth_path_env(monkeypatch)
    monkeypatch.setenv("LITELLM_HERMES_AUTH_FILE", str(auth_path))

    selection = hermes_nous_auth.load_nous_invoke_selection()
    assert selection.token == _PROVIDERS_TOKEN
    assert selection.expiry_confidence == "unknown"
    assert selection.attempted_provider_call is False


def test_multiple_accounts_do_not_silently_switch(tmp_path, monkeypatch):
    payload = {
        "providers": {
            "nous": {
                "access_token": "   ",
                "account_id": "account-a",
            }
        },
        "credential_pool": {
            "nous": [
                {
                    "access_token": "first-access",
                    "id": "cred-first",
                    "account_id": "account-a",
                    "expires_at": "2099-01-01T00:00:00Z",
                },
                {
                    "access_token": "second-access",
                    "refresh_token": "second-refresh",
                    "id": "cred-second",
                    "account_id": "account-b",
                    "expires_at": "2099-01-01T00:00:00Z",
                },
            ]
        },
    }
    auth_path = _write_auth(tmp_path / "auth.json", payload)
    _clear_auth_path_env(monkeypatch)
    monkeypatch.setenv("LITELLM_HERMES_AUTH_FILE", str(auth_path))

    with pytest.raises(hermes_nous_auth.NousAccessTokenRejected) as exc_info:
        hermes_nous_auth.load_nous_invoke_jwt()
    assert exc_info.value.phase == "credential_selection"
    assert exc_info.value.attempted_provider_call is False
    assert "second-refresh" not in str(exc_info.value)
    selected = hermes_nous_auth.load_nous_invoke_selection(credential_id="cred-second")
    assert selected.token == "second-access"
    assert selected.account_id == "account-b"
    assert selected.index == 1
    assert selected.collection == "credential_pool.nous"
