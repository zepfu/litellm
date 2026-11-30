"""NOUS-012: local credential files are preflight failures, not provider 429s."""

from __future__ import annotations

import builtins
import json
import os
from pathlib import Path

import pytest

from litellm.secret_managers import hermes_nous_auth

_SECRET = "fixture-nous-preflight-secret-token"
_AUTH_ENV = (
    "AAWM_NOUS_OAUTH_AUTH_FILE",
    "LITELLM_NOUS_OAUTH_AUTH_FILE",
    "LITELLM_HERMES_AUTH_FILE",
    "AAWM_HERMES_AUTH_FILE",
)


def _clear_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _AUTH_ENV:
        monkeypatch.delenv(name, raising=False)


def _assert_preflight(error: hermes_nous_auth.NousCredentialPreflightError, phase: str, path: Path) -> None:
    assert error.phase == phase
    assert error.failure_phase == phase
    assert error.status_code == 400
    assert error.status_code != 429
    assert error.attempted_provider_call is False
    assert error.provider_cooldown is False
    assert error.provider_attempt_charge is False
    message = str(error)
    assert _SECRET not in message
    assert str(path) not in message
    assert path.name not in message


def test_missing_malformed_and_tokenless_files_do_not_attempt_provider(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    missing = tmp_path / "missing-auth.json"
    malformed = tmp_path / "malformed-auth.json"
    malformed.write_text("{", encoding="utf-8")
    tokenless = tmp_path / "tokenless-auth.json"
    tokenless.write_text(
        json.dumps({"providers": {"nous": {}}, "credential_pool": {"nous": []}}),
        encoding="utf-8",
    )
    cases = (
        (missing, "credential_file_missing"),
        (malformed, "credential_file_malformed"),
        (tokenless, "credential_file_tokenless"),
    )
    for path, phase in cases:
        _clear_env(monkeypatch)
        monkeypatch.setenv("LITELLM_HERMES_AUTH_FILE", str(path))
        with pytest.raises(hermes_nous_auth.NousCredentialPreflightError) as exc_info:
            hermes_nous_auth.load_nous_invoke_jwt()
        _assert_preflight(exc_info.value, phase, path)


def test_unreadable_file_is_preflight_without_file_contents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "unreadable-auth.json"
    path.write_text(
        json.dumps({"providers": {"nous": {"access_token": _SECRET}}}),
        encoding="utf-8",
    )
    path.chmod(0)
    _clear_env(monkeypatch)
    monkeypatch.setenv("LITELLM_HERMES_AUTH_FILE", str(path))
    original_open = builtins.open

    def _open_unreadable(file, *args, **kwargs):
        if os.path.abspath(file) == str(path):
            raise PermissionError(13, "Permission denied")
        return original_open(file, *args, **kwargs)

    try:
        if os.geteuid() == 0 or os.access(path, os.R_OK):
            monkeypatch.setattr(builtins, "open", _open_unreadable)
        with pytest.raises(hermes_nous_auth.NousCredentialPreflightError) as exc_info:
            hermes_nous_auth.load_nous_invoke_jwt()
    finally:
        path.chmod(0o600)
    _assert_preflight(exc_info.value, "credential_file_unreadable", path)


def test_usable_token_still_loads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "usable-auth.json"
    path.write_text(
        json.dumps({"providers": {"nous": {"access_token": _SECRET}}}),
        encoding="utf-8",
    )
    _clear_env(monkeypatch)
    monkeypatch.setenv("LITELLM_HERMES_AUTH_FILE", str(path))
    assert hermes_nous_auth.load_nous_invoke_jwt() == _SECRET
