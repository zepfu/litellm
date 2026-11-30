"""MS-045: one credential path for egress, refresh, and status polling."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from litellm.llms.kimi_code.chat.transformation import KimiCodeChatConfig
from litellm.llms.kimi_code.credential_path import (
    AAWM_KIMI_OAUTH_AUTH_FILE_ENV,
    DEFAULT_KIMI_CREDENTIAL_PATH,
    LITELLM_KIMI_OAUTH_AUTH_FILE_ENV,
    KimiCredentialPathConflict,
    resolve_kimi_credential_path,
)
from scripts import kimi_oauth_refresh
from scripts import run_provider_status_observations_loop as status_loop

_PATH_ENVS = (
    AAWM_KIMI_OAUTH_AUTH_FILE_ENV,
    LITELLM_KIMI_OAUTH_AUTH_FILE_ENV,
)
_SENTINEL = "SUPER_SECRET_TOKEN_MS045"


def _clear_path_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _PATH_ENVS:
        monkeypatch.delenv(name, raising=False)


def _expanded_default() -> str:
    return str(Path(DEFAULT_KIMI_CREDENTIAL_PATH).expanduser())


def _paths_from_call_sites() -> tuple[str, str, str]:
    egress = str(KimiCodeChatConfig._credential_path())
    refresh = kimi_oauth_refresh.resolve_kimi_oauth_auth_path(None)
    status_path, _source = status_loop._resolve_kimi_oauth_sidecar_auth_file(None)
    return egress, refresh, str(Path(status_path).expanduser())


def test_unset_env_uses_the_same_expanded_default(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear_path_env(monkeypatch)

    expected = _expanded_default()
    resolved = resolve_kimi_credential_path()
    egress, refresh, status_path = _paths_from_call_sites()

    assert resolved.path == expected
    assert resolved.source == "default"
    assert egress == refresh == status_path == expected


def test_only_aawm_env_selects_that_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _clear_path_env(monkeypatch)
    selected = tmp_path / "aawm-kimi.json"
    monkeypatch.setenv(AAWM_KIMI_OAUTH_AUTH_FILE_ENV, str(selected))

    resolved = resolve_kimi_credential_path()
    egress, refresh, status_path = _paths_from_call_sites()

    assert resolved.path == str(selected)
    assert resolved.source == AAWM_KIMI_OAUTH_AUTH_FILE_ENV
    assert egress == refresh == status_path == str(selected)


def test_only_legacy_env_selects_that_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    _clear_path_env(monkeypatch)
    selected = tmp_path / "legacy-kimi.json"
    monkeypatch.setenv(LITELLM_KIMI_OAUTH_AUTH_FILE_ENV, str(selected))

    resolved = resolve_kimi_credential_path()
    egress, refresh, status_path = _paths_from_call_sites()

    assert resolved.path == str(selected)
    assert resolved.source == LITELLM_KIMI_OAUTH_AUTH_FILE_ENV
    assert egress == refresh == status_path == str(selected)


def test_both_env_values_conflict_before_any_credential_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_path_env(monkeypatch)
    aawm_path = tmp_path / "aawm.json"
    legacy_path = tmp_path / "legacy.json"
    sentinel = tmp_path / "sentinel.json"
    sentinel.write_text(_SENTINEL, encoding="utf-8")
    monkeypatch.setenv(AAWM_KIMI_OAUTH_AUTH_FILE_ENV, str(aawm_path))
    monkeypatch.setenv(LITELLM_KIMI_OAUTH_AUTH_FILE_ENV, str(legacy_path))

    def _forbidden_open(*_args, **_kwargs):
        raise AssertionError("credential file was opened")

    monkeypatch.setattr(Path, "read_text", _forbidden_open)
    monkeypatch.setattr("builtins.open", _forbidden_open)

    with pytest.raises(KimiCredentialPathConflict):
        KimiCodeChatConfig._credential_path()
    with pytest.raises(KimiCredentialPathConflict):
        kimi_oauth_refresh.resolve_kimi_oauth_auth_path(None)
    with pytest.raises(KimiCredentialPathConflict):
        kimi_oauth_refresh.refresh_kimi_oauth_auth_file(None)


def test_both_env_values_that_expand_equally_succeed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_path_env(monkeypatch)
    selected = tmp_path / "shared.json"
    monkeypatch.setenv(AAWM_KIMI_OAUTH_AUTH_FILE_ENV, str(selected))
    monkeypatch.setenv(LITELLM_KIMI_OAUTH_AUTH_FILE_ENV, str(selected))

    resolved = resolve_kimi_credential_path()
    egress, refresh, status_path = _paths_from_call_sites()

    assert resolved.path == str(selected)
    assert resolved.source == AAWM_KIMI_OAUTH_AUTH_FILE_ENV
    assert egress == refresh == status_path == str(selected)


def test_env_change_is_visible_on_the_next_resolution(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_path_env(monkeypatch)
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    monkeypatch.setenv(AAWM_KIMI_OAUTH_AUTH_FILE_ENV, str(first))

    assert resolve_kimi_credential_path().path == str(first)

    monkeypatch.setenv(AAWM_KIMI_OAUTH_AUTH_FILE_ENV, str(second))

    assert resolve_kimi_credential_path().path == str(second)
    assert str(KimiCodeChatConfig._credential_path()) == str(second)


def test_resolver_logs_do_not_include_credential_bytes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _clear_path_env(monkeypatch)
    credential = tmp_path / "kimi-code.json"
    credential.write_text(_SENTINEL, encoding="utf-8")
    monkeypatch.setenv(AAWM_KIMI_OAUTH_AUTH_FILE_ENV, str(credential))
    credential_logger = logging.getLogger("litellm.llms.kimi_code.credential_path")

    with caplog.at_level(logging.DEBUG, logger=credential_logger.name):
        resolved = resolve_kimi_credential_path()

    assert resolved.path == str(credential)
    rendered = "\n".join(record.getMessage() for record in caplog.records)
    assert _SENTINEL not in rendered
    assert rendered


def test_explicit_path_matching_configured_env_is_accepted(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_path_env(monkeypatch)
    selected = tmp_path / "explicit-match.json"
    monkeypatch.setenv(AAWM_KIMI_OAUTH_AUTH_FILE_ENV, str(selected))

    resolved = resolve_kimi_credential_path(str(selected))

    assert resolved.path == str(selected)
    assert resolved.source == AAWM_KIMI_OAUTH_AUTH_FILE_ENV


def test_explicit_path_that_differs_from_env_conflicts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _clear_path_env(monkeypatch)
    configured = tmp_path / "configured.json"
    explicit = tmp_path / "other.json"
    monkeypatch.setenv(AAWM_KIMI_OAUTH_AUTH_FILE_ENV, str(configured))

    with pytest.raises(KimiCredentialPathConflict):
        status_loop._resolve_kimi_oauth_sidecar_auth_file(str(explicit))
    with pytest.raises(KimiCredentialPathConflict):
        kimi_oauth_refresh.resolve_kimi_oauth_auth_path(explicit)
