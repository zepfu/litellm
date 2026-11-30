"""MS-046: one expiry normalizer and safety window for Kimi credentials."""

from __future__ import annotations

import base64
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from litellm.llms.kimi_code.chat.transformation import (
    KimiCodeAuthenticationError,
    KimiCodeChatConfig,
)
from litellm.llms.kimi_code.credential_expiry import (
    SAFETY_WINDOW_SECONDS,
    expiry_unix_from_credential,
    jwt_scheduling_claims,
    kimi_credential_send_decision,
    kimi_expiry_action,
    normalize_kimi_expiry_unix,
)
from litellm.llms.kimi_code.credential_path import LITELLM_KIMI_OAUTH_AUTH_FILE_ENV
from scripts import kimi_oauth_refresh
from scripts import run_provider_status_observations_loop as status_loop

_NOW = 1_700_000_000.0
_INSTANT = 1_700_003_600.0
_IDENTITY = "user-secret-id"
_WINDOW = SAFETY_WINDOW_SECONDS


def _jwt(payload: dict[str, Any]) -> str:
    encoded = base64.urlsafe_b64encode(json.dumps(payload).encode("utf-8"))
    return f"header.{encoded.rstrip(b'=').decode('ascii')}.signature"


def _credential(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "access_token": "opaque-access-token",
        "refresh_token": "opaque-refresh-token",
        "expires_at": _INSTANT,
        "expires_in": 3600,
        "issued_at": _INSTANT - 3600,
        "scope": "kimi-code",
        "token_type": "Bearer",
    }
    payload.update(overrides)
    return payload


def _write_credential(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    os.chmod(path, 0o600)


def _consumer_actions(
    credential: dict[str, Any],
    now: float,
    window: float,
    *,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> dict[str, str]:
    """Ask eligibility, refresh, status, and send through the shared window."""

    shared = kimi_expiry_action(credential, now, window)

    eligibility_path = tmp_path / "eligibility" / "kimi-code.json"
    _write_credential(eligibility_path, credential)
    eligibility = kimi_oauth_refresh.inspect_kimi_oauth_refresh_eligibility(
        eligibility_path,
        now=lambda: now,
        window_seconds=window,
    )
    eligibility_action = "missing"
    if eligibility.get("error_class") == "CredentialExpiryUnavailable":
        eligibility_action = "missing"
    elif eligibility.get("eligible") is True:
        eligibility_action = "refresh"
    elif eligibility.get("usable") is True:
        eligibility_action = "send"

    refresh_needs = kimi_oauth_refresh._credential_needs_refresh(
        credential,
        now=lambda: now,
        window_seconds=window,
    )
    refresh_action = "refresh" if refresh_needs else "send"
    if expiry_unix_from_credential(credential) is None:
        refresh_action = "missing"

    status_path = tmp_path / "status" / "kimi-code.json"
    _write_credential(status_path, credential)

    status = status_loop.kimi_oauth_refresh.inspect_kimi_oauth_credential_health(
        status_path,
        now=lambda: now,
        window_seconds=window,
    )
    health = status.get("health_status")
    if health == "degraded":
        status_action = "missing"
    elif health == "expired":
        status_action = "refresh"
    elif health == "fresh":
        status_action = "send"
    else:
        status_action = "missing"

    send_path = tmp_path / "send" / "kimi-code.json"
    _write_credential(send_path, credential)
    monkeypatch.setenv(LITELLM_KIMI_OAUTH_AUTH_FILE_ENV, str(send_path))
    monkeypatch.delenv("AAWM_KIMI_OAUTH_AUTH_FILE", raising=False)
    try:
        KimiCodeChatConfig._get_access_token(now=now, window_seconds=window)
    except KimiCodeAuthenticationError:
        send_action = "missing" if shared == "missing" else "refresh"
    else:
        send_action = "send"

    return {
        "shared": shared,
        "eligibility": eligibility_action,
        "refresh": refresh_action,
        "status": status_action,
        "send": send_action,
    }


def test_dialects_normalize_to_the_same_unix_instant() -> None:
    iso_z = datetime.fromtimestamp(_INSTANT, tz=timezone.utc).isoformat().replace("+00:00", "Z")
    values = (
        _INSTANT,
        int(_INSTANT),
        _INSTANT * 1000,
        str(int(_INSTANT)),
        str(int(_INSTANT * 1000)),
        iso_z,
    )

    normalized = [normalize_kimi_expiry_unix(value) for value in values]

    assert normalized == [_INSTANT] * len(values)
    assert KimiCodeChatConfig._parse_expiry(iso_z) == _INSTANT
    assert kimi_oauth_refresh._timestamp_seconds(str(int(_INSTANT * 1000))) == _INSTANT


@pytest.mark.parametrize("value", ["nope", "", True, object()])
def test_malformed_expiry_is_missing_and_does_not_send(
    value: Any,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    assert normalize_kimi_expiry_unix(value) is None
    credential = _credential(expires_at=value, access_token="opaque-access-token")
    credential.pop("issued_at", None)
    credential.pop("expires_in", None)

    assert expiry_unix_from_credential(credential) is None
    assert kimi_credential_send_decision(credential, now=_NOW, window_seconds=_WINDOW) == "missing"
    assert kimi_expiry_action(credential, _NOW, _WINDOW) == "missing"
    if not isinstance(value, (str, bool)):
        credential = _credential(expires_at={"unexpected": True}, access_token="opaque-access-token")
        credential.pop("issued_at", None)
        credential.pop("expires_in", None)
        assert expiry_unix_from_credential(credential) is None
    actions = _consumer_actions(
        credential,
        _NOW,
        _WINDOW,
        monkeypatch=monkeypatch,
        tmp_path=tmp_path,
    )
    assert actions == {
        "shared": "missing",
        "eligibility": "missing",
        "refresh": "missing",
        "status": "missing",
        "send": "missing",
    }


def test_exact_boundary_agrees_when_every_consumer_uses_the_same_window(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    at_window = _credential(expires_at=_NOW + _WINDOW)
    just_outside = _credential(expires_at=_NOW + _WINDOW + 0.001)

    assert kimi_credential_send_decision(at_window, now=_NOW, window_seconds=_WINDOW) == "refresh"
    assert (
        kimi_credential_send_decision(just_outside, now=_NOW, window_seconds=_WINDOW) == "send"
    )

    at_actions = _consumer_actions(
        at_window,
        _NOW,
        _WINDOW,
        monkeypatch=monkeypatch,
        tmp_path=tmp_path / "boundary",
    )
    outside_actions = _consumer_actions(
        just_outside,
        _NOW,
        _WINDOW,
        monkeypatch=monkeypatch,
        tmp_path=tmp_path / "outside",
    )

    assert at_actions == {
        "shared": "refresh",
        "eligibility": "refresh",
        "refresh": "refresh",
        "status": "refresh",
        "send": "refresh",
    }
    assert outside_actions == {
        "shared": "send",
        "eligibility": "send",
        "refresh": "send",
        "status": "send",
        "send": "send",
    }


def test_consumers_call_the_shared_expiry_action(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[float] = []
    original = kimi_expiry_action

    def _spy(credential: Any, now: float, window_seconds: float = _WINDOW, *, expiry: Any = None) -> str:
        calls.append(window_seconds)
        return original(credential, now, window_seconds, expiry=expiry)

    monkeypatch.setattr(kimi_oauth_refresh, "kimi_expiry_action", _spy)
    monkeypatch.setattr(
        "litellm.llms.kimi_code.chat.transformation.kimi_expiry_action",
        _spy,
    )
    credential = _credential(expires_at=_NOW + 120)
    actions = _consumer_actions(
        credential,
        _NOW,
        _WINDOW,
        monkeypatch=monkeypatch,
        tmp_path=tmp_path,
    )

    assert actions["shared"] == "send"
    assert len(calls) >= 4


def test_jwt_exp_schedules_without_copying_identity_claims() -> None:
    token = _jwt({"iat": _NOW, "exp": _NOW + 3600, "sub": _IDENTITY})
    credential = {
        "access_token": token,
        "refresh_token": "opaque-refresh-token",
    }

    claims = jwt_scheduling_claims(token)

    assert claims == (_NOW, _NOW + 3600)
    assert isinstance(claims, tuple)
    assert _IDENTITY not in claims
    assert expiry_unix_from_credential(credential) == _NOW + 3600
    assert kimi_credential_send_decision(credential, now=_NOW, window_seconds=_WINDOW) == "send"
    assert "sub" not in credential
    assert credential.get("account") is None
    assert credential["access_token"] == token
    scheduled = {
        "iat": claims[0],
        "exp": claims[1],
    }
    assert _IDENTITY not in scheduled.values()
    assert kimi_oauth_refresh._jwt_time_claims(token) == claims


def test_issued_at_plus_expires_in_when_expires_at_and_jwt_are_absent() -> None:
    credential = {
        "access_token": "opaque-not-a-jwt",
        "issued_at": _NOW,
        "expires_in": 3600,
    }

    assert expiry_unix_from_credential(credential) == _NOW + 3600
    assert kimi_credential_send_decision(credential, now=_NOW, window_seconds=_WINDOW) == "send"
    assert (
        kimi_credential_send_decision(
            credential,
            now=_NOW + 3600 - _WINDOW,
            window_seconds=_WINDOW,
        )
        == "refresh"
    )


def test_non_finite_and_naive_iso_follow_the_shared_normalizer() -> None:
    assert normalize_kimi_expiry_unix(float("nan")) is None
    assert normalize_kimi_expiry_unix(float("inf")) is None
    assert normalize_kimi_expiry_unix(None) is None
    naive = normalize_kimi_expiry_unix("1970-01-01T00:00:00")
    assert naive == 0
    assert KimiCodeChatConfig._parse_expiry("1970-01-01T01:00:00+01:00") == 0
