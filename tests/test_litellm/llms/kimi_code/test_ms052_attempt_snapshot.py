"""MS-052: one immutable credential-plus-contract snapshot per Kimi attempt."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from litellm.llms.kimi_code.attempt_snapshot import (
    KimiAttemptSnapshot,
    bind_kimi_attempt_snapshot,
    clear_kimi_attempt_snapshot,
)
from litellm.llms.kimi_code.chat.transformation import (
    KimiCodeAuthenticationError,
    KimiCodeChatConfig,
)
from litellm.llms.kimi_code.credential_path import LITELLM_KIMI_OAUTH_AUTH_FILE_ENV
from litellm.llms.kimi_code.secure_read import KimiArtifactSnapshot
from litellm.secret_managers.kimi_native_contract import KimiNativeContract

_NOW = 1_700_000_000.0
_EXPIRES = _NOW + 3_600.0
_NEAR = _NOW + 60.0


def _artifact(
    token: str,
    *,
    expires_at: float = _EXPIRES,
    generation: int = 1,
    digest_material: str = "d1",
) -> KimiArtifactSnapshot:
    payload = {"access_token": token, "expires_at": expires_at, "marker": digest_material}
    encoded = json.dumps(payload).encode("utf-8")
    return KimiArtifactSnapshot(
        payload=payload,
        size=len(encoded),
        mode=0o600,
        uid=0,
        gid=0,
        inode=generation,
        device=1,
        mtime_ns=generation * 1_000,
    )


def _contract(digest: str) -> KimiNativeContract:
    return KimiNativeContract(
        schema_version=1,
        client_name="kimi-code",
        client_version="0.29.1",
        base_url="https://api.kimi.com/coding/v1",
        user_agent="kimi-code-cli/0.29.1",
        issued_at=0.0,
        expires_at=0.0,
        digest=digest,
        x_msh_platform="linux",
        x_msh_version="0.29.1",
        x_msh_device_name="node",
        x_msh_device_model="managed",
        x_msh_os_version="linux",
        x_msh_device_id="device",
        source="descriptor",
    )


@pytest.fixture(autouse=True)
def _clean_attempt() -> None:
    clear_kimi_attempt_snapshot()
    yield
    clear_kimi_attempt_snapshot()


def test_one_snapshot_is_frozen_against_backing_mutation() -> None:
    payload_box = _artifact("token-a", generation=1)
    mutable = dict(payload_box.payload)

    def _read(_path: Path) -> KimiArtifactSnapshot:
        return KimiArtifactSnapshot(
            payload=mutable,
            size=payload_box.size,
            mode=payload_box.mode,
            uid=payload_box.uid,
            gid=payload_box.gid,
            inode=payload_box.inode,
            device=payload_box.device,
            mtime_ns=payload_box.mtime_ns,
        )

    snapshot = bind_kimi_attempt_snapshot(
        now=_NOW,
        read_credential=_read,
        resolve_contract_fn=lambda: _contract("sha256:d1"),
    )
    mutable["access_token"] = "token-b"
    mutable["expires_at"] = 0

    assert isinstance(snapshot, KimiAttemptSnapshot)
    assert snapshot.access_token == "token-a"
    assert snapshot.headers["Authorization"] == "Bearer token-a"
    assert snapshot.endpoint_url.endswith("/chat/completions")
    assert snapshot.contract_generation == "sha256:d1"
    assert snapshot.expires_at_unix == _EXPIRES
    with pytest.raises(TypeError):
        snapshot.headers["Authorization"] = "Bearer token-b"  # type: ignore[index]


def test_second_bind_after_replacement_sees_the_new_generation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generations = iter(
        (
            _artifact("token-a", generation=1),
            _artifact("token-b", generation=2),
        )
    )
    calls = {"count": 0}

    def _read(_path: Path) -> KimiArtifactSnapshot:
        calls["count"] += 1
        return next(generations)

    first = bind_kimi_attempt_snapshot(
        now=_NOW,
        read_credential=_read,
        resolve_contract_fn=lambda: _contract("sha256:d1"),
    )
    held_token = first.access_token
    held_generation = first.credential_generation
    second = bind_kimi_attempt_snapshot(
        now=_NOW,
        read_credential=_read,
        resolve_contract_fn=lambda: _contract("sha256:d2"),
    )

    assert held_token == "token-a"
    assert first.access_token == "token-a"
    assert first.contract_generation == "sha256:d1"
    assert second.access_token == "token-b"
    assert second.contract_generation == "sha256:d2"
    assert second.credential_generation != held_generation
    assert calls["count"] == 2

    path = tmp_path / "kimi-code.json"
    path.write_text(
        json.dumps({"access_token": "file-a", "expires_at": _EXPIRES}),
        encoding="utf-8",
    )
    os.chmod(path, 0o600)
    monkeypatch.setenv(LITELLM_KIMI_OAUTH_AUTH_FILE_ENV, str(path))
    monkeypatch.delenv("AAWM_KIMI_OAUTH_AUTH_FILE", raising=False)
    file_first = bind_kimi_attempt_snapshot(now=_NOW, resolve_contract_fn=lambda: None)
    path.write_text(
        json.dumps({"access_token": "file-b", "expires_at": _EXPIRES}),
        encoding="utf-8",
    )
    os.chmod(path, 0o600)
    file_second = bind_kimi_attempt_snapshot(now=_NOW, resolve_contract_fn=lambda: None)

    assert file_first.access_token == "file-a"
    assert file_second.access_token == "file-b"
    assert file_first.credential_generation != file_second.credential_generation
    assert file_first.contract_generation == "builtin"


def test_url_and_headers_share_one_read_and_a_second_attempt_reads_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = {"count": 0}
    tokens = iter(("token-a", "token-b"))

    def _read(_path: Path) -> KimiArtifactSnapshot:
        calls["count"] += 1
        return _artifact(next(tokens), generation=calls["count"])

    monkeypatch.setattr(
        "litellm.llms.kimi_code.attempt_snapshot.read_kimi_artifact_snapshot",
        _read,
    )
    config = KimiCodeChatConfig()
    snapshot = config.bind_attempt(now=_NOW)
    url = config.get_complete_url(
        api_base=None,
        api_key=None,
        model="k3",
        optional_params={},
        litellm_params={},
    )
    headers = config._managed_headers(include_authorization=True)

    assert calls["count"] == 1
    assert url == snapshot.endpoint_url
    assert headers["Authorization"] == snapshot.headers["Authorization"] == "Bearer token-a"

    clear_kimi_attempt_snapshot()
    second = config.bind_attempt(now=_NOW)
    assert calls["count"] == 2
    assert second.access_token == "token-b"
    assert second.headers["Authorization"] == "Bearer token-b"


def test_near_expiry_raises_before_headers_are_built(monkeypatch: pytest.MonkeyPatch) -> None:
    def _read(_path: Path) -> KimiArtifactSnapshot:
        return _artifact("token-near", expires_at=_NEAR, generation=1)

    def _headers(*_args: Any, **_kwargs: Any) -> dict[str, str]:
        raise AssertionError("headers must not be built for a near-expiry credential")

    monkeypatch.setattr(
        "litellm.llms.kimi_code.attempt_snapshot.build_outbound_headers",
        _headers,
    )

    with pytest.raises(KimiCodeAuthenticationError, match="expired"):
        bind_kimi_attempt_snapshot(
            now=_NOW,
            read_credential=_read,
            resolve_contract_fn=lambda: _contract("sha256:d1"),
        )


def test_token_is_not_reused_after_validity(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"count": 0}

    def _read(_path: Path) -> KimiArtifactSnapshot:
        calls["count"] += 1
        if calls["count"] == 1:
            return _artifact("token-a", expires_at=_NOW + 120, generation=1)
        return _artifact("token-b", expires_at=_NOW + 120, generation=2)

    monkeypatch.setattr(
        "litellm.llms.kimi_code.attempt_snapshot.read_kimi_artifact_snapshot",
        _read,
    )
    config = KimiCodeChatConfig()
    first = config.bind_attempt(now=_NOW)
    assert first.access_token == "token-a"
    clear_kimi_attempt_snapshot()

    with pytest.raises(KimiCodeAuthenticationError):
        config.bind_attempt(now=first.expires_at_unix)

    assert calls["count"] == 2
    assert not hasattr(KimiCodeChatConfig, "access_token")
    refreshed = config.bind_attempt(now=_NOW)
    assert refreshed.access_token == "token-b"
    assert refreshed is not first
