"""MS-051: bounded no-follow snapshot reads for managed Kimi artifacts."""

from __future__ import annotations

import json
import os
import socket
import stat
from pathlib import Path

import pytest

from litellm.llms.kimi_code.secure_read import (
    KimiArtifactReadError,
    read_kimi_artifact_snapshot,
)


def _write_private(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")
    os.chmod(path, 0o600)


def test_regular_private_file_parses(tmp_path: Path) -> None:
    path = tmp_path / "credential.json"
    _write_private(path, {"access_token": "present"})

    snapshot = read_kimi_artifact_snapshot(path)

    assert snapshot.payload == {"access_token": "present"}
    assert snapshot.size == path.stat().st_size
    assert snapshot.mode == 0o600  # noqa: PLR2004
    assert snapshot.uid == os.getuid()
    assert snapshot.gid == os.getgid()
    assert snapshot.inode == path.stat().st_ino
    assert snapshot.device == path.stat().st_dev
    assert not hasattr(snapshot, "body")


def test_symlink_refuses_without_returning_target(tmp_path: Path) -> None:
    target = tmp_path / "target.json"
    sentinel = "symlink-sentinel-secret"
    _write_private(target, {"secret": sentinel})
    link = tmp_path / "credential.json"
    link.symlink_to(target)

    with pytest.raises(KimiArtifactReadError) as caught:
        read_kimi_artifact_snapshot(link)

    assert caught.value.reason == "symlink"
    assert sentinel not in str(caught.value)


def test_fifo_is_refused_without_opening(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fifo = tmp_path / "credential.fifo"
    os.mkfifo(fifo, 0o600)
    opened: list[object] = []
    real_open = os.open

    def _tracking_open(*args: object, **kwargs: object) -> int:
        opened.append(args[0] if args else None)
        return real_open(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "open", _tracking_open)

    with pytest.raises(KimiArtifactReadError) as caught:
        read_kimi_artifact_snapshot(fifo)

    assert caught.value.reason == "special_file"
    assert opened == []
    assert stat.S_ISFIFO(os.lstat(fifo).st_mode)


def test_socket_is_refused_without_opening(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sock_path = tmp_path / "credential.sock"
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(sock_path))
    opened: list[object] = []
    real_open = os.open

    def _tracking_open(*args: object, **kwargs: object) -> int:
        opened.append(args[0] if args else None)
        return real_open(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "open", _tracking_open)
    try:
        with pytest.raises(KimiArtifactReadError) as caught:
            read_kimi_artifact_snapshot(sock_path)
    finally:
        server.close()

    assert caught.value.reason == "special_file"
    assert opened == []


def test_oversize_does_not_return_payload(tmp_path: Path) -> None:
    path = tmp_path / "credential.json"
    body = {"blob": "x" * 64}
    path.write_bytes(json.dumps(body).encode("utf-8"))
    os.chmod(path, 0o600)

    with pytest.raises(KimiArtifactReadError) as caught:
        read_kimi_artifact_snapshot(path, max_bytes=8)

    assert caught.value.reason == "oversize"
    assert "blob" not in str(caught.value)
    assert "xxxx" not in str(caught.value)


def test_fstat_inode_mismatch_is_race(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "credential.json"
    _write_private(path, {"ok": True})
    real_fstat = os.fstat

    def _different_inode(fd: int) -> os.stat_result:
        current = real_fstat(fd)
        return os.stat_result(
            (
                current.st_mode,
                current.st_ino + 1,
                current.st_dev,
                current.st_nlink,
                current.st_uid,
                current.st_gid,
                current.st_size,
                current.st_atime,
                current.st_mtime,
                current.st_ctime,
            ),
            {"st_mtime_ns": current.st_mtime_ns},
        )

    monkeypatch.setattr(os, "fstat", _different_inode)

    with pytest.raises(KimiArtifactReadError) as caught:
        read_kimi_artifact_snapshot(path)

    assert caught.value.reason == "race"
    assert "ok" not in str(caught.value)


def test_malformed_json(tmp_path: Path) -> None:
    path = tmp_path / "credential.json"
    path.write_text("{not-json", encoding="utf-8")
    os.chmod(path, 0o600)

    with pytest.raises(KimiArtifactReadError) as caught:
        read_kimi_artifact_snapshot(path)

    assert caught.value.reason == "malformed_json"
    assert "not-json" not in str(caught.value)


def test_non_object_json_is_malformed(tmp_path: Path) -> None:
    path = tmp_path / "credential.json"
    _write_private(path, ["not", "an", "object"])

    with pytest.raises(KimiArtifactReadError) as caught:
        read_kimi_artifact_snapshot(path)

    assert caught.value.reason == "malformed_json"


def test_mode_mismatch(tmp_path: Path) -> None:
    path = tmp_path / "credential.json"
    path.write_text("{}", encoding="utf-8")
    os.chmod(path, 0o644)

    with pytest.raises(KimiArtifactReadError) as caught:
        read_kimi_artifact_snapshot(path, required_mode=0o600)

    assert caught.value.reason == "mode"


def test_owner_mismatch_without_chown(tmp_path: Path) -> None:
    path = tmp_path / "credential.json"
    _write_private(path, {"ok": True})

    with pytest.raises(KimiArtifactReadError) as caught:
        read_kimi_artifact_snapshot(path, required_uid=os.getuid() + 1)

    assert caught.value.reason == "owner"
    assert path.stat().st_uid == os.getuid()


def test_missing_nofollow_fails_closed_without_reading(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sentinel = "nofollow-sentinel-secret"
    path = tmp_path / "credential.json"
    _write_private(path, {"secret": sentinel})
    monkeypatch.setattr(
        "litellm.llms.kimi_code.secure_read.O_NOFOLLOW",
        None,
    )

    with pytest.raises(KimiArtifactReadError) as caught:
        read_kimi_artifact_snapshot(path)

    assert caught.value.reason == "nofollow_unsupported"
    assert sentinel not in str(caught.value)
