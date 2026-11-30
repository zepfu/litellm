"""Bounded no-follow snapshot reads for managed Kimi artifacts.

The reader is blocking only for a regular file of at most ``max_bytes``.
Symlinks, special files, and platforms without ``O_NOFOLLOW`` fail before any
read. Errors carry a stable reason code and never include file bytes.
"""

from __future__ import annotations

import errno
import json
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Patchable so tests can fail closed without mutating the process ``os`` module.
O_NOFOLLOW = getattr(os, "O_NOFOLLOW", None)

_READ_CHUNK_BYTES = 8192

REASON_SYMLINK = "symlink"
REASON_SPECIAL_FILE = "special_file"
REASON_OVERSIZE = "oversize"
REASON_RACE = "race"
REASON_MALFORMED_JSON = "malformed_json"
REASON_MODE = "mode"
REASON_OWNER = "owner"
REASON_NOFOLLOW_UNSUPPORTED = "nofollow_unsupported"
REASON_UNREADABLE = "unreadable"


class KimiArtifactReadError(OSError):
    """Bounded failure while snapshotting a managed Kimi artifact."""

    def __init__(self, reason: str, message: str) -> None:
        self.reason = reason
        super().__init__(message)


@dataclass(frozen=True)
class KimiArtifactSnapshot:
    """Parsed artifact plus the identity observed on the open descriptor."""

    payload: dict[str, Any]
    size: int
    mode: int
    uid: int
    gid: int
    inode: int
    device: int
    mtime_ns: int


def read_kimi_artifact_snapshot(
    path: Path,
    *,
    max_bytes: int = 65536,
    required_mode: int | None = 0o600,
    required_uid: int | None = None,
    required_gid: int | None = None,
) -> KimiArtifactSnapshot:
    """Read one regular-file JSON object without following a symlink.

    ``lstat`` refuses symlinks and non-regular files before ``open``. The
    descriptor is then ``fstat``-compared to that identity. A mismatch is a
    race and the parsed body is discarded. Reads stop at ``max_bytes + 1``.
    """

    if max_bytes < 0:
        raise KimiArtifactReadError(REASON_OVERSIZE, "Kimi artifact size limit is invalid.")

    nofollow = O_NOFOLLOW
    if nofollow is None:
        raise KimiArtifactReadError(
            REASON_NOFOLLOW_UNSUPPORTED,
            "Kimi artifact no-follow reads are unsupported on this platform.",
        )

    try:
        before = os.lstat(path)
    except OSError as exc:
        raise _unreadable(exc) from None

    _refuse_non_regular(before)
    _refuse_oversize(before.st_size, max_bytes)

    flags = os.O_RDONLY | int(nofollow)
    cloexec = getattr(os, "O_CLOEXEC", None)
    if cloexec is not None:
        flags |= cloexec
    nonblock = getattr(os, "O_NONBLOCK", None)
    if nonblock is not None:
        flags |= nonblock

    try:
        fd = os.open(path, flags)
    except OSError as exc:
        raise _open_error(exc) from None

    try:
        after, raw = _read_opened_snapshot(
            fd,
            before=before,
            max_bytes=max_bytes,
            constraints=(required_mode, required_uid, required_gid),
        )
    finally:
        try:
            os.close(fd)
        except OSError:
            pass

    payload = _parse_object(raw)
    return KimiArtifactSnapshot(
        payload=payload,
        size=int(after.st_size),
        mode=stat.S_IMODE(after.st_mode),
        uid=int(after.st_uid),
        gid=int(after.st_gid),
        inode=int(after.st_ino),
        device=int(after.st_dev),
        mtime_ns=int(after.st_mtime_ns),
    )


def _read_opened_snapshot(
    fd: int,
    *,
    before: os.stat_result,
    max_bytes: int,
    constraints: tuple[int | None, int | None, int | None],
) -> tuple[os.stat_result, bytes]:
    try:
        after = os.fstat(fd)
    except OSError as exc:
        raise _unreadable(exc) from None
    if not _same_identity(before, after):
        raise KimiArtifactReadError(
            REASON_RACE,
            "Kimi artifact changed between lstat and open.",
        )
    _refuse_non_regular(after)
    _refuse_oversize(after.st_size, max_bytes)
    required_mode, required_uid, required_gid = constraints
    _check_mode_and_owner(
        after,
        required_mode=required_mode,
        required_uid=required_uid,
        required_gid=required_gid,
    )
    raw = _read_bounded(fd, max_bytes)
    try:
        confirm = os.fstat(fd)
    except OSError as exc:
        raise _unreadable(exc) from None
    if not _same_identity(after, confirm):
        raise KimiArtifactReadError(
            REASON_RACE,
            "Kimi artifact changed while it was being read.",
        )
    return after, raw


def _refuse_oversize(size: int, max_bytes: int) -> None:
    if size > max_bytes:
        raise KimiArtifactReadError(REASON_OVERSIZE, "Kimi artifact exceeds the size limit.")


def _refuse_non_regular(file_stat: os.stat_result) -> None:
    if stat.S_ISLNK(file_stat.st_mode):
        raise KimiArtifactReadError(REASON_SYMLINK, "Kimi artifact path is a symlink.")
    if not stat.S_ISREG(file_stat.st_mode):
        raise KimiArtifactReadError(REASON_SPECIAL_FILE, "Kimi artifact path is not a regular file.")


def _same_identity(left: os.stat_result, right: os.stat_result) -> bool:
    return (
        left.st_ino == right.st_ino
        and left.st_dev == right.st_dev
        and left.st_size == right.st_size
        and left.st_mtime_ns == right.st_mtime_ns
    )


def _check_mode_and_owner(
    file_stat: os.stat_result,
    *,
    required_mode: int | None,
    required_uid: int | None,
    required_gid: int | None,
) -> None:
    if required_mode is not None and stat.S_IMODE(file_stat.st_mode) != required_mode:
        raise KimiArtifactReadError(REASON_MODE, "Kimi artifact mode does not match the required mode.")
    uid_mismatch = required_uid is not None and int(file_stat.st_uid) != int(required_uid)
    gid_mismatch = required_gid is not None and int(file_stat.st_gid) != int(required_gid)
    if uid_mismatch or gid_mismatch:
        raise KimiArtifactReadError(REASON_OWNER, "Kimi artifact owner does not match the required owner.")


def _read_bounded(fd: int, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total = 0
    limit = max_bytes + 1
    while total < limit:
        try:
            chunk = os.read(fd, min(_READ_CHUNK_BYTES, limit - total))
        except OSError as exc:
            raise _unreadable(exc) from None
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
    if total > max_bytes:
        raise KimiArtifactReadError(REASON_OVERSIZE, "Kimi artifact exceeds the size limit.")
    return b"".join(chunks)


def _parse_object(raw: bytes) -> dict[str, Any]:
    try:
        text = raw.decode("utf-8")
        parsed = json.loads(text)
    except (UnicodeError, json.JSONDecodeError):
        raise KimiArtifactReadError(
            REASON_MALFORMED_JSON,
            "Kimi artifact is not valid JSON.",
        ) from None
    if not isinstance(parsed, dict):
        raise KimiArtifactReadError(
            REASON_MALFORMED_JSON,
            "Kimi artifact must contain a JSON object.",
        )
    return parsed


def _open_error(exc: OSError) -> KimiArtifactReadError:
    if exc.errno in (errno.ELOOP, errno.EMLINK):
        return KimiArtifactReadError(REASON_SYMLINK, "Kimi artifact path is a symlink.")
    if exc.errno in (errno.ENXIO, errno.ENODEV, errno.ENOTDIR):
        return KimiArtifactReadError(REASON_SPECIAL_FILE, "Kimi artifact path is not a regular file.")
    return _unreadable(exc)


def _unreadable(exc: OSError) -> KimiArtifactReadError:
    if isinstance(exc, FileNotFoundError) or exc.errno == errno.ENOENT:
        return KimiArtifactReadError(REASON_UNREADABLE, "Kimi artifact file does not exist.")
    return KimiArtifactReadError(REASON_UNREADABLE, "Kimi artifact file is unreadable.")


