#!/usr/bin/env python3
"""Refresh the shared Kimi Code OAuth credential in place."""

from __future__ import annotations

import argparse
import json
import math
import os
import stat
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Tuple
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request

from litellm.llms.kimi_code.credential_expiry import (
    SAFETY_WINDOW_SECONDS,
    expiry_unix_from_credential,
    jwt_scheduling_claims,
    kimi_expiry_action,
    normalize_kimi_expiry_unix,
)
from litellm.llms.kimi_code.credential_path import (
    DEFAULT_KIMI_CREDENTIAL_PATH,
    resolve_kimi_credential_path,
)
from litellm.secret_managers.credential_error_sanitizer import (
    DEFAULT_SECRET_FIELD_NAMES,
    sanitize_credential_error_message,
)
from litellm.secret_managers.credential_file_metadata import (
    resolve_credential_file_metadata,
    snapshot_credential_file_metadata,
)
from litellm.secret_managers.credential_file_write import (
    write_and_publish_private_text,
)

# Keep these portable. Kimi Code itself owns this credential and lock layout.
DEFAULT_KIMI_OAUTH_AUTH_FILE = DEFAULT_KIMI_CREDENTIAL_PATH
DEFAULT_KIMI_OAUTH_LOCK_FILE = "~/.kimi-code/oauth/kimi-code"
DEFAULT_KIMI_OAUTH_HOST = "https://auth.kimi.com"
DEFAULT_KIMI_OAUTH_TOKEN_ENDPOINT = f"{DEFAULT_KIMI_OAUTH_HOST}/api/oauth/token"
DEFAULT_KIMI_OAUTH_CLIENT_ID = "17e5f671-d194-4dfb-9706-5516cb48c098"
DEFAULT_KIMI_OAUTH_SCOPE = "kimi-code"
DEFAULT_KIMI_OAUTH_REFRESH_MIN_SECONDS = 300
DEFAULT_KIMI_OAUTH_REFRESH_THRESHOLD_RATIO = 0.5
DEFAULT_KIMI_OAUTH_MAX_REFRESH_ATTEMPTS = 3
DEFAULT_KIMI_OAUTH_HTTP_TIMEOUT_SECONDS = 30.0
DEFAULT_KIMI_OAUTH_AUTH_FILE_MODE = 0o600
DEFAULT_KIMI_OAUTH_ERROR_MESSAGE_LIMIT = 500
DEFAULT_KIMI_OAUTH_HTTP_ERROR_BODY_LIMIT = 8192
_HTTP_ERROR_SANITIZED_FIELDS = ("error", "error_description", "message")

# One bounded wait so a peer can publish a replacement before revocation.
_REVOCATION_GENERATION_REREAD_BACKOFF_SECONDS = 0.1

# Tombstone only this explicit refresh-token revocation. Bare 401/403,
# invalid_client, and policy denials leave the stored grant unchanged.
_EXPLICIT_REFRESH_REVOCATION_ERROR_CODES = frozenset({"invalid_grant"})
_POLICY_AUTHENTICATION_ERROR_CODES = frozenset(
    {
        "access_denied",
        "consent_required",
        "insufficient_scope",
        "invalid_scope",
        "policy_denied",
        "unauthorized_client",
    }
)

# Kimi Code 0.27.0 uses proper-lockfile with these retry/staleness settings.
DEFAULT_KIMI_OAUTH_LOCK_RETRIES = 120
DEFAULT_KIMI_OAUTH_LOCK_RETRY_FACTOR = 1.0
DEFAULT_KIMI_OAUTH_LOCK_RETRY_MIN_SECONDS = 0.5
DEFAULT_KIMI_OAUTH_LOCK_RETRY_MAX_SECONDS = 1.0
DEFAULT_KIMI_OAUTH_LOCK_STALE_SECONDS = 5.0
DEFAULT_KIMI_OAUTH_LOCK_HEARTBEAT_SECONDS = 2.5

_SECRET_FIELD_NAMES = DEFAULT_SECRET_FIELD_NAMES


class KimiOAuthError(RuntimeError):
    """Base error for a local Kimi OAuth operation."""


class KimiOAuthTransportError(KimiOAuthError):
    """A timeout, DNS, or other transport failure."""


class KimiOAuthRetryableError(KimiOAuthError):
    """A transport-equivalent HTTP response eligible for bounded retry."""


class KimiOAuthAuthorizationError(KimiOAuthError):
    """Explicit refresh-token revocation, such as ``invalid_grant``."""


class KimiOAuthDegradedAuthenticationError(KimiOAuthError):
    """Authentication failed without revoking the stored refresh token."""


class KimiOAuthLockError(KimiOAuthError):
    """Kimi Code's native credential lock could not be prepared or acquired."""


class KimiOAuthLockOwnershipError(KimiOAuthLockError):
    """The lock directory changed ownership while this process held it."""


@dataclass(frozen=True)
class KimiOAuthSummary:
    attempted: bool
    refreshed: bool
    skipped: bool
    auth_file: str
    scope: str
    expires_at: Optional[str] = None
    auth_degraded: bool = False
    refresh_threshold_seconds: Optional[float] = None
    refresh_threshold_source: Optional[str] = None
    refresh_threshold_degraded: bool = False
    error_class: Optional[str] = None
    error_message: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "attempted": self.attempted,
            "refreshed": self.refreshed,
            "skipped": self.skipped,
            "auth_file": self.auth_file,
            "scope": self.scope,
            "expires_at": self.expires_at,
            "auth_degraded": self.auth_degraded,
            "refresh_threshold_seconds": self.refresh_threshold_seconds,
            "refresh_threshold_source": self.refresh_threshold_source,
            "refresh_threshold_degraded": self.refresh_threshold_degraded,
            "error_class": self.error_class,
            "error_message": self.error_message,
        }


def resolve_kimi_oauth_auth_path(
    explicit_auth_file: str | Path | None = None,
) -> str:
    """Return the shared expanded Kimi credential path before any file I/O.

    The default portable string is treated as unset so environment and the
    published default stay authoritative. A caller path that differs from
    that resolution raises before refresh reads or writes the credential.
    """

    explicit = explicit_auth_file
    if explicit is not None:
        explicit_text = os.fspath(explicit).strip()
        if not explicit_text or explicit_text == DEFAULT_KIMI_OAUTH_AUTH_FILE:
            explicit = None
    return resolve_kimi_credential_path(explicit).path


def inspect_kimi_oauth_credential_health(
    auth_file: str | Path,
    *,
    now: Optional[Callable[[], float]] = None,
    window_seconds: float = SAFETY_WINDOW_SECONDS,
) -> Dict[str, Any]:
    """Read and classify Kimi OAuth state without touching its native lock."""
    resolved_auth_file = Path(auth_file).expanduser()
    try:
        credential = _read_credential_payload(resolved_auth_file)
        scope = _credential_scope(credential, DEFAULT_KIMI_OAUTH_SCOPE)
        access_token = credential.get("access_token")
        if not isinstance(access_token, str) or not access_token.strip():
            raise KimiOAuthError("Kimi OAuth credential is missing access_token.")
        expires_at = _credential_expires_at(credential)
        observed_at = time.time() if now is None else now()
        decision = kimi_expiry_action(
            credential,
            observed_at,
            window_seconds,
            expiry=expires_at,
        )
        if decision == "missing":
            return _kimi_health_summary(
                resolved_auth_file,
                scope,
                "degraded",
                error_class="CredentialExpiryUnavailable",
                error_message="Kimi OAuth credential expires_at is missing or invalid.",
            )
        if decision == "refresh":
            return _kimi_health_summary(
                resolved_auth_file,
                scope,
                "expired",
                expires_at,
                error_class="CredentialExpiredError",
                error_message="Kimi OAuth credential is expired.",
            )
        return _kimi_health_summary(resolved_auth_file, scope, "fresh", expires_at)
    except Exception as exc:
        return _kimi_health_summary(
            resolved_auth_file,
            DEFAULT_KIMI_OAUTH_SCOPE,
            "malformed",
            error_class=exc.__class__.__name__,
            error_message=_redacted_error_message(exc),
        )


def _kimi_health_summary(
    auth_file: Path,
    scope: str,
    health_status: str,
    expires_at: Optional[float] = None,
    error_class: Optional[str] = None,
    error_message: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "attempted": True,
        "refreshed": False,
        "skipped": False,
        "auth_file": str(auth_file),
        "scope": scope,
        "health_status": health_status,
        "expires_at": _format_expires_at(expires_at),
        "auth_degraded": health_status != "fresh",
        "error_class": error_class,
        "error_message": error_message,
    }


class _KimiCodeLock:
    """Directory lock interoperable with Kimi Code's proper-lockfile layout."""

    def __init__(
        self,
        sentinel_path: Path,
        *,
        retries: int = DEFAULT_KIMI_OAUTH_LOCK_RETRIES,
        factor: float = DEFAULT_KIMI_OAUTH_LOCK_RETRY_FACTOR,
        min_delay_seconds: float = DEFAULT_KIMI_OAUTH_LOCK_RETRY_MIN_SECONDS,
        max_delay_seconds: float = DEFAULT_KIMI_OAUTH_LOCK_RETRY_MAX_SECONDS,
        stale_seconds: float = DEFAULT_KIMI_OAUTH_LOCK_STALE_SECONDS,
        heartbeat_seconds: float = DEFAULT_KIMI_OAUTH_LOCK_HEARTBEAT_SECONDS,
        retry_sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], float] = time.time,
    ) -> None:
        self.sentinel_path = sentinel_path
        self.lock_path = Path(f"{sentinel_path}.lock")
        self.retries = max(0, int(retries))
        self.factor = float(factor)
        self.min_delay_seconds = float(min_delay_seconds)
        self.max_delay_seconds = float(max_delay_seconds)
        self.stale_seconds = float(stale_seconds)
        self.heartbeat_seconds = float(heartbeat_seconds)
        self.retry_sleep = retry_sleep
        self.now = now
        self._identity: Optional[Tuple[int, int, int]] = None
        # Heartbeat utime changes ctime. Hold this across that mutation and the
        # matching identity update so a concurrent owner check cannot observe
        # the in-between ctime and reject the rightful holder.
        self._ownership_lock = threading.Lock()
        self._heartbeat_failure: Optional[KimiOAuthLockOwnershipError] = None
        self._heartbeat_stop = threading.Event()
        self._heartbeat_thread: Optional[threading.Thread] = None

    def __enter__(self) -> "_KimiCodeLock":
        self.acquire()
        return self

    def __exit__(
        self,
        exc_type: object,
        exc_value: object,
        traceback: object,
    ) -> None:
        try:
            self.release()
        except KimiOAuthLockError:
            if exc_type is None:
                raise
        return None

    def acquire(self) -> None:
        self._prepare_sentinel()
        collisions = 0
        while True:
            try:
                # mkdir is the atomic primitive used by proper-lockfile.
                self.lock_path.mkdir()
            except FileExistsError:
                collisions += 1
                if self._remove_stale_lock_directory():
                    if collisions > self.retries + 1:
                        raise KimiOAuthLockError(
                            "Kimi OAuth lock changed repeatedly while removing stale " "lock directories."
                        )
                    continue
                if collisions > self.retries:
                    raise KimiOAuthLockError(
                        "Timed out acquiring Kimi OAuth lock directory "
                        f"{self.lock_path} after {self.retries} retries."
                    )
                self.retry_sleep(self._retry_delay(collisions - 1))
                continue
            except OSError as exc:
                raise KimiOAuthLockError(f"Unable to create Kimi OAuth lock directory {self.lock_path}: {exc}") from exc

            self._identity = self._directory_identity()
            self.assert_owned()
            self._start_heartbeat()
            return

    def assert_owned(self) -> None:
        with self._ownership_lock:
            self._assert_owned_unlocked()

    def _assert_owned_unlocked(self) -> None:
        if self._heartbeat_failure is not None:
            raise self._heartbeat_failure
        if self._identity is None:
            raise KimiOAuthLockOwnershipError("Kimi OAuth lock was never acquired.")
        try:
            current = self._directory_identity()
        except OSError as exc:
            raise KimiOAuthLockOwnershipError(
                f"Unable to inspect Kimi OAuth lock directory {self.lock_path}: {exc}"
            ) from exc
        if current != self._identity:
            raise KimiOAuthLockOwnershipError("Kimi OAuth lock ownership changed while refresh was in progress.")

    def release(self) -> None:
        self._heartbeat_stop.set()
        if self._heartbeat_thread is not None:
            self._heartbeat_thread.join(timeout=1.0)
            if self._heartbeat_thread.is_alive():
                raise KimiOAuthLockOwnershipError("Kimi OAuth lock heartbeat did not stop cleanly.")
        self.assert_owned()
        try:
            self.lock_path.rmdir()
        except OSError as exc:
            raise KimiOAuthLockError(f"Unable to release Kimi OAuth lock directory {self.lock_path}: {exc}") from exc
        self._identity = None

    def _prepare_sentinel(self) -> None:
        try:
            self.sentinel_path.parent.mkdir(parents=True, exist_ok=True)
            flags = os.O_WRONLY | os.O_CREAT
            if hasattr(os, "O_CLOEXEC"):
                flags |= os.O_CLOEXEC
            if hasattr(os, "O_NOFOLLOW"):
                flags |= os.O_NOFOLLOW
            fd = os.open(
                str(self.sentinel_path),
                flags,
                DEFAULT_KIMI_OAUTH_AUTH_FILE_MODE,
            )
            os.close(fd)
            sentinel_stat = os.lstat(self.sentinel_path)
        except OSError as exc:
            raise KimiOAuthLockError(f"Unable to prepare Kimi OAuth lock sentinel {self.sentinel_path}: {exc}") from exc
        if not stat.S_ISREG(sentinel_stat.st_mode):
            raise KimiOAuthLockError(f"Kimi OAuth lock sentinel is not a regular file: {self.sentinel_path}")

    def _remove_stale_lock_directory(self) -> bool:
        try:
            lock_stat = os.lstat(self.lock_path)
        except FileNotFoundError:
            return True
        except OSError as exc:
            raise KimiOAuthLockError(f"Unable to inspect Kimi OAuth lock directory {self.lock_path}: {exc}") from exc
        if not stat.S_ISDIR(lock_stat.st_mode):
            return False
        if self.now() - lock_stat.st_mtime <= self.stale_seconds:
            return False
        try:
            self.lock_path.rmdir()
        except FileNotFoundError:
            return True
        except OSError:
            return False
        return True

    def _directory_identity(self) -> Tuple[int, int, int]:
        lock_stat = os.lstat(self.lock_path)
        if not stat.S_ISDIR(lock_stat.st_mode):
            raise KimiOAuthLockOwnershipError(f"Kimi OAuth lock path is no longer a directory: {self.lock_path}")
        return lock_stat.st_dev, lock_stat.st_ino, lock_stat.st_ctime_ns

    def _open_lock_directory(self) -> int:
        flags = os.O_RDONLY
        if hasattr(os, "O_CLOEXEC"):
            flags |= os.O_CLOEXEC
        if hasattr(os, "O_DIRECTORY"):
            flags |= os.O_DIRECTORY
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        return os.open(self.lock_path, flags)

    def _descriptor_identity(self, directory_fd: int) -> Tuple[int, int, int]:
        lock_stat = os.fstat(directory_fd)
        if not stat.S_ISDIR(lock_stat.st_mode):
            raise KimiOAuthLockOwnershipError(f"Kimi OAuth lock path is no longer a directory: {self.lock_path}")
        return lock_stat.st_dev, lock_stat.st_ino, lock_stat.st_ctime_ns

    def _retry_delay(self, retry_index: int) -> float:
        delay = self.min_delay_seconds * (self.factor**retry_index)
        return min(max(delay, 0.0), self.max_delay_seconds)

    def _start_heartbeat(self) -> None:
        if self.heartbeat_seconds <= 0:
            raise KimiOAuthLockError("Kimi OAuth lock heartbeat interval must be positive.")
        self._heartbeat_thread = threading.Thread(
            target=self._heartbeat,
            name="kimi-oauth-lock-heartbeat",
            daemon=True,
        )
        self._heartbeat_thread.start()

    def _heartbeat(self) -> None:
        while not self._heartbeat_stop.wait(self.heartbeat_seconds):
            with self._ownership_lock:
                directory_fd: Optional[int] = None
                try:
                    self._assert_owned_unlocked()
                    directory_fd = self._open_lock_directory()
                    pinned = self._descriptor_identity(directory_fd)
                    if pinned != self._identity:
                        raise KimiOAuthLockOwnershipError(
                            "Kimi OAuth lock ownership changed while refresh was in progress."
                        )
                    # Heartbeat the pinned directory, then publish its ctime
                    # only if the pathname still names that descriptor.
                    os.utime(directory_fd, None)
                    updated = self._descriptor_identity(directory_fd)
                    if updated[:2] != pinned[:2] or self._directory_identity() != updated:
                        raise KimiOAuthLockOwnershipError(
                            "Kimi OAuth lock ownership changed while refresh was in progress."
                        )
                    self._identity = updated
                except KimiOAuthLockOwnershipError as exc:
                    self._heartbeat_failure = exc
                    return
                except OSError as exc:
                    self._heartbeat_failure = KimiOAuthLockOwnershipError(
                        f"Unable to heartbeat Kimi OAuth lock directory {self.lock_path}: {exc}"
                    )
                    return
                finally:
                    if directory_fd is not None:
                        try:
                            os.close(directory_fd)
                        except OSError:
                            pass


def refresh_kimi_oauth_auth_file(
    auth_file: str | Path | None = None,
    *,
    scope: str = DEFAULT_KIMI_OAUTH_SCOPE,
    force: bool = False,
    lock_file: str | Path | None = None,
    token_endpoint: str = DEFAULT_KIMI_OAUTH_TOKEN_ENDPOINT,
    client_id: str = DEFAULT_KIMI_OAUTH_CLIENT_ID,
    http_timeout_seconds: float = DEFAULT_KIMI_OAUTH_HTTP_TIMEOUT_SECONDS,
    now: Callable[[], float] = time.time,
    sleep: Callable[[float], None] = time.sleep,
    lock_retry_sleep: Callable[[float], None] = time.sleep,
    lock_now: Callable[[], float] = time.time,
    lock_retries: int = DEFAULT_KIMI_OAUTH_LOCK_RETRIES,
    lock_heartbeat_interval_seconds: float = (DEFAULT_KIMI_OAUTH_LOCK_HEARTBEAT_SECONDS),
    on_token_endpoint_attempt: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    """Refresh the shared Kimi Code OAuth credential when its lease is near expiry."""

    # Path conflicts must surface before any credential read or token HTTP call.
    auth_path = Path(resolve_kimi_oauth_auth_path(auth_file))
    lock_sentinel = _resolve_lock_sentinel(lock_file)
    fallback_scope = _safe_scope(scope)
    try:
        # Force callers need this pre-wait snapshot only to coalesce a peer's
        # completed refresh. The authoritative credential is always re-read
        # after the native lock is acquired.
        before_wait = _read_credential_payload(auth_path)
    except Exception as exc:
        return _failed_summary(auth_path, fallback_scope, exc)

    try:
        with _kimi_code_lock(
            lock_sentinel,
            retries=lock_retries,
            heartbeat_seconds=lock_heartbeat_interval_seconds,
            retry_sleep=lock_retry_sleep,
            now=lock_now,
        ) as lock:
            credential = _read_credential_payload(auth_path)
            active_scope = _credential_scope(credential, fallback_scope)
            if force and _credential_refresh_state(credential) != _credential_refresh_state(before_wait):
                return _skipped_summary(auth_path, active_scope, credential)
            if not force and not _credential_needs_refresh(credential, now=now):
                return _skipped_summary(auth_path, active_scope, credential)

            try:
                refreshed = _refresh_credential(
                    credential,
                    token_endpoint=token_endpoint,
                    client_id=client_id,
                    fallback_scope=active_scope,
                    http_timeout_seconds=http_timeout_seconds,
                    now=now,
                    sleep=sleep,
                    on_token_endpoint_attempt=on_token_endpoint_attempt,
                )
            except KimiOAuthDegradedAuthenticationError as exc:
                return _failed_summary(
                    auth_path,
                    active_scope,
                    exc,
                    attempted=True,
                    auth_degraded=True,
                )
            except KimiOAuthAuthorizationError as exc:
                # Bounded backoff, then reread the on-disk generation. A peer
                # rotation wins; tombstone only an unchanged generation.
                sleep(_REVOCATION_GENERATION_REREAD_BACKOFF_SECONDS)
                lock.assert_owned()
                peer_credential = _read_credential_payload(auth_path)
                if _credential_refresh_state(credential) != _credential_refresh_state(
                    peer_credential
                ):
                    threshold, threshold_source, threshold_degraded = (
                        _credential_refresh_threshold_metadata(peer_credential)
                    )
                    return KimiOAuthSummary(
                        attempted=True,
                        refreshed=False,
                        skipped=True,
                        auth_file=str(auth_path),
                        scope=_credential_scope(peer_credential, active_scope),
                        expires_at=_format_expires_at(
                            _credential_expires_at(peer_credential)
                        ),
                        refresh_threshold_seconds=threshold,
                        refresh_threshold_source=threshold_source,
                        refresh_threshold_degraded=threshold_degraded,
                    ).as_dict()
                lock.assert_owned()
                _write_credential_payload(
                    auth_path,
                    _revoked_tombstone(credential, fallback_scope=active_scope),
                )
                return _failed_summary(
                    auth_path,
                    active_scope,
                    exc,
                    attempted=True,
                    auth_degraded=True,
                )

            lock.assert_owned()
            _write_credential_payload(auth_path, refreshed)
            threshold, threshold_source, threshold_degraded = (
                _credential_refresh_threshold_metadata(refreshed)
            )
            return KimiOAuthSummary(
                attempted=True,
                refreshed=True,
                skipped=False,
                auth_file=str(auth_path),
                scope=_credential_scope(refreshed, active_scope),
                expires_at=_format_expires_at(_credential_expires_at(refreshed)),
                auth_degraded=threshold_degraded,
                refresh_threshold_seconds=threshold,
                refresh_threshold_source=threshold_source,
                refresh_threshold_degraded=threshold_degraded,
            ).as_dict()
    except Exception as exc:
        return _failed_summary(auth_path, fallback_scope, exc)


def inspect_kimi_oauth_refresh_eligibility(
    auth_file: str | Path,
    *,
    now: Optional[Callable[[], float | datetime]] = None,
    poll_interval_seconds: float = 300.0,
    window_seconds: Optional[float] = None,
) -> Dict[str, Any]:
    """Inspect Kimi OAuth refresh eligibility without its native lock."""
    resolved_auth_file = Path(auth_file).expanduser()
    observed_at = _resolve_wall_timestamp(now)
    try:
        credential = _read_credential_payload(resolved_auth_file)
        scope = _credential_scope(credential, DEFAULT_KIMI_OAUTH_SCOPE)
        access_token = credential.get("access_token")
        if not isinstance(access_token, str) or not access_token.strip():
            raise KimiOAuthError("Kimi OAuth credential is missing access_token.")
        expires_at = _credential_expires_at(credential)
        if expires_at is None:
            threshold, threshold_source, threshold_degraded = (
                _credential_refresh_threshold_metadata(credential)
            )
            return _kimi_eligibility_summary(
                observed_at=observed_at,
                expires_at=None,
                refresh_due_at=None,
                next_refresh_check_at=observed_at
                + timedelta(seconds=max(1.0, poll_interval_seconds)),
                eligible=True,
                credential_health="degraded",
                usable=True,
                scope=scope,
                refresh_threshold_seconds=threshold,
                refresh_threshold_source=threshold_source,
                refresh_threshold_degraded=threshold_degraded,
                error_class="CredentialExpiryUnavailable",
                error_message="Kimi OAuth credential expires_at is missing or invalid.",
            )
        expiry = datetime.fromtimestamp(expires_at, timezone.utc)
        threshold_seconds, threshold_source, threshold_degraded = (
            _credential_refresh_threshold_metadata(credential)
        )
        # Safety window is the minimum; the lifetime threshold stays when larger.
        # An explicit window_seconds lets every consumer share one boundary.
        decision_window = (
            float(window_seconds)
            if window_seconds is not None
            else max(float(SAFETY_WINDOW_SECONDS), float(threshold_seconds))
        )
        decision = kimi_expiry_action(
            credential,
            observed_at.timestamp(),
            decision_window,
            expiry=expires_at,
        )
        refresh_due_at = expiry - timedelta(seconds=decision_window)
        return _kimi_eligibility_summary(
            observed_at=observed_at,
            expires_at=expiry,
            refresh_due_at=refresh_due_at,
            next_refresh_check_at=(
                refresh_due_at
                if observed_at < refresh_due_at
                else observed_at + timedelta(seconds=max(1.0, poll_interval_seconds))
            ),
            eligible=decision == "refresh",
            credential_health=(
                "expired" if expires_at <= observed_at.timestamp() else "fresh"
            ),
            usable=decision == "send",
            scope=scope,
            refresh_threshold_seconds=threshold_seconds,
            refresh_threshold_source=threshold_source,
            refresh_threshold_degraded=threshold_degraded,
        )
    except Exception as exc:
        return _kimi_eligibility_summary(
            observed_at=observed_at,
            expires_at=None,
            refresh_due_at=None,
            next_refresh_check_at=observed_at
            + timedelta(seconds=max(1.0, poll_interval_seconds)),
            eligible=True,
            credential_health="malformed",
            usable=False,
            scope=DEFAULT_KIMI_OAUTH_SCOPE,
            refresh_threshold_seconds=float(DEFAULT_KIMI_OAUTH_REFRESH_MIN_SECONDS),
            refresh_threshold_source="fallback",
            refresh_threshold_degraded=True,
            error_class=exc.__class__.__name__,
            error_message=_redacted_error_message(exc),
        )


def _kimi_eligibility_summary(
    *,
    observed_at: datetime,
    expires_at: Optional[datetime],
    refresh_due_at: Optional[datetime],
    next_refresh_check_at: datetime,
    eligible: bool,
    credential_health: str,
    usable: bool,
    scope: str,
    refresh_threshold_seconds: Optional[float] = None,
    refresh_threshold_source: Optional[str] = None,
    refresh_threshold_degraded: bool = False,
    error_class: Optional[str] = None,
    error_message: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "eligibility_checked_at": _format_expires_at(observed_at.timestamp()),
        "expires_at": _format_expires_at(
            expires_at.timestamp() if expires_at is not None else None
        ),
        "refresh_due_at": _format_expires_at(
            refresh_due_at.timestamp() if refresh_due_at is not None else None
        ),
        "next_refresh_check_at": _format_expires_at(next_refresh_check_at.timestamp()),
        "eligible": eligible,
        "credential_health": credential_health,
        "usable": usable,
        "scope": scope,
        "refresh_threshold_seconds": refresh_threshold_seconds,
        "refresh_threshold_source": refresh_threshold_source,
        "refresh_threshold_degraded": refresh_threshold_degraded,
        "error_class": error_class,
        "error_message": error_message,
    }


def _resolve_wall_timestamp(
    now: Optional[Callable[[], float | datetime]],
) -> datetime:
    value = now() if now is not None else time.time()
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    return datetime.fromtimestamp(float(value), timezone.utc)


def _kimi_code_lock(
    sentinel_path: Path,
    **kwargs: Any,
) -> _KimiCodeLock:
    """Return a native Kimi Code lock without resolving the sentinel path."""

    return _KimiCodeLock(sentinel_path, **kwargs)


def _resolve_lock_sentinel(lock_file: str | Path | None) -> Path:
    # Do not call resolve(): Kimi Code configures proper-lockfile with
    # realpath=false, so lexical sentinel paths are the interoperability key.
    candidate = lock_file if lock_file is not None else DEFAULT_KIMI_OAUTH_LOCK_FILE
    return Path(candidate).expanduser()


def _read_credential_payload(auth_path: Path) -> Dict[str, Any]:
    # Lazy import keeps script startup independent of the Kimi provider package.
    from litellm.llms.kimi_code.secure_read import (
        KimiArtifactReadError,
        read_kimi_artifact_snapshot,
    )

    try:
        snapshot = read_kimi_artifact_snapshot(
            auth_path,
            required_mode=DEFAULT_KIMI_OAUTH_AUTH_FILE_MODE,
        )
    except KimiArtifactReadError as exc:
        raise KimiOAuthError(_credential_read_error_message(auth_path, exc)) from None
    return dict(snapshot.payload)


def _credential_read_error_message(auth_path: Path, exc: Any) -> str:
    reason = getattr(exc, "reason", None)
    if reason == "symlink":
        return f"Refusing symlink Kimi OAuth credential: {auth_path}"
    if reason == "unreadable" and "does not exist" in str(exc):
        return f"Kimi OAuth credential file does not exist: {auth_path}"
    if reason == "malformed_json" and "JSON object" in str(exc):
        return "Kimi OAuth credential file must contain a JSON object."
    return "Unable to read Kimi OAuth credential file."


def _write_credential_payload(auth_path: Path, credential: Mapping[str, Any]) -> None:
    snapshot = snapshot_credential_file_metadata(
        auth_path,
        default_mode=DEFAULT_KIMI_OAUTH_AUTH_FILE_MODE,
        refuse_symlink=True,
    )
    metadata = resolve_credential_file_metadata(
        auth_path,
        default_mode=DEFAULT_KIMI_OAUTH_AUTH_FILE_MODE,
        base_metadata=snapshot,
        refuse_symlink=True,
    )
    serialized = json.dumps(dict(credential), sort_keys=True, separators=(",", ":"))
    write_and_publish_private_text(
        auth_path,
        f"{serialized}\n",
        metadata=metadata,
        default_mode=DEFAULT_KIMI_OAUTH_AUTH_FILE_MODE,
        mkdir_parents=True,
    )


def _credential_needs_refresh(
    credential: Mapping[str, Any],
    *,
    now: Callable[[], float],
    window_seconds: Optional[float] = None,
) -> bool:
    """Refresh when remaining lifetime is inside the effective safety window.

    The shared safety window (:data:`SAFETY_WINDOW_SECONDS`) is the minimum.
    The existing lifetime fraction (at least
    ``DEFAULT_KIMI_OAUTH_REFRESH_MIN_SECONDS``) is kept when it is larger, so
    refresh eligibility stays ``remaining <= max(SAFETY_WINDOW_SECONDS,
    existing_threshold)``. ``window_seconds`` overrides that effective window
    so callers and tests can share one exact boundary. The expiry instant
    always comes from the shared normalizer, including millisecond epochs.
    """

    observed_at = now()
    expires_at = _credential_expires_at(credential)
    if window_seconds is None:
        threshold = _refresh_threshold_seconds(
            credential.get("expires_in"),
            access_token=credential.get("access_token"),
            expires_at=expires_at,
            issued_at=credential.get("issued_at") or credential.get("obtained_at"),
        )
        window_seconds = max(SAFETY_WINDOW_SECONDS, threshold)
    decision = kimi_expiry_action(
        credential,
        observed_at,
        window_seconds,
        expiry=expires_at,
    )
    return decision in {"refresh", "missing"}


def _issued_lifetime_seconds(
    expires_in: Any = None,
    *,
    access_token: Optional[str] = None,
    expires_at: Any = None,
    issued_at: Any = None,
    obtained_at: Any = None,
) -> Optional[float]:
    lifetime, _source = _issued_lifetime_metadata(
        expires_in,
        access_token=access_token,
        expires_at=expires_at,
        issued_at=issued_at,
        obtained_at=obtained_at,
    )
    return lifetime


def _issued_lifetime_metadata(
    expires_in: Any = None,
    *,
    access_token: Optional[str] = None,
    expires_at: Any = None,
    issued_at: Any = None,
    obtained_at: Any = None,
) -> Tuple[Optional[float], str]:
    provider_lifetime = _as_finite_number(expires_in)
    if provider_lifetime is not None and provider_lifetime > 0:
        return provider_lifetime, "expires_in"

    jwt_claims = jwt_scheduling_claims(access_token)
    if jwt_claims is not None:
        issued_timestamp, expiry_timestamp = jwt_claims
        return expiry_timestamp - issued_timestamp, "jwt"

    persisted_issued_at = _timestamp_seconds(
        issued_at if issued_at is not None else obtained_at
    )
    persisted_expires_at = _timestamp_seconds(expires_at)
    if (
        persisted_issued_at is not None
        and persisted_expires_at is not None
        and persisted_expires_at > persisted_issued_at
    ):
        return persisted_expires_at - persisted_issued_at, "persisted_timestamp"

    return None, "fallback"


def _refresh_threshold_metadata(
    expires_in: Any = None,
    *,
    access_token: Optional[str] = None,
    expires_at: Any = None,
    issued_at: Any = None,
    obtained_at: Any = None,
    min_seconds: float = DEFAULT_KIMI_OAUTH_REFRESH_MIN_SECONDS,
) -> Tuple[float, str, bool]:
    lifetime, source = _issued_lifetime_metadata(
        expires_in,
        access_token=access_token,
        expires_at=expires_at,
        issued_at=issued_at,
        obtained_at=obtained_at,
    )
    if lifetime is None:
        return float(min_seconds), "fallback", True
    return (
        max(float(min_seconds), lifetime * DEFAULT_KIMI_OAUTH_REFRESH_THRESHOLD_RATIO),
        source,
        False,
    )


def _refresh_threshold_seconds(
    expires_in: Any = None,
    *,
    access_token: Optional[str] = None,
    expires_at: Any = None,
    issued_at: Any = None,
    obtained_at: Any = None,
    min_seconds: float = DEFAULT_KIMI_OAUTH_REFRESH_MIN_SECONDS,
) -> float:
    """Return the shared threshold while preserving the old positional call."""
    threshold, _source, _degraded = _refresh_threshold_metadata(
        expires_in,
        access_token=access_token,
        expires_at=expires_at,
        issued_at=issued_at,
        obtained_at=obtained_at,
        min_seconds=min_seconds,
    )
    return threshold


def _credential_refresh_threshold_metadata(
    credential: Mapping[str, Any],
) -> Tuple[float, str, bool]:
    expires_at = _credential_expires_at(credential)
    return _refresh_threshold_metadata(
        credential.get("expires_in"),
        access_token=credential.get("access_token"),
        expires_at=expires_at,
        issued_at=credential.get("issued_at") or credential.get("obtained_at"),
    )


def _credential_expires_at(credential: Mapping[str, Any]) -> Optional[float]:
    return expiry_unix_from_credential(credential)


def _jwt_time_claims(access_token: Any) -> Optional[Tuple[float, float]]:
    """Scheduling-only ``(iat, exp)``. Identity claims are never returned."""

    return jwt_scheduling_claims(access_token)


def _timestamp_seconds(value: Any) -> Optional[float]:
    if isinstance(value, datetime):
        timestamp = value.timestamp()
        return timestamp if math.isfinite(timestamp) else None
    return normalize_kimi_expiry_unix(value)


def _refresh_credential(
    credential: Mapping[str, Any],
    *,
    token_endpoint: str,
    client_id: str,
    fallback_scope: str,
    http_timeout_seconds: float,
    now: Callable[[], float],
    sleep: Callable[[float], None],
    on_token_endpoint_attempt: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    refresh_token = credential.get("refresh_token")
    if not isinstance(refresh_token, str) or not refresh_token.strip():
        raise KimiOAuthError("Kimi OAuth credential is missing refresh_token.")

    for attempt in range(DEFAULT_KIMI_OAUTH_MAX_REFRESH_ATTEMPTS):
        try:
            response = _request_refresh_token(
                token_endpoint,
                client_id=client_id,
                refresh_token=refresh_token,
                http_timeout_seconds=http_timeout_seconds,
                on_token_endpoint_attempt=on_token_endpoint_attempt,
            )
            return _normalize_refreshed_credential(
                response,
                fallback_scope=fallback_scope,
                now=now,
            )
        except (KimiOAuthTransportError, KimiOAuthRetryableError):
            if attempt == DEFAULT_KIMI_OAUTH_MAX_REFRESH_ATTEMPTS - 1:
                raise
            sleep(float(2**attempt))

    raise AssertionError("bounded Kimi OAuth retry loop unexpectedly exhausted")


def _request_refresh_token(
    token_endpoint: str,
    *,
    client_id: str,
    refresh_token: str,
    http_timeout_seconds: float,
    on_token_endpoint_attempt: Optional[Callable[[], None]] = None,
) -> Mapping[str, Any]:
    form = urllib_parse.urlencode(
        {
            "grant_type": "refresh_token",
            "client_id": client_id,
            "refresh_token": refresh_token,
        }
    ).encode("utf-8")
    request = urllib_request.Request(
        token_endpoint,
        data=form,
        headers={
            "Accept": "application/json",
            "Content-Type": "application/x-www-form-urlencoded",
        },
        method="POST",
    )
    http_failure: Optional[BaseException] = None
    try:
        if on_token_endpoint_attempt is not None:
            on_token_endpoint_attempt()
        with urllib_request.urlopen(request, timeout=http_timeout_seconds) as response:
            status = int(getattr(response, "status", 200))
            payload = _read_response_payload(response.read())
    except urllib_error.HTTPError as exc:
        try:
            error_payload = _read_bounded_sanitized_http_error_payload(exc)
            http_failure = _classify_http_failure(exc.code, error_payload)
        except Exception as failure:
            http_failure = _detach_owned_http_failure(failure)
        finally:
            _close_http_error_response(exc)
    except (urllib_error.URLError, TimeoutError, OSError) as exc:
        raise KimiOAuthTransportError(f"Kimi OAuth transport failure: {exc}") from exc
    if http_failure is not None:
        raise http_failure
    if status < 200 or status >= 300:
        raise _classify_http_failure(status, payload)
    return payload


def _read_response_payload(raw: bytes) -> Mapping[str, Any]:
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise KimiOAuthError(f"Kimi OAuth token response was not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise KimiOAuthError("Kimi OAuth token response must contain a JSON object.")
    return payload


def _detach_owned_http_failure(failure: BaseException) -> BaseException:
    """Drop implicit links back to the owned HTTPError response."""
    failure.__context__ = None
    failure.__cause__ = None
    failure.__suppress_context__ = True
    return failure


def _close_http_error_response(response: object) -> None:
    """Release one HTTP-error response. Callers own this and invoke it once."""
    close = getattr(response, "close", None)
    if not callable(close):
        return
    try:
        close()
    except Exception:
        return


def _read_bounded_sanitized_http_error_payload(
    exc: urllib_error.HTTPError,
) -> Dict[str, Any]:
    """Read a bounded error body and return only sanitized classification fields.

    The raw body is not returned. Read failures and malformed JSON yield an
    empty mapping so the caller can still classify and close the response.
    """
    try:
        raw = exc.read(DEFAULT_KIMI_OAUTH_HTTP_ERROR_BODY_LIMIT)
    except Exception:
        return {}
    if isinstance(raw, str):
        raw_bytes = raw.encode("utf-8")
    elif isinstance(raw, (bytes, bytearray)):
        raw_bytes = bytes(raw)
    else:
        return {}
    raw_bytes = raw_bytes[:DEFAULT_KIMI_OAUTH_HTTP_ERROR_BODY_LIMIT]
    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return {}
    if not isinstance(payload, dict):
        return {}
    sanitized: Dict[str, Any] = {}
    for field in _HTTP_ERROR_SANITIZED_FIELDS:
        value = payload.get(field)
        if not isinstance(value, str) or not value.strip():
            continue
        sanitized[field] = sanitize_credential_error_message(
            value.strip(),
            field_names=_SECRET_FIELD_NAMES,
            limit=DEFAULT_KIMI_OAUTH_ERROR_MESSAGE_LIMIT,
        )
    return sanitized


def _oauth_error_code(payload: Mapping[str, Any]) -> str:
    error = payload.get("error")
    if isinstance(error, str):
        return error.strip().lower()
    if isinstance(error, Mapping):
        for key in ("code", "error", "type"):
            nested = error.get(key)
            if isinstance(nested, str) and nested.strip():
                return nested.strip().lower()
    return ""


def _is_policy_authentication_failure(error_code: str) -> bool:
    if error_code in _POLICY_AUTHENTICATION_ERROR_CODES:
        return True
    return "policy" in error_code


def _classify_http_failure(status: int, payload: Mapping[str, Any]) -> KimiOAuthError:
    error_code = _oauth_error_code(payload)
    description = str(payload.get("error_description") or payload.get("message") or "").strip()
    detail = f"Kimi OAuth token request failed with HTTP {status}"
    if error_code:
        detail = f"{detail}: {error_code}"
    if description:
        detail = f"{detail}; {description}"
    if error_code in _EXPLICIT_REFRESH_REVOCATION_ERROR_CODES:
        return KimiOAuthAuthorizationError(detail)
    if (
        status in {401, 403}
        or error_code == "invalid_client"
        or _is_policy_authentication_failure(error_code)
    ):
        return KimiOAuthDegradedAuthenticationError(detail)
    if status in {408, 425, 429} or status >= 500:
        return KimiOAuthRetryableError(detail)
    return KimiOAuthError(detail)


def _normalize_refreshed_credential(
    response: Mapping[str, Any],
    *,
    fallback_scope: str,
    now: Callable[[], float],
) -> Dict[str, Any]:
    access_token = response.get("access_token")
    refresh_token = response.get("refresh_token")
    expires_in = _as_finite_number(response.get("expires_in"))
    if not isinstance(access_token, str) or not access_token:
        raise KimiOAuthError("Kimi OAuth token response is missing access_token.")
    if not isinstance(refresh_token, str) or not refresh_token:
        raise KimiOAuthError("Kimi OAuth token response is missing refresh_token.")

    jwt_claims = jwt_scheduling_claims(access_token)
    issued_at = _timestamp_seconds(
        response.get("issued_at") or response.get("obtained_at")
    )
    if issued_at is None and jwt_claims is not None:
        issued_at = jwt_claims[0]
    jwt_expires_at = jwt_claims[1] if jwt_claims is not None else None
    response_expires_at = _timestamp_seconds(response.get("expires_at"))
    if response_expires_at is not None:
        expires_at = response_expires_at
    elif jwt_expires_at is not None:
        expires_at = jwt_expires_at
    elif expires_in is not None and expires_in > 0:
        expires_at = now() + expires_in
    elif issued_at is not None:
        lifetime = _issued_lifetime_seconds(
            access_token=access_token,
            expires_at=response.get("expires_at"),
            issued_at=issued_at,
        )
        expires_at = issued_at + lifetime if lifetime is not None else None

    if expires_in is None or expires_in <= 0:
        if jwt_claims is not None:
            expires_in = jwt_claims[1] - jwt_claims[0]
        elif issued_at is not None and expires_at is not None:
            expires_in = expires_at - issued_at

    normalized: Dict[str, Any] = {
        "access_token": access_token,
        "refresh_token": refresh_token,
        "expires_at": _json_number(expires_at) if expires_at is not None else None,
        "expires_in": (
            _json_number(expires_in)
            if expires_in is not None and expires_in > 0
            else None
        ),
        "scope": _credential_scope(response, fallback_scope),
        "token_type": _safe_token_type(response.get("token_type")),
    }
    if issued_at is not None:
        normalized["issued_at"] = _json_number(issued_at)
    return normalized


def _revoked_tombstone(
    credential: Mapping[str, Any],
    *,
    fallback_scope: str,
) -> Dict[str, Any]:
    return {
        "access_token": "",
        "refresh_token": "",
        "expires_at": 0,
        "expires_in": 0,
        "scope": _credential_scope(credential, fallback_scope),
        "token_type": "Bearer",
    }


def _credential_refresh_state(credential: Mapping[str, Any]) -> Tuple[Any, Any, Any, Any]:
    return (
        credential.get("access_token"),
        credential.get("refresh_token"),
        credential.get("expires_at"),
        credential.get("expires_in"),
    )


def _credential_scope(credential: Mapping[str, Any], fallback_scope: str) -> str:
    return _safe_scope(credential.get("scope"), default=fallback_scope)


def _safe_scope(value: Any, *, default: str = DEFAULT_KIMI_OAUTH_SCOPE) -> str:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return default


def _safe_token_type(value: Any) -> str:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return "Bearer"


def _as_finite_number(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _json_number(value: float) -> int | float:
    return int(value) if value.is_integer() else value


def _format_expires_at(value: Any) -> Optional[str]:
    timestamp = _timestamp_seconds(value)
    if timestamp is None:
        return None
    try:
        return datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat().replace("+00:00", "Z")
    except (OverflowError, OSError, ValueError):
        return None


def _skipped_summary(
    auth_path: Path,
    scope: str,
    credential: Mapping[str, Any],
) -> Dict[str, Any]:
    threshold, threshold_source, threshold_degraded = (
        _credential_refresh_threshold_metadata(credential)
    )
    return KimiOAuthSummary(
        attempted=False,
        refreshed=False,
        skipped=True,
        auth_file=str(auth_path),
        scope=scope,
        expires_at=_format_expires_at(_credential_expires_at(credential)),
        auth_degraded=threshold_degraded,
        refresh_threshold_seconds=threshold,
        refresh_threshold_source=threshold_source,
        refresh_threshold_degraded=threshold_degraded,
    ).as_dict()


def _failed_summary(
    auth_path: Path,
    scope: str,
    exc: BaseException,
    *,
    attempted: bool = False,
    auth_degraded: bool = False,
    refresh_threshold_seconds: Optional[float] = None,
    refresh_threshold_source: Optional[str] = None,
    refresh_threshold_degraded: bool = False,
) -> Dict[str, Any]:
    return KimiOAuthSummary(
        attempted=attempted,
        refreshed=False,
        skipped=False,
        auth_file=str(auth_path),
        scope=scope,
        auth_degraded=auth_degraded,
        refresh_threshold_seconds=refresh_threshold_seconds,
        refresh_threshold_source=refresh_threshold_source,
        refresh_threshold_degraded=refresh_threshold_degraded,
        error_class=exc.__class__.__name__,
        error_message=_redacted_error_message(exc),
    ).as_dict()


def _redacted_error_message(exc: BaseException) -> str:
    message = sanitize_credential_error_message(
        str(exc),
        field_names=_SECRET_FIELD_NAMES,
        limit=DEFAULT_KIMI_OAUTH_ERROR_MESSAGE_LIMIT,
    )
    return message


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Refresh the shared Kimi Code OAuth credential in place.")
    parser.add_argument("--auth-file", default=None)
    parser.add_argument(
        "--lock-file",
        default=DEFAULT_KIMI_OAUTH_LOCK_FILE,
        help="Kimi Code lock sentinel; the native lock directory is sentinel + '.lock'.",
    )
    parser.add_argument("--scope", default=DEFAULT_KIMI_OAUTH_SCOPE)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--token-endpoint", default=DEFAULT_KIMI_OAUTH_TOKEN_ENDPOINT)
    parser.add_argument("--client-id", default=DEFAULT_KIMI_OAUTH_CLIENT_ID)
    parser.add_argument(
        "--http-timeout-seconds",
        type=float,
        default=DEFAULT_KIMI_OAUTH_HTTP_TIMEOUT_SECONDS,
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = _build_argument_parser().parse_args(argv)
    summary = refresh_kimi_oauth_auth_file(
        args.auth_file,
        scope=args.scope,
        force=args.force,
        lock_file=args.lock_file,
        token_endpoint=args.token_endpoint,
        client_id=args.client_id,
        http_timeout_seconds=args.http_timeout_seconds,
    )
    sys.stdout.write(f"{json.dumps(summary, sort_keys=True)}\n")
    return 1 if summary["error_class"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
