#!/usr/bin/env python3
"""Refresh a Codex/ChatGPT OAuth auth JSON file for the provider-status sidecar."""

from __future__ import annotations

import base64
import json
import math
import os
import stat
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Mapping, MutableMapping, Optional, Tuple
from urllib import error as urllib_error
from urllib import request as urllib_request

from litellm.secret_managers.credential_file_lock import credential_file_lock
from litellm.secret_managers.credential_file_metadata import (
    CredentialFileMetadata,
    apply_credential_file_metadata,
    ensure_not_symlink_path,
    resolve_credential_file_metadata,
    snapshot_credential_file_metadata,
)
from litellm.secret_managers.credential_file_write import (
    write_and_publish_private_text,
)

from litellm.secret_managers.credential_error_sanitizer import (
    DEFAULT_SECRET_FIELD_NAMES,
    sanitize_credential_error_message,
)
from litellm.secret_managers.codex_oauth_inventory import (
    CodexOAuthCredentialRecord,
    CodexOAuthCredentialSnapshot,
    CodexOAuthCredentialError,
    CodexOAuthIdentityMismatchError,
    build_codex_oauth_credential_snapshot,
    codex_oauth_access_token_rejected,
    get_codex_oauth_token_expiry,
    get_codex_oauth_token_issued_lifetime,
    read_codex_oauth_auth_payload,
    read_codex_oauth_snapshot_sync,
)

# Portable ~ defaults (expanded via Path.expanduser at use sites).
DEFAULT_CODEX_AUTH_FILE = "~/.codex/auth.json"
DEFAULT_CODEX_LOCK_FILE = "~/.codex/auth.json.lock"
DEFAULT_CODEX_OAUTH_TOKEN_ENDPOINT = "https://auth.openai.com/oauth/token"
DEFAULT_CODEX_CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"
DEFAULT_CODEX_REFRESH_BUFFER_SECONDS = 300
MANAGED_CODEX_MAX_TOKEN_AGE_SECONDS = 24 * 60 * 60
DEFAULT_CODEX_HTTP_TIMEOUT_SECONDS = 30.0
DEFAULT_CODEX_AUTH_FILE_MODE = 0o600

# Keep historical module alias; redaction lives in secret_managers.
_SECRET_FIELD_NAMES = DEFAULT_SECRET_FIELD_NAMES


def _issued_lifetime_seconds(
    *,
    expires_in: Any = None,
    access_token: Optional[str] = None,
    expires_at: Any = None,
    issued_at: Any = None,
    obtained_at: Any = None,
    refreshed_at: Any = None,
) -> Optional[float]:
    lifetime, _source = _issued_lifetime_metadata(
        expires_in=expires_in,
        access_token=access_token,
        expires_at=expires_at,
        issued_at=issued_at,
        obtained_at=obtained_at,
        refreshed_at=refreshed_at,
    )
    return lifetime


def _issued_lifetime_metadata(
    *,
    expires_in: Any = None,
    access_token: Optional[str] = None,
    expires_at: Any = None,
    issued_at: Any = None,
    obtained_at: Any = None,
    refreshed_at: Any = None,
) -> Tuple[Optional[float], str]:
    return get_codex_oauth_token_issued_lifetime(
        expires_in=expires_in,
        access_token=access_token,
        expires_at=expires_at,
        issued_at=issued_at,
        obtained_at=obtained_at,
        refreshed_at=refreshed_at,
    )


def _refresh_threshold_seconds(
    *,
    expires_in: Any = None,
    access_token: Optional[str] = None,
    expires_at: Any = None,
    issued_at: Any = None,
    obtained_at: Any = None,
    refreshed_at: Any = None,
    min_seconds: float = DEFAULT_CODEX_REFRESH_BUFFER_SECONDS,
) -> float:
    """Return proportional refresh threshold (buffer or half-life)."""
    threshold, _source, _degraded = _refresh_threshold_metadata(
        expires_in=expires_in,
        access_token=access_token,
        expires_at=expires_at,
        issued_at=issued_at,
        obtained_at=obtained_at,
        refreshed_at=refreshed_at,
        min_seconds=min_seconds,
    )
    return threshold


def _refresh_threshold_metadata(
    *,
    expires_in: Any = None,
    access_token: Optional[str] = None,
    expires_at: Any = None,
    issued_at: Any = None,
    obtained_at: Any = None,
    refreshed_at: Any = None,
    min_seconds: float = DEFAULT_CODEX_REFRESH_BUFFER_SECONDS,
) -> Tuple[float, str, bool]:
    """Return min(configured buffer, half of the issued lifetime)."""
    lifetime, source = _issued_lifetime_metadata(
        expires_in=expires_in,
        access_token=access_token,
        expires_at=expires_at,
        issued_at=issued_at,
        obtained_at=obtained_at,
        refreshed_at=refreshed_at,
    )
    return _threshold_from_lifetime(lifetime, source, min_seconds)


def _threshold_from_lifetime(lifetime: Optional[float], source: str, buffer_seconds: float) -> Tuple[float, str, bool]:
    if lifetime is None:
        return float(buffer_seconds), "fallback", True
    return min(float(buffer_seconds), lifetime * 0.5), source, False


def _snapshot_refresh_metadata(
    snapshot: CodexOAuthCredentialSnapshot, *, buffer_seconds: Optional[int]
) -> Tuple[Optional[float], float, str, bool]:
    threshold, source, degraded = _threshold_from_lifetime(
        snapshot.issued_lifetime_seconds,
        snapshot.issued_lifetime_source or "fallback",
        _resolve_buffer_seconds(buffer_seconds),
    )
    # OpenAI can expire a managed access token days before its advertised exp.
    # Use the same earlier deadline for inspection and the locked writer.
    if snapshot.issued_at is not None and snapshot.expires_at is not None:
        age_deadline = snapshot.issued_at + MANAGED_CODEX_MAX_TOKEN_AGE_SECONDS
        threshold = max(threshold, snapshot.expires_at - age_deadline)
    return snapshot.issued_lifetime_seconds, threshold, source, degraded


def _token_refresh_metadata(
    token_data: Mapping[str, Any],
    *,
    buffer_seconds: Optional[int] = None,
) -> Tuple[Optional[float], float, str, bool]:
    min_seconds = _resolve_buffer_seconds(buffer_seconds)
    expires_at = _get_token_expiry(token_data)
    lifetime, source = _issued_lifetime_metadata(
        expires_in=token_data.get("expires_in"),
        access_token=token_data.get("access_token"),
        expires_at=expires_at,
        issued_at=token_data.get("issued_at"),
        obtained_at=token_data.get("obtained_at"),
        refreshed_at=token_data.get("refreshed_at"),
    )
    threshold, threshold_source, degraded = _threshold_from_lifetime(
        lifetime,
        source,
        min_seconds,
    )
    return lifetime, threshold, threshold_source or source, degraded


@dataclass(frozen=True)
class CodexOAuthRefreshSummary:
    attempted: bool
    refreshed: bool
    skipped: bool
    auth_file: str
    account_id: Optional[str] = None
    expires_at: Optional[str] = None
    issued_lifetime_seconds: Optional[float] = None
    auth_degraded: bool = False
    refresh_threshold_seconds: Optional[float] = None
    refresh_threshold_source: Optional[str] = None
    refresh_threshold_degraded: bool = False
    error_class: Optional[str] = None
    error_message: Optional[str] = None
    error_hint: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "attempted": self.attempted,
            "refreshed": self.refreshed,
            "skipped": self.skipped,
            "auth_file": self.auth_file,
            "account_id": self.account_id,
            "expires_at": self.expires_at,
            "issued_lifetime_seconds": self.issued_lifetime_seconds,
            "auth_degraded": self.auth_degraded,
            "refresh_threshold_seconds": self.refresh_threshold_seconds,
            "refresh_threshold_source": self.refresh_threshold_source,
            "refresh_threshold_degraded": self.refresh_threshold_degraded,
            "error_class": self.error_class,
            "error_message": self.error_message,
            "error_hint": self.error_hint,
        }


def inspect_codex_oauth_credential_health(
    auth_file: str | Path,
    *,
    buffer_seconds: Optional[int] = None,
) -> Dict[str, Any]:
    """Read and classify Codex OAuth state without locks, writes, or HTTP."""
    resolved_auth_file = Path(auth_file).expanduser()
    try:
        token_data = _get_token_data(_read_auth_data(resolved_auth_file))
        if _clean_string(token_data.get("access_token")) is None:
            raise ValueError("Codex OAuth credential is missing access_token.")
        (
            issued_lifetime_seconds,
            threshold_seconds,
            threshold_source,
            threshold_degraded,
        ) = _token_refresh_metadata(token_data, buffer_seconds=buffer_seconds)
        expires_at = _get_token_expiry(token_data)
        account_id = _extract_account_id(token_data)
        if expires_at is None:
            return _codex_health_summary(
                resolved_auth_file,
                account_id,
                "degraded",
                error_class="CredentialExpiryUnavailable",
                error_message="Codex OAuth credential expiry is unavailable.",
                issued_lifetime_seconds=issued_lifetime_seconds,
                auth_degraded=threshold_degraded,
                refresh_threshold_seconds=threshold_seconds,
                refresh_threshold_source=threshold_source,
                refresh_threshold_degraded=threshold_degraded,
            )
        expires_at_text = _format_expires_at(expires_at)
        if expires_at <= time.time():
            return _codex_health_summary(
                resolved_auth_file,
                account_id,
                "expired",
                expires_at_text,
                error_class="CredentialExpiredError",
                error_message="Codex OAuth credential is expired.",
                issued_lifetime_seconds=issued_lifetime_seconds,
                auth_degraded=threshold_degraded,
                refresh_threshold_seconds=threshold_seconds,
                refresh_threshold_source=threshold_source,
                refresh_threshold_degraded=threshold_degraded,
            )
        return _codex_health_summary(
            resolved_auth_file,
            account_id,
            "fresh",
            expires_at_text,
            issued_lifetime_seconds=issued_lifetime_seconds,
            auth_degraded=threshold_degraded,
            refresh_threshold_seconds=threshold_seconds,
            refresh_threshold_source=threshold_source,
            refresh_threshold_degraded=threshold_degraded,
        )
    except Exception as exc:
        return _codex_health_summary(
            resolved_auth_file,
            None,
            "malformed",
            error_class=exc.__class__.__name__,
            error_message=_sanitize_error_message(str(exc)),
            auth_degraded=True,
            refresh_threshold_seconds=float(_resolve_buffer_seconds(buffer_seconds)),
            refresh_threshold_source="fallback",
            refresh_threshold_degraded=True,
        )


def _codex_health_summary(
    auth_file: Path,
    account_id: Optional[str],
    health_status: str,
    expires_at: Optional[str] = None,
    error_class: Optional[str] = None,
    error_message: Optional[str] = None,
    issued_lifetime_seconds: Optional[float] = None,
    auth_degraded: bool = False,
    refresh_threshold_seconds: Optional[float] = None,
    refresh_threshold_source: Optional[str] = None,
    refresh_threshold_degraded: bool = False,
) -> Dict[str, Any]:
    return {
        "attempted": True,
        "refreshed": False,
        "skipped": False,
        "auth_file": str(auth_file),
        "account_id": account_id,
        "health_status": health_status,
        "expires_at": expires_at,
        "issued_lifetime_seconds": issued_lifetime_seconds,
        "auth_degraded": auth_degraded,
        "refresh_threshold_seconds": refresh_threshold_seconds,
        "refresh_threshold_source": refresh_threshold_source,
        "refresh_threshold_degraded": refresh_threshold_degraded,
        "error_class": error_class,
        "error_message": error_message,
    }


def refresh_codex_oauth_auth_file(
    auth_file: str | Path,
    *,
    buffer_seconds: Optional[int] = None,
    force: bool = False,
    lock_file: str | Path | None = None,
    token_endpoint: Optional[str] = None,
    client_id: Optional[str] = None,
    http_timeout_seconds: float = DEFAULT_CODEX_HTTP_TIMEOUT_SECONDS,
    credential_record: Optional[CodexOAuthCredentialRecord] = None,
    snapshot_reader: Optional[Callable[[CodexOAuthCredentialRecord], CodexOAuthCredentialSnapshot]] = None,
    on_token_endpoint_attempt: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    """Refresh a Codex OAuth auth file when it is near expiry or forced."""

    if credential_record is not None:
        resolved_auth_file = credential_record.auth_path
        resolved_lock_file = credential_record.lock_path
    else:
        resolved_auth_file = Path(auth_file).expanduser()
    if credential_record is None and lock_file is not None:
        resolved_lock_file = Path(lock_file).expanduser()
    elif credential_record is None:
        resolved_lock_file = resolved_auth_file.with_name(f"{resolved_auth_file.name}.lock")
    resolved_buffer_seconds = _resolve_buffer_seconds(buffer_seconds)
    issued_lifetime_seconds: Optional[float] = None
    threshold_seconds: Optional[float] = float(_resolve_buffer_seconds(buffer_seconds))
    threshold_source: Optional[str] = "fallback"
    threshold_degraded = True

    try:
        ensure_not_symlink_path(
            resolved_lock_file,
            role="Codex OAuth lock path",
        )
    except Exception as exc:
        return CodexOAuthRefreshSummary(
            attempted=True,
            refreshed=False,
            skipped=False,
            auth_file=str(resolved_auth_file),
            error_class=exc.__class__.__name__,
            error_message=_refresh_error_message(
                exc,
                credential_record=credential_record,
            ),
        ).as_dict()

    try:
        with _credential_file_lock(resolved_lock_file):
            if credential_record is not None:
                snapshot = (snapshot_reader or read_codex_oauth_snapshot_sync)(credential_record)
                auth_data = snapshot.copy_auth_data()
            else:
                _repair_credential_file_metadata(
                    resolved_auth_file,
                    resolved_lock_file,
                )
                auth_data = _read_auth_data(resolved_auth_file)
            if credential_record is not None:
                _repair_credential_file_metadata(
                    resolved_auth_file,
                    resolved_lock_file,
                )
            token_data = _get_token_data(auth_data)
            if credential_record is not None:
                (
                    issued_lifetime_seconds,
                    threshold_seconds,
                    threshold_source,
                    threshold_degraded,
                ) = _snapshot_refresh_metadata(snapshot, buffer_seconds=resolved_buffer_seconds)
            else:
                (
                    issued_lifetime_seconds,
                    threshold_seconds,
                    threshold_source,
                    threshold_degraded,
                ) = _token_refresh_metadata(
                    token_data,
                    buffer_seconds=resolved_buffer_seconds,
                )
            current_expires_at = _format_expires_at(
                snapshot.expires_at if credential_record is not None else _get_token_expiry(token_data)
            )
            current_account_id = (
                snapshot.account_id if credential_record is not None else _extract_account_id(token_data)
            )

            if not force and not _token_needs_refresh(
                token_data,
                buffer_seconds=resolved_buffer_seconds,
                refresh_threshold_seconds=threshold_seconds,
                shared_expires_at=(snapshot.expires_at if credential_record is not None else None),
            ):
                return CodexOAuthRefreshSummary(
                    attempted=False,
                    refreshed=False,
                    skipped=True,
                    auth_file=str(resolved_auth_file),
                    account_id=current_account_id,
                    expires_at=current_expires_at,
                    issued_lifetime_seconds=issued_lifetime_seconds,
                    auth_degraded=threshold_degraded,
                    refresh_threshold_seconds=threshold_seconds,
                    refresh_threshold_source=threshold_source,
                    refresh_threshold_degraded=threshold_degraded,
                ).as_dict()

            refreshed = _refresh_token_data(
                token_data,
                token_endpoint=token_endpoint,
                client_id=client_id,
                http_timeout_seconds=http_timeout_seconds,
                on_token_endpoint_attempt=on_token_endpoint_attempt,
            )
            _update_token_data(token_data, refreshed)
            if credential_record is not None:
                build_codex_oauth_credential_snapshot(
                    record=credential_record,
                    token_data=token_data,
                    auth_data=auth_data,
                )
            auth_data["last_refresh"] = datetime.now(timezone.utc).isoformat()
            _write_auth_data(resolved_auth_file, auth_data)
            return _published_refresh_summary(
                resolved_auth_file,
                expected_access_token=token_data["access_token"],
                credential_record=credential_record,
                snapshot_reader=snapshot_reader,
                buffer_seconds=resolved_buffer_seconds,
            ).as_dict()
    except Exception as exc:
        if credential_record is None and "token_data" in locals():
            try:
                (
                    issued_lifetime_seconds,
                    threshold_seconds,
                    threshold_source,
                    threshold_degraded,
                ) = _token_refresh_metadata(
                    token_data,
                    buffer_seconds=resolved_buffer_seconds,
                )
            except Exception:
                pass
        return CodexOAuthRefreshSummary(
            attempted=True,
            refreshed=False,
            skipped=False,
            auth_file=str(resolved_auth_file),
            issued_lifetime_seconds=issued_lifetime_seconds,
            auth_degraded=threshold_degraded,
            refresh_threshold_seconds=threshold_seconds,
            refresh_threshold_source=threshold_source,
            refresh_threshold_degraded=threshold_degraded,
            error_class=exc.__class__.__name__,
            error_message=_refresh_error_message(
                exc,
                credential_record=credential_record,
            ),
            error_hint=_extract_oauth_error_hint(exc),
        ).as_dict()


def _published_refresh_summary(
    auth_file: Path,
    *,
    expected_access_token: str,
    credential_record: Optional[CodexOAuthCredentialRecord],
    snapshot_reader: Optional[Callable[[CodexOAuthCredentialRecord], CodexOAuthCredentialSnapshot]],
    buffer_seconds: int,
) -> CodexOAuthRefreshSummary:
    """Verify publication and report only facts read from the resulting file."""
    if credential_record is not None:
        snapshot = (snapshot_reader or read_codex_oauth_snapshot_sync)(credential_record)
        token_data = snapshot.raw_token_data
        account_id = snapshot.account_id
        expires_at = snapshot.expires_at
        metadata = _snapshot_refresh_metadata(snapshot, buffer_seconds=buffer_seconds)
    else:
        token_data = _get_token_data(_read_auth_data(auth_file))
        account_id = _extract_account_id(token_data)
        expires_at = _get_token_expiry(token_data)
        metadata = _token_refresh_metadata(token_data, buffer_seconds=buffer_seconds)
    if token_data.get("access_token") != expected_access_token:
        raise CodexOAuthCredentialError("Codex OAuth published credential differs from refresh result.")
    lifetime, threshold, source, degraded = metadata
    return CodexOAuthRefreshSummary(
        attempted=True,
        refreshed=True,
        skipped=False,
        auth_file=str(auth_file),
        account_id=account_id,
        expires_at=_format_expires_at(expires_at),
        issued_lifetime_seconds=lifetime,
        auth_degraded=degraded,
        refresh_threshold_seconds=threshold,
        refresh_threshold_source=source,
        refresh_threshold_degraded=degraded,
    )


def inspect_codex_oauth_refresh_eligibility(
    auth_file: str | Path,
    *,
    buffer_seconds: Optional[int] = None,
    now: Optional[Callable[[], float | datetime]] = None,
    poll_interval_seconds: float = 300.0,
    credential_record: Optional[CodexOAuthCredentialRecord] = None,
    snapshot_reader: Optional[Callable[[CodexOAuthCredentialRecord], CodexOAuthCredentialSnapshot]] = None,
) -> Dict[str, Any]:
    """Inspect one Codex OAuth file without locks, writes, or HTTP."""
    resolved_auth_file = Path(auth_file).expanduser()
    observed_at = _resolve_wall_timestamp(now)
    try:
        if credential_record is not None:
            snapshot = (snapshot_reader or read_codex_oauth_snapshot_sync)(credential_record)
            access_token = snapshot.access_token
            expires_at = snapshot.expires_at
            (
                issued_lifetime_seconds,
                threshold_seconds,
                threshold_source,
                threshold_degraded,
            ) = _snapshot_refresh_metadata(snapshot, buffer_seconds=buffer_seconds)
        else:
            token_data = _get_token_data(_read_auth_data(resolved_auth_file))
            access_token = _clean_string(token_data.get("access_token"))
            if access_token is None:
                raise ValueError("Codex OAuth credential is missing access_token.")
            (
                issued_lifetime_seconds,
                threshold_seconds,
                threshold_source,
                threshold_degraded,
            ) = _token_refresh_metadata(
                token_data,
                buffer_seconds=buffer_seconds,
            )
            expires_at = _get_token_expiry(token_data)
        if codex_oauth_access_token_rejected(access_token):
            return _eligibility_summary(
                observed_at=observed_at,
                expires_at=datetime.fromtimestamp(expires_at, timezone.utc) if expires_at is not None else None,
                refresh_due_at=observed_at,
                next_refresh_check_at=observed_at + timedelta(seconds=max(1.0, poll_interval_seconds)),
                eligible=True,
                credential_health="revoked",
                usable=False,
                error_class="CredentialRevokedError",
                error_message="OpenAI rejected the Codex OAuth access token.",
                issued_lifetime_seconds=issued_lifetime_seconds,
                refresh_threshold_seconds=threshold_seconds,
                refresh_threshold_source=threshold_source,
                refresh_threshold_degraded=threshold_degraded,
            )
        if expires_at is None:
            return _eligibility_summary(
                observed_at=observed_at,
                expires_at=None,
                refresh_due_at=None,
                next_refresh_check_at=observed_at + timedelta(seconds=max(1.0, poll_interval_seconds)),
                eligible=True,
                credential_health="degraded",
                usable=True,
                error_class="CredentialExpiryUnavailable",
                error_message="Codex OAuth credential expiry is unavailable.",
                issued_lifetime_seconds=issued_lifetime_seconds,
                refresh_threshold_seconds=threshold_seconds,
                refresh_threshold_source=threshold_source,
                refresh_threshold_degraded=threshold_degraded,
            )
        expires_at_datetime = datetime.fromtimestamp(expires_at, timezone.utc)
        refresh_due_at = expires_at_datetime - timedelta(seconds=threshold_seconds)
        return _eligibility_summary(
            observed_at=observed_at,
            expires_at=expires_at_datetime,
            refresh_due_at=refresh_due_at,
            next_refresh_check_at=(
                refresh_due_at
                if observed_at < refresh_due_at
                else observed_at + timedelta(seconds=max(1.0, poll_interval_seconds))
            ),
            eligible=observed_at >= refresh_due_at,
            credential_health=("expired" if expires_at_datetime <= observed_at else "fresh"),
            usable=expires_at_datetime > observed_at,
            issued_lifetime_seconds=issued_lifetime_seconds,
            refresh_threshold_seconds=threshold_seconds,
            refresh_threshold_source=threshold_source,
            refresh_threshold_degraded=threshold_degraded,
        )
    except Exception as exc:
        return _eligibility_summary(
            observed_at=observed_at,
            expires_at=None,
            refresh_due_at=None,
            next_refresh_check_at=observed_at + timedelta(seconds=max(1.0, poll_interval_seconds)),
            eligible=True,
            credential_health="malformed",
            usable=False,
            error_class=exc.__class__.__name__,
            error_message="Codex OAuth eligibility inspection failed.",
            issued_lifetime_seconds=None,
            refresh_threshold_seconds=float(_resolve_buffer_seconds(buffer_seconds)),
            refresh_threshold_source="fallback",
            refresh_threshold_degraded=True,
        )


def _eligibility_summary(
    *,
    observed_at: datetime,
    expires_at: Optional[datetime],
    refresh_due_at: Optional[datetime],
    next_refresh_check_at: datetime,
    eligible: bool,
    credential_health: str,
    usable: bool,
    error_class: Optional[str] = None,
    error_message: Optional[str] = None,
    issued_lifetime_seconds: Optional[float] = None,
    refresh_threshold_seconds: Optional[float] = None,
    refresh_threshold_source: Optional[str] = None,
    refresh_threshold_degraded: bool = False,
) -> Dict[str, Any]:
    return {
        "eligibility_checked_at": _format_expires_at(observed_at.timestamp()),
        "expires_at": _format_expires_at(expires_at.timestamp() if expires_at is not None else None),
        "refresh_due_at": _format_expires_at(refresh_due_at.timestamp() if refresh_due_at is not None else None),
        "next_refresh_check_at": _format_expires_at(next_refresh_check_at.timestamp()),
        "eligible": eligible,
        "credential_health": credential_health,
        "usable": usable,
        "error_class": error_class,
        "error_message": error_message,
        "issued_lifetime_seconds": issued_lifetime_seconds,
        "refresh_threshold_seconds": refresh_threshold_seconds,
        "refresh_threshold_source": refresh_threshold_source,
        "refresh_threshold_degraded": refresh_threshold_degraded,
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


def refresh_codex_oauth_inventory_record(
    record: CodexOAuthCredentialRecord,
    *,
    buffer_seconds: Optional[int] = None,
    force: bool = False,
    token_endpoint: Optional[str] = None,
    client_id: Optional[str] = None,
    http_timeout_seconds: float = DEFAULT_CODEX_HTTP_TIMEOUT_SECONDS,
    on_token_endpoint_attempt: Optional[Callable[[], None]] = None,
    snapshot_reader: Optional[Callable[[CodexOAuthCredentialRecord], CodexOAuthCredentialSnapshot]] = None,
) -> Dict[str, Any]:
    """Refresh one explicit inventory record and return only safe identity."""
    if not record.enabled:
        return {
            "attempted": False,
            "refreshed": False,
            "skipped": True,
            "account_label": record.label,
            "account_hash": record.expected_account_hash,
            "expires_at": None,
            "issued_lifetime_seconds": None,
            "auth_degraded": True,
            "refresh_threshold_seconds": float(_resolve_buffer_seconds(buffer_seconds)),
            "refresh_threshold_source": "fallback",
            "refresh_threshold_degraded": True,
            "error_class": "CredentialDisabled",
            "error_message": (f"Codex OAuth credential '{record.label}' is disabled."),
            "error_hint": None,
        }
    result = refresh_codex_oauth_auth_file(
        record.auth_path,
        buffer_seconds=buffer_seconds,
        force=force,
        lock_file=record.lock_path,
        token_endpoint=token_endpoint,
        client_id=client_id,
        http_timeout_seconds=http_timeout_seconds,
        credential_record=record,
        snapshot_reader=snapshot_reader,
        on_token_endpoint_attempt=on_token_endpoint_attempt,
    )
    return {
        "attempted": result["attempted"],
        "refreshed": result["refreshed"],
        "skipped": result["skipped"],
        "account_label": record.label,
        "account_hash": record.expected_account_hash,
        "expires_at": result["expires_at"],
        "issued_lifetime_seconds": result["issued_lifetime_seconds"],
        "auth_degraded": result["auth_degraded"],
        "refresh_threshold_seconds": result["refresh_threshold_seconds"],
        "refresh_threshold_source": result["refresh_threshold_source"],
        "refresh_threshold_degraded": result["refresh_threshold_degraded"],
        "error_class": result["error_class"],
        "error_message": result["error_message"],
        "error_hint": result["error_hint"],
    }


def _refresh_error_message(
    exc: Exception,
    *,
    credential_record: Optional[CodexOAuthCredentialRecord],
) -> str:
    if credential_record is None:
        return _sanitize_error_message(str(exc))
    if isinstance(exc, CodexOAuthIdentityMismatchError):
        return str(exc)
    return f"Codex OAuth credential '{credential_record.label}' refresh failed."


def _resolve_buffer_seconds(buffer_seconds: Optional[int]) -> int:
    if buffer_seconds is not None:
        return max(0, int(buffer_seconds))
    raw_value = os.getenv("AAWM_CODEX_OAUTH_REFRESH_BUFFER_SECONDS")
    if raw_value is None or not raw_value.strip():
        return DEFAULT_CODEX_REFRESH_BUFFER_SECONDS
    try:
        return max(0, int(raw_value))
    except ValueError:
        return DEFAULT_CODEX_REFRESH_BUFFER_SECONDS


@contextmanager
def _credential_file_lock(lock_path: Path) -> Iterator[None]:
    """Delegate to shared nonblocking, fail-closed credential_file_lock."""
    with credential_file_lock(lock_path):
        yield


def _snapshot_credential_file_metadata(
    auth_path: Path,
) -> CredentialFileMetadata:
    return snapshot_credential_file_metadata(
        auth_path,
        default_mode=DEFAULT_CODEX_AUTH_FILE_MODE,
        refuse_symlink=True,
    )


def _resolve_credential_file_metadata(auth_path: Path) -> CredentialFileMetadata:
    """Resolve ownership/mode for ``auth_path`` via shared helpers.

    Snapshot goes through ``_snapshot_credential_file_metadata`` so tests and
    monkeypatches of the thin local wrapper remain effective.
    """
    return resolve_credential_file_metadata(
        auth_path,
        default_mode=DEFAULT_CODEX_AUTH_FILE_MODE,
        mode_env="AAWM_CODEX_AUTH_FILE_MODE",
        uid_env="AAWM_CODEX_AUTH_FILE_UID",
        gid_env="AAWM_CODEX_AUTH_FILE_GID",
        base_metadata=_snapshot_credential_file_metadata(auth_path),
        refuse_symlink=True,
    )


def _apply_credential_file_metadata(
    target_path: Path,
    metadata: CredentialFileMetadata,
) -> None:
    apply_credential_file_metadata(
        target_path,
        metadata,
        default_mode=DEFAULT_CODEX_AUTH_FILE_MODE,
        refuse_symlink=True,
    )


def _repair_credential_file_metadata(
    auth_path: Path,
    lock_path: Path,
) -> None:
    metadata = _resolve_credential_file_metadata(auth_path)
    for path in (auth_path, lock_path):
        if path == lock_path and not path.exists():
            continue
        current = _snapshot_credential_file_metadata(path)
        if not stat.S_ISREG(path.lstat().st_mode):
            raise CodexOAuthCredentialError("Codex OAuth metadata repair requires a regular file.")
        if (
            current.mode == metadata.mode
            and (metadata.uid is None or current.uid == metadata.uid)
            and (metadata.gid is None or current.gid == metadata.gid)
        ):
            continue
        _apply_credential_file_metadata(path, metadata)


def _read_auth_data(auth_path: Path) -> Dict[str, Any]:
    payload, _identity = read_codex_oauth_auth_payload(auth_path)
    return payload


def _get_token_data(auth_data: MutableMapping[str, Any]) -> MutableMapping[str, Any]:
    """Return the mutable token container from an auth payload.

    When a ``tokens`` key is present it must be a dict; a non-dict value is a
    schema error (partial write / corruption), not a cue to fall back to the
    top-level object.
    """
    if "tokens" not in auth_data:
        return auth_data
    token_data = auth_data.get("tokens")
    if isinstance(token_data, dict):
        return token_data
    raise ValueError("Codex OAuth auth file field 'tokens' must be a JSON object when present.")


def _decode_jwt_claims_without_validation(token: str) -> Dict[str, Any]:
    try:
        parts = token.split(".")
        if len(parts) < 2:
            return {}
        payload_b64 = parts[1]
        payload_b64 += "=" * (-len(payload_b64) % 4)
        decoded = json.loads(base64.urlsafe_b64decode(payload_b64).decode("utf-8"))
        return decoded if isinstance(decoded, dict) else {}
    except Exception:
        return {}


def _jwt_time_claims(access_token: Any) -> Optional[Tuple[float, float]]:
    if not isinstance(access_token, str) or not access_token.strip():
        return None
    if len(access_token.split(".")) != 3:
        return None
    claims = _decode_jwt_claims_without_validation(access_token)
    issued_at = _as_finite_number(claims.get("iat"))
    expires_at = _as_finite_number(claims.get("exp"))
    if issued_at is None or expires_at is None or expires_at <= issued_at:
        return None
    return issued_at, expires_at


def _get_token_expiry(token_data: Mapping[str, Any]) -> Optional[float]:
    return get_codex_oauth_token_expiry(token_data)


def _format_expires_at(expires_at: Optional[float]) -> Optional[str]:
    if expires_at is None:
        return None
    try:
        return datetime.fromtimestamp(float(expires_at), timezone.utc).isoformat().replace("+00:00", "Z")
    except (OSError, OverflowError, ValueError):
        return None


def _token_needs_refresh(
    token_data: Mapping[str, Any],
    *,
    buffer_seconds: int,
    refresh_threshold_seconds: Optional[float] = None,
    shared_expires_at: Optional[float] = None,
) -> bool:
    """Return True when the token should be refreshed.

    Managed callers supply the snapshot threshold, including the age limit.
    Otherwise derive the threshold from the token lifetime and buffer.
    """
    access_token = _clean_string(token_data.get("access_token"))
    if access_token is None or codex_oauth_access_token_rejected(access_token):
        return True
    expires_at = shared_expires_at if shared_expires_at is not None else _get_token_expiry(token_data)
    if expires_at is None:
        return True
    if refresh_threshold_seconds is None:
        _lifetime, threshold, _source, _degraded = _token_refresh_metadata(
            token_data,
            buffer_seconds=buffer_seconds,
        )
    else:
        threshold = refresh_threshold_seconds
    return time.time() >= expires_at - max(0, threshold)


def _refresh_token_data(
    token_data: Mapping[str, Any],
    *,
    token_endpoint: Optional[str],
    client_id: Optional[str],
    http_timeout_seconds: float,
    on_token_endpoint_attempt: Optional[Callable[[], None]] = None,
) -> Mapping[str, Any]:
    refresh_token = _clean_string(token_data.get("refresh_token"))
    if refresh_token is None:
        raise ValueError("Codex OAuth access token is expired and the auth file does not " "contain a refresh_token.")

    payload = {
        "client_id": client_id or DEFAULT_CODEX_CLIENT_ID,
        "grant_type": "refresh_token",
        "refresh_token": refresh_token,
        "scope": "openid profile email",
    }
    request = urllib_request.Request(
        token_endpoint or DEFAULT_CODEX_OAUTH_TOKEN_ENDPOINT,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "content-type": "application/json",
            "accept": "application/json",
        },
        method="POST",
    )
    try:
        if on_token_endpoint_attempt is not None:
            on_token_endpoint_attempt()
        with urllib_request.urlopen(
            request,
            timeout=http_timeout_seconds,
        ) as response:
            body = response.read()
    except urllib_error.HTTPError as exc:
        try:
            error_body = exc.read().decode("utf-8", errors="replace")
        except Exception:
            error_body = ""
        hint = _extract_oauth_error_hint(error_body)
        message = f"Codex OAuth refresh failed with HTTP {exc.code}"
        if hint:
            message += f": {hint}"
        elif exc.reason:
            message += f": {exc.reason}"
        raise ValueError(message) from exc
    except urllib_error.URLError as exc:
        raise ValueError(f"Codex OAuth refresh failed: {_sanitize_error_message(str(exc.reason))}") from exc

    try:
        refreshed = json.loads(body.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("Codex OAuth refresh response was not valid JSON.") from exc
    if not isinstance(refreshed, Mapping):
        raise ValueError("Codex OAuth refresh response must contain a JSON object.")
    if _clean_string(refreshed.get("access_token")) is None:
        raise ValueError("Codex OAuth refresh response did not contain an access_token.")
    return refreshed


def _update_token_data(
    token_data: MutableMapping[str, Any],
    refreshed: Mapping[str, Any],
    *,
    now: Optional[Callable[[], float]] = None,
) -> None:
    access_token = _clean_string(refreshed.get("access_token"))
    if access_token is None:
        raise ValueError("Codex OAuth refresh response did not contain an access_token.")

    refresh_token = _clean_string(refreshed.get("refresh_token")) or _clean_string(token_data.get("refresh_token"))
    token_data["access_token"] = access_token
    if refresh_token is not None:
        token_data["refresh_token"] = refresh_token

    id_token = _clean_string(refreshed.get("id_token"))
    if id_token is not None:
        token_data["id_token"] = id_token

    obtained_at = _as_finite_number(now() if now is not None else time.time())
    if obtained_at is None:
        obtained_at = time.time()
    token_data["obtained_at"] = _json_number(obtained_at)
    token_data.pop("issued_at", None)
    token_data.pop("refreshed_at", None)

    expires_in = _as_finite_number(refreshed.get("expires_in"))
    jwt_claims = _jwt_time_claims(access_token)
    jwt_expires_at = jwt_claims[1] if jwt_claims is not None else _get_token_expiry({"access_token": access_token})
    response_expires_at = _timestamp_seconds(refreshed.get("expires_at"))
    if expires_in is not None and expires_in > 0:
        token_data["expires_in"] = _json_number(expires_in)
        expires_at = obtained_at + expires_in
    elif jwt_expires_at is not None:
        token_data["expires_in"] = None
        expires_at = jwt_expires_at
    elif response_expires_at is not None:
        token_data["expires_in"] = None
        expires_at = response_expires_at
    else:
        token_data["expires_in"] = None
        expires_at = None
    if expires_at is not None and math.isfinite(expires_at):
        token_data["expires_at"] = _json_number(expires_at)
    else:
        token_data["expires_at"] = None

    account_id = _extract_account_id_from_tokens(
        id_token=_clean_string(token_data.get("id_token")),
        access_token=access_token,
    ) or _clean_string(token_data.get("account_id"))
    if account_id is not None:
        token_data["account_id"] = account_id


def _write_auth_data(auth_path: Path, auth_data: Mapping[str, Any]) -> None:
    try:
        # Shared one-shot path: exclusive private temp, symlink refusal, metadata
        # apply on temp, atomic publish, and failed-temp cleanup. Symlink targets
        # are refused both when resolving metadata and when publishing.
        metadata = _resolve_credential_file_metadata(auth_path)
        payload = json.dumps(auth_data, indent=2) + "\n"
        write_and_publish_private_text(
            auth_path,
            payload,
            metadata=metadata,
            default_mode=DEFAULT_CODEX_AUTH_FILE_MODE,
            mkdir_parents=True,
        )
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError(f"Failed to persist refreshed Codex OAuth auth data: {exc}") from exc


def _extract_account_id(token_data: Mapping[str, Any]) -> Optional[str]:
    account_id = _clean_string(token_data.get("account_id"))
    if account_id is not None:
        return account_id
    return _extract_account_id_from_tokens(
        id_token=_clean_string(token_data.get("id_token")),
        access_token=_clean_string(token_data.get("access_token")),
    )


def _extract_account_id_from_tokens(
    *,
    id_token: Optional[str],
    access_token: Optional[str],
) -> Optional[str]:
    for key in ("id_token", "access_token"):
        token = id_token if key == "id_token" else access_token
        if token is None:
            continue
        claims = _decode_jwt_claims_without_validation(token)
        auth_claims = claims.get("https://api.openai.com/auth")
        if isinstance(auth_claims, dict):
            account_id = _clean_string(auth_claims.get("chatgpt_account_id"))
            if account_id is not None:
                return account_id
    return None


def _clean_string(value: Any) -> Optional[str]:
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    return None


def _extract_oauth_error_hint(response_body: Any) -> Optional[str]:
    if isinstance(response_body, BaseException):
        text = str(response_body)
        try:
            payload = json.loads(text)
        except (TypeError, json.JSONDecodeError):
            return None
    else:
        try:
            payload = json.loads(response_body)
        except (TypeError, json.JSONDecodeError):
            return None
    if not isinstance(payload, dict):
        return None
    for key in ("error", "error_description", "message"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return _sanitize_error_message(value.strip())
    return None


def _parse_obtained_at(token_data: Mapping[str, Any]) -> Optional[float]:
    """Parse a durable obtained_at timestamp from credential metadata."""
    return _first_timestamp_seconds(
        token_data.get("issued_at"),
        token_data.get("obtained_at"),
        token_data.get("refreshed_at"),
    )


def _first_timestamp_seconds(*values: Any) -> Optional[float]:
    for value in values:
        timestamp = _timestamp_seconds(value)
        if timestamp is not None:
            return timestamp
    return None


def _timestamp_seconds(value: Any) -> Optional[float]:
    numeric = _as_finite_number(value)
    if numeric is not None:
        return numeric
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        timestamp = value.astimezone(timezone.utc).timestamp()
        return timestamp if math.isfinite(timestamp) else None
    if not isinstance(value, str) or not value.strip():
        return None
    normalized = value.strip()
    try:
        numeric = float(normalized)
    except ValueError:
        pass
    else:
        return numeric if math.isfinite(numeric) else None
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    timestamp = parsed.astimezone(timezone.utc).timestamp()
    return timestamp if math.isfinite(timestamp) else None


def _as_finite_number(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _json_number(value: float) -> int | float:
    return int(value) if value.is_integer() else value


def _sanitize_error_message(message: str, *, limit: int = 500) -> str:
    """Redact secret *values* keyed by known field names (not just the labels)."""
    return sanitize_credential_error_message(message, limit=limit)
