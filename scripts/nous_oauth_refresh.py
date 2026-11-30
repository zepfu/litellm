#!/usr/bin/env python3
"""Refresh the Hermes Nous Portal OAuth credential for the provider-status sidecar.

Sidecar-only writer. LiteLLM request handling must never import this to mutate
``~/.hermes/auth.json``. Lock path follows Hermes-native
``Path.with_suffix(".lock")`` (``auth.json`` -> ``auth.lock``).
Auth-file selection uses the shared Hermes Nous resolver.
"""

from __future__ import annotations

import base64
import json
import math
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, MutableMapping, Optional
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request

from litellm.secret_managers.credential_error_sanitizer import (
    DEFAULT_SECRET_FIELD_NAMES,
    sanitize_credential_error_message,
)
from litellm.secret_managers.credential_file_lock import credential_file_lock
from litellm.secret_managers.credential_file_metadata import (
    CredentialFileMetadata,
    apply_credential_file_metadata,
    resolve_credential_file_metadata,
    snapshot_credential_file_metadata,
)
from litellm.secret_managers.credential_file_write import write_and_publish_private_text
from litellm.secret_managers.hermes_nous_auth import (
    resolve_hermes_nous_auth_resolution,
)

# Portable ~ defaults (expanded via Path.expanduser at use sites).
DEFAULT_NOUS_OAUTH_AUTH_FILE = "~/.hermes/auth.json"
DEFAULT_NOUS_OAUTH_LOCK_FILE = "~/.hermes/auth.lock"
DEFAULT_NOUS_OAUTH_PORTAL_BASE_URL = "https://portal.nousresearch.com"
DEFAULT_NOUS_OAUTH_TOKEN_ENDPOINT = "https://portal.nousresearch.com/api/oauth/token"
DEFAULT_NOUS_OAUTH_CLIENT_ID = "hermes-cli"
DEFAULT_NOUS_OAUTH_SCOPE = "inference:invoke"
DEFAULT_NOUS_OAUTH_REFRESH_MIN_SECONDS = 300
DEFAULT_NOUS_OAUTH_DEGRADED_LIFETIME_SECONDS = 300
DEFAULT_NOUS_OAUTH_REFRESH_INTERVAL_SECONDS = 300
DEFAULT_NOUS_OAUTH_HTTP_TIMEOUT_SECONDS = 30.0
DEFAULT_NOUS_OAUTH_AUTH_FILE_MODE = 0o600
DEFAULT_NOUS_OAUTH_FORCE_REFRESH = False
DEFAULT_NOUS_OAUTH_ERROR_MESSAGE_LIMIT = 500
# Reject a known expiry this many seconds before the wall clock. The bound
# covers ordinary client/server skew without treating a missing expiry as expired.
DEFAULT_NOUS_OAUTH_EXPIRY_SKEW_SECONDS = 60
NOUS_REFRESH_TOKEN_HEADER = "x-nous-refresh-token"
_ACCESS_TOKEN_HEALTHY = "healthy"
_ACCESS_TOKEN_EXPIRED = "expired"
_ACCESS_TOKEN_MISSING = "missing"
_ACCESS_TOKEN_MALFORMED = "malformed"
_AGENT_KEY_HEALTHY = "healthy"
_AGENT_KEY_EXPIRED = "expired"
_AGENT_KEY_MISSING = "missing"
_AGENT_KEY_MALFORMED = "malformed"
_EXPIRY_CONFIDENCE_KNOWN = "known"
_EXPIRY_CONFIDENCE_UNKNOWN = "unknown"
_EXPIRY_CONFIDENCE_DEGRADED = "degraded"


def resolve_nous_oauth_auth_path(
    explicit_auth_file: str | Path | None = None,
) -> tuple[str, str]:
    """Return the shared Nous auth path and source label."""

    resolution = resolve_hermes_nous_auth_resolution(explicit_auth_file)
    return resolution.path, resolution.source


_SECRET_FIELD_NAMES = DEFAULT_SECRET_FIELD_NAMES
_TOKEN_PATH = "/api/oauth/token"
_LIFETIME_SOURCE_FIELD = "expires_in_source"
_LIFETIME_SOURCE_PROVIDER = "provider"
_LIFETIME_SOURCE_JWT = "jwt"
_LIFETIME_SOURCE_PERSISTED = "persisted"
_LIFETIME_SOURCE_DEGRADED = "degraded_fallback"
_LIFETIME_SOURCES = {
    _LIFETIME_SOURCE_PROVIDER,
    _LIFETIME_SOURCE_JWT,
    _LIFETIME_SOURCE_PERSISTED,
    _LIFETIME_SOURCE_DEGRADED,
}


def _issued_lifetime_seconds(
    *,
    expires_in: Any = None,
    access_token: Optional[str] = None,
) -> Optional[float]:
    """Derive issued access-token lifetime from provider metadata.

    Priority order: provider expires_in; validated JWT iat/exp.
    Returns None when no usable lifetime metadata is available.
    """
    lifetime, _source, _degraded = _issued_lifetime_metadata(
        expires_in=expires_in,
        access_token=access_token,
    )
    return lifetime


def _issued_lifetime_metadata(
    *,
    expires_in: Any = None,
    access_token: Optional[str] = None,
    obtained_at: Any = None,
    refreshed_at: Any = None,
    expires_at: Any = None,
    persisted_source: Optional[str] = None,
    fallback_seconds: Optional[float] = None,
) -> tuple[Optional[float], Optional[str], bool]:
    """Resolve lifetime and its provenance without treating fallback as measured."""
    provider_lifetime = _as_finite_number(expires_in)
    if provider_lifetime is not None and provider_lifetime > 0:
        return provider_lifetime, _LIFETIME_SOURCE_PROVIDER, False

    jwt_lifetime = _validated_access_token_jwt_lifetime(access_token)
    if jwt_lifetime is not None:
        return jwt_lifetime, _LIFETIME_SOURCE_JWT, False

    persisted_lifetime = _persisted_lifetime_seconds(
        obtained_at=obtained_at,
        refreshed_at=refreshed_at,
        expires_at=expires_at,
    )
    if persisted_lifetime is not None:
        if persisted_source == _LIFETIME_SOURCE_DEGRADED:
            return persisted_lifetime, _LIFETIME_SOURCE_DEGRADED, True
        return persisted_lifetime, _LIFETIME_SOURCE_PERSISTED, False

    fallback = _as_finite_number(fallback_seconds)
    if fallback is not None and fallback > 0:
        return fallback, _LIFETIME_SOURCE_DEGRADED, True
    return None, None, False


def _validated_access_token_jwt_lifetime(
    access_token: Optional[str],
) -> Optional[float]:
    if not isinstance(access_token, str):
        return None
    parts = access_token.split(".")
    if len(parts) != 3 or any(not part for part in parts):
        return None
    try:
        payload_b64 = parts[1] + "=" * (-len(parts[1]) % 4)
        payload = base64.b64decode(
            payload_b64.encode("ascii"),
            altchars=b"-_",
            validate=True,
        )
        claims = json.loads(payload.decode("utf-8"))
    except (UnicodeError, ValueError, json.JSONDecodeError):
        return None
    if not isinstance(claims, Mapping):
        return None

    iat = _jwt_numeric_claim(claims.get("iat"))
    exp = _jwt_numeric_claim(claims.get("exp"))
    if iat is None or exp is None:
        return None
    lifetime = exp - iat
    if lifetime <= 0 or not math.isfinite(lifetime):
        return None
    return lifetime


def _jwt_numeric_claim(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _proportional_refresh_threshold_seconds(
    lifetime: float, *, min_seconds: float
) -> float:
    """Lead time strictly inside a known positive lifetime.

    Use the larger of the absolute floor and half the lifetime when the floor
    is already inside the lifetime, so a long lease does not refresh later
    than that floor. Otherwise use half the lifetime. A short or degraded
    lease, including the 300-second fallback, then becomes due around its
    midpoint instead of at issuance.
    """
    half_lifetime = lifetime * 0.5
    floor = float(min_seconds)
    if math.isfinite(floor) and 0.0 < floor < lifetime:
        return max(floor, half_lifetime)
    return half_lifetime


def _refresh_threshold_seconds(
    *,
    expires_in: Any = None,
    access_token: Optional[str] = None,
    min_seconds: float = DEFAULT_NOUS_OAUTH_REFRESH_MIN_SECONDS,
) -> float:
    """Return a refresh lead time for the issued lifetime.

    Unknown or non-positive lifetimes keep the absolute floor. A known
    positive lifetime uses a proportional lead time strictly inside that
    lifetime.
    """
    lifetime = _issued_lifetime_seconds(
        expires_in=expires_in,
        access_token=access_token,
    )
    if lifetime is None or lifetime <= 0 or not math.isfinite(lifetime):
        return float(min_seconds)
    return _proportional_refresh_threshold_seconds(lifetime, min_seconds=min_seconds)


@dataclass(frozen=True)
class NousOAuthRefreshSummary:
    attempted: bool
    refreshed: bool
    skipped: bool
    auth_file: str
    scope: str = DEFAULT_NOUS_OAUTH_SCOPE
    expires_at: Optional[str] = None
    error_class: Optional[str] = None
    error_message: Optional[str] = None
    auth_degraded: bool = False
    lifetime_source: Optional[str] = None
    refresh_threshold_source: Optional[str] = None
    refresh_threshold_degraded: bool = False

    def as_dict(self) -> Dict[str, Any]:
        return {
            "attempted": self.attempted,
            "refreshed": self.refreshed,
            "skipped": self.skipped,
            "auth_file": self.auth_file,
            "scope": self.scope,
            "expires_at": self.expires_at,
            "error_class": self.error_class,
            "error_message": self.error_message,
            "auth_degraded": self.auth_degraded,
            "lifetime_source": self.lifetime_source,
            "refresh_threshold_source": self.refresh_threshold_source,
            "refresh_threshold_degraded": self.refresh_threshold_degraded,
        }


def inspect_nous_oauth_credential_health(
    auth_file: str | Path,
    *,
    scope: Optional[str] = None,
    credential_id: Optional[str] = None,
    account_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Read and classify Nous OAuth state without locks, writes, or HTTP."""
    resolved_auth_file = Path(auth_file).expanduser()
    resolved_scope = _resolve_scope(scope)
    try:
        payload = _read_credential_payload(resolved_auth_file)
        selection = _select_nous_record(
            payload,
            credential_id=credential_id,
            account_id=account_id,
        )
        record = selection.record
        flags = _credential_health_flags(record)
        expires_at = _earliest_expiry(record)
        _lifetime, lifetime_source, lifetime_degraded = _record_lifetime_metadata(
            record
        )
        access_expired = flags["access_token_health"] == _ACCESS_TOKEN_EXPIRED
        agent_only_expired = (
            flags["access_token_health"] == _ACCESS_TOKEN_MISSING
            and flags["agent_key_health"] == _AGENT_KEY_EXPIRED
        )
        if access_expired or agent_only_expired:
            return _health_summary(
                resolved_auth_file,
                resolved_scope,
                "expired",
                expires_at,
                error_class="CredentialExpiredError",
                error_message="Nous OAuth credential is expired.",
                auth_degraded=lifetime_degraded,
                lifetime_source=lifetime_source,
                health_flags=flags,
                selection=selection,
            )
        if flags["expiry_confidence"] == _EXPIRY_CONFIDENCE_UNKNOWN:
            return _health_summary(
                resolved_auth_file,
                resolved_scope,
                "degraded",
                error_class="CredentialExpiryUnavailable",
                error_message="Nous OAuth credential expires_at is missing or invalid.",
                auth_degraded=True,
                lifetime_source=lifetime_source or _LIFETIME_SOURCE_DEGRADED,
                health_flags=flags,
                selection=selection,
            )
        if (
            lifetime_degraded
            or flags["expiry_confidence"] == _EXPIRY_CONFIDENCE_DEGRADED
            or not flags["inference_usable"]
        ):
            return _health_summary(
                resolved_auth_file,
                resolved_scope,
                "degraded",
                expires_at,
                error_class="CredentialExpiryDegraded",
                error_message=(
                    "Nous OAuth credential expiry uses a degraded lifetime fallback."
                ),
                auth_degraded=True,
                lifetime_source=lifetime_source,
                health_flags=flags,
                selection=selection,
            )
        return _health_summary(
            resolved_auth_file,
            resolved_scope,
            "fresh",
            expires_at,
            lifetime_source=lifetime_source,
            health_flags=flags,
            selection=selection,
        )
    except Exception as exc:
        return _health_summary(
            resolved_auth_file,
            resolved_scope,
            "malformed",
            error_class=exc.__class__.__name__,
            error_message=_sanitize_error_message(str(exc)),
            auth_degraded=True,
        )


def inspect_nous_oauth_refresh_eligibility(
    auth_file: str | Path,
    *,
    buffer_seconds: int = DEFAULT_NOUS_OAUTH_REFRESH_MIN_SECONDS,
    now: Optional[Callable[[], datetime]] = None,
    poll_interval_seconds: float = 300.0,
    credential_id: Optional[str] = None,
    account_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Inspect Hermes Nous refresh eligibility without lock, write, or HTTP."""
    resolved_auth_file = Path(auth_file).expanduser()
    observed_at = _resolve_wall_now(now)
    try:
        payload = _read_credential_payload(resolved_auth_file)
        selection = _select_nous_record(
            payload,
            credential_id=credential_id,
            account_id=account_id,
        )
        record = selection.record
        flags = _credential_health_flags(record, now=observed_at)
        (
            threshold_seconds,
            threshold_source,
            threshold_degraded,
        ) = _refresh_threshold_metadata(
            record,
            min_seconds=buffer_seconds,
        )
        _lifetime, lifetime_source, lifetime_degraded = _record_lifetime_metadata(
            record
        )
        expires_at, expiry_unavailable = _earliest_expiry_with_status(record)
        identity = _credential_identity(resolved_auth_file, record, selection)
        auth_degraded = expiry_unavailable or lifetime_degraded
        refresh_possible = bool(flags["refresh_possible"])
        if expiry_unavailable or not refresh_possible:
            # Unknown expiry stays refreshable. It is not a proven refresh_due
            # timestamp, and it does not by itself reject inference.
            return _eligibility_summary(
                observed_at=observed_at,
                expires_at=None if expiry_unavailable else expires_at,
                refresh_due_at=None,
                next_refresh_check_at=observed_at
                + timedelta(seconds=max(1.0, poll_interval_seconds)),
                eligible=refresh_possible and expiry_unavailable,
                refresh_due=False,
                refresh_possible=refresh_possible,
                credential_health=(
                    "degraded"
                    if expiry_unavailable or not flags["inference_usable"]
                    else "expired"
                    if flags["access_token_health"] == _ACCESS_TOKEN_EXPIRED
                    else "fresh"
                ),
                health_flags=flags,
                selection=selection,
                error_class=(
                    "CredentialExpiryUnavailable" if expiry_unavailable else None
                ),
                error_message=(
                    "Nous OAuth credential expires_at is missing or invalid."
                    if expiry_unavailable
                    else None
                ),
                credential_identity=identity,
                refresh_threshold_seconds=threshold_seconds,
                auth_degraded=auth_degraded or expiry_unavailable,
                lifetime_source=lifetime_source or _LIFETIME_SOURCE_DEGRADED,
                refresh_threshold_source=threshold_source,
                refresh_threshold_degraded=threshold_degraded,
            )
        assert expires_at is not None
        refresh_due_at = expires_at - timedelta(seconds=threshold_seconds)
        refresh_due = observed_at >= refresh_due_at
        return _eligibility_summary(
            observed_at=observed_at,
            expires_at=expires_at,
            refresh_due_at=refresh_due_at,
            next_refresh_check_at=(
                refresh_due_at
                if observed_at < refresh_due_at
                else observed_at + timedelta(seconds=max(1.0, poll_interval_seconds))
            ),
            eligible=refresh_due,
            refresh_due=refresh_due,
            refresh_possible=True,
            credential_health=(
                "expired"
                if expires_at <= observed_at
                else "degraded"
                if auth_degraded
                else "fresh"
            ),
            health_flags=flags,
            selection=selection,
            credential_identity=identity,
            refresh_threshold_seconds=threshold_seconds,
            auth_degraded=auth_degraded,
            lifetime_source=lifetime_source,
            refresh_threshold_source=threshold_source,
            refresh_threshold_degraded=threshold_degraded,
        )
    except Exception as exc:
        return _eligibility_summary(
            observed_at=observed_at,
            expires_at=None,
            refresh_due_at=None,
            next_refresh_check_at=observed_at
            + timedelta(seconds=max(1.0, poll_interval_seconds)),
            eligible=False,
            refresh_due=False,
            refresh_possible=False,
            credential_health="malformed",
            error_class=exc.__class__.__name__,
            error_message=_sanitize_error_message(str(exc)),
            credential_identity=_credential_identity(resolved_auth_file),
            auth_degraded=True,
            lifetime_source=_LIFETIME_SOURCE_DEGRADED,
            refresh_threshold_source=_LIFETIME_SOURCE_DEGRADED,
            refresh_threshold_degraded=True,
        )


def refresh_nous_oauth_auth_file(
    auth_file: str | Path,
    *,
    buffer_seconds: Optional[int] = None,
    force: bool = False,
    lock_file: str | Path | None = None,
    http_timeout_seconds: float = DEFAULT_NOUS_OAUTH_HTTP_TIMEOUT_SECONDS,
    on_token_endpoint_attempt: Optional[Callable[[], None]] = None,
    credential_id: Optional[str] = None,
    account_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Refresh Hermes ``providers.nous`` / ``credential_pool.nous`` when due."""
    resolved_auth_file = Path(auth_file).expanduser()
    resolved_buffer_seconds = _resolve_buffer_seconds(buffer_seconds)
    resolved_lock_file = (
        Path(lock_file).expanduser()
        if lock_file is not None
        else _default_lock_path(resolved_auth_file)
    )
    current_scope = DEFAULT_NOUS_OAUTH_SCOPE
    current_expires_at: Optional[str] = None
    current_auth_degraded = False
    current_lifetime_source: Optional[str] = None
    current_refresh_threshold_source: Optional[str] = None
    current_refresh_threshold_degraded = False

    if not force:
        eligibility = inspect_nous_oauth_refresh_eligibility(
            resolved_auth_file,
            buffer_seconds=resolved_buffer_seconds,
            credential_id=credential_id,
            account_id=account_id,
        )
        if not eligibility.get("eligible"):
            return NousOAuthRefreshSummary(
                attempted=False,
                refreshed=False,
                skipped=True,
                auth_file=str(resolved_auth_file),
                scope=current_scope,
                expires_at=eligibility.get("expires_at"),
                auth_degraded=bool(eligibility.get("auth_degraded")),
                lifetime_source=eligibility.get("lifetime_source"),
                refresh_threshold_source=eligibility.get(
                    "refresh_threshold_source"
                ),
                refresh_threshold_degraded=bool(
                    eligibility.get("refresh_threshold_degraded")
                ),
            ).as_dict()

    try:
        with credential_file_lock(resolved_lock_file):
            payload = _read_credential_payload(resolved_auth_file)
            selection = _select_nous_record(
                payload,
                credential_id=credential_id,
                account_id=account_id,
            )
            record = selection.record
            current_scope = (
                _clean_oauth_string(record.get("scope")) or DEFAULT_NOUS_OAUTH_SCOPE
            )
            current_expires_at = _format_expires_at(_earliest_expiry(record))
            (
                _,
                current_lifetime_source,
                current_auth_degraded,
            ) = _record_lifetime_metadata(record)
            (
                _,
                current_refresh_threshold_source,
                current_refresh_threshold_degraded,
            ) = _refresh_threshold_metadata(record)
            if not force and not _credential_needs_refresh(
                record, buffer_seconds=resolved_buffer_seconds
            ):
                return NousOAuthRefreshSummary(
                    attempted=False,
                    refreshed=False,
                    skipped=True,
                    auth_file=str(resolved_auth_file),
                    scope=current_scope,
                    expires_at=current_expires_at,
                    auth_degraded=current_auth_degraded,
                    lifetime_source=current_lifetime_source,
                    refresh_threshold_source=current_refresh_threshold_source,
                    refresh_threshold_degraded=current_refresh_threshold_degraded,
                ).as_dict()

            refreshed = _refresh_credential_record(
                record,
                http_timeout_seconds=http_timeout_seconds,
                on_token_endpoint_attempt=on_token_endpoint_attempt,
            )
            _apply_refreshed_tokens(payload, selection, refreshed)
            _write_credential_payload(resolved_auth_file, payload)
            updated = selection.record
            (
                _,
                updated_lifetime_source,
                updated_auth_degraded,
            ) = _record_lifetime_metadata(updated)
            (
                _,
                updated_threshold_source,
                updated_threshold_degraded,
            ) = _refresh_threshold_metadata(updated)
            return NousOAuthRefreshSummary(
                attempted=True,
                refreshed=True,
                skipped=False,
                auth_file=str(resolved_auth_file),
                scope=_clean_oauth_string(updated.get("scope")) or current_scope,
                expires_at=_format_expires_at(_earliest_expiry(updated)),
                auth_degraded=updated_auth_degraded,
                lifetime_source=updated_lifetime_source,
                refresh_threshold_source=updated_threshold_source,
                refresh_threshold_degraded=updated_threshold_degraded,
            ).as_dict()
    except Exception as exc:
        error_class, error_message = _classify_oauth_error(exc)
        return NousOAuthRefreshSummary(
            attempted=True,
            refreshed=False,
            skipped=False,
            auth_file=str(resolved_auth_file),
            scope=current_scope,
            expires_at=current_expires_at,
            error_class=error_class,
            error_message=error_message,
            auth_degraded=current_auth_degraded,
            lifetime_source=current_lifetime_source,
            refresh_threshold_source=current_refresh_threshold_source,
            refresh_threshold_degraded=current_refresh_threshold_degraded,
        ).as_dict()


def _health_summary(
    auth_file: Path,
    scope: str,
    health_status: str,
    expires_at: Optional[datetime] = None,
    error_class: Optional[str] = None,
    error_message: Optional[str] = None,
    usable: bool = True,
    auth_degraded: bool = False,
    lifetime_source: Optional[str] = None,
    health_flags: Optional[Mapping[str, Any]] = None,
    selection: Optional["NousCredentialSelection"] = None,
) -> Dict[str, Any]:
    flags = dict(health_flags or {})
    inference_usable = (
        bool(flags["inference_usable"])
        if health_flags is not None
        else usable and health_status == "fresh"
    )
    summary: Dict[str, Any] = {
        "attempted": True,
        "refreshed": False,
        "skipped": False,
        "auth_file": str(auth_file),
        "scope": scope,
        "health_status": health_status,
        "expires_at": _format_expires_at(expires_at),
        "error_class": error_class,
        "error_message": error_message,
        "usable": inference_usable,
        "inference_usable": inference_usable,
        "refresh_possible": bool(flags.get("refresh_possible", False)),
        "access_token_health": flags.get("access_token_health", _ACCESS_TOKEN_MISSING),
        "agent_key_health": flags.get("agent_key_health", _AGENT_KEY_MISSING),
        "expiry_confidence": flags.get("expiry_confidence", _EXPIRY_CONFIDENCE_UNKNOWN),
        "auth_degraded": auth_degraded,
        "lifetime_source": lifetime_source,
    }
    if selection is not None:
        summary["credential_id"] = selection.credential_id
        summary["account_id"] = selection.account_id
        summary["collection"] = selection.collection
        summary["index"] = selection.index
    return summary


def _eligibility_summary(
    *,
    observed_at: datetime,
    expires_at: Optional[datetime],
    refresh_due_at: Optional[datetime],
    next_refresh_check_at: datetime,
    eligible: bool,
    credential_health: str,
    usable: Optional[bool] = None,
    error_class: Optional[str] = None,
    error_message: Optional[str] = None,
    credential_identity: Optional[str] = None,
    refresh_threshold_seconds: Optional[float] = None,
    auth_degraded: bool = False,
    lifetime_source: Optional[str] = None,
    refresh_threshold_source: Optional[str] = None,
    refresh_threshold_degraded: bool = False,
    refresh_due: Optional[bool] = None,
    refresh_possible: Optional[bool] = None,
    health_flags: Optional[Mapping[str, Any]] = None,
    selection: Optional["NousCredentialSelection"] = None,
) -> Dict[str, Any]:
    flags = dict(health_flags or {})
    inference_usable = bool(flags["inference_usable"]) if health_flags else bool(usable)
    resolved_refresh_possible = (
        bool(refresh_possible)
        if refresh_possible is not None
        else bool(flags.get("refresh_possible", False))
    )
    resolved_refresh_due = bool(eligible if refresh_due is None else refresh_due)
    summary: Dict[str, Any] = {
        "eligibility_checked_at": _format_expires_at(observed_at),
        "expires_at": _format_expires_at(expires_at),
        "refresh_due_at": _format_expires_at(refresh_due_at),
        "next_refresh_check_at": _format_expires_at(next_refresh_check_at),
        "eligible": eligible,
        "refresh_due": resolved_refresh_due,
        "refresh_possible": resolved_refresh_possible,
        "credential_health": credential_health,
        "usable": inference_usable,
        "inference_usable": inference_usable,
        "access_token_health": flags.get("access_token_health"),
        "agent_key_health": flags.get("agent_key_health"),
        "expiry_confidence": flags.get("expiry_confidence"),
        "error_class": error_class,
        "error_message": error_message,
        "credential_identity": credential_identity,
        "refresh_threshold_seconds": refresh_threshold_seconds,
        "auth_degraded": auth_degraded,
        "lifetime_source": lifetime_source,
        "refresh_threshold_source": refresh_threshold_source,
        "refresh_threshold_degraded": refresh_threshold_degraded,
    }
    if selection is not None:
        summary["credential_id"] = selection.credential_id
        summary["account_id"] = selection.account_id
        summary["collection"] = selection.collection
        summary["index"] = selection.index
    return summary


def _credential_identity(
    auth_path: Path,
    record: Optional[Mapping[str, Any]] = None,
    selection: Optional["NousCredentialSelection"] = None,
) -> Optional[str]:
    """Stable non-secret identity for a Hermes Nous slot.

    Used by the sidecar scheduler to skip spent-refresh-token replay until
    Hermes re-login replaces the file. Never includes access, refresh, or
    agent-key secret values.
    """
    try:
        stat_result = auth_path.lstat()
    except OSError:
        return None
    obtained_at = ""
    expires_at = ""
    agent_key_id = ""
    agent_key_expires_at = ""
    if isinstance(record, Mapping):
        obtained_at = str(record.get("obtained_at") or "")
        expires_at = str(record.get("expires_at") or "")
        agent_key_id = str(record.get("agent_key_id") or "")
        agent_key_expires_at = str(record.get("agent_key_expires_at") or "")
    location = ""
    if selection is not None:
        location = (
            f"collection={selection.collection};index={selection.index};"
            f"credential_id={selection.credential_id or ''};"
            f"account_id={selection.account_id or ''};"
        )
    return (
        f"{location}"
        f"mtime_ns={stat_result.st_mtime_ns};size={stat_result.st_size};"
        f"obtained_at={obtained_at};expires_at={expires_at};"
        f"agent_key_id={agent_key_id};agent_key_expires_at={agent_key_expires_at}"
    )


def _default_lock_path(auth_path: Path) -> Path:
    return auth_path.with_suffix(".lock")


def _resolve_wall_now(now: Optional[Callable[[], datetime]]) -> datetime:
    value = now() if now is not None else datetime.now(timezone.utc)
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _resolve_scope(scope: Optional[str]) -> str:
    if isinstance(scope, str) and scope.strip():
        return scope.strip()
    return DEFAULT_NOUS_OAUTH_SCOPE


def _resolve_buffer_seconds(buffer_seconds: Optional[int]) -> int:
    if buffer_seconds is not None:
        return max(0, int(buffer_seconds))
    raw_value = os.getenv("AAWM_NOUS_OAUTH_REFRESH_BUFFER_SECONDS")
    if raw_value is None or not raw_value.strip():
        return DEFAULT_NOUS_OAUTH_REFRESH_MIN_SECONDS
    try:
        return max(0, int(raw_value))
    except ValueError:
        return DEFAULT_NOUS_OAUTH_REFRESH_MIN_SECONDS


def _snapshot_credential_file_metadata(auth_path: Path) -> CredentialFileMetadata:
    return snapshot_credential_file_metadata(
        auth_path,
        default_mode=DEFAULT_NOUS_OAUTH_AUTH_FILE_MODE,
        refuse_symlink=True,
    )


def _resolve_credential_file_metadata(auth_path: Path) -> CredentialFileMetadata:
    return resolve_credential_file_metadata(
        auth_path,
        default_mode=DEFAULT_NOUS_OAUTH_AUTH_FILE_MODE,
        mode_env="AAWM_NOUS_OAUTH_AUTH_FILE_MODE",
        uid_env="AAWM_NOUS_OAUTH_AUTH_FILE_UID",
        gid_env="AAWM_NOUS_OAUTH_AUTH_FILE_GID",
        base_metadata=_snapshot_credential_file_metadata(auth_path),
        refuse_symlink=True,
    )


def _apply_credential_file_metadata(
    target_path: Path, metadata: CredentialFileMetadata
) -> None:
    apply_credential_file_metadata(
        target_path,
        metadata,
        default_mode=DEFAULT_NOUS_OAUTH_AUTH_FILE_MODE,
        refuse_symlink=True,
    )


def _read_credential_payload(auth_path: Path) -> Dict[str, Any]:
    try:
        with auth_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except FileNotFoundError as exc:
        raise ValueError(f"Nous OAuth auth file not found at {auth_path}.") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Nous OAuth auth file at {auth_path} is not valid JSON."
        ) from exc
    if not isinstance(payload, dict):
        raise ValueError("Nous OAuth auth file must contain a JSON object.")
    return payload


@dataclass(frozen=True)
class NousCredentialSelection:
    """One Nous credential and the exact document location that owns it.

    ``record`` is the live mapping inside the loaded document. Token writes
    must go through this descriptor so a sibling pool entry is not updated
    just because it also looks like a Nous credential.
    """

    collection: str
    index: Optional[int]
    credential_id: Optional[str]
    account_id: Optional[str]
    record: MutableMapping[str, Any]


class NousCredentialSelectionError(ValueError):
    """The document has no single credential for the requested identity."""


def _stable_credential_id(record: Mapping[str, Any]) -> Optional[str]:
    for key in ("id", "credential_id", "label"):
        value = _clean_oauth_string(record.get(key))
        if value is not None:
            return value
    return None


def _stable_account_id(record: Mapping[str, Any]) -> Optional[str]:
    for key in ("account_id", "account", "portal_account_id"):
        value = _clean_oauth_string(record.get(key))
        if value is not None:
            return value
    return None


def _iter_nous_records(
    payload: Mapping[str, Any],
) -> List[NousCredentialSelection]:
    """Yield every structured Nous slot without ranking them by refreshability."""

    found: List[NousCredentialSelection] = []
    providers = payload.get("providers")
    if isinstance(providers, Mapping):
        singleton = providers.get("nous")
        if isinstance(singleton, dict):
            found.append(
                NousCredentialSelection(
                    collection="providers.nous",
                    index=None,
                    credential_id=_stable_credential_id(singleton),
                    account_id=_stable_account_id(singleton),
                    record=singleton,
                )
            )
    pool = payload.get("credential_pool")
    if isinstance(pool, Mapping):
        entries = pool.get("nous")
        if isinstance(entries, dict):
            found.append(
                NousCredentialSelection(
                    collection="credential_pool.nous",
                    index=None,
                    credential_id=_stable_credential_id(entries),
                    account_id=_stable_account_id(entries),
                    record=entries,
                )
            )
        elif isinstance(entries, list):
            for index, entry in enumerate(entries):
                if isinstance(entry, dict):
                    found.append(
                        NousCredentialSelection(
                            collection="credential_pool.nous",
                            index=index,
                            credential_id=_stable_credential_id(entry),
                            account_id=_stable_account_id(entry),
                            record=entry,
                        )
                    )
    return found


def _selection_matches(
    selection: NousCredentialSelection,
    *,
    credential_id: Optional[str],
    account_id: Optional[str],
) -> bool:
    if credential_id is not None and selection.credential_id != credential_id:
        return False
    if account_id is not None and selection.account_id != account_id:
        return False
    return True


def _select_nous_record(
    payload: Mapping[str, Any],
    *,
    credential_id: Optional[str] = None,
    account_id: Optional[str] = None,
) -> NousCredentialSelection:
    """Bind refresh and health to one explicit Nous credential.

    An explicit id or account must match exactly. Without one, a document that
    names more than one account is ambiguous and is rejected. A single account
    uses ``providers.nous`` when that slot carries a non-whitespace token, and
    otherwise the sole pool record. A later refreshable pool entry never
    replaces an earlier non-refreshable one.
    """

    requested_credential = _clean_oauth_string(credential_id)
    requested_account = _clean_oauth_string(account_id)
    candidates = _iter_nous_records(payload)
    if requested_credential is not None or requested_account is not None:
        matches = [
            item
            for item in candidates
            if _selection_matches(
                item,
                credential_id=requested_credential,
                account_id=requested_account,
            )
        ]
        if not matches:
            raise NousCredentialSelectionError(
                "Hermes auth file does not contain the requested Nous credential."
            )
        credential_ids = {item.credential_id for item in matches}
        accounts = {item.account_id for item in matches if item.account_id}
        if len(credential_ids) > 1 or len(accounts) > 1:
            raise NousCredentialSelectionError(
                "Hermes auth file matches more than one Nous credential "
                "for the requested identity."
            )
        provider_matches = [
            item for item in matches if item.collection == "providers.nous"
        ]
        return provider_matches[0] if provider_matches else matches[0]

    accounts = {item.account_id for item in candidates if item.account_id}
    if len(accounts) > 1:
        raise NousCredentialSelectionError(
            "Hermes auth file contains multiple Nous accounts and no explicit selector."
        )

    def _inference_bearing(item: NousCredentialSelection) -> bool:
        record = item.record
        return (
            _clean_oauth_string(record.get("access_token")) is not None
            or _clean_oauth_string(record.get("agent_key")) is not None
        )

    substantive = [item for item in candidates if _record_has_substantive_field(item.record)]
    if not substantive:
        raise NousCredentialSelectionError(
            "Hermes auth file does not contain a usable providers.nous record."
        )
    provider_slots = [
        item
        for item in substantive
        if item.collection == "providers.nous" and _inference_bearing(item)
    ]
    if provider_slots:
        return provider_slots[0]
    pool_slots = [
        item for item in substantive if item.collection == "credential_pool.nous"
    ]
    if len(pool_slots) == 1:
        return pool_slots[0]
    if len(substantive) == 1:
        return substantive[0]
    raise NousCredentialSelectionError(
        "Hermes auth file contains multiple Nous pool credentials and no explicit selector."
    )


def _looks_like_nous_record(value: Mapping[str, Any]) -> bool:
    return _record_has_substantive_field(value)


def _record_has_substantive_field(record: Mapping[str, Any]) -> bool:
    return bool(
        _clean_oauth_string(record.get("refresh_token"))
        or _clean_oauth_string(record.get("access_token"))
        or _clean_oauth_string(record.get("agent_key"))
    )


def _record_usable(record: Mapping[str, Any]) -> bool:
    """Inference usability. A refresh token alone is not enough."""

    return bool(_credential_health_flags(record)["inference_usable"])


def _field_health(
    record: Mapping[str, Any],
    token_key: str,
    expiry_key: str,
    *,
    now: datetime,
    healthy: str,
    expired: str,
    missing: str,
) -> str:
    token = record.get(token_key)
    if isinstance(token, str) and not token.strip():
        return _ACCESS_TOKEN_MALFORMED if token_key == "access_token" else _AGENT_KEY_MALFORMED
    cleaned = _clean_oauth_string(token)
    if cleaned is None:
        if token not in (None, ""):
            return _ACCESS_TOKEN_MALFORMED if token_key == "access_token" else _AGENT_KEY_MALFORMED
        return missing
    expiry = _parse_expires_at(record.get(expiry_key)) if expiry_key else None
    raw_expiry = record.get(expiry_key)
    if raw_expiry not in (None, "") and expiry is None:
        return _ACCESS_TOKEN_MALFORMED if token_key == "access_token" else _AGENT_KEY_MALFORMED
    if expiry is not None and expiry <= now + timedelta(
        seconds=DEFAULT_NOUS_OAUTH_EXPIRY_SKEW_SECONDS
    ):
        return expired
    return healthy


def _credential_health_flags(
    record: Mapping[str, Any],
    *,
    now: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Independent inference, refresh, token, and expiry observations.

    Refreshability is true whenever a non-whitespace refresh token is present,
    including when the access token is missing or expired. Inference usability
    requires a non-expired access token or agent key and does not follow from
    refreshability.
    """

    observed_at = now or datetime.now(timezone.utc)
    if observed_at.tzinfo is None:
        observed_at = observed_at.replace(tzinfo=timezone.utc)
    access_health = _field_health(
        record,
        "access_token",
        "expires_at",
        now=observed_at,
        healthy=_ACCESS_TOKEN_HEALTHY,
        expired=_ACCESS_TOKEN_EXPIRED,
        missing=_ACCESS_TOKEN_MISSING,
    )
    agent_health = _field_health(
        record,
        "agent_key",
        "agent_key_expires_at",
        now=observed_at,
        healthy=_AGENT_KEY_HEALTHY,
        expired=_AGENT_KEY_EXPIRED,
        missing=_AGENT_KEY_MISSING,
    )
    refresh_token = record.get("refresh_token")
    if isinstance(refresh_token, str) and not refresh_token.strip():
        refresh_possible = False
        refresh_malformed = True
    else:
        refresh_possible = _clean_oauth_string(refresh_token) is not None
        refresh_malformed = refresh_token not in (None, "") and not refresh_possible
    expires_at, expiry_unavailable = _earliest_expiry_with_status(record)
    _lifetime, _source, lifetime_degraded = _record_lifetime_metadata(record)
    if expiry_unavailable:
        expiry_confidence = _EXPIRY_CONFIDENCE_UNKNOWN
    elif lifetime_degraded:
        expiry_confidence = _EXPIRY_CONFIDENCE_DEGRADED
    else:
        expiry_confidence = _EXPIRY_CONFIDENCE_KNOWN
    if refresh_malformed or access_health.endswith("malformed") or agent_health.endswith("malformed"):
        if expiry_confidence == _EXPIRY_CONFIDENCE_KNOWN and (
            access_health == _ACCESS_TOKEN_MALFORMED or agent_health == _AGENT_KEY_MALFORMED
        ):
            expiry_confidence = _EXPIRY_CONFIDENCE_DEGRADED
    inference_usable = (
        access_health == _ACCESS_TOKEN_HEALTHY or agent_health == _AGENT_KEY_HEALTHY
    )
    return {
        "inference_usable": inference_usable,
        "refresh_possible": refresh_possible,
        "refresh_due": _refresh_due(record, now=observed_at) if refresh_possible else False,
        "access_token_health": access_health,
        "agent_key_health": agent_health,
        "expiry_confidence": expiry_confidence,
        "expires_at": expires_at,
    }


def _refresh_due(
    record: Mapping[str, Any],
    *,
    now: datetime,
    buffer_seconds: int = DEFAULT_NOUS_OAUTH_REFRESH_MIN_SECONDS,
) -> bool:
    expires_at, unavailable = _earliest_expiry_with_status(record)
    if unavailable or expires_at is None:
        return False
    threshold, _source, _degraded = _refresh_threshold_metadata(
        record,
        min_seconds=buffer_seconds,
    )
    return now >= expires_at - timedelta(seconds=threshold)


def _access_token_known_expired(
    record: Mapping[str, Any],
    now: datetime,
) -> bool:
    """True only when structured expiry proves the access token is spent.

    A missing or unparseable expiry is unknown, not expired. Near-expiry uses
    the bounded skew so a token that the provider will already reject is not
    sent.
    """

    raw_expiry = record.get("expires_at")
    if raw_expiry in (None, ""):
        return False
    expires_at = _parse_expires_at(raw_expiry)
    if expires_at is None:
        return False
    return expires_at <= now + timedelta(seconds=DEFAULT_NOUS_OAUTH_EXPIRY_SKEW_SECONDS)


def _earliest_expiry(record: Mapping[str, Any]) -> Optional[datetime]:
    expires_at, unavailable = _earliest_expiry_with_status(record)
    if unavailable:
        return None
    return expires_at


def _earliest_expiry_with_status(
    record: Mapping[str, Any],
) -> tuple[Optional[datetime], bool]:
    access_raw = record.get("expires_at")
    agent_raw = record.get("agent_key_expires_at")
    access_missing = access_raw in (None, "")
    agent_missing = agent_raw in (None, "")
    if access_missing and agent_missing:
        return None, True
    parsed: list[datetime] = []
    unparseable = False
    for raw in (access_raw, agent_raw):
        if raw in (None, ""):
            continue
        value = _parse_expires_at(raw)
        if value is None:
            unparseable = True
        else:
            parsed.append(value)
    if unparseable or not parsed:
        return None, True
    return min(parsed), False


def _record_lifetime_metadata(
    record: Mapping[str, Any],
) -> tuple[Optional[float], Optional[str], bool]:
    stored_source = _clean_oauth_string(record.get(_LIFETIME_SOURCE_FIELD))
    lifetime, source, degraded = _issued_lifetime_metadata(
        expires_in=record.get("expires_in"),
        access_token=record.get("access_token"),
        obtained_at=record.get("obtained_at"),
        refreshed_at=record.get("refreshed_at"),
        expires_at=record.get("expires_at"),
    )
    if stored_source == _LIFETIME_SOURCE_DEGRADED:
        return lifetime, _LIFETIME_SOURCE_DEGRADED, True
    if lifetime is None:
        return None, _LIFETIME_SOURCE_DEGRADED, True
    if stored_source in _LIFETIME_SOURCES:
        return lifetime, stored_source, False
    return lifetime, source, degraded


def _refresh_threshold_metadata(
    record: Mapping[str, Any],
    *,
    min_seconds: float = DEFAULT_NOUS_OAUTH_REFRESH_MIN_SECONDS,
) -> tuple[float, str, bool]:
    lifetime, source, degraded = _record_lifetime_metadata(record)
    if lifetime is None or lifetime <= 0 or not math.isfinite(lifetime):
        return (
            float(min_seconds),
            _LIFETIME_SOURCE_DEGRADED,
            True,
        )
    return (
        _proportional_refresh_threshold_seconds(lifetime, min_seconds=min_seconds),
        source or _LIFETIME_SOURCE_DEGRADED,
        degraded,
    )


def _persisted_lifetime_seconds(
    *,
    obtained_at: Any = None,
    refreshed_at: Any = None,
    expires_at: Any = None,
) -> Optional[float]:
    try:
        expiry = _parse_expires_at(expires_at)
    except (OverflowError, OSError, ValueError):
        return None
    if expiry is None:
        return None
    for issued_at_raw in (refreshed_at, obtained_at):
        try:
            issued_at = _parse_expires_at(issued_at_raw)
        except (OverflowError, OSError, ValueError):
            continue
        if issued_at is None:
            continue
        lifetime = (expiry - issued_at).total_seconds()
        if lifetime > 0 and math.isfinite(lifetime):
            return lifetime
    return None


def _credential_needs_refresh(
    record: Mapping[str, Any], *, buffer_seconds: int
) -> bool:
    """Return True when the credential should be refreshed.

    Uses a proportional lead time strictly inside a known positive lifetime,
    including a degraded-lifetime fallback. The absolute ``buffer_seconds``
    floor is reserved for unknown lifetime.
    """
    expires_at, unavailable = _earliest_expiry_with_status(record)
    if unavailable or expires_at is None:
        return True
    threshold, _source, _degraded = _refresh_threshold_metadata(
        record,
        min_seconds=buffer_seconds,
    )
    return datetime.now(timezone.utc) >= expires_at - timedelta(seconds=threshold)


def _parse_expires_at(value: Any) -> Optional[datetime]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return _datetime_from_epoch_numeric(float(value))
    if isinstance(value, str) and value.strip():
        normalized = value.strip()
        try:
            return _datetime_from_epoch_numeric(float(normalized))
        except ValueError:
            pass
        if normalized.endswith("Z"):
            normalized = normalized[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(normalized)
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    return None


def _datetime_from_epoch_numeric(raw_value: float) -> datetime:
    if raw_value >= 1_000_000_000_000:
        raw_value = raw_value / 1000.0
    return datetime.fromtimestamp(raw_value, tz=timezone.utc)


def _format_expires_at(value: Optional[datetime]) -> Optional[str]:
    if value is None:
        return None
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _token_endpoint_for(record: Mapping[str, Any]) -> str:
    portal = _clean_oauth_string(record.get("portal_base_url")) or (
        DEFAULT_NOUS_OAUTH_PORTAL_BASE_URL
    )
    return portal.rstrip("/") + _TOKEN_PATH


def _refresh_credential_record(
    record: Mapping[str, Any],
    *,
    http_timeout_seconds: float,
    on_token_endpoint_attempt: Optional[Callable[[], None]] = None,
) -> Mapping[str, Any]:
    refresh_token = _clean_oauth_string(record.get("refresh_token"))
    if refresh_token is None:
        raise ValueError(
            "Nous OAuth credential is expired or near expiry and has no refresh_token."
        )
    client_id = (
        _clean_oauth_string(record.get("client_id")) or DEFAULT_NOUS_OAUTH_CLIENT_ID
    )
    body = urllib_parse.urlencode(
        {"grant_type": "refresh_token", "client_id": client_id}
    ).encode("utf-8")
    request = urllib_request.Request(
        _token_endpoint_for(record),
        data=body,
        headers={
            "content-type": "application/x-www-form-urlencoded",
            "accept": "application/json",
            NOUS_REFRESH_TOKEN_HEADER: refresh_token,
        },
        method="POST",
    )
    try:
        if on_token_endpoint_attempt is not None:
            on_token_endpoint_attempt()
        with urllib_request.urlopen(request, timeout=http_timeout_seconds) as response:
            response_body = response.read()
    except urllib_error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise _NousOAuthHttpError(exc.code, error_body) from exc
    except urllib_error.URLError as exc:
        raise ValueError(
            f"Nous OAuth refresh failed: {_sanitize_error_message(str(exc.reason))}"
        ) from exc

    try:
        payload = json.loads(response_body.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("Nous OAuth refresh response was not valid JSON.") from exc
    if not isinstance(payload, Mapping):
        raise ValueError("Nous OAuth refresh response must contain a JSON object.")
    if _clean_oauth_string(payload.get("access_token")) is None:
        raise ValueError("Nous OAuth refresh response did not contain an access_token.")
    return payload


def _same_credential_identity(
    left: Mapping[str, Any],
    right: Mapping[str, Any],
) -> bool:
    """True when two slots are the same credential, not merely both Nous-shaped.

    An explicit id or account must agree. Token-shaped fields are never an
    identity. Slots that name no account may still be the historical provider
    singleton and its single pool copy when every present id agrees.
    """

    left_id = _stable_credential_id(left)
    right_id = _stable_credential_id(right)
    left_account = _stable_account_id(left)
    right_account = _stable_account_id(right)
    if left_account is not None and right_account is not None and left_account != right_account:
        return False
    if left_id is not None and right_id is not None:
        return left_id == right_id
    if left_account is not None and right_account is not None:
        return left_id is None or right_id is None or left_id == right_id
    if left_account is None and right_account is None:
        return left_id is None or right_id is None or left_id == right_id
    return False


def _apply_refreshed_tokens(
    payload: MutableMapping[str, Any],
    selected: NousCredentialSelection | MutableMapping[str, Any],
    refreshed: Mapping[str, Any],
) -> None:
    if isinstance(selected, NousCredentialSelection):
        selection = selected
        record = selection.record
    else:
        selection = None
        record = selected
    access_token = _clean_oauth_string(refreshed.get("access_token"))
    if access_token is None:
        raise ValueError("Nous OAuth refresh response did not contain an access_token.")
    rotated_refresh = _clean_oauth_string(refreshed.get("refresh_token"))
    lifetime, lifetime_source, _lifetime_degraded = _issued_lifetime_metadata(
        expires_in=refreshed.get("expires_in"),
        access_token=access_token,
        obtained_at=record.get("obtained_at"),
        refreshed_at=record.get("refreshed_at"),
        expires_at=record.get("expires_at"),
        persisted_source=_clean_oauth_string(record.get(_LIFETIME_SOURCE_FIELD)),
        fallback_seconds=DEFAULT_NOUS_OAUTH_DEGRADED_LIFETIME_SECONDS,
    )
    if lifetime is None or lifetime_source is None:
        raise ValueError("Nous OAuth refresh lifetime could not be resolved.")
    now = datetime.now(timezone.utc)
    expires_at_text = _format_expires_at(now + timedelta(seconds=lifetime))
    expires_in_value: Any = _serialize_lifetime(lifetime)

    updates: Dict[str, Any] = {
        "access_token": access_token,
        "agent_key": access_token,
        "agent_key_reused": False,
        "expires_at": expires_at_text,
        "expires_in": expires_in_value,
        "agent_key_expires_at": expires_at_text,
        "agent_key_expires_in": expires_in_value,
        _LIFETIME_SOURCE_FIELD: lifetime_source,
        "obtained_at": _format_expires_at(now),
        "agent_key_obtained_at": _format_expires_at(now),
    }
    if "refreshed_at" in record:
        updates["refreshed_at"] = _format_expires_at(now)
    if rotated_refresh is not None:
        updates["refresh_token"] = rotated_refresh
    token_type = _clean_oauth_string(refreshed.get("token_type"))
    if token_type is not None:
        updates["token_type"] = token_type
    scope = _clean_oauth_string(refreshed.get("scope"))
    if scope is not None:
        updates["scope"] = scope

    record.update(updates)
    if selection is None:
        return
    # A provider singleton and a pool entry that name the same credential stay
    # in sync. Every other Nous slot, including an earlier non-refreshable
    # pool record, stays byte-for-byte unchanged.
    for candidate in _iter_nous_records(payload):
        if candidate.record is record:
            continue
        same_location = (
            candidate.collection == selection.collection
            and candidate.index == selection.index
        )
        if same_location or _same_credential_identity(candidate.record, record):
            candidate.record.update(updates)


def _write_credential_payload(auth_path: Path, payload: Mapping[str, Any]) -> None:
    """Publish Hermes JSON via shared exclusive temp + atomic replace.

    Uses ``write_and_publish_private_text`` so temp names are not pid-only,
    symlink targets are refused, and failed temps are cleaned up consistently.
    Do not ``sort_keys``; Hermes is a multi-provider document.
    """
    try:
        metadata = _resolve_credential_file_metadata(auth_path)
        content = json.dumps(payload, indent=2) + "\n"
        write_and_publish_private_text(
            auth_path,
            content,
            metadata=metadata,
            default_mode=DEFAULT_NOUS_OAUTH_AUTH_FILE_MODE,
            mkdir_parents=True,
        )
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError(
            f"Failed to persist refreshed Nous OAuth auth data: {exc}"
        ) from exc


def _clean_oauth_string(value: Any) -> Optional[str]:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _as_finite_number(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _serialize_lifetime(value: float) -> int | float:
    return int(value) if value.is_integer() else value


def _sanitize_error_message(
    message: str, *, limit: int = DEFAULT_NOUS_OAUTH_ERROR_MESSAGE_LIMIT
) -> str:
    return sanitize_credential_error_message(message, limit=limit)


class _NousOAuthHttpError(ValueError):
    def __init__(self, status_code: int, body: str) -> None:
        self.status_code = status_code
        self.body = body
        oauth_error = _parse_oauth_error_code(body)
        sanitized = _sanitize_error_message(body)
        super().__init__(
            f"Nous OAuth refresh failed with HTTP {status_code}: {sanitized}"
        )
        self.oauth_error = oauth_error


def _parse_oauth_error_code(body: str) -> Optional[str]:
    try:
        payload = json.loads(body)
    except (TypeError, json.JSONDecodeError):
        return None
    if isinstance(payload, Mapping):
        code = payload.get("error")
        if isinstance(code, str) and code.strip():
            return code.strip()
    return None


def _classify_oauth_error(exc: Exception) -> tuple[str, str]:
    if isinstance(exc, _NousOAuthHttpError) and exc.oauth_error:
        return exc.oauth_error, _sanitize_error_message(str(exc))
    return exc.__class__.__name__, _sanitize_error_message(str(exc))

# Backward-compatible alias for tests and callers that still reference
# the old buffer-seconds constant.
DEFAULT_NOUS_OAUTH_REFRESH_BUFFER_SECONDS = DEFAULT_NOUS_OAUTH_REFRESH_MIN_SECONDS
