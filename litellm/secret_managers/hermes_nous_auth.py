"""Read-only Hermes Nous Portal invoke-JWT loader.

LiteLLM request handling is a consumer of ``~/.hermes/auth.json``. The
provider-status sidecar is the sole automatic writer. This module never
writes Hermes state and never treats xAI or Copilot slots as Nous.

Request loading, refresh defaults, sidecar configuration, and passive health
share one auth-file precedence:

explicit path, ``AAWM_NOUS_OAUTH_AUTH_FILE``, ``LITELLM_NOUS_OAUTH_AUTH_FILE``,
``LITELLM_HERMES_AUTH_FILE``, ``AAWM_HERMES_AUTH_FILE``, then
``~/.hermes/auth.json``.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, MutableMapping, Optional, Sequence

from litellm.secret_managers.credential_error_sanitizer import (
    sanitize_credential_error_message,
)

logger = logging.getLogger("LiteLLM")

_DEFAULT_HERMES_AUTH_PATH = os.path.join("~", ".hermes", "auth.json")
_EXPLICIT_SOURCE = "explicit"
_DEFAULT_SOURCE = "default"
NOUS_SPECIFIC_AUTH_FILE_ENV_VARS = (
    "AAWM_NOUS_OAUTH_AUTH_FILE",
    "LITELLM_NOUS_OAUTH_AUTH_FILE",
)
HERMES_WIDE_AUTH_FILE_ENV_VARS = (
    "LITELLM_HERMES_AUTH_FILE",
    "AAWM_HERMES_AUTH_FILE",
)
SHARED_NOUS_AUTH_FILE_PRECEDENCE = (
    _EXPLICIT_SOURCE,
    *NOUS_SPECIFIC_AUTH_FILE_ENV_VARS,
    *HERMES_WIDE_AUTH_FILE_ENV_VARS,
)
LEGACY_REQUEST_NOUS_AUTH_FILE_PRECEDENCE = (
    "LITELLM_NOUS_OAUTH_AUTH_FILE",
    "LITELLM_HERMES_AUTH_FILE",
    "AAWM_HERMES_AUTH_FILE",
)
LEGACY_SIDECAR_NOUS_AUTH_FILE_PRECEDENCE = (
    "AAWM_NOUS_OAUTH_AUTH_FILE",
    _EXPLICIT_SOURCE,
    "LITELLM_NOUS_OAUTH_AUTH_FILE",
    "AAWM_HERMES_AUTH_FILE",
)
_SUPPORTED_AUTH_FILE_ENV_VARS = (
    *NOUS_SPECIFIC_AUTH_FILE_ENV_VARS,
    *HERMES_WIDE_AUTH_FILE_ENV_VARS,
)
_warned_migration_keys: set[tuple[str, ...]] = set()
write_and_publish_private_text = None

ValueGetter = Callable[[str], Any]


@dataclass(frozen=True)
class HermesNousAuthPathResolution:
    """Expanded auth path and the fixed source label that selected it."""

    path: str = field(repr=False)
    source: str


def _clean_path_value(value: Any) -> Optional[str]:
    if isinstance(value, os.PathLike):
        value = os.fspath(value)
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def _expand_path(value: str) -> str:
    return str(Path(value).expanduser())


def _resolved_comparison_target(value: str) -> str:
    return str(Path(value).resolve(strict=False))


def _legacy_raw_selection(
    precedence: Sequence[str],
    configured: Mapping[str, str],
) -> tuple[str, str]:
    for source in precedence:
        raw_path = configured.get(source)
        if raw_path:
            return raw_path, source
    return _DEFAULT_HERMES_AUTH_PATH, _DEFAULT_SOURCE


def _request_legacy_path(raw_path: str, source: str) -> str:
    """Old request loading opened the stripped env string and did not expand ~."""

    if source == _DEFAULT_SOURCE:
        return _expand_path(raw_path)
    return raw_path


def _sidecar_legacy_path(raw_path: str, source: str) -> str:
    """Old sidecar resolution expanded ~ before opening the auth file."""

    del source
    return _expand_path(raw_path)


def _explicit_path(explicit_auth_file: Any) -> Optional[str]:
    """Treat the portable default sentinel as an unspecified caller path."""

    cleaned = _clean_path_value(explicit_auth_file)
    if cleaned is None or cleaned == _DEFAULT_HERMES_AUTH_PATH:
        return None
    return cleaned


def _configured_auth_files(
    explicit_auth_file: Any,
    get_value: ValueGetter,
) -> Mapping[str, str]:
    """Collect every supported input that is present for this resolution."""

    configured: dict[str, str] = {}
    explicit_path = _explicit_path(explicit_auth_file)
    if explicit_path is not None:
        configured[_EXPLICIT_SOURCE] = explicit_path
    for name in _SUPPORTED_AUTH_FILE_ENV_VARS:
        cleaned = _clean_path_value(get_value(name))
        if cleaned is not None:
            configured[name] = cleaned
    return configured


def _select_auth_file(
    precedence: Sequence[str],
    configured: Mapping[str, str],
) -> tuple[str, str]:
    for source in precedence:
        raw_path = configured.get(source)
        if raw_path:
            return _expand_path(raw_path), source
    return _expand_path(_DEFAULT_HERMES_AUTH_PATH), _DEFAULT_SOURCE


def _legacy_mismatch_label(
    consumer: str,
    precedence: Sequence[str],
    configured: Mapping[str, str],
    shared_path: str,
    interpret_path: Callable[[str, str], str],
) -> Optional[str]:
    """Return a source label when this old order would open another file.

    Expansion and resolution failures stay inside this comparison. The label
    is a fixed source name and never includes a path or exception text.
    """

    raw_path, source = _legacy_raw_selection(precedence, configured)
    label = f"legacy {consumer} source {source}"
    try:
        legacy_path = interpret_path(raw_path, source)
        same_file = _resolved_comparison_target(legacy_path) == (
            _resolved_comparison_target(shared_path)
        )
    except Exception:
        return label
    if same_file:
        return None
    return label


def _warn_legacy_precedence_mismatch(
    shared_path: str,
    shared_source: str,
    configured: Mapping[str, str],
) -> None:
    """Warn when an old consumer order would open a different file.

    The message names sources only. It must not include the path or any
    credential material. A failed comparison does not replace the winning
    selection.
    """

    try:
        mismatches = [
            label
            for label in (
                _legacy_mismatch_label(
                    "request",
                    LEGACY_REQUEST_NOUS_AUTH_FILE_PRECEDENCE,
                    configured,
                    shared_path,
                    _request_legacy_path,
                ),
                _legacy_mismatch_label(
                    "sidecar",
                    LEGACY_SIDECAR_NOUS_AUTH_FILE_PRECEDENCE,
                    configured,
                    shared_path,
                    _sidecar_legacy_path,
                ),
            )
            if label is not None
        ]
    except Exception:
        _log_legacy_warning(
            shared_source,
            ("legacy request source", "legacy sidecar source"),
        )
        return
    if not mismatches:
        return
    _log_legacy_warning(shared_source, tuple(mismatches))


def _log_legacy_warning(shared_source: str, mismatches: tuple[str, ...]) -> None:
    warning_key = (shared_source, *mismatches)
    if warning_key in _warned_migration_keys:
        return
    _warned_migration_keys.add(warning_key)
    logger.warning(
        "Nous auth-file precedence migration selected source %s; %s would "
        "select a different file.",
        shared_source,
        " and ".join(mismatches),
    )


def resolve_hermes_nous_auth_resolution(
    explicit_auth_file: Any = None,
    *,
    value_getter: Optional[ValueGetter] = None,
) -> HermesNousAuthPathResolution:
    """Resolve one expanded Nous auth file for every credential consumer."""

    get_value = value_getter or os.getenv
    configured = _configured_auth_files(explicit_auth_file, get_value)
    path, source = _select_auth_file(SHARED_NOUS_AUTH_FILE_PRECEDENCE, configured)
    _warn_legacy_precedence_mismatch(path, source, configured)
    return HermesNousAuthPathResolution(path=path, source=source)


def resolve_hermes_nous_auth_path(
    explicit_auth_file: Any = None,
    *,
    value_getter: Optional[ValueGetter] = None,
) -> str:
    """Return the expanded path from the shared Nous auth-file resolver."""

    return resolve_hermes_nous_auth_resolution(
        explicit_auth_file,
        value_getter=value_getter,
    ).path


# Same bound as the refresh script. A token inside this window is already
# rejected by a clock-skewed provider, so inference does not send it.
NOUS_ACCESS_EXPIRY_SKEW_SECONDS = 60


class NousCredentialPreflightError(Exception):
    """A local credential-file failure that never reached the Nous provider."""

    status_code = 400
    attempted_provider_call = False
    provider_cooldown = False
    provider_attempt_charge = False

    def __init__(self, message: str, *, phase: str) -> None:
        super().__init__(message)
        self.phase = phase
        self.failure_phase = phase


_PREFLIGHT_MESSAGES = {
    "credential_file_missing": "Nous credential file is missing.",
    "credential_file_unreadable": "Nous credential file is unreadable.",
    "credential_file_malformed": "Nous credential file is malformed.",
    "credential_file_tokenless": "Nous credential file has no invoke token.",
}


def _preflight(phase: str) -> NousCredentialPreflightError:
    return NousCredentialPreflightError(_PREFLIGHT_MESSAGES[phase], phase=phase)


class NousAccessTokenRejected(RuntimeError):
    """Local rejection of a selected access token that must not reach transport."""

    def __init__(
        self,
        message: str,
        *,
        phase: str = "credential_expiry",
        expiry_confidence: str = "known",
        attempted_provider_call: bool = False,
    ) -> None:
        super().__init__(message)
        self.phase = phase
        self.expiry_confidence = expiry_confidence
        self.attempted_provider_call = attempted_provider_call
        self.status_code = 401


@dataclass(frozen=True)
class NousInvokeSelection:
    """The credential chosen for one inference call and its document location."""

    token: str
    collection: str
    index: Optional[int]
    credential_id: Optional[str]
    account_id: Optional[str]
    expiry_confidence: str
    attempted_provider_call: bool = False


def _clean_token(value: Any) -> Optional[str]:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _stable_id(record: Mapping[str, Any], keys: Sequence[str]) -> Optional[str]:
    for key in keys:
        cleaned = _clean_token(record.get(key))
        if cleaned is not None:
            return cleaned
    return None


def _parse_expiry(value: Any) -> Optional[datetime]:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        raw = float(value)
        if raw >= 1_000_000_000_000:
            raw = raw / 1000.0
        return datetime.fromtimestamp(raw, tz=timezone.utc)
    if isinstance(value, str) and value.strip():
        normalized = value.strip()
        try:
            raw = float(normalized)
        except ValueError:
            raw = None
        if raw is not None:
            if raw >= 1_000_000_000_000:
                raw = raw / 1000.0
            return datetime.fromtimestamp(raw, tz=timezone.utc)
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


def _iter_request_slots(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    slots: list[dict[str, Any]] = []
    providers = payload.get("providers")
    if isinstance(providers, Mapping):
        singleton = providers.get("nous")
        if isinstance(singleton, dict):
            slots.append(
                {
                    "record": singleton,
                    "collection": "providers.nous",
                    "index": None,
                }
            )
    pool = payload.get("credential_pool")
    if isinstance(pool, Mapping):
        entries = pool.get("nous")
        if isinstance(entries, dict):
            slots.append(
                {
                    "record": entries,
                    "collection": "credential_pool.nous",
                    "index": None,
                }
            )
        elif isinstance(entries, list):
            for index, entry in enumerate(entries):
                if isinstance(entry, dict):
                    slots.append(
                        {
                            "record": entry,
                            "collection": "credential_pool.nous",
                            "index": index,
                        }
                    )
    return slots


def _slot_substantive(record: Mapping[str, Any]) -> bool:
    return any(
        _clean_token(record.get(key)) is not None
        for key in ("access_token", "agent_key", "refresh_token")
    )


def select_nous_invoke_credential(
    payload: Mapping[str, Any],
    *,
    credential_id: Optional[str] = None,
    account_id: Optional[str] = None,
    now: Optional[datetime] = None,
) -> NousInvokeSelection:
    """Choose the inference credential without switching billing identity.

    Explicit id or account wins. Otherwise a complete ``providers.nous`` slot
    is the request credential. An empty provider slot may use the only pool
    record. A later refreshable pool record is never a substitute for an
    earlier one, and two accounts without a selector are an error.
    """

    observed_at = now or datetime.now(timezone.utc)
    if observed_at.tzinfo is None:
        observed_at = observed_at.replace(tzinfo=timezone.utc)
    requested_credential = _clean_token(credential_id)
    requested_account = _clean_token(account_id)
    slots = _iter_request_slots(payload)

    def _matches(slot: Mapping[str, Any]) -> bool:
        record = slot["record"]
        found_credential = _stable_id(record, ("id", "credential_id", "label"))
        found_account = _stable_id(record, ("account_id", "account", "portal_account_id"))
        if requested_credential is not None and found_credential != requested_credential:
            return False
        if requested_account is not None and found_account != requested_account:
            return False
        return True

    if requested_credential is not None or requested_account is not None:
        matches = [slot for slot in slots if _matches(slot)]
        if not matches:
            raise NousAccessTokenRejected(
                "Nous invoke credential selector did not match one credential.",
                phase="credential_selection",
                expiry_confidence="unknown",
            )
        credential_ids = {
            _stable_id(slot["record"], ("id", "credential_id", "label"))
            for slot in matches
        }
        accounts = {
            _stable_id(slot["record"], ("account_id", "account", "portal_account_id"))
            for slot in matches
            if _stable_id(slot["record"], ("account_id", "account", "portal_account_id"))
        }
        if len(credential_ids) > 1 or len(accounts) > 1:
            raise NousAccessTokenRejected(
                "Nous invoke credential selector did not match one credential.",
                phase="credential_selection",
                expiry_confidence="unknown",
            )
        provider_matches = [
            slot for slot in matches if slot["collection"] == "providers.nous"
        ]
        return _selection_from_slot(
            provider_matches[0] if provider_matches else matches[0],
            observed_at,
        )

    accounts = {
        _stable_id(slot["record"], ("account_id", "account", "portal_account_id"))
        for slot in slots
        if _stable_id(slot["record"], ("account_id", "account", "portal_account_id"))
    }
    if len(accounts) > 1:
        raise NousAccessTokenRejected(
            "Nous invoke credential document names multiple accounts.",
            phase="credential_selection",
            expiry_confidence="unknown",
        )
    substantive = [slot for slot in slots if _slot_substantive(slot["record"])]
    provider_slots = [
        slot
        for slot in substantive
        if slot["collection"] == "providers.nous"
        and (
            _clean_token(slot["record"].get("access_token")) is not None
            or _clean_token(slot["record"].get("agent_key")) is not None
        )
    ]
    if provider_slots:
        chosen = provider_slots[0]
    elif len(substantive) == 1:
        chosen = substantive[0]
    elif not substantive:
        raise _preflight("credential_file_tokenless")
    else:
        raise NousAccessTokenRejected(
            "Nous invoke credential document has multiple pool records.",
            phase="credential_selection",
            expiry_confidence="unknown",
        )
    return _selection_from_slot(chosen, observed_at)


def _selection_from_slot(
    slot: Mapping[str, Any],
    now: datetime,
) -> NousInvokeSelection:
    record = slot["record"]
    if not isinstance(record, MutableMapping):
        raise RuntimeError("Nous Portal invoke JWT is missing from Hermes auth")
    token = _clean_token(record.get("access_token")) or _clean_token(record.get("agent_key"))
    if token is None:
        raise _preflight("credential_file_tokenless")
    raw_expiry = record.get("expires_at")
    if record.get("access_token") in (None, "") and record.get("agent_key"):
        raw_expiry = record.get("agent_key_expires_at")
    parsed = _parse_expiry(raw_expiry) if raw_expiry not in (None, "") else None
    if raw_expiry not in (None, "") and parsed is None:
        confidence = "degraded"
    elif parsed is None:
        confidence = "unknown"
    else:
        confidence = "known"
        if parsed <= now + timedelta(seconds=NOUS_ACCESS_EXPIRY_SKEW_SECONDS):
            raise NousAccessTokenRejected(
                "Nous access token is expired before egress.",
                phase="credential_expiry",
                expiry_confidence=confidence,
            )
    return NousInvokeSelection(
        token=token,
        collection=str(slot["collection"]),
        index=slot["index"] if isinstance(slot["index"], int) else None,
        credential_id=_stable_id(record, ("id", "credential_id", "label")),
        account_id=_stable_id(record, ("account_id", "account", "portal_account_id")),
        expiry_confidence=confidence,
    )


def load_nous_invoke_selection(
    *,
    credential_id: Optional[str] = None,
    account_id: Optional[str] = None,
    now: Optional[datetime] = None,
) -> NousInvokeSelection:
    """Load the request-selected Nous credential without a provider call."""

    path = resolve_hermes_nous_auth_path()
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except FileNotFoundError:
        raise _preflight("credential_file_missing") from None
    except PermissionError:
        raise _preflight("credential_file_unreadable") from None
    except OSError:
        raise _preflight("credential_file_unreadable") from None
    except json.JSONDecodeError:
        raise _preflight("credential_file_malformed") from None
    except Exception as exc:
        message = sanitize_credential_error_message(str(exc))
        raise type(exc)(message) from None
    if not isinstance(payload, Mapping):
        raise _preflight("credential_file_malformed")
    try:
        return select_nous_invoke_credential(
            payload,
            credential_id=credential_id,
            account_id=account_id,
            now=now,
        )
    except NousCredentialPreflightError:
        raise
    except NousAccessTokenRejected as exc:
        message = sanitize_credential_error_message(str(exc))
        raise NousAccessTokenRejected(
            message,
            phase=exc.phase,
            expiry_confidence=exc.expiry_confidence,
            attempted_provider_call=exc.attempted_provider_call,
        ) from None
    except Exception as exc:
        message = sanitize_credential_error_message(str(exc))
        raise type(exc)(message) from None


def load_nous_invoke_jwt(
    *,
    credential_id: Optional[str] = None,
    account_id: Optional[str] = None,
) -> str:
    return load_nous_invoke_selection(
        credential_id=credential_id,
        account_id=account_id,
    ).token
