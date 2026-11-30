"""Shared Kimi credential expiry parsing and send/refresh safety window.

JWT ``iat`` and ``exp`` are scheduling inputs only. They are never identity
or authentication material. No function here returns ``sub``, email, or
account claims, and none of those claims is copied into a credential field.
"""

from __future__ import annotations

import base64
import json
import math
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any, Optional

# Reject or refresh when remaining lifetime is at or inside this window.
# Exact boundary: remaining == SAFETY_WINDOW_SECONDS is "refresh", not "send".
SAFETY_WINDOW_SECONDS = 60

_MILLISECOND_EPOCH_THRESHOLD = 10_000_000_000
_SEND = "send"
_REFRESH = "refresh"
_MISSING = "missing"


def normalize_kimi_expiry_unix(value: Any) -> Optional[float]:
    """Return one UTC unix-second instant, or ``None`` when the value is unusable.

    Accepted dialects:

    * finite ``int`` / ``float`` seconds when ``value <= 10_000_000_000``
    * finite ``int`` / ``float`` milliseconds when ``value > 10_000_000_000``
      (divided by 1000)
    * numeric strings of either form
    * ISO-8601 timestamps, including ``Z`` and numeric offsets; naive values
      are treated as UTC

    ``None``, empty strings, booleans, non-finite numbers, and other
    malformed values return ``None``. This function does not read JWTs.
    """

    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return _finite_epoch(float(value))
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        numeric = _parse_numeric_string(stripped)
        if numeric is not None:
            return _finite_epoch(numeric)
        return _parse_iso8601(stripped)
    return None


def jwt_scheduling_claims(token: Any) -> Optional[tuple[float, float]]:
    """Return ``(iat, exp)`` unix seconds, or ``None`` when they cannot be read.

    Decode failures return ``None`` rather than raising. Only ``iat`` and
    ``exp`` are read. Identity claims are discarded with the payload.
    """

    if not isinstance(token, str) or not token.strip():
        return None
    try:
        parts = token.split(".")
        if len(parts) != 3 or not parts[1]:
            return None
        payload_b64 = parts[1] + "=" * (-len(parts[1]) % 4)
        claims = json.loads(base64.urlsafe_b64decode(payload_b64.encode("ascii")))
        if not isinstance(claims, dict):
            return None
        issued_at = _finite_claim(claims.get("iat"))
        expires_at = _finite_claim(claims.get("exp"))
        if issued_at is None or expires_at is None or expires_at <= issued_at:
            return None
        return issued_at, expires_at
    except (UnicodeDecodeError, ValueError, TypeError, json.JSONDecodeError):
        return None


def expiry_unix_from_credential(
    credential: Mapping[str, Any],
    *,
    now: Optional[float] = None,
) -> Optional[float]:
    """Resolve one expiry instant from a credential mapping.

    Order:

    1. ``expires_at`` via :func:`normalize_kimi_expiry_unix`
    2. else JWT ``exp`` from ``access_token`` (scheduling only)
    3. else ``issued_at`` (or ``obtained_at``) plus positive ``expires_in``
    4. else ``None``

    ``now`` is accepted so every consumer can inject a clock. It is not used
    to invent an expiry.
    """

    del now  # scheduling clock belongs to the decision, not expiry selection
    if not isinstance(credential, Mapping):
        return None

    explicit = normalize_kimi_expiry_unix(credential.get("expires_at"))
    if explicit is not None:
        return explicit

    claims = jwt_scheduling_claims(credential.get("access_token"))
    if claims is not None:
        return claims[1]

    issued_at = normalize_kimi_expiry_unix(
        credential.get("issued_at")
        if credential.get("issued_at") is not None
        else credential.get("obtained_at")
    )
    lifetime = _positive_finite(credential.get("expires_in"))
    if issued_at is not None and lifetime is not None:
        return issued_at + lifetime
    return None


def kimi_credential_send_decision(
    credential: Mapping[str, Any],
    *,
    now: float,
    window_seconds: float = SAFETY_WINDOW_SECONDS,
) -> str:
    """Return ``missing``, ``refresh``, or ``send`` for one injected clock.

    ``missing`` means no usable expiry. ``refresh`` means
    ``expiry - now <= window_seconds``, including the exact boundary.
    ``send`` means ``expiry - now > window_seconds``.
    """

    return kimi_expiry_action(credential, now, window_seconds)


def kimi_expiry_action(
    credential: Mapping[str, Any],
    now: float,
    window_seconds: float = SAFETY_WINDOW_SECONDS,
    *,
    expiry: Optional[float] = None,
) -> str:
    """Shared send/eligibility action used by every Kimi expiry consumer.

    The safety window is the minimum. Callers that already use a larger
    threshold pass ``window_seconds=max(SAFETY_WINDOW_SECONDS, threshold)``
    so dialects still share this instant and the boundary stays exact for
    the window they pass. ``expiry`` lets a caller reuse an already resolved
    instant; when omitted, the credential is resolved here.
    """

    if expiry is None:
        expiry = expiry_unix_from_credential(credential, now=now)
    if expiry is None:
        return _MISSING
    if not math.isfinite(expiry) or not math.isfinite(now) or not math.isfinite(window_seconds):
        return _MISSING
    if expiry - now <= window_seconds:
        return _REFRESH
    return _SEND


def _finite_epoch(value: float) -> Optional[float]:
    if not math.isfinite(value):
        return None
    if value > _MILLISECOND_EPOCH_THRESHOLD:
        value = value / 1000.0
    if not math.isfinite(value):
        return None
    return value


def _parse_numeric_string(value: str) -> Optional[float]:
    try:
        number = float(value)
    except ValueError:
        return None
    if not math.isfinite(number):
        return None
    return number


def _parse_iso8601(value: str) -> Optional[float]:
    normalized = f"{value[:-1]}+00:00" if value.endswith("Z") else value
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    try:
        timestamp = parsed.timestamp()
    except (OverflowError, OSError, ValueError):
        return None
    if not math.isfinite(timestamp):
        return None
    return timestamp


def _finite_claim(value: Any) -> Optional[float]:
    if isinstance(value, (bool, str)):
        return None
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    return None


def _positive_finite(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            number = float(stripped)
        except ValueError:
            return None
    elif isinstance(value, (int, float)):
        number = float(value)
    else:
        return None
    if not math.isfinite(number) or number <= 0:
        return None
    return number
