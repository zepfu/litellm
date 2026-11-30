"""Canonical Kimi quota identity for proactive suppression and response cooldown.

One identity is (provider, normalized managed model, account hash, quota
dimension). Admission hydrates rows explicitly. Matching is exact: a model
id never matches a prefix, a wildcard, or a different dimension.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Mapping, Optional, Union

from litellm.llms.kimi_code.attempt_snapshot import KimiAttemptSnapshot
from litellm.llms.kimi_code.model_metadata import normalize_managed_kimi_code_model_id

KIMI_CODE_QUOTA_PROVIDER = "kimi_code"
DIMENSIONS = ("plan", "model", "concurrency")
_ACCOUNT_HASH_HEX_CHARS = 16
_WILDCARD_CHARS = frozenset("*?")


@dataclass(frozen=True)
class KimiQuotaIdentity:
    """Exact quota subject. No wildcard field."""

    provider: str
    model: str
    account_hash: str
    dimension: str


@dataclass
class _QuotaRow:
    exhausted: bool
    observed_at: float
    polling_enabled: bool


def _reject_wildcard(model: str) -> None:
    if any(char in _WILDCARD_CHARS for char in model):
        raise ValueError("kimi quota model must be an exact id, not a wildcard")


def account_hash_from_snapshot(snapshot: Union[KimiAttemptSnapshot, str]) -> str:
    """Hash an egress snapshot token, or accept an already-computed hash.

    A string that is exactly 16 lowercase hex characters is treated as a
    precomputed hash so tests can name accounts without a snapshot. Any
    other string is a raw access token and is hashed. The token is never
    logged.
    """

    if isinstance(snapshot, KimiAttemptSnapshot):
        token = snapshot.access_token
        if not isinstance(token, str) or not token:
            raise ValueError("kimi attempt snapshot access_token is empty")
        return _hash_token(token)
    if isinstance(snapshot, str):
        candidate = snapshot.strip()
        if not candidate:
            raise ValueError("kimi account hash is empty")
        if len(candidate) == _ACCOUNT_HASH_HEX_CHARS and all(
            char in "0123456789abcdef" for char in candidate
        ):
            return candidate
        return _hash_token(candidate)
    raise ValueError("kimi account hash source must be a snapshot or string")


def _hash_token(token: str) -> str:
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    return digest[:_ACCOUNT_HASH_HEX_CHARS]


def kimi_quota_identity(
    *,
    model: str,
    account_hash: str,
    dimension: str,
) -> KimiQuotaIdentity:
    """Build one exact identity. Empty model, empty hash, and unknown dimensions fail."""

    if not isinstance(model, str) or not model.strip():
        raise ValueError("kimi quota model is empty")
    _reject_wildcard(model)
    normalized = normalize_managed_kimi_code_model_id(model)
    if normalized is None:
        raise ValueError("kimi quota model is not a managed local id")
    _reject_wildcard(normalized)
    if not isinstance(account_hash, str) or not account_hash.strip():
        raise ValueError("kimi account hash is empty")
    if dimension not in DIMENSIONS:
        raise ValueError("kimi quota dimension must be plan, model, or concurrency")
    return KimiQuotaIdentity(
        provider=KIMI_CODE_QUOTA_PROVIDER,
        model=normalized,
        account_hash=account_hash.strip(),
        dimension=dimension,
    )


def identity_key(identity: KimiQuotaIdentity) -> str:
    return f"kimi_code|{identity.model}|{identity.account_hash}|{identity.dimension}"


def cooldown_key(identity: KimiQuotaIdentity) -> str:
    """Response cooldown uses the same key as proactive suppression."""

    return identity_key(identity)


def cooldown_identity(
    metadata_or_identity: Union[KimiQuotaIdentity, Mapping[str, object]],
) -> KimiQuotaIdentity:
    """Return the shared identity used by suppression and response cooldown."""

    if isinstance(metadata_or_identity, KimiQuotaIdentity):
        return metadata_or_identity
    if isinstance(metadata_or_identity, Mapping):
        model = metadata_or_identity.get("model")
        account_hash = metadata_or_identity.get("account_hash")
        dimension = metadata_or_identity.get("dimension")
        if not isinstance(model, str) or not isinstance(account_hash, str) or not isinstance(dimension, str):
            raise ValueError("kimi cooldown metadata is missing model, account_hash, or dimension")
        return kimi_quota_identity(model=model, account_hash=account_hash, dimension=dimension)
    raise ValueError("kimi cooldown source must be an identity or metadata mapping")


class KimiQuotaTable:
    """Explicit hydration. No pattern match."""

    def __init__(self) -> None:
        self._rows: dict[tuple[str, str, str], _QuotaRow] = {}

    def hydrate(
        self,
        identity: KimiQuotaIdentity,
        *,
        exhausted: bool,
        observed_at: float,
        polling_enabled: bool,
    ) -> None:
        if not isinstance(identity, KimiQuotaIdentity):
            raise ValueError("kimi quota hydration requires a KimiQuotaIdentity")
        if identity.provider != KIMI_CODE_QUOTA_PROVIDER:
            raise ValueError("kimi quota provider must be kimi_code")
        if identity.dimension not in DIMENSIONS:
            raise ValueError("kimi quota dimension must be plan, model, or concurrency")
        _reject_wildcard(identity.model)
        if not identity.model or not identity.account_hash:
            raise ValueError("kimi quota identity is incomplete")
        self._rows[_row_key(identity)] = _QuotaRow(
            exhausted=bool(exhausted),
            observed_at=float(observed_at),
            polling_enabled=bool(polling_enabled),
        )

    def suppress(
        self,
        candidate_model: str,
        account_hash: str,
        dimension: str,
        *,
        now: float,
        stale_after: float = 300.0,
    ) -> str:
        """Classify one candidate against hydrated rows. Never match by prefix."""

        if dimension not in DIMENSIONS:
            raise ValueError("kimi quota dimension must be plan, model, or concurrency")
        if not isinstance(account_hash, str) or not account_hash.strip():
            raise ValueError("kimi account hash is empty")
        account_hash = account_hash.strip()

        if dimension == "plan":
            plan_row = self._plan_row_for_account(account_hash)
            if plan_row is None:
                return "not_exhausted"
            status = self._classify_row(plan_row, now=now, stale_after=stale_after)
            if status == "suppressed":
                return "global_dimension"
            return status

        identity = kimi_quota_identity(
            model=candidate_model,
            account_hash=account_hash,
            dimension=dimension,
        )
        exact = self._rows.get(_row_key(identity))
        if exact is not None:
            return self._classify_row(exact, now=now, stale_after=stale_after)

        if self._other_account_exhausted(identity.model, account_hash, dimension, now, stale_after):
            return "other_account"
        if self._other_model_exhausted(identity.model, account_hash, dimension, now, stale_after):
            return "other_model"
        return "not_exhausted"

    def _classify_row(self, row: _QuotaRow, *, now: float, stale_after: float) -> str:
        if now - row.observed_at > stale_after:
            return "stale"
        if not row.polling_enabled:
            return "disabled_polling"
        if row.exhausted:
            return "suppressed"
        return "not_exhausted"

    def _plan_row_for_account(self, account_hash: str) -> Optional[_QuotaRow]:
        """Plan is account-global. The hydrated model id is ignored."""

        matches = [
            row
            for (_stored_model, stored_hash, stored_dimension), row in self._rows.items()
            if stored_hash == account_hash and stored_dimension == "plan"
        ]
        if not matches:
            return None
        return max(matches, key=lambda row: row.observed_at)

    def _other_account_exhausted(
        self,
        model: str,
        account_hash: str,
        dimension: str,
        now: float,
        stale_after: float,
    ) -> bool:
        for (stored_model, stored_hash, stored_dimension), row in self._rows.items():
            if stored_model != model or stored_dimension != dimension or stored_hash == account_hash:
                continue
            if self._classify_row(row, now=now, stale_after=stale_after) == "suppressed":
                return True
        return False

    def _other_model_exhausted(
        self,
        model: str,
        account_hash: str,
        dimension: str,
        now: float,
        stale_after: float,
    ) -> bool:
        for (stored_model, stored_hash, stored_dimension), row in self._rows.items():
            if stored_hash != account_hash or stored_dimension != dimension or stored_model == model:
                continue
            if self._classify_row(row, now=now, stale_after=stale_after) == "suppressed":
                return True
        return False


def _row_key(identity: KimiQuotaIdentity) -> tuple[str, str, str]:
    return (identity.model, identity.account_hash, identity.dimension)
