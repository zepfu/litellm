"""MS-055: Kimi quota observations join the exact account and model."""

from __future__ import annotations

import pytest

from litellm.llms.kimi_code.attempt_snapshot import KimiAttemptSnapshot
from litellm.llms.kimi_code.quota_identity import (
    DIMENSIONS,
    KimiQuotaIdentity,
    KimiQuotaTable,
    account_hash_from_snapshot,
    cooldown_identity,
    cooldown_key,
    identity_key,
    kimi_quota_identity,
)

_NOW = 1_700_000_000.0
_TOKEN_A = "token-account-a-ms055"
_TOKEN_B = "token-account-b-ms055"


def _snapshot(token: str) -> KimiAttemptSnapshot:
    return KimiAttemptSnapshot(
        credential_generation=1,
        contract_generation="builtin",
        expires_at_unix=_NOW + 3600.0,
        endpoint_url="https://api.kimi.com/coding/v1/chat/completions",
        headers={"authorization": "Bearer redacted"},
        access_token=token,
    )


def _identity(model: str, account_hash: str, dimension: str) -> KimiQuotaIdentity:
    return kimi_quota_identity(model=model, account_hash=account_hash, dimension=dimension)


def _hydrate(
    table: KimiQuotaTable,
    identity: KimiQuotaIdentity,
    *,
    exhausted: bool = True,
    observed_at: float = _NOW,
    polling_enabled: bool = True,
) -> None:
    table.hydrate(
        identity,
        exhausted=exhausted,
        observed_at=observed_at,
        polling_enabled=polling_enabled,
    )


def test_dimensions_stay_distinct() -> None:
    assert DIMENSIONS == ("plan", "model", "concurrency")
    assert len(set(DIMENSIONS)) == 3


def test_account_hash_from_snapshot_is_stable_and_omits_the_token() -> None:
    same = account_hash_from_snapshot(_snapshot(_TOKEN_A))
    again = account_hash_from_snapshot(_snapshot(_TOKEN_A))
    other = account_hash_from_snapshot(_snapshot(_TOKEN_B))

    assert same == again
    assert same != other
    assert len(same) == 16
    assert all(char in "0123456789abcdef" for char in same)

    identity = _identity("k3", same, "model")
    key = identity_key(identity)
    assert _TOKEN_A not in key
    assert _TOKEN_B not in key
    assert same in key
    assert identity.provider == "kimi_code"


def test_explicit_hash_string_is_accepted_and_raw_token_is_hashed() -> None:
    explicit = "ab" * 8
    assert account_hash_from_snapshot(explicit) == explicit
    hashed = account_hash_from_snapshot(_TOKEN_A)
    assert hashed == account_hash_from_snapshot(_snapshot(_TOKEN_A))
    assert _TOKEN_A not in hashed


def test_model_exhaustion_suppresses_only_that_account_and_model() -> None:
    hash_a = account_hash_from_snapshot(_snapshot(_TOKEN_A))
    hash_b = account_hash_from_snapshot(_snapshot(_TOKEN_B))
    table = KimiQuotaTable()
    _hydrate(table, _identity("k3", hash_a, "model"))

    assert table.suppress("k3", hash_a, "model", now=_NOW) == "suppressed"
    assert table.suppress("k3", hash_b, "model", now=_NOW) == "other_account"
    assert table.suppress("k3-256k", hash_a, "model", now=_NOW) == "other_model"
    # "k3-extra" normalizes to itself. Exact match does not treat it as k3.
    assert table.suppress("k3-extra", hash_a, "model", now=_NOW) == "other_model"
    assert table.suppress("k3", hash_a, "concurrency", now=_NOW) == "not_exhausted"


def test_stale_observation_is_not_suppressed() -> None:
    hash_a = account_hash_from_snapshot(_snapshot(_TOKEN_A))
    table = KimiQuotaTable()
    _hydrate(table, _identity("k3", hash_a, "model"), observed_at=_NOW - 301.0)

    assert table.suppress("k3", hash_a, "model", now=_NOW, stale_after=300.0) == "stale"


def test_disabled_polling_is_not_suppressed() -> None:
    hash_a = account_hash_from_snapshot(_snapshot(_TOKEN_A))
    table = KimiQuotaTable()
    _hydrate(table, _identity("k3", hash_a, "model"), polling_enabled=False)

    assert table.suppress("k3", hash_a, "model", now=_NOW) == "disabled_polling"


def test_fresh_not_exhausted_row_is_not_suppressed() -> None:
    hash_a = account_hash_from_snapshot(_snapshot(_TOKEN_A))
    table = KimiQuotaTable()
    _hydrate(table, _identity("k3", hash_a, "model"), exhausted=False)

    assert table.suppress("k3", hash_a, "model", now=_NOW) == "not_exhausted"


def test_plan_exhaustion_is_account_global_and_does_not_cross_dimensions() -> None:
    hash_a = account_hash_from_snapshot(_snapshot(_TOKEN_A))
    hash_b = account_hash_from_snapshot(_snapshot(_TOKEN_B))
    table = KimiQuotaTable()
    _hydrate(table, _identity("k3", hash_a, "plan"))

    assert table.suppress("k3", hash_a, "plan", now=_NOW) == "global_dimension"
    assert table.suppress("k3-256k", hash_a, "plan", now=_NOW) == "global_dimension"
    assert table.suppress("k3-extra", hash_a, "plan", now=_NOW) == "global_dimension"
    assert table.suppress("k3", hash_a, "model", now=_NOW) == "not_exhausted"
    assert table.suppress("k3", hash_a, "concurrency", now=_NOW) == "not_exhausted"
    assert table.suppress("k3", hash_b, "plan", now=_NOW) == "not_exhausted"


def test_concurrency_row_does_not_suppress_model() -> None:
    hash_a = account_hash_from_snapshot(_snapshot(_TOKEN_A))
    table = KimiQuotaTable()
    _hydrate(table, _identity("k3", hash_a, "concurrency"))

    assert table.suppress("k3", hash_a, "concurrency", now=_NOW) == "suppressed"
    assert table.suppress("k3", hash_a, "model", now=_NOW) == "not_exhausted"
    assert table.suppress("k3", hash_a, "plan", now=_NOW) == "not_exhausted"


def test_cooldown_key_matches_identity_key_for_the_hydrated_row() -> None:
    hash_a = account_hash_from_snapshot(_snapshot(_TOKEN_A))
    identity = _identity("k3", hash_a, "model")
    table = KimiQuotaTable()
    _hydrate(table, identity)

    assert cooldown_key(identity) == identity_key(identity)
    assert cooldown_identity(identity) is identity
    rebuilt = cooldown_identity(
        {"model": "k3", "account_hash": hash_a, "dimension": "model"}
    )
    assert cooldown_key(rebuilt) == identity_key(identity)
    assert table.suppress("k3", hash_a, "model", now=_NOW) == "suppressed"
    assert _TOKEN_A not in identity_key(identity)


def test_wildcard_and_empty_model_are_rejected() -> None:
    hash_a = account_hash_from_snapshot(_snapshot(_TOKEN_A))
    with pytest.raises(ValueError):
        kimi_quota_identity(model="k*", account_hash=hash_a, dimension="model")
    with pytest.raises(ValueError):
        kimi_quota_identity(model="", account_hash=hash_a, dimension="model")
    with pytest.raises(ValueError):
        kimi_quota_identity(model="k3", account_hash="", dimension="model")
    with pytest.raises(ValueError):
        kimi_quota_identity(model="k3", account_hash=hash_a, dimension="weekly")
    with pytest.raises(ValueError):
        account_hash_from_snapshot(_snapshot(""))


def test_empty_table_does_not_suppress() -> None:
    hash_a = account_hash_from_snapshot(_snapshot(_TOKEN_A))
    table = KimiQuotaTable()

    assert table.suppress("k3", hash_a, "model", now=_NOW) == "not_exhausted"
    assert table.suppress("k3", hash_a, "plan", now=_NOW) == "not_exhausted"
    assert table.suppress("k3", hash_a, "concurrency", now=_NOW) == "not_exhausted"
