"""One immutable credential-plus-contract snapshot per Kimi attempt.

URL, headers, validation, and request transformation reuse the bound
snapshot. A later attempt binds again and sees the file generation that
exists at that bind. The snapshot is not stored on the config class and
is not reused after its token validity window.
"""

from __future__ import annotations

import contextvars
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Optional

from litellm.llms.kimi_code.chat.transformation import (
    KimiCodeAuthenticationError,
    KimiCodeContractError,
)
from litellm.llms.kimi_code.credential_expiry import (
    SAFETY_WINDOW_SECONDS,
    expiry_unix_from_credential,
    kimi_expiry_action,
)
from litellm.llms.kimi_code.credential_path import resolve_kimi_credential_path
from litellm.llms.kimi_code.secure_read import (
    KimiArtifactReadError,
    KimiArtifactSnapshot,
    read_kimi_artifact_snapshot,
)
from litellm.secret_managers.kimi_native_contract import (
    KimiNativeContractError,
    build_outbound_headers,
    resolve_contract,
    resolve_endpoint_url,
)

_ATTEMPT: contextvars.ContextVar[Optional["KimiAttemptSnapshot"]] = contextvars.ContextVar(
    "kimi_attempt_snapshot",
    default=None,
)
# True when the current context's snapshot was bound by a single method that
# must not outlive that method. bind_attempt publishes a durable snapshot.
_ATTEMPT_EPHEMERAL: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "kimi_attempt_snapshot_ephemeral",
    default=False,
)

_FALLBACK_USER_AGENT = "kimi-code-cli/0.29.1"

ReadCredential = Callable[[Path], KimiArtifactSnapshot]
ResolveContractFn = Callable[..., Any]


@dataclass(frozen=True)
class KimiAttemptSnapshot:
    """Frozen credential generation and the native contract bound with it."""

    credential_generation: int
    contract_generation: str
    expires_at_unix: float
    endpoint_url: str
    headers: Mapping[str, str]
    access_token: str


def current_kimi_attempt_snapshot() -> Optional[KimiAttemptSnapshot]:
    """Return the snapshot bound in this context, if any."""

    return _ATTEMPT.get()


def clear_kimi_attempt_snapshot() -> None:
    """Drop the snapshot bound in this context. The next bind reads again."""

    _ATTEMPT.set(None)
    _ATTEMPT_EPHEMERAL.set(False)


def credential_generation_from_artifact(artifact: KimiArtifactSnapshot) -> int:
    """Pack device, inode, mtime_ns, and size into one stable generation id."""

    return hash(
        (
            int(artifact.device),
            int(artifact.inode),
            int(artifact.mtime_ns),
            int(artifact.size),
        )
    )


def mark_kimi_attempt_ephemeral(ephemeral: bool) -> None:
    """Record whether the current context's snapshot outlives this method."""

    _ATTEMPT_EPHEMERAL.set(ephemeral)


def kimi_attempt_is_ephemeral() -> bool:
    return _ATTEMPT_EPHEMERAL.get()


def bind_kimi_attempt_snapshot(
    *,
    now: float,
    api_base: str | None = None,
    read_credential: ReadCredential | None = None,
    resolve_contract_fn: ResolveContractFn | None = None,
    window_seconds: float = SAFETY_WINDOW_SECONDS,
) -> KimiAttemptSnapshot:
    """Read the credential once, then bind URL and headers from that read.

    Near-expiry is decided immediately after the read and before headers
    are built. ``read_credential`` and ``resolve_contract_fn`` are test
    injection points; the defaults are the secure reader and
    ``resolve_contract``.
    """

    del api_base  # canonical URL comes from the contract, not the caller
    resolved = resolve_kimi_credential_path()
    reader = read_credential if read_credential is not None else _default_read_credential
    artifact = reader(Path(resolved.path))
    payload = artifact.payload
    if not isinstance(payload, dict):
        raise KimiCodeAuthenticationError("credential payload is malformed")

    access_token = payload.get("access_token")
    if not isinstance(access_token, str) or not access_token.strip():
        raise KimiCodeAuthenticationError("access token is missing")

    expires_at = expiry_unix_from_credential(payload, now=now)
    decision = kimi_expiry_action(payload, now, window_seconds, expiry=expires_at)
    if decision == "missing" or expires_at is None:
        raise KimiCodeAuthenticationError("credential expiry is missing or malformed")
    if decision != "send":
        # Near-expiry and expiry share the refresh decision. Headers are not
        # built, so a token inside the safety window never reaches Authorization.
        raise KimiCodeAuthenticationError("access token is expired")

    contract_resolver = resolve_contract_fn if resolve_contract_fn is not None else resolve_contract
    try:
        contract = contract_resolver()
    except KimiNativeContractError as exc:
        raise KimiCodeContractError("required descriptor is missing or invalid") from exc

    if contract is None or not getattr(contract, "digest", None):
        contract_generation = "builtin"
    else:
        contract_generation = str(contract.digest)

    headers = build_outbound_headers(
        contract,
        access_token,
        json_body=True,
        fallback_user_agent=_FALLBACK_USER_AGENT,
    )
    endpoint_url = resolve_endpoint_url(contract, "chat_completions")
    snapshot = KimiAttemptSnapshot(
        credential_generation=credential_generation_from_artifact(artifact),
        contract_generation=contract_generation,
        expires_at_unix=float(expires_at),
        endpoint_url=endpoint_url,
        headers=MappingProxyType(dict(headers)),
        access_token=access_token,
    )
    _ATTEMPT.set(snapshot)
    _ATTEMPT_EPHEMERAL.set(False)
    return snapshot


def _default_read_credential(path: Path) -> KimiArtifactSnapshot:
    try:
        return read_kimi_artifact_snapshot(path)
    except KimiArtifactReadError as exc:
        if exc.reason == "unreadable" and "does not exist" in str(exc):
            raise KimiCodeAuthenticationError("credential file is missing") from exc
        if exc.reason == "malformed_json":
            raise KimiCodeAuthenticationError("credential file is unreadable or malformed") from exc
        if exc.reason == "mode":
            raise KimiCodeAuthenticationError("credential file is unreadable or malformed") from exc
        raise KimiCodeAuthenticationError("credential file is unreadable or malformed") from exc


def bind_for_request(
    *,
    now: float | None = None,
    api_base: str | None = None,
) -> KimiAttemptSnapshot:
    """Bind a fresh snapshot for one request attempt."""

    return bind_kimi_attempt_snapshot(
        now=time.time() if now is None else now,
        api_base=api_base,
    )
