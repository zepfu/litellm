"""Codex OAuth inventory loading, token validation, and request detection.

Runtime dependency ``_get_request_header_or_passthrough_alias`` is injected via
:func:`configure_codex_oauth_runtime` (the function lives in the god module and
depends on the pass-through header prefix constant).
"""

from __future__ import annotations

from litellm.integrations.aawm_session_history.waits import track_wait

import ast
import asyncio
import base64
import hashlib
import hmac
import json
import os
import math
import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Optional, Union

import httpx
from fastapi import HTTPException, Request

from litellm.caching.in_memory_cache import InMemoryCache
from litellm.llms.chatgpt.common_utils import (
    CHATGPT_API_BASE,
    get_chatgpt_default_headers,
)
from litellm.proxy.common_utils.http_parsing_utils import _safe_get_request_headers
from litellm.utils import get_model_info
from litellm.secret_managers.codex_oauth_inventory import (
    CodexOAuthCredentialRecord,
    CodexOAuthCredentialSnapshot,
    CodexOAuthInventory,
    CodexOAuthInventoryError,
    CODEX_OAUTH_REDACTED_ACCOUNT_DISPLAY,
    CODEX_OAUTH_REJECTION_CODES,
    codex_oauth_access_token_fingerprint,
    codex_oauth_access_token_rejected,
    load_codex_oauth_inventory,
    notify_codex_oauth_rejection,
    read_codex_oauth_snapshot,
    read_codex_oauth_snapshot_sync,
    record_codex_oauth_rejection,
)

_ORIGINAL_LOAD_CODEX_OAUTH_INVENTORY = load_codex_oauth_inventory

from .policy import canonicalize_openrouter_native_responses_route_family
from .codex_quota_balance import alpha_weekly_paid_credit_observation

_ALPHA_CODEX_USAGE_URL = "https://chatgpt.com/backend-api/wham/usage"
_alpha_codex_usage_cache = InMemoryCache(max_size_in_memory=64, default_ttl=45)
_alpha_codex_usage_lock = asyncio.Lock()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
# Legacy facade symbols retained for decomposition compatibility. The active
# loader below does not consult these paths or enroll credentials from them.
_ANTHROPIC_ADAPTER_CODEX_AUTH_FILE_ENV_VARS = (
    "LITELLM_CODEX_AUTH_FILE",
    "CHATGPT_AUTH_FILE",
)
_ANTHROPIC_ADAPTER_CODEX_TOKEN_DIR_ENV_VARS = (
    "LITELLM_CODEX_TOKEN_DIR",
    "CHATGPT_TOKEN_DIR",
)
_ANTHROPIC_ADAPTER_CODEX_DEFAULT_AUTH_PATHS = (
    "~/.codex/auth.json",
    "~/.codex/auth.json",
    "~/.config/litellm/chatgpt/auth.json",
)
_DIRECT_CODEX_COOLDOWN_BYPASS_CONSUMED_STATE_KEY = "aawm_codex_oauth_direct_cooldown_bypass_consumed"
_PROXY_OWNED_ACCOUNT_DISPLAY_METADATA_KEYS = (
    "codex_oauth_account_display",
    "codex_auto_agent_selected_account_display",
)
_CODEX_OAUTH_AFFINITY_TOKEN_BODY_KEY = "aawm_codex_affinity_token"
_CODEX_OAUTH_RELOAD_LOCK_WAIT_SECONDS = 1.0
_CODEX_OAUTH_AFFINITY_TOKEN_TYPE = "aawm_codex_account_affinity"
_CODEX_OAUTH_AFFINITY_TOKEN_VERSION = 1
_CODEX_OAUTH_AFFINITY_TOKEN_ISSUER = "litellm.aawm.codex_oauth"
_CODEX_OAUTH_AFFINITY_TOKEN_AUDIENCE = "litellm.codex_oauth.affinity"
_CODEX_OAUTH_AFFINITY_TOKEN_TTL_SECONDS = 15 * 60
_CODEX_OAUTH_AFFINITY_TOKEN_ACCOUNT_REF_CLAIM = "account_ref"
_CODEX_OAUTH_AFFINITY_CONTINUATION_STATE_ATTR = "aawm_codex_oauth_affinity_continuation"
_CODEX_OAUTH_REQUEST_SNAPSHOTS_STATE_ATTR = "aawm_codex_oauth_request_snapshots"
_CODEX_OAUTH_REQUEST_INVENTORY_STATE_ATTR = "aawm_codex_oauth_request_inventory"
_ACTIVE_CODEX_OAUTH_INVENTORY: ContextVar[Optional[Union[CodexOAuthInventory, CodexOAuthInventoryError]]] = ContextVar(
    "aawm_codex_oauth_active_inventory", default=None
)

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------
CodexAuthData = dict[str, object]
CodexTokenData = dict[str, object]
OAuthJsonData = dict[str, object]

# ---------------------------------------------------------------------------
# Injected runtime dependencies
# ---------------------------------------------------------------------------
_get_request_header_or_passthrough_alias: Optional[Callable[[Request, str], Optional[str]]] = None


def configure_codex_oauth_runtime(
    *,
    get_request_header_or_passthrough_alias: Callable[[Request, str], Optional[str]],
) -> None:
    """Bind god-module request-header helpers after module load."""
    global _get_request_header_or_passthrough_alias
    _get_request_header_or_passthrough_alias = get_request_header_or_passthrough_alias


# ---------------------------------------------------------------------------
# Auth-value cleaning
# ---------------------------------------------------------------------------


def _clean_codex_auth_value(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


# ---------------------------------------------------------------------------
# Explicit inventory compatibility accessor
# ---------------------------------------------------------------------------


def _get_anthropic_adapter_codex_auth_file_path() -> Optional[Path]:
    """Compatibility accessor for the first explicit enabled inventory record."""
    inventory = load_codex_oauth_inventory()
    return inventory.select_record().auth_path


# ---------------------------------------------------------------------------
# JWT helpers
# ---------------------------------------------------------------------------


def _decode_jwt_claims_without_validation(token: str) -> dict[str, Any]:
    try:
        parts = token.split(".")
        if len(parts) < 2:
            return {}
        payload_b64 = parts[1]
        payload_b64 += "=" * (-len(payload_b64) % 4)
        return json.loads(base64.urlsafe_b64decode(payload_b64).decode("utf-8"))
    except Exception:
        return {}


def _extract_codex_account_id_from_token(token: Optional[str]) -> Optional[str]:
    if not token:
        return None
    claims = _decode_jwt_claims_without_validation(token)
    auth_claims = claims.get("https://api.openai.com/auth")
    if isinstance(auth_claims, dict):
        account_id = auth_claims.get("chatgpt_account_id")
        if isinstance(account_id, str) and account_id:
            return account_id
    return None


# ---------------------------------------------------------------------------
# Token data / validation
# ---------------------------------------------------------------------------


def _get_codex_auth_token_data(auth_data: CodexAuthData) -> CodexTokenData:
    token_data = auth_data.get("tokens")
    if isinstance(token_data, dict):
        return dict(token_data)
    return auth_data


def _get_codex_auth_token_expiry(access_token: str) -> Optional[int]:
    claims = _decode_jwt_claims_without_validation(access_token)
    exp = claims.get("exp")
    if isinstance(exp, (int, float)):
        return int(exp)
    return None


def _codex_auth_access_token_is_valid(token_data: CodexTokenData) -> bool:
    access_token = _clean_codex_auth_value(token_data.get("access_token"))
    if access_token is None:
        return False
    expires_at = token_data.get("expires_at")
    if not isinstance(expires_at, (int, float)):
        expires_at = _get_codex_auth_token_expiry(access_token)
    if not isinstance(expires_at, (int, float)):
        return True
    return time.time() < float(expires_at) - 60


# ---------------------------------------------------------------------------
# Auth data loading
# ---------------------------------------------------------------------------


async def _load_codex_auth_data_from_path(auth_path: Path) -> Optional[CodexAuthData]:
    try:
        auth_data = json.loads(auth_path.read_text())
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(auth_data, dict):
        return None
    return auth_data


@dataclass(frozen=True)
class CodexOAuthRequestAuth:
    """Selected account metadata plus headers, with secrets hidden from repr."""

    account_label: str
    account_hash: str
    lane_key: str
    headers: dict[str, str] = field(repr=False)
    account_display: str = CODEX_OAUTH_REDACTED_ACCOUNT_DISPLAY


class KnownRejectedCodexOAuthCredential(HTTPException):
    """The account identity matched, but OpenAI already rejected this token."""


def codex_oauth_pre_dispatch_auth_failure_phase(error: HTTPException) -> str:
    if isinstance(error, KnownRejectedCodexOAuthCredential):
        return "pre_dispatch_credential_rejected"
    return "pre_dispatch_auth"


@dataclass(frozen=True)
class CodexOAuthAffinityContinuation:
    """Request-local authenticated continuation state without the raw token."""

    declared: bool
    invalid: bool
    token_digest: Optional[str]
    model: str
    session_identity: Optional[str]
    affinity_items: tuple[tuple[str, Any], ...] = ()

    def as_affinity(self) -> Optional[dict[str, Any]]:
        if self.invalid or not self.affinity_items:
            return None
        return dict(self.affinity_items)


def _codex_oauth_account_lane_key(
    *,
    account_label: str,
    account_hash: str,
) -> str:
    """Return a server-owned, secret-safe lane for one configured account."""
    return f"codex-oauth:{account_label}:{account_hash}"


def codex_oauth_inventory_failure_phase(
    inventory: Optional[CodexOAuthInventory],
    affinity: Optional[Mapping[str, Any]],
) -> str:
    """Distinguish a disabled owner from missing inventory or an unverified pin."""
    if affinity is None:
        return "account_inventory_unavailable"
    if inventory is not None and any(
        not record.enabled
        and record.label == affinity.get("codex_oauth_account_label")
        and record.expected_account_hash == affinity.get("codex_oauth_account_hash")
        and _codex_oauth_account_lane_key(
            account_label=record.label, account_hash=record.expected_account_hash
        ) == affinity.get("codex_oauth_lane_key")
        for record in inventory.records
    ):
        return "affinity_account_disabled"
    return "affinity_account_unavailable"


def _codex_oauth_request_snapshot_cache_key(
    record: CodexOAuthCredentialRecord,
) -> tuple[str, str, Optional[str]]:
    return (
        record.label,
        str(record.auth_path),
        record.expected_account_hash,
    )


def _peek_request_codex_oauth_inventory(
    request: Request,
) -> Optional[Union[CodexOAuthInventory, CodexOAuthInventoryError]]:
    inventory = getattr(
        request.state,
        _CODEX_OAUTH_REQUEST_INVENTORY_STATE_ATTR,
        None,
    )
    if isinstance(inventory, (CodexOAuthInventory, CodexOAuthInventoryError)):
        return inventory
    return None


def _store_request_codex_oauth_inventory(
    request: Request,
    inventory: Union[CodexOAuthInventory, CodexOAuthInventoryError],
) -> None:
    setattr(
        request.state,
        _CODEX_OAUTH_REQUEST_INVENTORY_STATE_ATTR,
        inventory,
    )


def _request_codex_oauth_inventory_binding(
    request: Request,
    inventory: Optional[CodexOAuthInventory] = None,
) -> Optional[Union[CodexOAuthInventory, CodexOAuthInventoryError]]:
    if inventory is not None:
        return inventory
    return _peek_request_codex_oauth_inventory(request)


@contextmanager
def _bind_active_codex_oauth_inventory(
    inventory: Optional[Union[CodexOAuthInventory, CodexOAuthInventoryError]],
) -> Iterator[Optional[Union[CodexOAuthInventory, CodexOAuthInventoryError]]]:
    token = _ACTIVE_CODEX_OAUTH_INVENTORY.set(inventory)
    try:
        yield inventory
    finally:
        _ACTIVE_CODEX_OAUTH_INVENTORY.reset(token)


def _codex_oauth_inventory_unavailable_error() -> CodexOAuthInventoryError:
    return CodexOAuthInventoryError("Codex OAuth inventory is unavailable.")


def resolve_codex_oauth_inventory(
    inventory: Optional[CodexOAuthInventory] = None,
) -> CodexOAuthInventory:
    """Reuse the request-scoped inventory, else load a fresh overlay snapshot."""
    if inventory is not None:
        return inventory
    cached = _ACTIVE_CODEX_OAUTH_INVENTORY.get()
    if isinstance(cached, CodexOAuthInventoryError):
        raise cached
    if isinstance(cached, CodexOAuthInventory):
        return cached
    from litellm.secret_managers import codex_oauth_inventory as inventory_mod

    return inventory_mod.load_codex_oauth_inventory()


async def _load_request_codex_oauth_inventory(
    request: Request,
) -> CodexOAuthInventory:
    """Load inventory/overlay off-loop once and reuse it for this request."""
    cached = _peek_request_codex_oauth_inventory(request)
    if isinstance(cached, CodexOAuthInventoryError):
        raise cached
    if isinstance(cached, CodexOAuthInventory):
        return cached
    from litellm.secret_managers import codex_oauth_inventory as inventory_mod

    local_loader = load_codex_oauth_inventory
    live_loader = inventory_mod.load_codex_oauth_inventory
    try:
        if local_loader is not _ORIGINAL_LOAD_CODEX_OAUTH_INVENTORY:
            inventory = await asyncio.to_thread(local_loader)
        elif live_loader is _ORIGINAL_LOAD_CODEX_OAUTH_INVENTORY:
            inventory = await inventory_mod.load_codex_oauth_inventory_async()
        else:
            inventory = await asyncio.to_thread(live_loader)
    except asyncio.CancelledError:
        raise
    except CodexOAuthInventoryError as exc:
        _store_request_codex_oauth_inventory(request, exc)
        raise
    except Exception:
        wrapped = _codex_oauth_inventory_unavailable_error()
        _store_request_codex_oauth_inventory(request, wrapped)
        raise wrapped from None
    _store_request_codex_oauth_inventory(request, inventory)
    return inventory


def _get_codex_oauth_request_snapshots(
    request: Request,
) -> dict[
    tuple[str, str, Optional[str]],
    Union[CodexOAuthCredentialSnapshot, CodexOAuthInventoryError],
]:
    snapshots = getattr(
        request.state,
        _CODEX_OAUTH_REQUEST_SNAPSHOTS_STATE_ATTR,
        None,
    )
    if not isinstance(snapshots, dict):
        snapshots = {}
        setattr(
            request.state,
            _CODEX_OAUTH_REQUEST_SNAPSHOTS_STATE_ATTR,
            snapshots,
        )
    return snapshots


def _invalidate_codex_oauth_request_snapshot(
    request: Request,
    record: CodexOAuthCredentialRecord,
) -> None:
    snapshots = _get_codex_oauth_request_snapshots(request)
    snapshots.pop(_codex_oauth_request_snapshot_cache_key(record), None)


def _codex_oauth_candidate_identity(
    candidate: dict[str, Any],
) -> Optional[dict[str, str]]:
    """Return the safe selected-account identity carried by a candidate."""
    account_label = _clean_codex_auth_value(candidate.get("codex_oauth_account_label"))
    account_hash = _clean_codex_auth_value(candidate.get("codex_oauth_account_hash"))
    lane_key = _clean_codex_auth_value(candidate.get("codex_oauth_lane_key"))
    present_count = sum(value is not None for value in (account_label, account_hash, lane_key))
    if present_count == 0:
        return None
    if present_count != 3:
        raise HTTPException(
            status_code=500,
            detail="Selected Codex OAuth account context is incomplete.",
        )
    assert account_label is not None
    assert account_hash is not None
    assert lane_key is not None
    expected_lane = _codex_oauth_account_lane_key(
        account_label=account_label,
        account_hash=account_hash,
    )
    if lane_key != expected_lane:
        raise HTTPException(
            status_code=500,
            detail="Selected Codex OAuth account lane is invalid.",
        )
    return {
        "account_label": account_label,
        "account_hash": account_hash,
        "lane_key": lane_key,
    }


def _remove_proxy_owned_account_display_fields(candidate: dict[str, Any]) -> None:
    """Client input is untrusted for proxy-owned account display fields."""
    for key in _PROXY_OWNED_ACCOUNT_DISPLAY_METADATA_KEYS:
        candidate.pop(key, None)
        metadata = candidate.get("litellm_metadata")
        if isinstance(metadata, dict):
            metadata.pop(key, None)


def _validated_codex_account_display(
    *,
    candidate: dict[str, Any],
    loaded: CodexOAuthRequestAuth,
) -> str:
    identity = _codex_oauth_candidate_identity(candidate)
    if (
        identity is None
        or identity["account_label"] != loaded.account_label
        or identity["account_hash"] != loaded.account_hash
        or identity["lane_key"] != loaded.lane_key
    ):
        return CODEX_OAUTH_REDACTED_ACCOUNT_DISPLAY
    return _clean_codex_auth_value(loaded.account_display) or CODEX_OAUTH_REDACTED_ACCOUNT_DISPLAY


def _bind_codex_oauth_candidate_to_request(
    request: Request,
    candidate: dict[str, Any],
) -> Optional[dict[str, str]]:
    """Bind only the safe selected-account identity to this request."""
    identity = _codex_oauth_candidate_identity(candidate)
    if identity is None:
        setattr(request.state, "aawm_codex_oauth_selected_account", None)
        return None
    bound = {
        **identity,
        "model": str(candidate.get("model") or ""),
    }
    from .policy import CODEX_AUTO_AGENT_NATIVE_PROVIDER

    provider = _clean_codex_auth_value(candidate.get("provider"))
    if provider == CODEX_AUTO_AGENT_NATIVE_PROVIDER:
        bound["provider"] = provider
        account_display = _clean_codex_auth_value(candidate.get("codex_oauth_account_display"))
        if account_display is not None:
            bound["account_display"] = account_display
    credential_affinity = _clean_codex_auth_value(candidate.get("codex_oauth_credential_affinity"))
    if credential_affinity is not None:
        bound["credential_affinity"] = credential_affinity
    setattr(request.state, "aawm_codex_oauth_selected_account", bound)
    return dict(bound)


def _get_bound_codex_oauth_candidate_identity(
    request: Request,
) -> Optional[dict[str, str]]:
    bound = getattr(request.state, "aawm_codex_oauth_selected_account", None)
    if not isinstance(bound, dict):
        return None
    candidate = {
        "codex_oauth_account_label": bound.get("account_label"),
        "codex_oauth_account_hash": bound.get("account_hash"),
        "codex_oauth_lane_key": bound.get("lane_key"),
    }
    identity = _codex_oauth_candidate_identity(candidate)
    if identity is None:
        return None
    identity["model"] = str(bound.get("model") or "")
    credential_affinity = _clean_codex_auth_value(bound.get("credential_affinity"))
    if credential_affinity is not None:
        identity["credential_affinity"] = credential_affinity
    return identity


def _codex_oauth_responses_target_url() -> str:
    """Return the OAuth-only ChatGPT Codex Responses target."""
    return f"{(os.getenv('CHATGPT_API_BASE') or CHATGPT_API_BASE).rstrip('/')}/responses"


def _codex_oauth_credential_snapshot_is_valid(
    credential: CodexOAuthCredentialSnapshot,
) -> bool:
    if codex_oauth_access_token_rejected(credential.access_token):
        return False
    if credential.expires_at is None:
        return True
    return time.time() < credential.expires_at - 60


def _validate_codex_oauth_request_credential(
    credential: CodexOAuthCredentialSnapshot,
) -> None:
    if _codex_oauth_credential_snapshot_is_valid(credential):
        return
    error = (
        KnownRejectedCodexOAuthCredential
        if codex_oauth_access_token_rejected(credential.access_token)
        else HTTPException
    )
    raise error(
        status_code=500,
        detail=(
            f"Codex OAuth credential '{credential.record.label}' "
            f"(account_hash={credential.account_hash}) is expired or invalid. "
            "The provider-status sidecar owns Codex auth refresh; confirm the "
            "configured account can be refreshed."
        ),
    )


async def _load_codex_oauth_headers_for_record(
    request: Request,
    record: CodexOAuthCredentialRecord,
) -> CodexOAuthRequestAuth:
    """Build headers from one bounded, generation-aware credential snapshot."""
    snapshots = _get_codex_oauth_request_snapshots(request)
    snapshot_key = _codex_oauth_request_snapshot_cache_key(record)
    credential = snapshots.get(snapshot_key)
    if isinstance(credential, CodexOAuthInventoryError):
        raise HTTPException(status_code=500, detail=str(credential)) from None
    try:
        if credential is None:
            credential = await read_codex_oauth_snapshot(record)
        if codex_oauth_access_token_rejected(credential.access_token):
            # The first observer may have raced a sidecar restart or another
            # request. Never wait for the writer while holding a shared lock.
            await _notify_codex_rejection_once(
                request, record, codex_oauth_access_token_fingerprint(credential.access_token)
            )
            credential = await read_codex_oauth_snapshot(record)
    except CodexOAuthInventoryError as exc:
        snapshots[snapshot_key] = exc
        raise HTTPException(status_code=500, detail=str(exc)) from None
    snapshots[snapshot_key] = credential
    _validate_codex_oauth_request_credential(credential)

    headers = _safe_get_request_headers(request)
    assert _get_request_header_or_passthrough_alias is not None
    session_id = (
        _get_request_header_or_passthrough_alias(request, "session_id")
        or headers.get("x-claude-code-session-id")
        or headers.get("X-Claude-Code-Session-Id")
        or _clean_codex_auth_value(headers.get("session-id"))
    )

    return CodexOAuthRequestAuth(
        account_label=record.label,
        account_hash=credential.account_hash,
        lane_key=_codex_oauth_account_lane_key(
            account_label=record.label,
            account_hash=credential.account_hash,
        ),
        headers=get_chatgpt_default_headers(
            access_token=credential.access_token,
            account_id=credential.account_id,
            session_id=session_id,
        ),
        account_display=(credential.account_display or CODEX_OAUTH_REDACTED_ACCOUNT_DISPLAY),
    )


def _load_codex_oauth_headers_for_record_sync(
    request: Request,
    record: CodexOAuthCredentialRecord,
) -> CodexOAuthRequestAuth:
    """Run the read-only credential loader without an async credential path."""
    snapshots = _get_codex_oauth_request_snapshots(request)
    snapshot_key = _codex_oauth_request_snapshot_cache_key(record)
    credential = snapshots.get(snapshot_key)
    if isinstance(credential, CodexOAuthInventoryError):
        raise HTTPException(status_code=500, detail=str(credential)) from None
    if credential is None:
        try:
            credential = read_codex_oauth_snapshot_sync(record)
        except CodexOAuthInventoryError as exc:
            snapshots[snapshot_key] = exc
            raise HTTPException(status_code=500, detail=str(exc)) from None
        snapshots[snapshot_key] = credential
    _validate_codex_oauth_request_credential(credential)

    headers = _safe_get_request_headers(request)
    assert _get_request_header_or_passthrough_alias is not None
    session_id = (
        _get_request_header_or_passthrough_alias(request, "session_id")
        or headers.get("x-claude-code-session-id")
        or headers.get("X-Claude-Code-Session-Id")
        or _clean_codex_auth_value(headers.get("session-id"))
    )

    return CodexOAuthRequestAuth(
        account_label=record.label,
        account_hash=credential.account_hash,
        lane_key=_codex_oauth_account_lane_key(
            account_label=record.label,
            account_hash=credential.account_hash,
        ),
        headers=get_chatgpt_default_headers(
            access_token=credential.access_token,
            account_id=credential.account_id,
            session_id=session_id,
        ),
        account_display=(credential.account_display or CODEX_OAUTH_REDACTED_ACCOUNT_DISPLAY),
    )


def _load_locked_codex_oauth_headers_for_record_sync(
    request: Request,
    record: CodexOAuthCredentialRecord,
) -> CodexOAuthRequestAuth:
    """Read one credential under the shared advisory lock used with its writer."""
    from litellm.secret_managers.credential_file_lock import credential_file_lock

    _invalidate_codex_oauth_request_snapshot(request, record)
    with credential_file_lock(record.lock_path, shared=True):
        return _load_codex_oauth_headers_for_record_sync(request, record)


@track_wait("credential_resolution")
async def _load_local_codex_auth_selection(
    request: Request,
    *,
    account_label: Optional[str] = None,
    model: Optional[str] = None,
) -> CodexOAuthRequestAuth:
    """Select from the explicit inventory and load exactly that record."""
    try:
        inventory = await _load_request_codex_oauth_inventory(request)
        record = inventory.select_record(label=account_label, model=model)
    except CodexOAuthInventoryError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from None
    return await _load_codex_oauth_headers_for_record(request, record)


async def poll_alpha_codex_weekly_paid_credits(
    request: Request, *, account_label: str, account_hash: str
) -> Optional[dict[str, Any]]:
    """Read usage and report a confirmed rejection to the refresh owner."""
    async with _alpha_codex_usage_lock:
        auth = await _load_local_codex_auth_selection(request, account_label=account_label)
        try:
            return await _read_alpha_codex_usage(request, auth, account_hash)
        except KnownRejectedCodexOAuthCredential:
            # Re-read once. The loader refuses the rejected generation if
            # refresh failed, so this GET can only use a replacement token.
            refreshed = await _load_local_codex_auth_selection(request, account_label=account_label)
            return await _read_alpha_codex_usage(request, refreshed, account_hash)


async def _read_alpha_codex_usage(
    request: Request, auth: CodexOAuthRequestAuth, account_hash: str
) -> Optional[dict[str, Any]]:
    if auth.account_hash != account_hash:
        return None
    fingerprint = _codex_oauth_auth_fingerprint(auth)
    cache_key = f"{account_hash}:{fingerprint}"
    cached = _alpha_codex_usage_cache.get_cache(cache_key)
    if cached is not None:
        return cached or None
    observation = None
    try:
        async with httpx.AsyncClient(timeout=2.0) as client:
            response = await asyncio.wait_for(
                client.get(
                    _ALPHA_CODEX_USAGE_URL,
                    headers={
                        name: auth.headers[name]
                        for name in ("Authorization", "ChatGPT-Account-Id")
                    },
                ),
                timeout=2.0,
            )
        if response.is_success:
            usage = response.json()
            if isinstance(usage, Mapping):
                observation = alpha_weekly_paid_credit_observation(
                    usage, account_hash=account_hash, observed_at=time.time()
                )
        elif response.status_code == 401:
            rejection = response.json()
            error = rejection.get("error") if isinstance(rejection, Mapping) else None
            if isinstance(error, Mapping) and error.get("code") in CODEX_OAUTH_REJECTION_CODES:
                await _report_codex_oauth_rejection(request, auth.account_label, fingerprint)
                raise KnownRejectedCodexOAuthCredential(
                    status_code=401, detail="Codex usage rejected the selected credential."
                )
    except (httpx.HTTPError, asyncio.TimeoutError, ValueError):
        pass
    _alpha_codex_usage_cache.set_cache(
        cache_key, observation or {}, ttl=45 if observation else 5
    )
    return observation


@track_wait("credential_resolution")
async def _load_bound_codex_oauth_auth(
    request: Request,
) -> CodexOAuthRequestAuth:
    """Load exactly the server-selected account or fail closed without secrets."""
    identity = _get_bound_codex_oauth_candidate_identity(request)
    if identity is None:
        raise HTTPException(
            status_code=429,
            detail={
                "error": {
                    "message": ("Codex OAuth dispatch requires a server-selected " "configured account."),
                    "type": "rate_limit_error",
                    "code": "aawm_codex_auto_agent_candidate_unavailable",
                },
                "failure_phase": "pre_dispatch_auth",
                "attempted_provider_call": False,
            },
        )
    try:
        selection = await _load_local_codex_auth_selection(
            request,
            account_label=identity["account_label"],
            model=identity["model"] or None,
        )
    except HTTPException:
        raise HTTPException(
            status_code=429,
            detail={
                "error": {
                    "message": ("Selected Codex OAuth account is not currently " "authentication-ready."),
                    "type": "rate_limit_error",
                    "code": "aawm_codex_auto_agent_candidate_unavailable",
                },
                "failure_phase": "pre_dispatch_auth",
                "attempted_provider_call": False,
            },
        ) from None
    if selection.account_hash != identity["account_hash"] or selection.lane_key != identity["lane_key"]:
        raise HTTPException(
            status_code=429,
            detail={
                "error": {
                    "message": ("Selected Codex OAuth account identity changed before " "dispatch."),
                    "type": "rate_limit_error",
                    "code": "aawm_codex_auto_agent_candidate_unavailable",
                },
                "failure_phase": "pre_dispatch_auth",
                "attempted_provider_call": False,
            },
        )
    _record_codex_oauth_dispatched_auth(request, selection)
    return selection


async def _load_local_codex_auth_headers(request: Request) -> dict[str, str]:
    """Compatibility wrapper for the current first-eligible account consumer."""
    selection = await _load_local_codex_auth_selection(request)
    return dict(selection.headers)


# ---------------------------------------------------------------------------
# OPENAI-024: token_invalidated recovery. Auth invalidation is not capacity:
# it never applies a quota cooldown. Only the access token that was rejected
# is excluded, so an atomic credential rotation is immediately eligible.
# ---------------------------------------------------------------------------

_CODEX_OAUTH_INVALIDATION_RECOVERY_STATE_ATTR = "aawm_codex_oauth_invalidation_recovery"


def _codex_oauth_auth_fingerprint(auth: "CodexOAuthRequestAuth") -> str:
    return codex_oauth_access_token_fingerprint(auth.headers.get("Authorization", "").removeprefix("Bearer "))


async def _notify_codex_rejection_once(
    request: Request, record: CodexOAuthCredentialRecord, fingerprint: str
) -> None:
    state = _get_codex_oauth_invalidation_recovery_state(request)
    notified = state.setdefault("notified", set())
    if fingerprint in notified:
        return
    notified.add(fingerprint)
    await asyncio.to_thread(notify_codex_oauth_rejection, record, fingerprint)


async def _report_codex_oauth_rejection(request: Request, account_label: str, fingerprint: str) -> None:
    record_codex_oauth_rejection(fingerprint)
    inventory = _peek_request_codex_oauth_inventory(request)
    if isinstance(inventory, CodexOAuthInventory):
        try:
            record = inventory.select_record(label=account_label)
        except CodexOAuthInventoryError:
            return
        await _notify_codex_rejection_once(request, record, fingerprint)


async def record_codex_oauth_token_rejection(request: Request, account_label: str) -> None:
    """Report the dispatched generation before the existing one-shot reload."""
    state = _get_codex_oauth_invalidation_recovery_state(request)
    fingerprint = state["fingerprints"].get(account_label)
    if fingerprint is not None:
        await _report_codex_oauth_rejection(request, account_label, fingerprint)


def _get_codex_oauth_invalidation_recovery_state(
    request: Request,
) -> dict[str, Any]:
    state = getattr(request.state, _CODEX_OAUTH_INVALIDATION_RECOVERY_STATE_ATTR, None)
    if not isinstance(state, dict):
        state = {"fingerprints": {}, "reloaded": set()}
        setattr(
            request.state,
            _CODEX_OAUTH_INVALIDATION_RECOVERY_STATE_ATTR,
            state,
        )
    return state


def _record_codex_oauth_credential_reload_outcome(
    request: Request,
    *,
    account_label: str,
    outcome: str,
) -> None:
    if not account_label:
        return
    state = _get_codex_oauth_invalidation_recovery_state(request)
    outcomes = state.setdefault("reload_outcomes", {})
    if isinstance(outcomes, dict):
        outcomes[account_label] = outcome


def get_codex_oauth_credential_reload_outcome(
    request: Request,
    *,
    account_label: str,
) -> str:
    """Return the request-local bounded reread outcome for one label."""
    cleaned_label = _clean_codex_auth_value(account_label)
    if cleaned_label is None:
        return "not_attempted"
    state = getattr(
        request.state,
        _CODEX_OAUTH_INVALIDATION_RECOVERY_STATE_ATTR,
        None,
    )
    if not isinstance(state, dict):
        return "not_attempted"
    outcomes = state.get("reload_outcomes")
    if not isinstance(outcomes, dict):
        return "not_attempted"
    outcome = outcomes.get(cleaned_label)
    if outcome not in {
        "not_attempted",
        "reloaded",
        "unchanged_already_reloaded",
        "lock_contention",
    }:
        return "not_attempted"
    return str(outcome)


def _record_codex_oauth_dispatched_auth(
    request: Request,
    auth: "CodexOAuthRequestAuth",
) -> None:
    state = _get_codex_oauth_invalidation_recovery_state(request)
    state["fingerprints"][auth.account_label] = _codex_oauth_auth_fingerprint(auth)


@track_wait("credential_reload")
async def reload_codex_oauth_credential_after_token_invalidated(
    request: Request,
    *,
    account_label: str,
    model: Optional[str] = None,
    expected_account_hash: Optional[str] = None,
    expected_lane_key: Optional[str] = None,
) -> Optional["CodexOAuthRequestAuth"]:
    """Re-read the selected managed credential once after token_invalidated.

    The re-read runs under the account's existing credential file lock and
    returns fresh auth only when the token material changed since dispatch.
    Returns ``None`` (never raises) when the material is unchanged, the
    account was already re-read for this request, no dispatch fingerprint
    exists, the credential is not readable, or brief lock contention outlasts
    the bounded delay; callers then traverse other eligible accounts
    (replay-safe requests) or signal redispatch-required.
    """
    cleaned_label = _clean_codex_auth_value(account_label)
    if cleaned_label is None:
        return None
    state = getattr(request.state, _CODEX_OAUTH_INVALIDATION_RECOVERY_STATE_ATTR, None)
    if not isinstance(state, dict):
        return None
    reloaded = state.setdefault("reloaded", set())
    if cleaned_label in reloaded:
        _record_codex_oauth_credential_reload_outcome(
            request,
            account_label=cleaned_label,
            outcome="unchanged_already_reloaded",
        )
        return None
    prior_fingerprint = state.get("fingerprints", {}).get(cleaned_label)
    if prior_fingerprint is None:
        _record_codex_oauth_credential_reload_outcome(
            request,
            account_label=cleaned_label,
            outcome="unchanged_already_reloaded",
        )
        return None
    from litellm.secret_managers.credential_file_lock import CredentialFileLockError

    try:
        inventory = await _load_request_codex_oauth_inventory(request)
        record = inventory.select_record(label=cleaned_label, model=model)
    except CodexOAuthInventoryError:
        _record_codex_oauth_credential_reload_outcome(
            request,
            account_label=cleaned_label,
            outcome="unchanged_already_reloaded",
        )
        return None
    deadline = time.monotonic() + _CODEX_OAUTH_RELOAD_LOCK_WAIT_SECONDS
    while True:
        try:
            selection = await asyncio.to_thread(
                _load_locked_codex_oauth_headers_for_record_sync,
                request,
                record,
            )
            break
        except CredentialFileLockError:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _record_codex_oauth_credential_reload_outcome(
                    request,
                    account_label=cleaned_label,
                    outcome="lock_contention",
                )
                return None
            await asyncio.sleep(min(remaining, 0.025))
        except HTTPException:
            reloaded.add(cleaned_label)
            _record_codex_oauth_credential_reload_outcome(
                request,
                account_label=cleaned_label,
                outcome="unchanged_already_reloaded",
            )
            return None

    reloaded.add(cleaned_label)
    if _codex_oauth_auth_fingerprint(selection) == prior_fingerprint:
        _record_codex_oauth_credential_reload_outcome(
            request,
            account_label=cleaned_label,
            outcome="unchanged_already_reloaded",
        )
        return None
    if (expected_account_hash is not None and selection.account_hash != expected_account_hash) or (
        expected_lane_key is not None and selection.lane_key != expected_lane_key
    ):
        _record_codex_oauth_credential_reload_outcome(
            request,
            account_label=cleaned_label,
            outcome="unchanged_already_reloaded",
        )
        return None
    _record_codex_oauth_dispatched_auth(request, selection)
    _record_codex_oauth_credential_reload_outcome(
        request,
        account_label=cleaned_label,
        outcome="reloaded",
    )
    return selection


# ---------------------------------------------------------------------------
# Direct concrete Responses inventory binding (OPENAI-006)
# ---------------------------------------------------------------------------


def _endpoint_is_openai_responses_path(endpoint: str) -> bool:
    endpoint_path = httpx.URL(endpoint).path.rstrip("/")
    if not endpoint_path.startswith("/"):
        endpoint_path = "/" + endpoint_path
    return (
        endpoint_path == "/responses"
        or endpoint_path == "/v1/responses"
        or endpoint_path.startswith("/responses/")
        or endpoint_path.startswith("/v1/responses/")
    )


def _normalize_supported_endpoint_set(endpoints: Any) -> set[str]:
    if not isinstance(endpoints, (list, tuple, set)):
        return set()
    normalized: set[str] = set()
    for endpoint in endpoints:
        cleaned = _clean_codex_auth_value(endpoint)
        if cleaned is None:
            continue
        path = cleaned if cleaned.startswith("/") else f"/{cleaned}"
        normalized.add(path.rstrip("/") or "/")
    return normalized


def _load_direct_codex_oauth_model_cost_maps() -> tuple[dict[str, Any], ...]:
    """Return configured model catalogs without hardcoding target names."""
    maps: list[dict[str, Any]] = []
    try:
        from litellm.proxy.pass_through_endpoints.aawm_request_policy.codex_tool_policy import (
            load_bundled_model_cost_map_for_codex_policy,
        )

        bundled = load_bundled_model_cost_map_for_codex_policy()
        if isinstance(bundled, dict) and bundled:
            maps.append(bundled)
    except Exception:
        pass
    try:
        import litellm as _litellm

        live = getattr(_litellm, "model_cost", None)
        if isinstance(live, dict) and live:
            maps.append(live)
    except Exception:
        pass
    return tuple(maps)


def _iter_direct_codex_oauth_model_info_entries(
    model: str,
) -> list[dict[str, Any]]:
    cleaned = _clean_codex_auth_value(model)
    if cleaned is None:
        return []
    bare = cleaned.split("/", 1)[-1]
    lookup_keys = (cleaned, bare, f"chatgpt/{bare}")
    entries: list[dict[str, Any]] = []
    seen: set[int] = set()
    for cost_map in _load_direct_codex_oauth_model_cost_maps():
        for key in lookup_keys:
            info = cost_map.get(key)
            if not isinstance(info, dict):
                continue
            marker = id(info)
            if marker in seen:
                continue
            seen.add(marker)
            entries.append(info)
    return entries


def _model_info_is_chatgpt_codex_inventory_target(info: Mapping[str, Any]) -> bool:
    """Classify ChatGPT/Codex inventory targets from structured model metadata."""
    provider = str(info.get("litellm_provider") or "").strip().lower()
    if provider == "chatgpt":
        return True
    if provider != "openai":
        return False
    endpoints = _normalize_supported_endpoint_set(info.get("supported_endpoints"))
    if "/v1/responses" not in endpoints and "/responses" not in endpoints:
        return False
    # Dual public chat+responses OpenAI API models stay on API-key routes.
    # Codex/ChatGPT inventory targets are responses-catalogued without chat
    # completions (gpt-5.6-*, exclusive codex rows, chatgpt-provider twins).
    has_chat_completions = any(
        endpoint == "/v1/chat/completions" or endpoint.endswith("/chat/completions") for endpoint in endpoints
    )
    return not has_chat_completions


def _snapshot_lists_openai_codex_responses_model(model: str) -> bool:
    """True when the active alias snapshot lists model on openai/codex_responses."""
    cleaned = _clean_codex_auth_value(model)
    if cleaned is None:
        return False
    bare = cleaned.split("/", 1)[-1]
    try:
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing.snapshot_select import (
            get_active_routing_snapshot,
        )
    except Exception:
        return False
    try:
        snapshot = get_active_routing_snapshot()
    except Exception:
        return False
    if snapshot is None:
        return False
    aliases = getattr(snapshot, "aliases", None)
    if not isinstance(aliases, Mapping):
        return False
    for alias in aliases.values():
        candidates = getattr(alias, "candidates", ()) or ()
        for candidate in candidates:
            provider = str(getattr(candidate, "provider", "") or "").strip().lower()
            route_family = str(getattr(candidate, "route_family", "") or "").strip().lower()
            candidate_model = _clean_codex_auth_value(getattr(candidate, "model", None))
            if provider != "openai" or route_family != "codex_responses":
                continue
            if candidate_model is None:
                continue
            if candidate_model == cleaned or candidate_model.split("/", 1)[-1] == bare:
                return True
    return False


def _is_direct_codex_oauth_inventory_model(model: Any) -> bool:
    """True when model is a configured ChatGPT/Codex inventory target."""
    cleaned = _clean_codex_auth_value(model)
    if cleaned is None:
        return False
    if _snapshot_lists_openai_codex_responses_model(cleaned):
        return True
    bare = cleaned.split("/", 1)[-1]
    # A chatgpt/* catalog twin is authoritative ChatGPT/Codex inventory metadata
    # even when the bare OpenAI row also advertises dual public chat endpoints.
    for cost_map in _load_direct_codex_oauth_model_cost_maps():
        twin = cost_map.get(f"chatgpt/{bare}")
        if isinstance(twin, dict) and _model_info_is_chatgpt_codex_inventory_target(twin):
            return True
    for info in _iter_direct_codex_oauth_model_info_entries(cleaned):
        if _model_info_is_chatgpt_codex_inventory_target(info):
            return True
    return False


def _direct_codex_oauth_concrete_model_name(model: Any) -> Optional[str]:
    """Return cleaned model when it is a ChatGPT/Codex inventory target."""
    cleaned = _clean_codex_auth_value(model)
    if cleaned is None:
        return None
    if _is_direct_codex_oauth_inventory_model(cleaned):
        return cleaned
    return None


def _should_bind_direct_codex_oauth_inventory(
    request: Request,
    *,
    endpoint: str,
    request_body: Optional[dict[str, Any]] = None,
) -> bool:
    """True when a direct Responses request must use server Codex OAuth inventory.

    - Explicit inventory-classified models always bind.
    - When inventory is configured, every explicit Responses model binds.
    - Model-less requests bind only under the Codex-native auth contract.
    """
    if not _endpoint_is_openai_responses_path(endpoint):
        return False
    body = request_body if isinstance(request_body, dict) else {}
    cleaned_model = _clean_codex_auth_value(body.get("model"))
    if cleaned_model is not None:
        return _is_direct_codex_oauth_inventory_model(cleaned_model) or bool(
            os.getenv("LITELLM_CODEX_OAUTH_INVENTORY", "").strip()
        )
    # Model-less: only the established Codex-native auth contract is non-model-scoped.
    return _request_uses_codex_native_auth(request)


def _direct_codex_oauth_affinity_from_session_owner(
    owner_affinity: Optional[dict[str, Any]],
    *,
    model: str,
) -> Optional[dict[str, Any]]:
    """Keep only openai/codex account pins from durable session ownership."""
    if not isinstance(owner_affinity, dict):
        return None
    provider = str(owner_affinity.get("provider") or "").strip().lower()
    route_family = str(owner_affinity.get("route_family") or "").strip().lower()
    if provider and provider not in {"openai"}:
        return None
    if route_family and route_family not in {
        "codex_oauth",
        "codex_responses",
        "openai_responses",
    }:
        return None
    label = _clean_codex_auth_value(owner_affinity.get("codex_oauth_account_label"))
    account_hash = _clean_codex_auth_value(owner_affinity.get("codex_oauth_account_hash"))
    lane_key = _clean_codex_auth_value(owner_affinity.get("codex_oauth_lane_key"))
    if not all((label, account_hash, lane_key)):
        return None
    return {
        "provider": "openai",
        "model": str(owner_affinity.get("model") or model),
        "route_family": str(owner_affinity.get("route_family") or "codex_responses"),
        "last_resort": False,
        "codex_oauth_account_label": label,
        "codex_oauth_account_hash": account_hash,
        "codex_oauth_lane_key": lane_key,
        "affinity_state_source": owner_affinity.get(
            "affinity_state_source"
        ) or "session_owner",
    }


def _codex_oauth_affinity_token_request_state(
    *,
    body: dict[str, Any],
) -> tuple[Optional[str], bool]:
    """Return one matching token and whether the request declared one.

    The token is an internal server-state carrier. Repeating it in both the
    top-level body and metadata is accepted only when the values match exactly;
    malformed or conflicting copies are declared but invalid and must not fall
    through to fresh account selection.
    """
    values: list[str] = []
    malformed = False
    containers: list[dict[str, Any]] = [body]
    metadata = body.get("litellm_metadata")
    if isinstance(metadata, dict):
        containers.append(metadata)
    for container in containers:
        if _CODEX_OAUTH_AFFINITY_TOKEN_BODY_KEY not in container:
            continue
        raw_token = container.get(_CODEX_OAUTH_AFFINITY_TOKEN_BODY_KEY)
        cleaned_token = _clean_codex_auth_value(raw_token)
        if cleaned_token is None:
            malformed = True
        else:
            values.append(cleaned_token)
    if not values:
        return None, malformed
    if malformed or any(value != values[0] for value in values[1:]):
        return None, True
    return values[0], True


def _codex_oauth_affinity_token_from_request(
    *,
    body: dict[str, Any],
) -> Optional[str]:
    """Return one well-shaped affinity token, without trusting its claims."""
    token, _declared = _codex_oauth_affinity_token_request_state(body=body)
    return token


def _remove_codex_oauth_affinity_token_from_body(
    body: dict[str, Any],
) -> None:
    """Keep internal continuation state out of the provider wire body."""
    body.pop(_CODEX_OAUTH_AFFINITY_TOKEN_BODY_KEY, None)
    metadata = body.get("litellm_metadata")
    if isinstance(metadata, dict):
        metadata.pop(_CODEX_OAUTH_AFFINITY_TOKEN_BODY_KEY, None)


def _codex_oauth_affinity_token_digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _codex_oauth_affinity_token_invalid_exception(
    *,
    message: str = ("Codex OAuth continuation affinity state is invalid, expired, " "or unavailable."),
) -> HTTPException:
    return HTTPException(
        status_code=400,
        detail={
            "error": {
                "message": message,
                "type": "invalid_request_error",
                "code": "aawm_codex_oauth_affinity_token_invalid",
            },
            "failure_phase": "authenticated_continuation_validation",
            "attempted_provider_call": False,
            "alternate_accounts_considered": False,
            "continuation_portable": False,
        },
    )


def _codex_oauth_affinity_conflicts(
    left: Optional[Mapping[str, Any]],
    right: Optional[Mapping[str, Any]],
) -> bool:
    """Return whether two server-derived affinity scopes disagree."""
    if not isinstance(left, Mapping) or not isinstance(right, Mapping):
        return False

    for scope_field in ("provider", "model"):
        left_value = _clean_codex_auth_value(left.get(scope_field))
        right_value = _clean_codex_auth_value(right.get(scope_field))
        if left_value and right_value and left_value != right_value:
            return True

    managed_codex_routes = {
        "codex_oauth",
        "codex_responses",
        "openai_responses",
    }

    def _canonical_route_family(value: Any) -> Optional[str]:
        route = _clean_codex_auth_value(value)
        if route is None:
            return None
        normalized = route.lower()
        if normalized in managed_codex_routes:
            return "codex_responses"
        canonical = canonicalize_openrouter_native_responses_route_family(normalized)
        if isinstance(canonical, str) and canonical:
            return canonical
        return normalized

    left_route = _canonical_route_family(left.get("route_family"))
    right_route = _canonical_route_family(right.get("route_family"))
    if left_route and right_route and left_route != right_route:
        return True

    for identity_field in (
        "codex_oauth_account_label",
        "codex_oauth_account_hash",
        "codex_oauth_lane_key",
    ):
        left_value = _clean_codex_auth_value(left.get(identity_field))
        right_value = _clean_codex_auth_value(right.get(identity_field))
        if left_value and right_value and left_value != right_value:
            return True
    return False


def _codex_oauth_affinity_selection_reason(
    affinity: Optional[Mapping[str, Any]],
) -> Optional[str]:
    if not isinstance(affinity, Mapping):
        return None
    source = affinity.get("affinity_state_source")
    if source == "session_owner":
        return "session_owner_pin"
    if source == "authenticated_continuation_token":
        return "authenticated_continuation_token_pin"
    return None


def _codex_oauth_resolve_affinity(
    *,
    durable_affinity: Optional[Mapping[str, Any]],
    token_affinity: Optional[Mapping[str, Any]],
    conflict_message: str = ("Codex OAuth continuation affinity state conflicts " "with durable session affinity."),
) -> Optional[dict[str, Any]]:
    """Validate durable compatibility, then preserve authenticated token scope."""
    if _codex_oauth_affinity_conflicts(durable_affinity, token_affinity):
        raise _codex_oauth_affinity_token_invalid_exception(message=conflict_message)
    if token_affinity is not None:
        return dict(token_affinity)
    if durable_affinity is None:
        return None
    return dict(durable_affinity)


def _get_codex_oauth_affinity_continuation_state(
    request: Request,
    *,
    body: dict[str, Any],
    model: Optional[str],
    session_identity: Optional[str],
    inventory: Optional[CodexOAuthInventory] = None,
) -> CodexOAuthAffinityContinuation:
    """Validate once and retain immutable server state across retries.

    ``model`` is omitted for alias and model-less native requests; in those
    cases the signed token model becomes the frozen concrete scope.
    """
    if inventory is None:
        peeked_inventory = _peek_request_codex_oauth_inventory(request)
        if isinstance(peeked_inventory, CodexOAuthInventory):
            inventory = peeked_inventory
    token, token_declared = _codex_oauth_affinity_token_request_state(body=body)
    _remove_codex_oauth_affinity_token_from_body(body)
    normalized_model = _clean_codex_auth_value(model) or ""
    normalized_session = _clean_codex_auth_value(session_identity)
    existing = getattr(
        request.state,
        _CODEX_OAUTH_AFFINITY_CONTINUATION_STATE_ATTR,
        None,
    )
    token_digest = _codex_oauth_affinity_token_digest(token) if token is not None else None

    if isinstance(existing, CodexOAuthAffinityContinuation):
        if existing.invalid:
            return existing
        if existing.declared:
            if (
                (existing.model and normalized_model and existing.model != normalized_model)
                or existing.session_identity != normalized_session
                or (token_declared and existing.token_digest != token_digest)
            ):
                invalid = CodexOAuthAffinityContinuation(
                    declared=True,
                    invalid=True,
                    token_digest=token_digest or existing.token_digest,
                    model=normalized_model or existing.model,
                    session_identity=normalized_session,
                )
                setattr(
                    request.state,
                    _CODEX_OAUTH_AFFINITY_CONTINUATION_STATE_ATTR,
                    invalid,
                )
                return invalid
            return existing

    if not token_declared:
        state = CodexOAuthAffinityContinuation(
            declared=False,
            invalid=False,
            token_digest=None,
            model=normalized_model,
            session_identity=normalized_session,
        )
    else:
        affinity = _codex_oauth_affinity_from_authenticated_token(
            token=token,
            model=normalized_model or None,
            session_identity=normalized_session,
            inventory=inventory,
        )
        authoritative_model = (
            _clean_codex_auth_value(affinity.get("model")) if affinity is not None else normalized_model
        ) or ""
        state = CodexOAuthAffinityContinuation(
            declared=True,
            invalid=affinity is None,
            token_digest=token_digest,
            model=authoritative_model,
            session_identity=normalized_session,
            affinity_items=(tuple(sorted(affinity.items())) if affinity is not None else ()),
        )
    if token_declared:
        setattr(
            request.state,
            _CODEX_OAUTH_AFFINITY_CONTINUATION_STATE_ATTR,
            state,
        )
    return state


def _redact_codex_oauth_account_diagnostics(
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Remove account identity from client-visible selection diagnostics."""
    redacted: list[dict[str, Any]] = []
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        shaped = dict(candidate)
        for identity_field in (
            "account",
            "account_label",
            "account_hash",
            "account_lane",
            "account_display",
            "lane_key",
            "cooldown_key",
            "logical_cooldown_key",
        ):
            shaped.pop(identity_field, None)
        redacted.append(shaped)
    return redacted


def _redact_codex_oauth_terminal_reset(
    terminal_reset: Any,
) -> Optional[dict[str, Any]]:
    """Keep reset evidence while omitting exhausted-account identities."""
    if not isinstance(terminal_reset, dict):
        return None
    redacted = {key: value for key, value in terminal_reset.items() if key != "accounts"}
    accounts = terminal_reset.get("accounts")
    if isinstance(accounts, list):
        redacted_accounts: list[dict[str, Any]] = []
        for account in accounts:
            if not isinstance(account, dict):
                continue
            shaped = dict(account)
            for field in ("account_label", "account_hash", "account_lane"):
                shaped.pop(field, None)
            redacted_accounts.append(shaped)
        if redacted_accounts:
            redacted["accounts"] = redacted_accounts
    return redacted


def _codex_oauth_affinity_signing_key() -> Optional[str]:
    """Return the existing server key used for authenticated state."""
    try:
        from litellm.proxy.common_utils.encrypt_decrypt_utils import _get_salt_key

        signing_key = _get_salt_key()
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(signing_key, str):
        return None
    return signing_key.strip() or None


def _codex_oauth_affinity_account_ref(
    *,
    account_label: str,
    account_hash: str,
    signing_key: str,
) -> str:
    """Derive a secret-keyed account reference without exposing account data."""
    material = json.dumps(
        {
            "account_hash": account_hash,
            "account_label": account_label,
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hmac.new(
        signing_key.encode("utf-8"),
        material,
        hashlib.sha256,
    ).hexdigest()


def _issue_codex_oauth_affinity_token(
    *,
    account_label: str,
    account_hash: str,
    lane_key: str,
    model: str,
    session_identity: str,
    ttl_seconds: int = _CODEX_OAUTH_AFFINITY_TOKEN_TTL_SECONDS,
) -> str:
    """Issue the only accepted client-carried Codex account-affinity token.

    The token is signed with the existing LiteLLM salt/master key and carries
    only a keyed opaque account reference. Callers must keep the returned token
    in trusted server state or an explicit continuation channel; it must not
    be copied into provider metadata or logs.
    """
    cleaned_label = _clean_codex_auth_value(account_label)
    cleaned_hash = _clean_codex_auth_value(account_hash)
    cleaned_lane = _clean_codex_auth_value(lane_key)
    cleaned_model = _clean_codex_auth_value(model)
    cleaned_session = _clean_codex_auth_value(session_identity)
    if not all(
        (
            cleaned_label,
            cleaned_hash,
            cleaned_lane,
            cleaned_model,
            cleaned_session,
        )
    ):
        raise ValueError("Codex OAuth affinity token claims are incomplete.")
    assert (
        cleaned_label is not None
        and cleaned_hash is not None
        and cleaned_lane is not None
        and cleaned_model is not None
        and cleaned_session is not None
    )
    expected_lane = _codex_oauth_account_lane_key(
        account_label=cleaned_label,
        account_hash=cleaned_hash,
    )
    if cleaned_lane != expected_lane:
        raise ValueError("Codex OAuth affinity token account lane is invalid.")
    if not isinstance(ttl_seconds, int) or isinstance(ttl_seconds, bool) or ttl_seconds <= 0:
        raise ValueError("Codex OAuth affinity token TTL is invalid.")
    signing_key = _codex_oauth_affinity_signing_key()
    if signing_key is None:
        raise RuntimeError("Codex OAuth affinity token issuance requires a configured server key.")
    try:
        import jwt
    except ImportError as exc:
        raise RuntimeError("Codex OAuth affinity token issuance requires PyJWT.") from exc
    now = int(time.time())
    payload = {
        "iss": _CODEX_OAUTH_AFFINITY_TOKEN_ISSUER,
        "aud": _CODEX_OAUTH_AFFINITY_TOKEN_AUDIENCE,
        "type": _CODEX_OAUTH_AFFINITY_TOKEN_TYPE,
        "version": _CODEX_OAUTH_AFFINITY_TOKEN_VERSION,
        "route_family": "codex_responses",
        "model": cleaned_model,
        "session": cleaned_session,
        _CODEX_OAUTH_AFFINITY_TOKEN_ACCOUNT_REF_CLAIM: (
            _codex_oauth_affinity_account_ref(
                account_label=cleaned_label,
                account_hash=cleaned_hash,
                signing_key=signing_key,
            )
        ),
        "iat": now,
        "exp": now + ttl_seconds,
    }
    encoded = jwt.encode(payload, signing_key, algorithm="HS256")
    return encoded if isinstance(encoded, str) else encoded.decode("utf-8")


def _codex_oauth_affinity_from_authenticated_token(
    *,
    token: Optional[str],
    model: Optional[str],
    inventory: Optional[CodexOAuthInventory] = None,
    session_identity: Optional[str],
) -> Optional[dict[str, Any]]:
    """Validate a server-issued account-affinity continuation token.

    A token is accepted only for the exact server-issued account reference,
    model, route family, and declared session. ``model=None`` is reserved for
    alias/model-less resolution; the signed model remains authoritative and is
    checked against alias membership before selection. Invalid tokens return
    ``None`` so the caller can fail closed without exposing token or account
    contents.
    """
    cleaned_token = _clean_codex_auth_value(token)
    if cleaned_token is None:
        return None

    signing_key = _codex_oauth_affinity_signing_key()
    if signing_key is None:
        return None
    try:
        import jwt

        claims = jwt.decode(
            cleaned_token,
            signing_key,
            algorithms=["HS256"],
            audience=_CODEX_OAUTH_AFFINITY_TOKEN_AUDIENCE,
            issuer=_CODEX_OAUTH_AFFINITY_TOKEN_ISSUER,
            options={
                "require": [
                    "aud",
                    "exp",
                    "iat",
                    "iss",
                    "model",
                    "route_family",
                    "session",
                    "type",
                    "version",
                    _CODEX_OAUTH_AFFINITY_TOKEN_ACCOUNT_REF_CLAIM,
                ]
            },
        )
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(claims, dict):
        return None
    if claims.get("type") != _CODEX_OAUTH_AFFINITY_TOKEN_TYPE:
        return None
    if claims.get("version") != _CODEX_OAUTH_AFFINITY_TOKEN_VERSION:
        return None
    if claims.get("route_family") != "codex_responses":
        return None

    token_model = _clean_codex_auth_value(claims.get("model"))
    token_session = _clean_codex_auth_value(claims.get("session"))
    account_ref = _clean_codex_auth_value(claims.get(_CODEX_OAUTH_AFFINITY_TOKEN_ACCOUNT_REF_CLAIM))
    if not all((token_model, token_session, account_ref)):
        return None
    request_model = _clean_codex_auth_value(model)
    request_session = _clean_codex_auth_value(session_identity)
    if request_session is None:
        return None
    if token_session != request_session:
        return None
    if request_model is not None and token_model != request_model:
        return None
    if inventory is None:
        return None
    if len(account_ref) != hashlib.sha256().digest_size * 2:
        return None
    resolved_inventory = inventory
    selected_record: Optional[CodexOAuthCredentialRecord] = None
    for record in resolved_inventory.records:
        expected_ref = _codex_oauth_affinity_account_ref(
            account_label=record.label,
            account_hash=record.expected_account_hash,
            signing_key=signing_key,
        )
        if hmac.compare_digest(account_ref, expected_ref):
            selected_record = record
            break
    if selected_record is None:
        return None
    label = selected_record.label
    account_hash = selected_record.expected_account_hash
    lane_key = _codex_oauth_account_lane_key(
        account_label=label,
        account_hash=account_hash,
    )
    return {
        "provider": "openai",
        "model": token_model,
        "route_family": "codex_responses",
        "last_resort": False,
        "codex_oauth_account_label": label,
        "codex_oauth_account_hash": account_hash,
        "codex_oauth_lane_key": lane_key,
        "affinity_state_source": "authenticated_continuation_token",
    }


async def _resolve_model_less_direct_codex_oauth_contexts(
    request: Request,
    *,
    candidate_template: dict[str, Any],
    inventory: Optional[CodexOAuthInventory] = None,
) -> list[dict[str, Any]]:
    """Auth-check enabled inventory accounts without a model scope filter."""
    from litellm.secret_managers.codex_oauth_inventory import (
        CodexOAuthInventoryError,
        codex_oauth_inventory_generation_digest,
    )

    inventory_generation: Optional[str] = None
    try:
        resolved_inventory = inventory if inventory is not None else await _load_request_codex_oauth_inventory(request)
        inventory_generation = codex_oauth_inventory_generation_digest(resolved_inventory)
        records = resolved_inventory.ordered_records(
            enabled_only=True,
            model=None,
        )
        routing_fields = {
            "codex_oauth_credential_affinity": (resolved_inventory.routing.credential_affinity),
            "codex_oauth_selection_strategy": (resolved_inventory.routing.strategy),
            "codex_oauth_inventory_generation": inventory_generation,
        }
    except CodexOAuthInventoryError:
        records = ()
        routing_fields = {
            "codex_oauth_inventory_generation": inventory_generation,
        }

    if not records:
        unavailable_candidate = dict(candidate_template)
        unavailable_candidate["codex_oauth_inventory_generation"] = inventory_generation
        return [
            {
                "candidate": unavailable_candidate,
                "lane_key": "codex-oauth:unavailable",
                "auth_status": "degraded",
                "skip_reason": "auth_degraded",
                "failure_phase": "account_inventory_unavailable",
                "codex_oauth_inventory_generation": inventory_generation,
                "attempted_provider_call": False,
            }
        ]

    contexts: list[dict[str, Any]] = []
    for record in records:
        _remove_proxy_owned_account_display_fields(candidate_template)
        lane_key = _codex_oauth_account_lane_key(
            account_label=record.label,
            account_hash=record.expected_account_hash,
        )
        account_candidate = {
            **candidate_template,
            "codex_oauth_account_label": record.label,
            "codex_oauth_account_hash": record.expected_account_hash,
            "codex_oauth_lane_key": lane_key,
            "codex_oauth_account_priority": record.priority,
            "codex_oauth_account_weight": record.weight,
            **routing_fields,
        }
        context: dict[str, Any] = {
            "candidate": account_candidate,
            "lane_key": lane_key,
            "auth_status": "healthy",
            "codex_oauth_inventory_generation": inventory_generation,
        }
        try:
            loaded = await _load_codex_oauth_headers_for_record(request, record)
        except HTTPException as exc:
            context.update(
                {
                    "auth_status": "degraded",
                    "skip_reason": "auth_degraded",
                    "failure_phase": codex_oauth_pre_dispatch_auth_failure_phase(exc),
                    "attempted_provider_call": False,
                }
            )
        else:
            if loaded.account_hash != record.expected_account_hash or loaded.lane_key != lane_key:
                context.update(
                    {
                        "auth_status": "degraded",
                        "skip_reason": "auth_degraded",
                        "failure_phase": "account_identity_mismatch",
                        "codex_oauth_inventory_generation": inventory_generation,
                        "attempted_provider_call": False,
                    }
                )
            else:
                account_candidate["codex_oauth_account_display"] = _validated_codex_account_display(
                    candidate=account_candidate,
                    loaded=loaded,
                )
        contexts.append(context)
    return contexts


async def select_and_bind_direct_codex_oauth_inventory(  # noqa: PLR0915
    request: Request,
    *,
    request_body: Optional[dict[str, Any]] = None,
) -> tuple["CodexOAuthRequestAuth", dict[str, Any], dict[str, Any]]:
    """Bind direct concrete Responses traffic to enabled account inventory.

    Reuses the alias-path account context, quota, cooldown, and failover
    machinery. Returns ``(selected_auth, selection_state, metadata_body)``.
    """
    from litellm.integrations.aawm_session_history.waits import get_request_wait_call_id
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.codex_collaboration_dispatch import (
        codex_new_task_quota_view,
    )
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.codex_terminal_errors import (
        codex_account_failure,
        codex_verified_reset_at,
    )
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.audit_context import (
        _AUTO_AGENT_REQUEST_CALL_ID_STATE_KEY,
    )
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.policy import (
        CODEX_AUTO_AGENT_NATIVE_PROVIDER,
    )
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        selection as _selection,
    )
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        session_affinity as _sa,
    )
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        candidate_loop as _aawm_alias_candidate_loop,
    )
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.cooldown_state import (
        _get_codex_auto_agent_active_cooldown_state,
        _set_codex_auto_agent_session_affinity,
    )
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.audit_build import (
        _aawm_auto_agent_audit_request_has_account_bound_state,
        _codex_auto_agent_request_has_continuation_state,
    )
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        _merge_litellm_metadata,
        _resolve_codex_auto_agent_session_key,
        _safe_set_request_parsed_body,
    )

    body = request_body if isinstance(request_body, dict) else {}
    explicit_model = _clean_codex_auth_value(body.get("model"))
    native_auth = _request_uses_codex_native_auth(request)
    if explicit_model is not None:
        model = explicit_model
        inventory_model: Optional[str] = explicit_model
    else:
        if not native_auth:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Direct Codex OAuth inventory binding requires an explicit "
                    "model unless Codex-native auth markers are present."
                ),
            )
        # Model-less native contract: account selection is not model-scoped.
        model = ""
        inventory_model = None

    candidate_template: dict[str, Any] = {
        "provider": CODEX_AUTO_AGENT_NATIVE_PROVIDER,
        "model": model,
        "route_family": "codex_responses",
        "last_resort": False,
        "selection_priority": 100,
    }
    bypass_already_consumed = bool(
        getattr(
            request.state,
            _DIRECT_CODEX_COOLDOWN_BYPASS_CONSUMED_STATE_KEY,
            False,
        )
    )
    concrete_non_alias = (
        explicit_model is not None
        and not bypass_already_consumed
        and _selection._lookup_active_snapshot_canonical_alias(model, request=request) is None
    )
    # Quota applicability is trusted model policy, independent of the one-shot
    # cooldown bypass and of client-supplied Guardian markers.
    ordinary_quota_exempt = False
    if (
        explicit_model is not None
        and _selection._lookup_active_snapshot_canonical_alias(model, request=request)
        is None
    ):
        try:
            ordinary_quota_exempt = (
                get_model_info(model=model).get("codex_oauth_ordinary_quota_exempt")
                is True
            )
        except Exception:  # Unknown models retain ordinary admission.
            pass
    inventory: Optional[CodexOAuthInventory] = None
    try:
        inventory = await _load_request_codex_oauth_inventory(request)
        routing = inventory.routing
    except Exception:  # noqa: BLE001
        inventory = None
        routing = None
    interchangeable_accounts = bool(routing is not None and routing.accounts_are_interchangeable)
    if routing is not None:
        candidate_template.update(
            {
                "codex_oauth_credential_affinity": routing.credential_affinity,
                "codex_oauth_selection_strategy": routing.strategy,
            }
        )

    tracked_call_id = get_request_wait_call_id()
    if tracked_call_id is not None:
        setattr(request.state, _AUTO_AGENT_REQUEST_CALL_ID_STATE_KEY, tracked_call_id)

    planned_portable_failover = interchangeable_accounts and bool(
        getattr(
            request.state,
            "_aawm_direct_codex_account_failover_planned",
            False,
        )
    )
    session_identity = _sa.resolve_canonical_session_identity(request, body)
    continuation = _get_codex_oauth_affinity_continuation_state(
        request,
        body=body,
        model=model,
        session_identity=session_identity,
        inventory=inventory,
    )
    if continuation.invalid:
        raise _codex_oauth_affinity_token_invalid_exception()
    if explicit_model is None and continuation.declared:
        raise _codex_oauth_affinity_token_invalid_exception(
            message=(
                "A model-less direct Codex OAuth request cannot use a signed "
                "continuation affinity because the concrete model cannot be "
                "bound to the provider request body."
            )
        )
    token_affinity = continuation.as_affinity()
    request_failover_context = (
        _selection._get_codex_oauth_request_local_failover_context(request)
    )
    portable_replay_failover = (
        request_failover_context is not None
        and request_failover_context.get("portable_replay") is True
    )
    if token_affinity is not None and not portable_replay_failover:
        planned_portable_failover = False
    owner_affinity: Optional[dict[str, Any]] = None
    owner_record_for_failover: Optional[dict[str, Any]] = None
    has_account_bound_state = token_affinity is not None
    if session_identity is not None and not planned_portable_failover:
        has_body_continuation_state = _codex_auto_agent_request_has_continuation_state(body)
        has_previous_response_id = bool(body.get("previous_response_id"))
        has_account_bound_state = (
            _aawm_auto_agent_audit_request_has_account_bound_state(body) or token_affinity is not None
        )
        server_validated_replay = _sa.validate_cursor_replay_matches_body(
            request,
            body=body,
        )
        request_state = getattr(request, "state", None)
        consult_identity = getattr(
            request_state,
            "_aawm_session_owner_consult_identity",
            None,
        )
        consult_cache_key = getattr(
            request_state,
            "_aawm_session_owner_consult_cache_key",
            None,
        )
        consult_record = getattr(
            request_state,
            "_aawm_session_owner_consult_record",
            None,
        )
        computed_cache_key = _sa.build_aawm_alias_routing_session_owner_cache_key(session_identity=session_identity)
        consult_reuse_eligible = (
            not has_body_continuation_state
            and not has_previous_response_id
            and not continuation.declared
            and token_affinity is None
            and not has_account_bound_state
            and not server_validated_replay
            and _sa.get_request_codex_auto_review_session_identity(request) is None
            and not _sa.request_has_effective_session_identity(request)
        )
        reuse_consult_record = (
            consult_reuse_eligible
            and consult_identity == session_identity
            and consult_cache_key == computed_cache_key
            and isinstance(consult_record, dict)
            and _sa._record_state(consult_record) == "owned"
        )
        if reuse_consult_record:
            owner_record = consult_record
            _cache_key = computed_cache_key
            owner_error = None
        else:
            owner_record, _cache_key, owner_error = await _sa.get_session_owner_record(
                session_identity=session_identity,
                request=request,
                wait_for_foreign_reservation=True,
            )
        if owner_error is not None:
            _sa.raise_session_owner_redispatch_required(
                session_identity=session_identity,
                alias_model=model,
                failure_phase="session_owner_redis_unavailable",
                message="Session ownership could not be verified before account selection.",
                guard=_sa.SessionOwnerGuardResult(
                    decision=_sa.SessionOwnerGuardDecision.REDISPATCH_REQUIRED,
                    session_identity=session_identity,
                    cache_key=_cache_key,
                    mismatch_reason=owner_error,
                    provenance=_sa.build_session_owner_provenance(
                        session_identity=session_identity,
                        decision="redispatch_required",
                        mismatch_reason=owner_error,
                        cache_key=_cache_key,
                    ),
                ),
                request=request,
            )
        if owner_error is None and isinstance(owner_record, dict):
            owner_record_for_failover = owner_record
            owner_affinity = _direct_codex_oauth_affinity_from_session_owner(
                _sa.owner_record_as_affinity_hint(
                    owner_record,
                    preserve_account_identity=True,
                ),
                model=model,
            )
    affinity = _codex_oauth_resolve_affinity(
        durable_affinity=owner_affinity,
        token_affinity=token_affinity,
        conflict_message=("Codex OAuth continuation affinity state conflicts " "with durable session ownership."),
    )

    affinity_selection_reason: Optional[str] = None
    if affinity is not None:
        affinity_selection_reason = _codex_oauth_affinity_selection_reason(affinity)

    if inventory_model is None and affinity is None:
        # Model-less native path: reuse inventory model=None eligibility
        # (selection resolve stringifies model and would filter every record).
        contexts = await _resolve_model_less_direct_codex_oauth_contexts(
            request,
            candidate_template=candidate_template,
            inventory=inventory,
        )
    else:
        resolve_template = dict(candidate_template)
        if inventory_model is not None:
            resolve_template["model"] = inventory_model
        elif affinity is not None:
            pinned_model = _clean_codex_auth_value(affinity.get("model"))
            if pinned_model is not None:
                resolve_template["model"] = pinned_model
        if portable_replay_failover and affinity is not None:
            routing_fields = {
                key: resolve_template[key]
                for key in (
                    "codex_oauth_credential_affinity",
                    "codex_oauth_selection_strategy",
                )
                if key in resolve_template
            }
            affinity = {
                key: value
                for key, value in affinity.items()
                if key
                not in {
                    "codex_oauth_account_label",
                    "codex_oauth_account_hash",
                    "codex_oauth_lane_key",
                    "codex_oauth_credential_affinity",
                    "codex_oauth_selection_strategy",
                }
            }
            affinity.update(routing_fields)
        contexts = await _selection._resolve_codex_oauth_account_candidate_contexts(
            request,
            candidate_template=resolve_template,
            affinity=affinity,
        )
    await _selection._hydrate_codex_oauth_quota_observations(contexts, request=request)

    states: list[dict[str, Any]] = []
    for context in contexts:
        state = await _selection._build_codex_auto_agent_candidate_state(
            request,
            candidate_template=context["candidate"],
            openai_lane_key=context.get("lane_key"),
        )
        states.append(
            _selection._apply_codex_oauth_account_context_to_state(
                request,
                state,
                context=context,
                ordinary_quota_exempt=ordinary_quota_exempt,
            )
        )

    if concrete_non_alias:
        setattr(
            request.state,
            _DIRECT_CODEX_COOLDOWN_BYPASS_CONSUMED_STATE_KEY,
            True,
        )
        for state in states:
            if state.get("skip_reason") == "cooldown":
                state.pop("skip_reason", None)
            state["cooldown_seconds"] = 0.0
            if state.get("cooldown_state_source") != "normalized_quota_observation":
                state["cooldown_state_source"] = "direct_concrete_bypass"
    if ordinary_quota_exempt:
        for state in states:
            if state.get("skip_reason") is not None:
                continue
            seconds, source = await _get_codex_auto_agent_active_cooldown_state(
                direct_usage_limit_cooldown_key(state["cooldown_key"])
            )
            if seconds > 0:
                state.update(
                    skip_reason="quota_exhausted",
                    cooldown_seconds=seconds,
                    cooldown_state_source=source,
                )
    skipped = _selection._build_auto_agent_skipped_candidates_from_states(states)
    diagnostic_skipped = _redact_codex_oauth_account_diagnostics(skipped)

    selection_states = states
    if affinity is not None and not planned_portable_failover:
        pinned_account_fields = {
            field: _clean_codex_auth_value(affinity.get(field))
            for field in (
                "codex_oauth_account_label",
                "codex_oauth_account_hash",
                "codex_oauth_lane_key",
            )
        }
        if any(pinned_account_fields.values()):
            selection_states = [
                state
                for state in states
                if isinstance(state.get("candidate"), Mapping)
                and all(
                    value is None or state["candidate"].get(field) == value
                    for field, value in pinned_account_fields.items()
                )
            ]

    selected_state = _selection._select_first_available_codex_oauth_account_state(
        selection_states,
        bypass_reason=(
            "ordinary_quota_inapplicable"
            if ordinary_quota_exempt
            else "account_pinned"
            if affinity is not None
            else "ordinary_continuation"
            if not planned_portable_failover
            and _codex_auto_agent_request_has_continuation_state(codex_new_task_quota_view(body))
            else None
        ),
    )

    if selected_state is None:
        pinned_state = None
        if affinity_selection_reason == "session_owner_pin":
            pinned_state = next(
                (
                    state
                    for state in selection_states
                    if state.get("skip_reason") == "quota_exhausted"
                    or state.get("failure_phase") in {
                        "pre_dispatch_credential_rejected",
                        "affinity_account_disabled",
                    }
                ),
                None,
            )
        replay_safe_preselection_failover = bool(
            pinned_state is not None
            and interchangeable_accounts
            and token_affinity is None
            and _sa.is_replay_safe_session_owner_redispatch_body(body)
        )
        if replay_safe_preselection_failover:
            pinned_candidate = pinned_state.get("candidate")
            if isinstance(pinned_candidate, dict):
                phase = pinned_state.get("failure_phase")
                if phase == "affinity_account_disabled":
                    decision = error_class = error_code = "account_disabled"
                elif phase == "pre_dispatch_credential_rejected":
                    decision = "credential_rejected"
                    error_class = "token_invalidated"
                    error_code = "credential_previously_rejected"
                else:
                    decision = "confirmed_exhausted"
                    error_class = "usage_limit_reached"
                    error_code = "quota_exhausted"
                attempt_record = {
                    "failure_phase": "direct_inventory_selection",
                    "attempted_provider_call": False,
                    "provider_returned": False,
                    "admission_decision": decision,
                    "admission_account_hash": pinned_candidate.get(
                        "codex_oauth_account_hash"
                    ),
                    "quota_windows": pinned_state.get("quota_exhausted_windows"),
                    "error_code": error_code,
                }
                planned = _selection._plan_codex_oauth_account_failover(
                    request,
                    candidate=pinned_candidate,
                    selection=pinned_state,
                    attempt_record=attempt_record,
                    error_class=error_class,
                    has_continuation_state=True,
                    has_previous_response_id=bool(body.get("previous_response_id")),
                    has_account_bound_state=has_account_bound_state,
                    account_failover_replay_safe=True,
                    provider_status_code=429 if decision == "confirmed_exhausted" else None,
                )
                if planned:
                    setattr(
                        request.state,
                        "_aawm_direct_codex_account_failover_planned",
                        True,
                    )
                    retry_auth, retry_selection, retry_metadata = (
                        await select_and_bind_direct_codex_oauth_inventory(
                            request,
                            request_body=body,
                        )
                    )
                    alternate_candidate = retry_selection.get("candidate")
                    source_owner_id = (
                        owner_record_for_failover.get("owner")
                        if isinstance(owner_record_for_failover, dict)
                        else None
                    )
                    source_attributes = (
                        owner_record_for_failover.get("attributes")
                        if isinstance(owner_record_for_failover, dict)
                        else None
                    )
                    if (
                        isinstance(alternate_candidate, dict)
                        and isinstance(source_owner_id, str)
                        and source_owner_id
                        and isinstance(source_attributes, Mapping)
                        and _aawm_alias_candidate_loop._is_native_openai_responses_candidate(
                            request=request,
                            candidate=alternate_candidate,
                        )
                    ):
                        destination_model = _clean_codex_auth_value(
                            alternate_candidate.get("model")
                        ) or model
                        destination_attributes = _sa.build_session_owner_attributes(
                            provider="openai",
                            model=destination_model,
                            route_family=(
                                alternate_candidate.get("route_family")
                                or "codex_responses"
                            ),
                            endpoint_contract=(
                                alternate_candidate.get("route_family")
                                or "codex_responses"
                            ),
                            state_format=(
                                alternate_candidate.get("route_family")
                                or "codex_responses"
                            ),
                            ingress="pass_through_request",
                            requested_model=body.get("model"),
                            account_label=alternate_candidate.get(
                                "codex_oauth_account_label"
                            ),
                            account_hash=alternate_candidate.get(
                                "codex_oauth_account_hash"
                            ),
                            account_lane=alternate_candidate.get(
                                "codex_oauth_lane_key"
                            ),
                            credential_affinity=alternate_candidate.get(
                                "codex_oauth_credential_affinity"
                            ),
                            candidate=alternate_candidate,
                        )
                        session_key = _resolve_codex_auto_agent_session_key(
                            request,
                            body,
                            alias_model=destination_model,
                        )
                        _aawm_alias_candidate_loop._stage_native_openai_responses_affinity_commitment(
                            request=request,
                            session_key=session_key,
                            candidate=alternate_candidate,
                            setter=_set_codex_auto_agent_session_affinity,
                            canonical_owner_transition={
                                "session_identity": session_identity,
                                "source_owner_id": source_owner_id,
                                "source_attributes": dict(source_attributes),
                                "destination_attributes": destination_attributes,
                                "authorization": "codex_oauth_portable_account_failover",
                                "failover_ordinal": int(
                                    retry_selection.get("failover_ordinal") or 1
                                ),
                            },
                        )
                    return retry_auth, retry_selection, retry_metadata
        unavailable_message = (
            "All enabled Codex OAuth inventory accounts are currently cooled "
            "down or unavailable for direct Responses traffic."
        )
        if planned_portable_failover:
            unavailable_message = (
                "No alternate Codex OAuth inventory account is available for " "the planned portable account failover."
            )
        elif affinity_selection_reason == "session_owner_pin":
            unavailable_message = (
                "The required pinned Codex OAuth owner account is currently "
                "exhausted or unavailable for direct Responses traffic. Alternate "
                "accounts were intentionally not considered because this "
                "continuation is owner-bound and non-portable."
            )
        elif affinity_selection_reason == "authenticated_continuation_token_pin":
            unavailable_message = (
                "The required continuation-token-pinned Codex OAuth account is "
                "currently exhausted or unavailable for direct Responses traffic. "
                "Alternate accounts were intentionally not considered because "
                "this continuation is pinned and non-portable."
            )
        terminal_account_failures: list[dict[str, Any]] = []
        for state in selection_states:
            candidate = state.get("candidate")
            if not isinstance(candidate, Mapping):
                continue
            failure_record = {
                "provider": candidate.get("provider"),
                "route_family": candidate.get("route_family"),
                "aawm_selected_account_provider": "codex_oauth",
                "account_label": candidate.get("codex_oauth_account_label"),
                "reason": state.get("skip_reason"),
                "error_class": state.get("error_class"),
                "error_code": state.get("error_code"),
                "upstream_status_code": state.get("upstream_status_code"),
                "quota_windows": state.get("quota_exhausted_windows"),
            }
            if codex_account_failure(failure_record) is not None:
                terminal_account_failures.append(failure_record)
        failure_causes = {
            failure["cause"]
            for failure in (
                codex_account_failure(record)
                for record in terminal_account_failures
            )
            if failure is not None
        }
        terminal_reset = _selection._build_codex_oauth_terminal_reset_information(
            selection_states
        )
        confirmed_quota_only = bool(terminal_account_failures) and failure_causes == {
            "quota exhausted"
        }
        credentials_unavailable = bool(
            failure_causes
            & {"sign-in required", "credential unavailable", "account unavailable"}
        )
        if confirmed_quota_only:
            reset_at = codex_verified_reset_at(terminal_reset or {})
            detail: dict[str, Any] = {
                "error": {
                    "type": "usage_limit_reached",
                    "code": "usage_limit_reached",
                },
                "failover_disposition": "usage_limit_reached",
                "terminal_account_failures": terminal_account_failures,
                "attempted_provider_call": False,
                "provider_returned": False,
                "failure_phase": "direct_inventory_selection",
            }
            if reset_at is not None:
                detail["terminal_reset"] = {"resets_at": reset_at}
            headers = (
                {"Retry-After": str(max(1, reset_at - int(time.time())))}
                if reset_at is not None
                else None
            )
            raise HTTPException(
                status_code=429,
                detail=detail,
                headers=headers,
            )

        detail = {
            "error": {
                "message": unavailable_message,
                "type": "service_unavailable" if credentials_unavailable else "rate_limit_error",
                "code": "aawm_codex_oauth_direct_inventory_unavailable",
            },
            "skipped_candidates": diagnostic_skipped,
            "terminal_account_failures": terminal_account_failures,
            "attempted_provider_call": False,
            "provider_returned": False,
            "failure_phase": "direct_inventory_selection",
        }
        if terminal_reset is not None:
            detail["terminal_reset"] = terminal_reset
        if planned_portable_failover:
            detail.update(
                {
                    "selection_reason": "codex_oauth_account_failover",
                    "alternate_accounts_considered": True,
                    "continuation_portable": True,
                }
            )
        elif affinity is not None and affinity_selection_reason is not None:
            if terminal_reset is not None:
                redacted_terminal_reset = _redact_codex_oauth_terminal_reset(terminal_reset)
                if redacted_terminal_reset is not None:
                    detail["terminal_reset"] = redacted_terminal_reset
            detail.update(
                {
                    "selection_reason": affinity_selection_reason,
                    "alternate_accounts_considered": False,
                    "continuation_portable": False,
                    "account": {
                        key: value
                        for key, value in {
                            "account_label": affinity.get(
                                "codex_oauth_account_label"
                            ),
                            "account_hash": affinity.get(
                                "codex_oauth_account_hash"
                            ),
                            "account_lane": affinity.get(
                                "codex_oauth_lane_key"
                            ),
                        }.items()
                        if value is not None
                    },
                }
            )
        raise HTTPException(status_code=503 if credentials_unavailable else 429, detail=detail)

    candidate = dict(selected_state["candidate"])
    bound = _bind_codex_oauth_candidate_to_request(request, candidate)
    if bound is None:
        raise HTTPException(
            status_code=500,
            detail="Selected Codex OAuth account context is incomplete.",
        )
    selected_auth = await _load_bound_codex_oauth_auth(request)

    if planned_portable_failover:
        selection_reason = "codex_oauth_account_failover"
    elif int(selected_state.get("failover_ordinal") or 0) > 0:
        selection_reason = "codex_oauth_account_failover"
    elif affinity_selection_reason is not None:
        selection_reason = affinity_selection_reason
    else:
        quota_selection = selected_state.get("quota_selection")
        selection_reason = (
            quota_selection.get("selection_reason")
            if isinstance(quota_selection, dict) and quota_selection.get("selection_reason")
            else (
                "direct_inventory_interchangeable" if interchangeable_accounts else "direct_inventory_first_available"
            )
        )
    selection_state = {
        **selected_state,
        "selection_reason": selection_reason,
        "has_account_bound_state": has_account_bound_state,
        "skipped": skipped,
        "alias_model": model,
        "request_mode": (
            "ordinary_continuation"
            if (affinity is not None or _codex_auto_agent_request_has_continuation_state(body))
            else "fresh"
        ),
    }

    canonical_thread_id = (
        _sa.get_request_codex_memory_consolidation_base_session_identity(request)
        or session_identity
    )
    metadata_body = _merge_litellm_metadata(
        body,
        tags_to_add=[
            "codex-oauth-direct-inventory",
            "route:codex_responses",
            f"codex-oauth-account:{selected_auth.account_label}",
        ],
        extra_fields={
            "openai_passthrough_route_family": "codex_responses",
            **({"canonical_thread_id": canonical_thread_id} if canonical_thread_id else {}),
            "codex_oauth_direct_inventory": True,
            "codex_oauth_ordinary_quota_applicable": not ordinary_quota_exempt,
            "codex_oauth_quota_balancing": selected_state.get(
                "quota_balancing",
            )
            or selected_state.get("quota_selection"),
            "codex_oauth_account_label": selected_auth.account_label,
            "codex_oauth_account_hash": selected_auth.account_hash,
            "codex_oauth_lane_key": selected_auth.lane_key,
            "codex_oauth_inventory_generation": candidate.get("codex_oauth_inventory_generation"),
            "codex_oauth_account_display": selected_auth.account_display,
            "codex_auto_agent_selected_provider": CODEX_AUTO_AGENT_NATIVE_PROVIDER,
            "codex_auto_agent_selected_model": model,
            "codex_auto_agent_selected_route_family": "codex_responses",
            "codex_auto_agent_selected_account_label": selected_auth.account_label,
            "codex_auto_agent_selected_account_hash": selected_auth.account_hash,
            "codex_auto_agent_selected_account_lane": selected_auth.lane_key,
            "codex_auto_agent_selected_account_display": (selected_auth.account_display),
            "codex_auto_agent_lane_key": selected_state.get("lane_key") or selected_auth.lane_key,
            "codex_auto_agent_selection_reason": selection_reason,
            "codex_auto_agent_cooldown_state_source": selected_state.get("cooldown_state_source"),
            "codex_auto_agent_quota_snapshot_age_seconds": selected_state.get("quota_snapshot_age_seconds"),
            "codex_auto_agent_failover_ordinal": selected_state.get("failover_ordinal"),
            "codex_auto_agent_prior_account_outcome": selected_state.get("prior_account_outcome"),
            "codex_auto_agent_terminal_reset": selected_state.get("terminal_reset"),
            "codex_auto_agent_skipped_candidates": skipped,
            "codex_auto_agent_attempts": [
                _selection._codex_auto_agent_candidate_public_shape(
                    candidate,
                    lane_key=selected_state.get("lane_key"),
                    reason=selection_reason,
                    account_display=selected_auth.account_display,
                )
            ],
        },
    )
    _safe_set_request_parsed_body(request, metadata_body)
    setattr(request.state, "aawm_direct_codex_oauth_inventory", True)
    setattr(
        request.state, "aawm_direct_codex_ordinary_quota_exempt", ordinary_quota_exempt
    )
    return selected_auth, selection_state, metadata_body


def _direct_codex_error_detail(exc: Exception) -> dict[str, Any]:
    detail = getattr(exc, "detail", None)
    if isinstance(detail, dict):
        return detail
    if isinstance(exc, httpx.HTTPStatusError):
        try:
            if len(exc.response.content) > 65_536:
                return {}
            body = exc.response.json()
        except (ValueError, httpx.ResponseNotRead):
            return {}
        return body if isinstance(body, dict) else {}
    message = detail if isinstance(detail, (str, bytes)) else getattr(exc, "message", None)
    if not isinstance(message, (str, bytes)) or len(message) > 65_536:
        return {}
    for parser in (json.loads, ast.literal_eval):
        try:
            parsed = parser(message)
            if isinstance(parsed, bytes):
                parsed = json.loads(parsed)
        except (TypeError, ValueError, SyntaxError):
            continue
        if isinstance(parsed, dict):
            return parsed
    return {}


def direct_usage_limit_cooldown_key(candidate_key: str) -> str:
    """Keep a provider-confirmed refusal scoped to the selected model and account lane."""
    return f"usage_limit_reached:{candidate_key}"


def is_direct_codex_usage_limit_error(exc: Exception) -> bool:
    """Return whether a direct Codex request hit account quota exhaustion."""
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    try:
        parsed_status_code = int(status_code)
    except (TypeError, ValueError):
        return False
    detail = _direct_codex_error_detail(exc)
    if parsed_status_code != 429 or not detail:
        return False
    error = detail.get("error")
    return bool(
        isinstance(error, dict)
        and error.get("code") == "usage_limit_reached"
        and detail.get("failover_disposition") == "usage_limit_reached"
    )


def is_direct_codex_token_invalidated_error(exc: Exception) -> bool:
    """Return whether trusted Codex upstream invalidated the selected token."""
    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if isinstance(exc, httpx.HTTPStatusError):
        status_code = exc.response.status_code
    try:
        parsed_status_code = int(status_code)
    except (TypeError, ValueError):
        return False
    detail = _direct_codex_error_detail(exc)
    if parsed_status_code != 401 or not detail:
        return False
    error = detail.get("error")
    return bool(isinstance(error, dict) and error.get("code") in CODEX_OAUTH_REJECTION_CODES)


def direct_codex_usage_limit_retry_after_seconds(
    exc: Exception,
    *,
    now_epoch: Optional[float] = None,
) -> float:
    """Resolve the provider reset interval, with a bounded fallback."""
    max_cooldown_seconds = os.getenv("LITELLM_CODEX_OAUTH_USAGE_LIMIT_COOLDOWN_MAX_SECONDS", "10800")
    try:
        max_cooldown_seconds = float(max_cooldown_seconds)
        if not math.isfinite(max_cooldown_seconds) or max_cooldown_seconds <= 0:
            max_cooldown_seconds = 10800.0
    except (TypeError, ValueError):
        max_cooldown_seconds = 10800.0

    headers = getattr(exc, "upstream_headers", None)
    if not isinstance(headers, dict):
        headers = getattr(exc, "headers", None)
    if not isinstance(headers, dict):
        headers = {}
    retry_after = headers.get("Retry-After") or headers.get("retry-after")
    try:
        parsed_retry_after = float(retry_after)
    except (TypeError, ValueError):
        parsed_retry_after = 0.0
    if parsed_retry_after > 0:
        return min(parsed_retry_after, max_cooldown_seconds)

    detail = _direct_codex_error_detail(exc)
    quota = detail.get("quota")
    if isinstance(quota, dict):
        try:
            resets_in_seconds = float(quota.get("resets_in_seconds"))
        except (TypeError, ValueError):
            resets_in_seconds = 0.0
        if resets_in_seconds > 0:
            return min(resets_in_seconds, max_cooldown_seconds)
        try:
            resets_at = float(quota.get("resets_at"))
        except (TypeError, ValueError):
            resets_at = 0.0
        if resets_at > 0:
            return min(
                max(
                    1.0,
                    resets_at - (time.time() if now_epoch is None else now_epoch),
                ),
                max_cooldown_seconds,
            )
    return min(300.0, max_cooldown_seconds)


def direct_codex_usage_limit_raw_reset_hint(
    exc: Exception,
) -> dict[str, float]:
    """Return sanitized raw quota reset hints from direct usage-limit errors."""
    detail = _direct_codex_error_detail(exc)
    quota = detail.get("quota")
    if not isinstance(quota, dict):
        return {}

    hint: dict[str, float] = {}
    for source_field, output_field in (
        ("resets_in_seconds", "provider_resets_in_seconds"),
        ("resets_at", "provider_resets_at"),
    ):
        try:
            value = float(quota.get(source_field))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(value) or value <= 0:
            continue
        hint[output_field] = value
    return hint


# ---------------------------------------------------------------------------
# Codex-native-auth request detection
# ---------------------------------------------------------------------------


def _anthropic_adapter_request_uses_codex_native_auth(request: Request) -> bool:
    assert _get_request_header_or_passthrough_alias is not None
    chatgpt_account_id = _get_request_header_or_passthrough_alias(request, "ChatGPT-Account-Id")
    originator = _get_request_header_or_passthrough_alias(request, "originator")
    user_agent = _get_request_header_or_passthrough_alias(request, "user-agent")
    session_id = _get_request_header_or_passthrough_alias(request, "session_id")

    if isinstance(chatgpt_account_id, str) and len(chatgpt_account_id) > 0:
        return True
    if isinstance(originator, str) and "codex" in originator.lower():
        return True
    return bool(
        isinstance(user_agent, str)
        and "codex" in user_agent.lower()
        and isinstance(session_id, str)
        and len(session_id) > 0
    )


def _anthropic_adapter_request_has_openai_client_auth(request: Request) -> bool:
    # On the Anthropic route, direct Authorization headers are typically Anthropic auth
    # from Claude clients, not OpenAI/Codex credentials. Treat direct auth as OpenAI
    # client auth only when the request also carries Codex-native request markers.
    assert _get_request_header_or_passthrough_alias is not None
    if _get_request_header_or_passthrough_alias(
        request, "x-pass-authorization"
    ) or _get_request_header_or_passthrough_alias(request, "x-pass-api-key"):
        return True

    if _anthropic_adapter_request_uses_codex_native_auth(request):
        return bool(
            _get_request_header_or_passthrough_alias(request, "authorization")
            or _get_request_header_or_passthrough_alias(request, "api-key")
        )

    return False


def _anthropic_adapter_should_forward_direct_auth_headers(request: Request) -> bool:
    return _anthropic_adapter_request_has_openai_client_auth(request)


def _request_uses_codex_native_auth(request: Request) -> bool:
    headers = _safe_get_request_headers(request)
    chatgpt_account_id = headers.get("chatgpt-account-id") or headers.get("ChatGPT-Account-Id")
    originator = headers.get("originator") or headers.get("Originator")
    user_agent = headers.get("user-agent") or headers.get("User-Agent")
    session_id = headers.get("session_id") or headers.get("Session_Id")

    if isinstance(chatgpt_account_id, str) and len(chatgpt_account_id) > 0:
        return True
    if isinstance(originator, str) and "codex" in originator.lower():
        return True
    return bool(
        isinstance(user_agent, str)
        and "codex" in user_agent.lower()
        and isinstance(session_id, str)
        and len(session_id) > 0
    )


# ---------------------------------------------------------------------------
# OAuth error helpers
# ---------------------------------------------------------------------------


def _get_oauth_token_error_code(response: httpx.Response) -> Optional[str]:
    try:
        response_body = response.json()
    except ValueError:
        return None
    if not isinstance(response_body, dict):
        return None
    return _clean_codex_auth_value(response_body.get("error"))


def _format_oauth_refresh_failure_detail(
    *,
    provider_label: str,
    response: httpx.Response,
) -> str:
    error_code = _get_oauth_token_error_code(response)
    suffix = f"status={response.status_code}, error={error_code}" if error_code else f"status={response.status_code}"
    return (
        f"Failed to refresh {provider_label} OAuth access token ({suffix}). "
        f"Re-authenticate {provider_label} CLI or configure valid OAuth client "
        "environment overrides."
    )
