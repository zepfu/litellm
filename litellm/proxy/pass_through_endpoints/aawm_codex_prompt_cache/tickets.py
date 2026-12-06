"""Opaque signed postcommit promotion tickets.

A ticket authorizes exactly one postcommit baseline promotion for one sealed
terminal attempt. It binds the history call ID, the reservation ordinal, the
source generation, and the managed key ID. It carries no fingerprint, prompt
content, scope identity, or key material, so it is safe to persist in
session-history metadata and spools.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
from dataclasses import dataclass
from typing import Any, Optional

from .config import PromptCacheKeyConfig
from .types import ENCODING_VERSION, ComparisonUnavailableReason

_TICKET_MAGIC = "awmpt1."
_TICKET_MAC_INFO = b"litellm/aawm/codex-prompt-cache/v1/ticket"
_TICKET_MAX_CHARS = 512

_CALL_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
_GENERATION_PATTERN = re.compile(r"^[\x20-\x7e]{1,128}$")
_KEY_ID_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")


class TicketError(ValueError):
    """Raised when a promotion ticket cannot be issued or validated."""

    def __init__(self, reason: ComparisonUnavailableReason, detail: str) -> None:
        super().__init__(detail)
        self.reason = reason


@dataclass(frozen=True)
class PromotionTicketBinding:
    """Fully decoded ticket identity; no secrets and no scope identity."""

    litellm_call_id: str
    ordinal: int
    generation: str
    key_id: str


def _canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _ticket_mac_key(key_config: PromptCacheKeyConfig) -> bytes:
    """Domain-separate the ticket key from the fingerprint HKDF key."""
    return hmac.new(
        key_config.key,
        _TICKET_MAC_INFO,
        hashlib.sha256,
    ).digest()


def _binding_error(
    litellm_call_id: Any, ordinal: Any, generation: Any, key_id: Any
) -> Optional[str]:
    if not isinstance(litellm_call_id, str) or not _CALL_ID_PATTERN.fullmatch(
        litellm_call_id
    ):
        return "invalid litellm_call_id"
    if isinstance(ordinal, bool) or not isinstance(ordinal, int) or ordinal < 1:
        return "invalid ordinal"
    if not isinstance(generation, str) or not _GENERATION_PATTERN.fullmatch(
        generation
    ):
        return "invalid generation"
    if not isinstance(key_id, str) or not _KEY_ID_PATTERN.fullmatch(key_id):
        return "invalid key_id"
    return None


def issue_promotion_ticket(
    binding: PromotionTicketBinding, *, key_config: PromptCacheKeyConfig
) -> str:
    """Issue an opaque signed ticket for one sealed attempt.

    The ticket is deterministic for one binding/key pair, bounded, URL-safe,
    and free of prompt content, scope identity, and key material.
    """
    error = _binding_error(
        binding.litellm_call_id,
        binding.ordinal,
        binding.generation,
        binding.key_id,
    )
    if error is not None:
        raise TicketError(ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE, error)
    if binding.key_id != key_config.key_id:
        raise TicketError(
            ComparisonUnavailableReason.KEY_EPOCH_MISMATCH, "key_id mismatch"
        )
    payload = {
        "v": ENCODING_VERSION,
        "call": binding.litellm_call_id,
        "ord": binding.ordinal,
        "gen": binding.generation,
        "kid": binding.key_id,
    }
    payload_bytes = _canonical_json(payload)
    sig = hmac.new(_ticket_mac_key(key_config), payload_bytes, hashlib.sha256).digest()
    encoded_sig = base64.urlsafe_b64encode(sig).decode("ascii").rstrip("=")
    ticket = (
        _TICKET_MAGIC
        + base64.urlsafe_b64encode(payload_bytes).decode("ascii").rstrip("=")
        + "."
        + encoded_sig
    )
    if len(ticket) > _TICKET_MAX_CHARS:
        raise TicketError(
            ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE, "ticket too long"
        )
    return ticket


def parse_promotion_ticket(
    ticket: str, *, key_config: PromptCacheKeyConfig
) -> PromotionTicketBinding:
    """Validate a ticket and return its binding.

    Rejects malformed, oversized, foreign-key, and tampered tickets with a
    closed reason. Callers treat any :class:`TicketError` as a
    non-promotable outcome.
    """
    invalid = TicketError(
        ComparisonUnavailableReason.KEY_EPOCH_MISMATCH, "invalid ticket"
    )
    if not isinstance(ticket, str) or len(ticket) > _TICKET_MAX_CHARS:
        raise invalid
    if not ticket.startswith(_TICKET_MAGIC):
        raise TicketError(
            ComparisonUnavailableReason.ENCODING_MISMATCH, "unknown ticket version"
        )
    body = ticket[len(_TICKET_MAGIC) :]
    payload_text, _, sig_text = body.partition(".")
    if not payload_text or not sig_text or "." in sig_text:
        raise invalid
    try:
        payload_bytes = base64.urlsafe_b64decode(payload_text + "=" * (-len(payload_text) % 4))
        payload = json.loads(payload_bytes.decode("utf-8"))
        sig = base64.urlsafe_b64decode(sig_text + "=" * (-len(sig_text) % 4))
    except Exception as exc:
        raise invalid from exc
    if not isinstance(payload, dict) or set(payload) != {
        "v",
        "call",
        "ord",
        "gen",
        "kid",
    }:
        raise invalid
    expected_sig = hmac.new(
        _ticket_mac_key(key_config), payload_bytes, hashlib.sha256
    ).digest()
    if not hmac.compare_digest(sig, expected_sig):
        raise invalid
    error = _binding_error(payload["call"], payload["ord"], payload["gen"], payload["kid"])
    if error is not None:
        raise invalid
    if payload["v"] != ENCODING_VERSION or payload["kid"] != key_config.key_id:
        raise TicketError(
            ComparisonUnavailableReason.KEY_EPOCH_MISMATCH, "ticket key mismatch"
        )
    return PromotionTicketBinding(
        litellm_call_id=payload["call"],
        ordinal=payload["ord"],
        generation=payload["gen"],
        key_id=payload["kid"],
    )
