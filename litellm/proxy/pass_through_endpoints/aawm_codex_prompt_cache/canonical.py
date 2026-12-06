"""Versioned canonical encoding and keyed fingerprint derivation.

The encoding is deterministic, length-framed, and domain-separated. Every
value in the exact prepared body participates in the fingerprint; no
redaction, truncation, or normalization happens before hashing. Only keyed
HMAC digests leave this module. Canonicalized content, prompt text, and key
material are never returned, encoded, or logged.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from .config import PromptCacheKeyConfig
from .types import (
    ENCODING_VERSION,
    MAX_INPUT_ITEMS,
    MAX_SNAPSHOT_BYTES,
    SETTING_DOMAINS,
    ComparisonUnavailableReason,
    FingerprintDomain,
    InputItemType,
    PromptSnapshot,
    SessionScope,
    SnapshotBuildError,
    classify_input_item_type,
)

_HKDF_INFO = b"litellm/aawm/codex-prompt-cache/v1"
_SNAPSHOT_MAGIC = b"AWMPC1\x00"
_DIGEST_BYTES = 32
_HEADER_TAG = b"h"

# Single-byte, length-framed domain tags. Framing prevents cross-domain
# concatenation ambiguity without relying on a registry that could drift.
_DOMAIN_TAGS: dict[FingerprintDomain, bytes] = {
    FingerprintDomain.MODEL: b"m",
    FingerprintDomain.REASONING_EFFORT: b"r",
    FingerprintDomain.SERVICE_TIER: b"s",
    FingerprintDomain.TOOLS: b"t",
    FingerprintDomain.TOOL_CHOICE: b"c",
    FingerprintDomain.PARALLEL_TOOLS: b"p",
    FingerprintDomain.CACHE_SETTINGS: b"k",
    FingerprintDomain.RESIDUAL_ENVELOPE: b"e",
    FingerprintDomain.PREPARED_BODY: b"b",
}

_ITEM_TAG = b"i"

_CACHE_SETTING_KEYS = ("prompt_cache_key", "prompt_cache_retention", "store")

_EXTRACTED_BODY_KEYS = frozenset(
    {
        "input",
        "model",
        "reasoning",
        "service_tier",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        *_CACHE_SETTING_KEYS,
    }
)

_ITEM_TYPE_CODES: dict[InputItemType, int] = {item_type: index + 1 for index, item_type in enumerate(InputItemType)}
_ITEM_TYPE_BY_CODE = {code: item_type for item_type, code in _ITEM_TYPE_CODES.items()}


def _frame(label: bytes, payload: bytes) -> bytes:
    """Length-frame one label and payload (2-byte label, 4-byte payload)."""
    return len(label).to_bytes(2, "big") + label + len(payload).to_bytes(4, "big") + payload


def _canonical_json(value: Any) -> bytes:
    """Deterministic JSON encoding preserving missing/null/empty/type.

    Object keys are sorted and separators are compact. ``ensure_ascii=False``
    preserves non-ASCII text byte-for-byte after UTF-8 encoding. Non-finite
    floats and non-string mapping keys are rejected rather than silently
    normalized, because the fingerprint must represent the exact wire value.
    """
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


_MISSING = object()


def _typed(value: Any) -> Any:
    """Mark missing versus null without discarding the underlying value."""
    if value is _MISSING:
        return {"__d1_missing__": True}
    return {"__d1_value__": value}


def _extract_domain_value(body: Mapping[str, Any], domain: FingerprintDomain) -> Any:
    if domain is FingerprintDomain.MODEL:
        return body.get("model", _MISSING)
    if domain is FingerprintDomain.REASONING_EFFORT:
        reasoning = body.get("reasoning", _MISSING)
        if isinstance(reasoning, Mapping):
            reasoning = reasoning.get("effort", _MISSING)
        return reasoning
    if domain is FingerprintDomain.SERVICE_TIER:
        return body.get("service_tier", _MISSING)
    if domain is FingerprintDomain.TOOLS:
        return body.get("tools", _MISSING)
    if domain is FingerprintDomain.TOOL_CHOICE:
        return body.get("tool_choice", _MISSING)
    if domain is FingerprintDomain.PARALLEL_TOOLS:
        return body.get("parallel_tool_calls", _MISSING)
    if domain is FingerprintDomain.CACHE_SETTINGS:
        return {key: _typed(body.get(key, _MISSING)) for key in _CACHE_SETTING_KEYS}
    if domain is FingerprintDomain.RESIDUAL_ENVELOPE:
        residual = {key: _typed(value) for key, value in body.items() if key not in _EXTRACTED_BODY_KEYS}
        reasoning = body.get("reasoning", _MISSING)
        if isinstance(reasoning, Mapping):
            non_effort_reasoning = {key: value for key, value in reasoning.items() if key != "effort"}
            if non_effort_reasoning:
                residual["reasoning"] = _typed(non_effort_reasoning)
        return residual
    if domain is FingerprintDomain.PREPARED_BODY:
        return dict(body)
    raise SnapshotBuildError(ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE, "unknown domain")


def _scope_dict(scope: SessionScope) -> dict[str, str]:
    return {
        "environment": scope.environment,
        "tenant": scope.tenant,
        "principal": scope.principal,
        "session_id": scope.session_id,
    }


def derive_hmac_key(config: PromptCacheKeyConfig, scope: SessionScope) -> bytes:
    """Derive the scope-bound per-epoch HMAC key with HKDF-SHA-256.

    Binding the canonical scope into the HKDF info prevents comparing
    fingerprints across sessions, tenants, principals, or environments even
    when the same managed key and key ID are configured.
    """
    info = (
        _HKDF_INFO
        + b"\x00key_epoch\x00"
        + config.key_id.encode("utf-8")
        + b"\x00scope\x00"
        + _canonical_json(_scope_dict(scope))
    )
    return HKDF(
        algorithm=hashes.SHA256(),
        length=32,
        salt=None,
        info=info,
    ).derive(config.key)


@dataclass(frozen=True)
class SnapshotBuildResult:
    """Outcome of fingerprinting one prepared body."""

    snapshot: PromptSnapshot | None
    unavailable_reason: ComparisonUnavailableReason | None


def _hmac(mac_key: bytes, label: bytes, payload: bytes) -> bytes:
    return hmac.new(mac_key, _frame(label, payload), hashlib.sha256).digest()


def _domain_payload(
    body: Mapping[str, Any],
    domain: FingerprintDomain,
    *,
    prepared_body_bytes: bytes | None,
) -> bytes:
    if domain is FingerprintDomain.PREPARED_BODY and prepared_body_bytes is not None:
        return prepared_body_bytes
    return _canonical_json(_typed(_extract_domain_value(body, domain)))


def build_snapshot(
    body: Mapping[str, Any],
    *,
    scope: SessionScope,
    key_config: PromptCacheKeyConfig,
    captured_at_epoch: float,
    prepared_body_bytes: bytes | None = None,
) -> SnapshotBuildResult:
    """Fingerprint one exact prepared OpenAI Responses body.

    Returns a closed unavailable reason when the body cannot be encoded
    within the frozen bounds. Performs no I/O and never raises for
    unbuildable input; only keyed fingerprints and closed item types are
    produced. When supplied, ``prepared_body_bytes`` is the exact serialized
    request content observed at the send boundary and feeds the whole-body
    domain without parse/re-serialization. The snapshot is transient: persist
    only ``encode_snapshot``.
    """
    try:
        if not isinstance(body, Mapping):
            raise SnapshotBuildError(
                ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE,
                "prepared body must be an object",
            )
        input_items = body.get("input")
        if not isinstance(input_items, list):
            raise SnapshotBuildError(
                ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE,
                "input must be a list",
            )
        if len(input_items) > MAX_INPUT_ITEMS:
            raise SnapshotBuildError(
                ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE,
                "input exceeds the item bound",
            )
        if prepared_body_bytes is not None and not isinstance(prepared_body_bytes, bytes):
            raise SnapshotBuildError(
                ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE,
                "prepared body bytes must be bytes",
            )
        if (
            isinstance(captured_at_epoch, bool)
            or not isinstance(captured_at_epoch, (int, float))
            or not math.isfinite(captured_at_epoch)
        ):
            raise SnapshotBuildError(
                ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE,
                "capture time must be finite numeric",
            )
        mac_key = derive_hmac_key(key_config, scope)
        item_fingerprints = tuple(_hmac(mac_key, _ITEM_TAG, _canonical_json(item)) for item in input_items)
        item_types = tuple(classify_input_item_type(item) for item in input_items)
        settings = tuple(
            (
                domain,
                _hmac(
                    mac_key,
                    _DOMAIN_TAGS[domain],
                    _domain_payload(
                        body,
                        domain,
                        prepared_body_bytes=prepared_body_bytes,
                    ),
                ),
            )
            for domain in SETTING_DOMAINS
        )
        snapshot = PromptSnapshot(
            scope=scope,
            item_fingerprints=item_fingerprints,
            item_types=item_types,
            settings=settings,
            captured_at_epoch=float(captured_at_epoch),
            encoding_version=ENCODING_VERSION,
            key_epoch=key_config.key_id,
        )
        # Enforce the frozen encoded-size bound before the snapshot can reach
        # the shared store. No content is returned either way.
        encode_snapshot(snapshot)
        return SnapshotBuildResult(snapshot=snapshot, unavailable_reason=None)
    except SnapshotBuildError as exc:
        return SnapshotBuildResult(snapshot=None, unavailable_reason=exc.reason)
    except Exception:  # noqa: BLE001 - diagnostic must never raise into transport
        # Any non-JSON value (NaN, non-string keys, frozen containers) or
        # encoding fault becomes one closed state; transport is unaffected.
        return SnapshotBuildResult(
            snapshot=None,
            unavailable_reason=ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE,
        )


def encode_snapshot(snapshot: PromptSnapshot) -> bytes:
    """Encode the transient snapshot for the shared-store owner.

    Only keyed HMAC values, the opaque scope, closed item types, and the
    capture time are encoded. No prompt content, canonicalized content, or
    credential is included. The result is deterministic for one snapshot.
    """
    settings = snapshot.settings_map
    parts: list[bytes] = [
        _frame(
            _HEADER_TAG,
            _canonical_json(
                {
                    "encoding_version": snapshot.encoding_version,
                    "key_epoch": snapshot.key_epoch,
                    "captured_at_epoch": snapshot.captured_at_epoch,
                    "scope": _scope_dict(snapshot.scope),
                }
            ),
        )
    ]
    for domain in SETTING_DOMAINS:
        parts.append(_frame(_DOMAIN_TAGS[domain], settings[domain]))
    for index, fingerprint in enumerate(snapshot.item_fingerprints):
        parts.append(
            _frame(
                _ITEM_TAG,
                struct.pack(">I", index) + fingerprint + bytes([_ITEM_TYPE_CODES[snapshot.item_types[index]]]),
            )
        )
    encoded = _SNAPSHOT_MAGIC + b"".join(parts)
    if len(encoded) > MAX_SNAPSHOT_BYTES:
        raise SnapshotBuildError(
            ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE,
            "encoded snapshot exceeds the size bound",
        )
    return encoded


def _decode_header(payload: bytes) -> tuple[float, str, SessionScope]:
    try:
        header = json.loads(payload.decode("utf-8"))
    except Exception as exc:
        raise SnapshotBuildError(ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE, "invalid header") from exc
    if not isinstance(header, dict) or set(header) != {
        "encoding_version",
        "key_epoch",
        "captured_at_epoch",
        "scope",
    }:
        raise SnapshotBuildError(ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE, "invalid header")
    encoding_version = header["encoding_version"]
    key_epoch = header["key_epoch"]
    captured_at_epoch = header["captured_at_epoch"]
    scope_value = header["scope"]
    if isinstance(encoding_version, bool) or encoding_version != ENCODING_VERSION:
        raise SnapshotBuildError(ComparisonUnavailableReason.ENCODING_MISMATCH, "incompatible encoding")
    if not isinstance(key_epoch, str) or not key_epoch:
        raise SnapshotBuildError(ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE, "invalid key epoch")
    if (
        isinstance(captured_at_epoch, bool)
        or not isinstance(captured_at_epoch, (int, float))
        or not math.isfinite(captured_at_epoch)
    ):
        raise SnapshotBuildError(ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE, "invalid capture time")
    if not isinstance(scope_value, dict) or set(scope_value) != {
        "environment",
        "tenant",
        "principal",
        "session_id",
    }:
        raise SnapshotBuildError(ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE, "invalid scope")
    if any(
        not isinstance(scope_value[field], str) or not scope_value[field]
        for field in ("environment", "tenant", "principal", "session_id")
    ):
        raise SnapshotBuildError(ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE, "invalid scope")
    try:
        scope = SessionScope(
            environment=scope_value["environment"],
            tenant=scope_value["tenant"],
            principal=scope_value["principal"],
            session_id=scope_value["session_id"],
        )
    except ValueError as exc:
        raise SnapshotBuildError(ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE, "invalid scope") from exc
    return float(captured_at_epoch), key_epoch, scope


def _decode_frames(raw: bytes) -> list[tuple[bytes, bytes]]:
    """Split the encoded snapshot into strictly validated ``(label, payload)`` frames."""
    if not raw.startswith(_SNAPSHOT_MAGIC):
        raise SnapshotBuildError(ComparisonUnavailableReason.ENCODING_MISMATCH, "unknown snapshot encoding")
    offset = len(_SNAPSHOT_MAGIC)
    frames: list[tuple[bytes, bytes]] = []
    while offset < len(raw):
        if offset + 2 > len(raw):
            raise SnapshotBuildError(
                ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE,
                "truncated frame label",
            )
        label_length = int.from_bytes(raw[offset : offset + 2], "big")
        offset += 2
        if label_length != 1 or offset + label_length > len(raw):
            raise SnapshotBuildError(
                ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE,
                "invalid frame label",
            )
        label = raw[offset : offset + label_length]
        offset += label_length
        if offset + 4 > len(raw):
            raise SnapshotBuildError(
                ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE,
                "truncated frame length",
            )
        payload_length = int.from_bytes(raw[offset : offset + 4], "big")
        offset += 4
        if payload_length > MAX_SNAPSHOT_BYTES or offset + payload_length > len(raw):
            raise SnapshotBuildError(
                ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE,
                "truncated frame payload",
            )
        frames.append((label, raw[offset : offset + payload_length]))
        offset += payload_length
    return frames


def _decode_item_frames(
    item_frames: list[tuple[bytes, bytes]],
) -> tuple[tuple[bytes, ...], tuple[InputItemType, ...]]:
    """Decode sequential item frames into fingerprint and type tuples."""
    if len(item_frames) > MAX_INPUT_ITEMS:
        raise SnapshotBuildError(ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE, "too many items")
    item_fingerprints: list[bytes] = []
    item_types: list[InputItemType] = []
    for expected_index, (_, payload) in enumerate(item_frames):
        if len(payload) != 4 + _DIGEST_BYTES + 1:
            raise SnapshotBuildError(ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE, "invalid item frame")
        index = int.from_bytes(payload[:4], "big")
        if index != expected_index:
            raise SnapshotBuildError(
                ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE,
                "items are not sequential",
            )
        item_fingerprints.append(payload[4 : 4 + _DIGEST_BYTES])
        item_type = _ITEM_TYPE_BY_CODE.get(payload[-1])
        if item_type is None:
            raise SnapshotBuildError(
                ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE,
                "unknown item type",
            )
        item_types.append(item_type)
    return tuple(item_fingerprints), tuple(item_types)


def decode_snapshot(encoded: bytes) -> PromptSnapshot:
    """Decode and strictly validate an encoded snapshot.

    Raises :class:`SnapshotBuildError` for malformed or oversized input and
    ``ENCODING_MISMATCH`` for a foreign encoding version. The decoder never
    reconstructs or returns prompt content.
    """
    if not isinstance(encoded, (bytes, bytearray)):
        raise SnapshotBuildError(
            ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE,
            "snapshot must be bytes",
        )
    raw = bytes(encoded)
    if len(raw) > MAX_SNAPSHOT_BYTES:
        raise SnapshotBuildError(ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE, "snapshot too large")
    frames = _decode_frames(raw)
    header_frames = [payload for label, payload in frames if label == b"h"]
    if len(header_frames) != 1:
        raise SnapshotBuildError(
            ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE,
            "exactly one header frame is required",
        )
    captured_at_epoch, key_epoch, scope = _decode_header(header_frames[0])

    settings: dict[FingerprintDomain, bytes] = {}
    for domain in SETTING_DOMAINS:
        matches = [payload for label, payload in frames if label == _DOMAIN_TAGS[domain]]
        if len(matches) != 1 or len(matches[0]) != _DIGEST_BYTES:
            raise SnapshotBuildError(
                ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE,
                "each settings domain requires exactly one 32-byte digest",
            )
        settings[domain] = matches[0]

    item_frames = [(label, payload) for label, payload in frames if label == _ITEM_TAG]
    item_fingerprints, item_types = _decode_item_frames(item_frames)

    known_labels = {b"h", _ITEM_TAG, *(_DOMAIN_TAGS[d] for d in SETTING_DOMAINS)}
    unknown = [label for label, _ in frames if label not in known_labels]
    if unknown:
        raise SnapshotBuildError(ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE, "unknown frame label")
    return PromptSnapshot(
        scope=scope,
        item_fingerprints=tuple(item_fingerprints),
        item_types=tuple(item_types),
        settings=tuple((domain, settings[domain]) for domain in SETTING_DOMAINS),
        captured_at_epoch=captured_at_epoch,
        encoding_version=ENCODING_VERSION,
        key_epoch=key_epoch,
    )
