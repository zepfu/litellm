"""Strict D1-802 managed-key and environment configuration.

Disabled by default. A missing or malformed key is reported as
``key_unavailable`` and never produces an unkeyed, redacted, or per-worker
fallback.
"""

from __future__ import annotations

import base64
import binascii
import os
import re
from dataclasses import dataclass, field
from enum import Enum

from .types import ComparisonUnavailableReason

ENV_CODEX_PROMPT_CACHE_ENABLED = "AAWM_CODEX_PROMPT_CACHE_ENABLED"
ENV_CODEX_PROMPT_CACHE_ENVIRONMENT = "AAWM_CODEX_PROMPT_CACHE_ENVIRONMENT"
ENV_CODEX_PROMPT_CACHE_KEY_B64 = "AAWM_CODEX_PROMPT_CACHE_KEY_B64"
ENV_CODEX_PROMPT_CACHE_KEY_ID = "AAWM_CODEX_PROMPT_CACHE_KEY_ID"
ENV_CODEX_PROMPT_CACHE_NAMESPACE = "AAWM_CODEX_PROMPT_CACHE_NAMESPACE"

KEY_BYTES = 32

# Accept canonical padded or unpadded Base64; validation and the decoded
# length check still reject every non-32-byte value.
_KEY_B64_PATTERN = re.compile(r"^[A-Za-z0-9+/]{43}=?$")

_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")


class ConfigResolutionState(str, Enum):
    """Outcome of strict configuration resolution."""

    DISABLED = "disabled"
    KEY_UNAVAILABLE = "key_unavailable"
    READY = "ready"


@dataclass(frozen=True)
class PromptCacheKeyConfig:
    """Validated managed key material. Nonsecret except ``key``."""

    key: bytes = field(repr=False)
    key_id: str
    environment: str
    namespace: str

    def __post_init__(self) -> None:
        if not isinstance(self.key, bytes) or len(self.key) != KEY_BYTES:
            raise ValueError("prompt-cache key must contain exactly 32 bytes")


@dataclass(frozen=True)
class PromptCacheConfigResolution:
    """Strict resolution result. Never raises for bad configuration."""

    state: ConfigResolutionState
    config: PromptCacheKeyConfig | None = None
    # Closed reasons only; no arbitrary diagnostic text.
    unavailable_reason: ComparisonUnavailableReason | None = None

    @property
    def enabled(self) -> bool:
        return self.state is ConfigResolutionState.READY


def parse_managed_key_b64(raw: str | None) -> bytes | None:
    """Decode a managed Base64 key that must be exactly 32 bytes.

    Returns ``None`` for missing or malformed input. The caller surfaces a
    closed ``key_unavailable`` state; no fallback key is ever derived.
    """
    if raw is None:
        return None
    candidate = raw.strip()
    if not candidate or not _KEY_B64_PATTERN.fullmatch(candidate):
        return None
    try:
        decoded = base64.b64decode(candidate + ("=" * (-len(candidate) % 4)), validate=True)
    except (binascii.Error, ValueError):
        return None
    if len(decoded) != KEY_BYTES or base64.b64encode(decoded).decode("ascii").rstrip("=") != candidate.rstrip("="):
        return None
    return decoded


def _validate_name(raw: str | None) -> str | None:
    if raw is None:
        return None
    candidate = raw.strip()
    if not candidate or not _NAME_PATTERN.fullmatch(candidate):
        return None
    return candidate


def load_prompt_cache_config(
    environ: dict[str, str] | None = None,
) -> PromptCacheConfigResolution:
    """Resolve D1-802 configuration strictly from environment variables.

    ``environ`` defaults to ``os.environ``; tests inject a mapping. Enable is
    explicit and defaults to false. Missing or malformed key, key ID,
    environment, or namespace yields ``key_unavailable`` without an
    unkeyed fallback.
    """
    env = os.environ if environ is None else environ
    raw_enabled = env.get(ENV_CODEX_PROMPT_CACHE_ENABLED)
    if raw_enabled is None or raw_enabled.strip().lower() not in {
        "1",
        "true",
        "t",
        "yes",
        "y",
        "on",
    }:
        return PromptCacheConfigResolution(state=ConfigResolutionState.DISABLED)

    key = parse_managed_key_b64(env.get(ENV_CODEX_PROMPT_CACHE_KEY_B64))
    key_id = _validate_name(env.get(ENV_CODEX_PROMPT_CACHE_KEY_ID))
    environment = _validate_name(env.get(ENV_CODEX_PROMPT_CACHE_ENVIRONMENT))
    namespace = _validate_name(env.get(ENV_CODEX_PROMPT_CACHE_NAMESPACE))
    if key is None or key_id is None or environment is None or namespace is None:
        return PromptCacheConfigResolution(
            state=ConfigResolutionState.KEY_UNAVAILABLE,
            unavailable_reason=ComparisonUnavailableReason.KEY_UNAVAILABLE,
        )
    return PromptCacheConfigResolution(
        state=ConfigResolutionState.READY,
        config=PromptCacheKeyConfig(
            key=key,
            key_id=key_id,
            environment=environment,
            namespace=namespace,
        ),
    )
