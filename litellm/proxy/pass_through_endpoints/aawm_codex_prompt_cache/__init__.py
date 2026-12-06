"""Bounded, keyed prompt-cache diagnostics for prepared Responses bodies.

The package is deliberately split by ownership:

``types``
    Closed vocabularies, safe comparison snapshots, and the strict validator
    that history and query owners reuse instead of re-declaring strings.
``config``
    Strict managed-key/environment/enable parsing. Disabled by default; a
    missing or malformed key is ``key_unavailable``, never an unkeyed fallback.
``canonical``
    Versioned length-framed canonical encoding and HKDF-SHA-256/HMAC-SHA-256
    domain fingerprints.
``comparison``
    Pure prefix comparison producing only safe metadata.
``tickets``
    Signed opaque postcommit promotion tickets.
``coordinator``
    Coordinator-facing protocol and result types. The shared-Redis
    implementation is owned elsewhere; nothing here performs I/O.

Only :mod:`canonical` and :mod:`tickets` touch key material. No module in this
package imports a provider client, performs network I/O, or retains a body.
"""

from __future__ import annotations

from .canonical import (
    SnapshotBuildResult,
    build_snapshot,
    decode_snapshot,
    derive_hmac_key,
    encode_snapshot,
)
from .comparison import (
    build_comparison,
    cold_comparison,
    compare_snapshots,
)
from .config import (
    ENV_CODEX_PROMPT_CACHE_ENABLED,
    ENV_CODEX_PROMPT_CACHE_ENVIRONMENT,
    ENV_CODEX_PROMPT_CACHE_KEY_B64,
    ENV_CODEX_PROMPT_CACHE_KEY_ID,
    ENV_CODEX_PROMPT_CACHE_NAMESPACE,
    ConfigResolutionState,
    PromptCacheConfigResolution,
    PromptCacheKeyConfig,
    load_prompt_cache_config,
    parse_managed_key_b64,
)
from .coordinator import (
    BaselineClaim,
    BaselineContinuity,
    ClaimState,
    PromotionResult,
    PromotionState,
    PromptCacheBaselineCoordinator,
    build_redis_key_prefix,
)
from .tickets import (
    PromotionTicketBinding,
    TicketError,
    issue_promotion_ticket,
    parse_promotion_ticket,
)
from .types import (
    COMPARISON_UNAVAILABLE_REASONS,
    ENCODING_VERSION,
    MAX_ACTIVE_SESSIONS,
    MAX_INPUT_ITEMS,
    MAX_SNAPSHOT_BYTES,
    PROMPT_CACHE_METADATA_KEY,
    PROMPT_CACHE_METADATA_VERSION,
    PROVIDER_DIAGNOSTIC_VALUES,
    SETTING_DOMAINS,
    SNAPSHOT_LIFETIME_SECONDS,
    ComparisonAvailability,
    ComparisonRelation,
    ComparisonUnavailableReason,
    ComparisonValidationError,
    FingerprintDomain,
    InputItemType,
    PromptComparison,
    PromptSnapshot,
    SessionScope,
    SnapshotBuildError,
    classify_input_item_type,
    comparison_from_safe_dict,
)

__all__ = [
    "COMPARISON_UNAVAILABLE_REASONS",
    "ENCODING_VERSION",
    "ENV_CODEX_PROMPT_CACHE_ENABLED",
    "ENV_CODEX_PROMPT_CACHE_ENVIRONMENT",
    "ENV_CODEX_PROMPT_CACHE_KEY_B64",
    "ENV_CODEX_PROMPT_CACHE_KEY_ID",
    "ENV_CODEX_PROMPT_CACHE_NAMESPACE",
    "MAX_ACTIVE_SESSIONS",
    "MAX_INPUT_ITEMS",
    "MAX_SNAPSHOT_BYTES",
    "PROMPT_CACHE_METADATA_KEY",
    "PROMPT_CACHE_METADATA_VERSION",
    "PROVIDER_DIAGNOSTIC_VALUES",
    "SETTING_DOMAINS",
    "SNAPSHOT_LIFETIME_SECONDS",
    "BaselineClaim",
    "BaselineContinuity",
    "ClaimState",
    "ComparisonAvailability",
    "ComparisonRelation",
    "ComparisonUnavailableReason",
    "ComparisonValidationError",
    "ConfigResolutionState",
    "FingerprintDomain",
    "InputItemType",
    "PromotionResult",
    "PromotionState",
    "PromotionTicketBinding",
    "PromptCacheBaselineCoordinator",
    "PromptCacheConfigResolution",
    "PromptCacheKeyConfig",
    "PromptComparison",
    "PromptSnapshot",
    "SessionScope",
    "SnapshotBuildError",
    "SnapshotBuildResult",
    "TicketError",
    "build_comparison",
    "build_redis_key_prefix",
    "build_snapshot",
    "classify_input_item_type",
    "cold_comparison",
    "compare_snapshots",
    "comparison_from_safe_dict",
    "decode_snapshot",
    "derive_hmac_key",
    "encode_snapshot",
    "issue_promotion_ticket",
    "load_prompt_cache_config",
    "parse_managed_key_b64",
    "parse_promotion_ticket",
]
