"""Closed, safe vocabularies for D1-802 prompt-cache diagnostics.

Everything in this module is safe to persist in session-history metadata or
emit from the operational read-only query. No raw prompt, fingerprint vector,
canonicalized content, credential, or turn-state value may enter these types.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any, TypeVar

#: Persisted under ``session_history.metadata``.
PROMPT_CACHE_METADATA_KEY = "codex_prompt_cache_v1"
PROMPT_CACHE_METADATA_VERSION = 1

#: Version of the canonical encoding + HKDF/HMAC contract. Bumping this
#: fences comparison against every earlier baseline.
ENCODING_VERSION = 1

#: Absolute lifetime, measured from original capture. Never extended.
SNAPSHOT_LIFETIME_SECONDS = 30 * 60
MAX_INPUT_ITEMS = 4096
MAX_SNAPSHOT_BYTES = 512 * 1024
MAX_ACTIVE_SESSIONS = 256

# Closed native provider diagnostic vocabulary shared by the producer,
# history write gate, and operational reader. Unknown provider text is never
# retained; an exact value outside this set is omitted or rejected.
PROVIDER_DIAGNOSTIC_VALUES: frozenset[str] = frozenset(
    {
        "server_error",
        "rate_limit_exceeded",
        "usage_limit_reached",
        "insufficient_quota",
        "invalid_prompt",
        "invalid_request",
        "context_length_exceeded",
        "model_not_found",
        "overloaded",
        "timeout",
        "upstream_timeout",
        "content_filter",
        "safety_rejected",
        "max_output_tokens",
        "tool_use_error",
        "image_generation_error",
        "computer_use_error",
        "mcp_error",
        "cancelled_by_user",
        "incomplete",
        "other",
    }
)


class FingerprintDomain(str, Enum):
    """Ordered fingerprint domains derived from one prepared request."""

    ITEMS = "items"
    MODEL = "model"
    REASONING_EFFORT = "reasoning_effort"
    SERVICE_TIER = "service_tier"
    TOOLS = "tools"
    TOOL_CHOICE = "tool_choice"
    PARALLEL_TOOLS = "parallel_tools"
    CACHE_SETTINGS = "cache_settings"
    RESIDUAL_ENVELOPE = "residual_envelope"
    PREPARED_BODY = "prepared_body"


#: Domains reported individually in ``settings_changed``. Ordered input items
#: are reported through ``relation``/``first_changed_index`` instead.
SETTING_DOMAINS: tuple[FingerprintDomain, ...] = tuple(
    domain for domain in FingerprintDomain if domain is not FingerprintDomain.ITEMS
)


class ComparisonAvailability(str, Enum):
    """Whether a baseline comparison was computable."""

    AVAILABLE = "available"
    MISSING = "missing"
    AMBIGUOUS = "ambiguous"
    INCOMPATIBLE = "incompatible"
    UNAVAILABLE = "unavailable"


class ComparisonUnavailableReason(str, Enum):
    """Closed reasons an explicit cold state was produced.

    ``NO_BASELINE`` and ``PREDECESSOR_FENCED`` accompany ``missing``;
    ``OVERLAPPING_CANDIDATES`` accompanies ``ambiguous``; ``KEY_EPOCH_MISMATCH``,
    ``ENCODING_MISMATCH``, and ``SCOPE_MISMATCH`` accompany ``incompatible``; the remainder
    accompany ``unavailable``.
    """

    NO_BASELINE = "no_baseline"
    PREDECESSOR_FENCED = "predecessor_fenced"
    OVERLAPPING_CANDIDATES = "overlapping_candidates"
    KEY_EPOCH_MISMATCH = "key_epoch_mismatch"
    ENCODING_MISMATCH = "encoding_mismatch"
    SCOPE_MISMATCH = "scope_mismatch"
    CAPACITY_EXHAUSTED = "capacity_exhausted"
    STORE_UNAVAILABLE = "store_unavailable"
    SNAPSHOT_EXPIRED = "snapshot_expired"
    SNAPSHOT_UNBUILDABLE = "snapshot_unbuildable"
    KEY_UNAVAILABLE = "key_unavailable"
    AUTH_SCOPE_UNAVAILABLE = "auth_scope_unavailable"


COMPARISON_UNAVAILABLE_REASONS: frozenset[str] = frozenset(reason.value for reason in ComparisonUnavailableReason)


class ComparisonRelation(str, Enum):
    """Relationship between the current ordered items and the baseline."""

    IDENTICAL = "identical"
    APPENDED = "appended"
    CHANGED = "changed"
    TRUNCATED = "truncated"


class InputItemType(str, Enum):
    """Closed item-type projection used for the first-change position.

    ``other`` means a recognized container whose ``type`` is outside this
    closed vocabulary; ``malformed`` means the item was not a JSON object.
    """

    END_OF_INPUT = "end_of_input"
    MESSAGE = "message"
    FUNCTION_CALL = "function_call"
    FUNCTION_CALL_OUTPUT = "function_call_output"
    WEB_SEARCH_CALL = "web_search_call"
    COMPUTER_CALL = "computer_call"
    REASONING = "reasoning"
    IMAGE_GENERATION_CALL = "image_generation_call"
    CODE_INTERPRETER_CALL = "code_interpreter_call"
    LOCAL_SHELL_CALL = "local_shell_call"
    MCP_CALL = "mcp_call"
    MCP_LIST_TOOLS = "mcp_list_tools"
    MCP_APPROVAL_REQUEST = "mcp_approval_request"
    MCP_APPROVAL_RESPONSE = "mcp_approval_response"
    CUSTOM_TOOL_CALL = "custom_tool_call"
    ITEM_REFERENCE = "item_reference"
    OTHER = "other"
    MALFORMED = "malformed"


_ITEM_TYPE_VALUES = frozenset(item.value for item in InputItemType if item is not InputItemType.END_OF_INPUT)


def classify_input_item_type(item: Any) -> InputItemType:
    """Project one prepared input item to the closed type enum."""
    if not isinstance(item, Mapping):
        return InputItemType.MALFORMED
    value = item.get("type")
    if isinstance(value, str) and value in _ITEM_TYPE_VALUES:
        return InputItemType(value)
    return InputItemType.OTHER


@dataclass(frozen=True)
class SessionScope:
    """Authenticated cross-request comparison scope.

    Every field is opaque server-owned identity. Raw OAuth tokens, API keys,
    and turn-state values are never accepted here. The explicit dataclass
    decorator is applied below to keep the declaration order readable.
    """

    environment: str
    tenant: str
    principal: str
    session_id: str

    def __post_init__(self) -> None:
        """Reject ambiguous or unsafe scope components on every construction."""
        for name in ("environment", "tenant", "principal", "session_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value or len(value) > 512:
                raise ValueError(f"{name} must be non-empty text <= 512 characters")
            if any(ord(char) < 0x20 or ord(char) == 0x7F for char in value):
                raise ValueError(f"{name} cannot contain control characters")


@dataclass(frozen=True)
class PromptSnapshot:
    """Transient keyed fingerprint vector; never persisted or logged."""

    scope: SessionScope
    item_fingerprints: tuple[bytes, ...]
    item_types: tuple[InputItemType, ...]
    settings: tuple[tuple[FingerprintDomain, bytes], ...]
    captured_at_epoch: float
    encoding_version: int
    key_epoch: str

    @property
    def settings_map(self) -> dict[FingerprintDomain, bytes]:
        return dict(self.settings)

    @property
    def item_count(self) -> int:
        return len(self.item_fingerprints)


@dataclass(frozen=True)
class PromptComparison:
    """Safe, persistable comparison metadata."""

    availability: ComparisonAvailability
    unavailable_reason: ComparisonUnavailableReason | None
    matched_prior_item_count: int | None
    relation: ComparisonRelation | None
    append_only: bool | None
    first_changed_index: int | None
    prior_item_type: InputItemType | None
    current_item_type: InputItemType | None
    settings_changed: tuple[FingerprintDomain, ...]

    def to_safe_dict(self) -> dict[str, Any]:
        """Serialize only allowlisted safe metadata."""
        return {
            "availability": self.availability.value,
            "unavailable_reason": (self.unavailable_reason.value if self.unavailable_reason is not None else None),
            "matched_prior_item_count": self.matched_prior_item_count,
            "relation": self.relation.value if self.relation is not None else None,
            "append_only": self.append_only,
            "first_changed_index": self.first_changed_index,
            "prior_item_type": (self.prior_item_type.value if self.prior_item_type is not None else None),
            "current_item_type": (self.current_item_type.value if self.current_item_type is not None else None),
            "settings_changed": [domain.value for domain in self.settings_changed],
        }


class SnapshotBuildError(ValueError):
    """Raised when a prepared body cannot be encoded within the frozen bounds."""

    def __init__(self, reason: ComparisonUnavailableReason, detail: str) -> None:
        super().__init__(detail)
        self.reason = reason


class ComparisonValidationError(ValueError):
    """Raised when an untrusted persisted comparison object fails validation."""


def comparison_from_safe_dict(value: Any) -> PromptComparison:
    """Validate an untrusted dict into a typed comparison.

    History and query owners call this rather than duplicating the closed
    vocabularies. Raises :class:`ComparisonValidationError` on any mismatch.
    """
    if not isinstance(value, Mapping):
        raise ComparisonValidationError("comparison must be an object")
    expected_keys = {
        "availability",
        "unavailable_reason",
        "matched_prior_item_count",
        "relation",
        "append_only",
        "first_changed_index",
        "prior_item_type",
        "current_item_type",
        "settings_changed",
    }
    if set(value) != expected_keys:
        raise ComparisonValidationError("comparison has unexpected keys")

    availability = _enum_from_value(ComparisonAvailability, value["availability"], "availability")
    raw_reason = value["unavailable_reason"]
    reason: ComparisonUnavailableReason | None = None
    if raw_reason is not None:
        reason = _enum_from_value(ComparisonUnavailableReason, raw_reason, "unavailable_reason")

    def optional_enum(raw: Any, enum: type[_EnumT], label: str) -> _EnumT | None:
        if raw is None:
            return None
        return _enum_from_value(enum, raw, label)

    matched = _optional_non_negative_int(value["matched_prior_item_count"], "matched")
    relation = optional_enum(value["relation"], ComparisonRelation, "relation")
    append_only = value["append_only"]
    if append_only is not None and not isinstance(append_only, bool):
        raise ComparisonValidationError("append_only must be a boolean or null")
    first_index = _optional_non_negative_int(value["first_changed_index"], "first index")
    prior_type = optional_enum(value["prior_item_type"], InputItemType, "prior_item_type")
    current_type = optional_enum(value["current_item_type"], InputItemType, "current_item_type")
    raw_domains = value["settings_changed"]
    if not isinstance(raw_domains, list):
        raise ComparisonValidationError("settings_changed must be a list")
    domains: list[FingerprintDomain] = []
    seen: set[str] = set()
    for raw in raw_domains:
        domain = _enum_from_value(FingerprintDomain, raw, "settings_changed entry")
        if domain is FingerprintDomain.ITEMS:
            raise ComparisonValidationError("items is not a settings domain")
        if domain.value in seen:
            raise ComparisonValidationError("settings_changed contains duplicates")
        seen.add(domain.value)
        domains.append(domain)
    ordered = tuple(domain for domain in SETTING_DOMAINS if domain in domains)
    if len(ordered) != len(domains):
        raise ComparisonValidationError("settings_changed is not canonical")
    if len(ordered) != len(set(domains)):
        raise ComparisonValidationError("settings_changed is not canonical")

    comparison = PromptComparison(
        availability=availability,
        unavailable_reason=reason,
        matched_prior_item_count=matched,
        relation=relation,
        append_only=append_only,
        first_changed_index=first_index,
        prior_item_type=prior_type,
        current_item_type=current_type,
        settings_changed=ordered,
    )
    _validate_comparison_semantics(comparison)
    return comparison


_EnumT = TypeVar("_EnumT", bound=Enum)


def _enum_from_value(enum_type: type[_EnumT], raw: Any, label: str) -> _EnumT:
    try:
        return enum_type(raw)
    except ValueError as exc:
        raise ComparisonValidationError(f"{label} is not a recognized value") from exc


def _optional_non_negative_int(raw: Any, label: str) -> int | None:
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise ComparisonValidationError(f"{label} must be a non-negative integer or null")
    return raw


_REASON_BY_AVAILABILITY: dict[ComparisonAvailability, frozenset[ComparisonUnavailableReason]] = {
    ComparisonAvailability.AVAILABLE: frozenset(),
    ComparisonAvailability.MISSING: frozenset(
        {ComparisonUnavailableReason.NO_BASELINE, ComparisonUnavailableReason.PREDECESSOR_FENCED}
    ),
    ComparisonAvailability.AMBIGUOUS: frozenset({ComparisonUnavailableReason.OVERLAPPING_CANDIDATES}),
    ComparisonAvailability.INCOMPATIBLE: frozenset(
        {
            ComparisonUnavailableReason.KEY_EPOCH_MISMATCH,
            ComparisonUnavailableReason.ENCODING_MISMATCH,
            ComparisonUnavailableReason.SCOPE_MISMATCH,
        }
    ),
    ComparisonAvailability.UNAVAILABLE: frozenset(
        {
            ComparisonUnavailableReason.CAPACITY_EXHAUSTED,
            ComparisonUnavailableReason.STORE_UNAVAILABLE,
            ComparisonUnavailableReason.SNAPSHOT_EXPIRED,
            ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE,
            ComparisonUnavailableReason.KEY_UNAVAILABLE,
            ComparisonUnavailableReason.AUTH_SCOPE_UNAVAILABLE,
        }
    ),
}


def _validate_comparison_semantics(comparison: PromptComparison) -> None:
    allowed = _REASON_BY_AVAILABILITY[comparison.availability]
    if comparison.availability is ComparisonAvailability.AVAILABLE:
        if comparison.unavailable_reason is not None:
            raise ComparisonValidationError("available comparison cannot carry a reason")
        if comparison.matched_prior_item_count is None:
            raise ComparisonValidationError("available comparison requires a matched count")
        if comparison.relation is None or comparison.append_only is None:
            raise ComparisonValidationError("available comparison requires relation")
    else:
        if comparison.unavailable_reason not in allowed:
            raise ComparisonValidationError("unavailable_reason does not belong to the availability")
        if (
            comparison.matched_prior_item_count is not None
            or comparison.relation is not None
            or comparison.append_only is not None
            or comparison.first_changed_index is not None
            or comparison.prior_item_type is not None
            or comparison.current_item_type is not None
            or comparison.settings_changed
        ):
            raise ComparisonValidationError("non-available comparison cannot carry comparison results")
    divergent_relations = {
        ComparisonRelation.APPENDED,
        ComparisonRelation.CHANGED,
        ComparisonRelation.TRUNCATED,
    }
    if comparison.relation in divergent_relations and comparison.first_changed_index is None:
        raise ComparisonValidationError("non-identical comparison requires a first-change index")
    if comparison.first_changed_index is not None and (
        comparison.prior_item_type is None or comparison.current_item_type is None
    ):
        raise ComparisonValidationError("first_changed_index requires both prior and current item types")
    if comparison.relation not in divergent_relations and (
        comparison.first_changed_index is not None
        or comparison.prior_item_type is not None
        or comparison.current_item_type is not None
    ):
        raise ComparisonValidationError("only a non-identical comparison carries a first-change position")
    if (
        comparison.relation in divergent_relations
        and comparison.first_changed_index is not None
        and comparison.matched_prior_item_count is not None
        and comparison.first_changed_index != comparison.matched_prior_item_count
    ):
        raise ComparisonValidationError("first-change index must equal the matched count")
    if comparison.relation is not None and comparison.append_only is not None:
        expected_append_only = comparison.relation in {
            ComparisonRelation.IDENTICAL,
            ComparisonRelation.APPENDED,
        }
        if comparison.append_only is not expected_append_only:
            raise ComparisonValidationError("append_only must describe ordered input reuse")
    if comparison.relation is ComparisonRelation.APPENDED and (
        comparison.prior_item_type is not InputItemType.END_OF_INPUT
        or comparison.current_item_type is InputItemType.END_OF_INPUT
    ):
        raise ComparisonValidationError("appended comparison requires a prior end_of_input sentinel")
    if comparison.relation is ComparisonRelation.TRUNCATED and (
        comparison.current_item_type is not InputItemType.END_OF_INPUT
        or comparison.prior_item_type is InputItemType.END_OF_INPUT
    ):
        raise ComparisonValidationError("truncated comparison requires a current end_of_input sentinel")
    if comparison.relation is ComparisonRelation.CHANGED and InputItemType.END_OF_INPUT in {
        comparison.prior_item_type,
        comparison.current_item_type,
    }:
        raise ComparisonValidationError("changed comparison cannot use end_of_input")
