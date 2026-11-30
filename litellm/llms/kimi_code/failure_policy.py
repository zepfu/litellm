"""Kind-preserving failure policy for exact ``kimi_code`` candidates.

Classification stays in ``failure_classification``. This module only maps an
already-safe metadata mapping onto retry, terminal HTTP status, error code,
and cooldown. It does not switch providers.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

_TELEMETRY_FIELDS = (
    "kind",
    "scope",
    "upstream_id",
    "metadata_gate",
    "status_code",
    "trace_id",
    "reset_reason",
)

# kind -> (retryable, http_status, error_code, cooldown_seconds)
# cooldown_scope is always the classifier scope, never a collapsed alias.
_POLICY_ROWS: dict[str, tuple[bool, int, str, float]] = {
    "refresh_required_auth": (False, 401, "kimi_code_auth_refresh_required", 0.0),
    "quota": (False, 429, "kimi_code_quota_exhausted", 300.0),
    "provider_capacity": (True, 503, "kimi_code_provider_capacity", 30.0),
    "transient": (True, 503, "kimi_code_transient", 5.0),
    "unsupported_model": (False, 404, "kimi_code_unsupported_model", 0.0),
    "unsupported_effort": (False, 400, "kimi_code_unsupported_effort", 0.0),
    "unsupported_capability": (False, 400, "kimi_code_unsupported_capability", 0.0),
    "malformed": (False, 400, "kimi_code_malformed", 0.0),
    "unknown": (False, 502, "kimi_code_unknown", 0.0),
}

_KIND_SCOPES: dict[str, frozenset[str]] = {
    "refresh_required_auth": frozenset({"managed_account"}),
    "quota": frozenset({"managed_account"}),
    "provider_capacity": frozenset({"managed_account"}),
    "transient": frozenset({"candidate"}),
    "unsupported_model": frozenset({"candidate"}),
    "unsupported_effort": frozenset({"candidate"}),
    "unsupported_capability": frozenset({"candidate"}),
    "malformed": frozenset({"none", "telemetry"}),
    "unknown": frozenset({"none"}),
}


@dataclass(frozen=True)
class KimiCodeFailurePolicy:
    """Sanitized routing policy for one classified Kimi Code failure."""

    kind: str
    scope: str
    retryable: bool
    http_status: int
    error_code: str
    cooldown_scope: str
    cooldown_seconds: float
    telemetry: dict
    fallback_providers: tuple[str, ...] = ()
    cross_provider_fallback: bool = False


def policy_for_kimi_code_failure(
    metadata: Mapping,
) -> KimiCodeFailurePolicy | None:
    """Return the kind-preserving policy, or None when metadata is unusable.

    Callers must already have gated the candidate to provider ``kimi_code``.
    Missing or invalid metadata leaves existing behavior unchanged.
    """

    if not isinstance(metadata, Mapping):
        return None
    kind = metadata.get("kind")
    scope = metadata.get("scope")
    row = _POLICY_ROWS.get(kind) if isinstance(kind, str) else None
    if row is None or not isinstance(scope, str):
        return None
    if scope not in _KIND_SCOPES.get(kind, frozenset()):
        return None
    retryable, http_status, error_code, cooldown_seconds = row
    return KimiCodeFailurePolicy(
        kind=kind,
        scope=scope,
        retryable=retryable,
        http_status=http_status,
        error_code=error_code,
        cooldown_scope=scope,
        cooldown_seconds=cooldown_seconds,
        telemetry=_safe_telemetry(metadata),
        fallback_providers=(),
        cross_provider_fallback=False,
    )


def kimi_code_terminal_http_detail(
    exc: BaseException,
    candidate: object,
) -> tuple[int, dict[str, Any]] | None:
    """Return a sanitized terminal status and detail for one Kimi failure.

    None means the caller keeps its existing terminal path. The returned
    detail carries only the policy error code and kind, never a provider body.
    """

    if not isinstance(candidate, Mapping) or candidate.get("provider") != "kimi_code":
        return None
    metadata = getattr(exc, "kimi_code_probe_failure_metadata", None)
    policy = policy_for_kimi_code_failure(metadata) if isinstance(metadata, Mapping) else None
    if policy is None:
        return None
    return (
        policy.http_status,
        {
            "error": {
                "message": policy.error_code,
                "type": policy.kind,
                "code": policy.error_code,
            }
        },
    )


def apply_kimi_code_failure_policy(exc: BaseException, candidate: object) -> bool:
    """Set terminal status and a sanitized error code on a Kimi failure.

    Returns False unless ``candidate`` is an exact ``kimi_code`` route and the
    exception already carries safe probe metadata. The provider body is not
    copied. Non-Kimi exceptions are left untouched.
    """

    terminal = kimi_code_terminal_http_detail(exc, candidate)
    if terminal is None:
        return False
    http_status, detail = terminal
    exc.status_code = http_status  # type: ignore[attr-defined]
    exc.detail = detail  # type: ignore[attr-defined]
    return True


def _safe_telemetry(metadata: Mapping) -> dict:
    """Copy only the classifier allowlist. Raw bodies and secrets stay out."""

    status_code = metadata.get("status_code")
    trace_id = metadata.get("trace_id")
    upstream_id = metadata.get("upstream_id")
    metadata_gate = metadata.get("metadata_gate")
    reset_reason = metadata.get("reset_reason")
    return {
        "kind": metadata.get("kind"),
        "scope": metadata.get("scope"),
        "upstream_id": upstream_id if isinstance(upstream_id, str) else None,
        "metadata_gate": metadata_gate if isinstance(metadata_gate, str) else None,
        "status_code": (
            status_code
            if isinstance(status_code, int) and not isinstance(status_code, bool)
            else None
        ),
        "trace_id": trace_id if isinstance(trace_id, str) else None,
        "reset_reason": reset_reason if isinstance(reset_reason, str) else None,
    }
