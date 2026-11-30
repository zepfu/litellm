"""Request-path entry points for Kimi metadata, quota, parallel, and retry gates.

Selection and the candidate loop call these functions. Tests enter the same
functions. Deleting a call site in selection or the candidate loop leaves the
gate unused on that path; deleting the call inside one of these functions
fails the tests that drive the function.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Optional

from litellm.llms.kimi_code.failure_policy import (
    KimiCodeFailurePolicy,
    policy_for_kimi_code_failure,
)
from litellm.llms.kimi_code.metadata_gate import EligibilityDecision, KimiMetadataGate
from litellm.llms.kimi_code.quota_identity import (
    KimiQuotaIdentity,
    KimiQuotaTable,
    cooldown_identity,
    cooldown_key,
    identity_key,
)

_SUPPRESSED_QUOTA_STATUSES = frozenset({"suppressed", "global_dimension"})


def kimi_retry_disposition(
    candidate: object,
    metadata: object,
) -> Optional[KimiCodeFailurePolicy]:
    """Return the kind-preserving policy when this failure must not be retried.

    A retryable kind (provider capacity, transient) returns None so the shared
    loop keeps its existing retry. A non-retryable kind returns the policy so
    the loop raises a terminal HTTP error instead of storing the exception as
    retryable. Other providers and unusable metadata return None.
    """

    if not isinstance(candidate, Mapping) or candidate.get("provider") != "kimi_code":
        return None
    if not isinstance(metadata, Mapping):
        return None
    policy = policy_for_kimi_code_failure(metadata)
    if policy is None or policy.retryable:
        return None
    return policy


def kimi_metadata_skip_reason(
    candidate: object,
    gate: Optional[KimiMetadataGate],
    *,
    now: float,
    model_id: object = None,
    effort: Optional[str] = None,
    required_capabilities: tuple[str, ...] = (),
    context_tokens: Optional[int] = None,
    output_tokens: Optional[int] = None,
) -> Optional[str]:
    """Ask the metadata gate whether this Kimi candidate may be selected.

    A missing gate leaves selection unchanged. An ineligible decision becomes
    ``metadata_<reason>`` so the selector sets skip_reason. The allowlist is
    not mutated.
    """

    if gate is None or not _is_kimi_candidate(candidate):
        return None
    requested = model_id if model_id is not None else _candidate_model(candidate)
    decision: EligibilityDecision = gate.decide(
        requested,
        now=now,
        effort=effort,
        required_capabilities=required_capabilities,
        context_tokens=context_tokens,
        output_tokens=output_tokens,
    )
    if decision.eligible:
        return None
    return f"metadata_{decision.reason}"


def kimi_quota_skip(
    candidate: object,
    table: Optional[KimiQuotaTable],
    *,
    now: float,
    account_hash: object = None,
    model: object = None,
    dimension: str = "model",
    stale_after: float = 300.0,
) -> tuple[Optional[str], Optional[str]]:
    """Suppress one Kimi candidate from the hydrated quota table.

    Returns ``(skip_reason, cooldown_key)``. ``suppressed`` and plan
    ``global_dimension`` skip the candidate. ``other_account``,
    ``other_model``, stale, disabled polling, and a fresh row do not.
    The cooldown key is the canonical identity key so response cooldown
    and proactive suppression name the same subject. A missing table or a
    non-Kimi candidate returns ``(None, None)``.
    """

    if table is None or not _is_kimi_candidate(candidate):
        return None, None
    resolved_hash = account_hash if isinstance(account_hash, str) else _candidate_account_hash(candidate)
    resolved_model = model if isinstance(model, str) else _candidate_model(candidate)
    if not isinstance(resolved_hash, str) or not resolved_hash.strip():
        return None, None
    if not isinstance(resolved_model, str) or not resolved_model.strip():
        return None, None
    status = table.suppress(
        resolved_model,
        resolved_hash,
        dimension,
        now=now,
        stale_after=stale_after,
    )
    identity = cooldown_identity(
        {
            "model": resolved_model,
            "account_hash": resolved_hash,
            "dimension": dimension,
        }
    )
    published = cooldown_key(identity)
    if published != identity_key(identity):
        raise RuntimeError("kimi quota cooldown key diverged from identity key")
    if status not in _SUPPRESSED_QUOTA_STATUSES:
        return None, published
    return f"quota_{status}", published


def publish_kimi_response_cooldown_key(
    metadata_or_identity: KimiQuotaIdentity | Mapping[str, object],
) -> str:
    """Cooldown publication key for one response. Same string as suppression."""

    identity = cooldown_identity(metadata_or_identity)
    published = cooldown_key(identity)
    if published != identity_key(identity):
        raise RuntimeError("kimi response cooldown key diverged from identity key")
    return published


async def run_kimi_parallel_attempt(
    candidate: Mapping[str, Any],
    transport: Callable[..., Awaitable[Any]],
    *,
    gate: Optional[object],
    candidate_body: Any = None,
    now: Optional[float] = None,
) -> Any:
    """Acquire, call the provider, then release on the real terminal event.

    The candidate loop calls this around ``perform_candidate_request_fn``.
    Denial raises before transport. A normal response releases on completion.
    A streaming body holds the lease until the iterator ends. A raised
    transport releases before the error leaves this function.
    """

    async def _call() -> Any:
        return await transport(candidate=candidate, candidate_body=candidate_body)

    if gate is None:
        return await _call()
    observed_at = time.time() if now is None else now
    admission = gate.try_acquire(
        now=observed_at,
        model=str(candidate.get("model") or "k3"),
    )
    if not admission.allowed:
        raise KimiParallelLimitError(admission)
    gate.mark_transport(admission)
    try:
        response = await _call()
    except BaseException:
        release_kimi_parallel_lease(gate, admission, "failure")
        raise
    return settle_kimi_parallel_response(gate, admission, response)


async def kimi_parallel_transport(  # noqa: PLR0913
    candidate: object,
    transport: Callable[..., Awaitable[Any]],
    *,
    now: float,
    gate: Optional[object] = None,
    model: Optional[str] = None,
    **transport_kwargs: Any,
) -> Any:
    """Acquire a shared concurrency lease, then call the provider transport.

    ``transport`` is the candidate loop's ``perform_candidate_request_fn``.
    A denied lease never calls it. The lease stays held when this function
    returns a response; the caller releases on a real terminal event.
    Constructing a streaming response is not a release.
    """

    from litellm.llms.kimi_code.parallel_admission import lease_release_point

    if not _is_kimi_candidate(candidate) or gate is None:
        return await transport(**transport_kwargs)
    requested_model = model if isinstance(model, str) and model else _candidate_model(candidate)
    admission = gate.try_acquire(now=now, model=requested_model or "k3")
    if not admission.allowed:
        raise KimiParallelLimitError(admission)
    try:
        gate.mark_transport(admission)
        response = await transport(**transport_kwargs)
    except BaseException:
        if lease_release_point("failure") == "release":
            gate.release(admission)
        raise
    try:
        setattr(response, "_kimi_parallel_admission", admission)
    except Exception:
        pass
    return response


class KimiParallelLimitError(Exception):
    """Raised before provider contact when the account concurrency lease is full."""

    def __init__(self, admission: object) -> None:
        super().__init__("kimi parallel_limit blocked provider contact")
        self.admission = admission
        self.provider_contact = False
        self.attempted_provider_call = False


def release_kimi_parallel_lease(
    gate: Optional[object],
    admission: Optional[object],
    event: str,
) -> str:
    """Apply the shared release rule for one terminal or non-terminal event."""

    from litellm.llms.kimi_code.parallel_admission import lease_release_point

    action = lease_release_point(event)
    if action == "release" and gate is not None:
        gate.release(admission)
    return action


def settle_kimi_parallel_response(gate: Optional[object], admission: Optional[object], response: Any) -> Any:
    """Release a finished non-stream response and hold a stream until it ends.

    A successful non-stream body has already completed, so the concurrency
    lease drops before the caller returns it. A streaming response keeps the
    lease until the body iterator finishes, fails, or is closed. Building the
    streaming response itself is not a release.
    """

    if gate is None or admission is None:
        return response
    iterator = getattr(response, "body_iterator", None)
    if iterator is None or not hasattr(iterator, "__aiter__"):
        release_kimi_parallel_lease(gate, admission, "completion")
        return response
    response.body_iterator = _kimi_parallel_stream(gate, admission, iterator)
    return response


async def _kimi_parallel_stream(gate: object, admission: object, iterator: Any) -> Any:
    """Yield one stream and release the lease at its terminal event."""

    event = "stream_terminal"
    try:
        async for chunk in iterator:
            yield chunk
    except (asyncio.CancelledError, GeneratorExit):
        event = "cancellation"
        raise
    except Exception as exc:
        event = "disconnect" if _is_client_disconnect(exc) else "failure"
        raise
    finally:
        release_kimi_parallel_lease(gate, admission, event)


def _is_client_disconnect(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    return "disconnect" in name or "cancelled" in name


def _is_kimi_candidate(candidate: object) -> bool:
    return isinstance(candidate, Mapping) and candidate.get("provider") == "kimi_code"


def _candidate_model(candidate: object) -> Optional[str]:
    if not isinstance(candidate, Mapping):
        return None
    model = candidate.get("model")
    if not isinstance(model, str):
        return None
    text = model.strip()
    return text or None


def _candidate_account_hash(candidate: object) -> Optional[str]:
    if not isinstance(candidate, Mapping):
        return None
    for key in ("account_hash", "kimi_account_hash"):
        value = candidate.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None
