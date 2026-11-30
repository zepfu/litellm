"""Eligibility gate over authenticated Kimi Code `/models` metadata.

The caller must pass only a payload fetched with the MS-052 attempt
snapshot ``Authorization``. This module does not read credentials, does
not build headers, and does not perform HTTP.

The allowlist is a caller-supplied set of static alias model ids.
``observe`` never mutates that object. A provider payload may mention
other ids; those ids are stored for inspection but never become
eligible and are never inserted into the allowlist.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from litellm.llms.kimi_code.model_metadata import (
    KimiCodeModelMetadata,
    parse_kimi_code_models_payload,
    supports_explicit_capabilities,
    supports_k3_think_effort,
)

LKG_TTL_SECONDS = 300

_REASON_PRESENT = "present"
_REASON_ABSENT = "absent"
_REASON_CAPABILITY_CHANGED = "capability_changed"
_REASON_MALFORMED = "malformed"
_REASON_WITHIN_LKG = "within_lkg"
_REASON_STALE = "stale"
_REASON_UNKNOWN_MODEL = "unknown_model"


@dataclass(frozen=True)
class MetadataObservation:
    """One parse of an authenticated `/models` payload."""

    observed_at: float
    by_model: Mapping[str, KimiCodeModelMetadata]
    malformed: bool


@dataclass(frozen=True)
class EligibilityDecision:
    """Whether one alias model may be used under the current observation."""

    eligible: bool
    reason: str
    model_id: str | None
    effort_ok: bool
    capability_ok: bool
    context_ok: bool
    output_limit_ok: bool


class KimiMetadataGate:
    """Bound K3 model, effort, capability, context, and output eligibility.

    ``allowlist`` is static. ``observe`` keeps the same object the caller
    passed in.
    """

    def __init__(
        self,
        *,
        allowlist: frozenset[str],
        lkg_ttl: float = LKG_TTL_SECONDS,
    ) -> None:
        self.allowlist = allowlist
        self._lkg_ttl = lkg_ttl
        self._latest: MetadataObservation | None = None
        self._lkg: MetadataObservation | None = None
        self._prior: MetadataObservation | None = None

    def observe(self, payload: object, *, now: float) -> None:
        """Record one authenticated payload without touching the allowlist.

        A payload that is not a dict, or whose ``data`` is not a list, is
        malformed. Malformed observations do not replace last-known-good.
        A parsed dict, including an empty ``data`` list, becomes current.
        """

        allowlist_identity = id(self.allowlist)
        if not isinstance(payload, Mapping) or not isinstance(payload.get("data"), list):
            self._latest = MetadataObservation(
                observed_at=now,
                by_model=MappingProxyType({}),
                malformed=True,
            )
        else:
            parsed = parse_kimi_code_models_payload(payload)
            observation = MetadataObservation(
                observed_at=now,
                by_model=MappingProxyType(dict(parsed)),
                malformed=False,
            )
            if self._lkg is not None:
                self._prior = self._lkg
            self._latest = observation
            self._lkg = observation
        if id(self.allowlist) != allowlist_identity:
            raise RuntimeError("allowlist object identity changed during observe")

    def decide(
        self,
        model_id: object,
        *,
        now: float,
        effort: str | None = None,
        required_capabilities: Iterable[str] = (),
        context_tokens: int | None = None,
        output_tokens: int | None = None,
    ) -> EligibilityDecision:
        """Return eligibility for one model id against the static allowlist."""

        requested = model_id if isinstance(model_id, str) else None
        if not isinstance(model_id, str) or model_id not in self.allowlist:
            return _ineligible(_REASON_UNKNOWN_MODEL, requested)

        latest = self._latest
        lkg = self._lkg
        if latest is None and lkg is None:
            return _ineligible(_REASON_ABSENT, model_id)

        if latest is not None and latest.malformed:
            if lkg is not None and (now - lkg.observed_at) <= self._lkg_ttl:
                return self._evaluate(
                    model_id,
                    source=lkg,
                    previous=None,
                    reason=_REASON_WITHIN_LKG,
                    effort=effort,
                    required_capabilities=required_capabilities,
                    context_tokens=context_tokens,
                    output_tokens=output_tokens,
                )
            return _ineligible(_REASON_MALFORMED, model_id)

        source = latest if latest is not None and not latest.malformed else lkg
        if source is None or (now - source.observed_at) > self._lkg_ttl:
            return _ineligible(_REASON_STALE, model_id)

        if source.by_model.get(model_id) is None:
            return _ineligible(_REASON_ABSENT, model_id)

        previous = self._prior if self._prior is not source else None
        return self._evaluate(
            model_id,
            source=source,
            previous=previous,
            reason=_REASON_PRESENT,
            effort=effort,
            required_capabilities=required_capabilities,
            context_tokens=context_tokens,
            output_tokens=output_tokens,
        )

    def _evaluate(
        self,
        model_id: str,
        *,
        source: MetadataObservation,
        previous: MetadataObservation | None,
        reason: str,
        effort: str | None,
        required_capabilities: Iterable[str],
        context_tokens: int | None,
        output_tokens: int | None,
    ) -> EligibilityDecision:
        metadata = source.by_model.get(model_id)
        if metadata is None:
            return _ineligible(_REASON_ABSENT, model_id)

        capabilities = tuple(required_capabilities)
        effort_ok = effort is None or supports_k3_think_effort(metadata, effort)
        capability_ok = supports_explicit_capabilities(metadata, capabilities)
        context_ok = context_tokens is None or (
            metadata.context_length is not None and context_tokens <= metadata.context_length
        )
        output_limit_ok = output_tokens is None or (
            metadata.max_output_tokens is not None and output_tokens <= metadata.max_output_tokens
        )
        eligible = effort_ok and capability_ok and context_ok and output_limit_ok

        if (
            reason == _REASON_PRESENT
            and not capability_ok
            and _capability_flipped_off(previous, model_id, capabilities)
        ):
            reason = _REASON_CAPABILITY_CHANGED

        return EligibilityDecision(
            eligible=eligible,
            reason=reason,
            model_id=model_id,
            effort_ok=effort_ok,
            capability_ok=capability_ok,
            context_ok=context_ok,
            output_limit_ok=output_limit_ok,
        )


def _capability_flipped_off(
    previous: MetadataObservation | None,
    model_id: str,
    required_capabilities: tuple[str, ...],
) -> bool:
    """True when every required capability was explicitly true before."""

    if previous is None or not required_capabilities:
        return False
    prior = previous.by_model.get(model_id)
    if prior is None:
        return False
    return supports_explicit_capabilities(prior, required_capabilities)


def _ineligible(reason: str, model_id: str | None) -> EligibilityDecision:
    return EligibilityDecision(
        eligible=False,
        reason=reason,
        model_id=model_id,
        effort_ok=False,
        capability_ok=False,
        context_ok=False,
        output_limit_ok=False,
    )
