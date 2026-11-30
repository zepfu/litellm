"""MS-054: authenticated /models metadata gates Kimi eligibility."""

from __future__ import annotations

from litellm.llms.kimi_code.metadata_gate import (
    LKG_TTL_SECONDS,
    KimiMetadataGate,
)

_NOW = 1_700_000_000.0


def _k3_row(
    *,
    supports_reasoning: bool = True,
    context_length: int = 1000,
    max_output_tokens: int = 100,
) -> dict:
    return {
        "id": "k3",
        "context_length": context_length,
        "max_output_tokens": max_output_tokens,
        "supports_reasoning": supports_reasoning,
        "think_efforts": {
            "support": True,
            "valid_efforts": ["low", "high", "max"],
            "default_effort": "high",
        },
    }


def _payload(*rows: dict) -> dict:
    return {"data": list(rows)}


def _gate() -> KimiMetadataGate:
    return KimiMetadataGate(allowlist=frozenset({"k3"}))


def test_present_metadata_makes_allowlisted_k3_eligible() -> None:
    gate = _gate()
    allowlist = gate.allowlist

    gate.observe(_payload(_k3_row()), now=_NOW)
    decision = gate.decide(
        "k3",
        now=_NOW,
        effort="high",
        required_capabilities=("supports_reasoning",),
        context_tokens=1000,
        output_tokens=100,
    )

    assert decision.eligible is True
    assert decision.reason == "present"
    assert decision.model_id == "k3"
    assert decision.effort_ok is True
    assert decision.capability_ok is True
    assert decision.context_ok is True
    assert decision.output_limit_ok is True
    assert gate.allowlist is allowlist


def test_absent_empty_data_list_is_not_eligible() -> None:
    gate = _gate()

    gate.observe({"data": []}, now=_NOW)
    decision = gate.decide("k3", now=_NOW, effort="high")

    assert decision.eligible is False
    assert decision.reason == "absent"
    assert decision.model_id == "k3"


def test_capability_changed_when_reasoning_flips_off() -> None:
    gate = _gate()

    gate.observe(_payload(_k3_row(supports_reasoning=True)), now=_NOW)
    first = gate.decide(
        "k3",
        now=_NOW,
        required_capabilities=("supports_reasoning",),
    )
    gate.observe(_payload(_k3_row(supports_reasoning=False)), now=_NOW + 1)
    second = gate.decide(
        "k3",
        now=_NOW + 1,
        required_capabilities=("supports_reasoning",),
    )

    assert first.eligible is True
    assert first.reason == "present"
    assert second.eligible is False
    assert second.reason == "capability_changed"
    assert second.capability_ok is False


def test_malformed_payload_within_ttl_keeps_lkg_and_allowlist() -> None:
    gate = _gate()
    allowlist = gate.allowlist

    gate.observe(_payload(_k3_row()), now=_NOW)
    gate.observe("not-json-object", now=_NOW + 10)
    decision = gate.decide(
        "k3",
        now=_NOW + 10,
        effort="low",
        required_capabilities=("supports_reasoning",),
        context_tokens=10,
        output_tokens=10,
    )

    assert decision.eligible is True
    assert decision.reason == "within_lkg"
    assert gate.allowlist is allowlist
    assert gate.allowlist == frozenset({"k3"})


def test_stale_observation_is_not_eligible() -> None:
    gate = _gate()

    gate.observe(_payload(_k3_row()), now=_NOW)
    decision = gate.decide("k3", now=_NOW + LKG_TTL_SECONDS + 1, effort="high")

    assert decision.eligible is False
    assert decision.reason == "stale"


def test_unknown_model_advertised_by_payload_stays_out_of_allowlist() -> None:
    gate = _gate()
    allowlist = gate.allowlist

    gate.observe(
        _payload(_k3_row(), {"id": "gpt-x", "context_length": 1000, "supports_reasoning": True}),
        now=_NOW,
    )
    decision = gate.decide("gpt-x", now=_NOW, required_capabilities=("supports_reasoning",))

    assert decision.eligible is False
    assert decision.reason == "unknown_model"
    assert decision.model_id == "gpt-x"
    assert "gpt-x" not in gate.allowlist
    assert gate.allowlist is allowlist


def test_context_or_output_over_limit_is_not_eligible() -> None:
    gate = _gate()
    gate.observe(_payload(_k3_row(context_length=1000, max_output_tokens=100)), now=_NOW)

    over_context = gate.decide("k3", now=_NOW, context_tokens=1001)
    over_output = gate.decide("k3", now=_NOW, output_tokens=101)

    assert over_context.eligible is False
    assert over_context.reason == "present"
    assert over_context.context_ok is False
    assert over_output.eligible is False
    assert over_output.reason == "present"
    assert over_output.output_limit_ok is False
