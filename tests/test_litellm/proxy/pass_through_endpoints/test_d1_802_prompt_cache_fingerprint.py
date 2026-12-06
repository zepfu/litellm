"""D1-802 pure fingerprint/comparison contract: keyed, bounded, non-persisting."""

from __future__ import annotations

import ast
import base64
import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest

from litellm.proxy.pass_through_endpoints.aawm_codex_prompt_cache import (
    MAX_INPUT_ITEMS,
    PROMPT_CACHE_METADATA_KEY,
    ComparisonAvailability,
    ComparisonRelation,
    ComparisonUnavailableReason,
    ComparisonValidationError,
    ConfigResolutionState,
    FingerprintDomain,
    InputItemType,
    PromptCacheKeyConfig,
    SessionScope,
    SnapshotBuildError,
    TicketError,
    build_comparison,
    build_snapshot,
    classify_input_item_type,
    cold_comparison,
    comparison_from_safe_dict,
    decode_snapshot,
    encode_snapshot,
    issue_promotion_ticket,
    load_prompt_cache_config,
    parse_managed_key_b64,
    parse_promotion_ticket,
)
from litellm.proxy.pass_through_endpoints.aawm_codex_prompt_cache.coordinator import (
    build_redis_key_prefix,
)
from litellm.proxy.pass_through_endpoints.aawm_codex_prompt_cache.tickets import (
    PromotionTicketBinding,
)

_KEY = bytes(range(32))
_KEY_B64 = "AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8="
_SCOPE = SessionScope(
    environment="alpha",
    tenant="tenant-a",
    principal="principal-1",
    session_id="session-1",
)
_CONFIG = PromptCacheKeyConfig(
    key=_KEY,
    key_id="d1-test-key",
    environment="alpha",
    namespace="d1-802",
)


def _body(items: list[Any], **settings: Any) -> dict[str, Any]:
    body: dict[str, Any] = {"model": "gpt-6.2-sol", "input": items}
    body.update(settings)
    return body


def _build(body: dict[str, Any], *, scope: SessionScope = _SCOPE, at: float = 1_800_000_000.0):
    result = build_snapshot(body, scope=scope, key_config=_CONFIG, captured_at_epoch=at)
    assert result.snapshot is not None, result.unavailable_reason
    return result.snapshot


def _setting(snapshot, domain: FingerprintDomain) -> bytes:
    return snapshot.settings_map[domain]


def test_append_only_reuse_is_deterministic_and_scope_bound() -> None:
    prior_body = _body([{"type": "message", "role": "user", "content": "summarize the plan"}])
    current_body = _body(
        [
            {"type": "message", "role": "user", "content": "summarize the plan"},
            {"type": "message", "role": "user", "content": "now the risks"},
        ]
    )

    prior = _build(prior_body)
    rebuilt_prior = _build(prior_body)
    current = _build(current_body)
    comparison = build_comparison(prior, current)

    assert prior.item_fingerprints == rebuilt_prior.item_fingerprints
    assert prior.settings == rebuilt_prior.settings
    assert comparison.availability is ComparisonAvailability.AVAILABLE
    assert comparison.relation is ComparisonRelation.APPENDED
    assert comparison.append_only is True
    assert comparison.matched_prior_item_count == 1
    assert comparison.first_changed_index == 1
    assert comparison.prior_item_type is InputItemType.END_OF_INPUT
    assert comparison.current_item_type is InputItemType.MESSAGE
    # Appending items changes the whole prepared body but no cache-affecting
    # setting; the operator still sees the prepared_body domain change.
    assert comparison.settings_changed == (FingerprintDomain.PREPARED_BODY,)
    assert build_comparison(prior, rebuilt_prior).settings_changed == ()
    # Scope binding: the same body under another session must not match.
    other_scope = dataclasses.replace(_SCOPE, session_id="session-2")
    assert _build(prior_body, scope=other_scope).item_fingerprints != (prior.item_fingerprints)


def test_early_item_change_reports_zero_based_index_and_closed_types() -> None:
    prior = _build(
        _body(
            [
                {"type": "message", "role": "system", "content": "stable"},
                {"type": "message", "role": "user", "content": "v1"},
                {"type": "function_call", "name": "f", "arguments": "{}"},
            ]
        )
    )
    current = _build(
        _body(
            [
                {"type": "message", "role": "system", "content": "stable"},
                {"type": "message", "role": "user", "content": "v2"},
                {"type": "message", "role": "user", "content": "extra"},
            ]
        )
    )

    comparison = build_comparison(prior, current)

    assert comparison.relation is ComparisonRelation.CHANGED
    assert comparison.append_only is False
    assert comparison.matched_prior_item_count == 1
    assert comparison.first_changed_index == 1
    assert comparison.prior_item_type is InputItemType.MESSAGE
    assert comparison.current_item_type is InputItemType.MESSAGE
    assert comparison_from_safe_dict(comparison.to_safe_dict()) == comparison


def test_truncated_relation_reports_end_of_input_change_position() -> None:
    prior = _build(
        _body(
            [
                {"type": "message", "role": "user", "content": "a"},
                {"type": "message", "role": "user", "content": "b"},
            ]
        )
    )
    current = _build(_body([{"type": "message", "role": "user", "content": "a"}]))

    comparison = build_comparison(prior, current)

    assert comparison.relation is ComparisonRelation.TRUNCATED
    assert comparison.append_only is False
    assert comparison.matched_prior_item_count == 1
    assert comparison.first_changed_index == 1
    assert comparison.prior_item_type is InputItemType.MESSAGE
    assert comparison.current_item_type is InputItemType.END_OF_INPUT


def test_tool_definition_and_settings_changes_are_separate_domains() -> None:
    prior = _build(
        _body(
            [{"type": "message", "role": "user", "content": "hi"}],
            tools=[
                {
                    "type": "function",
                    "name": "lookup",
                    "parameters": {"type": "object", "properties": {}},
                }
            ],
            reasoning={"effort": "medium"},
            store=False,
        )
    )
    tool_changed = _build(
        _body(
            [{"type": "message", "role": "user", "content": "hi"}],
            tools=[
                {
                    "type": "function",
                    "name": "lookup",
                    "parameters": {
                        "type": "object",
                        "properties": {"q": {"type": "string"}},
                    },
                }
            ],
            reasoning={"effort": "medium"},
            store=False,
        )
    )
    settings_changed = _build(
        _body(
            [{"type": "message", "role": "user", "content": "hi"}],
            tools=[
                {
                    "type": "function",
                    "name": "lookup",
                    "parameters": {"type": "object", "properties": {}},
                }
            ],
            reasoning={"effort": "high"},
            store=False,
        )
    )

    tool_comparison = build_comparison(prior, tool_changed)
    settings_comparison = build_comparison(prior, settings_changed)

    assert tool_comparison.relation is ComparisonRelation.IDENTICAL
    assert tool_comparison.append_only is True
    assert tool_comparison.settings_changed == (
        FingerprintDomain.TOOLS,
        FingerprintDomain.PREPARED_BODY,
    )
    assert _setting(prior, FingerprintDomain.TOOLS) != _setting(tool_changed, FingerprintDomain.TOOLS)
    assert _setting(prior, FingerprintDomain.MODEL) == _setting(tool_changed, FingerprintDomain.MODEL)
    assert settings_comparison.settings_changed == (
        FingerprintDomain.REASONING_EFFORT,
        FingerprintDomain.PREPARED_BODY,
    )
    assert settings_comparison.append_only is True


def test_non_effort_reasoning_settings_are_retained_in_residual_domain() -> None:
    prior = _build(_body([], reasoning={"effort": "medium", "summary": "auto"}))
    current = _build(_body([], reasoning={"effort": "medium", "summary": "detailed"}))

    comparison = build_comparison(prior, current)

    assert comparison.append_only is True
    assert comparison.settings_changed == (
        FingerprintDomain.RESIDUAL_ENVELOPE,
        FingerprintDomain.PREPARED_BODY,
    )
    assert _setting(prior, FingerprintDomain.REASONING_EFFORT) == _setting(current, FingerprintDomain.REASONING_EFFORT)


def test_prepared_body_fingerprint_uses_exact_serialized_bytes() -> None:
    body = _body([])
    compact = json.dumps(body, separators=(",", ":")).encode("utf-8")
    spaced = json.dumps(body, separators=(", ", ": ")).encode("utf-8")
    first_result = build_snapshot(
        body,
        scope=_SCOPE,
        key_config=_CONFIG,
        captured_at_epoch=1_800_000_000.0,
        prepared_body_bytes=compact,
    )
    second_result = build_snapshot(
        body,
        scope=_SCOPE,
        key_config=_CONFIG,
        captured_at_epoch=1_800_000_000.0,
        prepared_body_bytes=spaced,
    )
    assert first_result.snapshot is not None
    assert second_result.snapshot is not None

    comparison = build_comparison(first_result.snapshot, second_result.snapshot)

    assert comparison.settings_changed == (FingerprintDomain.PREPARED_BODY,)
    assert comparison.append_only is True


def test_missing_versus_null_and_empty_are_distinct_fingerprints() -> None:
    missing = _build(_body([]))
    null = _build(_body([], service_tier=None))
    empty_text = _build(_body([], service_tier=""))
    empty_list = _build(_body([], tools=[]))

    service = FingerprintDomain.SERVICE_TIER
    assert _setting(missing, service) != _setting(null, service)
    assert _setting(missing, service) != _setting(empty_text, service)
    assert _setting(null, service) != _setting(empty_text, service)
    assert _setting(missing, FingerprintDomain.TOOLS) != _setting(empty_list, FingerprintDomain.TOOLS)


def test_cold_states_are_explicit_and_carry_no_comparison_results() -> None:
    current = _build(_body([]))

    no_baseline = build_comparison(None, current)
    fenced = build_comparison(
        None,
        current,
        prior_unavailable_reason=ComparisonUnavailableReason.PREDECESSOR_FENCED,
    )
    ambiguous = build_comparison(
        None,
        current,
        prior_unavailable_reason=ComparisonUnavailableReason.OVERLAPPING_CANDIDATES,
    )
    unbuildable = build_comparison(prior=_build(_body([])), current=None)
    epoch_mismatch = build_comparison(
        dataclasses.replace(_build(_body([])), key_epoch="other-key"),
        current,
    )
    encoding_mismatch = build_comparison(
        dataclasses.replace(_build(_body([])), encoding_version=2),
        current,
    )
    scope_mismatch = build_comparison(
        _build(_body([]), scope=dataclasses.replace(_SCOPE, principal="other")),
        current,
    )

    assert no_baseline.availability is ComparisonAvailability.MISSING
    assert no_baseline.unavailable_reason is ComparisonUnavailableReason.NO_BASELINE
    assert fenced.unavailable_reason is ComparisonUnavailableReason.PREDECESSOR_FENCED
    assert ambiguous.availability is ComparisonAvailability.AMBIGUOUS
    assert unbuildable.availability is ComparisonAvailability.UNAVAILABLE
    assert epoch_mismatch.availability is ComparisonAvailability.INCOMPATIBLE
    assert epoch_mismatch.unavailable_reason is ComparisonUnavailableReason.KEY_EPOCH_MISMATCH
    assert encoding_mismatch.unavailable_reason is ComparisonUnavailableReason.ENCODING_MISMATCH
    assert scope_mismatch.availability is ComparisonAvailability.INCOMPATIBLE
    assert scope_mismatch.unavailable_reason is ComparisonUnavailableReason.SCOPE_MISMATCH
    for comparison in (
        no_baseline,
        fenced,
        ambiguous,
        unbuildable,
        epoch_mismatch,
        encoding_mismatch,
        scope_mismatch,
    ):
        assert comparison.matched_prior_item_count is None
        assert comparison.relation is None
        assert comparison.append_only is None
        assert comparison.settings_changed == ()
        assert comparison_from_safe_dict(comparison.to_safe_dict()) == comparison


def test_item_bound_and_malformed_input_yield_closed_unavailable() -> None:
    over_limit = _body([{"type": "message", "content": "x"}] * (MAX_INPUT_ITEMS + 1))
    assert (
        build_snapshot(over_limit, scope=_SCOPE, key_config=_CONFIG, captured_at_epoch=0.0).unavailable_reason
        is ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE
    )
    not_a_list = build_snapshot(
        {"model": "m", "input": "not-a-list"},
        scope=_SCOPE,
        key_config=_CONFIG,
        captured_at_epoch=0.0,
    )
    assert not_a_list.snapshot is None
    assert not_a_list.unavailable_reason is ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE
    # 4096 minimal items fit well under the 512 KiB bound and round-trip.
    at_limit = _body([{"type": "message", "content": "x"}] * MAX_INPUT_ITEMS)
    snapshot = _build(at_limit)
    assert len(snapshot.item_fingerprints) == MAX_INPUT_ITEMS
    assert decode_snapshot(encode_snapshot(snapshot)) == snapshot


def test_encoded_snapshot_excludes_plaintext_and_key_material() -> None:
    secret_markers = [
        "TOP-SECRET-PROMPT-DO-NOT-PERSIST",
        "sk-live-SECRET-TOOL-KEY",
        "Bearer SECRET-TOKEN-VALUE",
    ]
    body = _body(
        [
            {
                "type": "message",
                "role": "user",
                "content": secret_markers[0],
            },
            {
                "type": "function_call",
                "name": "tool",
                "arguments": json.dumps({"api_key": secret_markers[1]}),
            },
        ],
        metadata={"authorization": secret_markers[2]},
        user="user-with-SECRET-TOKEN-VALUE",
    )

    snapshot = _build(body)
    encoded = encode_snapshot(snapshot)
    report_text = json.dumps(
        {
            "items": [fp.hex() for fp in snapshot.item_fingerprints],
            "types": [t.value for t in snapshot.item_types],
            "settings": [(d.value, v.hex()) for d, v in snapshot.settings],
        }
    )

    assert len(encoded) <= 512 * 1024
    assert b"TOP-SECRET" not in encoded
    assert b"SECRET-TOKEN" not in encoded
    assert b"sk-live" not in encoded
    assert _KEY not in encoded
    for marker in secret_markers:
        assert marker not in report_text
    # dataclass repr must not leak key material either.
    assert _KEY_B64 not in repr(_CONFIG)
    assert "TOP-SECRET" not in repr(snapshot)
    assert secret_markers[1] not in repr(snapshot)


def test_snapshot_round_trip_and_tamper_rejection() -> None:
    snapshot = _build(
        _body(
            [
                {"type": "message", "role": "user", "content": "a"},
                {"type": "reasoning", "summary": []},
                {"type": "function_call_output", "output": "ok", "call_id": "c1"},
            ],
            reasoning={"effort": "low"},
        )
    )

    decoded = decode_snapshot(encode_snapshot(snapshot))

    assert decoded == snapshot
    assert [t.value for t in decoded.item_types] == [
        "message",
        "reasoning",
        "function_call_output",
    ]
    with pytest.raises(SnapshotBuildError) as mismatch:
        decode_snapshot(b"AWMPC2\x00trailing")
    assert mismatch.value.reason is ComparisonUnavailableReason.ENCODING_MISMATCH
    with pytest.raises(SnapshotBuildError) as truncated:
        decode_snapshot(encode_snapshot(snapshot)[:-3])
    assert truncated.value.reason is ComparisonUnavailableReason.SNAPSHOT_UNBUILDABLE


def test_config_is_disabled_by_default_and_key_parsing_is_strict() -> None:
    assert load_prompt_cache_config({}).state is ConfigResolutionState.DISABLED
    ready = load_prompt_cache_config(
        {
            "AAWM_CODEX_PROMPT_CACHE_ENABLED": "true",
            "AAWM_CODEX_PROMPT_CACHE_KEY_B64": _KEY_B64,
            "AAWM_CODEX_PROMPT_CACHE_KEY_ID": "key-1",
            "AAWM_CODEX_PROMPT_CACHE_ENVIRONMENT": "alpha",
            "AAWM_CODEX_PROMPT_CACHE_NAMESPACE": "d1",
        }
    )
    assert ready.state is ConfigResolutionState.READY
    assert ready.config is not None and ready.config.key == _KEY
    for bad_key in ("", "not-base64!!", _KEY_B64[:-3], _KEY_B64 + "AAAA"):
        resolution = load_prompt_cache_config(
            {
                "AAWM_CODEX_PROMPT_CACHE_ENABLED": "true",
                "AAWM_CODEX_PROMPT_CACHE_KEY_B64": bad_key,
                "AAWM_CODEX_PROMPT_CACHE_KEY_ID": "key-1",
                "AAWM_CODEX_PROMPT_CACHE_ENVIRONMENT": "alpha",
                "AAWM_CODEX_PROMPT_CACHE_NAMESPACE": "d1",
            }
        )
        assert resolution.state is ConfigResolutionState.KEY_UNAVAILABLE
        assert resolution.config is None
    assert parse_managed_key_b64(None) is None
    assert parse_managed_key_b64(_KEY_B64) == _KEY
    assert parse_managed_key_b64(_KEY_B64.rstrip("=")) == _KEY
    with pytest.raises(ValueError, match="exactly 32 bytes"):
        PromptCacheKeyConfig(
            key=b"too-short",
            key_id="key-1",
            environment="alpha",
            namespace="d1",
        )
    malformed_enable = load_prompt_cache_config({"AAWM_CODEX_PROMPT_CACHE_ENABLED": "yes-please"})
    assert malformed_enable.state is ConfigResolutionState.DISABLED


def test_promotion_ticket_is_opaque_tamper_evident_and_key_bound() -> None:
    binding = PromotionTicketBinding(litellm_call_id="call-1", ordinal=2, generation="gen-7", key_id="d1-test-key")
    other_key = PromptCacheKeyConfig(
        key=bytes(reversed(range(32))),
        key_id="d1-test-key",
        environment="alpha",
        namespace="d1-802",
    )

    ticket = issue_promotion_ticket(binding, key_config=_CONFIG)
    assert ticket.startswith("awmpt1.") and len(ticket) <= 512
    assert parse_promotion_ticket(ticket, key_config=_CONFIG) == binding
    assert issue_promotion_ticket(binding, key_config=_CONFIG) == ticket
    # Tamper the base64 payload (the plaintext call id only exists inside it).
    payload_text, _, sig_text = ticket[len("awmpt1.") :].partition(".")
    payload = base64.urlsafe_b64decode(payload_text + "=" * (-len(payload_text) % 4))
    forged_payload = base64.urlsafe_b64encode(payload.replace(b"call-1", b"call-9")).decode("ascii").rstrip("=")
    forged = "awmpt1." + forged_payload + "." + sig_text
    assert forged != ticket
    for tampered in (
        ticket[:-2] + ("AA" if not ticket.endswith("AA") else "BB"),
        forged,
    ):
        with pytest.raises(TicketError):
            parse_promotion_ticket(tampered, key_config=_CONFIG)
    with pytest.raises(TicketError):
        parse_promotion_ticket(ticket, key_config=other_key)
    with pytest.raises(TicketError):
        issue_promotion_ticket(dataclasses.replace(binding, key_id="other-key"), key_config=_CONFIG)
    decoded_payload = json.loads(base64.urlsafe_b64decode(ticket[len("awmpt1.") :].split(".")[0] + "==="))
    assert decoded_payload == {
        "v": 1,
        "call": "call-1",
        "ord": 2,
        "gen": "gen-7",
        "kid": "d1-test-key",
    }
    assert "session-1" not in ticket and "principal" not in ticket


def test_comparison_validator_rejects_inconsistent_or_leaky_objects() -> None:
    current = _build(_body([]))
    valid = build_comparison(_build(_body([])), current).to_safe_dict()
    assert comparison_from_safe_dict(valid) is not None
    leaked = {**valid, "fingerprint": "abc"}
    with pytest.raises(ComparisonValidationError):
        comparison_from_safe_dict(leaked)
    inconsistent = {
        **valid,
        "availability": "missing",
        "unavailable_reason": "no_baseline",
        "relation": "identical",
    }
    with pytest.raises(ComparisonValidationError):
        comparison_from_safe_dict(inconsistent)
    changed_without_index = {
        "availability": "available",
        "unavailable_reason": None,
        "matched_prior_item_count": 1,
        "relation": "changed",
        "append_only": False,
        "first_changed_index": None,
        "prior_item_type": None,
        "current_item_type": None,
        "settings_changed": [],
    }
    with pytest.raises(ComparisonValidationError):
        comparison_from_safe_dict(changed_without_index)


def test_redis_key_prefix_is_keyed_and_non_reversible() -> None:
    prefix = build_redis_key_prefix(_CONFIG, _SCOPE)
    other_scope_prefix = build_redis_key_prefix(_CONFIG, dataclasses.replace(_SCOPE, session_id="session-2"))
    assert prefix.startswith("aawm:codex-prompt-cache:d1-802:alpha:")
    assert prefix == build_redis_key_prefix(_CONFIG, _SCOPE)
    assert prefix != other_scope_prefix
    assert "session-1" not in prefix and "principal-1" not in prefix


@pytest.mark.parametrize("field", ["environment", "tenant", "principal", "session_id"])
@pytest.mark.parametrize("bad_value", ["", "bad\x00scope", "bad\nvalue"])
def test_session_scope_rejects_empty_and_control_character_fields(
    field: str,
    bad_value: str,
) -> None:
    values = dataclasses.asdict(_SCOPE)
    values[field] = bad_value
    with pytest.raises(ValueError):
        SessionScope(**values)


def test_comparison_performs_no_provider_or_network_access() -> None:
    prior = _build(_body([]))
    current = _build(_body([]))
    # The pure contract must not import any provider/HTTP/Redis client at all.
    package_dir = Path(__file__).parents[4] / "litellm" / "proxy" / "pass_through_endpoints" / "aawm_codex_prompt_cache"
    assert package_dir.is_dir()
    forbidden_imports: set[str] = set()
    source_paths = list(package_dir.glob("*.py"))
    assert source_paths
    for source_path in source_paths:
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                forbidden_imports.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                forbidden_imports.add(node.module.split(".")[0])
    comparison = build_comparison(prior, current)
    assert comparison.relation is ComparisonRelation.IDENTICAL
    assert forbidden_imports.isdisjoint({"httpx", "aiohttp", "redis", "openai", "anthropic", "asyncpg", "prisma"})


def test_classifier_and_cold_state_enums_are_closed() -> None:
    assert classify_input_item_type({"type": "message"}) is InputItemType.MESSAGE
    assert classify_input_item_type({"type": "totally-unknown"}) is InputItemType.OTHER
    assert classify_input_item_type("not-an-object") is InputItemType.MALFORMED
    cold = cold_comparison(
        ComparisonAvailability.UNAVAILABLE,
        ComparisonUnavailableReason.STORE_UNAVAILABLE,
    )
    assert cold.availability is ComparisonAvailability.UNAVAILABLE
    assert PROMPT_CACHE_METADATA_KEY == "codex_prompt_cache_v1"
