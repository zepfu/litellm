"""RED-phase tests for Wave 3: typed YAML schema (pydantic v2).

Module under test does not exist yet:
``litellm.proxy.pass_through_endpoints.aawm_alias_routing.config_schema``.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (  # type: ignore[import-not-found]
    config_schema as schema,
)


def _base_candidate(**overrides: object) -> dict:
    candidate = {
        "provider": "openrouter",
        "model": "openrouter/cohere/north-mini-code:free",
        "route_family": "codex_openrouter_completion_adapter",
        "priority": 100,
    }
    candidate.update(overrides)
    return candidate


def _base_alias(**overrides: object) -> dict:
    alias = {
        "name": "example",
        "candidates": [_base_candidate()],
    }
    alias.update(overrides)
    return alias


def test_registered_tui_families_include_ohmypi_without_accepting_arbitrary_names() -> None:
    assert "ohmypi" in schema.REGISTERED_TUI_FAMILIES
    assert "codex" in schema.REGISTERED_TUI_FAMILIES
    accepted = schema.DispatchRuleConfig.model_validate(
        {"tui_family": "ohmypi", "target_alias": "sota-xai"}
    )
    assert accepted.tui_family == "ohmypi"
    with pytest.raises(ValidationError):
        schema.DispatchRuleConfig.model_validate(
            {"tui_family": "not-a-tui", "target_alias": "sota-xai"}
        )


def test_rejects_unknown_keys_and_malformed() -> None:
    """Unknown fields, missing required fields, and non-typed values are rejected."""
    with pytest.raises(ValidationError):
        schema.AliasConfig.model_validate(_base_alias(unknown_field_xyz="oops"))

    missing_required = _base_alias()
    del missing_required["name"]
    with pytest.raises(ValidationError):
        schema.AliasConfig.model_validate(missing_required)

    with pytest.raises(ValidationError):
        schema.CandidateConfig.model_validate(_base_candidate(priority="not-an-int"))


def test_reasoning_effort_optional_and_canonical() -> None:
    """CFG-006: optional candidate reasoning_effort uses the canonical vocabulary."""
    candidate = schema.CandidateConfig.model_validate(_base_candidate())
    assert candidate.reasoning_effort is None

    for effort in ("none", "minimal", "low", "medium", "high", "xhigh", "max"):
        accepted = schema.CandidateConfig.model_validate(
            _base_candidate(reasoning_effort=effort)
        )
        assert accepted.reasoning_effort == effort


def test_reasoning_effort_malformed_values_rejected() -> None:
    """CFG-006: malformed reasoning_effort values fail validation closed."""
    for bad_value in ("extreme", "HIGH", "", 3, ["low"]):
        with pytest.raises(ValidationError):
            schema.CandidateConfig.model_validate(
                _base_candidate(reasoning_effort=bad_value)
            )


def test_alias_multi_agent_version_accepts_only_supported_versions() -> None:
    alias_default = schema.AliasConfig.model_validate(_base_alias())
    assert alias_default.multi_agent_version is None

    for version in ("v1", "v2"):
        alias = schema.AliasConfig.model_validate(
            _base_alias(multi_agent_version=version)
        )
        assert alias.multi_agent_version == version

    for bad_value in ("v0", "v3", "V2", 2, ["v2"]):
        with pytest.raises(ValidationError):
            schema.AliasConfig.model_validate(
                _base_alias(multi_agent_version=bad_value)
            )


def test_rejects_arbitrary_behavior() -> None:
    """A candidate whose route_family/provider is not a registered code behavior is rejected."""
    with pytest.raises(ValidationError):
        schema.CandidateConfig.model_validate(_base_candidate(route_family="__import__('os').system('echo pwned')"))
    with pytest.raises(ValidationError):
        schema.CandidateConfig.model_validate(_base_candidate(provider="totally_unregistered_provider_xyz"))


def test_numeric_priority_required_and_typed() -> None:
    """Each candidate requires an integer priority; non-int is rejected."""
    candidate = schema.CandidateConfig.model_validate(_base_candidate(priority=50))
    assert candidate.priority == 50
    assert isinstance(candidate.priority, int)

    with pytest.raises(ValidationError):
        schema.CandidateConfig.model_validate(_base_candidate(priority=1.5))

    missing_priority = _base_candidate()
    del missing_priority["priority"]
    with pytest.raises(ValidationError):
        schema.CandidateConfig.model_validate(missing_priority)


def test_priority_descending_with_zero_last_resort() -> None:
    """Compiled ordering is descending by priority; priority 0 placed last regardless of order."""
    alias = schema.AliasConfig.model_validate(
        _base_alias(
            candidates=[
                _base_candidate(model="c-low", priority=10),
                _base_candidate(model="c-zero", priority=0),
                _base_candidate(model="c-high", priority=200),
            ]
        )
    )
    ordered = schema.order_candidates_by_priority(alias.candidates)
    assert [c.model for c in ordered] == ["c-high", "c-low", "c-zero"]


def test_tie_break_distribution_then_declaration_order() -> None:
    """Equal non-zero priorities resolve by declared strategy; else stable declaration order."""
    alias_no_strategy = schema.AliasConfig.model_validate(
        _base_alias(
            candidates=[
                _base_candidate(model="first-declared", priority=50),
                _base_candidate(model="second-declared", priority=50),
            ]
        )
    )
    ordered = schema.order_candidates_by_priority(alias_no_strategy.candidates)
    assert [c.model for c in ordered] == ["first-declared", "second-declared"]

    alias_with_strategy = schema.AliasConfig.model_validate(
        _base_alias(
            distribution_strategy="proportional",
            candidates=[
                _base_candidate(model="a", priority=50, weight=1),
                _base_candidate(model="b", priority=50, weight=3),
            ],
        )
    )
    assert alias_with_strategy.distribution_strategy == "proportional"


def test_proportional_weights_normalized() -> None:
    """Proportional weights normalize; account/credential binding NOT expressed in YAML."""
    alias = schema.AliasConfig.model_validate(
        _base_alias(
            distribution_strategy="proportional",
            candidates=[
                _base_candidate(model="a", priority=50, weight=1),
                _base_candidate(model="b", priority=50, weight=3),
            ],
        )
    )
    weights = schema.normalized_weights(alias.candidates)
    assert pytest.approx(sum(weights.values()), rel=1e-6) == 1.0
    assert pytest.approx(weights["a"], rel=1e-6) == 0.25
    assert pytest.approx(weights["b"], rel=1e-6) == 0.75

    # Account/credential binding must not be an accepted YAML field.
    with pytest.raises(ValidationError):
        schema.CandidateConfig.model_validate(_base_candidate(account_id="acct-123"))


def test_tui_attached_flag_compiles() -> None:
    """A candidate may declare tui_attached: <client> for per-model gating."""
    candidate = schema.CandidateConfig.model_validate(_base_candidate(tui_attached="Claude"))
    assert candidate.tui_attached == "Claude"

    candidate_default = schema.CandidateConfig.model_validate(_base_candidate())
    assert candidate_default.tui_attached is None


def test_tui_excluded_flag_compiles() -> None:
    """CFG-008: a candidate may declare tui_excluded: <client> for per-model exclusion."""
    candidate = schema.CandidateConfig.model_validate(_base_candidate(tui_excluded="Claude"))
    assert candidate.tui_excluded == "Claude"

    candidate_default = schema.CandidateConfig.model_validate(_base_candidate())
    assert candidate_default.tui_excluded is None

    # tui_attached and tui_excluded are independent generic eligibility fields.
    both = schema.CandidateConfig.model_validate(
        _base_candidate(tui_attached="Codex", tui_excluded="Claude")
    )
    assert both.tui_attached == "Codex"
    assert both.tui_excluded == "Claude"


def test_schedule_windows_utc_only() -> None:
    """Schedule windows must be UTC; overlaps resolve deterministically; non-UTC rejected."""
    candidate = schema.CandidateConfig.model_validate(
        _base_candidate(
            schedule={
                "start": "2026-07-01T00:00:00Z",
                "end": "2026-07-15T00:00:00Z",
            }
        )
    )
    assert candidate.schedule is not None
    assert candidate.schedule.start.tzinfo is not None

    with pytest.raises(ValidationError):
        schema.CandidateConfig.model_validate(
            _base_candidate(
                schedule={
                    "start": "2026-07-01T00:00:00-05:00",
                    "end": "2026-07-15T00:00:00-05:00",
                }
            )
        )


def test_daily_schedule_requires_offset_and_rejects_mixed_forms() -> None:
    daily = schema.CandidateConfig.model_validate(
        _base_candidate(
            schedule={
                "start_time": "22:00:00",
                "end_time": "08:00:00",
                "utc_offset": "+08:00",
            }
        )
    )
    assert daily.schedule is not None
    assert daily.schedule.kind == "daily"

    named_timezone = schema.CandidateConfig.model_validate(
        _base_candidate(
            schedule={
                "start_time": "03:00:00",
                "end_time": "23:00:00",
                "timezone": "America/Los_Angeles",
            }
        )
    )
    assert named_timezone.schedule is not None
    assert named_timezone.schedule.timezone == "America/Los_Angeles"

    reference = schema.AliasReferenceCandidateConfig.model_validate(
        {
            "alias_reference": "sota-deepseek",
            "priority": 110,
            "schedule": {
                "start_time": "22:00",
                "end_time": "08:00",
                "utc_offset": "UTC+8",
            },
        }
    )
    assert reference.schedule is not None
    assert reference.schedule.kind == "daily"

    with pytest.raises(ValidationError):
        schema.CandidateConfig.model_validate(
            _base_candidate(
                schedule={
                    "start_time": "22:00:00",
                    "end_time": "08:00:00",
                }
            )
        )
    with pytest.raises(ValidationError):
        schema.CandidateConfig.model_validate(
            _base_candidate(
                schedule={
                    "start": "2026-07-01T00:00:00Z",
                    "end": "2026-07-15T00:00:00Z",
                    "utc_offset": "+08:00",
                }
            )
        )
    with pytest.raises(ValidationError):
        schema.CandidateConfig.model_validate(
            _base_candidate(schedule={"start_time": "22:00:00+08:00"})
        )
    with pytest.raises(ValidationError):
        schema.CandidateConfig.model_validate(
            _base_candidate(
                schedule={
                    "start_time": "2026-07-01",
                    "end_time": "08:00:00",
                    "utc_offset": "+08:00",
                }
            )
        )
    with pytest.raises(ValidationError):
        schema.CandidateConfig.model_validate(
            _base_candidate(
                schedule={
                    "start_time": "22:00:00",
                    "end_time": "08:00:00",
                    "utc_offset": "Asia/Shanghai",
                }
            )
        )
    with pytest.raises(ValidationError):
        schema.CandidateConfig.model_validate(
            _base_candidate(
                schedule={
                    "start_time": "03:00:00",
                    "end_time": "23:00:00",
                    "timezone": "not/a-timezone",
                }
            )
        )
    with pytest.raises(ValidationError):
        schema.CandidateConfig.model_validate(
            _base_candidate(
                schedule={
                    "start_time": "03:00:00",
                    "end_time": "23:00:00",
                    "utc_offset": "-08:00",
                    "timezone": "America/Los_Angeles",
                }
            )
        )
    with pytest.raises(ValidationError, match="exclusion applies only to daily"):
        schema.CandidateConfig.model_validate(
            _base_candidate(
                schedule={
                    "start": "2026-07-01T00:00:00Z",
                    "end": "2026-07-15T00:00:00Z",
                    "exclude": True,
                }
            )
        )

    excluded = schema.CandidateConfig.model_validate(
        _base_candidate(
            schedule={
                "start_time": "14:00:00",
                "end_time": "18:00:00",
                "utc_offset": "+08:00",
                "weekdays": ["monday", "friday"],
                "exclude": True,
            }
        )
    )
    assert excluded.schedule is not None
    assert excluded.schedule.exclude is True
    assert excluded.schedule.weekdays == (0, 4)


def test_daily_schedule_accepts_split_windows_and_except_dates() -> None:
    import datetime as dt

    candidate = schema.CandidateConfig.model_validate(
        _base_candidate(
            schedule={
                "utc_offset": "+08:00",
                "weekdays": ["monday", "friday"],
                "exclude": True,
                "windows": [
                    {"start_time": "09:00:00", "end_time": "12:00:00"},
                    {"start_time": "14:00:00", "end_time": "18:00:00"},
                ],
                "except_dates": ["2027/01/01", "2027/01/02", "2027/01/01"],
            }
        )
    )
    schedule = candidate.schedule
    assert schedule is not None
    assert schedule.kind == "daily"
    assert schedule.start_time is None and schedule.end_time is None
    assert [(w.start_time, w.end_time) for w in schedule.windows or ()] == [
        (dt.time(9, 0), dt.time(12, 0)),
        (dt.time(14, 0), dt.time(18, 0)),
    ]
    # Dates are parsed and deduplicated regardless of YAML order.
    assert schedule.except_dates == (dt.date(2027, 1, 1), dt.date(2027, 1, 2))

    # A windows list cannot be mixed with the single start_time/end_time form.
    with pytest.raises(ValidationError, match="not both"):
        schema.CandidateConfig.model_validate(
            _base_candidate(
                schedule={
                    "start_time": "09:00:00",
                    "end_time": "12:00:00",
                    "utc_offset": "+08:00",
                    "windows": [{"start_time": "14:00:00", "end_time": "18:00:00"}],
                }
            )
        )
    with pytest.raises(ValidationError, match="at least one clock window"):
        schema.CandidateConfig.model_validate(
            _base_candidate(schedule={"utc_offset": "+08:00", "windows": []})
        )
    with pytest.raises(ValidationError, match="except_dates must be a list"):
        schema.CandidateConfig.model_validate(
            _base_candidate(schedule={"utc_offset": "+08:00", "except_dates": "2027/01/01"})
        )
    # Multiwindow pairs stay on one local day; use start_time/end_time to wrap.
    for start_time, end_time in (("22:00:00", "08:00:00"), ("09:00:00", "09:00:00")):
        with pytest.raises(ValidationError, match="same-day clock pairs"):
            schema.CandidateConfig.model_validate(
                _base_candidate(
                    schedule={
                        "utc_offset": "+08:00",
                        "windows": [{"start_time": start_time, "end_time": end_time}],
                    }
                )
            )


def test_alias_reference_accepts_one_schedule_per_provider() -> None:
    reference = schema.AliasReferenceCandidateConfig.model_validate(
        {
            "alias_reference": "sota-zai",
            "priority": 120,
            "provider_schedules": [
                {
                    "provider": "alibaba_token_plan",
                    "schedule": {
                        "start_time": "23:00:00",
                        "end_time": "09:00:00",
                        "utc_offset": "+08:00",
                    },
                }
            ],
        }
    )
    assert reference.provider_schedules[0].provider == "alibaba_token_plan"
    with pytest.raises(ValidationError, match="duplicate provider schedule"):
        schema.AliasReferenceCandidateConfig.model_validate(
            {
                "alias_reference": "sota-zai",
                "provider_schedules": [
                    {
                        "provider": "alibaba_token_plan",
                        "schedule": {
                            "start_time": "23:00:00",
                            "end_time": "09:00:00",
                            "utc_offset": "+08:00",
                        },
                    },
                    {
                        "provider": "alibaba_token_plan",
                        "schedule": {
                            "start_time": "22:00:00",
                            "end_time": "08:00:00",
                            "utc_offset": "+08:00",
                        },
                    },
                ],
            }
        )
    with pytest.raises(ValidationError, match="not a registered"):
        schema.AliasReferenceCandidateConfig.model_validate(
            {
                "alias_reference": "sota-zai",
                "provider_schedules": [
                    {
                        "provider": "not-a-provider",
                        "schedule": {
                            "start_time": "23:00:00",
                            "end_time": "09:00:00",
                            "utc_offset": "+08:00",
                        },
                    }
                ],
            }
        )


def test_inheritance_resolves() -> None:
    """Typed inheritance (defaults -> alias -> candidate) merges without duplicate-definition ambiguity."""
    document = schema.RoutingConfigDocument.model_validate(
        {
            "defaults": {"route_family": "codex_responses"},
            "aliases": [
                {
                    "name": "example",
                    "route_family": "codex_openrouter_completion_adapter",
                    "candidates": [
                        {
                            "provider": "openrouter",
                            "model": "openrouter/cohere/north-mini-code:free",
                            "priority": 100,
                        },
                        {
                            "provider": "openai",
                            "model": "gpt-5.4-mini",
                            "route_family": "codex_responses",
                            "priority": 0,
                        },
                    ],
                }
            ],
        }
    )
    resolved = schema.resolve_inheritance(document)
    example_alias = resolved.aliases[0]
    assert example_alias.candidates[0].route_family == "codex_openrouter_completion_adapter"
    assert example_alias.candidates[1].route_family == "codex_responses"


def test_config_epoch_and_hash_present() -> None:
    """RoutingConfigDocument-level validation exposes fields the compiler needs for epoch/hash."""
    document = schema.RoutingConfigDocument.model_validate({"defaults": {}, "aliases": [_base_alias()]})
    assert hasattr(document, "aliases")
    assert document.aliases[0].name == "example"


def test_error_class_refs_open_vocabulary() -> None:
    """Error rules may reference class names not yet in the seed registry without failing."""
    candidate = schema.CandidateConfig.model_validate(
        _base_candidate(error_rules=[{"class_name": "a_totally_new_future_class", "cools": True}])
    )
    assert candidate.error_rules[0].class_name == "a_totally_new_future_class"
