"""Positive tests for generic snapshot-backed alias selection."""

from __future__ import annotations

import datetime as dt
import random

import pytest

from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
    config_compiler as compiler,
    snapshot_select,
)


_SNAPSHOT_YAML = """
defaults: {}
aliases:
  - name: snapshot-alias
    candidates:
      - provider: openrouter
        model: openrouter/snapshot-only-model
        route_family: codex_openrouter_completion_adapter
        anthropic_route_family: anthropic_openrouter_completion_adapter
        priority: 900
      - provider: openai
        model: gpt-5.4-mini
        route_family: codex_responses
        priority: 0
"""


@pytest.fixture()
def snapshot_fixture():
    snapshot = compiler.compile_yaml(_SNAPSHOT_YAML)
    previous = snapshot_select.get_active_routing_snapshot()
    snapshot_select.set_active_routing_snapshot(snapshot)
    yield snapshot
    snapshot_select.set_active_routing_snapshot(previous)


def test_alias_lookup_and_both_ingress_projections_use_snapshot(
    snapshot_fixture,
) -> None:
    canonical_alias = snapshot_select._lookup_active_snapshot_canonical_alias(
        "  SNAPSHOT-ALIAS  "
    )
    assert canonical_alias == "snapshot-alias"

    codex = snapshot_select._select_snapshot_candidates(
        canonical_alias,
        ingress="codex",
    )
    anthropic = snapshot_select._select_snapshot_candidates(
        canonical_alias,
        ingress="anthropic",
    )

    assert [candidate["model"] for candidate in codex] == [
        "openrouter/snapshot-only-model",
        "gpt-5.4-mini",
    ]
    assert [candidate["model"] for candidate in anthropic] == [
        "openrouter/snapshot-only-model",
        "gpt-5.4-mini",
    ]
    assert codex[0]["route_family"] == "codex_openrouter_completion_adapter"
    assert (
        anthropic[0]["route_family"]
        == "anthropic_openrouter_completion_adapter"
    )


def test_priority_descending_selection(snapshot_fixture) -> None:
    """Higher priority first; priority:0 only when all others are cooled/ineligible."""
    alias = snapshot_fixture.aliases["snapshot-alias"]
    ordered = snapshot_select._order_snapshot_candidates_by_priority(
        alias.candidates
    )
    assert ordered[0].model == "openrouter/snapshot-only-model"
    assert ordered[-1].priority == 0
    assert ordered[-1].model == "gpt-5.4-mini"


def test_canonical_sota_zai_prefers_coding_plan_on_codex_ingress() -> None:
    """Codex prefers Coding Plan GLM-5.4. Anthropic sees the Alibaba leaf."""
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.config_startup import (
        DEFAULT_CONFIG_DIR,
        compile_directory,
    )

    snapshot = compile_directory(DEFAULT_CONFIG_DIR)
    previous = snapshot_select.get_active_routing_snapshot()
    snapshot_select.set_active_routing_snapshot(snapshot)
    try:
        ordered = snapshot_select._order_snapshot_candidates_by_priority(
            snapshot.aliases["sota-zai"].candidates
        )
        assert [candidate.model for candidate in ordered] == [
            "zai_coding_plan/glm-5.4",
            "alibaba_token_plan/glm-5.4",
        ]
        assert [candidate.priority for candidate in ordered] == [110, 100]
        codex = snapshot_select._select_snapshot_candidates(
            "sota-zai",
            ingress="codex",
        )
        anthropic = snapshot_select._select_snapshot_candidates(
            "sota-zai",
            ingress="anthropic",
        )
        assert [candidate["model"] for candidate in codex] == [
            "zai_coding_plan/glm-5.4",
            "alibaba_token_plan/glm-5.4",
        ]
        assert [candidate["model"] for candidate in anthropic] == [
            "alibaba_token_plan/glm-5.4"
        ]
        assert (
            codex[0]["route_family"]
            == "codex_zai_coding_plan_chat_completions_adapter"
        )
        assert (
            anthropic[0]["route_family"]
            == "anthropic_alibaba_token_plan_chat_completions_adapter"
        )
    finally:
        snapshot_select.set_active_routing_snapshot(previous)


def test_canonical_zai_weekday_exclusion_preserves_alibaba_windows() -> None:
    """Weekday 14:00-18:00 UTC+8 excludes only the configured Z.AI candidates."""
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.config_startup import (
        DEFAULT_CONFIG_DIR,
        compile_directory,
    )

    snapshot = compile_directory(DEFAULT_CONFIG_DIR)
    previous = snapshot_select.get_active_routing_snapshot()
    snapshot_select.set_active_routing_snapshot(snapshot)
    weekday_peak = dt.datetime(2026, 8, 19, 7, 0, tzinfo=dt.timezone.utc)
    weekday_end = dt.datetime(2026, 8, 19, 10, 0, tzinfo=dt.timezone.utc)
    weekend = dt.datetime(2026, 8, 22, 7, 0, tzinfo=dt.timezone.utc)
    alibaba_open = dt.datetime(2026, 8, 19, 15, 0, tzinfo=dt.timezone.utc)
    alibaba_closed = dt.datetime(2026, 8, 19, 1, 0, tzinfo=dt.timezone.utc)
    try:
        def models(alias_name: str, now_utc: dt.datetime) -> list[str]:
            return [
                candidate["model"]
                for candidate in snapshot_select._select_snapshot_candidates(
                    alias_name,
                    ingress="codex",
                    now_utc=now_utc,
                )
            ]

        assert "zai_coding_plan/glm-5.3-flash" not in models("basic-other", weekday_peak)
        assert "zai_coding_plan/glm-5.3-flash" in models("basic-other", weekday_end)
        assert "zai_coding_plan/glm-5.3-flash" in models("basic-other", weekend)
        assert "alibaba_token_plan/deepseek-v4.1-flash-1214" in models("basic-other", alibaba_open)
        assert "alibaba_token_plan/deepseek-v4.1-flash-1214" not in models("basic-other", alibaba_closed)
        assert models("basic-other", weekday_peak) == [
            "cohere/north-mini-code-1-0",
            "nous/upstage/solar-mini-4-5:free",
            "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free",
        ]
        assert models("basic-other", alibaba_open)[-2:] == [
            "alibaba_token_plan/deepseek-v4.1-flash-1214",
            "zai_coding_plan/glm-5.3-flash",
        ]

        assert "zai_coding_plan/glm-5.3-flash" not in models("auto-review-other", weekday_peak)
        assert "zai_coding_plan/glm-5.3-flash" in models("auto-review-other", weekday_end)
        assert "alibaba_token_plan/deepseek-v4.1-flash-1214" in models("auto-review-other", alibaba_open)
        assert "alibaba_token_plan/deepseek-v4.1-flash-1214" not in models("auto-review-other", weekday_peak)

        glm_open = dt.datetime(2026, 8, 19, 16, 0, tzinfo=dt.timezone.utc)
        glm_closed = dt.datetime(2026, 8, 19, 2, 0, tzinfo=dt.timezone.utc)
        glm_tail = dt.datetime(2026, 8, 19, 1, 30, tzinfo=dt.timezone.utc)
        just_before_peak_end = dt.datetime(2026, 8, 19, 9, 59, 59, tzinfo=dt.timezone.utc)
        just_before_alibaba_end = dt.datetime(2026, 8, 19, 0, 59, 59, tzinfo=dt.timezone.utc)
        assert "zai_coding_plan/glm-5.4" not in models("work-other", weekday_peak)
        assert "alibaba_token_plan/glm-5.4" not in models("work-other", weekday_peak)
        assert "zai_coding_plan/glm-5.4" not in models("work-other", just_before_peak_end)
        assert models("work-other", weekday_end)[0] == "zai_coding_plan/glm-5.4"
        assert models("work-other", weekend)[0] == "zai_coding_plan/glm-5.4"
        assert "alibaba_token_plan/glm-5.4" not in models("work-other", weekend)
        work_open = models("work-other", glm_open)
        assert work_open[:4] == [
            "zai_coding_plan/glm-5.4",
            "alibaba_token_plan/glm-5.4",
            "alibaba_token_plan/deepseek-v4.1-flash-1214",
            "alibaba_token_plan/deepseek-v4-pro",
        ]
        assert "alibaba_token_plan/glm-5.4" in models("work-other", just_before_alibaba_end)
        glm_only = models("work-other", glm_tail)
        assert glm_only[0] == "zai_coding_plan/glm-5.4"
        assert "alibaba_token_plan/glm-5.4" not in glm_only
        assert "alibaba_token_plan/deepseek-v4-pro" not in glm_only
        after_glm = models("work-other", glm_closed)
        assert "alibaba_token_plan/glm-5.4" not in after_glm
        assert "alibaba_token_plan/deepseek-v4-pro" not in after_glm
        assert "zai_coding_plan/glm-5.4" in after_glm
        preserved = snapshot_select._select_snapshot_candidates(
            "work-other",
            ingress="codex",
            now_utc=glm_closed,
            include_out_of_schedule=True,
        )
        assert [candidate["model"] for candidate in preserved[:4]] == [
            "zai_coding_plan/glm-5.4",
            "alibaba_token_plan/glm-5.4",
            "alibaba_token_plan/deepseek-v4.1-flash-1214",
            "alibaba_token_plan/deepseek-v4-pro",
        ]
        assert all(
            candidate["resolved_alias"] == "sota-zai"
            and candidate["alias_reference"] == "sota-zai"
            and candidate["cooldown_identity_tag"].startswith("alias:sota-zai:")
            for candidate in preserved[:2]
        )

        for now_utc in (weekday_peak, weekend, alibaba_open):
            sota_models = models("sota-zai", now_utc)
            assert sota_models == [
                "zai_coding_plan/glm-5.4",
                "alibaba_token_plan/glm-5.4",
            ]
    finally:
        snapshot_select.set_active_routing_snapshot(previous)


def test_proportional_tie_distribution() -> None:
    """Equal-priority candidates split by weight over many selections within tolerance."""
    raw = """
defaults: {}
aliases:
  - name: weighted-alias
    distribution_strategy: proportional
    candidates:
      - provider: openrouter
        model: a
        route_family: codex_openrouter_completion_adapter
        priority: 50
        weight: 1
      - provider: openrouter
        model: b
        route_family: codex_openrouter_completion_adapter
        priority: 50
        weight: 3
"""
    snapshot = compiler.compile_yaml(raw)
    candidates = snapshot.aliases["weighted-alias"].candidates
    weights = {c.model: c.weight for c in candidates}

    rng = random.Random(1234)
    counts: dict[str, int] = {"a": 0, "b": 0}
    n_trials = 4000
    for _ in range(n_trials):
        selected = snapshot_select._select_proportional_snapshot_candidate(candidates, weights, rng)
        counts[selected.model] += 1

    ratio_a = counts["a"] / n_trials
    ratio_b = counts["b"] / n_trials
    assert abs(ratio_a - 0.25) < 0.05
    assert abs(ratio_b - 0.75) < 0.05


def test_tui_attached_excluded_on_unknown_tui() -> None:
    """With no client-product label, a tui_attached candidate is skipped; alias still resolves."""
    raw = """
defaults: {}
aliases:
  - name: tui-alias
    candidates:
      - provider: openai
        model: claude-only-model
        route_family: codex_responses
        priority: 100
        tui_attached: Claude
      - provider: openai
        model: gpt-5.4-mini
        route_family: codex_responses
        priority: 0
"""
    snapshot = compiler.compile_yaml(raw)
    candidates = snapshot.aliases["tui-alias"].candidates
    eligible = [c for c in candidates if snapshot_select._is_tui_attached_candidate_eligible(c, client_product_label=None)]
    eligible_models = [c.model for c in eligible]
    assert "claude-only-model" not in eligible_models
    assert "gpt-5.4-mini" in eligible_models


def test_tui_attached_selected_when_identified() -> None:
    """With Claude/x.y present, the tui_attached: Claude candidate is eligible."""
    raw = """
defaults: {}
aliases:
  - name: tui-alias
    candidates:
      - provider: openai
        model: claude-only-model
        route_family: codex_responses
        priority: 100
        tui_attached: Claude
"""
    snapshot = compiler.compile_yaml(raw)
    candidate = snapshot.aliases["tui-alias"].candidates[0]
    assert snapshot_select._is_tui_attached_candidate_eligible(candidate, client_product_label="Claude/1.2")
    assert not snapshot_select._is_tui_attached_candidate_eligible(candidate, client_product_label="Codex/1.0")


def test_tui_excluded_gate_version_insensitive() -> None:
    """CFG-008: tui_excluded gates only the matching identified product name."""
    raw = """
defaults: {}
aliases:
  - name: tui-alias
    candidates:
      - provider: openai
        model: gpt-5.6-luna
        route_family: codex_responses
        priority: 0
        tui_excluded: Claude
"""
    snapshot = compiler.compile_yaml(raw)
    candidate = snapshot.aliases["tui-alias"].candidates[0]
    gate = snapshot_select._is_tui_excluded_candidate_eligible
    # Claude origin (any version) is excluded.
    assert not gate(candidate, client_product_label="Claude/1.2")
    assert not gate(candidate, client_product_label="Claude/9.9")
    # Other identified origins and missing/unknown origins remain eligible.
    assert gate(candidate, client_product_label="Codex/1.0")
    assert gate(candidate, client_product_label="Grok/0.1")
    assert gate(candidate, client_product_label=None)


def test_mutually_exclusive_tui_branches() -> None:
    """TUI attachment and exclusion produce one eligible branch."""
    raw = """
defaults: {}
aliases:
  - name: branch-alias
    candidates:
      - provider: openrouter
        model: openrouter/cohere/north-mini-code:free
        route_family: codex_openrouter_completion_adapter
        priority: 80
      - provider: openai
        model: gpt-5.6-luna
        route_family: codex_responses
        priority: 0
        reasoning_effort: low
        tui_excluded: Claude
      - provider: anthropic
        model: claude-haiku-4-5-20251001
        route_family: anthropic_messages
        anthropic_route_family: anthropic_messages
        priority: 0
        tui_attached: Claude
"""
    snapshot = compiler.compile_yaml(raw)
    previous = snapshot_select.get_active_routing_snapshot()
    snapshot_select.set_active_routing_snapshot(snapshot)
    try:
        # Codex ingress, Claude origin: Luna is excluded for the Claude branch
        # and the Anthropic-credential Haiku tail is Anthropic-ingress-only,
        # so only the common prefix remains (fail closed past it).
        claude_codex = snapshot_select._select_snapshot_candidates(
            "branch-alias",
            ingress="codex",
            client_product_label="Claude/1.2",
        )
        assert [c["model"] for c in claude_codex] == ["openrouter/cohere/north-mini-code:free"]

        # Anthropic ingress, Claude origin: native Haiku tail, Luna ineligible.
        claude_anthropic = snapshot_select._select_snapshot_candidates(
            "branch-alias",
            ingress="anthropic",
            client_product_label="Claude/1.2",
        )
        assert [c["model"] for c in claude_anthropic] == [
            "openrouter/cohere/north-mini-code:free",
            "claude-haiku-4-5-20251001",
        ]
        assert claude_anthropic[-1]["last_resort"] is True
        assert claude_anthropic[-1]["route_family"] == "anthropic_messages"

        for label in (None, "Codex/0.31", "SomeUnknownTUI/2.0"):
            default = snapshot_select._select_snapshot_candidates(
                "branch-alias",
                ingress="codex",
                client_product_label=label,
            )
            default_models = [c["model"] for c in default]
            assert default_models == ["openrouter/cohere/north-mini-code:free", "gpt-5.6-luna"], label
            assert default[-1]["last_resort"] is True
            assert default[-1]["reasoning_effort"] == "low"
    finally:
        snapshot_select.set_active_routing_snapshot(previous)


def test_schedule_window_close_stops_new_affinity() -> None:
    """After a window closes, no NEW affinity to the out-of-window model; existing continues."""
    raw = """
defaults: {}
aliases:
  - name: scheduled-alias
    candidates:
      - provider: alibaba_token_plan
        model: alibaba_token_plan/qwen3.8-max-preview
        route_family: codex_alibaba_token_plan_chat_completions_adapter
        priority: 900
        schedule:
          start: "2026-07-01T00:00:00Z"
          end: "2026-07-15T00:00:00Z"
      - provider: openai
        model: gpt-5.4-mini
        route_family: codex_responses
        priority: 0
"""
    snapshot = compiler.compile_yaml(raw)
    promo_candidate = snapshot.aliases["scheduled-alias"].candidates[0]

    now_within_window = dt.datetime(2026, 7, 5, tzinfo=dt.timezone.utc)
    now_after_window = dt.datetime(2026, 7, 20, tzinfo=dt.timezone.utc)

    assert snapshot_select._is_snapshot_candidate_in_schedule_window(promo_candidate, now_utc=now_within_window)
    assert not snapshot_select._is_snapshot_candidate_in_schedule_window(promo_candidate, now_utc=now_after_window)

    # An existing affinity-pinned session must continue on the out-of-window model —
    # the schedule gate only prevents NEW affinity, it does not evict existing state.
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.state import (
        AliasFamilyState,
    )

    family_state = AliasFamilyState()
    family_state.set_affinity_memory(
        "session-key-1",
        {
            "provider": promo_candidate.provider,
            "model": promo_candidate.model,
            "route_family": promo_candidate.route_family,
            "last_resort": False,
        },
        ttl_seconds=3600.0,
    )
    existing_affinity = family_state.get_affinity_memory("session-key-1")
    assert existing_affinity is not None
    assert existing_affinity["model"] == promo_candidate.model


def test_ordinary_alias_is_selectable_directly_and_through_reference() -> None:
    snapshot = compiler.compile_yaml(
        """
defaults: {}
aliases:
  - name: reference-parent
    candidates:
      - alias_reference: reference-branch
        priority: 50
  - name: reference-branch
    candidates:
      - provider: openrouter
        model: openrouter/reference-target
        route_family: codex_openrouter_completion_adapter
        anthropic_route_family: anthropic_openrouter_completion_adapter
        priority: 50
"""
    )
    previous = snapshot_select.get_active_routing_snapshot()
    snapshot_select.set_active_routing_snapshot(snapshot)
    try:
        direct_alias = snapshot_select._lookup_active_snapshot_canonical_alias(
            "REFERENCE-BRANCH"
        )
        parent_alias = snapshot_select._lookup_active_snapshot_canonical_alias(
            "reference-parent"
        )
        assert direct_alias == "reference-branch"
        assert parent_alias == "reference-parent"

        direct_codex = snapshot_select._select_snapshot_candidates(
            direct_alias,
            ingress="codex",
        )
        referenced_codex = snapshot_select._select_snapshot_candidates(
            parent_alias,
            ingress="codex",
        )
        direct_anthropic = snapshot_select._select_snapshot_candidates(
            direct_alias,
            ingress="anthropic",
        )
        referenced_anthropic = snapshot_select._select_snapshot_candidates(
            parent_alias,
            ingress="anthropic",
        )

        def identities(
            candidates: tuple[dict[str, object], ...],
        ) -> list[tuple[object, object, object]]:
            return [
                (
                    candidate["provider"],
                    candidate["model"],
                    candidate["route_family"],
                )
                for candidate in candidates
            ]

        assert identities(referenced_codex) == identities(direct_codex)
        assert identities(referenced_anthropic) == identities(direct_anthropic)
    finally:
        snapshot_select.set_active_routing_snapshot(previous)


def test_daily_alias_reference_schedule_is_half_open_and_wraps_midnight() -> None:
    snapshot = compiler.compile_yaml(
        """
defaults: {}
aliases:
  - name: parent
    candidates:
      - alias_reference: night
        priority: 110
        schedule:
          start_time: "22:00:00"
          end_time: "08:00:00"
          utc_offset: "+08:00"
      - alias_reference: always
        priority: 100
  - name: night
    candidates:
      - provider: alibaba_token_plan
        model: alibaba_token_plan/deepseek-v4-pro
        route_family: codex_alibaba_token_plan_chat_completions_adapter
        priority: 100
  - name: always
    candidates:
      - provider: kimi_code
        model: kimi_code/k3
        route_family: codex_kimi_chat_completions_adapter
        priority: 100
"""
    )
    previous = snapshot_select.get_active_routing_snapshot()
    snapshot_select.set_active_routing_snapshot(snapshot)
    try:
        window_start = dt.datetime(2026, 8, 17, 14, 0, tzinfo=dt.timezone.utc)
        just_before_end = dt.datetime(2026, 8, 17, 23, 59, 59, tzinfo=dt.timezone.utc)
        window_end = dt.datetime(2026, 8, 18, 0, 0, tzinfo=dt.timezone.utc)

        def models(now: dt.datetime) -> list[str]:
            return [
                str(candidate["model"])
                for candidate in snapshot_select._select_snapshot_candidates(
                    "parent",
                    ingress="codex",
                    now_utc=now,
                )
            ]

        assert models(window_start) == [
            "alibaba_token_plan/deepseek-v4-pro",
            "kimi_code/k3",
        ]
        assert models(just_before_end) == [
            "alibaba_token_plan/deepseek-v4-pro",
            "kimi_code/k3",
        ]
        assert models(window_end) == ["kimi_code/k3"]
        preserved = [
            str(candidate["model"])
            for candidate in snapshot_select._select_snapshot_candidates(
                "parent",
                ingress="codex",
                now_utc=window_end,
                include_out_of_schedule=True,
            )
        ]
        assert preserved == [
            "alibaba_token_plan/deepseek-v4-pro",
            "kimi_code/k3",
        ]
    finally:
        snapshot_select.set_active_routing_snapshot(previous)


def test_same_day_daily_schedule_is_half_open() -> None:
    snapshot = compiler.compile_yaml(
        """
defaults: {}
aliases:
  - name: scheduled
    candidates:
      - provider: alibaba_token_plan
        model: alibaba_token_plan/qwen3.8-max
        route_family: codex_alibaba_token_plan_chat_completions_adapter
        priority: 110
        schedule:
          start_time: "09:00:00"
          end_time: "17:00:00"
          utc_offset: "+00:00"
      - provider: openai
        model: gpt-5.6-terra
        route_family: codex_responses
        priority: 0
"""
    )
    previous = snapshot_select.get_active_routing_snapshot()
    snapshot_select.set_active_routing_snapshot(snapshot)
    try:
        window_start = dt.datetime(2026, 8, 18, 9, 0, tzinfo=dt.timezone.utc)
        just_before_end = dt.datetime(2026, 8, 18, 16, 59, 59, tzinfo=dt.timezone.utc)
        window_end = dt.datetime(2026, 8, 18, 17, 0, tzinfo=dt.timezone.utc)

        def models(now: dt.datetime) -> list[str]:
            return [
                str(candidate["model"])
                for candidate in snapshot_select._select_snapshot_candidates(
                    "scheduled",
                    ingress="codex",
                    now_utc=now,
                )
            ]

        assert models(window_start) == [
            "alibaba_token_plan/qwen3.8-max",
            "gpt-5.6-terra",
        ]
        assert models(just_before_end) == [
            "alibaba_token_plan/qwen3.8-max",
            "gpt-5.6-terra",
        ]
        assert models(window_end) == ["gpt-5.6-terra"]
    finally:
        snapshot_select.set_active_routing_snapshot(previous)


def test_canonical_work_other_inherits_sota_xai_order_after_daily_deepseek() -> None:
    """CFG-041: Inside schedule: Z.AI GLM, Flash 1214, DeepSeek, Moonshot, XAI. Outside: Z.AI GLM, Moonshot, XAI."""
    import datetime as dt

    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.config_startup import (
        DEFAULT_CONFIG_DIR,
        compile_directory,
    )

    snapshot = compile_directory(DEFAULT_CONFIG_DIR)
    previous = snapshot_select.get_active_routing_snapshot()
    snapshot_select.set_active_routing_snapshot(snapshot)
    try:
        inside = snapshot_select._select_snapshot_candidates(
            "work-other",
            ingress="codex",
            now_utc=dt.datetime(2026, 8, 18, 15, 0, tzinfo=dt.timezone.utc),
        )
        outside = snapshot_select._select_snapshot_candidates(
            "work-other",
            ingress="codex",
            now_utc=dt.datetime(2026, 8, 18, 1, 0, tzinfo=dt.timezone.utc),
        )
        assert [candidate["model"] for candidate in inside] == [
            "zai_coding_plan/glm-5.4",
            "alibaba_token_plan/glm-5.4",
            "alibaba_token_plan/deepseek-v4.1-flash-1214",
            "alibaba_token_plan/deepseek-v4-pro",
            "kimi_code/k3.1-pro",
            "xai/grok-4.7",
            "oa_xai/grok-4.7",
        ]
        assert [candidate["model"] for candidate in outside] == [
            "zai_coding_plan/glm-5.4",
            "kimi_code/k3.1-pro",
            "xai/grok-4.7",
            "oa_xai/grok-4.7",
        ]
        assert [
            (candidate["model"], candidate["selection_priority"])
            for candidate in inside[:4]
        ] == [
            ("zai_coding_plan/glm-5.4", 120),
            ("alibaba_token_plan/glm-5.4", 120),
            ("alibaba_token_plan/deepseek-v4.1-flash-1214", 115),
            ("alibaba_token_plan/deepseek-v4-pro", 110),
        ]
        assert inside[2]["reasoning_effort"] == "max"
        assert inside[2]["cooldown_identity_tag"].startswith("alias:work-other:")
        inherited_grok = [
            candidate
            for candidate in outside
            if candidate["model"] in ("xai/grok-4.7", "oa_xai/grok-4.7")
        ]
        grok_models = (
            "xai/grok-4.7",
            "oa_xai/grok-4.7",
        )
        assert [
            candidate["model"] for candidate in inherited_grok
            if candidate["model"] in grok_models
        ] == list(grok_models)
        assert all(
            candidate["alias_reference"] == "sota-xai"
            and candidate["resolved_alias"] == "sota-xai"
            and candidate["alias_path"] == ["work-other", "sota-xai"]
            for candidate in inherited_grok
            if candidate["model"] in grok_models
        )
        assert len(
            {
                candidate["cooldown_identity_tag"]
                for candidate in inherited_grok
                if candidate["model"] in grok_models
            }
        ) == 2
        assert all(
            "qwen" not in str(candidate["model"])
            for candidate in (*inside, *outside)
        )

        inside_anthropic = snapshot_select._select_snapshot_candidates(
            "work-other",
            ingress="anthropic",
            now_utc=dt.datetime(2026, 8, 18, 15, 0, tzinfo=dt.timezone.utc),
        )
        outside_anthropic = snapshot_select._select_snapshot_candidates(
            "work-other",
            ingress="anthropic",
            now_utc=dt.datetime(2026, 8, 18, 1, 0, tzinfo=dt.timezone.utc),
        )
        assert [candidate["model"] for candidate in inside_anthropic] == [
            "alibaba_token_plan/glm-5.4",
            "alibaba_token_plan/deepseek-v4.1-flash-1214",
            "alibaba_token_plan/deepseek-v4-pro",
            "kimi_code/k3.1-pro",
            "xai/grok-4.7",
            "oa_xai/grok-4.7",
        ]
        assert [candidate["model"] for candidate in outside_anthropic] == [
            "kimi_code/k3.1-pro",
            "xai/grok-4.7",
            "oa_xai/grok-4.7",
        ]
        assert (
            inside_anthropic[1]["route_family"]
            == "anthropic_alibaba_token_plan_chat_completions_adapter"
        )
        preserved = snapshot_select._select_snapshot_candidates(
            "work-other",
            ingress="codex",
            now_utc=dt.datetime(2026, 8, 18, 1, 0, tzinfo=dt.timezone.utc),
            include_out_of_schedule=True,
        )
        assert [candidate["model"] for candidate in preserved] == [
            "zai_coding_plan/glm-5.4",
            "alibaba_token_plan/glm-5.4",
            "alibaba_token_plan/deepseek-v4.1-flash-1214",
            "alibaba_token_plan/deepseek-v4-pro",
            "kimi_code/k3.1-pro",
            "xai/grok-4.7",
            "oa_xai/grok-4.7",
        ]
    finally:
        snapshot_select.set_active_routing_snapshot(previous)


def test_cfg041_helper_promotions_use_exact_half_open_utc_plus_8_window() -> None:
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.config_startup import (
        DEFAULT_CONFIG_DIR,
        compile_directory,
    )

    snapshot = compile_directory(DEFAULT_CONFIG_DIR)
    previous = snapshot_select.get_active_routing_snapshot()
    snapshot_select.set_active_routing_snapshot(snapshot)
    utc8 = dt.timezone(dt.timedelta(hours=8))
    try:
        # Flash 1214 follows the Alibaba off-peak weekday windows (CFG-088):
        # 12:00 is the exclusive end of the morning peak, 14:00 the inclusive
        # start of the afternoon peak.
        flash_open = dt.datetime(2026, 8, 18, 12, 0, tzinfo=utc8)
        flash_peak = dt.datetime(2026, 8, 18, 14, 0, tzinfo=utc8)
        # DeepSeek Pro and Qwen keep the 22:00-08:00 UTC+8 window.
        night_start = dt.datetime(2026, 8, 18, 22, 0, tzinfo=utc8)
        night_end = dt.datetime(2026, 8, 19, 8, 0, tzinfo=utc8)
        promoted_models = [
            ("work-other", "alibaba_token_plan/deepseek-v4.1-flash-1214", 1, flash_open, flash_peak),
            ("basic-other", "alibaba_token_plan/deepseek-v4.1-flash-1214", 3, flash_open, flash_peak),
            (
                "auto-review-other",
                "alibaba_token_plan/deepseek-v4.1-flash-1214",
                1,
                flash_open,
                flash_peak,
            ),
            ("work-other", "alibaba_token_plan/deepseek-v4-pro", 2, night_start, night_end),
            ("expert-other", "alibaba_token_plan/qwen3.8-max", 0, night_start, night_end),
        ]

        for alias_name, promoted_model, expected_index, at_open, at_closed in promoted_models:
            at_start = snapshot_select._select_snapshot_candidates(
                alias_name, ingress="codex", now_utc=at_open.astimezone(dt.timezone.utc)
            )
            at_end = snapshot_select._select_snapshot_candidates(
                alias_name, ingress="codex", now_utc=at_closed.astimezone(dt.timezone.utc)
            )
            preserved = snapshot_select._select_snapshot_candidates(
                alias_name,
                ingress="codex",
                now_utc=at_closed.astimezone(dt.timezone.utc),
                include_out_of_schedule=True,
            )
            assert at_start[expected_index]["model"] == promoted_model
            assert promoted_model not in {
                candidate["model"] for candidate in at_end
            }
            assert promoted_model in {
                candidate["model"] for candidate in preserved
            }

        basic_open = snapshot_select._select_snapshot_candidates(
            "basic-other", ingress="codex", now_utc=flash_open.astimezone(dt.timezone.utc)
        )
        openrouter, alibaba_flash, zai_flash = basic_open[2:5]
        assert (
            openrouter["selection_priority"],
            alibaba_flash["selection_priority"],
            zai_flash["selection_priority"],
        ) == (150, 140, 130)
        assert (
            openrouter["provider"],
            alibaba_flash["model"],
            zai_flash["model"],
        ) == (
            "openrouter",
            "alibaba_token_plan/deepseek-v4.1-flash-1214",
            "zai_coding_plan/glm-5.3-flash",
        )
    finally:
        snapshot_select.set_active_routing_snapshot(previous)


def test_canonical_expert_other_selects_alibaba_cursor_then_native_xai() -> None:
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.config_startup import (
        DEFAULT_CONFIG_DIR,
        compile_directory,
    )

    snapshot = compile_directory(DEFAULT_CONFIG_DIR)
    previous = snapshot_select.get_active_routing_snapshot()
    snapshot_select.set_active_routing_snapshot(snapshot)
    try:
        inside = snapshot_select._select_snapshot_candidates(
            "expert-other",
            ingress="codex",
            now_utc=dt.datetime(2026, 8, 18, 15, 0, tzinfo=dt.timezone.utc),
        )
        outside = snapshot_select._select_snapshot_candidates(
            "expert-other",
            ingress="codex",
            now_utc=dt.datetime(2026, 8, 19, 1, 0, tzinfo=dt.timezone.utc),
        )

        assert [candidate["model"] for candidate in inside] == [
            "alibaba_token_plan/qwen3.8-max",
            "xai/grok-4.7",
        ]
        assert [candidate["model"] for candidate in outside] == [
            "xai/grok-4.7",
        ]
    finally:
        snapshot_select.set_active_routing_snapshot(previous)


def test_canonical_alibaba_flash_1214_uses_off_peak_split_windows_and_holidays() -> None:
    """CFG-088: Flash 1214 is off-peak on weekdays and all day on holidays."""
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.config_startup import (
        DEFAULT_CONFIG_DIR,
        compile_directory,
    )

    snapshot = compile_directory(DEFAULT_CONFIG_DIR)
    previous = snapshot_select.get_active_routing_snapshot()
    snapshot_select.set_active_routing_snapshot(snapshot)
    utc8 = dt.timezone(dt.timedelta(hours=8))
    flash = "alibaba_token_plan/deepseek-v4.1-flash-1214"

    def eligible(alias_name: str, local: dt.datetime) -> bool:
        selected = snapshot_select._select_snapshot_candidates(
            alias_name,
            ingress="codex",
            now_utc=local.astimezone(dt.timezone.utc),
        )
        return any(candidate["model"] == flash for candidate in selected)

    try:
        for alias_name in ("basic-other", "work-other", "auto-review-other"):
            boundaries = [
                (dt.datetime(2026, 12, 23, 8, 59, 59, tzinfo=utc8), True),
                (dt.datetime(2026, 12, 23, 9, 0, 0, tzinfo=utc8), False),
                (dt.datetime(2026, 12, 23, 11, 59, 59, tzinfo=utc8), False),
                (dt.datetime(2026, 12, 23, 12, 0, 0, tzinfo=utc8), True),
                (dt.datetime(2026, 12, 23, 13, 59, 59, tzinfo=utc8), True),
                (dt.datetime(2026, 12, 23, 14, 0, 0, tzinfo=utc8), False),
                (dt.datetime(2026, 12, 23, 17, 59, 59, tzinfo=utc8), False),
                (dt.datetime(2026, 12, 23, 18, 0, 0, tzinfo=utc8), True),
            ]
            for local, expected in boundaries:
                assert eligible(alias_name, local) is expected, (alias_name, local)

            # Weekends and makeup workdays on a weekend stay eligible all day.
            assert eligible(alias_name, dt.datetime(2026, 12, 19, 15, 0, tzinfo=utc8))
            assert eligible(alias_name, dt.datetime(2027, 1, 31, 15, 0, tzinfo=utc8))

            # A weekday holiday is eligible during the otherwise excluded peak.
            assert eligible(alias_name, dt.datetime(2027, 1, 1, 15, 0, tzinfo=utc8))
            assert eligible(alias_name, dt.datetime(2027, 6, 9, 15, 0, tzinfo=utc8))
            # The next ordinary weekday is excluded again.
            assert not eligible(alias_name, dt.datetime(2027, 1, 8, 15, 0, tzinfo=utc8))
            assert not eligible(alias_name, dt.datetime(2027, 6, 10, 15, 0, tzinfo=utc8))

        # An excepted date is outside the positive window; without `exclude`
        # that leaves the candidate ineligible on the holiday.
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing.config_snapshot import (
            ScheduleClockWindow,
            ScheduleWindow,
        )

        positive = ScheduleWindow(
            kind="daily",
            utc_offset=dt.timedelta(hours=8),
            weekdays=(0, 1, 2, 3, 4),
            except_dates=(dt.date(2027, 1, 1),),
            windows=(
                ScheduleClockWindow(start_time=dt.time(9), end_time=dt.time(12)),
                ScheduleClockWindow(start_time=dt.time(14), end_time=dt.time(18)),
            ),
        )
        holiday = dt.datetime(2027, 1, 1, 10, 0, tzinfo=utc8)
        assert snapshot_select._is_schedule_window_active(positive, now_utc=holiday) is False
        assert snapshot_select._is_daily_window_admitted(positive, now_utc=holiday) is False
    finally:
        snapshot_select.set_active_routing_snapshot(previous)


def test_canonical_basic_other_uses_mutually_exclusive_tui_tails() -> None:
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.config_startup import (
        DEFAULT_CONFIG_DIR,
        compile_directory,
    )

    snapshot = compile_directory(DEFAULT_CONFIG_DIR)
    previous = snapshot_select.get_active_routing_snapshot()
    snapshot_select.set_active_routing_snapshot(snapshot)
    outside_window = dt.datetime(2026, 8, 18, 1, 0, tzinfo=dt.timezone.utc)
    try:
        for label in (None, "Codex/0.31", "SomeUnknownTUI/2.0"):
            selected = snapshot_select._select_snapshot_candidates(
                "basic-other",
                ingress="codex",
                client_product_label=label,
                now_utc=outside_window,
            )
            assert [candidate["model"] for candidate in selected] == [
                "zai_coding_plan/glm-5.3-flash",
                "cursor_agent/composer-2.5",
                "gpt-5.6-luna",
            ]
            assert selected[-1]["reasoning_effort"] == "low"
            assert selected[-1]["last_resort"] is True

        claude_codex = snapshot_select._select_snapshot_candidates(
            "basic-other",
            ingress="codex",
            client_product_label="Claude/1.2",
            now_utc=outside_window,
        )
        assert [candidate["model"] for candidate in claude_codex] == [
            "zai_coding_plan/glm-5.3-flash",
            "cursor_agent/composer-2.5",
        ]

        claude_anthropic = snapshot_select._select_snapshot_candidates(
            "basic-other",
            ingress="anthropic",
            client_product_label="Claude/1.2",
            now_utc=outside_window,
        )
        assert [candidate["model"] for candidate in claude_anthropic] == [
            "cursor_agent/composer-2.5",
            "claude-haiku-4-5-20251001",
        ]
        assert claude_anthropic[-1]["route_family"] == "anthropic_messages"
        assert claude_anthropic[-1]["last_resort"] is True
    finally:
        snapshot_select.set_active_routing_snapshot(previous)


def test_codex_auto_review_resolves_through_shared_public_graph() -> None:
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.config_startup import (
        DEFAULT_CONFIG_DIR,
        compile_directory,
    )

    snapshot = compile_directory(DEFAULT_CONFIG_DIR)
    previous = snapshot_select.get_active_routing_snapshot()
    snapshot_select.set_active_routing_snapshot(snapshot)
    try:
        selected = snapshot_select._select_snapshot_candidates(
            "codex-auto-review",
            ingress="codex",
            client_product_label="Codex/0.31",
            now_utc=dt.datetime(2026, 8, 18, 1, 0, tzinfo=dt.timezone.utc),
        )
        assert [candidate["model"] for candidate in selected] == [
            "zai_coding_plan/glm-5.3-flash",
            "cursor_agent/composer-2.5",
            "gpt-5.6-luna",
            "openrouter/~deepseek/deepseek-v4-flash-latest",
        ]
        assert all(
            candidate["alias_reference"] == "auto-review"
            and candidate["alias_path"] == ["codex-auto-review", "auto-review"]
            and candidate["reasoning_effort"] == "low"
            for candidate in selected
        )
    finally:
        snapshot_select.set_active_routing_snapshot(previous)


def test_canonical_work_selects_effective_codex_order() -> None:
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.config_snapshot import (
        AliasReference,
        RoutingCandidate,
    )
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.config_startup import (
        DEFAULT_CONFIG_DIR,
        compile_directory,
    )

    snapshot = compile_directory(DEFAULT_CONFIG_DIR)
    declared = snapshot.aliases["work"].candidates
    direct_models = {
        entry.model for entry in declared if isinstance(entry, RoutingCandidate)
    }
    grok_models = (
        "xai/grok-4.7",
        "oa_xai/grok-4.7",
    )
    assert direct_models.isdisjoint(grok_models)
    assert [
        (entry.alias_name, entry.priority)
        for entry in declared
        if isinstance(entry, AliasReference)
    ] == [("work-other", 110)]

    previous = snapshot_select.get_active_routing_snapshot()
    snapshot_select.set_active_routing_snapshot(snapshot)
    try:
        selected = snapshot_select._select_snapshot_candidates(
            "work",
            ingress="codex",
            now_utc=dt.datetime(2026, 8, 18, 15, 0, tzinfo=dt.timezone.utc),
        )
        assert [
            (
                candidate["provider"],
                candidate["model"],
                candidate["route_family"],
                candidate["selection_priority"],
            )
            for candidate in selected
        ] == [
            (
                "zai_coding_plan",
                "zai_coding_plan/glm-5.4",
                "codex_zai_coding_plan_chat_completions_adapter",
                110,
            ),
            (
                "alibaba_token_plan",
                "alibaba_token_plan/glm-5.4",
                "codex_alibaba_token_plan_chat_completions_adapter",
                110,
            ),
            (
                "alibaba_token_plan",
                "alibaba_token_plan/deepseek-v4.1-flash-1214",
                "codex_alibaba_token_plan_chat_completions_adapter",
                110,
            ),
            (
                "alibaba_token_plan",
                "alibaba_token_plan/deepseek-v4-pro",
                "codex_alibaba_token_plan_chat_completions_adapter",
                110,
            ),
            (
                "kimi_code",
                "kimi_code/k3.1-pro",
                "codex_kimi_chat_completions_adapter",
                110,
            ),
            (
                "xai",
                "xai/grok-4.7",
                "codex_grok_native_responses_adapter",
                110,
            ),
            (
                "xai",
                "oa_xai/grok-4.7",
                "codex_xai_oauth_responses_adapter",
                110,
            ),
            (
                "openai",
                "gpt-6.2-sol",
                "codex_responses",
                0,
            ),
        ]
        assert [candidate.get("alias_reference") for candidate in selected] == [
            "work-other",
            "work-other",
            "work-other",
            "work-other",
            "work-other",
            "work-other",
            "work-other",
            None,
        ]
        inherited_grok = [
            candidate for candidate in selected if candidate["model"] in grok_models
        ]
        assert [candidate["model"] for candidate in inherited_grok] == list(
            grok_models
        )
        assert all(
            candidate["alias_reference"] == "work-other"
            and candidate["resolved_alias"] == "sota-xai"
            for candidate in inherited_grok
        )
        assert len(
            {
                candidate["cooldown_identity_tag"]
                for candidate in inherited_grok
            }
        ) == 2
        assert all(
            sum(candidate["model"] == model for candidate in selected) == 1
            for model in grok_models
        )
        assert selected[-1]["last_resort"] is True
        assert selected[-1]["reasoning_effort"] == "medium"
    finally:
        snapshot_select.set_active_routing_snapshot(previous)
