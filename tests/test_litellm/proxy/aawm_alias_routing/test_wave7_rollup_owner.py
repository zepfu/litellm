"""Wave 7 rollup.py module-local tests.

Covers: outgoing target mapping, model label, status classification,
status message, group-header resolution, and the full
_record_auto_agent_alias_route_status_rollup orchestration including
emit_aawm_route_status_event / record_aawm_route_rollup delegation,
turns=0, same-request native effort passthrough, omission behavior, and
candidate model expansion.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest

from litellm.proxy import aawm_route_logging
from litellm.proxy.pass_through_endpoints.aawm_alias_routing import rollup as rollup_mod
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup import (
    _auto_agent_alias_model_rollup_label,
    _auto_agent_alias_route_rollup_status,
    _auto_agent_alias_route_status_message,
    _build_auto_agent_alias_rollup_group_header_label,
    _record_auto_agent_alias_route_status_rollup,
    _resolve_auto_agent_alias_route_rollup_group_header_label,
    _resolve_auto_agent_alias_route_rollup_outgoing_target,
    _should_emit_auto_agent_alias_route_status_event,
    configure_rollup_runtime,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _inject_runtime():
    """Provide the cross-module seam and an isolated owner runtime.

    Importing ``llm_passthrough_endpoints`` calls ``rollup.install(lpe_globals)``,
    which rebinds each rollup function's ``__globals__`` to the LPE namespace.
    When that import happens before this module is collected, the names imported
    above reference LPE-globals functions, so ``@patch("...rollup.X")`` and
    ``configure_rollup_runtime`` (which mutate ``rollup``'s namespace) no longer
    affect the functions under test.

    Re-install the functions into ``rollup``'s own namespace so the owner tests
    exercise rollup-owned globals regardless of import order, refresh this
    module's imported references to the rebound objects, then restore the prior
    bindings on teardown so unrelated tests are unaffected.
    """
    host_fn_names = rollup_mod._HOST_FUNCTION_NAMES
    test_ns = globals()

    saved_rollup_fns = {name: rollup_mod.__dict__[name] for name in host_fn_names}
    saved_test_fns = {name: test_ns[name] for name in host_fn_names}
    saved_seam = rollup_mod._get_anthropic_adapter_access_log_target_label
    saved_host_globals = rollup_mod._host_globals

    rollup_mod.install(rollup_mod.__dict__)
    for name in host_fn_names:
        test_ns[name] = rollup_mod.__dict__[name]

    fake_label = MagicMock(return_value="fake.host/v1/path")
    configure_rollup_runtime(get_access_log_target_label=fake_label)
    yield fake_label

    rollup_mod.__dict__.update(saved_rollup_fns)
    test_ns.update(saved_test_fns)
    rollup_mod._get_anthropic_adapter_access_log_target_label = saved_seam
    rollup_mod._host_globals = saved_host_globals


# ---------------------------------------------------------------------------
# _resolve_auto_agent_alias_route_rollup_outgoing_target
# ---------------------------------------------------------------------------


class TestResolveOutgoingTarget:
    def test_known_route_family_codex_opencode_zen(self):
        result = _resolve_auto_agent_alias_route_rollup_outgoing_target(
            route_family="codex_opencode_zen_adapter",
        )
        assert result == "opencode.ai/zen/v1/chat/completions"

    def test_known_route_family_codex_openrouter(self):
        result = _resolve_auto_agent_alias_route_rollup_outgoing_target(
            route_family="codex_openrouter_completion_adapter",
        )
        assert result == "openrouter.ai/api/v1/chat/completions"

    def test_known_route_family_anthropic_opencode_zen_responses(self):
        result = _resolve_auto_agent_alias_route_rollup_outgoing_target(
            route_family="anthropic_opencode_zen_responses_adapter",
        )
        assert result == "opencode.ai/zen/v1/responses"

    def test_known_route_family_anthropic_opencode_zen_completion(self):
        result = _resolve_auto_agent_alias_route_rollup_outgoing_target(
            route_family="anthropic_opencode_zen_completion_adapter",
        )
        assert result == "opencode.ai/zen/v1/chat/completions"

    def test_unknown_route_family_returns_cleaned_value(self):
        result = _resolve_auto_agent_alias_route_rollup_outgoing_target(
            route_family="some_custom_adapter",
        )
        assert result == "some_custom_adapter"

    def test_none_route_family_returns_none(self):
        result = _resolve_auto_agent_alias_route_rollup_outgoing_target(
            route_family=None,
        )
        assert result is None

    def test_target_url_delegates_to_injected_seam(self, _inject_runtime):
        result = _resolve_auto_agent_alias_route_rollup_outgoing_target(
            route_family="codex_opencode_zen_adapter",
            target_url="https://example.com/v1/chat",
        )
        assert result == "fake.host/v1/path"
        _inject_runtime.assert_called_once_with("https://example.com/v1/chat")

    def test_target_url_httpx_url(self, _inject_runtime):
        url = httpx.URL("https://example.com/v1/responses")
        result = _resolve_auto_agent_alias_route_rollup_outgoing_target(
            route_family=None,
            target_url=url,
        )
        assert result == "fake.host/v1/path"
        _inject_runtime.assert_called_once_with(url)


# ---------------------------------------------------------------------------
# _auto_agent_alias_model_rollup_label
# ---------------------------------------------------------------------------


class TestModelRollupLabel:
    def test_model_and_alias_differ(self):
        event = {"model": "gpt-4o", "alias_model": "basic"}
        assert _auto_agent_alias_model_rollup_label(event) == "gpt-4o(basic)"

    def test_model_and_alias_same(self):
        event = {"model": "gpt-4o", "alias_model": "gpt-4o"}
        assert _auto_agent_alias_model_rollup_label(event) == "gpt-4o"

    def test_model_only(self):
        event = {"model": "gpt-4o"}
        assert _auto_agent_alias_model_rollup_label(event) == "gpt-4o"

    def test_alias_only(self):
        event = {"alias_model": "basic"}
        assert _auto_agent_alias_model_rollup_label(event) == "basic"

    def test_neither(self):
        assert _auto_agent_alias_model_rollup_label({}) is None

    def test_sota_xai_model_label(self):
        """XAI-008: rollup model label renders grok-4.6(sota-xai)."""
        event = {
            "provider": "xai",
            "model": "oa_xai/grok-4.6",
            "alias_model": "sota-xai",
        }
        assert _auto_agent_alias_model_rollup_label(event) == "grok-4.6(sota-xai)"

    def test_oa_xai_prefix_is_not_normalized_for_another_provider(self):
        event = {
            "provider": "openai",
            "model": "oa_xai/grok-4.6",
            "alias_model": "sota-xai",
        }
        assert (
            _auto_agent_alias_model_rollup_label(event)
            == "oa_xai/grok-4.6(sota-xai)"
        )


# ---------------------------------------------------------------------------
# _auto_agent_alias_route_rollup_status
# ---------------------------------------------------------------------------


class TestRollupStatus:
    def test_exhausted(self):
        event = {"event_type": "no_candidate_available"}
        assert _auto_agent_alias_route_rollup_status(event) == "Exhausted"

    def test_exhausted_wins_over_stale_recovery_marker(self):
        event = {
            "event_type": "no_candidate_available",
            "candidate_status": "recovered",
            "request_outcome": "recovered",
        }
        assert _auto_agent_alias_route_rollup_status(event) == "Exhausted"

    def test_degraded_candidate_status(self):
        event = {"candidate_status": "auth_degraded_fallback"}
        assert _auto_agent_alias_route_rollup_status(event) == "Degraded"

    def test_degraded_selection_reason(self):
        event = {"selection_reason": "auth_degraded_no_valid_token"}
        assert _auto_agent_alias_route_rollup_status(event) == "Degraded"

    @pytest.mark.parametrize(
        "reason",
        [
            "retired",
            "disabled",
            "unsupported",
            "contract_incompatible",
            "preflight_skipped",
        ],
    )
    def test_deterministic_ineligibility_is_explicitly_ineligible(
        self,
        reason: str,
    ) -> None:
        event = {
            "candidate_status": "candidate_ineligible_no_cooldown",
            "ineligibility_reason": reason,
            "failure_class": "candidate_deterministically_ineligible",
            "cooldown_scope": "none",
        }
        status = _auto_agent_alias_route_rollup_status(event)
        assert status == "Ineligible"
        assert status != "Cooling Down"

    def test_retryable_no_cooldown_with_error(self):
        event = {"candidate_status": "retryable_no_cooldown", "error_status_code": 500}
        assert _auto_agent_alias_route_rollup_status(event) == "Failed"

    def test_retryable_no_cooldown_without_error(self):
        event = {"candidate_status": "retryable_no_cooldown"}
        assert _auto_agent_alias_route_rollup_status(event) is None

    def test_cooldown_scope_none_with_failure_class(self):
        event = {"cooldown_scope": "none", "failure_class": "timeout"}
        assert _auto_agent_alias_route_rollup_status(event) == "Failed"

    def test_cooldown_scope_none_without_error(self):
        event = {"cooldown_scope": "none"}
        assert _auto_agent_alias_route_rollup_status(event) is None

    def test_request_local_with_error(self):
        event = {"cooldown_scope": "request_local", "error_status_code": 429}
        assert _auto_agent_alias_route_rollup_status(event) == "Failed"

    def test_request_local_with_redispatch(self):
        event = {"cooldown_scope": "request_local", "redispatch_required": True}
        assert _auto_agent_alias_route_rollup_status(event) == "Failed"

    def test_request_local_clean(self):
        event = {"cooldown_scope": "request_local"}
        assert _auto_agent_alias_route_rollup_status(event) is None

    def test_cooldown_set(self):
        event = {"candidate_status": "cooldown_set"}
        assert _auto_agent_alias_route_rollup_status(event) == "Cooling Down"

    def test_terminal_in_flight_cooldown_set(self):
        event = {"candidate_status": "terminal_in_flight_cooldown_set"}
        assert _auto_agent_alias_route_rollup_status(event) == "Cooling Down"

    def test_skipped_cooldown(self):
        event = {"candidate_status": "skipped_cooldown"}
        assert _auto_agent_alias_route_rollup_status(event) == "Cooling Down"

    def test_skipped_prefix_with_cooldown_substring(self):
        event = {"candidate_status": "skipped_durable_cooldown"}
        assert _auto_agent_alias_route_rollup_status(event) == "Cooling Down"

    def test_skipped_prefix_auth_degraded_not_cooling(self):
        # auth_degraded takes priority
        event = {"candidate_status": "skipped_auth_degraded_cooldown"}
        assert _auto_agent_alias_route_rollup_status(event) == "Degraded"

    def test_cooldown_scope_candidate(self):
        event = {"cooldown_scope": "candidate"}
        assert _auto_agent_alias_route_rollup_status(event) == "Cooling Down"

    def test_redispatch_required_non_request_local(self):
        event = {"redispatch_required": True, "cooldown_scope": "global"}
        assert _auto_agent_alias_route_rollup_status(event) == "Cooling Down"

    def test_failure_class_rate_limited(self):
        event = {"failure_class": "rate_limited"}
        assert _auto_agent_alias_route_rollup_status(event) == "Cooling Down"

    def test_failure_class_capacity_exhausted(self):
        event = {"failure_class": "capacity_exhausted"}
        assert _auto_agent_alias_route_rollup_status(event) == "Cooling Down"

    def test_failure_class_transient_error(self):
        event = {"failure_class": "transient_error"}
        assert _auto_agent_alias_route_rollup_status(event) == "Cooling Down"

    def test_generic_error_status_code(self):
        event = {"error_status_code": 503}
        assert _auto_agent_alias_route_rollup_status(event) == "Failed"

    def test_generic_failure_class(self):
        event = {"failure_class": "auth_error"}
        assert _auto_agent_alias_route_rollup_status(event) == "Failed"

    def test_empty_event_returns_none(self):
        assert _auto_agent_alias_route_rollup_status({}) is None


class TestRouteRollupStatusValues:
    def test_new_status_values_are_accepted(self):
        assert "Ineligible" in aawm_route_logging._AAWM_ROUTE_ROLLUP_STATUS_VALUES
        assert "Incomplete" in aawm_route_logging._AAWM_ROUTE_ROLLUP_STATUS_VALUES
        assert "Recovered" in aawm_route_logging._AAWM_ROUTE_ROLLUP_STATUS_VALUES
        assert (
            aawm_route_logging._normalize_aawm_route_rollup_status("ineligible")
            == "Ineligible"
        )
        assert (
            aawm_route_logging._normalize_aawm_route_rollup_status("incomplete")
            == "Incomplete"
        )
        assert (
            aawm_route_logging._normalize_aawm_route_rollup_status("recovered")
            == "Recovered"
        )

    def test_recovered_is_rendered_with_status_brackets(self):
        assert (
            aawm_route_logging._format_aawm_route_rollup_status_tag("Recovered")
            == " [Recovered]"
        )
        assert (
            aawm_route_logging._format_aawm_route_rollup_status_tag("incomplete")
            == " [Incomplete]"
        )

    def test_same_subline_success_recovers_incomplete(self):
        accumulator = aawm_route_logging.AawmRouteRollupAccumulator(
            interval_seconds=60
        )
        route = {
            "group_header_label": "litellm#Codex[0.141.0]",
            "incoming_endpoint": "/openai_passthrough/responses",
            "outgoing_target": "chatgpt.com/backend-api/codex/responses",
            "model_label": "gpt-5.4",
            "effort": "high",
        }

        accumulator.record(**route, turns=0, status="Incomplete")
        accumulator.record(**route, turns=1)

        lines = accumulator.flush(force=True)
        assert lines[1].endswith("gpt-5.4:high - Turns: 1 [Recovered]")

    def test_different_subline_success_does_not_recover_incomplete(self):
        accumulator = aawm_route_logging.AawmRouteRollupAccumulator(
            interval_seconds=60
        )
        common_route = {
            "group_header_label": "litellm#Codex[0.141.0]",
            "incoming_endpoint": "/openai_passthrough/responses",
            "outgoing_target": "chatgpt.com/backend-api/codex/responses",
            "model_label": "gpt-5.4",
        }

        accumulator.record(
            **common_route,
            effort="high",
            turns=0,
            status="Incomplete",
        )
        accumulator.record(**common_route, effort="low", turns=1)

        lines = accumulator.flush(force=True)
        assert any(
            line.endswith("gpt-5.4:high - Turns: 0 [Incomplete]")
            for line in lines
        )
        assert any(line.endswith("gpt-5.4:low - Turns: 1") for line in lines)

    def test_completed_turn_omits_untagged_zero_turn_effort_sibling(self):
        accumulator = aawm_route_logging.AawmRouteRollupAccumulator(
            interval_seconds=60
        )
        common = {
            "group_header_label": "litellm#Ohmypi[17.4.2]@thoth",
            "incoming_endpoint": "/openai_passthrough/v1/responses",
            "model_label": "cursor_agent/cursor-grok-4.6-high(sota-xai)",
        }
        run_target = "agentn.global.api5.cursor.sh/agent.v1.AgentService/Run"

        accumulator.record(
            **common,
            outgoing_target=run_target,
            effort="none",
            turns=13,
        )
        accumulator.record(
            **common,
            outgoing_target=run_target,
            effort="xhigh",
            turns=0,
        )
        accumulator.record(
            **common,
            outgoing_target="candidate_selection",
            effort="none",
            turns=0,
            request_status="Exhausted",
        )

        exhausted_lines = accumulator.flush(force=True)
        exhausted_rendered = "\n".join(exhausted_lines)
        assert (
            " - cursor_agent/cursor-grok-4.6-high(sota-xai):none - Turns: 13 "
            f"-> {run_target}"
        ) in exhausted_lines
        assert "Turns: 13" in exhausted_rendered
        assert " - Request: [Exhausted]" in exhausted_lines
        assert ":xhigh - Turns: 0" not in exhausted_rendered
        assert "candidate_selection" not in exhausted_rendered
        assert not any(
            "Turns: 0" in line and "[Failed]" not in line and "[Exhausted]" not in line
            for line in exhausted_lines
            if line.startswith(" - ")
        )

        accumulator.record(
            group_header_label=common["group_header_label"],
            incoming_endpoint=common["incoming_endpoint"],
            outgoing_target="codex_grok_native_responses_adapter",
            model_label="xai/grok-4.6(sota-xai)",
            effort="none",
            turns=0,
            status="Failed",
            message=(
                "LiteLLM Proxy: HTTP 409 session-owner mismatch requires "
                "redispatch"
            ),
        )
        failed_lines = accumulator.flush(force=True)
        assert (
            " - xai/grok-4.6(sota-xai):none - Turns: 0 "
            "[LiteLLM Proxy: HTTP 409 session-owner mismatch requires "
            "redispatch] [Failed] -> codex_grok_native_responses_adapter"
        ) in failed_lines

    def test_completed_nous_turn_stays_unstained_by_later_ineligible(self):
        accumulator = aawm_route_logging.AawmRouteRollupAccumulator(
            interval_seconds=60
        )
        common = {
            "group_header_label": "litellm#Ohmypi[17.4.2]@thoth",
            "incoming_endpoint": "/openai_passthrough/v1/responses",
            "outgoing_target": (
                "inference-api.nousresearch.com/v1/chat/completions"
            ),
            "model_label": "nous/meituan/longcat-2.0:free(basic)",
            "effort": "low",
        }
        message = (
            "Nous auto-agent candidate is incompatible with the requested "
            "Codex contract for the selected model."
        )
        accumulator.record(**common, turns=3)
        accumulator.record(
            **common,
            turns=0,
            status="Ineligible",
            message=message,
        )
        lines = accumulator.flush(force=True)
        rendered = "\n".join(lines)
        assert (
            " - nous/meituan/longcat-2.0:free(basic):low - Turns: 3 "
            "-> inference-api.nousresearch.com/v1/chat/completions"
        ) in lines
        assert (
            " - nous/meituan/longcat-2.0:free(basic):low - Turns: 0 "
            f"[{message}] [Ineligible] -> "
            "inference-api.nousresearch.com/v1/chat/completions"
        ) in lines
        assert "Turns: 3 [" not in rendered

    def test_ineligible_then_success_does_not_stain_completed_nous_turns(self):
        accumulator = aawm_route_logging.AawmRouteRollupAccumulator(
            interval_seconds=60
        )
        common = {
            "group_header_label": "litellm#Ohmypi[17.4.2]@thoth",
            "incoming_endpoint": "/openai_passthrough/v1/responses",
            "outgoing_target": (
                "inference-api.nousresearch.com/v1/chat/completions"
            ),
            "model_label": "nous/meituan/longcat-2.0:free(basic)",
            "effort": "low",
        }
        message = (
            "Nous auto-agent candidate is incompatible with the requested "
            "Codex contract for the selected model."
        )
        accumulator.record(
            **common,
            turns=0,
            status="Ineligible",
            message=message,
        )
        accumulator.record(**common, turns=3)
        lines = accumulator.flush(force=True)
        rendered = "\n".join(lines)
        assert (
            " - nous/meituan/longcat-2.0:free(basic):low - Turns: 3 "
            "-> inference-api.nousresearch.com/v1/chat/completions"
        ) in lines
        assert (
            " - nous/meituan/longcat-2.0:free(basic):low - Turns: 0 "
            f"[{message}] [Ineligible] -> "
            "inference-api.nousresearch.com/v1/chat/completions"
        ) in lines
        assert "Turns: 3 [" not in rendered

    def test_request_only_exhaustion_survives_untagged_inventory(self):
        from datetime import datetime

        now = datetime(2026, 9, 19, 23, 22, 51)
        accumulator = aawm_route_logging.AawmRouteRollupAccumulator(
            interval_seconds=60
        )
        common = {
            "group_header_label": "litellm#Ohmypi[17.4.2]@thoth",
            "incoming_endpoint": "/openai_passthrough/v1/responses",
            "model_label": "cursor_agent/cursor-grok-4.6-high(sota-xai)",
            "effort": "none",
            "turns": 0,
            "now": now,
        }
        exhausted_identity = aawm_route_logging._AawmRouteRollupOriginIdentity(
            litellm_call_id="exhausted-call"
        )
        inventory_identity = aawm_route_logging._AawmRouteRollupOriginIdentity(
            litellm_call_id="inventory-call"
        )

        emitted = accumulator.record(
            **common,
            outgoing_target="candidate_selection",
            request_status="Exhausted",
            origin_identity=exhausted_identity,
        )
        emitted.extend(
            accumulator.record(
                **common,
                outgoing_target="candidate_selection",
                origin_identity=inventory_identity,
            )
        )
        emitted.extend(accumulator.flush(force=True, now=now))

        assert " - Request: [Exhausted]" in emitted
        assert not any("Turns: 0" in line for line in emitted)
        assert not any(line.startswith(" - cursor_agent/") for line in emitted)


class TestRequestScopedTerminalRollupState:
    @staticmethod
    def _route() -> dict[str, str]:
        return {
            "group_header_label": "litellm#Codex[0.146.0]",
            "incoming_endpoint": "/openai_passthrough/responses",
            "outgoing_target": "chatgpt.com/backend-api/codex/responses",
            "model_label": "gpt-5.3-codex(work)",
            "effort": "high",
        }

    def test_direct_failure_and_alias_recovery_share_request_identity(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        accumulator = aawm_route_logging.AawmRouteRollupAccumulator(
            interval_seconds=60
        )
        route = self._route()
        monkeypatch.setattr(
            aawm_route_logging,
            "aawm_route_rollups_enabled",
            lambda: True,
        )
        monkeypatch.setattr(
            aawm_route_logging,
            "record_aawm_route_rollup",
            lambda **kwargs: accumulator.record(**kwargs),
        )
        monkeypatch.setattr(
            rollup_mod,
            "record_aawm_route_rollup",
            lambda **kwargs: accumulator.record(**kwargs),
        )
        monkeypatch.setattr(
            rollup_mod,
            "emit_aawm_route_status_event",
            MagicMock(),
        )
        failure_kwargs = {
            "litellm_params": {
                "metadata": {
                    aawm_route_logging._AAWM_ROUTE_ROLLUP_CONTEXT_METADATA_KEY: {
                        **route,
                        "reasoning_effort": route["effort"],
                    },
                    "litellm_call_id": "shared-request",
                }
            }
        }

        assert aawm_route_logging.record_aawm_route_rollup_failure(
            failure_kwargs,
            message="direct provider failure",
        )
        _record_auto_agent_alias_route_status_rollup(
            {
                "event_type": "candidate_recovered",
                "candidate_status": "recovered",
                "request_outcome": "recovered",
                "request_identity": "shared-request",
                "selection_reason": "session_affinity",
                "alias_model": "work",
                "model": "gpt-5.3-codex",
                "rollup_group_header_label": route["group_header_label"],
                "incoming_endpoint": route["incoming_endpoint"],
                "outgoing_target": route["outgoing_target"],
                "reasoning_effort_native_value": route["effort"],
            }
        )

        lines = accumulator.flush(force=True)
        assert lines[1].endswith(
            "gpt-5.3-codex(work):high - Turns: 0 [Recovered]"
        )

    def test_recovery_keeps_concurrent_same_subline_exhaustion_visible(self) -> None:
        accumulator = aawm_route_logging.AawmRouteRollupAccumulator(
            interval_seconds=60
        )
        route = self._route()
        exhausted_identity = aawm_route_logging._AawmRouteRollupOriginIdentity(
            litellm_call_id="all-accounts-exhausted"
        )
        recovered_identity = aawm_route_logging._AawmRouteRollupOriginIdentity(
            litellm_call_id="recovered-request"
        )

        accumulator.record(
            **route,
            turns=0,
            status="Exhausted",
            origin_identity=exhausted_identity,
        )
        accumulator.record(
            **route,
            turns=0,
            status="Failed",
            origin_identity=recovered_identity,
        )
        accumulator.record(
            **route,
            turns=0,
            status="Recovered",
            origin_identity=recovered_identity,
        )

        lines = accumulator.flush(force=True)
        assert lines[1].endswith(
            "gpt-5.3-codex(work):high - Turns: 0 [Exhausted]"
        )


# ---------------------------------------------------------------------------
# _auto_agent_alias_route_status_message
# ---------------------------------------------------------------------------


class TestStatusMessage:
    def test_source_error_included(self):
        event = {"source_error": "connection reset"}
        msg = _auto_agent_alias_route_status_message(event)
        assert "source_error=connection reset" in msg

    def test_structured_fields(self):
        event = {
            "failure_class": "timeout",
            "error_type": "ReadTimeout",
            "error_code": "ETIMEDOUT",
            "error_status_code": 504,
            "candidate_status": "cooldown_set",
            "selection_reason": "primary",
        }
        msg = _auto_agent_alias_route_status_message(event)
        assert "failure_class=timeout" in msg
        assert "error_type=ReadTimeout" in msg
        assert "error_code=ETIMEDOUT" in msg
        assert "error_status_code=504" in msg
        assert "candidate_status=cooldown_set" in msg
        assert "selection_reason=primary" in msg

    def test_error_tokens_truncated_to_5(self):
        event = {"error_tokens": [1, 2, 3, 4, 5, 6, 7]}
        msg = _auto_agent_alias_route_status_message(event)
        assert "error_tokens=1,2,3,4,5" in msg
        assert "6" not in msg.split("error_tokens=")[1]

    def test_empty_event_fallback(self):
        msg = _auto_agent_alias_route_status_message({})
        assert msg == "route status changed"


# ---------------------------------------------------------------------------
# _build_auto_agent_alias_rollup_group_header_label
# ---------------------------------------------------------------------------


class TestBuildGroupHeaderLabel:
    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.build_aawm_route_rollup_group_header_label",
    )
    def test_delegates_to_aawm_route_logging(self, mock_build):
        mock_build.return_value = "repo@host"
        result = _build_auto_agent_alias_rollup_group_header_label(
            repository="my/repo",
            client_product_label="Codex/1.0",
            host_name="myhost",
        )
        assert result == "repo@host"
        mock_build.assert_called_once_with(
            repository="my/repo",
            client_product_label="Codex/1.0",
            host_name="myhost",
        )


# ---------------------------------------------------------------------------
# _resolve_auto_agent_alias_route_rollup_group_header_label
# ---------------------------------------------------------------------------


class TestResolveGroupHeaderLabel:
    def test_no_label_returns_none(self):
        assert _resolve_auto_agent_alias_route_rollup_group_header_label({}) is None

    def test_label_with_at_sign_unchanged(self):
        event = {"rollup_group_header_label": "repo@host", "host_name": "other"}
        assert _resolve_auto_agent_alias_route_rollup_group_header_label(event) == "repo@host"

    def test_label_without_host_unchanged(self):
        event = {"rollup_group_header_label": "repo"}
        assert _resolve_auto_agent_alias_route_rollup_group_header_label(event) == "repo"

    def test_label_appends_host(self):
        event = {"rollup_group_header_label": "repo", "host_name": "myhost"}
        assert _resolve_auto_agent_alias_route_rollup_group_header_label(event) == "repo@myhost"


# ---------------------------------------------------------------------------
# _record_auto_agent_alias_route_status_rollup (orchestration)
# ---------------------------------------------------------------------------


class TestRecordRouteStatusRollup:
    def _make_event(self, **overrides: Any) -> dict[str, Any]:
        base: dict[str, Any] = {
            "event_type": "no_candidate_available",
            "alias_model": "basic",
            "model": "gpt-4o",
            "rollup_group_header_label": "myrepo",
            "host_name": "myhost",
            "incoming_endpoint": "/v1/chat/completions",
            "route_family": "codex_opencode_zen_adapter",
        }
        base.update(overrides)
        return base

    @pytest.fixture()
    def accumulator(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> aawm_route_logging.AawmRouteRollupAccumulator:
        accumulator = aawm_route_logging.AawmRouteRollupAccumulator(
            interval_seconds=60
        )
        monkeypatch.setattr(
            rollup_mod,
            "record_aawm_route_rollup",
            lambda **kwargs: accumulator.record(**kwargs),
        )
        return accumulator

    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.emit_aawm_route_status_event",
    )
    def test_display_is_gated_on_native_openai_provider_attempt(
        self,
        mock_emit,
        accumulator: aawm_route_logging.AawmRouteRollupAccumulator,
    ):
        event = self._make_event(
            event_type="candidate_retryable_failure",
            candidate_status="cooldown_set",
            provider="openrouter",
            account_hash="hash-account-1",
            account_display="unmasked@example.com",
            attempted_provider_call=True,
            request_identity="openrouter-call",
        )
        _record_auto_agent_alias_route_status_rollup(event)

        assert mock_emit.call_args.kwargs["model_label"] == "gpt-4o"
        lines = accumulator.flush(force=True)
        assert "unmasked@example.com" not in "\n".join(lines)

        native_event_without_account_hash = self._make_event(
            event_type="candidate_retryable_failure",
            candidate_status="cooldown_set",
            provider="openai",
            account_display="native-without-hash@example.com",
            attempted_provider_call=True,
            request_identity="openai-call-without-account-hash",
        )
        _record_auto_agent_alias_route_status_rollup(
            native_event_without_account_hash
        )

        lines = accumulator.flush(force=True)
        assert "native-without-hash@example.com" not in "\n".join(lines)

    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.emit_aawm_route_status_event",
    )
    def test_display_is_suppressed_before_provider_attempt(
        self,
        mock_emit,
        accumulator: aawm_route_logging.AawmRouteRollupAccumulator,
    ):
        event = self._make_event(
            event_type="candidate_skipped_cooldown",
            candidate_status="skipped_cooldown",
            provider="codex",
            account_hash="hash-account-1",
            account_display="a*@example.com",
            attempted_provider_call=False,
            request_identity="skipped-call",
        )
        _record_auto_agent_alias_route_status_rollup(event)

        lines = accumulator.flush(force=True)
        assert lines[1].startswith(" - gpt-4o(basic):none")
        assert "a*@example.com" not in lines[1]

    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.record_aawm_route_rollup",
    )
    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.emit_aawm_route_status_event",
    )
    def test_full_happy_path(self, mock_emit, mock_record):
        event = self._make_event()
        _record_auto_agent_alias_route_status_rollup(event)

        mock_emit.assert_called_once_with(
            alias_model="basic",
            model_label="gpt-4o",
            status="Exhausted",
            message="route status changed",
        )
        mock_record.assert_called_once_with(
            group_header_label="myrepo@myhost",
            incoming_endpoint="/v1/chat/completions",
            outgoing_target="opencode.ai/zen/v1/chat/completions",
            model_label="gpt-4o(basic)",
            effort="none",
            turns=0,
            status="Exhausted",
            message=None,
        )

    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.record_aawm_route_rollup",
    )
    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.emit_aawm_route_status_event",
    )
    def test_status_none_omits_all(self, mock_emit, mock_record):
        event = self._make_event(event_type="selection", candidate_status="ok")
        _record_auto_agent_alias_route_status_rollup(event)
        mock_emit.assert_not_called()
        mock_record.assert_not_called()

    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.record_aawm_route_rollup",
    )
    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.emit_aawm_route_status_event",
    )
    def test_no_model_labels_omits_all(self, mock_emit, mock_record):
        event = self._make_event(model=None, alias_model=None)
        _record_auto_agent_alias_route_status_rollup(event)
        mock_emit.assert_not_called()
        mock_record.assert_not_called()

    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.record_aawm_route_rollup",
    )
    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.emit_aawm_route_status_event",
    )
    def test_no_group_header_skips_record_but_emits(self, mock_emit, mock_record):
        event = self._make_event(rollup_group_header_label=None)
        _record_auto_agent_alias_route_status_rollup(event)
        mock_emit.assert_called_once()
        mock_record.assert_not_called()

    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.record_aawm_route_rollup",
    )
    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.emit_aawm_route_status_event",
    )
    def test_no_incoming_endpoint_skips_record_but_emits(self, mock_emit, mock_record):
        event = self._make_event(incoming_endpoint=None)
        _record_auto_agent_alias_route_status_rollup(event)
        mock_emit.assert_called_once()
        mock_record.assert_not_called()

    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.record_aawm_route_rollup",
    )
    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.emit_aawm_route_status_event",
    )
    def test_candidates_expand_model_labels(self, mock_emit, mock_record):
        event = self._make_event(
            candidates=[
                {"model": "claude-sonnet-4-20250514"},
                {"model": "gpt-4o"},  # duplicate of primary
                {"model": "grok-4"},
            ],
        )
        _record_auto_agent_alias_route_status_rollup(event)

        # 3 unique labels: gpt-4o(alias), claude-sonnet(alias), grok-4(alias)
        assert mock_emit.call_count == 3
        assert mock_record.call_count == 3

        emitted_labels = [c.kwargs["model_label"] for c in mock_emit.call_args_list]
        assert emitted_labels == ["gpt-4o", "claude-sonnet-4-20250514", "grok-4"]

    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.emit_aawm_route_status_event",
    )
    def test_terminal_inventory_keeps_candidate_local_attribution(
        self,
        mock_emit,
        accumulator: aawm_route_logging.AawmRouteRollupAccumulator,
    ):
        event = self._make_event(
            model="cursor",
            provider="cursor",
            route_family="codex_cursor_agent_aiserver_adapter",
            source_error="Cursor continuation cannot be replayed",
            failure_class="candidate_deterministically_ineligible",
            candidates=[
                {
                    "provider": "cursor",
                    "model": "cursor",
                    "route_family": "codex_cursor_agent_aiserver_adapter",
                    "terminal_disposition": "attempted",
                    "outcome": "candidate_ineligible_no_cooldown",
                },
                {
                    "provider": "alibaba_token_plan",
                    "model": "alibaba",
                    "route_family": "codex_alibaba_chat_completions_adapter",
                    "terminal_disposition": "skipped",
                    "reason": "not_reached_before_terminal",
                },
                {
                    "provider": "zai",
                    "model": "zai",
                    "route_family": "codex_zai_coding_plan_chat_completions_adapter",
                    "terminal_disposition": "skipped",
                    "reason": "not_reached_before_terminal",
                },
            ],
            attempts=[
                {
                    "provider": "cursor",
                    "model": "cursor",
                    "route_family": "codex_cursor_agent_aiserver_adapter",
                    "status": "candidate_ineligible_no_cooldown",
                    "candidate_status": "ineligible",
                    "failure_class": "candidate_deterministically_ineligible",
                    "source_error": "Cursor continuation cannot be replayed",
                    "attempted_provider_call": False,
                }
            ],
        )

        assert _auto_agent_alias_route_rollup_status(event) == "Exhausted"
        _record_auto_agent_alias_route_status_rollup(event)

        mock_emit.assert_called_once_with(
            alias_model="basic",
            model_label="cursor",
            status="Ineligible",
            message=(
                "source_error=Cursor continuation cannot be replayed; "
                "failure_class=candidate_deterministically_ineligible; "
                "candidate_status=ineligible"
            ),
        )
        lines = accumulator.flush(force=True)
        assert lines[1:] == [
            " - cursor(basic):none - Turns: 0 "
            "[Cursor continuation cannot be replayed] [Ineligible]",
            " - Request: [Exhausted]",
        ]
        assert sum(line.startswith(" - cursor(basic)") for line in lines) == 1
        assert not any(line.startswith(" - alibaba(basic)") for line in lines)
        assert not any(line.startswith(" - zai(basic)") for line in lines)
        assert lines.count(" - Request: [Exhausted]") == 1

    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.emit_aawm_route_status_event",
    )
    def test_nous_ineligible_keeps_nous_target_not_nvidia_event_target(
        self,
        mock_emit,
        accumulator: aawm_route_logging.AawmRouteRollupAccumulator,
    ):
        nous_error = (
            "Nous auto-agent candidate is incompatible with the requested "
            "Codex contract for the selected model."
        )
        event = self._make_event(
            alias_model="basic",
            incoming_endpoint="/openai_passthrough/v1/responses",
            model="nvidia/moonshotai/kimi-k3",
            provider="nvidia",
            route_family="codex_nvidia_completion_adapter",
            event_type="candidate_retryable_failure",
            source_error=nous_error,
            failure_class="candidate_deterministically_ineligible",
            candidates=[
                {
                    "provider": "nous",
                    "model": "nous/meituan/longcat-2.0:free",
                    "route_family": "codex_nous_chat_completions_adapter",
                    "terminal_disposition": "attempted",
                    "attempted_provider_call": False,
                    "candidate_status": "ineligible",
                    "ineligibility_reason": "contract_incompatible",
                    "failure_class": "candidate_deterministically_ineligible",
                    "source_error": nous_error,
                },
                {
                    "provider": "nvidia",
                    "model": "nvidia/moonshotai/kimi-k3",
                    "route_family": "codex_nvidia_completion_adapter",
                    "terminal_disposition": "attempted",
                    "attempted_provider_call": True,
                    "status": "ok",
                },
            ],
            attempts=[
                {
                    "provider": "nous",
                    "model": "nous/meituan/longcat-2.0:free",
                    "route_family": "codex_nous_chat_completions_adapter",
                    "status": "candidate_ineligible_no_cooldown",
                    "candidate_status": "ineligible",
                    "ineligibility_reason": "contract_incompatible",
                    "failure_class": "candidate_deterministically_ineligible",
                    "source_error": nous_error,
                    "attempted_provider_call": False,
                }
            ],
        )
        _record_auto_agent_alias_route_status_rollup(event)
        lines = accumulator.flush(force=True)
        rendered = "\n".join(lines)
        assert "integrate.api.nvidia.com" not in rendered
        assert (
            " - nous/meituan/longcat-2.0:free(basic):none - Turns: 0 "
            f"[{nous_error}] [Ineligible] -> "
            "inference-api.nousresearch.com/v1/chat/completions"
        ) in lines
        assert not any(
            line.startswith(" - nvidia/moonshotai/kimi-k3") and "[Ineligible]" in line
            for line in lines
        )

    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.emit_aawm_route_status_event",
    )
    def test_terminal_inventory_with_only_unreached_candidates_renders_request_only(
        self,
        mock_emit,
        accumulator: aawm_route_logging.AawmRouteRollupAccumulator,
    ):
        event = self._make_event(
            model="cursor",
            provider="cursor",
            route_family="codex_cursor_agent_aiserver_adapter",
            candidates=[
                {
                    "provider": "alibaba_token_plan",
                    "model": "alibaba",
                    "route_family": "codex_alibaba_chat_completions_adapter",
                    "terminal_disposition": "skipped",
                    "attempted_provider_call": False,
                    "reason": "not_reached_before_terminal",
                },
                {
                    "provider": "zai",
                    "model": "zai",
                    "route_family": "codex_zai_coding_plan_chat_completions_adapter",
                    "terminal_disposition": "skipped",
                    "attempted_provider_call": False,
                    "reason": "not_reached_before_terminal",
                },
            ],
        )

        assert _auto_agent_alias_route_rollup_status(event) == "Exhausted"
        _record_auto_agent_alias_route_status_rollup(event)

        mock_emit.assert_not_called()
        lines = accumulator.flush(force=True)
        assert lines[1:] == [" - Request: [Exhausted]"]
        assert not any(line.startswith(" - alibaba(basic)") for line in lines)
        assert not any(line.startswith(" - zai(basic)") for line in lines)
        assert lines.count(" - Request: [Exhausted]") == 1

    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.record_aawm_route_rollup",
    )
    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.emit_aawm_route_status_event",
    )
    def test_multiple_attempts_preserve_order_and_deduplicate_inventory(
        self,
        mock_emit,
        mock_record,
    ):
        event = self._make_event(
            candidates=[
                {
                    "provider": "cursor",
                    "model": "cursor",
                    "route_family": "codex_cursor_agent_aiserver_adapter",
                    "terminal_disposition": "attempted",
                    "outcome": "retryable_no_cooldown",
                },
                {
                    "provider": "alibaba_token_plan",
                    "model": "alibaba",
                    "route_family": "codex_alibaba_chat_completions_adapter",
                    "terminal_disposition": "attempted",
                    "outcome": "cooldown_set",
                },
                {
                    "provider": "zai",
                    "model": "zai",
                    "route_family": "codex_zai_coding_plan_chat_completions_adapter",
                    "terminal_disposition": "skipped",
                    "reason": "not_reached_before_terminal",
                },
            ],
            attempts=[
                {
                    "provider": "cursor",
                    "model": "cursor",
                    "route_family": "codex_cursor_agent_aiserver_adapter",
                    "status": "retryable_no_cooldown",
                    "failure_class": "provider_error",
                    "error_status_code": 503,
                    "source_error": "Cursor failed",
                    "attempted_provider_call": True,
                },
                {
                    "provider": "alibaba_token_plan",
                    "model": "alibaba",
                    "route_family": "codex_alibaba_chat_completions_adapter",
                    "status": "cooldown_set",
                    "failure_class": "capacity_exhausted",
                    "source_error": "Alibaba failed",
                    "attempted_provider_call": True,
                },
                {
                    "provider": "cursor",
                    "model": "cursor",
                    "route_family": "codex_cursor_agent_aiserver_adapter",
                    "status": "retryable_no_cooldown",
                    "failure_class": "provider_error",
                    "error_status_code": 503,
                    "source_error": "Cursor failed again",
                    "attempted_provider_call": True,
                },
            ],
        )

        _record_auto_agent_alias_route_status_rollup(event)

        assert [
            call.kwargs["model_label"] for call in mock_emit.call_args_list
        ] == ["cursor", "alibaba"]
        assert [
            call.kwargs["status"] for call in mock_emit.call_args_list
        ] == ["Failed", "Cooling Down"]
        records = {
            call.kwargs["model_label"]: call.kwargs for call in mock_record.call_args_list
        }
        assert list(records) == ["cursor(basic)", "alibaba(basic)"]
        assert records["cursor(basic)"]["message"] == "Cursor failed again"
        assert records["alibaba(basic)"]["message"] == "Alibaba failed"

    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.record_aawm_route_rollup",
    )
    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.emit_aawm_route_status_event",
    )
    def test_outgoing_target_explicit_overrides_route_family(self, mock_emit, mock_record):
        event = self._make_event(outgoing_target="custom.endpoint/v1")
        _record_auto_agent_alias_route_status_rollup(event)
        assert mock_record.call_args.kwargs["outgoing_target"] == "custom.endpoint/v1"

    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.record_aawm_route_rollup",
    )
    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.emit_aawm_route_status_event",
    )
    def test_outgoing_target_fallback_candidate_selection(self, mock_emit, mock_record):
        event = self._make_event(route_family=None, outgoing_target=None)
        _record_auto_agent_alias_route_status_rollup(event)
        assert mock_record.call_args.kwargs["outgoing_target"] == "candidate_selection"

    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.record_aawm_route_rollup",
    )
    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.emit_aawm_route_status_event",
    )
    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup._auto_agent_alias_route_rollup_status",
        return_value="Recovered",
    )
    def test_zero_turn_recovered_status_rollup(self, mock_status, mock_emit, mock_record):
        event = self._make_event()
        _record_auto_agent_alias_route_status_rollup(event)
        assert mock_record.call_args.kwargs["turns"] == 0
        assert mock_record.call_args.kwargs["status"] == "Recovered"
        mock_emit.assert_called_once_with(
            alias_model="basic",
            model_label="gpt-4o",
            status="Recovered",
            message="route status changed",
        )
        assert mock_status.call_count == 1

    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.record_aawm_route_rollup",
    )
    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.emit_aawm_route_status_event",
    )
    def test_routine_oauth_failover_recovery_skips_only_standalone_status(
        self,
        mock_emit,
        mock_record,
    ):
        event = self._make_event(
            event_type="candidate_recovered",
            candidate_status="recovered",
            request_outcome="recovered",
            request_identity="routine-recovery",
            selection_reason="codex_oauth_account_failover",
        )
        _record_auto_agent_alias_route_status_rollup(event)

        mock_emit.assert_not_called()
        mock_record.assert_called_once()
        assert mock_record.call_args.kwargs["status"] == "Recovered"
        assert (
            mock_record.call_args.kwargs["origin_identity"].litellm_call_id
            == "routine-recovery"
        )

    def test_recovery_status_emit_negative_controls(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        cases = [
            ("http_409", {"error_status_code": 409}, "Recovered"),
            (
                "provider_error",
                {"source_error": "provider rejected request"},
                "Recovered",
            ),
            ("redispatch", {"redispatch_required": True}, "Recovered"),
            (
                "non_routine_recovery",
                {"selection_reason": "session_affinity"},
                "Recovered",
            ),
            (
                "failure",
                {
                    "event_type": "candidate_retryable_failure",
                    "candidate_status": "retryable_no_cooldown",
                    "request_outcome": "failed",
                    "failure_class": "provider_error",
                    "error_status_code": 503,
                    "cooldown_scope": "none",
                },
                "Failed",
            ),
            (
                "exhaustion",
                {
                    "event_type": "no_candidate_available",
                    "candidate_status": "exhausted",
                    "request_outcome": "failed",
                },
                "Exhausted",
            ),
        ]
        for name, overrides, expected_status in cases:
            mock_emit = MagicMock()
            mock_record = MagicMock()
            monkeypatch.setattr(
                rollup_mod,
                "emit_aawm_route_status_event",
                mock_emit,
            )
            monkeypatch.setattr(
                rollup_mod,
                "record_aawm_route_rollup",
                mock_record,
            )
            event = self._make_event(
                event_type="candidate_recovered",
                candidate_status="recovered",
                request_outcome="recovered",
                request_identity=f"{name}-request",
                selection_reason="codex_oauth_account_failover",
            )
            event.update(overrides)

            _record_auto_agent_alias_route_status_rollup(event)

            mock_emit.assert_called_once()
            mock_record.assert_called_once()
            assert mock_emit.call_args.kwargs["status"] == expected_status, name
            assert mock_record.call_args.kwargs["status"] == expected_status, name

    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.record_aawm_route_rollup",
    )
    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.emit_aawm_route_status_event",
    )
    def test_source_error_in_record_message(self, mock_emit, mock_record):
        event = self._make_event(source_error="upstream 502")
        _record_auto_agent_alias_route_status_rollup(event)
        assert mock_record.call_args.kwargs["message"] == "upstream 502"

    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.record_aawm_route_rollup",
    )
    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.emit_aawm_route_status_event",
    )
    def test_turns_always_zero(self, mock_emit, mock_record):
        event = self._make_event()
        _record_auto_agent_alias_route_status_rollup(event)
        assert mock_record.call_args.kwargs["turns"] == 0

    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.record_aawm_route_rollup",
    )
    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.emit_aawm_route_status_event",
    )
    def test_candidate_model_same_as_alias_not_suffixed(self, mock_emit, mock_record):
        event = self._make_event(
            model=None,
            alias_model="gpt-4o",
            candidates=[{"model": "gpt-4o"}],
        )
        _record_auto_agent_alias_route_status_rollup(event)
        # model == alias_model so no suffix
        recorded_labels = [c.kwargs["model_label"] for c in mock_record.call_args_list]
        assert recorded_labels == ["gpt-4o"]

    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.record_aawm_route_rollup",
    )
    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.emit_aawm_route_status_event",
    )
    def test_non_dict_candidates_skipped(self, mock_emit, mock_record):
        event = self._make_event(candidates=["not-a-dict", 42, None])
        _record_auto_agent_alias_route_status_rollup(event)
        # Only primary model label
        assert mock_emit.call_count == 1
        assert mock_record.call_count == 1


    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.record_aawm_route_rollup",
    )
    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.emit_aawm_route_status_event",
    )
    def test_native_effort_passed_to_zero_turn_rollup(self, mock_emit, mock_record):
        event = self._make_event(reasoning_effort_native_value="high")
        _record_auto_agent_alias_route_status_rollup(event)

        mock_emit.assert_called_once_with(
            alias_model="basic",
            model_label="gpt-4o",
            status="Exhausted",
            message="route status changed",
        )
        mock_record.assert_called_once_with(
            group_header_label="myrepo@myhost",
            incoming_endpoint="/v1/chat/completions",
            outgoing_target="opencode.ai/zen/v1/chat/completions",
            model_label="gpt-4o(basic)",
            effort="high",
            turns=0,
            status="Exhausted",
            message=None,
        )

    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.record_aawm_route_rollup",
    )
    @patch(
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup.emit_aawm_route_status_event",
    )
    def test_absent_native_effort_renders_none(self, mock_emit, mock_record):
        event = self._make_event()
        assert "reasoning_effort_native_value" not in event
        _record_auto_agent_alias_route_status_rollup(event)

        # Immediate non-rollup status-line shape is unchanged (no effort kw).
        mock_emit.assert_called_once_with(
            alias_model="basic",
            model_label="gpt-4o",
            status="Exhausted",
            message="route status changed",
        )
        assert mock_record.call_args.kwargs["effort"] == "none"
        assert mock_record.call_args.kwargs["turns"] == 0

    def test_sota_xai_rollup_renders_production_label_and_xhigh_effort(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """XAI-008: production audit data renders the exact rollup label."""
        accumulator = aawm_route_logging.AawmRouteRollupAccumulator(
            interval_seconds=60
        )
        mock_emit = MagicMock()
        monkeypatch.setattr(
            rollup_mod,
            "record_aawm_route_rollup",
            lambda **kwargs: accumulator.record(**kwargs),
        )
        monkeypatch.setattr(
            rollup_mod,
            "emit_aawm_route_status_event",
            mock_emit,
        )
        event = self._make_event(
            alias_model="sota-xai",
            provider="xai",
            model="oa_xai/grok-4.6",
            route_family="codex_xai_oauth_responses_adapter",
            reasoning_effort_native_value="xhigh",
            lane_key="xai:oa_xai/grok-4.6:production",
            request_outcome="recovered",
        )
        _record_auto_agent_alias_route_status_rollup(event)

        assert event["model"] == "oa_xai/grok-4.6"
        assert event["lane_key"] == "xai:oa_xai/grok-4.6:production"
        mock_emit.assert_called_once_with(
            alias_model="sota-xai",
            model_label="grok-4.6",
            status="Exhausted",
            message="route status changed",
        )
        lines = accumulator.flush(force=True)
        assert (
            lines[1].split(" - Turns:", maxsplit=1)[0]
            == " - grok-4.6(sota-xai):xhigh"
        )
        assert "[Exhausted]" in lines[1]

    def test_attempted_account_rendering_and_retries_aggregate(self) -> None:
        accumulator = aawm_route_logging.AawmRouteRollupAccumulator(
            interval_seconds=60
        )
        common = {
            "group_header_label": "repo",
            "incoming_endpoint": "/v1/responses",
            "outgoing_target": "chatgpt.com/backend-api/codex/responses",
            "model_label": "gpt-5.6-sol",
            "effort": "none",
            "turns": 0,
        }

        accumulator.record(
            **common,
            status="Failed",
            origin_identity=aawm_route_logging._AawmRouteRollupOriginIdentity(
                litellm_call_id="call-1",
                account_identity="hash-account-1",
                account_display="a*@example.com",
            ),
        )
        accumulator.record(
            **common,
            status="Failed",
            origin_identity=aawm_route_logging._AawmRouteRollupOriginIdentity(
                litellm_call_id="call-2",
                account_identity="hash-account-2",
                account_display="b*@example.com",
            ),
        )
        accumulator.record(
            **common,
            status="Recovered",
            origin_identity=aawm_route_logging._AawmRouteRollupOriginIdentity(
                litellm_call_id="call-1",
                account_identity="hash-account-1",
                account_display="a*@example.com",
            ),
        )

        lines = accumulator.flush(force=True)
        assert " - gpt-5.6-sol (a*@example.com):none" in lines[1]
        assert " - gpt-5.6-sol (b*@example.com):none" in lines[2]
        assert "[Recovered]" in lines[1]
        assert "[Failed]" in lines[2]
        assert " - Request: [Failed]" in lines
        assert " - Request: [Recovered]" not in lines

    def test_pending_openai_failover_records_failed_account_then_recovery(
        self,
        accumulator: aawm_route_logging.AawmRouteRollupAccumulator,
    ) -> None:
        common = {
            "event_type": "candidate_retryable_failure",
            "alias_model": "basic",
            "model": "gpt-5.6-sol",
            "rollup_group_header_label": "repo",
            "host_name": "host",
            "incoming_endpoint": "/v1/responses",
            "route_family": "codex_responses",
            "provider": "openai",
            "account_hash": "hash-account-1",
            "account_display": "a*@example.com",
            "attempted_provider_call": True,
            "request_identity": "request-1",
            "request_outcome": "pending_failover",
            "account_failover_planned": True,
            "failure_class": "usage_limit_reached",
            "error_status_code": 429,
        }

        pending_status = _auto_agent_alias_route_rollup_status(common)
        assert pending_status == "Failed"
        assert _should_emit_auto_agent_alias_route_status_event(
            common,
            status=pending_status,
        ) is False
        rollup_mod._record_auto_agent_alias_route_status_rollup(common)

        recovered = dict(common)
        recovered.update(
            {
                "event_type": "candidate_recovered",
                "candidate_status": "recovered",
                "request_outcome": "recovered",
                "account_hash": "hash-account-2",
                "account_display": "b*@example.com",
                "failure_class": None,
                "error_status_code": None,
                "account_failover_planned": False,
            }
        )
        rollup_mod._record_auto_agent_alias_route_status_rollup(recovered)

        lines = accumulator.flush(force=True)
        assert " - gpt-5.6-sol(basic) (a*@example.com):none" in lines[1]
        assert "[Failed]" in lines[1]
        assert " - gpt-5.6-sol(basic) (b*@example.com):none" in lines[2]
        assert "[Recovered]" in lines[2]
        assert " - Request: [Recovered]" in lines

    def test_one_attempted_account_renders_one_account_line(self) -> None:
        accumulator = aawm_route_logging.AawmRouteRollupAccumulator(
            interval_seconds=60
        )
        accumulator.record(
            group_header_label="repo",
            incoming_endpoint="/v1/responses",
            outgoing_target="chatgpt.com/backend-api/codex/responses",
            model_label="gpt-5.6-sol",
            effort="none",
            turns=1,
            status="Recovered",
            origin_identity=aawm_route_logging._AawmRouteRollupOriginIdentity(
                litellm_call_id="one-account-call",
                account_identity="hash-account-1",
                account_display="a*@example.com",
            ),
        )

        lines = accumulator.flush(force=True)
        account_lines = [
            line for line in lines if line.startswith(" - gpt-5.6-sol")
        ]
        assert account_lines == [
            " - gpt-5.6-sol (a*@example.com):none - Turns: 1 [Recovered]"
        ]
        assert " - Request: [Recovered]" in lines

    def test_skipped_account_has_no_rendered_account_display(self) -> None:
        accumulator = aawm_route_logging.AawmRouteRollupAccumulator(
            interval_seconds=60
        )
        accumulator.record(
            group_header_label="repo",
            incoming_endpoint="/v1/responses",
            outgoing_target="candidate_selection",
            model_label="gpt-5.6-sol",
            effort="none",
            turns=0,
            status="Failed",
            origin_identity=aawm_route_logging._AawmRouteRollupOriginIdentity(
                litellm_call_id="call-skipped",
                account_identity=None,
                account_display="must-not-render@example.com",
            ),
        )

        lines = accumulator.flush(force=True)
        assert lines[1].startswith(" - gpt-5.6-sol:none")

    def test_full_login_email_renders_only_for_mapped_account_hash(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path,
    ) -> None:
        runtime_dir = tmp_path / "runtime" / "litellm-alpha"
        runtime_dir.mkdir(parents=True)
        (runtime_dir / "codex_oauth_account_display.json").write_text(
            json.dumps(
                {
                    "000000000001": "first.login@example.com",
                    "000000000002": "second.login@example.com",
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setenv("LITELLM_AAWM_ERROR_LOG_DIR", str(tmp_path))
        monkeypatch.setenv("AAWM_LITELLM_ENVIRONMENT", "litellm-alpha")
        monkeypatch.setattr(
            aawm_route_logging,
            "_aawm_route_rollup_account_display",
            None,
        )
        accumulator = aawm_route_logging.AawmRouteRollupAccumulator(
            interval_seconds=60
        )
        common = {
            "group_header_label": "repo",
            "incoming_endpoint": "/v1/responses",
            "outgoing_target": "chatgpt.com/backend-api/codex/responses",
            "model_label": "gpt-5.6-sol",
            "effort": "none",
            "turns": 0,
        }
        accumulator.record(
            **common,
            status="Failed",
            origin_identity=aawm_route_logging._AawmRouteRollupOriginIdentity(
                litellm_call_id="call-1",
                account_identity="000000000001",
                account_display="OpenAI-account(redacted)",
            ),
        )
        accumulator.record(
            **common,
            status="Recovered",
            origin_identity=aawm_route_logging._AawmRouteRollupOriginIdentity(
                litellm_call_id="call-2",
                account_identity="000000000002",
                account_display="OpenAI-account(redacted)",
            ),
        )

        lines = accumulator.flush(force=True)
        assert " - gpt-5.6-sol (first.login@example.com):none" in lines[1]
        assert " - gpt-5.6-sol (second.login@example.com):none" in lines[2]
        assert "OpenAI-account(redacted)" not in "\n".join(lines)

    def test_unmapped_hash_keeps_masked_display_without_display_map(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path,
    ) -> None:
        monkeypatch.setenv("LITELLM_AAWM_ERROR_LOG_DIR", str(tmp_path))
        monkeypatch.setenv("AAWM_LITELLM_ENVIRONMENT", "litellm-alpha")
        monkeypatch.setattr(
            aawm_route_logging,
            "_aawm_route_rollup_account_display",
            None,
        )
        accumulator = aawm_route_logging.AawmRouteRollupAccumulator(
            interval_seconds=60
        )
        accumulator.record(
            group_header_label="repo",
            incoming_endpoint="/v1/responses",
            outgoing_target="chatgpt.com/backend-api/codex/responses",
            model_label="gpt-5.6-sol",
            effort="none",
            turns=1,
            status="Recovered",
            origin_identity=aawm_route_logging._AawmRouteRollupOriginIdentity(
                litellm_call_id="call-1",
                account_identity="000000000009",
                account_display="OpenAI-account(redacted)",
            ),
        )

        lines = accumulator.flush(force=True)
        assert (
            " - gpt-5.6-sol (OpenAI-account(redacted)):none - Turns: 1 [Recovered]"
            in lines
        )

    def test_request_failure_is_not_hidden_by_unrelated_recovery(self) -> None:
        accumulator = aawm_route_logging.AawmRouteRollupAccumulator(
            interval_seconds=60
        )
        common = {
            "group_header_label": "repo",
            "incoming_endpoint": "/v1/responses",
            "outgoing_target": "chatgpt.com/backend-api/codex/responses",
            "model_label": "gpt-5.6-sol",
            "effort": "none",
            "turns": 0,
        }
        identities = {
            "failed": aawm_route_logging._AawmRouteRollupOriginIdentity(
                litellm_call_id="failed-call",
                account_identity="hash-account-a",
                account_display="a*@example.com",
            ),
            "recovered": aawm_route_logging._AawmRouteRollupOriginIdentity(
                litellm_call_id="recovered-call",
                account_identity="hash-account-b",
                account_display="b*@example.com",
            ),
        }

        accumulator.record(
            **common,
            status="Recovered",
            origin_identity=identities["recovered"],
        )
        accumulator.record(
            **common,
            status="Failed",
            origin_identity=identities["failed"],
        )

        lines = accumulator.flush(force=True)
        assert " - gpt-5.6-sol (b*@example.com):none" in lines[1]
        assert " - gpt-5.6-sol (a*@example.com):none" in lines[2]
        assert "[Recovered]" in lines[1]
        assert "[Failed]" in lines[2]
        assert " - Request: [Failed]" in lines
        assert " - Request: [Recovered]" not in lines

        reverse_accumulator = aawm_route_logging.AawmRouteRollupAccumulator(
            interval_seconds=60
        )
        reverse_accumulator.record(
            **common,
            status="Failed",
            origin_identity=identities["failed"],
        )
        reverse_accumulator.record(
            **common,
            status="Recovered",
            origin_identity=identities["recovered"],
        )

        reverse_lines = reverse_accumulator.flush(force=True)
        assert " - Request: [Failed]" in reverse_lines
        assert " - Request: [Recovered]" not in reverse_lines


# ---------------------------------------------------------------------------
# install() host binding
# ---------------------------------------------------------------------------


class TestInstallHostBinding:
    def test_installed_host_record_status_rollup_resolves_normalize_effort(self):
        """Host-bound rollup must resolve the normalizer without NameError."""
        mock_emit = MagicMock()
        mock_record = MagicMock()
        host: dict[str, Any] = {
            "_clean_codex_auth_value": rollup_mod._clean_codex_auth_value,
            "_CODEX_AUTO_AGENT_NATIVE_PROVIDER": (
                rollup_mod._CODEX_AUTO_AGENT_NATIVE_PROVIDER
            ),
            "emit_aawm_route_status_event": mock_emit,
            "record_aawm_route_rollup": mock_record,
            "build_aawm_route_rollup_group_header_label": MagicMock(
                return_value="myrepo@myhost"
            ),
        }
        assert "_normalize_aawm_route_log_reasoning_effort" not in host

        rollup_mod.install(host)

        assert host.get("_normalize_aawm_route_log_reasoning_effort") is (
            rollup_mod._normalize_aawm_route_log_reasoning_effort
        )

        event = {
            "event_type": "no_candidate_available",
            "alias_model": "basic",
            "model": "gpt-4o",
            "rollup_group_header_label": "myrepo",
            "host_name": "myhost",
            "incoming_endpoint": "/v1/chat/completions",
            "route_family": "codex_opencode_zen_adapter",
        }
        host["_record_auto_agent_alias_route_status_rollup"](event)

        mock_emit.assert_called_once()
        mock_record.assert_called_once()
        assert mock_record.call_args.kwargs["effort"] == "none"
        assert mock_record.call_args.kwargs["turns"] == 0


# ---------------------------------------------------------------------------
# Signature pinning
# ---------------------------------------------------------------------------


class TestSignaturePinning:
    def test_configure_rollup_runtime_accepts_keyword_only(self):
        import inspect

        sig = inspect.signature(configure_rollup_runtime)
        params = list(sig.parameters.values())
        assert all(p.kind == inspect.Parameter.KEYWORD_ONLY for p in params)
        assert "get_access_log_target_label" in sig.parameters

    def test_resolve_outgoing_target_keyword_only(self):
        import inspect

        sig = inspect.signature(_resolve_auto_agent_alias_route_rollup_outgoing_target)
        params = list(sig.parameters.values())
        assert all(p.kind == inspect.Parameter.KEYWORD_ONLY for p in params)
        assert "route_family" in sig.parameters
        assert "target_url" in sig.parameters

    def test_build_group_header_keyword_only(self):
        import inspect

        sig = inspect.signature(_build_auto_agent_alias_rollup_group_header_label)
        params = list(sig.parameters.values())
        assert all(p.kind == inspect.Parameter.KEYWORD_ONLY for p in params)
        assert set(sig.parameters.keys()) == {"repository", "client_product_label", "host_name"}

    def test_record_rollup_is_sync(self):
        import inspect

        assert not inspect.iscoroutinefunction(_record_auto_agent_alias_route_status_rollup)

    def test_status_functions_are_sync(self):
        import inspect

        for fn in (
            _auto_agent_alias_route_rollup_status,
            _auto_agent_alias_model_rollup_label,
            _auto_agent_alias_route_status_message,
            _resolve_auto_agent_alias_route_rollup_group_header_label,
        ):
            assert not inspect.iscoroutinefunction(fn)


def _retry_metadata(*, success: bool) -> dict[str, Any]:
    return {
        "litellm_call_id": "retry-call-1",
        "aawm_route_rollup_context": {
            "group_header_label": "repo",
            "incoming_endpoint": "/v1/responses",
            "outgoing_target": "chatgpt.com/backend-api/codex/responses",
            "model_label": "gpt-6-astra",
            "reasoning_effort": "xhigh",
        },
        "aawm_openai_retry_logical_count": 3 if success else 5,
        "aawm_openai_retry_elapsed_wait_seconds": 12.0 if success else 120.0,
        "aawm_openai_retry_failed_attempt_seconds": 4.5,
        "aawm_openai_retry_scheduled_wait_seconds": 90.0,
        "aawm_openai_retry_reasons": ["Capacity", "Stream interruption"],
    }


def test_recovered_retry_rollup_shows_measured_wait_not_failed_attempt_time():
    metadata = _retry_metadata(success=True)
    kwargs = {"litellm_params": {"metadata": metadata}}
    accumulator = aawm_route_logging.AawmRouteRollupAccumulator(interval_seconds=60)
    with patch.object(
        aawm_route_logging,
        "_get_or_replace_aawm_route_rollup_accumulator_locked",
        return_value=accumulator,
    ), patch.object(aawm_route_logging, "aawm_route_rollups_enabled", return_value=True):
        aawm_route_logging.record_aawm_route_rollup_turn(kwargs)
        aawm_route_logging.record_aawm_route_rollup_turn(kwargs)
    stored = next(iter(next(iter(accumulator._groups.values())).sublines.values()))
    assert stored.retry_logical_count == 3
    assert stored.retry_failed_attempt_seconds == 4.5
    lines = accumulator.flush(force=True)
    rendered = next(line for line in lines if "gpt-6-astra" in line)
    assert (
        "Turns: 1 [Retry (Capacity, Stream interruption): 3 | Elapsed Wait: 12 seconds]"
        in rendered
    )
    assert "4.5" not in rendered
    assert "90" not in rendered
    with patch.object(aawm_route_logging, "json_logs", False):
        colored = aawm_route_logging._colorize_aawm_route_rollup_line(rendered)
    assert f"{aawm_route_logging._AAWM_ROUTE_ROLLUP_GREEN}Retry" in colored
    assert colored.startswith(" - gpt-6-astra")


def test_failed_retry_rollup_colors_only_the_retry_word_red():
    metadata = _retry_metadata(success=False)
    kwargs = {"litellm_params": {"metadata": metadata}}
    accumulator = aawm_route_logging.AawmRouteRollupAccumulator(interval_seconds=60)
    with patch.object(
        aawm_route_logging,
        "_get_or_replace_aawm_route_rollup_accumulator_locked",
        return_value=accumulator,
    ), patch.object(aawm_route_logging, "aawm_route_rollups_enabled", return_value=True):
        aawm_route_logging.record_aawm_route_rollup_failure(
            kwargs,
            message=None,
            status="Failed",
        )
    lines = accumulator.flush(force=True)
    rendered = next(line for line in lines if "gpt-6-astra" in line)
    assert (
        "Turns: 0 [Retry (Capacity, Stream interruption): 5 | Elapsed Wait: 2 minutes]"
        in rendered
    )
    with patch.object(aawm_route_logging, "json_logs", False):
        colored = aawm_route_logging._colorize_aawm_route_rollup_line(rendered)
    assert colored.startswith(" - gpt-6-astra")
    assert f"{aawm_route_logging._AAWM_ROUTE_ROLLUP_RED}Retry" in colored
    assert not colored.startswith(aawm_route_logging._AAWM_ROUTE_ROLLUP_RED)
