"""Module-local tests for Wave 5B selection.py extraction.

Drives the new module directly with fresh state/dependency stubs.
Does NOT import llm_passthrough_endpoints at module scope.
"""

from __future__ import annotations

import json
import sys
import time
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, Iterator, Optional
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import HTTPException, Request

from litellm.llms.alibaba_token_plan.chat.transformation import (
    alibaba_token_plan_account_quota_cooldown_key,
    subscription_identity_for_candidate,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing import selection
from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
    codex_quota_balance,
    cooldown_state,
    durable,
    lane_keys,
    state as state_module,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.policy import (
    CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_ACCOUNT_QUOTA_COOLDOWN_KEY,
    CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_LANE_KEY,
    CODEX_AUTO_AGENT_OPENCODE_LANE_KEY,
    CODEX_AUTO_AGENT_OPENCODE_PROVIDER,
    CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER,
    CODEX_AUTO_AGENT_NVIDIA_LANE_KEY,
    CODEX_AUTO_AGENT_NVIDIA_PROVIDER,
    CODEX_AUTO_AGENT_ZAI_CODING_PLAN_PROVIDER,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.snapshot_select import (
    SelectionEnumeration,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.state import (
    AliasRoutingStateManager,
)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def _make_request() -> Request:
    """Create a minimal Request with a fresh .state namespace."""
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/v1/responses",
        "headers": [],
        "query_string": b"",
    }
    return Request(scope)


def _candidate(provider: str = "openai", model: str = "gpt-4o", last_resort: bool = False) -> dict[str, Any]:
    return {
        "provider": provider,
        "model": model,
        "route_family": f"{provider}_responses_adapter",
        "last_resort": last_resort,
    }


def test_extract_single_encrypted_reasoning_rejects_mixed_continuation_state() -> None:
    body = {
        "input": [
            {"type": "message", "role": "developer", "content": "instructions"},
            {
                "type": "reasoning",
                "id": "rs_opaque",
                "summary": [],
                "encrypted_content": "server-issued-ciphertext",
            },
            {"type": "message", "role": "user", "content": "continue"},
        ],
    }

    assert selection._extract_single_encrypted_reasoning_item(body) == "server-issued-ciphertext"
    mixed = {**body, "previous_response_id": "resp_previous"}
    assert selection._extract_single_encrypted_reasoning_item(mixed) is None
    body["input"].append(
        {"type": "reasoning", "id": "rs_unmatched", "encrypted_content": "other"}
    )
    assert selection._extract_single_encrypted_reasoning_item(body) is None


@pytest.mark.asyncio
async def test_issued_reasoning_proof_selects_matching_native_grok_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import codex_oauth
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import session_affinity as sa

    producer = {
        "provider": "xai",
        "model": "xai/grok-4.7",
        "route_family": "codex_grok_native_responses_adapter",
        "account_label": "account1",
        "account_hash": "hash-account-1",
        "account_lane": "xai:account1",
    }
    candidate = {**producer, "last_resort": False}
    state = {
        "candidate": candidate,
        "lane_key": "xai:account1",
        "cooldown_seconds": 0.0,
        "skip_reason": None,
        "cooldown_state_source": "local_fallback",
    }
    body = {
        "model": "basic",
        "client_metadata": {"thread_id": "grok-thread"},
        "input": [
            {"type": "message", "role": "developer", "content": "instructions"},
            {"type": "reasoning", "id": "rs_issued", "summary": [], "encrypted_content": "cipher"},
            {"type": "message", "role": "user", "content": "continue"},
        ],
    }
    monkeypatch.setattr(sa, "get_session_owner_record", AsyncMock(return_value=(None, "owner-key", None)))
    monkeypatch.setattr(sa, "consume_issued_reasoning_proof", AsyncMock(return_value=producer))
    monkeypatch.setattr(codex_oauth, "_load_request_codex_oauth_inventory", AsyncMock(return_value=None))
    _set_selection_runtime_value("_resolve_codex_session_key", lambda *_a, **_kw: "session-key", monkeypatch)
    _set_selection_runtime_value(
        "_has_continuation_state",
        lambda value: bool(value.get("previous_response_id"))
        or any(isinstance(item, dict) and item.get("type") == "reasoning" for item in value.get("input", [])),
        monkeypatch,
    )
    _set_selection_runtime_value("_has_account_bound_state", lambda _value: False, monkeypatch)
    _set_selection_runtime_value(
        "_apply_codex_oauth_inventory_affinity_policy",
        lambda affinity, inventory=None, *, account_bound=False: affinity,
        monkeypatch,
    )
    _set_selection_runtime_value("_find_codex_auto_agent_affinity_candidate", lambda *_a, **_kw: candidate, monkeypatch)
    _set_selection_runtime_value(
        "_build_codex_auto_agent_affinity_candidate_state",
        AsyncMock(return_value=state),
        monkeypatch,
    )
    _set_selection_candidates((candidate,))

    result = await selection._select_codex_auto_agent_candidate(
        request=_make_request(), request_body=body
    )

    assert result["candidate"]["route_family"] == "codex_grok_native_responses_adapter"
    assert result["session_owner_decision"] == "unowned"
    assert result["selection_reason"] == "session_affinity"
    proof_lookup = sa.consume_issued_reasoning_proof
    proof_lookup.assert_awaited_once_with(
        session_key="session-key",
        session_identity="grok-thread",
        encrypted_content="cipher",
    )

    proof_lookup.reset_mock(return_value=True)
    proof_lookup.return_value = None
    with pytest.raises(HTTPException) as unmatched:
        await selection._select_codex_auto_agent_candidate(
            request=_make_request(), request_body=body
        )
    assert unmatched.value.detail["failure_phase"] == "session_owner_continuation_no_owner_affinity"
    proof_lookup.assert_awaited_once_with(
        session_key="session-key",
        session_identity="grok-thread",
        encrypted_content="cipher",
    )

    proof_lookup.reset_mock(return_value=True)
    mixed_state_body = {**body, "previous_response_id": "resp_other"}
    with pytest.raises(HTTPException) as mixed_state:
        await selection._select_codex_auto_agent_candidate(
            request=_make_request(), request_body=mixed_state_body
        )
    assert mixed_state.value.detail["failure_phase"] == "session_owner_continuation_no_owner_affinity"
    proof_lookup.assert_not_awaited()


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("model", "xai/grok-4.8"),
        ("route_family", "codex_xai_oauth_responses_adapter"),
    ],
)
def test_issued_reasoning_affinity_never_substitutes_removed_producer(
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    replacement: str,
) -> None:
    producer = {
        "provider": "xai",
        "model": "xai/grok-4.7",
        "route_family": "codex_grok_native_responses_adapter",
        "affinity_state_source": "issued_reasoning_proof",
    }
    candidates = [{key: value for key, value in producer.items() if key != "affinity_state_source"}]
    monkeypatch.setitem(
        selection._find_codex_auto_agent_affinity_candidate.__globals__,
        "_select_snapshot_candidates",
        lambda *_args, **_kwargs: candidates,
    )
    find_candidate = selection._find_codex_auto_agent_affinity_candidate
    kwargs = {
        "alias_model": "basic",
        "client_product_label": None,
        "request": _make_request(),
    }

    assert find_candidate(producer, **kwargs) == candidates[0]
    candidates[0][field] = replacement
    assert find_candidate(producer, **kwargs) is None


def _nvidia_candidate(model: str) -> dict[str, Any]:
    return {
        "provider": CODEX_AUTO_AGENT_NVIDIA_PROVIDER,
        "model": model,
        "route_family": "codex_nvidia_completion_adapter",
        "last_resort": False,
        "cooldown_identity_tag": (
            f"alias:basic:{CODEX_AUTO_AGENT_NVIDIA_PROVIDER}:{model}:"
            "codex_nvidia_completion_adapter"
        ),
    }


def _set_selection_runtime(name: str, value: Any) -> None:
    """Update both the package attribute and rebound function globals."""
    _set_selection_runtime_value(name, value)


def _set_selection_runtime_value(
    name: str,
    value: Any,
    monkeypatch: pytest.MonkeyPatch | None = None,
) -> None:
    target_globals = (
        selection._alibaba_token_plan_quota_evidence.__globals__,
        selection._select_codex_auto_agent_candidate.__globals__,
    )
    if monkeypatch is None:
        setattr(selection, name, value)
        for target in target_globals:
            target[name] = value
        return
    monkeypatch.setattr(selection, name, value)
    for target in target_globals:
        monkeypatch.setitem(target, name, value)


def _set_selection_candidates(
    candidates: tuple[dict[str, Any], ...],
) -> None:
    enumeration = SelectionEnumeration(
        candidates=candidates,
        commit_token=None,
    )
    _set_selection_runtime(
        "_resolve_aawm_alias_selection_enumeration",
        lambda request, canonical_alias, *, ingress, client_product_label=None: (
            enumeration
        ),
    )


@contextmanager
def _rebound_passthrough_host(**overrides: Any) -> Iterator[None]:
    """Stub names that a live passthrough install left unbound.

    ``selection.install()`` rebinds shipped helpers onto the passthrough
    module dict. That dict is invisible until a rebound frame is running, so
    the profile hook fills only the callbacks those helpers LOAD_GLOBAL.
    Evidence, attach, and clear stay the shipped functions.
    """

    host_names: dict[str, Any] = {
        "_get_grok_account_quota_lane_cooldown_key": (
            lambda _candidate, _lane_key: None
        ),
        "_get_codex_auto_agent_grok_account_quota_lane_cooldown_key": (
            lambda _candidate, _lane_key: None
        ),
        "_is_kimi_code_candidate": (
            lambda candidate: isinstance(candidate, dict)
            and candidate.get("provider") == "kimi_code"
        ),
        "_is_kimi_code_auto_agent_candidate": (
            lambda candidate: isinstance(candidate, dict)
            and candidate.get("provider") == "kimi_code"
        ),
        "_get_kimi_managed_account_cooldown_key": (
            lambda: "kimi_code:__managed_account__:kimi_code_managed_account"
        ),
        "_get_kimi_code_managed_account_cooldown_key": (
            lambda: "kimi_code:__managed_account__:kimi_code_managed_account"
        ),
        "_get_first_secret_value": lambda _names: "prod",
        "_get_codex_quota_observation_environment": lambda: "prod",
        "_get_codex_active_cooldown_state": AsyncMock(
            return_value=(0.0, "local_fallback")
        ),
        "_get_codex_auto_agent_active_cooldown_state": AsyncMock(
            return_value=(0.0, "local_fallback")
        ),
        "alibaba_token_plan_account_quota_cooldown_key": (
            alibaba_token_plan_account_quota_cooldown_key
        ),
        "subscription_identity_for_candidate": (
            subscription_identity_for_candidate
        ),
        "_CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER": (
            CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER
        ),
        "math": __import__("math"),
    }
    # Evidence and attach LOAD_GLOBAL these on the rebound host. Copy the
    # shipped module values so a partial passthrough dict cannot NameError
    # and hide a real clear or block decision.
    for name in (
        "_ALIBABA_TOKEN_PLAN_QUOTA_WINDOWS",
        "_ALIBABA_TOKEN_PLAN_QUOTA_CLIENT",
        "_ALIBABA_TOKEN_PLAN_QUOTA_SOURCE",
        "_ALIBABA_TOKEN_PLAN_QUOTA_PARSER_VERSION",
        "_ALIBABA_TOKEN_PLAN_QUOTA_TYPE",
        "_ALIBABA_TOKEN_PLAN_QUOTA_UNIT",
        "_CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_LANE_KEY",
        "_alibaba_observation_matches_subscription",
        "_codex_oauth_quota_json_mapping",
    ):
        host_names.setdefault(name, getattr(selection, name))
    host_names.update(overrides)

    def _stub_rebound_host(frame, event, arg):
        if event != "call":
            return None
        host = frame.f_globals
        if host.get("__name__") != (
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints"
        ):
            return None
        for name, value in host_names.items():
            host.setdefault(name, value)
        return None

    previous = sys.getprofile()
    sys.setprofile(_stub_rebound_host)
    try:
        yield
    finally:
        sys.setprofile(previous)


def _stock_fork_history_report(variant: str) -> dict:
    """Build one earlier sibling report fixture for the stock-fork cases."""
    report_kind = "NEW_TASK" if variant == "extra_new_task" else "FINAL_ANSWER"
    report_task = "/root/other" if variant in {
        "extra_new_task",
        "unrelated_report",
    } else "/root"
    report_author = (
        "/root/previous/nested" if variant == "malformed_report" else "/root/previous"
    )
    report_text = (
        f"Message Type: {report_kind}\nTask name: {report_task}\n"
        f"Sender: {report_author}\nPayload:\nThe first count is 13."
    )
    if variant == "unknown_report":
        report_text = "NOTE from /root/previous: The first count is 13."
    return {
        "type": "agent_message",
        "id": "report_previous",
        "recipient": report_task,
        "author": report_author,
        "content": [{"type": "input_text", "text": report_text}],
    }


NEW_REJECT_VARIANTS = (
    "yielded_exec_output_prose",
    "native_wait_unknown_argument",
    "native_wait_namespaced",
    "native_wait_image_extra_part_key",
    "native_wait_malformed_image",
)


_STOCK_FORK_TINY_PNG_DATA_URL = (
    "data:image/png;base64,"
    # One red pixel: a complete, valid 1x1 RGB PNG.
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4"
    "z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
)


def _stock_fork_inline_png_part() -> dict:
    """Build the observed stock tool-result inline PNG part."""
    return {
        "type": "input_image",
        "image_url": _STOCK_FORK_TINY_PNG_DATA_URL,
        "detail": "original",
    }


def _stock_fork_yielded_exec_and_native_wait(
    variant: str = "yielded_exec_and_native_wait",
) -> list[dict]:
    """Build the observed 0.178.0 yielded-exec and native-wait exchange."""
    yielded_exec_output: dict = {
        "type": "custom_tool_call_output",
        "id": "ctco_yield",
        "call_id": "call_exec_yield",
        "output": (
            "Script running with cell ID g16:177\n"
            "Wall time 0.0 seconds\n"
            "Output:\n"
        ),
    }
    wait_arguments: dict = {"cell_id": "g16:177", "max_tokens": 2000}
    if variant == "portable":
        # The public wait schema also admits optional terminate and
        # yield_time_ms fields, with no declared minimum for either number.
        wait_arguments.update(yield_time_ms=5000.5, terminate=False)
    elif variant == "decimal_cell_id":
        wait_arguments = {"cell_id": "411", "yield_time_ms": 120000}
        yielded_exec_output["output"] = (
            "Script running with cell ID 411\n"
            "Wall time 0.0 seconds\n"
            "Output:\n"
        )
    wait_call: dict = {
        "type": "function_call",
        "id": "fc_wait_native",
        "call_id": "call_wait_native",
        "name": "wait",
        "status": "completed",
        "arguments": json.dumps(wait_arguments),
    }
    wait_output: dict = {
        "type": "function_call_output",
        "id": "fco_wait_native",
        "call_id": "call_wait_native",
        "output": [{"type": "input_text", "text": "Script completed"}],
    }
    if variant == "yielded_exec_output_prose":
        yielded_exec_output["output"] = "Script running with cell ID g16:177\nOutput:\n"
    elif variant == "native_wait_unknown_argument":
        wait_call["arguments"] = json.dumps(
            {"cell_id": "g16:177", "max_tokens": 2000, "poll": True}
        )
    elif variant == "native_wait_namespaced":
        wait_call["namespace"] = "collaboration"
    elif variant == "native_wait_image":
        wait_output["output"] = [
            {"type": "input_text", "text": "Wall time: 0.5 seconds"},
            {"type": "input_text", "text": "Output:\nScreenshot:"},
            _stock_fork_inline_png_part(),
        ]
    elif variant == "native_wait_image_extra_part_key":
        wait_output["output"] = [{**_stock_fork_inline_png_part(), "file_id": "file_reject"}]
    elif variant == "native_wait_malformed_image":
        wait_output["output"] = [
            {
                **_stock_fork_inline_png_part(),
                "image_url": _STOCK_FORK_TINY_PNG_DATA_URL[:-4] + "@@@@",
            }
        ]
    return [
        {
            "type": "custom_tool_call",
            "id": "ctc_yield",
            "call_id": "call_exec_yield",
            "name": "exec",
            "input": "sleep 30",
            "status": "completed",
        },
        yielded_exec_output,
        wait_call,
        wait_output,
    ]


@pytest.fixture(autouse=True)
def _configure_selection():
    """Configure selection runtime with fresh stubs before each test."""
    previous_alias_routing_state = selection.alias_routing_state
    async def _noop_cooldown(key: str, seconds: float) -> None:
        pass

    async def _zero_cooldown_state(key: str) -> tuple[float, str]:
        return (0.0, "local_fallback")

    async def _zero_adapter(model: Optional[str]) -> float:
        return 0.0

    runtime_names = {
        "_get_codex_active_cooldown_state",
        "_get_anthropic_active_cooldown_state",
        "_get_anthropic_merged_codex_openai_cooldown_state",
        "_set_codex_cooldown",
        "_set_anthropic_cooldown",
        "_get_codex_session_affinity",
        "_get_anthropic_session_affinity",
        "_get_openrouter_adapter_active_cooldown_seconds",
        "_extract_client_product_label",
        "_resolve_codex_session_key",
        "_resolve_anthropic_session_key",
        "_has_continuation_state",
        "_has_account_bound_state",
        "_lookup_active_snapshot_canonical_alias",
        "_resolve_aawm_alias_selection_enumeration",
        "_is_grok_account_quota_candidate",
        "_get_grok_account_quota_lane_cooldown_key",
        "_is_kimi_code_candidate",
        "_get_kimi_managed_account_cooldown_key",
    }
    previous_runtime = {
        name: getattr(selection, name)
        for name in runtime_names
    }
    previous_runtime_attributes = dict(selection.__dict__)
    runtime_globals = selection._build_codex_auto_agent_candidate_state.__globals__
    _MISSING = object()
    previous_runtime_globals = {
        name: runtime_globals.get(name, _MISSING) for name in runtime_names
    }
    runtime = {
        "_get_codex_active_cooldown_state": _zero_cooldown_state,
        "_get_anthropic_active_cooldown_state": _zero_cooldown_state,
        "_get_anthropic_merged_codex_openai_cooldown_state": _zero_cooldown_state,
        "_set_codex_cooldown": _noop_cooldown,
        "_set_anthropic_cooldown": _noop_cooldown,
        "_get_codex_session_affinity": AsyncMock(return_value=None),
        "_get_anthropic_session_affinity": AsyncMock(return_value=None),
        "_get_openrouter_adapter_active_cooldown_seconds": _zero_adapter,
        "_extract_client_product_label": lambda r, b: None,
        "_resolve_codex_session_key": lambda r, b, *, alias_model: None,
        "_resolve_anthropic_session_key": lambda r, b, *, alias_model: None,
        "_has_continuation_state": lambda v: False,
        "_has_account_bound_state": lambda v: False,
        "_lookup_active_snapshot_canonical_alias": (
            lambda model, *, request=None: (
                "basic"
                if isinstance(model, str) and model.strip().casefold() == "basic"
                else None
            )
        ),
        "_resolve_aawm_alias_selection_enumeration": (
            lambda request, canonical_alias, *, ingress, client_product_label=None: (
                SelectionEnumeration(candidates=(), commit_token=None)
            )
        ),
        "_is_grok_account_quota_candidate": lambda c: False,
        "_get_grok_account_quota_lane_cooldown_key": lambda c, lk: None,
        "_is_kimi_code_candidate": (
            lambda c: isinstance(c, dict) and c.get("provider") == "kimi_code"
        ),
        "_get_kimi_managed_account_cooldown_key": (
            lambda: "kimi_code:__managed_account__:kimi_code_managed_account"
        ),
    }
    selection.configure_selection_runtime(
        get_codex_active_cooldown_state=_zero_cooldown_state,
        get_anthropic_active_cooldown_state=_zero_cooldown_state,
        get_anthropic_merged_codex_openai_cooldown_state=_zero_cooldown_state,
        set_codex_cooldown=_noop_cooldown,
        set_anthropic_cooldown=_noop_cooldown,
        get_codex_session_affinity=AsyncMock(return_value=None),
        get_anthropic_session_affinity=AsyncMock(return_value=None),
        get_openrouter_adapter_active_cooldown_seconds=_zero_adapter,
        extract_client_product_label=lambda r, b: None,
        resolve_codex_session_key=lambda r, b, *, alias_model: None,
        resolve_anthropic_session_key=lambda r, b, *, alias_model: None,
        has_continuation_state=lambda v: False,
        has_account_bound_state=lambda v: False,
        is_grok_account_quota_candidate=lambda c: False,
        get_grok_account_quota_lane_cooldown_key=lambda c, lk: None,
        is_kimi_code_candidate=lambda c: isinstance(c, dict) and c.get("provider") == "kimi_code",
        get_kimi_managed_account_cooldown_key=lambda: "kimi_code:__managed_account__:kimi_code_managed_account",
        get_codex_quota_observation_pool=None,
        get_codex_quota_observation_environment=None,
    )
    runtime.update(
        {
            "_resolve_codex_auto_agent_openai_cooldown_lane_key": (
                lambda request: "openai:primary"
            ),
            "_resolve_anthropic_auto_agent_native_cooldown_lane_key": (
                lambda request: "anthropic:primary"
            ),
            "_resolve_codex_auto_agent_xai_lane_key": (
                lambda candidate: "xai:default"
            ),
            "_codex_auto_agent_candidate_key": (
                lambda candidate, lane_key, cooldown_identity_tag=None: (
                    f"{candidate.get('provider')}:{candidate.get('model')}:{lane_key}"
                )
            ),
        }
    )
    # Assign the stub names onto the live module dict. patch.dict(..., clear=True)
    # would drop module imports such as sys and make later LOAD_GLOBAL lookups
    # raise NameError inside the shipped selector. install() may already have
    # rebound the selector onto the passthrough host dict, so stub that too.
    assigned_runtime = {
        name: runtime_globals.get(name, _MISSING) for name in runtime
    }
    runtime_globals.update(runtime)
    passthrough = sys.modules.get(
        "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints"
    )
    host_globals = passthrough.__dict__ if passthrough is not None else None
    previous_host = {}
    if host_globals is not None:
        previous_host = {
            name: host_globals.get(name, _MISSING) for name in runtime
        }
        host_globals.update(runtime)
    try:
        yield
    finally:
        selection.alias_routing_state = previous_alias_routing_state
        for name, value in previous_runtime.items():
            setattr(selection, name, value)
        for name, value in previous_runtime_attributes.items():
            setattr(selection, name, value)
        for name, value in assigned_runtime.items():
            if value is _MISSING:
                runtime_globals.pop(name, None)
            else:
                runtime_globals[name] = value
        for name, value in previous_runtime_globals.items():
            if value is _MISSING:
                runtime_globals.pop(name, None)
            else:
                runtime_globals[name] = value
        if host_globals is not None:
            for name, value in previous_host.items():
                if value is _MISSING:
                    host_globals.pop(name, None)
                else:
                    host_globals[name] = value


# ---------------------------------------------------------------------------
# Candidate public shaping
# ---------------------------------------------------------------------------


class TestCandidatePublicShape:
    def test_basic_shape(self):
        shaped = selection._codex_auto_agent_candidate_public_shape(
            _candidate(),
            lane_key="openai:primary",
            cooldown_seconds=10.5,
            reason="cooldown",
        )
        assert shaped["provider"] == "openai"
        assert shaped["model"] == "gpt-4o"
        assert shaped["route_family"] == "openai_responses_adapter"
        assert shaped["last_resort"] is False
        assert shaped["lane_key"] == "openai:primary"
        assert shaped["cooldown_seconds"] == 10.5
        assert shaped["reason"] == "cooldown"

    def test_omits_none_fields(self):
        shaped = selection._codex_auto_agent_candidate_public_shape(_candidate())
        assert "lane_key" not in shaped
        assert "cooldown_seconds" not in shaped
        assert "reason" not in shaped


# ---------------------------------------------------------------------------
# Availability
# ---------------------------------------------------------------------------


class TestAvailability:
    def test_available_when_no_cooldown_no_skip(self):
        state = {"cooldown_seconds": 0.0, "skip_reason": None}
        assert selection._is_auto_agent_candidate_state_available(state) is True

    def test_unavailable_when_cooldown(self):
        state = {"cooldown_seconds": 5.0}
        assert selection._is_auto_agent_candidate_state_available(state) is False

    def test_unavailable_when_skip_reason(self):
        state = {"cooldown_seconds": 0.0, "skip_reason": "auth_degraded"}
        assert selection._is_auto_agent_candidate_state_available(state) is False


# ---------------------------------------------------------------------------
# Skipped shaping
# ---------------------------------------------------------------------------


class TestSkippedShaping:
    def test_skipped_from_states(self):
        states = [
            {
                "candidate": _candidate("openai", "gpt-4o"),
                "lane_key": "openai:primary",
                "cooldown_seconds": 10.0,
                "cooldown_state_source": "memory",
            },
            {
                "candidate": _candidate("xai", "grok-4"),
                "lane_key": "xai:lane1",
                "cooldown_seconds": 0.0,
                "cooldown_state_source": "local_fallback",
            },
        ]
        skipped = selection._build_auto_agent_skipped_candidates_from_states(states)
        assert len(skipped) == 1
        assert skipped[0]["provider"] == "openai"
        assert skipped[0]["reason"] == "cooldown"
        assert skipped[0]["cooldown_state_source"] == "memory"

    def test_skip_reason_propagated(self):
        states = [
            {
                "candidate": _candidate("xai", "grok-4"),
                "lane_key": "xai:auth_degraded",
                "cooldown_seconds": 300.0,
                "skip_reason": "auth_degraded",
                "cooldown_state_source": "auth_degraded",
                "failure_phase": "auth",
                "attempted_provider_call": False,
            },
        ]
        skipped = selection._build_auto_agent_skipped_candidates_from_states(states)
        assert len(skipped) == 1
        assert skipped[0]["reason"] == "auth_degraded"
        assert skipped[0]["failure_phase"] == "auth"
        assert skipped[0]["attempted_provider_call"] is False


class TestTerminalCandidateInventory:
    def test_explicit_skip_is_distinct_from_budget_exhaustion(self):
        request = _make_request()
        attempted_candidate = _candidate("openai", "gpt-4o")
        explicit_skip_candidate = _candidate(
            "cursor_agent",
            "composer-2.5",
        )
        unvisited_candidate = _candidate("openai", "gpt-5.6-luna", last_resort=True)
        _set_selection_candidates(
            (
                attempted_candidate,
                explicit_skip_candidate,
                unvisited_candidate,
            )
        )
        explicit_skip = {
            **explicit_skip_candidate,
            "skip_reason": "candidate_ineligible",
            "attempted_provider_call": True,
            "status": "failed",
            "error_class": "candidate_deterministically_ineligible",
            "error_status_code": 409,
            "error_type": "invalid_request_error",
            "error_code": "cursor_candidate_ineligible",
            "source_error": "Cursor continuation cannot be replayed",
            "cursor_sanitized_proto_structure": {"fields": []},
        }

        def _build(*, budget_exhausted: bool) -> list[dict[str, Any]]:
            return selection._build_auto_agent_terminal_candidate_inventory(
                request=request,
                alias_model="basic",
                ingress="codex",
                skipped_candidates=[explicit_skip],
                traversal_budget_exhausted=budget_exhausted,
            )

        before_budget = _build(budget_exhausted=False)
        explicit_inventory = before_budget[1]
        assert explicit_inventory["terminal_disposition"] == "skipped"
        assert explicit_inventory["attempted_provider_call"] is False
        assert explicit_inventory["reason"] == "candidate_ineligible"
        assert before_budget[2]["reason"] == "not_reached_before_terminal"
        assert all(
            field not in explicit_inventory
            for field in (
                "status",
                "error_class",
                "error_status_code",
                "error_type",
                "error_code",
                "source_error",
                "cursor_sanitized_proto_structure",
            )
        )

        at_budget = _build(budget_exhausted=True)
        assert at_budget[1]["reason"] == "candidate_ineligible"
        assert at_budget[2]["terminal_disposition"] == "skipped"
        assert at_budget[2]["attempted_provider_call"] is False
        assert at_budget[2]["reason"] == "traversal_budget_exhausted"


# ---------------------------------------------------------------------------
# Request-local cooldown/exclusion
# ---------------------------------------------------------------------------


class TestRequestLocalCooldown:
    def test_set_and_get_cooldown(self):
        request = _make_request()
        key = "openai:gpt-4o:openai:primary"
        selection._set_codex_auto_agent_request_local_cooldown(
            request, cooldown_key=key, cooldown_seconds=30.0
        )
        remaining = selection._get_codex_auto_agent_request_local_cooldown_seconds(
            request, cooldown_key=key
        )
        assert remaining > 29.0

    def test_exclude_candidate(self):
        request = _make_request()
        key = "openai:gpt-4o:openai:primary"
        selection._exclude_codex_auto_agent_request_local_candidate(request, cooldown_key=key)
        assert key in selection._get_codex_auto_agent_request_local_excluded_keys(request)

    def test_apply_request_local_cooldown_from_plan(self):
        request = _make_request()
        candidate = _candidate()
        selection._apply_request_local_cooldown_from_plan(
            request, candidate=candidate, lane_key="openai:primary", cooldown_seconds=15.0
        )
        key = selection._get_codex_auto_agent_request_local_cooldown_key(
            candidate=candidate, lane_key="openai:primary"
        )
        assert key in selection._get_codex_auto_agent_request_local_excluded_keys(request)
        remaining = selection._get_codex_auto_agent_request_local_cooldown_seconds(
            request, cooldown_key=key
        )
        assert remaining > 14.0

    def test_request_local_state_applied_in_candidate_state(self):
        request = _make_request()
        candidate = _candidate()
        lane_key = "openai:primary"
        rl_key = selection._get_codex_auto_agent_request_local_cooldown_key(
            candidate=candidate, lane_key=lane_key
        )
        selection._set_codex_auto_agent_request_local_cooldown(
            request, cooldown_key=rl_key, cooldown_seconds=20.0
        )
        selection._exclude_codex_auto_agent_request_local_candidate(request, cooldown_key=rl_key)
        cd, src, skip = selection._apply_codex_auto_agent_request_local_candidate_state(
            request,
            candidate=candidate,
            lane_key=lane_key,
            cooldown_seconds=0.0,
            cooldown_state_source=None,
            skip_reason=None,
        )
        assert cd > 19.0
        assert src == "request_local"
        assert skip == "request_local_transient_failure"


# ---------------------------------------------------------------------------
# State source attachment
# ---------------------------------------------------------------------------


class TestStateSourceAttachment:
    def test_attach_affinity_and_cooldown_sources(self):
        sel = {"candidate": _candidate()}
        enriched = selection._attach_aawm_alias_routing_state_sources(
            sel,
            affinity={"affinity_state_source": "memory"},
            selected_state={"cooldown_state_source": "durable"},
        )
        assert enriched["affinity_state_source"] == "memory"
        assert enriched["cooldown_state_source"] == "durable"

    def test_defaults_to_local_fallback(self):
        sel = {"candidate": _candidate()}
        enriched = selection._attach_aawm_alias_routing_state_sources(
            sel,
            affinity={},
            selected_state={},
        )
        assert enriched["affinity_state_source"] == "local_fallback"
        assert enriched["cooldown_state_source"] == "local_fallback"


# ---------------------------------------------------------------------------
# In-flight cooldown errors
# ---------------------------------------------------------------------------


class TestInFlightCooldownErrors:
    def test_codex_in_flight_cooldown_raises_429(self):
        with pytest.raises(HTTPException) as exc_info:
            selection._raise_codex_auto_agent_in_flight_cooldown(
                candidate=_candidate(),
                lane_key="openai:primary",
                cooldown_seconds=30.0,
            )
        exc = exc_info.value
        assert exc.status_code == 429
        assert exc.detail["error"]["code"] == "aawm_codex_auto_agent_in_flight_provider_cooling_down"
        assert exc.headers["Retry-After"] == "30"

    def test_anthropic_in_flight_cooldown_raises_429(self):
        with pytest.raises(HTTPException) as exc_info:
            selection._raise_anthropic_auto_agent_in_flight_cooldown(
                candidate=_candidate("anthropic", "claude-sonnet-4-20250514"),
                lane_key="anthropic:primary",
                cooldown_seconds=15.0,
            )
        exc = exc_info.value
        assert exc.status_code == 429
        assert exc.detail["error"]["code"] == "aawm_anthropic_auto_agent_in_flight_provider_cooling_down"
        assert exc.headers["Retry-After"] == "15"


# ---------------------------------------------------------------------------
# Redispatch errors
# ---------------------------------------------------------------------------


class TestRedispatchErrors:
    def test_codex_redispatch_required(self):
        with pytest.raises(HTTPException) as exc_info:
            selection._raise_codex_auto_agent_redispatch_required(
                candidate=_candidate(),
                lane_key="openai:primary",
                cooldown_seconds=60.0,
                error_tokens={"429", "RATE_LIMIT_EXCEEDED"},
                alias_model="basic",
                error_class="rate_limited",
            )
        exc = exc_info.value
        assert exc.status_code == 429
        detail = exc.detail
        assert detail["redispatch_required"] is True
        assert detail["error"]["code"] == "aawm_codex_auto_agent_redispatch_required"
        assert detail["alias_family"] == "codex_auto_agent"
        assert detail["failure_class"] == "rate_limited"
        assert "429" in detail["error_tokens"]

    def test_anthropic_redispatch_required(self):
        with pytest.raises(HTTPException) as exc_info:
            selection._raise_anthropic_auto_agent_redispatch_required(
                candidate=_candidate("anthropic", "claude-sonnet-4-20250514"),
                lane_key=None,
                cooldown_seconds=45.0,
                error_tokens=set(),
                alias_model="basic",
            )
        exc = exc_info.value
        assert exc.status_code == 429
        detail = exc.detail
        assert detail["redispatch_required"] is True
        assert detail["error"]["code"] == "aawm_anthropic_auto_agent_redispatch_required"
        assert detail["alias_family"] == "anthropic_auto_agent"


class TestCodexRequestRedispatchOrdinal:
    @pytest.mark.parametrize(
        "request_body,expected",
        [
            ({"litellm_metadata": {"redispatch_ordinal": 2}}, 2),
            ({"litellm_metadata": {"agent_redispatch_ordinal": "2"}}, 2),
            ({"litellm_metadata": {"redispatch_ordinal": True}}, None),
            ({"litellm_metadata": {"redispatch_ordinal": 0}}, None),
            ({"litellm_metadata": {"redispatch_ordinal": -1}}, None),
            ({"litellm_metadata": {"redispatch_ordinal": "2.5"}}, None),
            ({"litellm_metadata": {"redispatch_ordinal": "bad"}}, None),
            ({"litellm_metadata": {"redispatch_ordinal": float("nan")}}, None),
            ({"litellm_metadata": {"dispatch_ordinal": float("inf")}}, None),
        ],
    )
    def test_extract_codex_request_redispatch_ordinal(self, request_body, expected):
        assert (
            selection._extract_codex_request_redispatch_ordinal(request_body) == expected
        )


# ---------------------------------------------------------------------------
# Codex selector: first-choice
# ---------------------------------------------------------------------------


class TestCodexSelectorFirstChoice:
    @pytest.mark.asyncio
    async def test_first_available_selected(self):
        request = _make_request()
        candidates = (
            _candidate("openai", "gpt-4o"),
            _candidate("xai", "grok-4", last_resort=True),
        )
        # Patch the enumeration to return our candidates
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing.snapshot_select import SelectionEnumeration

        mock_enum = SelectionEnumeration(candidates=candidates, commit_token=None)
        _set_selection_runtime("_has_continuation_state", lambda v: True)
        with patch.dict(
            selection._select_codex_auto_agent_candidate.__globals__,
            {
                "_resolve_aawm_alias_selection_enumeration": (
                    lambda request, canonical_alias, *, ingress, client_product_label=None: mock_enum
                )
            },
        ):
            result = await selection._select_codex_auto_agent_candidate(
                request=request,
                request_body={"model": "basic"},
            )
        assert result["selection_reason"] == "first_available"
        assert result["candidate"]["provider"] == "openai"
        assert result["candidate"]["model"] == "gpt-4o"
        assert result["request_mode"] == "ordinary_continuation"
        assert result["redispatch_ordinal"] is None
        assert result["affinity_bypassed"] is False

    @pytest.mark.asyncio
    async def test_ohmypi_continuation_without_owner_still_selects_first_available(
        self,
    ):
        request = _make_request()
        candidates = (
            _candidate("openai", "gpt-4o"),
            _candidate("xai", "grok-4", last_resort=True),
        )
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing.snapshot_select import (
            SelectionEnumeration,
        )

        mock_enum = SelectionEnumeration(candidates=candidates, commit_token=None)
        _set_selection_runtime("_has_continuation_state", lambda v: True)
        _set_selection_runtime(
            "_extract_client_product_label", lambda r, b: "Ohmypi/18.2.4"
        )
        with patch.dict(
            selection._select_codex_auto_agent_candidate.__globals__,
            {
                "_resolve_aawm_alias_selection_enumeration": (
                    lambda request, canonical_alias, *, ingress, client_product_label=None: mock_enum
                )
            },
        ):
            result = await selection._select_codex_auto_agent_candidate(
                request=request,
                request_body={
                    "model": "basic",
                    "input": [
                        {"role": "assistant", "content": "PONG"},
                        {
                            "type": "function_call_output",
                            "call_id": "call_date",
                            "output": "Thu 17 Sep 2026 07:20:50 PM EDT",
                        },
                    ],
                },
            )
        assert result["selection_reason"] == "first_available"
        assert result["candidate"]["provider"] == "openai"
        assert result["candidate"]["model"] == "gpt-4o"



    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "variant",
        (
            "portable",
            "decimal_cell_id",
            "native_wait_image",
            "plain_final_answer",
            "normalized_message",
            "opaque_history",
            "mismatched_output",
            "owner_conflict",
            "exec_output_extra_part_key",
            "js_output_extra_part_key",
            "unknown_report",
            "extra_new_task",
            "unrelated_report",
            "malformed_report",
            "post_spawn_report",
            *NEW_REJECT_VARIANTS,
        ),
    )
    async def test_stock_fork_uses_initial_routing_only_for_portable_history(
        self, monkeypatch, variant
    ):
        from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.codex_collaboration_dispatch import (
            normalize_codex_collaboration_dispatch_body,
        )
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
            audit_build,
            session_affinity,
        )

        request = _make_request()
        _set_selection_candidates((_candidate(),))
        _set_selection_runtime(
            "_extract_client_product_label", lambda r, b: "codex_exec/0.171.0"
        )
        _set_selection_runtime(
            "_resolve_codex_session_key", lambda r, b, *, alias_model: "child"
        )
        _set_selection_runtime(
            "_has_continuation_state",
            audit_build._codex_auto_agent_request_has_continuation_state,
        )
        _set_selection_runtime(
            "_has_account_bound_state",
            audit_build._aawm_auto_agent_audit_request_has_account_bound_state,
        )
        missing_or_busy = "reservation wait timed out" if variant == "owner_conflict" else None
        monkeypatch.setattr(
            session_affinity,
            "get_session_owner_record",
            AsyncMock(return_value=(None, "child-owner", missing_or_busy)),
        )

        frame = '{"cfg047":1,"encoding":"text","text":"Check pwd."}'
        body = {
            "model": "basic",
            "client_metadata": {"thread_id": "child", "x-codex-parent-thread-id": "parent"},
            "input": [
                *(
                    _stock_fork_yielded_exec_and_native_wait(variant)
                    if variant in {"portable", "decimal_cell_id", "native_wait_image"}
                    else []
                ),
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_fork",
                    "namespace": "collaboration",
                    "name": "spawn_agent",
                    "status": "completed",
                    "arguments": json.dumps(
                        {"fork_turns": "all", "task_name": "child", "message": frame}
                    ),
                },
                {
                    "type": "function_call_output",
                    "id": "output_fork",
                    "call_id": "call_fork" if variant != "mismatched_output" else "call_other",
                    "output": "aborted",
                },
                {
                    "type": "agent_message",
                    "id": "new_task",
                    "recipient": "/root/child",
                    "author": "/root",
                    "content": [
                        {
                            "type": "input_text",
                            "text": (
                                "Message Type: NEW_TASK\nTask name: /root/child\n"
                                "Sender: /root\nPayload:\n"
                            ),
                        },
                        {"type": "encrypted_content", "encrypted_content": frame},
                    ],
                },
            ],
        }
        if variant == "normalized_message":
            message_frame = (
                '{"cfg047":1,"encoding":"text","text":"The first count is 13."}'
            )
            body["input"].insert(
                0,
                {
                    "type": "agent_message",
                    "id": "report_message",
                    "recipient": "/root",
                    "author": "/root/previous",
                    "content": [
                        {
                            "type": "input_text",
                            "text": (
                                "Message Type: MESSAGE\nTask name: /root\n"
                                "Sender: /root/previous\nPayload:\n"
                            ),
                        },
                        {
                            "type": "encrypted_content",
                            "encrypted_content": message_frame,
                        },
                    ],
                },
            )
            body["input"].insert(1, _stock_fork_history_report("plain_final_answer"))
        elif variant in {
            "plain_final_answer",
            "unknown_report",
            "extra_new_task",
            "unrelated_report",
            "malformed_report",
            "post_spawn_report",
            *NEW_REJECT_VARIANTS,
        }:
            history_items = (
                _stock_fork_yielded_exec_and_native_wait(variant)
                if variant in NEW_REJECT_VARIANTS
                else [_stock_fork_history_report(variant)]
            )
            insert_at = -1 if variant == "post_spawn_report" else 0
            body["input"][insert_at:insert_at] = history_items
        elif variant == "opaque_history":
            body["input"].insert(
                0, {"type": "item_reference", "id": "rs_opaque"}
            )
        elif variant == "exec_output_extra_part_key":
            # A stock ``exec`` output part carries only ``type`` and ``text``.
            # Any other key, such as provider-bound encrypted content, is not
            # portable history and must fail closed rather than be hidden
            # from classification and then retained on egress.
            body["input"].insert(
                0,
                {
                    "type": "custom_tool_call",
                    "id": "ctc_parent",
                    "call_id": "call_exec_parent",
                    "name": "exec",
                    "input": "pwd",
                    "status": "completed",
                },
            )
            body["input"].insert(
                1,
                {
                    "type": "custom_tool_call_output",
                    "id": "ctco_parent",
                    "call_id": "call_exec_parent",
                    "output": [
                        {
                            "type": "input_text",
                            "text": "/home/user",
                            "encrypted_content": "aawm_erp:v1:opaque",
                        }
                    ],
                },
            )
        elif variant == "js_output_extra_part_key":
            # A stock ``mcp__cua_repl.js`` output part carries only ``type``
            # and ``text``. An extra key is not portable history and must
            # fail closed, exactly like an ``exec`` output part.
            body["input"].insert(
                0,
                {
                    "type": "function_call",
                    "id": "fc_js",
                    "call_id": "call_js",
                    "namespace": "mcp__cua_repl",
                    "name": "js",
                    "status": "completed",
                    "arguments": json.dumps(
                        {"code": "await cua.getState()", "title": "Check state"}
                    ),
                },
            )
            body["input"].insert(
                1,
                {
                    "type": "function_call_output",
                    "id": "fco_js",
                    "call_id": "call_js",
                    "output": [
                        {
                            "type": "input_text",
                            "text": "ready",
                            "encrypted_content": "aawm_erp:v1:opaque",
                        }
                    ],
                },
            )
        effective_body = normalize_codex_collaboration_dispatch_body(body)

        if variant in {
            "portable",
            "decimal_cell_id",
            "native_wait_image",
            "plain_final_answer",
            "normalized_message",
        }:
            if variant == "plain_final_answer":
                report = next(
                    item for item in effective_body["input"]
                    if item.get("id") == "report_previous"
                )
                assert report["content"][0]["text"].endswith("The first count is 13.")
            elif variant == "normalized_message":
                message = next(
                    item for item in effective_body["input"]
                    if item.get("id") == "report_message"
                )
                final_answer = next(
                    item for item in effective_body["input"]
                    if item.get("id") == "report_previous"
                )
                assert message["content"][0]["text"].endswith("The first count is 13.")
                assert len(message["content"]) == 1
                assert final_answer["content"][0]["text"].endswith(
                    "The first count is 13."
                )
            result = await selection._select_codex_auto_agent_candidate(
                request=request, request_body=effective_body
            )
            assert result["request_mode"] == "fresh"
            assert result["candidate"]["provider"] == "openai"
            assert result["session_owner_identity"] == "child"
            assert result["has_account_bound_state"] is False
        else:
            with pytest.raises(HTTPException) as exc:
                await selection._select_codex_auto_agent_candidate(
                    request=request, request_body=effective_body
                )
            assert exc.value.detail["error"]["code"] == "aawm_session_owner_redispatch_required"
            assert exc.value.detail["attempted_provider_call"] is False

    @pytest.mark.asyncio
    async def test_stock_fork_drops_inherited_opaque_reasoning_from_egress(
        self, monkeypatch
    ):
        """Observed 0.172.0 child shape: omitted fork_turns, inherited exec and
        collaboration history, a parent-only encrypted reasoning item, and
        the 0.178.0 ``mcp__cua_repl.js`` inherited exchange.

        The fork must classify fresh, and the provider body must drop exactly
        the inherited reasoning item while preserving every visible item.
        """
        from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.codex_collaboration_dispatch import (
            normalize_codex_collaboration_dispatch_body,
        )
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
            audit_build,
            session_affinity,
        )

        request = _make_request()
        _set_selection_candidates((_candidate(),))
        _set_selection_runtime(
            "_extract_client_product_label", lambda r, b: "codex_exec/0.172.0"
        )
        _set_selection_runtime(
            "_resolve_codex_session_key", lambda r, b, *, alias_model: "child"
        )
        _set_selection_runtime(
            "_has_continuation_state",
            audit_build._codex_auto_agent_request_has_continuation_state,
        )
        _set_selection_runtime(
            "_has_account_bound_state",
            audit_build._aawm_auto_agent_audit_request_has_account_bound_state,
        )
        monkeypatch.setattr(
            session_affinity,
            "get_session_owner_record",
            AsyncMock(return_value=(None, "child-owner", None)),
        )

        frame = '{"cfg047":1,"encoding":"text","text":"Report the balance."}'
        prior_frame = '{"cfg047":1,"encoding":"text","text":"Check pwd."}'
        exec_pair = (
            {
                "type": "custom_tool_call",
                "id": "ctc_1",
                "call_id": "call_exec_1",
                "name": "exec",
                "input": "pwd",
                "status": "completed",
            },
            {
                "type": "custom_tool_call_output",
                "id": "ctco_1",
                "call_id": "call_exec_1",
                "output": [
                    {"type": "input_text", "text": "/srv"},
                    _stock_fork_inline_png_part(),
                ],
            },
        )
        prior_spawn_pair = (
            {
                "type": "function_call",
                "id": "fc_prior",
                "call_id": "call_prior",
                "namespace": "collaboration",
                "name": "spawn_agent",
                "status": "completed",
                "arguments": json.dumps(
                    {
                        "agent_type": "work",
                        "fork_turns": "all",
                        "task_name": "prior_child",
                        "message": prior_frame,
                    }
                ),
            },
            {
                "type": "function_call_output",
                "id": "fco_prior",
                "call_id": "call_prior",
                "output": json.dumps({"task_name": "/root/prior_child"}),
            },
        )
        wait_pair = (
            {
                "type": "function_call",
                "id": "fc_wait",
                "call_id": "call_wait",
                "namespace": "collaboration",
                "name": "wait_agent",
                "status": "completed",
                "arguments": json.dumps({"timeout_ms": 300000}),
            },
            {
                "type": "function_call_output",
                "id": "fco_wait",
                "call_id": "call_wait",
                "output": json.dumps({"message": "Wait completed.", "timed_out": False}),
            },
        )
        js_pair = (
            {
                "type": "function_call",
                "id": "fc_js",
                "call_id": "call_js",
                "namespace": "mcp__cua_repl",
                "name": "js",
                "status": "completed",
                # Literal 0.178.0 wire arguments.
                "arguments": (
                    '{"code":"await cua.getState()",'
                    '"title":"Checking browser availability"}'
                ),
            },
            {
                "type": "function_call_output",
                "id": "fco_js",
                "call_id": "call_js",
                "output": [{"type": "input_text", "text": "State: ready"}],
            },
        )
        yielded_exec_and_native_wait = _stock_fork_yielded_exec_and_native_wait(
            "native_wait_image"
        )
        opaque_reasoning = {
            "type": "reasoning",
            "id": "rs_parent",
            "summary": [],
            "encrypted_content": (
                "aawm_erp:v1:openai:gpt-6.2-sol:codex_responses:opaque-parent-state"
            ),
        }
        body = {
            "model": "basic",
            "client_metadata": {
                "thread_id": "child",
                "x-codex-parent-thread-id": "parent",
            },
            "input": [
                {
                    "type": "message",
                    "id": "msg_dev",
                    "role": "developer",
                    "content": [{"type": "input_text", "text": "You are a worker."}],
                },
                {"type": "additional_tools", "id": "at_1", "role": "developer", "tools": []},
                *exec_pair,
                *js_pair,
                *yielded_exec_and_native_wait,
                {
                    "type": "function_call_output",
                    "id": "fco_goal",
                    "name": "goal_objective",
                    "namespace": "agent",
                    "output": "Report the balance.",
                },
                *prior_spawn_pair,
                *wait_pair,
                opaque_reasoning,
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_fork",
                    "namespace": "collaboration",
                    "name": "spawn_agent",
                    "status": "completed",
                    # 0.172.0 omits fork_turns; the default inherits all turns.
                    "arguments": json.dumps(
                        {
                            "agent_type": "work",
                            "task_name": "child",
                            "message": frame,
                        }
                    ),
                },
                {
                    "type": "function_call_output",
                    "id": "output_fork",
                    "call_id": "call_fork",
                    "output": "aborted",
                },
                {
                    "type": "agent_message",
                    "id": "new_task",
                    "recipient": "/root/child",
                    "author": "/root",
                    "content": [
                        {
                            "type": "input_text",
                            "text": (
                                "Message Type: NEW_TASK\nTask name: /root/child\n"
                                "Sender: /root\nPayload:\n"
                            ),
                        },
                        {"type": "encrypted_content", "encrypted_content": frame},
                    ],
                },
            ],
        }
        effective_body = normalize_codex_collaboration_dispatch_body(body)
        reasoning_indexes = [
            index
            for index, item in enumerate(effective_body["input"])
            if item.get("type") == "reasoning"
        ]
        assert len(reasoning_indexes) == 1

        result = await selection._select_codex_auto_agent_candidate(
            request=request, request_body=effective_body
        )
        assert result["request_mode"] == "fresh"
        assert result["candidate"]["provider"] == "openai"
        assert result["session_owner_identity"] == "child"
        assert result["has_account_bound_state"] is False
        assert result["_stock_fork_opaque_reasoning_indexes"] == tuple(reasoning_indexes)
        assert result["_stock_fork_body_fingerprint"] == (
            session_affinity.session_owner_body_fingerprint(effective_body)
        )
        retained_image_outputs = [
            item["output"]
            for item in effective_body["input"]
            if item.get("type") in {"custom_tool_call_output", "function_call_output"}
            and item.get("call_id") in {"call_exec_1", "call_wait_native"}
        ]
        assert retained_image_outputs == [
            exec_pair[1]["output"],
            yielded_exec_and_native_wait[3]["output"],
        ]
        assert retained_image_outputs[0][1] == retained_image_outputs[1][2]
        assert retained_image_outputs[0][1]["type"] == "input_image"
        # The inbound body is never mutated.
        assert effective_body["input"][reasoning_indexes[0]]["type"] == "reasoning"

    @pytest.mark.asyncio
    async def test_owned_stock_fork_continuation_strips_only_parent_prefix(
        self,
        monkeypatch,
    ):
        """The child's second request replays the thread and appends its own
        items. It now owns a session record, so the fresh-fork path is
        skipped. Only the parent reasoning inside the inherited prefix may
        be dropped; the child's own reasoning and tool result must reach the
        route, and the request must stay an ordinary continuation.
        """
        from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.codex_collaboration_dispatch import (
            normalize_codex_collaboration_dispatch_body,
        )
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
            audit_build,
            session_affinity,
        )

        request = _make_request()
        candidate = _candidate()
        _set_selection_candidates((candidate,))
        _set_selection_runtime(
            "_extract_client_product_label", lambda r, b: "codex_exec/0.172.0"
        )
        _set_selection_runtime(
            "_resolve_codex_session_key", lambda r, b, *, alias_model: "child"
        )
        _set_selection_runtime(
            "_has_continuation_state",
            audit_build._codex_auto_agent_request_has_continuation_state,
        )
        _set_selection_runtime(
            "_has_account_bound_state",
            audit_build._aawm_auto_agent_audit_request_has_account_bound_state,
        )
        owned_record = {
            "state": "owned",
            "owner": "owner-child",
            "attributes": {
                "provider": "openai",
                "model": "gpt-4o",
                "route_family": "openai_responses_adapter",
            },
        }

        async def _owned(**_kwargs):
            return (owned_record, "child-owner", None)

        monkeypatch.setattr(
            session_affinity, "get_session_owner_record", _owned
        )
        _set_selection_runtime(
            "_get_codex_session_affinity",
            AsyncMock(
                return_value={
                    "provider": "openai",
                    "model": "gpt-4o",
                    "route_family": "openai_responses_adapter",
                    "last_resort": False,
                }
            ),
        )
        _set_selection_runtime(
            "_find_codex_auto_agent_affinity_candidate",
            lambda *_args, **_kwargs: {
                "provider": "openai",
                "model": "gpt-4o",
                "route_family": "openai_responses_adapter",
                "last_resort": False,
            },
        )
        _set_selection_runtime(
            "_build_codex_auto_agent_affinity_candidate_state",
            AsyncMock(
                return_value={
                    "candidate": candidate,
                    "lane_key": "openai:gpt-4o",
                    "cooldown_seconds": 0.0,
                    "skip_reason": None,
                    "cooldown_state_source": "local_fallback",
                }
            ),
        )

        frame = '{"cfg047":1,"encoding":"text","text":"Report the balance."}'
        parent_reasoning = {
            "type": "reasoning",
            "id": "rs_parent",
            "summary": [],
            "encrypted_content": (
                "aawm_erp:v1:openai:gpt-6.2-sol:codex_responses:opaque-parent-state"
            ),
        }
        child_reasoning = {
            "type": "reasoning",
            "id": "rs_child",
            "summary": [],
            "encrypted_content": (
                "aawm_erp:v1:openai:gpt-6.2-sol:codex_responses:opaque-child-state"
            ),
        }
        child_exec_pair = (
            {
                "type": "custom_tool_call",
                "id": "ctc_child",
                "call_id": "call_exec_child",
                "name": "exec",
                "input": "ls",
                "status": "completed",
            },
            {
                "type": "custom_tool_call_output",
                "id": "ctco_child",
                "call_id": "call_exec_child",
                "output": [{"type": "input_text", "text": "report.txt"}],
            },
        )
        body = {
            "model": "basic",
            "client_metadata": {
                "thread_id": "child",
                "x-codex-parent-thread-id": "parent",
            },
            "input": [
                {
                    "type": "message",
                    "id": "msg_dev",
                    "role": "developer",
                    "content": [{"type": "input_text", "text": "You are a worker."}],
                },
                {
                    "type": "function_call_output",
                    "id": "fco_goal",
                    "name": "goal_objective",
                    "namespace": "agent",
                    "output": "Report the balance.",
                },
                parent_reasoning,
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_fork",
                    "namespace": "collaboration",
                    "name": "spawn_agent",
                    "status": "completed",
                    "arguments": json.dumps(
                        {
                            "agent_type": "work",
                            "task_name": "child",
                            "message": frame,
                        }
                    ),
                },
                {
                    "type": "function_call_output",
                    "id": "output_fork",
                    "call_id": "call_fork",
                    "output": "aborted",
                },
                {
                    "type": "agent_message",
                    "id": "new_task",
                    "recipient": "/root/child",
                    "author": "/root",
                    "content": [
                        {
                            "type": "input_text",
                            "text": (
                                "Message Type: NEW_TASK\nTask name: /root/child\n"
                                "Sender: /root\nPayload:\n"
                            ),
                        },
                        {"type": "encrypted_content", "encrypted_content": frame},
                    ],
                },
                child_reasoning,
                *child_exec_pair,
            ],
        }
        effective_body = normalize_codex_collaboration_dispatch_body(body)
        parent_index = next(
            index
            for index, item in enumerate(effective_body["input"])
            if item.get("id") == "rs_parent"
        )
        child_index = next(
            index
            for index, item in enumerate(effective_body["input"])
            if item.get("id") == "rs_child"
        )

        result = await selection._select_codex_auto_agent_candidate(
            request=request, request_body=effective_body
        )

        assert result["request_mode"] == "ordinary_continuation"
        assert result["candidate"]["provider"] == "openai"
        assert result["selection_reason"] == "session_owner_pin"
        assert result["_stock_fork_opaque_reasoning_indexes"] == (parent_index,)
        assert result["_stock_fork_goal_output_indexes"] == (1,)
        assert result["_stock_fork_prefix_end"] == child_index
        assert result["_stock_fork_body_fingerprint"] == (
            session_affinity.session_owner_body_fingerprint(
                {
                    **effective_body,
                    "input": effective_body["input"][:child_index],
                }
            )
        )
        # The inbound body is never mutated, including the child's items.
        assert effective_body["input"][child_index] is child_reasoning
        assert effective_body["input"][parent_index] is parent_reasoning

    @pytest.mark.asyncio
    async def test_codex_continuation_without_owner_still_redispatches(self):
        request = _make_request()
        candidates = (_candidate("openai", "gpt-4o"),)
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing.snapshot_select import (
            SelectionEnumeration,
        )

        mock_enum = SelectionEnumeration(candidates=candidates, commit_token=None)
        _set_selection_runtime("_has_continuation_state", lambda v: True)
        _set_selection_runtime(
            "_extract_client_product_label", lambda r, b: "Codex/0.154.0"
        )
        with patch.dict(
            selection._select_codex_auto_agent_candidate.__globals__,
            {
                "_resolve_aawm_alias_selection_enumeration": (
                    lambda request, canonical_alias, *, ingress, client_product_label=None: mock_enum
                )
            },
        ):
            with pytest.raises(HTTPException) as orig:
                await selection._select_codex_auto_agent_candidate(
                    request=request,
                    request_body={
                        "model": "basic",
                        "input": [
                            {"role": "assistant", "content": "PONG"},
                            {
                                "type": "function_call_output",
                                "call_id": "call_date",
                                "output": "Thu 17 Sep 2026 07:20:50 PM EDT",
                            },
                        ],
                    },
                )
        assert orig.value.status_code == 409
        detail = orig.value.detail
        error = detail["error"] if isinstance(detail, dict) else {}
        assert error.get("code") == "aawm_session_owner_redispatch_required"
        assert detail.get("failure_phase") == "session_owner_continuation_no_owner_affinity"
        assert "state=missing" in str(detail.get("redispatch_reason") or "")

    @pytest.mark.asyncio
    async def test_ohmypi_previous_response_id_without_owner_still_redispatches(self):
        request = _make_request()
        candidates = (_candidate("openai", "gpt-4o"),)
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing.snapshot_select import (
            SelectionEnumeration,
        )

        mock_enum = SelectionEnumeration(candidates=candidates, commit_token=None)
        _set_selection_runtime("_has_continuation_state", lambda v: True)
        _set_selection_runtime(
            "_extract_client_product_label", lambda r, b: "Ohmypi/18.2.4"
        )
        with patch.dict(
            selection._select_codex_auto_agent_candidate.__globals__,
            {
                "_resolve_aawm_alias_selection_enumeration": (
                    lambda request, canonical_alias, *, ingress, client_product_label=None: mock_enum
                )
            },
        ):
            with pytest.raises(HTTPException) as orig:
                await selection._select_codex_auto_agent_candidate(
                    request=request,
                    request_body={
                        "model": "basic",
                        "previous_response_id": "resp_ohmypi",
                    },
                )
        assert orig.value.status_code == 409
        detail = orig.value.detail
        error = detail["error"] if isinstance(detail, dict) else {}
        assert error.get("code") == "aawm_session_owner_redispatch_required"

    @pytest.mark.asyncio
    async def test_unknown_client_continuation_without_owner_still_redispatches(self):
        request = _make_request()
        candidates = (_candidate("openai", "gpt-4o"),)
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing.snapshot_select import (
            SelectionEnumeration,
        )

        mock_enum = SelectionEnumeration(candidates=candidates, commit_token=None)
        _set_selection_runtime("_has_continuation_state", lambda v: True)
        _set_selection_runtime(
            "_extract_client_product_label", lambda r, b: "mytool/1.0"
        )
        with patch.dict(
            selection._select_codex_auto_agent_candidate.__globals__,
            {
                "_resolve_aawm_alias_selection_enumeration": (
                    lambda request, canonical_alias, *, ingress, client_product_label=None: mock_enum
                )
            },
        ):
            with pytest.raises(HTTPException) as orig:
                await selection._select_codex_auto_agent_candidate(
                    request=request,
                    request_body={
                        "model": "basic",
                        "input": [
                            {"role": "assistant", "content": "PONG"},
                            {
                                "type": "function_call_output",
                                "call_id": "call_date",
                                "output": "Thu 17 Sep 2026 07:20:50 PM EDT",
                            },
                        ],
                    },
                )
        assert orig.value.status_code == 409
        detail = orig.value.detail
        error = detail["error"] if isinstance(detail, dict) else {}
        assert error.get("code") == "aawm_session_owner_redispatch_required"
        assert detail.get("failure_phase") == "session_owner_continuation_no_owner_affinity"

    @pytest.mark.asyncio
    async def test_fresh_redispatch_ordinal_falls_back_to_next_candidate(self):
        request = _make_request()
        candidates = (
            _candidate("openai", "gpt-4o"),
            _candidate("xai", "grok-4"),
        )
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing.snapshot_select import (
            SelectionEnumeration,
        )

        mock_enum = SelectionEnumeration(candidates=candidates, commit_token=None)

        async def _codex_cooldown(key: str) -> tuple[float, str]:
            if "gpt-4o" in key:
                return (60.0, "memory")
            return (0.0, "local_fallback")

        _set_selection_runtime("_has_continuation_state", lambda v: True)
        _set_selection_runtime(
            "_get_codex_session_affinity",
            AsyncMock(
                return_value={
                    "provider": "openai",
                    "model": "gpt-4o",
                    "route_family": "openai_responses_adapter",
                    "last_resort": False,
                }
            ),
        )
        _set_selection_runtime("_get_codex_active_cooldown_state", _codex_cooldown)

        with patch.dict(
            selection._select_codex_auto_agent_candidate.__globals__,
            {
                "_resolve_aawm_alias_selection_enumeration": (
                    lambda request, canonical_alias, *, ingress, client_product_label=None: mock_enum
                )
            },
        ):
            result = await selection._select_codex_auto_agent_candidate(
                request=request,
                request_body={"model": "basic", "litellm_metadata": {"redispatch_ordinal": "2"}},
            )
        assert result["selection_reason"] == "first_available"
        assert result["candidate"]["provider"] == "xai"
        assert result["request_mode"] == "fresh_redispatch"
        assert result["redispatch_ordinal"] == 2
        assert result["affinity_bypassed"] is True

    @pytest.mark.asyncio
    async def test_deterministic_exclusion_advances_real_selector(self):
        request = _make_request()
        candidates = (
            _candidate("openai", "gpt-4o"),
            _candidate("xai", "grok-4"),
        )
        mock_enum = SelectionEnumeration(candidates=candidates, commit_token=None)

        with patch.dict(
            selection._select_codex_auto_agent_candidate.__globals__,
            {
                "_resolve_aawm_alias_selection_enumeration": (
                    lambda request, canonical_alias, *, ingress, client_product_label=None: mock_enum
                )
            },
        ):
            result = await selection._select_codex_auto_agent_candidate(
                request=request,
                request_body={"model": "basic"},
                excluded_candidate_keys=frozenset(
                    {"openai:gpt-4o:openai:primary"}
                ),
            )

        assert result["candidate"]["provider"] == "xai"
        assert result["skipped"][0]["reason"] == "candidate_ineligible"
        assert result["skipped"][0]["cooldown_state_source"] == "local_fallback"
        assert (
            getattr(
                request.state,
                "aawm_alias_request_local_cooldown_until",
                None,
            )
            is None
        )
        assert (
            getattr(
                request.state,
                "aawm_alias_request_local_excluded_keys",
                None,
            )
            is None
        )

    @pytest.mark.asyncio
    async def test_nvidia_candidate_cooldown_traverses_and_recovers_after_expiry(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        clock = [100.0]
        monkeypatch.setattr(selection.time, "monotonic", lambda: clock[0])
        manager = AliasRoutingStateManager()
        _set_selection_runtime_value("alias_routing_state", manager, monkeypatch)
        _set_selection_runtime_value(
            "_codex_auto_agent_candidate_key",
            lambda candidate, lane_key, cooldown_identity_tag=None: (
                lane_keys._codex_auto_agent_candidate_key(
                    candidate,
                    lane_key,
                    cooldown_identity_tag=cooldown_identity_tag,
                )
            ),
            monkeypatch,
        )
        first = _nvidia_candidate("nvidia/acme/future-model")
        second = _nvidia_candidate("nvidia/acme/backup-model")
        _set_selection_candidates((first, second))

        async def _manager_cooldown_state(key: str) -> tuple[float, str]:
            remaining = manager.codex.get_memory_cooldown_remaining(key)
            return (
                remaining,
                "memory" if remaining > 0 else "local_fallback",
            )

        _set_selection_runtime_value(
            "_get_codex_active_cooldown_state",
            _manager_cooldown_state,
            monkeypatch,
        )
        first_key = lane_keys._codex_auto_agent_candidate_key(
            first,
            CODEX_AUTO_AGENT_NVIDIA_LANE_KEY,
            cooldown_identity_tag=first["cooldown_identity_tag"],
        )
        second_key = lane_keys._codex_auto_agent_candidate_key(
            second,
            CODEX_AUTO_AGENT_NVIDIA_LANE_KEY,
            cooldown_identity_tag=second["cooldown_identity_tag"],
        )
        assert first_key == (
            "halias:basic:nvidia:nvidia/acme/future-model:"
            "codex_nvidia_completion_adapter:nvidia:"
            "nvidia/acme/future-model:nvidia_nim"
        )
        assert second_key != first_key
        assert CODEX_AUTO_AGENT_NVIDIA_LANE_KEY == "nvidia_nim"
        manager.codex.set_cooldown_memory(first_key, 10.0)

        cooled = await selection._select_codex_auto_agent_candidate(
            request=_make_request(),
            request_body={"model": "basic"},
        )

        assert cooled["candidate"]["model"] == second["model"]
        assert cooled["skipped"][0]["model"] == first["model"]
        assert cooled["skipped"][0]["lane_key"] == CODEX_AUTO_AGENT_NVIDIA_LANE_KEY
        assert cooled["skipped"][0]["cooldown_seconds"] > 9.0

        clock[0] = 111.0
        recovered = await selection._select_codex_auto_agent_candidate(
            request=_make_request(),
            request_body={"model": "basic"},
        )

        assert recovered["candidate"]["model"] == first["model"]
        assert recovered["skipped"] == []
        assert manager.codex.get_memory_cooldown_remaining(first_key) == 0.0

    @pytest.mark.asyncio
    async def test_semantic_marker_progresses_fresh_selection_in_compiled_order(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        manager = AliasRoutingStateManager()
        _set_selection_runtime_value("alias_routing_state", manager, monkeypatch)
        candidates = (
            _candidate("cursor_agent", "cursor-work"),
            _candidate("xai", "grok-work"),
        )
        _set_selection_candidates(candidates)

        first = await selection._select_codex_auto_agent_candidate(
            request=_make_request(),
            request_body={"model": "basic"},
        )
        assert first["candidate"]["provider"] == "cursor_agent"
        marker = await manager.mark_candidate_semantic_ineligibility(
            alias_family="codex",
            candidate_key=first["cooldown_key"],
            reason="unsupported",
            ttl_seconds=60.0,
        )
        assert marker is not None

        second = await selection._select_codex_auto_agent_candidate(
            request=_make_request(),
            request_body={"model": "basic"},
        )
        assert second["candidate"]["provider"] == "xai"
        skipped_cursor = next(
            candidate
            for candidate in second["skipped"]
            if candidate["provider"] == "cursor_agent"
        )
        assert skipped_cursor["reason"] == "candidate_ineligible"
        assert skipped_cursor["candidate_semantic_ineligibility_reason"] == (
            "unsupported"
        )
        assert skipped_cursor["candidate_semantic_ineligibility_state_source"] == (
            "memory"
        )

    @pytest.mark.asyncio
    async def test_semantic_marker_is_ignored_for_previous_response_id_when_classifier_is_false(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        manager = AliasRoutingStateManager()
        _set_selection_runtime_value("alias_routing_state", manager, monkeypatch)
        candidates = (
            _candidate("cursor_agent", "cursor-work"),
            _candidate("xai", "grok-work"),
        )
        _set_selection_candidates(candidates)
        first = await selection._select_codex_auto_agent_candidate(
            request=_make_request(),
            request_body={"model": "basic"},
        )
        await manager.mark_candidate_semantic_ineligibility(
            alias_family="codex",
            candidate_key=first["cooldown_key"],
            reason="unsupported",
            ttl_seconds=60.0,
        )
        _set_selection_runtime_value(
            "_has_continuation_state",
            lambda _body: False,
            monkeypatch,
        )

        continuation = await selection._select_codex_auto_agent_candidate(
            request=_make_request(),
            request_body={
                "model": "basic",
                "previous_response_id": "resp-existing",
            },
        )

        assert continuation["request_mode"] == "fresh"
        assert continuation["candidate"]["provider"] == "cursor_agent"
        assert not continuation["skipped"]

    @pytest.mark.asyncio
    async def test_semantic_marker_is_ignored_for_account_bound_selection(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        manager = AliasRoutingStateManager()
        _set_selection_runtime_value("alias_routing_state", manager, monkeypatch)
        candidates = (
            _candidate("cursor_agent", "cursor-work"),
            _candidate("xai", "grok-work"),
        )
        _set_selection_candidates(candidates)
        first = await selection._select_codex_auto_agent_candidate(
            request=_make_request(),
            request_body={"model": "basic"},
        )
        await manager.mark_candidate_semantic_ineligibility(
            alias_family="codex",
            candidate_key=first["cooldown_key"],
            reason="unsupported",
            ttl_seconds=60.0,
        )
        _set_selection_runtime_value(
            "_has_account_bound_state",
            lambda _body: True,
            monkeypatch,
        )

        account_bound = await selection._select_codex_auto_agent_candidate(
            request=_make_request(),
            request_body={"model": "basic", "encrypted_content": "opaque"},
        )

        assert account_bound["candidate"]["provider"] == "cursor_agent"
        assert account_bound["has_account_bound_state"] is True
        assert account_bound["in_flight_session"] is False
        assert not account_bound["skipped"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "state_path",
        ["affinity_bypassed", "effective_session_owner"],
    )
    async def test_semantic_marker_is_ignored_for_in_flight_or_owned_selection(
        self,
        monkeypatch: pytest.MonkeyPatch,
        state_path: str,
    ) -> None:
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
            session_affinity as sa,
        )

        manager = AliasRoutingStateManager()
        _set_selection_runtime_value("alias_routing_state", manager, monkeypatch)
        candidates = (
            _candidate("cursor_agent", "cursor-work"),
            _candidate("xai", "grok-work"),
        )
        _set_selection_candidates(candidates)
        first = await selection._select_codex_auto_agent_candidate(
            request=_make_request(),
            request_body={"model": "basic"},
        )
        await manager.mark_candidate_semantic_ineligibility(
            alias_family="codex",
            candidate_key=first["cooldown_key"],
            reason="unsupported",
            ttl_seconds=60.0,
        )
        request_body: dict[str, Any] = {"model": "basic"}
        if state_path == "affinity_bypassed":
            request_body["litellm_metadata"] = {"redispatch_ordinal": 1}
            _set_selection_runtime_value(
                "_get_codex_session_affinity",
                AsyncMock(
                    return_value={
                        "provider": "cursor_agent",
                        "model": "cursor-work",
                        "route_family": "cursor_agent_responses_adapter",
                        "last_resort": False,
                    }
                ),
                monkeypatch,
            )
        else:
            monkeypatch.setattr(
                sa,
                "request_has_effective_session_identity",
                lambda _request: True,
            )

        owned = await selection._select_codex_auto_agent_candidate(
            request=_make_request(),
            request_body=request_body,
        )

        assert owned["candidate"]["provider"] == "cursor_agent"
        assert owned["in_flight_session"] is True
        assert not owned["skipped"]

    def test_semantic_marker_expires_and_candidate_key_stays_stable(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        manager = AliasRoutingStateManager()
        clock = [100.0]
        monkeypatch.setattr(
            state_module.time,
            "monotonic",
            lambda: clock[0],
        )
        key_candidate = {
            "provider": "cursor_agent",
            "model": "cursor-work",
            "route_family": "cursor_agent_responses_adapter",
            "cooldown_identity_tag": "alias:work:cursor_agent:cursor-work:cursor",
        }
        key_before = lane_keys._codex_auto_agent_candidate_key(
            key_candidate,
            "cursor-agent",
        )
        key_candidate["config_epoch_tag"] = "new-snapshot"
        key_after = lane_keys._codex_auto_agent_candidate_key(
            key_candidate,
            "cursor-agent",
        )
        assert key_before == key_after

        marker = manager.codex.set_candidate_semantic_ineligibility_memory(
            key_before,
            reason="unsupported",
            ttl_seconds=30.0,
        )
        assert marker is not None
        assert manager.codex.get_candidate_semantic_ineligibility_memory(
            key_before
        ) is not None
        clock[0] = 131.0
        assert (
            manager.codex.get_candidate_semantic_ineligibility_memory(key_before)
            is None
        )

    @pytest.mark.asyncio
    async def test_candidate_cooldown_excludes_only_exact_identity_until_expiry(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        manager = AliasRoutingStateManager()
        monkeypatch.setattr(
            manager,
            "get_candidate_semantic_ineligibility",
            AsyncMock(return_value=None),
        )
        clock = [100.0]
        monkeypatch.setattr(state_module.time, "monotonic", lambda: clock[0])
        _set_selection_runtime_value("alias_routing_state", manager, monkeypatch)
        candidates = (
            _candidate("cursor_agent", "cursor-work"),
            _candidate("cursor_agent", "cursor-sibling"),
            _candidate("openrouter", "openrouter-work"),
            _candidate("xai", "grok-work"),
        )
        _set_selection_candidates(candidates)

        active_calls: list[str] = []

        async def _active_cooldown(key: str) -> tuple[float, str]:
            active_calls.append(key)
            return manager.codex.peek_cooldown_remaining(key), "memory"

        _set_selection_runtime_value(
            "_get_codex_active_cooldown_state",
            _active_cooldown,
            monkeypatch,
        )

        first = await selection._select_codex_auto_agent_candidate(
            request=_make_request(),
            request_body={"model": "basic"},
        )
        selected_key = first["cooldown_key"]
        manager.codex.set_cooldown_memory(selected_key, 300.0)

        during_cooldown = await selection._select_codex_auto_agent_candidate(
            request=_make_request(),
            request_body={"model": "basic"},
        )

        assert during_cooldown["candidate"]["model"] == "cursor-sibling", (
            selected_key,
            active_calls,
            manager.codex.cooldown_until_monotonic_by_key,
            during_cooldown,
        )
        assert [
            skipped["model"] for skipped in during_cooldown["skipped"]
        ] == ["cursor-work"]
        assert during_cooldown["skipped"][0]["cooldown_state_source"] == "memory"
        assert during_cooldown["skipped"][0]["cooldown_seconds"] == 300.0

        clock[0] = 401.0
        after_expiry = await selection._select_codex_auto_agent_candidate(
            request=_make_request(),
            request_body={"model": "basic"},
        )

        assert after_expiry["candidate"]["model"] == "cursor-work"
        assert after_expiry["skipped"] == []
        assert manager.codex.get_memory_cooldown_remaining(selected_key) == 0.0

    @pytest.mark.asyncio
    async def test_semantic_marker_durable_write_is_bounded_and_keyed_by_candidate(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        manager = AliasRoutingStateManager()
        write = AsyncMock(return_value=True)
        monkeypatch.setattr(
            durable,
            "write_aawm_alias_routing_durable_payload",
            write,
        )
        marker = await manager.mark_candidate_semantic_ineligibility(
            alias_family="codex",
            candidate_key="cursor_agent:cursor-work:cursor-agent",
            reason="unsupported",
            ttl_seconds=99999.0,
        )

        assert marker is not None
        assert marker["state_source"] == "durable_cache"
        assert write.await_args is not None
        assert write.await_args.kwargs["state_kind"] == (
            "candidate_semantic_ineligibility"
        )
        assert write.await_args.kwargs["state_key"] == (
            "cursor_agent:cursor-work:cursor-agent"
        )
        assert write.await_args.kwargs["ttl_seconds"] == 1800.0

    @pytest.mark.asyncio
    async def test_excluded_candidate_keeps_active_cooldown_reason(self):
        request = _make_request()
        candidates = (
            _candidate("openai", "gpt-4o"),
            _candidate("xai", "grok-4"),
        )
        mock_enum = SelectionEnumeration(candidates=candidates, commit_token=None)

        async def _codex_cooldown(key: str) -> tuple[float, str]:
            if "gpt-4o" in key:
                return (60.0, "durable_cache")
            return (0.0, "local_fallback")

        _set_selection_runtime("_get_codex_active_cooldown_state", _codex_cooldown)

        with patch.dict(
            selection._select_codex_auto_agent_candidate.__globals__,
            {
                "_resolve_aawm_alias_selection_enumeration": (
                    lambda request, canonical_alias, *, ingress, client_product_label=None: mock_enum
                )
            },
        ):
            result = await selection._select_codex_auto_agent_candidate(
                request=request,
                request_body={"model": "basic"},
                excluded_candidate_keys=frozenset(
                    {"openai:gpt-4o:openai:primary"}
                ),
            )

        assert result["candidate"]["provider"] == "xai"
        skipped = next(
            candidate
            for candidate in result["skipped"]
            if candidate["provider"] == "openai"
        )
        assert skipped["reason"] == "cooldown"
        assert skipped["cooldown_seconds"] == 60.0
        assert skipped["cooldown_state_source"] == "durable_cache"

    @pytest.mark.asyncio
    async def test_alibaba_model_cooldown_preserves_exact_route_and_order_on_repeated_selection(
        self,
    ) -> None:
        candidates = _alibaba_candidates()
        first_key = lane_keys._codex_auto_agent_candidate_key(
            candidates[0],
            CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_LANE_KEY,
        )
        second_key = lane_keys._codex_auto_agent_candidate_key(
            candidates[1],
            CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_LANE_KEY,
        )
        cooldown_keys: list[str] = []

        async def _cooldown_state(key: str) -> tuple[float, str]:
            cooldown_keys.append(key)
            if key == first_key:
                return (60.0, "memory")
            return (0.0, "local_fallback")

        _set_selection_candidates(candidates)
        _set_selection_runtime("_get_codex_active_cooldown_state", _cooldown_state)

        for _ in range(2):
            result = await selection._select_codex_auto_agent_candidate(
                request=_make_request(),
                request_body={"model": "basic"},
            )
            assert result["candidate"] == candidates[1]
            skipped = [
                candidate
                for candidate in result["skipped"]
                if candidate["model"] == candidates[0]["model"]
            ]
            assert len(skipped) == 1
            assert skipped[0]["provider"] == candidates[0]["provider"]
            assert skipped[0]["route_family"] == candidates[0]["route_family"]
            assert skipped[0]["last_resort"] is False
            assert skipped[0]["cooldown_seconds"] == 60.0
            assert skipped[0]["reason"] == "cooldown"
            assert skipped[0]["lane_key"] == CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_LANE_KEY

        assert first_key in cooldown_keys
        assert second_key in cooldown_keys
        # Identity-less candidates have no hashed account key, so the shared
        # policy key is not consulted.
        assert (
            CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_ACCOUNT_QUOTA_COOLDOWN_KEY
            not in cooldown_keys
        )
        assert _alibaba_account_cooldown_key() not in cooldown_keys
        assert first_key != CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_ACCOUNT_QUOTA_COOLDOWN_KEY
        assert second_key != CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_ACCOUNT_QUOTA_COOLDOWN_KEY

    @pytest.mark.asyncio
    async def test_alibaba_model_cooldown_recovers_at_expiry(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        candidates = _alibaba_candidates()
        first_key = lane_keys._codex_auto_agent_candidate_key(
            candidates[0],
            CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_LANE_KEY,
        )
        manager = AliasRoutingStateManager()
        clock = [100.0]
        monkeypatch.setattr(state_module.time, "monotonic", lambda: clock[0])
        manager.codex.set_cooldown_memory(first_key, 10.0)

        async def _cooldown_state(key: str) -> tuple[float, str]:
            return (
                manager.codex.get_memory_cooldown_remaining(key),
                "memory",
            )

        _set_selection_candidates(candidates)
        _set_selection_runtime("_get_codex_active_cooldown_state", _cooldown_state)

        cooled = await selection._select_codex_auto_agent_candidate(
            request=_make_request(),
            request_body={"model": "basic"},
        )
        assert cooled["candidate"] == candidates[1]
        assert cooled["skipped"][0]["model"] == candidates[0]["model"]

        clock[0] = 110.0
        recovered = await selection._select_codex_auto_agent_candidate(
            request=_make_request(),
            request_body={"model": "basic"},
        )
        assert recovered["candidate"] == candidates[0]
        assert recovered["skipped"] == []
        assert first_key not in manager.codex.cooldown_until_monotonic_by_key

    @pytest.mark.asyncio
    async def test_opencode_model_cooldown_preserves_exact_route_and_ordered_fallback(
        self,
    ) -> None:
        candidates = _opencode_candidates()
        first_key = lane_keys._codex_auto_agent_candidate_key(
            candidates[0],
            CODEX_AUTO_AGENT_OPENCODE_LANE_KEY,
        )
        second_key = lane_keys._codex_auto_agent_candidate_key(
            candidates[1],
            CODEX_AUTO_AGENT_OPENCODE_LANE_KEY,
        )
        cooldown_keys: list[str] = []

        async def _cooldown_state(key: str) -> tuple[float, str]:
            cooldown_keys.append(key)
            if key == first_key:
                return (60.0, "memory")
            return (0.0, "local_fallback")

        _set_selection_candidates(candidates)
        _set_selection_runtime("_get_codex_active_cooldown_state", _cooldown_state)
        states = await selection._build_codex_auto_agent_candidate_states(
            _make_request(),
            alias_model="basic",
            candidates=candidates[:2],
        )

        selected = selection._select_available_state(
            _make_request(),
            states,
            ingress="codex",
            last_resort=False,
        )
        assert selected is not None
        assert selected["candidate"] == candidates[1]
        skipped = selection._build_auto_agent_skipped_candidates_from_states(states)
        assert len(skipped) == 1
        assert skipped[0]["provider"] == CODEX_AUTO_AGENT_OPENCODE_PROVIDER
        assert skipped[0]["model"] == candidates[0]["model"]
        assert skipped[0]["route_family"] == "codex_opencode_zen_adapter"
        assert skipped[0]["lane_key"] == CODEX_AUTO_AGENT_OPENCODE_LANE_KEY
        assert skipped[0]["cooldown_seconds"] == 60.0
        assert skipped[0]["reason"] == "cooldown"

        assert first_key in cooldown_keys
        assert second_key in cooldown_keys
        assert all(
            key not in cooldown_keys
            for key in (
                "opencode_zen:__account_quota__:opencode_zen",
            )
        )

    @pytest.mark.asyncio
    async def test_opencode_model_cooldown_recovers_at_expiry(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        candidates = _opencode_candidates()[:2]
        first_key = lane_keys._codex_auto_agent_candidate_key(
            candidates[0],
            CODEX_AUTO_AGENT_OPENCODE_LANE_KEY,
        )
        manager = AliasRoutingStateManager()
        clock = [100.0]
        monkeypatch.setattr(state_module.time, "monotonic", lambda: clock[0])
        manager.codex.set_cooldown_memory(first_key, 10.0)

        async def _cooldown_state(key: str) -> tuple[float, str]:
            return (
                manager.codex.get_memory_cooldown_remaining(key),
                "memory",
            )

        _set_selection_runtime("_get_codex_active_cooldown_state", _cooldown_state)

        cooled_states = await selection._build_codex_auto_agent_candidate_states(
            _make_request(),
            alias_model="basic",
            candidates=candidates,
        )
        cooled = selection._select_available_state(
            _make_request(),
            cooled_states,
            ingress="codex",
            last_resort=False,
        )
        assert cooled is not None
        assert cooled["candidate"] == candidates[1]

        clock[0] = 110.0
        recovered_states = await selection._build_codex_auto_agent_candidate_states(
            _make_request(),
            alias_model="basic",
            candidates=candidates,
        )
        recovered = selection._select_available_state(
            _make_request(),
            recovered_states,
            ingress="codex",
            last_resort=False,
        )
        assert recovered is not None
        assert recovered["candidate"] == candidates[0]
        assert first_key not in manager.codex.cooldown_until_monotonic_by_key

    @pytest.mark.asyncio
    async def test_alibaba_account_cooldown_suppresses_both_models_including_last_resort(
        self,
    ) -> None:
        request = _make_request()
        candidates = _bound_alibaba_candidates()
        account_key = _alibaba_account_cooldown_key()
        states: list[dict[str, Any]] = []
        state_keys: list[str] = []

        async def _cooldown_state(cooldown_key: str) -> tuple[float, str]:
            if cooldown_key == account_key:
                return (8434.5, "memory")
            return (0.0, "local_fallback")

        with patch.dict(
            selection._select_codex_auto_agent_candidate.__globals__,
            {
                "_resolve_aawm_alias_selection_enumeration": (
                    lambda request, canonical_alias, *, ingress, client_product_label=None: (
                        SelectionEnumeration(candidates=candidates, commit_token=None)
                    )
                ),
                "_get_codex_active_cooldown_state": _cooldown_state,
            },
        ):
            for candidate in candidates:
                state = await selection._build_codex_auto_agent_candidate_state(
                    request,
                    candidate_template=candidate,
                )
                states.append(state)
                state_keys.append(state["cooldown_key"])

        assert state_keys == [
            "alibaba_token_plan:alibaba_token_plan/qwen3.8-max:alibaba_token_plan",
            "alibaba_token_plan:alibaba_token_plan/qwen3.7-max:alibaba_token_plan",
        ]
        assert all(state["skip_reason"] == "account_quota_cooldown" for state in states)
        assert all(
            state["cooldown_seconds"] == 8434.5
            and state["cooldown_state_source"] == "alibaba_token_plan_account:memory"
            for state in states
        )

    @pytest.mark.asyncio
    async def test_alibaba_account_cooldown_hydrates_from_durable_cache_for_fresh_selection(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        import importlib

        importlib.import_module("litellm.proxy.proxy_server")
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
            session_affinity,
        )

        request = _make_request()
        candidates = _bound_alibaba_candidates()
        account_key = _alibaba_account_cooldown_key()
        durable_reads: list[str] = []
        durable_cache_reads: list[str] = []
        manager = AliasRoutingStateManager()
        previous_manager = cooldown_state._manager
        payload = {"expires_at_epoch": time.time() + 8434.5}
        canonical_cache_key = durable.build_aawm_alias_routing_durable_cache_key(
            alias_family="codex",
            state_kind="cooldown",
            state_key=account_key,
        )

        class _DurableCache:
            async def async_get_cache(self, *, key: str, **kwargs: Any) -> Any:
                durable_cache_reads.append(key)
                if key == canonical_cache_key:
                    return payload
                return None

        durable_cache = _DurableCache()

        async def _read_state(**kwargs: Any) -> dict[str, Any]:
            state_key = kwargs["state_key"]
            durable_reads.append(state_key)
            return await durable.read_aawm_alias_routing_state(**kwargs)

        async def _active_cooldown_state(key: str) -> tuple[float, str]:
            return await cooldown_state._get_codex_auto_agent_active_cooldown_state(
                key,
                _dual_cache_fn=lambda: durable_cache,
                _read_state_fn=lambda: _read_state,
            )

        cooldown_state.configure_cooldown_state_runtime(manager=manager)
        _set_selection_runtime("_get_codex_active_cooldown_state", _active_cooldown_state)
        monkeypatch.setattr(
            session_affinity,
            "get_session_owner_record",
            AsyncMock(return_value=(None, None, None)),
        )
        mock_enum = SelectionEnumeration(candidates=candidates, commit_token=None)
        try:
            with patch.dict(
                selection._select_codex_auto_agent_candidate.__globals__,
                {
                    "_resolve_aawm_alias_selection_enumeration": (
                        lambda request, canonical_alias, *, ingress, client_product_label=None: mock_enum
                    )
                },
            ):
                with pytest.raises(HTTPException) as exc_info:
                    await selection._select_codex_auto_agent_candidate(
                        request=request,
                        request_body={"model": "basic"},
                    )
        finally:
            cooldown_state._manager = previous_manager

        skipped = {
            candidate["model"]: candidate for candidate in exc_info.value.detail["candidates"]
        }
        assert set(skipped) == {
            "alibaba_token_plan/qwen3.8-max",
            "alibaba_token_plan/qwen3.7-max",
        }
        assert all(
            candidate["reason"] == "account_quota_cooldown"
            and candidate["cooldown_seconds"] > 0
            for candidate in skipped.values()
        )
        assert skipped["alibaba_token_plan/qwen3.8-max"][
            "cooldown_state_source"
        ] == "alibaba_token_plan_account:durable_cache"
        assert skipped["alibaba_token_plan/qwen3.7-max"][
            "cooldown_state_source"
        ] in {
            "alibaba_token_plan_account:durable_cache",
            "alibaba_token_plan_account:memory",
        }
        assert durable_reads.count(account_key) >= 1
        assert durable_cache_reads.count(canonical_cache_key) >= 1
        assert (
            manager.codex.cooldown_until_monotonic_by_key[account_key]
            > time.monotonic()
        )

    @pytest.mark.asyncio
    async def test_excluded_candidate_prefers_normalized_quota_terminal_reset(self):
        request = _make_request()
        candidate = _oauth_account_candidate()
        cooldown_key = "openai:gpt-5.3-codex:codex-oauth:account1:hash-account-1"
        quota_windows = [
            {
                "quota_period": "five_hour",
                "window_minutes": 300,
                "status": "fresh",
                "exhausted": True,
                "remaining_pct": 0,
                "reset_at": "2030-01-01T00:00:00Z",
            }
        ]
        _set_selection_candidates((candidate,))

        async def _candidate_state(
            _request,
            *,
            candidate_template,
            openai_lane_key=None,
            excluded_candidate_keys=None,
        ):
            lane_key = openai_lane_key or candidate_template["codex_oauth_lane_key"]
            state = {
                "candidate": candidate_template,
                "lane_key": lane_key,
                "cooldown_key": cooldown_key,
                "cooldown_seconds": 0.0,
                "cooldown_state_source": "local_fallback",
            }
            if excluded_candidate_keys and cooldown_key in excluded_candidate_keys:
                state["skip_reason"] = "candidate_ineligible"
            return state

        def _quota_state(state, *, account_hash=None):
            if account_hash == "hash-account-1":
                state["quota_exhausted_windows"] = quota_windows
            return state

        async def _candidate_contexts(_request, *, candidate_template, affinity=None):
            return [
                {
                    "candidate": candidate_template,
                    "lane_key": candidate_template["codex_oauth_lane_key"],
                    "auth_status": "ready",
                }
            ]

        restored = {
            "_build_codex_auto_agent_candidate_state": selection._build_codex_auto_agent_candidate_state,
            "_resolve_codex_oauth_account_candidate_contexts": selection._resolve_codex_oauth_account_candidate_contexts,
            "_hydrate_codex_oauth_quota_observations": selection._hydrate_codex_oauth_quota_observations,
            "_attach_normalized_quota_state": selection._attach_normalized_quota_state,
        }
        try:
            _set_selection_runtime(
                "_build_codex_auto_agent_candidate_state", _candidate_state
            )
            _set_selection_runtime(
                "_resolve_codex_oauth_account_candidate_contexts", _candidate_contexts
            )
            _set_selection_runtime(
                "_hydrate_codex_oauth_quota_observations", AsyncMock(return_value=None)
            )
            _set_selection_runtime("_attach_normalized_quota_state", _quota_state)

            with pytest.raises(HTTPException) as caught:
                await selection._select_codex_auto_agent_candidate(
                    request=request,
                    request_body={"model": "basic"},
                    excluded_candidate_keys=frozenset({cooldown_key}),
                )
        finally:
            for name, value in restored.items():
                _set_selection_runtime(name, value)

        assert caught.value.status_code == 429
        detail = caught.value.detail
        assert detail["candidates"][-1]["reason"] == "quota_exhausted"
        assert (
            detail["candidates"][-1]["cooldown_state_source"]
            == "normalized_quota_observation"
        )
        assert detail["terminal_reset"]["reason"] == "codex_oauth_quota_exhausted"
        assert detail["terminal_reset"]["next_reset_at"] == "2030-01-01T00:00:00Z"
        assert detail["terminal_reset"]["accounts"] == [
            {
                "account_hash": "hash-account-1",
                "account_label": "account1",
                "account_lane": "codex-oauth:account1:hash-account-1",
                "exhausted_windows": quota_windows,
            }
        ]

    def test_non_401_provider_terminal_error_does_not_plan_account_rotation(self):
        request = _make_request()
        candidate = _oauth_account_candidate()
        selection_state = {
            "candidate": candidate,
            "failover_ordinal": 0,
            "has_account_bound_state": False,
        }
        attempt = {
            "failure_phase": "direct_openai_provider_response",
            "attempted_provider_call": True,
            "error_status_code": 403,
        }

        assert not selection._plan_codex_oauth_account_failover(
            request,
            candidate=candidate,
            selection=selection_state,
            attempt_record=attempt,
            error_class="provider_terminal_error",
            has_continuation_state=False,
            has_previous_response_id=False,
            has_account_bound_state=False,
            provider_status_code=403,
        )
        assert not hasattr(
            request.state, "aawm_codex_oauth_request_local_failover_context"
        )


# ---------------------------------------------------------------------------
# Codex selector: last-resort
# ---------------------------------------------------------------------------


class TestCodexSelectorLastResort:
    @pytest.mark.asyncio
    async def test_last_resort_when_first_cooled(self):
        request = _make_request()
        candidates = (
            _candidate("openai", "gpt-4o"),
            _candidate("xai", "grok-4", last_resort=True),
        )
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing.snapshot_select import SelectionEnumeration

        mock_enum = SelectionEnumeration(candidates=candidates, commit_token=None)

        # Make openai candidate cooled
        async def _codex_cooldown(key: str) -> tuple[float, str]:
            if "gpt-4o" in key:
                return (60.0, "memory")
            return (0.0, "local_fallback")

        _set_selection_runtime(
            "_get_codex_active_cooldown_state",
            _codex_cooldown,
        )

        with patch.dict(
            selection._select_codex_auto_agent_candidate.__globals__,
            {
                "_resolve_aawm_alias_selection_enumeration": (
                    lambda request, canonical_alias, *, ingress, client_product_label=None: mock_enum
                )
            },
        ):
            result = await selection._select_codex_auto_agent_candidate(
                request=request,
                request_body={"model": "basic"},
        )
        assert result["selection_reason"] == "last_resort"
        assert result["candidate"]["provider"] == "xai"

    @pytest.mark.asyncio
    async def test_cooled_last_resort_is_not_selector_eligible(self):
        request = _make_request()
        candidates = (
            _candidate("openai", "gpt-4o"),
            _candidate("xai", "grok-4", last_resort=True),
        )
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing.snapshot_select import (
            SelectionEnumeration,
        )

        mock_enum = SelectionEnumeration(candidates=candidates, commit_token=None)

        async def _all_cooled(key: str) -> tuple[float, str]:
            return (120.0, "memory")

        _set_selection_runtime(
            "_get_codex_active_cooldown_state",
            _all_cooled,
        )

        with patch.dict(
            selection._select_codex_auto_agent_candidate.__globals__,
            {
                "_resolve_aawm_alias_selection_enumeration": (
                    lambda request, canonical_alias, *, ingress, client_product_label=None: mock_enum
                )
            },
        ):
            with pytest.raises(HTTPException) as vis:
                await selection._select_codex_auto_agent_candidate(
                    request=request,
                    request_body={"model": "basic"},
                )
        assert vis.value.status_code == 429
        assert vis.value.detail["error"]["code"] == (
            "aawm_codex_auto_agent_all_candidates_cooling_down"
        )


# ---------------------------------------------------------------------------
# Codex selector: all-cooled
# ---------------------------------------------------------------------------


class TestCodexSelectorAllCooled:
    @pytest.mark.asyncio
    async def test_all_cooled_raises_429(self):
        request = _make_request()
        candidates = (_candidate("openai", "gpt-4o"),)
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing.snapshot_select import SelectionEnumeration

        mock_enum = SelectionEnumeration(candidates=candidates, commit_token=None)

        async def _all_cooled(key: str) -> tuple[float, str]:
            return (120.0, "memory")

        _set_selection_runtime(
            "_get_codex_active_cooldown_state",
            _all_cooled,
        )

        with patch.dict(
            selection._select_codex_auto_agent_candidate.__globals__,
            {
                "_resolve_aawm_alias_selection_enumeration": (
                    lambda request, canonical_alias, *, ingress, client_product_label=None: mock_enum
                )
            },
        ):
            with pytest.raises(HTTPException) as exc_info:
                await selection._select_codex_auto_agent_candidate(
                    request=request,
                    request_body={"model": "basic"},
                )
        exc = exc_info.value
        assert exc.status_code == 429
        assert exc.detail["error"]["code"] == "aawm_codex_auto_agent_all_candidates_cooling_down"


# ---------------------------------------------------------------------------
# Codex selector: request-local exclusion
# ---------------------------------------------------------------------------


class TestCodexSelectorRequestLocalExclusion:
    @pytest.mark.asyncio
    async def test_request_local_exclusion_skips_candidate(self):
        request = _make_request()
        candidates = (
            _candidate("openai", "gpt-4o"),
            _candidate("xai", "grok-4"),
        )
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing.snapshot_select import SelectionEnumeration

        mock_enum = SelectionEnumeration(candidates=candidates, commit_token=None)

        # Pre-exclude the openai candidate via request-local state
        rl_key = selection._get_codex_auto_agent_request_local_cooldown_key(
            candidate=_candidate("openai", "gpt-4o"),
            lane_key="openai:primary",
        )
        selection._exclude_codex_auto_agent_request_local_candidate(request, cooldown_key=rl_key)

        with patch.dict(
            selection._select_codex_auto_agent_candidate.__globals__,
            {
                "_resolve_aawm_alias_selection_enumeration": (
                    lambda request, canonical_alias, *, ingress, client_product_label=None: mock_enum
                )
            },
        ):
            result = await selection._select_codex_auto_agent_candidate(
                request=request,
                request_body={"model": "basic"},
            )
        # openai excluded, xai selected
        assert result["candidate"]["provider"] == "xai"


class TestCodexSelectorRequestLocalLastResortSkip:
    @pytest.mark.asyncio
    async def test_last_resort_request_local_skipped(self):
        request = _make_request()
        candidates = (
            _candidate("openai", "gpt-4o"),
            _candidate("xai", "grok-4", last_resort=True),
        )
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing.snapshot_select import (
            SelectionEnumeration,
        )

        mock_enum = SelectionEnumeration(candidates=candidates, commit_token=None)
        last_resort = _candidate("xai", "grok-4", last_resort=True)
        rl_key = selection._get_codex_auto_agent_request_local_cooldown_key(
            candidate=last_resort,
            lane_key="xai:default",
        )
        selection._exclude_codex_auto_agent_request_local_candidate(
            request,
            cooldown_key=rl_key,
        )

        async def _cooldown(key: str) -> tuple[float, str]:
            return (60.0, "memory")

        _set_selection_runtime(
            "_get_codex_active_cooldown_state",
            _cooldown,
        )

        with patch.dict(
            selection._select_codex_auto_agent_candidate.__globals__,
            {
                "_resolve_aawm_alias_selection_enumeration": (
                    lambda request, canonical_alias, *, ingress, client_product_label=None: mock_enum
                )
            },
        ):
            with pytest.raises(HTTPException) as exc_info:
                await selection._select_codex_auto_agent_candidate(
                    request=request,
                    request_body={"model": "basic"},
                )
        assert exc_info.value.status_code == 429
        skipped = exc_info.value.detail["candidates"]
        assert any(
            candidate.get("reason") == "request_local_transient_failure"
            for candidate in skipped
        )


class TestCodexSelectorLastResortSkipBlocking:
    def test_select_available_state_rejects_quota_skipped_last_resort(self):
        request = _make_request()
        states = [
            {
                "candidate": _candidate("xai", "grok-4", last_resort=True),
                "cooldown_seconds": 0.0,
                "skip_reason": "quota_exhausted",
            },
        ]
        assert (
            selection._select_available_state(
                request,
                states,
                ingress="codex",
                last_resort=True,
            )
            is None
        )

    def test_select_available_state_rejects_auth_skipped_last_resort(self):
        request = _make_request()
        states = [
            {
                "candidate": _candidate("xai", "grok-4", last_resort=True),
                "cooldown_seconds": 300.0,
                "skip_reason": "auth_degraded",
            },
        ]
        assert (
            selection._select_available_state(
                request,
                states,
                ingress="codex",
                last_resort=True,
            )
            is None
        )

    @pytest.mark.asyncio
    async def test_codex_last_resort_quota_skip_stays_unavailable(self):
        request = _make_request()
        states = [
            {
                "candidate": _candidate("xai", "grok-4", last_resort=True),
                "lane_key": "xai:default",
                "cooldown_seconds": 0.0,
                "cooldown_state_source": "normalized_quota_observation",
                "skip_reason": "quota_exhausted",
            },
        ]

        async def _states(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
            return states

        with patch.dict(
            selection._select_codex_auto_agent_candidate.__globals__,
            {"_build_codex_auto_agent_candidate_states": _states},
        ):
            with pytest.raises(HTTPException) as exc_info:
                await selection._select_codex_auto_agent_candidate(
                    request=request,
                    request_body={"model": "basic"},
                )
        exc = exc_info.value
        assert exc.status_code == 429
        assert (
            exc.detail["error"]["code"]
            == "aawm_codex_auto_agent_all_candidates_cooling_down"
        )
        assert any(
            candidate.get("reason") == "quota_exhausted"
            for candidate in exc.detail["candidates"]
        )


# ---------------------------------------------------------------------------
# Anthropic selector: first-choice
# ---------------------------------------------------------------------------


class TestAnthropicSelectorFirstChoice:
    @pytest.mark.asyncio
    async def test_first_available_selected(self):
        request = _make_request()
        candidates = (
            _candidate("anthropic", "claude-sonnet-4-20250514"),
            _candidate("openai", "gpt-4o", last_resort=True),
        )
        _set_selection_candidates(candidates)
        _set_selection_runtime("_has_continuation_state", lambda v: True)

        result = await selection._select_anthropic_auto_agent_candidate(
            request=request,
            request_body={"model": "basic"},
        )
        assert result["selection_reason"] == "first_available"
        assert result["candidate"]["provider"] == "anthropic"
        assert result["request_mode"] == "ordinary_continuation"
        assert result["redispatch_ordinal"] is None
        assert result["affinity_bypassed"] is False

    @pytest.mark.asyncio
    async def test_fresh_redispatch_ordinal_falls_back_to_next_candidate(self):
        request = _make_request()
        candidates = (
            _candidate("anthropic", "claude-sonnet-4-20250514"),
            _candidate("openai", "gpt-4o"),
        )
        _set_selection_candidates(candidates)

        async def _anthropic_cooldown(key: str) -> tuple[float, str]:
            if "claude" in key:
                return (120.0, "memory")
            return (0.0, "local_fallback")

        async def _openai_merged_cooldown(key: str) -> tuple[float, str]:
            return (0.0, "local_fallback")

        _set_selection_runtime("_has_continuation_state", lambda v: True)
        _set_selection_runtime(
            "_get_anthropic_session_affinity",
            AsyncMock(
                return_value={
                    "provider": "anthropic",
                    "model": "claude-sonnet-4-20250514",
                    "route_family": "anthropic_responses_adapter",
                    "last_resort": False,
                }
            ),
        )
        _set_selection_runtime("_get_anthropic_active_cooldown_state", _anthropic_cooldown)
        _set_selection_runtime(
            "_get_anthropic_merged_codex_openai_cooldown_state",
            _openai_merged_cooldown,
        )

        result = await selection._select_anthropic_auto_agent_candidate(
            request=request,
            request_body={"model": "basic", "litellm_metadata": {"redispatch_ordinal": "2"}},
        )
        assert result["selection_reason"] == "first_available"
        assert result["candidate"]["provider"] == "openai"
        assert result["request_mode"] == "fresh_redispatch"
        assert result["redispatch_ordinal"] == 2
        assert result["affinity_bypassed"] is True

    @pytest.mark.asyncio
    async def test_deterministic_exclusion_advances_real_selector(self):
        request = _make_request()
        candidates = (
            _candidate("anthropic", "claude-sonnet-4-20250514"),
            _candidate("openai", "gpt-4o"),
        )
        _set_selection_candidates(candidates)
        result = await selection._select_anthropic_auto_agent_candidate(
            request=request,
            request_body={"model": "basic"},
            excluded_candidate_keys=frozenset(
                {"anthropic:claude-sonnet-4-20250514:anthropic:primary"}
            ),
        )

        assert result["candidate"]["provider"] == "openai"
        assert result["skipped"][0]["reason"] == "candidate_ineligible"
        assert result["skipped"][0]["cooldown_state_source"] == "local_fallback"

    @pytest.mark.asyncio
    async def test_excluded_candidate_keeps_active_cooldown_reason(self):
        request = _make_request()
        candidates = (
            _candidate("anthropic", "claude-sonnet-4-20250514"),
            _candidate("openai", "gpt-4o"),
        )
        _set_selection_candidates(candidates)

        async def _cooled(key: str) -> tuple[float, str]:
            if "claude" in key:
                return (60.0, "durable_cache")
            return (0.0, "local_fallback")

        _set_selection_runtime(
            "_get_anthropic_active_cooldown_state",
            _cooled,
        )
        _set_selection_runtime(
            "_get_anthropic_merged_codex_openai_cooldown_state",
            _cooled,
        )
        result = await selection._select_anthropic_auto_agent_candidate(
            request=request,
            request_body={"model": "basic"},
            excluded_candidate_keys=frozenset(
                {"anthropic:claude-sonnet-4-20250514:anthropic:primary"}
            ),
        )

        assert result["candidate"]["provider"] == "openai"
        skipped = next(
            candidate
            for candidate in result["skipped"]
            if candidate["provider"] == "anthropic"
        )
        assert skipped["reason"] == "cooldown"
        assert skipped["cooldown_seconds"] == 60.0
        assert skipped["cooldown_state_source"] == "durable_cache"


# ---------------------------------------------------------------------------
# Anthropic selector: all-cooled
# ---------------------------------------------------------------------------


class TestAnthropicSelectorAllCooled:
    @pytest.mark.asyncio
    async def test_all_cooled_raises_429(self):
        request = _make_request()
        candidates = (_candidate("anthropic", "claude-sonnet-4-20250514"),)
        _set_selection_candidates(candidates)

        async def _all_cooled(key: str) -> tuple[float, str]:
            return (120.0, "memory")

        _set_selection_runtime(
            "_get_anthropic_active_cooldown_state",
            _all_cooled,
        )
        _set_selection_runtime(
            "_get_anthropic_merged_codex_openai_cooldown_state",
            _all_cooled,
        )

        with pytest.raises(HTTPException) as exc_info:
            await selection._select_anthropic_auto_agent_candidate(
                request=request,
                request_body={"model": "basic"},
            )
        exc = exc_info.value
        assert exc.status_code == 429
        assert exc.detail["error"]["code"] == "aawm_anthropic_auto_agent_all_candidates_cooling_down"


class TestAnthropicSelectorLastResort:
    @pytest.mark.asyncio
    async def test_cooled_last_resort_is_not_selector_eligible(self):
        request = _make_request()
        candidates = (
            _candidate("anthropic", "claude-sonnet-4-20250514"),
            _candidate("openai", "gpt-4o", last_resort=True),
        )
        _set_selection_candidates(candidates)

        async def _all_cooled(key: str) -> tuple[float, str]:
            return (120.0, "memory")

        _set_selection_runtime(
            "_get_anthropic_active_cooldown_state",
            _all_cooled,
        )
        _set_selection_runtime(
            "_get_anthropic_merged_codex_openai_cooldown_state",
            _all_cooled,
        )

        with pytest.raises(HTTPException) as vis:
            await selection._select_anthropic_auto_agent_candidate(
                request=request,
                request_body={"model": "basic"},
            )
        assert vis.value.status_code == 429
        assert vis.value.detail["error"]["code"] == (
            "aawm_anthropic_auto_agent_all_candidates_cooling_down"
        )


# ---------------------------------------------------------------------------
# Anthropic in-flight cooldown
# ---------------------------------------------------------------------------


class TestAnthropicInFlight:
    @pytest.mark.asyncio
    async def test_in_flight_affinity_cooldown_raises(self):
        request = _make_request()
        affinity = {
            "provider": "anthropic",
            "model": "claude-sonnet-4-20250514",
            "route_family": "anthropic_responses_adapter",
            "last_resort": False,
            "affinity_state_source": "memory",
        }
        candidates = (_candidate("anthropic", "claude-sonnet-4-20250514"),)
        _set_selection_candidates(candidates)
        _set_selection_runtime(
            "_get_anthropic_session_affinity",
            AsyncMock(return_value=affinity),
        )
        _set_selection_runtime("_has_continuation_state", lambda v: True)
        _set_selection_runtime(
            "_resolve_anthropic_session_key",
            lambda r, b, *, alias_model: "session:123",
        )

        async def _cooled(key: str) -> tuple[float, str]:
            return (30.0, "memory")

        _set_selection_runtime(
            "_get_anthropic_active_cooldown_state",
            _cooled,
        )
        _set_selection_runtime(
            "_get_anthropic_merged_codex_openai_cooldown_state",
            _cooled,
        )

        with patch.dict(
            selection._select_anthropic_auto_agent_candidate.__globals__,
            {
                "_find_anthropic_auto_agent_affinity_candidate": (
                    lambda affinity, *, alias_model, client_product_label=None, request: _candidate(
                        "anthropic", "claude-sonnet-4-20250514"
                    )
                )
            },
        ):
            with pytest.raises(HTTPException) as exc_info:
                await selection._select_anthropic_auto_agent_candidate(
                    request=request,
                    request_body={"model": "basic"},
                )
        exc = exc_info.value
        assert exc.status_code == 429
        assert exc.detail["error"]["code"] == "aawm_anthropic_auto_agent_in_flight_provider_cooling_down"


# ---------------------------------------------------------------------------
# Codex redispatch (affinity removed)
# ---------------------------------------------------------------------------


class TestCodexRedispatch:
    @pytest.mark.asyncio
    async def test_affinity_removed_raises_redispatch(self):
        request = _make_request()
        affinity = {
            "provider": "openai",
            "model": "gpt-4o-removed",
            "route_family": "openai_responses_adapter",
            "last_resort": False,
            "affinity_state_source": "memory",
        }
        # Enumeration has no matching candidate
        candidates = (_candidate("openai", "gpt-4o"),)
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing.snapshot_select import SelectionEnumeration

        mock_enum = SelectionEnumeration(candidates=candidates, commit_token=None)
        _set_selection_runtime(
            "_get_codex_session_affinity",
            AsyncMock(return_value=affinity),
        )
        _set_selection_runtime("_has_continuation_state", lambda v: True)
        _set_selection_runtime(
            "_resolve_codex_session_key",
            lambda r, b, *, alias_model: "session:456",
        )

        with patch.dict(
            selection._select_codex_auto_agent_candidate.__globals__,
            {
                "_resolve_aawm_alias_selection_enumeration": (
                    lambda request, canonical_alias, *, ingress, client_product_label=None: mock_enum
                )
            },
        ):
            with pytest.raises(HTTPException) as exc_info:
                await selection._select_codex_auto_agent_candidate(
                    request=request,
                    request_body={"model": "basic"},
                )
        exc = exc_info.value
        assert exc.status_code == 429
        assert exc.detail["redispatch_required"] is True
        assert exc.detail["error"]["code"] == "aawm_codex_auto_agent_redispatch_required"
        assert exc.detail["failure_phase"] == "affinity_continuation_removed"

    @pytest.mark.asyncio
    async def test_durable_affinity_removed_raises_before_alternate_selection(self):
        request = _make_request()
        affinity = {
            "provider": "openai",
            "model": "removed-durable-model",
            "route_family": "openai_responses_adapter",
            "last_resort": False,
            "affinity_state_source": "durable_cache",
        }
        candidates = (_candidate("openai", "gpt-4o"),)
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing.snapshot_select import SelectionEnumeration

        mock_enum = SelectionEnumeration(candidates=candidates, commit_token=None)
        alternate_states = AsyncMock(
            side_effect=AssertionError("alternate selection must not run")
        )
        _set_selection_runtime(
            "_get_codex_session_affinity",
            AsyncMock(return_value=affinity),
        )
        _set_selection_runtime("_has_continuation_state", lambda v: True)
        _set_selection_runtime(
            "_resolve_codex_session_key",
            lambda r, b, *, alias_model: "session:durable-removed",
        )

        with patch.dict(
            selection._select_codex_auto_agent_candidate.__globals__,
            {
                "_resolve_aawm_alias_selection_enumeration": (
                    lambda request, canonical_alias, *, ingress, client_product_label=None: mock_enum
                ),
                "_build_codex_auto_agent_candidate_states": alternate_states,
            },
        ):
            with pytest.raises(HTTPException) as exc_info:
                await selection._select_codex_auto_agent_candidate(
                    request=request,
                    request_body={"model": "basic"},
                )

        detail = exc_info.value.detail
        assert exc_info.value.status_code == 429
        assert detail["redispatch_required"] is True
        assert detail["failure_phase"] == "affinity_continuation_removed"
        assert detail["attempted_provider_call"] is False
        alternate_states.assert_not_awaited()


# ---------------------------------------------------------------------------
# Kimi managed-account lane
# ---------------------------------------------------------------------------


class TestKimiManagedAccount:
    @pytest.mark.asyncio
    async def test_kimi_managed_account_cooldown(self):
        async def _kimi_cooled(key: str) -> tuple[float, str]:
            if "__managed_account__" in key:
                return (90.0, "memory")
            return (0.0, "local_fallback")

        cd, src, skip, scope = await selection._apply_kimi_code_managed_account_lane_cooldown(
            candidate=_candidate("kimi_code", "kimi-k2"),
            cooldown_seconds=0.0,
            cooldown_state_source=None,
            skip_reason=None,
            get_active_cooldown_state=_kimi_cooled,
        )
        assert cd == 90.0
        assert src == "kimi_managed_account:memory"
        assert skip == "managed_account_cooldown"
        assert scope == "managed_account"

    @pytest.mark.asyncio
    async def test_non_kimi_candidate_unchanged(self):
        async def _zero(key: str) -> tuple[float, str]:
            return (0.0, "local_fallback")

        cd, src, skip, scope = await selection._apply_kimi_code_managed_account_lane_cooldown(
            candidate=_candidate("openai", "gpt-4o"),
            cooldown_seconds=5.0,
            cooldown_state_source="memory",
            skip_reason=None,
            get_active_cooldown_state=_zero,
        )
        assert cd == 5.0
        assert src == "memory"
        assert skip is None
        assert scope is None

    @pytest.mark.asyncio
    async def test_managed_account_cooldown_excludes_last_resort_kimi(self):
        candidates = (
            _candidate("kimi_code", "kimi-k2"),
            _candidate(
                "kimi_code",
                "kimi-for-coding",
                last_resort=True,
            ),
        )
        _set_selection_candidates(candidates)

        async def _kimi_managed_cooldown(key: str) -> tuple[float, str]:
            if "__managed_account__" in key:
                return (90.0, "memory")
            return (0.0, "local_fallback")

        _set_selection_runtime(
            "_get_codex_active_cooldown_state",
            _kimi_managed_cooldown,
        )

        with pytest.raises(HTTPException) as exc_info:
            await selection._select_codex_auto_agent_candidate(
                request=_make_request(),
                request_body={"model": "basic"},
            )

        detail = exc_info.value.detail
        assert exc_info.value.status_code == 429
        assert detail["error"]["code"] == (
            "aawm_codex_auto_agent_all_candidates_cooling_down"
        )
        assert {
            candidate["model"] for candidate in detail["candidates"]
        } == {
            "kimi-k2",
            "kimi-for-coding",
        }
        assert all(
            candidate["reason"] == "managed_account_cooldown"
            for candidate in detail["candidates"]
        )
        assert all(
            candidate["cooldown_scope"] == "managed_account"
            for candidate in detail["candidates"]
        )


# ---------------------------------------------------------------------------
# Find candidate
# ---------------------------------------------------------------------------


class TestFindCandidate:
    def test_find_anthropic_candidate(self):
        candidates = (
            _candidate("anthropic", "claude-sonnet-4-20250514"),
            _candidate("openai", "gpt-4o"),
        )
        _set_selection_candidates(candidates)
        found = selection._find_anthropic_auto_agent_candidate(
            "anthropic",
            "claude-sonnet-4-20250514",
            alias_model="basic",
            request=_make_request(),
        )
        assert found is not None
        assert found["provider"] == "anthropic"

    def test_find_anthropic_candidate_not_found(self):
        _set_selection_candidates(())
        found = selection._find_anthropic_auto_agent_candidate(
            "anthropic",
            "nonexistent",
            alias_model="basic",
            request=_make_request(),
        )
        assert found is None


# ---------------------------------------------------------------------------
# Codex account-bound owner selection
# ---------------------------------------------------------------------------


def _oauth_account_candidate(
    *,
    label: str = "account1",
    account_hash: str = "hash-account-1",
) -> dict[str, Any]:
    return {
        "provider": "openai",
        "model": "gpt-5.3-codex",
        "route_family": "codex_responses",
        "last_resort": False,
        "codex_oauth_account_label": label,
        "codex_oauth_account_hash": account_hash,
        "codex_oauth_lane_key": f"codex-oauth:{label}:{account_hash}",
        "codex_oauth_credential_affinity": "interchangeable",
    }


def _codex_oauth_quota_observation(
    *,
    observed_at: float,
    expected_reset_at: float,
    environment: str = "prod",
) -> dict[str, Any]:
    return {
        "provider": "openai",
        "model": "gpt-5.3-codex",
        "account_hash": "hash-account-1",
        "environment": environment,
        "quota_key": "codex:seven_day",
        "quota_type": "tokens",
        "limit_scope": "secondary",
        "quota_period": "seven_day",
        "window_minutes": 10080,
        "remaining_pct": 75.0,
        "observed_at": observed_at,
        "expected_reset_at": expected_reset_at,
        "status": "fresh",
        "exhausted": False,
        "source": "codex_quota_poll",
    }


_ALIBABA_FRESHNESS_IDENTITY = "a" * 64


def _alibaba_observation(
    *,
    window: str,
    remaining_pct: float,
    observed_at: float,
    environment: str = "prod",
    account_hash: str = "hash-alibaba-1",
    model: str = "alibaba_token_plan/qwen3.8-max",
    expected_reset_at: Optional[float] = None,
) -> dict[str, Any]:
    return {
        "provider": CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER,
        "model": model,
        "account_hash": account_hash,
        "environment": environment,
        "quota_key": f"alibaba_token_plan_{window}:credits",
        "quota_period": window,
        "quota_type": "credits",
        "remaining_pct": remaining_pct,
        "observed_at": observed_at,
        "expected_reset_at": (
            observed_at + 3600.0
            if expected_reset_at is None
            else expected_reset_at
        ),
        "status": "fresh",
        "exhausted": remaining_pct <= 0,
        "source": "alibaba_token_plan_usage",
    }


def _seed_alibaba_windows(
    *,
    remaining_pct: float,
    observed_at: Optional[float] = None,
    environment: str = "prod",
    account_hash: str = "hash-alibaba-1",
    models: tuple[str, str] = (
        "alibaba_token_plan/qwen3.8-max",
        "alibaba_token_plan/qwen3.7-max",
    ),
) -> None:
    now = time.time() if observed_at is None else observed_at
    selection.alias_routing_state.record_normalized_quota_observations(
        [
            _alibaba_observation(
                window="5h",
                remaining_pct=remaining_pct,
                observed_at=now,
                environment=environment,
                account_hash=account_hash,
                model=models[0],
            ),
            _alibaba_observation(
                window="7d",
                remaining_pct=remaining_pct,
                observed_at=now,
                environment=environment,
                account_hash=account_hash,
                model=models[1],
            ),
        ]
    )


def _alibaba_candidates() -> tuple[dict[str, Any], dict[str, Any]]:
    return (
        {
            "provider": CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER,
            "model": "alibaba_token_plan/qwen3.8-max",
            "route_family": "alibaba_token_plan_chat_completions_adapter",
            "last_resort": False,
        },
        {
            "provider": CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER,
            "model": "alibaba_token_plan/qwen3.7-max",
            "route_family": "alibaba_token_plan_chat_completions_adapter",
            "last_resort": True,
        },
    )


def _bound_alibaba_candidates(
    identity: str = _ALIBABA_FRESHNESS_IDENTITY,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Stamp the contract hash the selector uses for account cooldown."""

    first, second = _alibaba_candidates()
    return (
        {**first, "subscription_identity": identity},
        {**second, "subscription_identity": identity},
    )


def _alibaba_account_cooldown_key(
    identity: str = _ALIBABA_FRESHNESS_IDENTITY,
) -> str:
    cooldown_key = alibaba_token_plan_account_quota_cooldown_key(identity)
    assert cooldown_key is not None
    return cooldown_key


def _opencode_candidates() -> tuple[dict[str, Any], ...]:
    return (
        {
            "provider": CODEX_AUTO_AGENT_OPENCODE_PROVIDER,
            "model": "future-zen-model-a",
            "route_family": "codex_opencode_zen_adapter",
            "last_resort": False,
        },
        {
            "provider": CODEX_AUTO_AGENT_OPENCODE_PROVIDER,
            "model": "future-zen-model-b",
            "route_family": "codex_opencode_zen_adapter",
            "last_resort": False,
        },
        {
            "provider": "openai",
            "model": "fallback-model",
            "route_family": "codex_responses",
            "last_resort": True,
        },
    )


def _alibaba_row(
    *,
    environment: Optional[str] = "prod",
    parser_version: str = "alibaba_token_plan_usage_v3",
    telemetry_status: str = "valid",
) -> dict[str, Any]:
    return {
        "observed_at": time.time() - 10,
        "provider": CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER,
        "client": "qwen-cloud-console",
        "model": "alibaba_token_plan/qwen3.8-max",
        "account_hash": "hash-alibaba-1",
        "quota_key": "alibaba_token_plan_5h:credits",
        "quota_period": "5h",
        "quota_type": "credits",
        "expected_reset_at": time.time() + 3600,
        "remaining_pct": 25.0,
        "evidence": {
            "environment": environment,
            "parser_version": parser_version,
            "telemetry_status": telemetry_status,
            "window": "5h",
        },
        "environment": environment,
        "source": "alibaba_token_plan_usage",
    }


def _zai_observation(
    *,
    window: str,
    remaining_pct: float,
    observed_at: float,
    environment: str = "prod",
    account_hash: str = "hash-zai-1",
    model: str = "zai_coding_plan/glm-5.3-flash",
    quota_type: str = "credits",
    expected_reset_at: Optional[float] = None,
) -> dict[str, Any]:
    return {
        "provider": CODEX_AUTO_AGENT_ZAI_CODING_PLAN_PROVIDER,
        "model": model,
        "account_hash": account_hash,
        "environment": environment,
        "quota_key": f"zai_coding_plan_{window}:{quota_type}",
        "quota_period": window,
        "quota_type": quota_type,
        "remaining_pct": remaining_pct,
        "observed_at": observed_at,
        "expected_reset_at": expected_reset_at,
        "status": "fresh",
        "exhausted": remaining_pct <= 0,
        "source": "zai_coding_plan_quota_poll",
    }


def _seed_zai_windows(
    *,
    manager: AliasRoutingStateManager,
    remaining_pct: float = 40.0,
    observed_at: Optional[float] = None,
    environment: str = "prod",
    account_hash: str = "hash-zai-1",
) -> None:
    now = time.time() if observed_at is None else observed_at
    manager.record_normalized_quota_observations(
        [
            _zai_observation(
                window="5h",
                remaining_pct=remaining_pct,
                observed_at=now,
                environment=environment,
                account_hash=account_hash,
            ),
            _zai_observation(
                window="7d",
                remaining_pct=remaining_pct,
                observed_at=now,
                environment=environment,
                account_hash=account_hash,
                expected_reset_at=now + 3600.0,
            ),
        ]
    )


def _zai_row(
    *,
    window: str,
    environment: Optional[str] = "prod",
    evidence_environment: Optional[str] = None,
    telemetry_status: str = "valid",
    account_hash: str = "hash-zai-1",
    model: str = "zai_coding_plan/glm-5.3-flash",
    quota_type: str = "credits",
    observed_at: Optional[float] = None,
    expected_reset_at: Optional[float] = None,
) -> dict[str, Any]:
    observed = time.time() - 10 if observed_at is None else observed_at
    return {
        "observed_at": observed,
        "provider": CODEX_AUTO_AGENT_ZAI_CODING_PLAN_PROVIDER,
        "client": "zai-coding-plan",
        "model": model,
        "account_hash": account_hash,
        "quota_key": f"zai_coding_plan_{window}:{quota_type}",
        "quota_period": window,
        "quota_type": quota_type,
        "expected_reset_at": expected_reset_at,
        "remaining_pct": 25.0,
        "evidence": {
            "environment": (
                environment
                if evidence_environment is None
                else evidence_environment
            ),
            "telemetry_status": telemetry_status,
            "quota_period": window,
            "window": window,
        },
        "environment": environment,
        "source": "zai_coding_plan_quota_poll",
    }


def _zai_candidates() -> tuple[dict[str, Any], ...]:
    return (
        {
            "provider": CODEX_AUTO_AGENT_ZAI_CODING_PLAN_PROVIDER,
            "model": "zai_coding_plan/glm-5.3-flash",
            "route_family": "codex_zai_coding_plan_chat_completions_adapter",
            "last_resort": False,
        },
    )


@pytest.mark.parametrize(
    ("age_seconds", "reset_offset_seconds", "environment", "expected_valid"),
    [
        (599.0, 1.0, "prod", True),
        (600.0, 1.0, "prod", True),
        (601.0, 1.0, "prod", False),
        (1.0, 1.0, "prod", True),
        (1.0, -1.0, "prod", False),
        (-1.0, 1.0, "prod", False),
        (1.0, 1.0, "staging", False),
    ],
)
def test_codex_quota_validity_boundaries_apply_to_both_selection_paths(
    monkeypatch: pytest.MonkeyPatch,
    age_seconds: float,
    reset_offset_seconds: float,
    environment: str,
    expected_valid: bool,
) -> None:
    monkeypatch.setenv(
        "AAWM_CODEX_RESET_CREDIT_POLL_INTERVAL_SECONDS",
        "600",
    )
    _set_selection_runtime_value(
        "_get_codex_quota_observation_environment",
        lambda: "prod",
        monkeypatch,
    )
    manager = selection.alias_routing_state
    manager.reset_for_tests()
    now = time.time()
    monkeypatch.setattr(selection.time, "time", lambda: now)
    manager.record_normalized_quota_observations(
        [
            _codex_oauth_quota_observation(
                observed_at=now - age_seconds,
                expected_reset_at=now + reset_offset_seconds,
                environment=environment,
            )
        ]
    )
    state = {"candidate": _oauth_account_candidate()}

    dual_family = selection._codex_oauth_dual_family_remaining(state)
    attached = selection._attach_normalized_quota_state(dict(state))

    if expected_valid:
        assert dual_family["overall"] == 75.0
        assert "quota_observation" in attached
    else:
        assert dual_family == {"overall": None, "spark": None}
        assert "quota_observation" not in attached
    manager.reset_for_tests()


@pytest.mark.parametrize(
    ("period", "remaining_pct", "source", "reset_excess_seconds", "expected_reason"),
    [
        ("seven_day", 100, "codex_quota_poll", 0.160263, None),
        ("seven_day", 100, "codex_quota_poll", 60.000001, "invalid_reset_window"),
        ("seven_day", 99, "codex_quota_poll", 0.160263, "invalid_reset_window"),
        ("seven_day", 100, "other_source", 0.160263, "invalid_reset_window"),
        ("five_hour", 100, "codex_quota_poll", 0.160263, "invalid_reset_window"),
    ],
)
def test_codex_quota_poll_tolerates_only_short_full_weekly_reset_credit_gap(
    period: str,
    remaining_pct: float,
    source: str,
    reset_excess_seconds: float,
    expected_reason: str | None,
) -> None:
    observed_at = 1_796_479_737.839737
    duration = 10_080 * 60 if period == "seven_day" else 300 * 60
    row = {
        "quota_family": "overall",
        "quota_period": period,
        "window_minutes": 10_080 if period == "seven_day" else 300,
        "remaining_pct": remaining_pct,
        "observed_at": observed_at,
        "expected_reset_at": observed_at + duration + reset_excess_seconds,
        "source": source,
        "status": "fresh",
        "evidence": {"codex_paid_credits": {"has_credits": True}},
    }

    window = codex_quota_balance._window(
        row,
        now=observed_at + 30,
        horizon=600,
    )

    assert window["unusable_reason"] == expected_reason


def test_codex_quota_hydration_ttl_remains_30_seconds() -> None:
    manager = AliasRoutingStateManager()
    now_monotonic = time.monotonic()

    assert selection._CODEX_OAUTH_QUOTA_CACHE_TTL_SECONDS == 30.0
    assert manager.codex_quota_hydration_due_account_hashes(
        ("hash-account-1",),
        environment="prod",
        now_monotonic=now_monotonic,
    ) == ("hash-account-1",)

    manager.defer_codex_quota_hydration(
        ("hash-account-1",),
        environment="prod",
        ttl_seconds=selection._CODEX_OAUTH_QUOTA_CACHE_TTL_SECONDS,
        now_monotonic=now_monotonic,
    )
    assert manager.codex_quota_hydration_due_account_hashes(
        ("hash-account-1",),
        environment="prod",
        now_monotonic=now_monotonic + 29.999,
    ) == ()
    assert manager.codex_quota_hydration_due_account_hashes(
        ("hash-account-1",),
        environment="prod",
        now_monotonic=now_monotonic + 30.0,
    ) == ("hash-account-1",)


class TestAlibabaTokenPlanQuotaObservations:
    @pytest.fixture(autouse=True)
    def _require_isolated_selection_runtime(self):
        assert selection._get_codex_quota_observation_environment is None
        assert selection._get_codex_quota_observation_pool is None
        selection.alias_routing_state.reset_for_tests()
        yield
        selection.alias_routing_state.reset_for_tests()

    @pytest.mark.asyncio
    async def test_install_rebound_hydration_and_cooldown_clear(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        original_functions = {
            name: getattr(selection, name) for name in selection._HOST_FUNCTION_NAMES
        }
        # install() also publishes non-host helpers onto the temporary host
        # dict and leaves those module attributes rebound. Later tests call
        # them through the selector and need the original module globals.
        published_helper_names = (
            "resolve_openrouter_credential_lane_key",
            "_get_openrouter_account_lane_cooldown_state",
            "_apply_openrouter_account_lane_cooldown",
            "_apply_cohere_credential_lane_cooldown",
            "_apply_zen_account_lane_cooldown",
            "_apply_openrouter_credit_lane_cooldown",
            "_is_finite_number",
            "_cohere_observation_exhausted",
            "_cohere_local_quota_exhausted",
            "_apply_cohere_local_quota_state",
        )
        original_helpers = {
            name: getattr(selection, name) for name in published_helper_names
        }
        original_attach = selection._attach_aawm_alias_routing_state_sources
        try:
            manager = AliasRoutingStateManager()
            fetch = AsyncMock(return_value=[_alibaba_row()])
            clear_cooldown = AsyncMock(return_value=True)
            monkeypatch.setattr(
                cooldown_state,
                "clear_alias_family_cooldown_state",
                clear_cooldown,
            )

            async def _get_pool():
                return SimpleNamespace(fetch=fetch)

            host_globals: dict[str, Any] = {
                "asyncio": selection.asyncio,
                "verbose_proxy_logger": selection.verbose_proxy_logger,
            }
            selection.install(host_globals)
            host_globals.update(
                {
                    "alias_routing_state": manager,
                    "_get_codex_quota_observation_environment": lambda: "prod",
                    "_get_codex_quota_observation_pool": _get_pool,
                }
            )

            await host_globals[
                "_hydrate_alibaba_token_plan_quota_observations"
            ]()

            fetch.assert_awaited_once()
            observations = list(manager._normalized_quota_observations.values())
            assert len(observations) == 1
            assert observations[0]["account_hash"] == "hash-alibaba-1"
            assert observations[0]["quota_key"] == "alibaba_token_plan_5h:credits"
            assert (
                await host_globals[
                    "_clear_alibaba_token_plan_account_quota_cooldown"
                ](
                    {
                        "windows": [
                            {
                                "remaining_pct": 25.0,
                                "exhausted": False,
                            }
                        ]
                    }
                )
                is False
            )
            clear_cooldown.assert_not_awaited()
        finally:
            for name, function in original_functions.items():
                setattr(selection, name, function)
            for name, function in original_helpers.items():
                setattr(selection, name, function)
            selection._attach_aawm_alias_routing_state_sources = original_attach

    @pytest.mark.asyncio
    async def test_clear_targets_only_the_bound_subscription_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        identity = "ab" * 32
        other_identity = "cd" * 32
        bound_key = alibaba_token_plan_account_quota_cooldown_key(identity)
        other_key = alibaba_token_plan_account_quota_cooldown_key(other_identity)
        assert bound_key is not None
        assert other_key is not None
        clear_cooldown = AsyncMock(return_value=True)
        monkeypatch.setattr(
            cooldown_state,
            "clear_alias_family_cooldown_state",
            clear_cooldown,
        )

        cleared = await selection._clear_alibaba_token_plan_account_quota_cooldown(
            {
                "subscription_identity": identity,
                "windows": [{"remaining_pct": 25.0, "exhausted": False}],
            }
        )

        assert cleared is True
        clear_cooldown.assert_awaited_once_with(
            alias_family="codex",
            canonical_aliases=["alibaba_token_plan"],
            cooldown_keys=[bound_key],
            delete_durable=True,
        )
        assert clear_cooldown.await_args is not None
        assert other_key not in clear_cooldown.await_args.kwargs["cooldown_keys"]

        clear_cooldown.reset_mock()
        skipped = await selection._clear_alibaba_token_plan_account_quota_cooldown(
            {
                "subscription_identity": "not-a-sha256",
                "account_hash": other_identity,
                "windows": [{"remaining_pct": 25.0, "exhausted": False}],
            }
        )

        assert skipped is False
        clear_cooldown.assert_not_awaited()

    def test_exact_valid_environment_row_is_normalized(self) -> None:
        observation = selection._alibaba_token_plan_quota_observation_from_row(
            _alibaba_row(),
            expected_environment="prod",
        )

        assert observation is not None
        assert observation["provider"] == "alibaba_token_plan"
        assert observation["account_hash"] == "hash-alibaba-1"
        assert observation["environment"] == "prod"
        assert observation["quota_key"] == "alibaba_token_plan_5h:credits"
        assert observation["quota_type"] == "credits"
        assert observation["exhausted"] is False

    @pytest.mark.parametrize(
        "row_kwargs",
        [
            {"environment": None},
            {"environment": "staging"},
            {"parser_version": "alibaba_token_plan_usage_v2"},
            {"telemetry_status": "unhealthy"},
        ],
    )
    def test_invalid_identity_or_environment_rows_are_unknown(
        self, row_kwargs: dict[str, Any]
    ) -> None:
        observation = selection._alibaba_token_plan_quota_observation_from_row(
            _alibaba_row(**row_kwargs),
            expected_environment="prod",
        )

        assert observation is None

    @pytest.mark.parametrize(
        ("quota_period", "quota_key"),
        [
            ("7d", "alibaba_token_plan_5h:credits"),
            ("5h", "alibaba_token_plan_7d:credits"),
        ],
    )
    def test_mismatched_window_and_quota_key_rows_are_unknown(
        self,
        quota_period: str,
        quota_key: str,
    ) -> None:
        row = _alibaba_row()
        row["quota_period"] = quota_period
        row["quota_key"] = quota_key

        assert (
            selection._alibaba_token_plan_quota_observation_from_row(
                row,
                expected_environment="prod",
            )
            is None
        )

    def test_mismatched_evidence_and_row_window_is_unknown(self) -> None:
        row = _alibaba_row()
        row["quota_period"] = "7d"
        row["quota_key"] = "alibaba_token_plan_7d:credits"

        assert (
            selection._alibaba_token_plan_quota_observation_from_row(
                row,
                expected_environment="prod",
            )
            is None
        )

    @pytest.mark.parametrize(
        "row_mutation",
        [
            {"quota_type": "tokens"},
            {"quota_type": "requests"},
            {"quota_type": None},
            {"raw_provider_fields": {"quota_unit": "tokens"}},
            {"evidence_quota_unit": "usd"},
            {"parser_version": "alibaba_token_plan_usage_v2"},
            {"source": "alibaba_token_plan_reset_card"},
            {"client": "codex"},
            {"environment": "staging"},
            {"subscription_identity": "hash-alibaba-other"},
            {
                "quota_period": "7d",
                "quota_key": "alibaba_token_plan_5h:credits",
            },
            {"account_hash": ""},
            {"account_hash": None},
        ],
    )
    def test_contract_mismatch_rows_are_unknown(
        self, row_mutation: dict[str, Any]
    ) -> None:
        row = _alibaba_row(
            parser_version=row_mutation.get(
                "parser_version", "alibaba_token_plan_usage_v3"
            ),
            environment=row_mutation.get("environment", "prod"),
        )
        if "source" in row_mutation:
            row["source"] = row_mutation["source"]
        if "client" in row_mutation:
            row["client"] = row_mutation["client"]
        if "quota_type" in row_mutation:
            row["quota_type"] = row_mutation["quota_type"]
        if "raw_provider_fields" in row_mutation:
            row["raw_provider_fields"] = row_mutation["raw_provider_fields"]
        if "evidence_quota_unit" in row_mutation:
            row["evidence"] = {
                **row["evidence"],
                "quota_unit": row_mutation["evidence_quota_unit"],
            }
        if "subscription_identity" in row_mutation:
            row["evidence"] = {
                **row["evidence"],
                "subscription_identity": row_mutation["subscription_identity"],
            }
        if "quota_period" in row_mutation:
            row["quota_period"] = row_mutation["quota_period"]
        if "quota_key" in row_mutation:
            row["quota_key"] = row_mutation["quota_key"]
        if "account_hash" in row_mutation:
            row["account_hash"] = row_mutation["account_hash"]

        assert (
            selection._alibaba_token_plan_quota_observation_from_row(
                row,
                expected_environment="prod",
            )
            is None
        )

    def test_legacy_omission_accepts_credits_without_unit_or_identity_stamps(
        self,
    ) -> None:
        assert selection.alibaba_token_plan_quota_legacy_omission_allowed(
            "quota_unit"
        )
        assert selection.alibaba_token_plan_quota_legacy_omission_allowed(
            "subscription_identity"
        )
        assert selection.alibaba_token_plan_quota_legacy_omission_allowed(
            "subscription_identity_source"
        )
        assert not selection.alibaba_token_plan_quota_legacy_omission_allowed(
            "quota_type"
        )

        row = _alibaba_row()
        row.pop("raw_provider_fields", None)
        row["evidence"] = {
            "environment": "prod",
            "parser_version": "alibaba_token_plan_usage_v3",
            "telemetry_status": "valid",
            "window": "5h",
        }
        observation = selection._alibaba_token_plan_quota_observation_from_row(
            row,
            expected_environment="prod",
        )

        assert observation is not None
        assert observation["quota_type"] == "credits"
        assert observation["subscription_identity"] == "hash-alibaba-1"
        assert observation["account_hash"] == "hash-alibaba-1"

        missing_quota_type = {**row, "quota_type": None}
        assert (
            selection._alibaba_token_plan_quota_observation_from_row(
                missing_quota_type,
                expected_environment="prod",
            )
            is None
        )

    @pytest.mark.asyncio
    async def test_contract_invalid_row_does_not_erase_last_good_snapshot(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        manager = AliasRoutingStateManager()
        _set_selection_runtime_value(
            "alias_routing_state", manager, monkeypatch
        )
        _set_selection_runtime_value(
            "_get_codex_quota_observation_environment",
            lambda: "prod",
            monkeypatch,
        )
        prior = _alibaba_observation(
            window="5h",
            remaining_pct=40.0,
            observed_at=time.time() - 30,
        )
        manager.record_normalized_quota_observations([prior])
        invalid = _alibaba_row()
        invalid["quota_type"] = "tokens"

        async def _get_pool():
            return SimpleNamespace(fetch=AsyncMock(return_value=[invalid]))

        _set_selection_runtime_value(
            "_get_codex_quota_observation_pool", _get_pool, monkeypatch
        )

        await selection._hydrate_alibaba_token_plan_quota_observations()

        observations = list(manager._normalized_quota_observations.values())
        assert len(observations) == 1
        assert observations[0]["account_hash"] == "hash-alibaba-1"
        assert observations[0]["quota_type"] == "credits"
        assert observations[0]["remaining_pct"] == 40.0
        assert observations[0]["quota_key"] == "alibaba_token_plan_5h:credits"

    @pytest.mark.asyncio
    async def test_mixed_batch_replaces_only_with_accepted_credits_row(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        manager = AliasRoutingStateManager()
        _set_selection_runtime_value(
            "alias_routing_state", manager, monkeypatch
        )
        _set_selection_runtime_value(
            "_get_codex_quota_observation_environment",
            lambda: "prod",
            monkeypatch,
        )
        prior = _alibaba_observation(
            window="5h",
            remaining_pct=10.0,
            observed_at=time.time() - 40,
        )
        manager.record_normalized_quota_observations([prior])
        valid = _alibaba_row()
        valid["remaining_pct"] = 80.0
        valid["raw_provider_fields"] = {"quota_unit": "credits"}
        invalid_unit = {
            **_alibaba_row(),
            "model": "alibaba_token_plan/qwen3.7-max",
            "quota_period": "7d",
            "quota_key": "alibaba_token_plan_7d:credits",
            "quota_type": "credits",
            "raw_provider_fields": json.dumps({"quota_unit": "tokens"}),
            "evidence": {
                **_alibaba_row()["evidence"],
                "window": "7d",
            },
        }
        untouched = _alibaba_observation(
            window="5h",
            remaining_pct=55.0,
            observed_at=time.time() - 20,
            account_hash="hash-alibaba-2",
        )
        manager.record_normalized_quota_observations([untouched])

        async def _get_pool():
            return SimpleNamespace(
                fetch=AsyncMock(return_value=[valid, invalid_unit])
            )

        _set_selection_runtime_value(
            "_get_codex_quota_observation_pool", _get_pool, monkeypatch
        )

        await selection._hydrate_alibaba_token_plan_quota_observations()

        by_account = {
            observation["account_hash"]: observation
            for observation in manager._normalized_quota_observations.values()
        }
        assert set(by_account) == {"hash-alibaba-1", "hash-alibaba-2"}
        replaced = [
            observation
            for observation in manager._normalized_quota_observations.values()
            if observation["account_hash"] == "hash-alibaba-1"
        ]
        assert len(replaced) == 1
        assert replaced[0]["remaining_pct"] == 80.0
        assert replaced[0]["quota_type"] == "credits"
        assert replaced[0]["quota_period"] == "5h"
        assert by_account["hash-alibaba-2"]["remaining_pct"] == 55.0

    @pytest.mark.asyncio
    async def test_hydration_uses_due_gate_and_actual_account_hashes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        manager = AliasRoutingStateManager()
        _set_selection_runtime_value(
            "alias_routing_state", manager, monkeypatch
        )
        _set_selection_runtime_value(
            "_get_codex_quota_observation_environment",
            lambda: "prod",
            monkeypatch,
        )
        rows = [
            _alibaba_row(),
            {
                **_alibaba_row(),
                "model": "alibaba_token_plan/qwen3.7-max",
                "quota_period": "7d",
                "quota_key": "alibaba_token_plan_7d:credits",
                "evidence": {
                    **_alibaba_row()["evidence"],
                    "window": "7d",
                },
            },
        ]
        fetch_args: list[tuple[Any, ...]] = []

        async def _fetch(sql: str, *args: Any):
            fetch_args.append((sql, *args))
            return rows

        fetch = AsyncMock(side_effect=_fetch)

        async def _get_pool():
            return SimpleNamespace(fetch=fetch)

        _set_selection_runtime_value(
            "_get_codex_quota_observation_pool", _get_pool, monkeypatch
        )

        await selection._hydrate_alibaba_token_plan_quota_observations()

        fetch.assert_awaited_once()
        sql, provider, client, source, environment = fetch_args[0]
        assert provider == "alibaba_token_plan"
        assert client == "qwen-cloud-console"
        assert source == "alibaba_token_plan_usage"
        assert environment == "prod"
        assert "NULLIF(BTRIM(evidence->>'environment'), '') = $4" in sql
        assert {
            observation["quota_period"]
            for observation in manager._normalized_quota_observations.values()
        } == {"5h", "7d"}
        assert manager.codex_quota_hydration_due_account_hashes(
            ("alibaba_token_plan",),
            environment="prod",
        ) == ()

        deferred_pool = AsyncMock(side_effect=AssertionError("must stay deferred"))

        async def _get_deferred_pool():
            return SimpleNamespace(fetch=deferred_pool)

        _set_selection_runtime_value(
            "_get_codex_quota_observation_pool",
            _get_deferred_pool,
            monkeypatch,
        )
        await selection._hydrate_alibaba_token_plan_quota_observations()
        deferred_pool.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_newer_unavailable_rows_remove_prior_positive_clear_eligibility(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        manager = AliasRoutingStateManager()
        _set_selection_runtime_value(
            "alias_routing_state", manager, monkeypatch
        )
        now = time.time()
        _seed_alibaba_windows(remaining_pct=40.0, observed_at=now - 30)
        rows = [
            {
                **_alibaba_row(telemetry_status="unavailable"),
                "observed_at": now,
                "model": model,
                "quota_period": window,
                "quota_key": f"alibaba_token_plan_{window}:credits",
                "evidence": {
                    **_alibaba_row(telemetry_status="unavailable")["evidence"],
                    "window": window,
                },
            }
            for window, model in (
                ("5h", "alibaba_token_plan/qwen3.8-max"),
                ("7d", "alibaba_token_plan/qwen3.7-max"),
            )
        ]

        async def _get_pool():
            return SimpleNamespace(fetch=AsyncMock(return_value=rows))

        _set_selection_runtime_value(
            "_get_codex_quota_observation_pool", _get_pool, monkeypatch
        )
        _set_selection_runtime_value(
            "_get_codex_quota_observation_environment",
            lambda: "prod",
            monkeypatch,
        )
        _set_selection_candidates(_bound_alibaba_candidates())
        account_key = _alibaba_account_cooldown_key()

        async def _cooldown_state(key: str) -> tuple[float, str]:
            if key == account_key:
                return (60.0, "durable_cache")
            return (0.0, "local_fallback")

        _set_selection_runtime_value(
            "_get_codex_active_cooldown_state", _cooldown_state, monkeypatch
        )
        clear = AsyncMock()
        _set_selection_runtime_value(
            "_clear_alibaba_token_plan_account_quota_cooldown",
            clear,
            monkeypatch,
        )

        with _rebound_passthrough_host(
            alias_routing_state=manager,
            _get_codex_active_cooldown_state=_cooldown_state,
            _get_codex_quota_observation_environment=lambda: "prod",
            _clear_alibaba_token_plan_account_quota_cooldown=clear,
        ):
            with pytest.raises(HTTPException) as caught:
                await selection._select_codex_auto_agent_candidate(
                    request=_make_request(),
                    request_body={
                        "model": "basic",
                        "litellm_metadata": {"redispatch_ordinal": 1},
                    },
                )

        assert [
            candidate["reason"] for candidate in caught.value.detail["candidates"]
        ] == ["account_quota_cooldown", "account_quota_cooldown"]
        # Unavailable rows are not a contract replacement. The prior snapshot
        # for the other account stays, and the bound account cooldown is not
        # cleared from that unknown batch.
        observations = list(manager._normalized_quota_observations.values())
        assert observations
        assert {
            observation["account_hash"] for observation in observations
        } == {"hash-alibaba-1"}
        assert all(
            observation["remaining_pct"] == 40.0 for observation in observations
        )
        clear.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_fresh_exhausted_windows_block_both_alibaba_candidates(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _set_selection_runtime_value(
            "alias_routing_state",
            AliasRoutingStateManager(),
            monkeypatch,
        )
        _seed_alibaba_windows(
            remaining_pct=0.0,
            account_hash=_ALIBABA_FRESHNESS_IDENTITY,
        )
        _set_selection_candidates(_bound_alibaba_candidates())
        _set_selection_runtime_value(
            "_get_codex_quota_observation_environment",
            lambda: "prod",
            monkeypatch,
        )

        with _rebound_passthrough_host(
            alias_routing_state=selection.alias_routing_state,
            _get_codex_quota_observation_environment=lambda: "prod",
        ):
            with pytest.raises(HTTPException) as caught:
                await selection._select_codex_auto_agent_candidate(
                    request=_make_request(),
                    request_body={
                        "model": "basic",
                        "litellm_metadata": {"redispatch_ordinal": 1},
                    },
                )

        detail = caught.value.detail
        assert [candidate["reason"] for candidate in detail["candidates"]] == [
            "quota_exhausted",
            "quota_exhausted",
        ]
        assert all(
            candidate["cooldown_state_source"] == "normalized_quota_observation"
            for candidate in detail["candidates"]
        )

    @pytest.mark.asyncio
    async def test_newer_positive_row_cannot_mask_fresh_exhaustion(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _set_selection_runtime_value(
            "alias_routing_state",
            AliasRoutingStateManager(),
            monkeypatch,
        )
        _set_selection_runtime_value(
            "_hydrate_alibaba_token_plan_quota_observations",
            AsyncMock(return_value=None),
            monkeypatch,
        )
        now = time.time()
        exhausted_observation = _alibaba_observation(
            window="5h",
            remaining_pct=0.0,
            observed_at=now - 10,
            account_hash=_ALIBABA_FRESHNESS_IDENTITY,
        )
        selection.alias_routing_state.record_normalized_quota_observations(
            [
                exhausted_observation,
                _alibaba_observation(
                    window="5h",
                    remaining_pct=40.0,
                    observed_at=now,
                    model="alibaba_token_plan/qwen3.7-max",
                    account_hash=_ALIBABA_FRESHNESS_IDENTITY,
                ),
                _alibaba_observation(
                    window="7d",
                    remaining_pct=40.0,
                    observed_at=now,
                    account_hash=_ALIBABA_FRESHNESS_IDENTITY,
                ),
            ]
        )
        _set_selection_candidates(_bound_alibaba_candidates())
        _set_selection_runtime_value(
            "_get_codex_quota_observation_environment",
            lambda: "prod",
            monkeypatch,
        )
        clear = AsyncMock()
        _set_selection_runtime_value(
            "_clear_alibaba_token_plan_account_quota_cooldown",
            clear,
            monkeypatch,
        )

        with _rebound_passthrough_host(
            alias_routing_state=selection.alias_routing_state,
            _get_codex_quota_observation_environment=lambda: "prod",
            _clear_alibaba_token_plan_account_quota_cooldown=clear,
        ):
            with pytest.raises(HTTPException) as caught:
                await selection._select_codex_auto_agent_candidate(
                    request=_make_request(),
                    request_body={
                        "model": "basic",
                        "litellm_metadata": {"redispatch_ordinal": 1},
                    },
                )

        detail = caught.value.detail
        assert [candidate["reason"] for candidate in detail["candidates"]] == [
            "quota_exhausted",
            "quota_exhausted",
        ]
        assert clear.assert_not_awaited() is None

    @pytest.mark.asyncio
    async def test_cross_account_positive_windows_do_not_block_or_clear(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            selection, "alias_routing_state", AliasRoutingStateManager()
        )
        _set_selection_runtime_value(
            "_hydrate_alibaba_token_plan_quota_observations",
            AsyncMock(return_value=None),
            monkeypatch,
        )
        now = time.time()
        selection.alias_routing_state.record_normalized_quota_observations(
            [
                _alibaba_observation(
                    window="5h",
                    remaining_pct=40.0,
                    observed_at=now,
                    account_hash="hash-alibaba-1",
                ),
                _alibaba_observation(
                    window="7d",
                    remaining_pct=40.0,
                    observed_at=now,
                    account_hash="hash-alibaba-2",
                ),
            ]
        )
        _set_selection_candidates(_alibaba_candidates())
        _set_selection_runtime_value(
            "_get_codex_quota_observation_environment",
            lambda: "prod",
            monkeypatch,
        )
        clear = AsyncMock()
        _set_selection_runtime_value(
            "_clear_alibaba_token_plan_account_quota_cooldown",
            clear,
            monkeypatch,
        )

        with _rebound_passthrough_host(
            alias_routing_state=selection.alias_routing_state,
            _get_codex_quota_observation_environment=lambda: "prod",
            _clear_alibaba_token_plan_account_quota_cooldown=clear,
        ):
            result = await selection._select_codex_auto_agent_candidate(
                request=_make_request(),
                request_body={"model": "basic"},
            )

        assert result["candidate"]["model"] == (
            "alibaba_token_plan/qwen3.8-max"
        )
        assert result["skipped"] == []
        clear.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_lone_fresh_exhausted_expired_reset_blocks_and_does_not_clear(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _set_selection_runtime_value(
            "alias_routing_state",
            AliasRoutingStateManager(),
            monkeypatch,
        )
        _set_selection_runtime_value(
            "_hydrate_alibaba_token_plan_quota_observations",
            AsyncMock(return_value=None),
            monkeypatch,
        )
        now = time.time()
        observation = _alibaba_observation(
            window="5h",
            remaining_pct=0.0,
            observed_at=now - 30,
            account_hash=_ALIBABA_FRESHNESS_IDENTITY,
        )
        observation["expected_reset_at"] = now - 1
        selection.alias_routing_state.record_normalized_quota_observations(
            [observation]
        )
        _set_selection_candidates(_bound_alibaba_candidates())
        _set_selection_runtime_value(
            "_get_codex_quota_observation_environment",
            lambda: "prod",
            monkeypatch,
        )
        clear = AsyncMock()
        _set_selection_runtime_value(
            "_clear_alibaba_token_plan_account_quota_cooldown",
            clear,
            monkeypatch,
        )

        with _rebound_passthrough_host(
            alias_routing_state=selection.alias_routing_state,
            _get_codex_quota_observation_environment=lambda: "prod",
            _clear_alibaba_token_plan_account_quota_cooldown=clear,
        ):
            with pytest.raises(HTTPException) as caught:
                await selection._select_codex_auto_agent_candidate(
                    request=_make_request(),
                    request_body={
                        "model": "basic",
                        "litellm_metadata": {"redispatch_ordinal": 1},
                    },
                )

        detail = caught.value.detail
        assert [candidate["reason"] for candidate in detail["candidates"]] == [
            "quota_exhausted",
            "quota_exhausted",
        ]
        assert clear.assert_not_awaited() is None

    @pytest.mark.asyncio
    async def test_expired_positive_windows_do_not_clear_active_cooldown(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            selection, "alias_routing_state", AliasRoutingStateManager()
        )
        _set_selection_runtime_value(
            "_hydrate_alibaba_token_plan_quota_observations",
            AsyncMock(return_value=None),
            monkeypatch,
        )
        now = time.time()
        observations = [
            _alibaba_observation(
                window=window,
                remaining_pct=40.0,
                observed_at=now - 30,
                account_hash=_ALIBABA_FRESHNESS_IDENTITY,
            )
            for window in ("5h", "7d")
        ]
        for observation in observations:
            observation["expected_reset_at"] = now - 1
        selection.alias_routing_state.record_normalized_quota_observations(
            observations
        )
        _set_selection_candidates(_bound_alibaba_candidates())
        _set_selection_runtime_value(
            "_get_codex_quota_observation_environment",
            lambda: "prod",
            monkeypatch,
        )
        account_key = _alibaba_account_cooldown_key()

        async def _cooldown_state(key: str) -> tuple[float, str]:
            if key == account_key:
                return (60.0, "durable_cache")
            return (0.0, "local_fallback")

        _set_selection_runtime_value(
            "_get_codex_active_cooldown_state", _cooldown_state, monkeypatch
        )
        clear = AsyncMock()
        _set_selection_runtime_value(
            "_clear_alibaba_token_plan_account_quota_cooldown",
            clear,
            monkeypatch,
        )

        with _rebound_passthrough_host(
            alias_routing_state=selection.alias_routing_state,
            _get_codex_active_cooldown_state=_cooldown_state,
            _get_codex_quota_observation_environment=lambda: "prod",
            _clear_alibaba_token_plan_account_quota_cooldown=clear,
        ):
            with pytest.raises(HTTPException) as caught:
                await selection._select_codex_auto_agent_candidate(
                    request=_make_request(),
                    request_body={
                        "model": "basic",
                        "litellm_metadata": {"redispatch_ordinal": 1},
                    },
                )

        assert [
            candidate["reason"] for candidate in caught.value.detail["candidates"]
        ] == ["account_quota_cooldown", "account_quota_cooldown"]
        clear.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_mismatched_window_identity_is_unknown_and_does_not_clear(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            selection, "alias_routing_state", AliasRoutingStateManager()
        )
        _set_selection_runtime_value(
            "_hydrate_alibaba_token_plan_quota_observations",
            AsyncMock(return_value=None),
            monkeypatch,
        )
        now = time.time()
        observation = _alibaba_observation(
            window="5h",
            remaining_pct=40.0,
            observed_at=now,
            account_hash=_ALIBABA_FRESHNESS_IDENTITY,
        )
        observation["quota_period"] = "7d"
        observation["quota_key"] = "alibaba_token_plan_5h:credits"
        selection.alias_routing_state.record_normalized_quota_observations(
            [
                observation,
                _alibaba_observation(
                    window="7d",
                    remaining_pct=40.0,
                    observed_at=now,
                    account_hash=_ALIBABA_FRESHNESS_IDENTITY,
                ),
            ]
        )
        _set_selection_candidates(_bound_alibaba_candidates())
        _set_selection_runtime_value(
            "_get_codex_quota_observation_environment",
            lambda: "prod",
            monkeypatch,
        )
        account_key = _alibaba_account_cooldown_key()

        async def _cooldown_state(key: str) -> tuple[float, str]:
            if key == account_key:
                return (60.0, "durable_cache")
            return (0.0, "local_fallback")

        _set_selection_runtime_value(
            "_get_codex_active_cooldown_state", _cooldown_state, monkeypatch
        )
        clear = AsyncMock()
        _set_selection_runtime_value(
            "_clear_alibaba_token_plan_account_quota_cooldown",
            clear,
            monkeypatch,
        )

        with _rebound_passthrough_host(
            alias_routing_state=selection.alias_routing_state,
            _get_codex_active_cooldown_state=_cooldown_state,
            _get_codex_quota_observation_environment=lambda: "prod",
            _clear_alibaba_token_plan_account_quota_cooldown=clear,
        ):
            with pytest.raises(HTTPException) as caught:
                await selection._select_codex_auto_agent_candidate(
                    request=_make_request(),
                    request_body={
                        "model": "basic",
                        "litellm_metadata": {"redispatch_ordinal": 1},
                    },
                )

        assert [
            candidate["reason"] for candidate in caught.value.detail["candidates"]
        ] == ["account_quota_cooldown", "account_quota_cooldown"]
        assert clear.assert_not_awaited() is None

    @pytest.mark.asyncio
    async def test_complete_positive_windows_clear_only_account_quota_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _set_selection_runtime_value(
            "alias_routing_state",
            AliasRoutingStateManager(),
            monkeypatch,
        )
        _seed_alibaba_windows(
            remaining_pct=40.0,
            account_hash=_ALIBABA_FRESHNESS_IDENTITY,
        )
        _set_selection_candidates(_bound_alibaba_candidates())
        manager = selection.alias_routing_state
        monkeypatch.setattr(cooldown_state, "_manager", manager)
        account_key = _alibaba_account_cooldown_key()
        candidate_key = (
            "alibaba_token_plan:alibaba_token_plan/qwen3.8-max:"
            "alibaba_token_plan"
        )
        manager.codex.cooldown_until_monotonic_by_key[account_key] = (
            time.monotonic() + 60
        )
        manager.codex.cooldown_until_monotonic_by_key[candidate_key] = (
            time.monotonic() + 60
        )

        async def _cooldown_state(key: str) -> tuple[float, str]:
            return (0.0, "local_fallback")

        _set_selection_runtime_value(
            "_get_codex_active_cooldown_state", _cooldown_state, monkeypatch
        )
        _set_selection_runtime_value(
            "_get_codex_quota_observation_environment",
            lambda: "prod",
            monkeypatch,
        )
        real_clear = cooldown_state.clear_alias_family_cooldown_state
        clear_calls: list[dict[str, Any]] = []

        async def _clear(**kwargs: Any):
            clear_calls.append(kwargs)
            return await real_clear(**{**kwargs, "delete_durable": False})

        monkeypatch.setattr(
            cooldown_state, "clear_alias_family_cooldown_state", _clear
        )

        with _rebound_passthrough_host(
            alias_routing_state=manager,
            _get_codex_active_cooldown_state=_cooldown_state,
            _get_codex_quota_observation_environment=lambda: "prod",
        ):
            result = await selection._select_codex_auto_agent_candidate(
                request=_make_request(),
                request_body={"model": "basic"},
            )

        assert result["candidate"]["model"] in {
            "alibaba_token_plan/qwen3.8-max",
            "alibaba_token_plan/qwen3.7-max",
        }
        assert clear_calls == [
            {
                "alias_family": "codex",
                "canonical_aliases": ["alibaba_token_plan"],
                "cooldown_keys": [account_key],
                "delete_durable": True,
            }
        ]
        assert account_key not in manager.codex.cooldown_until_monotonic_by_key
        assert manager.codex.cooldown_until_monotonic_by_key[candidate_key] > (
            time.monotonic()
        )

    @pytest.mark.parametrize(
        ("remaining_pct", "environment"),
        [
            (25.0, "staging"),
            (25.0, "prod"),
        ],
    )
    @pytest.mark.asyncio
    async def test_stale_and_wrong_environment_evidence_are_unknown(
        self,
        monkeypatch: pytest.MonkeyPatch,
        remaining_pct: float,
        environment: str,
    ) -> None:
        _set_selection_runtime_value(
            "_get_codex_quota_observation_environment",
            lambda: "prod",
            monkeypatch,
        )
        manager = AliasRoutingStateManager()
        monkeypatch.setattr(selection, "alias_routing_state", manager)
        observed_at = (
            time.time() - 901
            if environment == "prod"
            else time.time()
        )
        _seed_alibaba_windows(
            remaining_pct=remaining_pct,
            observed_at=observed_at,
            environment=environment,
        )
        evidence, windows = selection._alibaba_token_plan_quota_evidence(
            state_manager=manager,
            now_epoch=time.time()
        )

        assert evidence is None
        assert windows == []

    @pytest.mark.asyncio
    async def test_partial_window_is_unknown(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _set_selection_runtime_value(
            "_get_codex_quota_observation_environment",
            lambda: "prod",
            monkeypatch,
        )
        manager = AliasRoutingStateManager()
        manager.record_normalized_quota_observations(
            [
                _alibaba_observation(
                    window="5h",
                    remaining_pct=25.0,
                    observed_at=time.time(),
                )
            ]
        )

        evidence, windows = selection._alibaba_token_plan_quota_evidence(
            state_manager=manager,
            now_epoch=time.time()
        )

        assert evidence is None
        assert windows == []

    def test_malformed_and_ambiguous_rows_are_unknown(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _set_selection_runtime_value(
            "_get_codex_quota_observation_environment",
            lambda: "prod",
            monkeypatch,
        )
        valid_observation = selection._alibaba_token_plan_quota_observation_from_row(
            _alibaba_row(),
            expected_environment="prod",
        )
        malformed = selection._alibaba_token_plan_quota_observation_from_row(
            {**_alibaba_row(), "evidence": "{invalid"},
            expected_environment="prod",
        )
        unavailable = selection._alibaba_token_plan_quota_observation_from_row(
            {
                **_alibaba_row(),
                "evidence": {
                    **_alibaba_row()["evidence"],
                    "telemetry_status": "unavailable",
                },
            },
            expected_environment="prod",
        )

        assert valid_observation is not None
        assert malformed is None
        assert unavailable is None

        assert valid_observation is not None
        manager = AliasRoutingStateManager()
        manager.record_normalized_quota_observations(
            [
                {
                    **valid_observation,
                    "quota_period": "7d",
                    "quota_key": "alibaba_token_plan_7d:credits",
                },
                {
                    **valid_observation,
                    "account_hash": "hash-alibaba-2",
                    "quota_period": "5h",
                },
            ]
        )
        evidence, windows = selection._alibaba_token_plan_quota_evidence(
            state_manager=manager,
            now_epoch=time.time(),
        )

        assert evidence is None
        assert windows == []

    def test_mixed_age_required_windows_use_oldest_age(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _set_selection_runtime_value(
            "_get_codex_quota_observation_environment",
            lambda: "prod",
            monkeypatch,
        )
        now = 1_800_000_000.0
        manager = AliasRoutingStateManager()
        manager.record_normalized_quota_observations(
            [
                _alibaba_observation(
                    window="5h",
                    remaining_pct=40.0,
                    observed_at=now - 100.0,
                    account_hash=_ALIBABA_FRESHNESS_IDENTITY,
                ),
                _alibaba_observation(
                    window="7d",
                    remaining_pct=80.0,
                    observed_at=now - 400.0,
                    account_hash=_ALIBABA_FRESHNESS_IDENTITY,
                ),
            ]
        )

        evidence, windows = selection._alibaba_token_plan_quota_evidence(
            state_manager=manager,
            now_epoch=now,
            subscription_identity=_ALIBABA_FRESHNESS_IDENTITY,
        )

        assert evidence is not None
        assert evidence["observation_age_seconds"] == 400.0
        assert evidence["observation_age_seconds"] != 100.0
        assert evidence["freshness_status"] == "fresh"
        assert evidence["missing_required_windows"] == []
        assert evidence["window_ages"] == [
            {
                "quota_period": "5h",
                "observation_age_seconds": 100.0,
                "status": "fresh",
            },
            {
                "quota_period": "7d",
                "observation_age_seconds": 400.0,
                "status": "fresh",
            },
        ]
        assert [window["quota_period"] for window in windows] == ["5h", "7d"]

        state = selection._attach_alibaba_token_plan_quota_state(
            {
                "candidate": {
                    "provider": CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER,
                    "model": "alibaba_token_plan/qwen3.8-max",
                    "subscription_identity": _ALIBABA_FRESHNESS_IDENTITY,
                }
            },
            state_manager=manager,
            now_epoch=now,
        )

        assert state["quota_snapshot_age_seconds"] == 400.0
        assert state["quota_window_ages"] == evidence["window_ages"]
        assert state["quota_freshness_status"] == "fresh"
        assert state["quota_missing_required_windows"] == []
        assert state.get("skip_reason") is None

    def test_missing_required_window_is_explicit_and_not_fresh(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _set_selection_runtime_value(
            "_get_codex_quota_observation_environment",
            lambda: "prod",
            monkeypatch,
        )
        now = 1_800_000_000.0
        manager = AliasRoutingStateManager()
        manager.record_normalized_quota_observations(
            [
                _alibaba_observation(
                    window="5h",
                    remaining_pct=40.0,
                    observed_at=now - 100.0,
                    account_hash=_ALIBABA_FRESHNESS_IDENTITY,
                ),
                _alibaba_observation(
                    window="7d",
                    remaining_pct=40.0,
                    observed_at=now - 1000.0,
                    account_hash=_ALIBABA_FRESHNESS_IDENTITY,
                ),
            ]
        )

        evidence, windows = selection._alibaba_token_plan_quota_evidence(
            state_manager=manager,
            now_epoch=now,
            subscription_identity=_ALIBABA_FRESHNESS_IDENTITY,
        )

        assert evidence is not None
        assert evidence["observation_age_seconds"] is None
        assert evidence["freshness_status"] == "missing_required_window"
        assert evidence["missing_required_windows"] == ["7d"]
        assert evidence["window_ages"] == [
            {
                "quota_period": "5h",
                "observation_age_seconds": 100.0,
                "status": "fresh",
            },
            {
                "quota_period": "7d",
                "observation_age_seconds": None,
                "status": "missing",
            },
        ]
        assert [window["quota_period"] for window in windows] == ["5h"]
        assert all("remaining_pct" in window for window in windows)

        state = selection._attach_alibaba_token_plan_quota_state(
            {
                "candidate": {
                    "provider": CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER,
                    "model": "alibaba_token_plan/qwen3.8-max",
                    "subscription_identity": _ALIBABA_FRESHNESS_IDENTITY,
                }
            },
            state_manager=manager,
            now_epoch=now,
        )

        assert "quota_snapshot_age_seconds" not in state
        assert state["quota_freshness_status"] == "missing_required_window"
        assert state["quota_missing_required_windows"] == ["7d"]
        assert state["quota_window_ages"] == evidence["window_ages"]
        assert state.get("skip_reason") is None
        assert "alibaba_token_plan_quota_observation" in state

    @pytest.mark.asyncio
    async def test_missing_required_window_does_not_clear_account_cooldown(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A lone fresh positive 5h window must not clear the account cooldown."""
        identity = _ALIBABA_FRESHNESS_IDENTITY
        account_key = alibaba_token_plan_account_quota_cooldown_key(identity)
        assert account_key is not None
        now = 1_800_000_000.0
        manager = AliasRoutingStateManager()
        manager.record_normalized_quota_observations(
            [
                _alibaba_observation(
                    window="5h",
                    remaining_pct=40.0,
                    observed_at=now - 100.0,
                    account_hash=identity,
                    expected_reset_at=now + 3600.0,
                )
            ]
        )
        monkeypatch.setattr(selection.time, "time", lambda: now)
        _set_selection_runtime_value(
            "alias_routing_state",
            manager,
            monkeypatch,
        )
        _set_selection_runtime_value(
            "_get_codex_quota_observation_environment",
            lambda: "prod",
            monkeypatch,
        )
        _set_selection_runtime_value(
            "_hydrate_alibaba_token_plan_quota_observations",
            AsyncMock(return_value=None),
            monkeypatch,
        )

        async def _cooldown_state(key: str) -> tuple[float, str]:
            return (0.0, "local_fallback")

        _set_selection_runtime_value(
            "_get_codex_active_cooldown_state",
            _cooldown_state,
            monkeypatch,
        )
        _set_selection_candidates(
            (
                {
                    "provider": CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER,
                    "model": "alibaba_token_plan/qwen3.8-max",
                    "route_family": "alibaba_token_plan_chat_completions_adapter",
                    "subscription_identity": identity,
                },
            )
        )
        monkeypatch.setattr(cooldown_state, "_manager", manager)
        manager.codex.cooldown_until_monotonic_by_key[account_key] = (
            time.monotonic() + 60
        )
        real_clear = cooldown_state.clear_alias_family_cooldown_state
        clear_calls: list[dict[str, Any]] = []

        async def _clear(**kwargs: Any):
            clear_calls.append(kwargs)
            return await real_clear(**{**kwargs, "delete_durable": False})

        monkeypatch.setattr(
            cooldown_state, "clear_alias_family_cooldown_state", _clear
        )

        with _rebound_passthrough_host(
            alias_routing_state=manager,
            _get_codex_active_cooldown_state=_cooldown_state,
            _get_codex_quota_observation_environment=lambda: "prod",
        ):
            result = await selection._select_codex_auto_agent_candidate(
                request=_make_request(),
                request_body={"model": "basic"},
            )

        assert result["candidate"]["model"] == "alibaba_token_plan/qwen3.8-max"
        assert result.get("skip_reason") is None
        assert result["quota_freshness_status"] == "missing_required_window"
        assert result["quota_missing_required_windows"] == ["7d"]
        assert clear_calls == []
        assert account_key in manager.codex.cooldown_until_monotonic_by_key

    def test_lone_monthly_window_is_a_complete_fresh_family(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _set_selection_runtime_value(
            "_get_codex_quota_observation_environment",
            lambda: "prod",
            monkeypatch,
        )
        now = 1_800_000_000.0
        manager = AliasRoutingStateManager()
        manager.record_normalized_quota_observations(
            [
                _alibaba_observation(
                    window="monthly",
                    remaining_pct=55.0,
                    observed_at=now - 250.0,
                    account_hash=_ALIBABA_FRESHNESS_IDENTITY,
                )
            ]
        )

        evidence, windows = selection._alibaba_token_plan_quota_evidence(
            state_manager=manager,
            now_epoch=now,
            subscription_identity=_ALIBABA_FRESHNESS_IDENTITY,
        )

        assert evidence is not None
        assert evidence["observation_age_seconds"] == 250.0
        assert evidence["freshness_status"] == "fresh"
        assert evidence["missing_required_windows"] == []
        assert evidence["window_ages"] == [
            {
                "quota_period": "monthly",
                "observation_age_seconds": 250.0,
                "status": "fresh",
            }
        ]
        assert [window["quota_period"] for window in windows] == ["monthly"]

        state = selection._attach_alibaba_token_plan_quota_state(
            {
                "candidate": {
                    "provider": CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER,
                    "model": "alibaba_token_plan/qwen3.8-max",
                    "subscription_identity": _ALIBABA_FRESHNESS_IDENTITY,
                }
            },
            state_manager=manager,
            now_epoch=now,
        )

        assert state["quota_snapshot_age_seconds"] == 250.0
        assert state["quota_freshness_status"] == "fresh"
        assert state["quota_missing_required_windows"] == []
        assert state.get("skip_reason") is None

    @pytest.mark.asyncio
    async def test_unknown_sidecar_leaves_ali004_cooldown_intact(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _set_selection_candidates(_bound_alibaba_candidates())
        _set_selection_runtime_value(
            "_get_codex_quota_observation_environment",
            lambda: "prod",
            monkeypatch,
        )
        account_key = _alibaba_account_cooldown_key()

        async def _cooldown_state(key: str) -> tuple[float, str]:
            if key == account_key:
                return (60.0, "durable_cache")
            return (0.0, "local_fallback")

        clear = AsyncMock()
        _set_selection_runtime_value(
            "_get_codex_active_cooldown_state", _cooldown_state, monkeypatch
        )
        _set_selection_runtime_value(
            "_clear_alibaba_token_plan_account_quota_cooldown",
            clear,
            monkeypatch,
        )

        with _rebound_passthrough_host(
            alias_routing_state=selection.alias_routing_state,
            _get_codex_active_cooldown_state=_cooldown_state,
            _get_codex_quota_observation_environment=lambda: "prod",
            _clear_alibaba_token_plan_account_quota_cooldown=clear,
        ):
            with pytest.raises(HTTPException) as caught:
                await selection._select_codex_auto_agent_candidate(
                    request=_make_request(),
                    request_body={
                        "model": "basic",
                        "litellm_metadata": {"redispatch_ordinal": 1},
                    },
                )

        assert [
            candidate["reason"] for candidate in caught.value.detail["candidates"]
        ] == ["account_quota_cooldown", "account_quota_cooldown"]
        clear.assert_not_awaited()


def _owned_interchangeable_record(
    *,
    label: str = "account1",
    account_hash: str = "hash-account-1",
) -> dict[str, Any]:
    return {
        "state": "owned",
        "owner": "owner-1",
        "attributes": {
            "provider": "openai",
            "model": "gpt-5.3-codex",
            "route_family": "codex_responses",
            "account_label": label,
            "account_hash": account_hash,
            "account_lane": f"codex-oauth:{label}:{account_hash}",
            "credential_affinity": "interchangeable",
        },
    }


class TestCodexAccountBound:
    def test_unbound_policy_does_not_create_permanent_slots(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from types import SimpleNamespace

        inventory = SimpleNamespace(
            routing=SimpleNamespace(accounts_are_interchangeable=True)
        )
        monkeypatch.setattr(
            "litellm.secret_managers.codex_oauth_inventory.load_codex_oauth_inventory",
            lambda: inventory,
        )
        adjusted = selection._apply_codex_oauth_inventory_affinity_policy(
            _oauth_account_candidate(),
            inventory=inventory,
        )
        assert adjusted is not None
        assert adjusted["codex_oauth_credential_affinity"] == "interchangeable"
        assert "codex_oauth_account_label" not in adjusted
        assert "codex_oauth_account_hash" not in adjusted
        assert "codex_oauth_lane_key" not in adjusted

    def test_account_bound_policy_preserves_creating_lane(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from types import SimpleNamespace

        inventory = SimpleNamespace(
            routing=SimpleNamespace(accounts_are_interchangeable=True)
        )
        monkeypatch.setattr(
            "litellm.secret_managers.codex_oauth_inventory.load_codex_oauth_inventory",
            lambda: inventory,
        )
        affinity = _oauth_account_candidate()
        adjusted = selection._apply_codex_oauth_inventory_affinity_policy(
            affinity,
            account_bound=True,
            inventory=inventory,
        )
        assert adjusted is not None
        assert adjusted["codex_oauth_credential_affinity"] == "interchangeable"
        assert adjusted["codex_oauth_account_label"] == "account1"
        assert adjusted["codex_oauth_lane_key"] == (
            "codex-oauth:account1:hash-account-1"
        )

    def test_owner_hint_omits_account_identity_by_default(self) -> None:
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
            session_affinity as sa,
        )

        default_hint = sa.owner_record_as_affinity_hint(
            _owned_interchangeable_record()
        )
        assert default_hint is not None
        assert default_hint["codex_oauth_credential_affinity"] == "interchangeable"
        assert "codex_oauth_account_label" not in default_hint
        assert "codex_oauth_lane_key" not in default_hint

        pinned = sa.owner_record_as_affinity_hint(
            _owned_interchangeable_record(),
            preserve_account_identity=True,
        )
        assert pinned is not None
        assert pinned["codex_oauth_account_label"] == "account1"
        assert pinned["codex_oauth_lane_key"] == (
            "codex-oauth:account1:hash-account-1"
        )

    def test_pre_state_failover_remains_available(self) -> None:
        candidate = _oauth_account_candidate()
        planned = selection._plan_codex_oauth_account_failover(
            _make_request(),
            candidate=candidate,
            selection={"candidate": candidate, "failover_ordinal": 0},
            attempt_record={
                "failure_phase": "direct_openai_provider_response",
                "attempted_provider_call": True,
                "admission_decision": "confirmed_exhausted",
                "admission_account_hash": candidate["codex_oauth_account_hash"],
            },
            error_class="usage_limit_reached",
            has_continuation_state=True,
            has_previous_response_id=False,
            has_account_bound_state=False,
        )
        assert planned is True

    def test_account_bound_state_blocks_failover(self) -> None:
        candidate = _oauth_account_candidate()
        planned = selection._plan_codex_oauth_account_failover(
            _make_request(),
            candidate=candidate,
            selection={
                "candidate": candidate,
                "failover_ordinal": 0,
                "has_account_bound_state": True,
            },
            attempt_record={
                "failure_phase": "direct_openai_provider_response",
                "attempted_provider_call": True,
            },
            error_class="usage_limit_reached",
            has_continuation_state=True,
            has_previous_response_id=False,
            has_account_bound_state=True,
        )
        assert planned is False

    def test_safe_metadata_exposes_lane_not_payload(self) -> None:
        attached = selection._attach_account_bound_selection_metadata(
            {
                "candidate": {
                    **_oauth_account_candidate(),
                    "encrypted_content": "do-not-leak",
                    "Authorization": "Bearer secret",
                }
            },
            has_account_bound_state=True,
            affinity={
                "codex_oauth_lane_key": (
                    "codex-oauth:account1:hash-account-1"
                ),
                "encrypted_content": "do-not-leak",
            },
        )
        assert attached["has_account_bound_state"] is True
        assert attached["account_bound_classification"] == "account_bound"
        assert attached["account_bound_owner_lane"] == (
            "codex-oauth:account1:hash-account-1"
        )
        assert "encrypted_content" not in attached
        assert "Authorization" not in attached

    @pytest.mark.asyncio
    async def test_fresh_unbound_selection_keeps_first_available(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _set_selection_runtime_value(
            "_has_account_bound_state",
            lambda _body: False,
            monkeypatch,
        )
        candidates = (
            _candidate("openai", "gpt-4o"),
            _candidate("xai", "grok-4", last_resort=True),
        )
        _set_selection_candidates(candidates)

        result = await selection._select_codex_auto_agent_candidate(
            request=_make_request(),
            request_body={"model": "basic"},
        )
        assert result["selection_reason"] == "first_available"
        assert result["candidate"]["provider"] == "openai"
        assert result["has_account_bound_state"] is False
        assert result["account_bound_classification"] == "unbound"
        assert "account_bound_owner_lane" not in result

    def _patch_bound_owner_selector(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        affinity_state: dict[str, Any],
        stub_classifier: bool = True,
    ) -> AsyncMock:
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
            session_affinity as sa,
        )

        async def _owned(**_kwargs):
            return (_owned_interchangeable_record(), "cache-key", None)

        monkeypatch.setattr(sa, "get_session_owner_record", _owned)
        monkeypatch.setattr(
            sa,
            "resolve_canonical_session_identity",
            lambda *_args, **_kwargs: "sess-openai-019",
        )
        if stub_classifier:
            _set_selection_runtime_value(
                "_has_account_bound_state",
                lambda _body: True,
                monkeypatch,
            )
        _set_selection_runtime_value(
            "_apply_codex_oauth_inventory_affinity_policy",
            lambda affinity, inventory=None, *, account_bound=False: affinity,
            monkeypatch,
        )
        _set_selection_runtime_value(
            "_find_codex_auto_agent_affinity_candidate",
            lambda *_args, **_kwargs: {
                "provider": "openai",
                "model": "gpt-5.3-codex",
                "route_family": "codex_responses",
                "last_resort": False,
            },
            monkeypatch,
        )
        _set_selection_runtime_value(
            "_build_codex_auto_agent_affinity_candidate_state",
            AsyncMock(return_value=affinity_state),
            monkeypatch,
        )
        alternate = AsyncMock(
            side_effect=AssertionError("alternate account selection must not run")
        )
        _set_selection_runtime_value(
            "_build_codex_auto_agent_candidate_states",
            alternate,
            monkeypatch,
        )
        return alternate

    @pytest.mark.asyncio
    async def test_bound_owner_pins_creating_lane(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        pinned = _oauth_account_candidate()
        affinity_state = {
            "candidate": pinned,
            "lane_key": pinned["codex_oauth_lane_key"],
            "cooldown_seconds": 0.0,
            "skip_reason": None,
            "cooldown_state_source": "local_fallback",
        }
        alternate = self._patch_bound_owner_selector(
            monkeypatch,
            affinity_state=affinity_state,
        )

        result = await selection._select_codex_auto_agent_candidate(
            request=_make_request(),
            request_body={"model": "basic"},
        )
        assert result["selection_reason"] == "session_owner_pin"
        assert result["candidate"]["codex_oauth_account_label"] == "account1"
        assert result["has_account_bound_state"] is True
        assert result["account_bound_classification"] == "account_bound"
        assert result["account_bound_owner_lane"] == pinned["codex_oauth_lane_key"]
        alternate.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_unavailable_bound_owner_fails_closed_without_alternate(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        pinned = _oauth_account_candidate()
        affinity_state = {
            "candidate": pinned,
            "lane_key": pinned["codex_oauth_lane_key"],
            "cooldown_seconds": 0.0,
            "skip_reason": "quota_exhausted",
            "failure_phase": "quota_exhausted",
            "cooldown_state_source": "local_fallback",
        }
        alternate = self._patch_bound_owner_selector(
            monkeypatch,
            affinity_state=affinity_state,
        )

        with pytest.raises(HTTPException) as exc_info:
            await selection._select_codex_auto_agent_candidate(
                request=_make_request(),
                request_body={"model": "basic"},
            )
        detail = exc_info.value.detail
        assert exc_info.value.status_code == 429
        assert detail["redispatch_required"] is True
        assert detail["error"]["code"] == (
            "aawm_codex_auto_agent_redispatch_required"
        )
        assert detail["failure_phase"] == "account_bound_owner_unavailable"
        assert detail["attempted_provider_call"] is False
        alternate.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_resp_previous_response_id_pins_creating_lane(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        pinned = _oauth_account_candidate()
        affinity_state = {
            "candidate": pinned,
            "lane_key": pinned["codex_oauth_lane_key"],
            "cooldown_seconds": 0.0,
            "skip_reason": None,
            "cooldown_state_source": "local_fallback",
        }
        alternate = self._patch_bound_owner_selector(
            monkeypatch,
            affinity_state=affinity_state,
            stub_classifier=False,
        )
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
            audit_build,
        )

        _set_selection_runtime_value(
            "_has_account_bound_state",
            audit_build._aawm_auto_agent_audit_request_has_account_bound_state,
            monkeypatch,
        )

        result = await selection._select_codex_auto_agent_candidate(
            request=_make_request(),
            request_body={"model": "basic", "previous_response_id": "resp_123"},
        )
        assert result["selection_reason"] == "session_owner_pin"
        assert result["candidate"]["codex_oauth_account_label"] == "account1"
        assert result["has_account_bound_state"] is True
        assert result["account_bound_classification"] == "account_bound"
        assert result["account_bound_owner_lane"] == pinned["codex_oauth_lane_key"]
        alternate.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_micro_cooldown_clears_after_one_wait_on_same_owner_lane(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        pinned = _oauth_account_candidate()
        hot_state = {
            "candidate": pinned,
            "lane_key": pinned["codex_oauth_lane_key"],
            "cooldown_seconds": 0.5,
            "skip_reason": None,
            "cooldown_state_source": "memory",
        }
        clear_state = {**hot_state, "cooldown_seconds": 0.0}
        alternate = self._patch_bound_owner_selector(
            monkeypatch,
            affinity_state=hot_state,
        )
        _set_selection_runtime_value(
            "_has_continuation_state",
            lambda _body: True,
            monkeypatch,
        )
        state_builder = AsyncMock(side_effect=[hot_state, clear_state])
        _set_selection_runtime_value(
            "_build_codex_auto_agent_affinity_candidate_state",
            state_builder,
            monkeypatch,
        )
        sleep = AsyncMock()
        monkeypatch.setattr(selection.asyncio, "sleep", sleep)
        body = {"model": "basic", "previous_response_id": "resp_123"}

        result = await selection._select_codex_auto_agent_candidate(
            request=_make_request(),
            request_body=body,
        )

        sleep.assert_awaited_once_with(0.5)
        assert state_builder.await_count == 2
        assert result["selection_reason"] == "session_owner_pin"
        assert result["candidate"] == pinned
        assert result["account_bound_owner_lane"] == pinned["codex_oauth_lane_key"]
        assert body == {"model": "basic", "previous_response_id": "resp_123"}
        alternate.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_micro_cooldown_remains_hot_then_uses_existing_raise(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        pinned = _oauth_account_candidate()
        first_state = {
            "candidate": pinned,
            "lane_key": pinned["codex_oauth_lane_key"],
            "cooldown_seconds": 0.5,
            "skip_reason": None,
            "cooldown_state_source": "memory",
        }
        refreshed_state = {**first_state, "cooldown_seconds": 0.25}
        alternate = self._patch_bound_owner_selector(
            monkeypatch,
            affinity_state=first_state,
        )
        _set_selection_runtime_value(
            "_has_continuation_state",
            lambda _body: True,
            monkeypatch,
        )
        state_builder = AsyncMock(
            side_effect=[first_state, refreshed_state]
        )
        _set_selection_runtime_value(
            "_build_codex_auto_agent_affinity_candidate_state",
            state_builder,
            monkeypatch,
        )
        sleep = AsyncMock()
        monkeypatch.setattr(selection.asyncio, "sleep", sleep)
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
            session_affinity as sa,
        )

        activate = AsyncMock(
            side_effect=AssertionError("effective identity must not activate")
        )
        monkeypatch.setattr(
            sa,
            "activate_session_owner_redispatch_effective_identity",
            activate,
        )

        with pytest.raises(HTTPException) as exc_info:
            await selection._select_codex_auto_agent_candidate(
                request=_make_request(),
                request_body={"model": "basic"},
            )

        sleep.assert_awaited_once_with(0.5)
        assert state_builder.await_count == 2
        assert exc_info.value.status_code == 429
        assert exc_info.value.detail["error"]["code"] == (
            "aawm_codex_auto_agent_in_flight_provider_cooling_down"
        )
        assert exc_info.value.detail["candidate"]["cooldown_seconds"] == 0.25
        assert exc_info.value.headers["Retry-After"] == "1"
        activate.assert_not_awaited()
        alternate.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_micro_cooldown_longer_than_one_second_is_unchanged(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        pinned = _oauth_account_candidate()
        state = {
            "candidate": pinned,
            "lane_key": pinned["codex_oauth_lane_key"],
            "cooldown_seconds": 1.1,
            "skip_reason": None,
            "cooldown_state_source": "memory",
        }
        alternate = self._patch_bound_owner_selector(
            monkeypatch,
            affinity_state=state,
        )
        _set_selection_runtime_value(
            "_has_continuation_state",
            lambda _body: True,
            monkeypatch,
        )
        state_builder = AsyncMock(return_value=state)
        _set_selection_runtime_value(
            "_build_codex_auto_agent_affinity_candidate_state",
            state_builder,
            monkeypatch,
        )
        sleep = AsyncMock()
        monkeypatch.setattr(selection.asyncio, "sleep", sleep)

        with pytest.raises(HTTPException) as exc_info:
            await selection._select_codex_auto_agent_candidate(
                request=_make_request(),
                request_body={"model": "basic"},
            )

        sleep.assert_not_awaited()
        assert state_builder.await_count == 1
        assert exc_info.value.status_code == 429
        alternate.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_micro_cooldown_cancellation_propagates(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        pinned = _oauth_account_candidate()
        state = {
            "candidate": pinned,
            "lane_key": pinned["codex_oauth_lane_key"],
            "cooldown_seconds": 0.5,
            "skip_reason": None,
            "cooldown_state_source": "memory",
        }
        alternate = self._patch_bound_owner_selector(
            monkeypatch,
            affinity_state=state,
        )
        _set_selection_runtime_value(
            "_has_continuation_state",
            lambda _body: True,
            monkeypatch,
        )
        state_builder = AsyncMock(return_value=state)
        _set_selection_runtime_value(
            "_build_codex_auto_agent_affinity_candidate_state",
            state_builder,
            monkeypatch,
        )
        sleep = AsyncMock(side_effect=selection.asyncio.CancelledError)
        monkeypatch.setattr(selection.asyncio, "sleep", sleep)

        with pytest.raises(selection.asyncio.CancelledError):
            await selection._select_codex_auto_agent_candidate(
                request=_make_request(),
                request_body={"model": "basic"},
            )

        sleep.assert_awaited_once_with(0.5)
        assert state_builder.await_count == 1
        alternate.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_micro_cooldown_does_not_activate_effective_identity(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        pinned = _oauth_account_candidate()
        hot_state = {
            "candidate": pinned,
            "lane_key": pinned["codex_oauth_lane_key"],
            "cooldown_seconds": 0.5,
            "skip_reason": None,
            "cooldown_state_source": "memory",
        }
        clear_state = {**hot_state, "cooldown_seconds": 0.0}
        alternate = self._patch_bound_owner_selector(
            monkeypatch,
            affinity_state=hot_state,
        )
        _set_selection_runtime_value(
            "_has_continuation_state",
            lambda _body: True,
            monkeypatch,
        )
        state_builder = AsyncMock(side_effect=[hot_state, clear_state])
        _set_selection_runtime_value(
            "_build_codex_auto_agent_affinity_candidate_state",
            state_builder,
            monkeypatch,
        )
        sleep = AsyncMock()
        monkeypatch.setattr(selection.asyncio, "sleep", sleep)
        activate = AsyncMock(
            side_effect=AssertionError("effective identity must not activate")
        )
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
            session_affinity as sa,
        )

        monkeypatch.setattr(
            sa,
            "activate_session_owner_redispatch_effective_identity",
            activate,
        )

        body = {"model": "basic", "previous_response_id": "resp_123"}
        result = await selection._select_codex_auto_agent_candidate(
            request=_make_request(),
            request_body=body,
        )

        assert result["candidate"]["codex_oauth_account_label"] == "account1"
        assert result["account_bound_owner_lane"] == pinned["codex_oauth_lane_key"]
        assert body["previous_response_id"] == "resp_123"
        activate.assert_not_awaited()
        alternate.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_micro_cooldown_clears_for_alibaba_token_plan_owner_lane(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
            session_affinity as sa,
        )

        pinned = {
            "provider": "alibaba_token_plan",
            "model": "alibaba_token_plan/qwen3.6-flash",
            "route_family": "codex_alibaba_token_plan_chat_completions_adapter",
            "last_resort": False,
        }
        affinity = dict(pinned)
        hot_state = {
            "candidate": pinned,
            "lane_key": "alibaba_token_plan",
            "cooldown_seconds": 0.5,
            "skip_reason": None,
            "cooldown_state_source": "memory",
        }
        clear_state = {**hot_state, "cooldown_seconds": 0.0}
        alternate = self._patch_bound_owner_selector(
            monkeypatch,
            affinity_state=hot_state,
            stub_classifier=False,
        )
        _set_selection_runtime_value(
            "_has_continuation_state",
            lambda _body: True,
            monkeypatch,
        )
        _set_selection_runtime_value(
            "_find_codex_auto_agent_affinity_candidate",
            lambda *_args, **_kwargs: pinned,
            monkeypatch,
        )
        monkeypatch.setattr(
            sa,
            "owner_record_as_affinity_hint",
            lambda *_args, **_kwargs: affinity,
        )
        state_builder = AsyncMock(side_effect=[hot_state, clear_state])
        _set_selection_runtime_value(
            "_build_codex_auto_agent_affinity_candidate_state",
            state_builder,
            monkeypatch,
        )
        sleep = AsyncMock()
        monkeypatch.setattr(selection.asyncio, "sleep", sleep)
        activate = AsyncMock(
            side_effect=AssertionError("effective identity must not activate")
        )
        monkeypatch.setattr(
            sa,
            "activate_session_owner_redispatch_effective_identity",
            activate,
        )
        body = {
            "model": "basic",
            "previous_response_id": "resp_alibaba_123",
        }

        result = await selection._select_codex_auto_agent_candidate(
            request=_make_request(),
            request_body=body,
        )

        sleep.assert_awaited_once_with(0.5)
        assert state_builder.await_count == 2
        assert result["candidate"] == pinned
        assert result["lane_key"] == "alibaba_token_plan"
        assert result["session_owner_id"] == "owner-1"
        assert body["previous_response_id"] == "resp_alibaba_123"
        activate.assert_not_awaited()
        alternate.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_resp_previous_response_id_fails_closed_without_alternate(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        pinned = _oauth_account_candidate()
        affinity_state = {
            "candidate": pinned,
            "lane_key": pinned["codex_oauth_lane_key"],
            "cooldown_seconds": 0.0,
            "skip_reason": "quota_exhausted",
            "failure_phase": "quota_exhausted",
            "cooldown_state_source": "local_fallback",
        }
        alternate = self._patch_bound_owner_selector(
            monkeypatch,
            affinity_state=affinity_state,
            stub_classifier=False,
        )
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
            audit_build,
        )

        _set_selection_runtime_value(
            "_has_account_bound_state",
            audit_build._aawm_auto_agent_audit_request_has_account_bound_state,
            monkeypatch,
        )

        with pytest.raises(HTTPException) as exc_info:
            await selection._select_codex_auto_agent_candidate(
                request=_make_request(),
                request_body={"model": "basic", "previous_response_id": "resp_123"},
            )
        detail = exc_info.value.detail
        assert exc_info.value.status_code == 429
        assert detail["redispatch_required"] is True
        assert detail["error"]["code"] == (
            "aawm_codex_auto_agent_redispatch_required"
        )
        assert detail["failure_phase"] == "account_bound_owner_unavailable"
        assert detail["attempted_provider_call"] is False
        alternate.assert_not_awaited()


    @pytest.mark.asyncio
    async def test_installed_host_classifier_marks_bound_payloads(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from litellm.proxy.pass_through_endpoints import (
            llm_passthrough_endpoints as lpe,
        )
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
            audit_build,
        )

        host_classifier = getattr(
            lpe,
            "_aawm_auto_agent_audit_request_has_account_bound_state",
        )
        assert callable(host_classifier)
        assert host_classifier is audit_build._aawm_auto_agent_audit_request_has_account_bound_state
        assert not hasattr(
            lpe,
            "_codex_auto_agent_request_has_account_bound_state",
        )
        # Isolate from the autouse fixture's false stub. Bind the canonical
        # installed host classifier into the selection runtime seam.
        _set_selection_runtime_value(
            "_has_account_bound_state",
            host_classifier,
            monkeypatch,
        )

        bound_bodies = (
            {
                "model": "basic",
                "previous_response_id": "resp_123",
            },
            {
                "model": "basic",
                "encrypted_content": "SECRET_ENCRYPTED_BLOB",
            },
            {
                "model": "basic",
                "input": [{"item_reference": {"id": "rs_nested_ref_123"}}],
            },
            {
                "model": "basic",
                "input": [{"type": "reasoning", "summary": []}],
            },
            {
                "model": "basic",
                "input": [
                    {
                        "type": "function_call_output",
                        "output": "SECRET_TOOL_OUTPUT",
                    }
                ],
            },
        )
        fresh_body = {
            "model": "basic",
            "input": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there"},
            ],
        }
        for bound_body in bound_bodies:
            assert host_classifier(bound_body) is True
        assert host_classifier(fresh_body) is False

        # Selector now exercises the canonical installed classifier via the
        # existing selection runtime seam. Do not stub that classifier.
        pinned = _oauth_account_candidate()
        affinity_state = {
            "candidate": pinned,
            "lane_key": pinned["codex_oauth_lane_key"],
            "cooldown_seconds": 0.0,
            "skip_reason": None,
            "cooldown_state_source": "local_fallback",
        }
        alternate = self._patch_bound_owner_selector(
            monkeypatch,
            affinity_state=affinity_state,
            stub_classifier=False,
        )

        result = await selection._select_codex_auto_agent_candidate(
            request=_make_request(),
            request_body=bound_bodies[0],
        )
        assert result["has_account_bound_state"] is True
        assert result["account_bound_classification"] == "account_bound"
        assert result["account_bound_owner_lane"] == pinned["codex_oauth_lane_key"]
        alternate.assert_not_awaited()
