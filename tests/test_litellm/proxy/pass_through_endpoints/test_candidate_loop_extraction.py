"""Wave 2 structural pin: the alias candidate retry loop lives in the package.

Extends the ``test_rr054_structural_extraction.py`` AST-ownership discipline to
the Wave-2 candidate-loop extraction
(``.analysis/plan-godmodule-decomposition-r3-remediation-2026-07-23.md``):

- the loop body (``handle_alias_route``) is defined in
  ``aawm_alias_routing/candidate_loop.py`` and must NOT be re-defined as a
  function body in the god-module
- ``_handle_auto_agent_alias_route`` remains on the god-module (39 test files
  depend on the name) but is now a THIN façade that delegates to
  ``candidate_loop.handle_alias_route``
- the typed seam bundle (``AliasRouteServices``) is defined in
  ``aawm_alias_routing/interfaces.py`` and must not be re-defined on the
  god-module

Write-only surface: this file. No production edits.
"""

from __future__ import annotations

import asyncio
import ast
import json
from collections.abc import Awaitable, Callable
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional
from unittest.mock import AsyncMock

from fastapi import HTTPException
import pytest
from starlette.requests import Request
from starlette.responses import Response

from litellm.proxy.pass_through_endpoints import aawm_alias_routing as package
from litellm.proxy.pass_through_endpoints import llm_passthrough_endpoints as lpe
from litellm.proxy.pass_through_endpoints.aawm_alias_routing import candidate_loop
from litellm.proxy.pass_through_endpoints.aawm_alias_routing import selection as selection_mod
from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
    pre_commit_retry as pre_commit_retry_module,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing import session_affinity
from litellm.proxy.pass_through_endpoints.aawm_alias_routing import snapshot_select
from litellm.proxy.pass_through_endpoints.aawm_alias_routing import error_signals
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.failure_vocabulary import (
    ZenFailure,
)
from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
    codex_candidate_calls,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.config_startup import (
    DEFAULT_CONFIG_DIR,
    compile_directory,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.pre_commit_retry import (
    _build_openai_capacity_target_identity,
    get_or_create_openai_alpha_capacity_retry_coordinator,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing import cooldown_state as cooldown_state_mod
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.cooldown_state import (
    configure_cooldown_state_runtime,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.state import (
    AliasRoutingStateManager,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.policy import (
    CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_ACCOUNT_QUOTA_COOLDOWN_KEY,
    CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_LANE_KEY,
    CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER,
    CODEX_AUTO_AGENT_ZAI_CODING_PLAN_PROVIDER,
)
from litellm.proxy._types import ProxyException
from litellm.proxy.pass_through_endpoints.streaming_handler import (
    ResponsesStreamPreCommitFailure,
)

PACKAGE_DIR = Path(package.__file__).resolve().parent
GOD_PATH = Path(lpe.__file__).resolve()
CANDIDATE_LOOP_PATH = PACKAGE_DIR / "candidate_loop.py"
INTERFACES_PATH = PACKAGE_DIR / "interfaces.py"


def test_opencode_zen_cached_alias_failure_classifies_without_candidate() -> None:
    """A translated alias 429 keeps its typed provider classification."""
    exc = RuntimeError("sanitized provider failure")
    exc._aawm_zen_failure = ZenFailure(
        class_name="capacity",
        origin="upstream",
        route="alias",
        status_code=429,
        public_status_code=429,
        scope="account",
        retryable=True,
        fallback=True,
        error_class="capacity_exhausted",
        cooldown_seconds=30.0,
        retry_after_seconds=None,
        reset_after_seconds=None,
        public_detail="OpenCode Zen capacity is temporarily unavailable.",
    )

    assert (
        error_signals._classify_codex_auto_agent_retryable_exhaustion(exc)
        == "capacity_exhausted"
    )


def test_opencode_zen_alias_stream_callback_preserves_provider_failure() -> None:
    """The rebound stream callback records a typed alias provider 429."""
    exc = HTTPException(
        status_code=429,
        detail={
            "error": {
                "type": "FreeUsageLimitError",
                "message": "Free usage limit reached",
            }
        },
    )

    callback = getattr(lpe, "_opencode_zen_alias_stream_error")
    assert callback is getattr(
        codex_candidate_calls, "_opencode_zen_alias_stream_error"
    )
    assert callback(exc) is None
    failure = getattr(exc, "_aawm_zen_failure")
    assert isinstance(failure, ZenFailure)
    assert failure.route == "alias"
    assert failure.origin == "upstream"
    assert failure.public_status_code == 429


class _StructuredWeeklyExhaustion(Exception):
    def __init__(self) -> None:
        super().__init__("Token Plan exhausted")
        self.status_code = 429
        self._aawm_provider_returned = True
        self.detail = {
            "error": {
                "type": "insufficient_quota",
                "code": "token_plan_quota_exhausted",
                "message": (
                    "Your token-plan 1-week quota has been exhausted. "
                    "The quota will reset at 08-27 12:04:00 UTC."
                ),
            }
        }


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _parse(path: Path) -> ast.AST:
    return ast.parse(_read(path), filename=str(path))


def _top_level_function_names(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    assert isinstance(tree, ast.Module)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
    return names


def _function_node(tree: ast.AST, name: str) -> ast.AST | None:
    assert isinstance(tree, ast.Module)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    return None


def _call_attr_names(fn_node: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(fn_node):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name):
            names.add(func.id)
            continue
        if isinstance(func, ast.Attribute):
            parts: list[str] = []
            cur: ast.AST = func
            while isinstance(cur, ast.Attribute):
                parts.append(cur.attr)
                cur = cur.value
            if isinstance(cur, ast.Name):
                parts.append(cur.id)
            names.add(".".join(reversed(parts)))
    return names


def test_candidate_loop_body_is_defined_in_package() -> None:
    """``handle_alias_route`` is a real function body in ``candidate_loop.py``."""
    assert CANDIDATE_LOOP_PATH.is_file(), CANDIDATE_LOOP_PATH
    loop_source = _read(CANDIDATE_LOOP_PATH)
    tree = _parse(CANDIDATE_LOOP_PATH)
    assert "handle_alias_route" in _top_level_function_names(tree), "candidate_loop.py must define handle_alias_route"
    # Substance markers proving the R3-1 widened-lock body lives here.
    for marker in (
        "async def handle_alias_route",
        "candidate_probe_lock",
        "probe_lock.release()",
        "CooldownPublicationPlan",
    ):
        assert marker in loop_source, f"candidate_loop.py missing loop-body marker {marker!r}"


def test_god_module_does_not_define_loop_body() -> None:
    """The loop body must NOT be re-defined as a function in the god-module."""
    god_tree = _parse(GOD_PATH)
    god_fns = _top_level_function_names(god_tree)
    assert "handle_alias_route" not in god_fns, (
        "god-module re-defines the candidate loop body (handle_alias_route); "
        "it must delegate to aawm_alias_routing.candidate_loop instead"
    )


def test_god_facade_is_thin_delegate_to_candidate_loop() -> None:
    """``_handle_auto_agent_alias_route`` stays on the god-module but delegates."""
    god_source = _read(GOD_PATH)
    assert (
        "_handle_auto_agent_alias_route = partial(" in god_source
    ), "the legacy loop entrypoint name must be preserved (39 test files depend on it)"
    assert (
        "_aawm_anthropic_auto_agent_route.handle_auto_agent_alias_route"
        in god_source
    )
    assert "_aawm_alias_candidate_loop.handle_alias_route" in god_source, (
        "_handle_auto_agent_alias_route must delegate through the route runtime "
        "to candidate_loop.handle_alias_route"
    )


def test_alias_route_services_defined_in_interfaces_not_god() -> None:
    """``AliasRouteServices`` is owned by ``interfaces.py``, not the god-module."""
    assert INTERFACES_PATH.is_file(), INTERFACES_PATH
    iface_tree = _parse(INTERFACES_PATH)
    iface_names = {
        node.name
        for node in iface_tree.body  # type: ignore[union-attr]
        if isinstance(node, ast.ClassDef)
    }
    assert "AliasRouteServices" in iface_names, "interfaces.py must define AliasRouteServices"
    god_tree = _parse(GOD_PATH)
    god_classes = {
        node.name
        for node in god_tree.body  # type: ignore[union-attr]
        if isinstance(node, ast.ClassDef)
    }
    assert (
        "AliasRouteServices" not in god_classes
    ), "god-module must not redefine AliasRouteServices; it imports it from interfaces"


@pytest.mark.asyncio
async def test_candidate_loop_resolves_generic_status_helper_from_live_host() -> None:
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/responses",
            "headers": [],
            "query_string": b"",
            "server": ("testserver", 80),
            "client": ("testclient", 123),
            "scheme": "http",
        }
    )
    services = SimpleNamespace(
        select_candidate_fn=None,
        perform_candidate_request_fn=None,
        resolve_cooldown_publication_fn=None,
        publish_cooldown_memory_fn=None,
        persist_cooldown_fn=None,
        set_session_affinity_fn=lambda *args, **kwargs: None,
        add_alias_metadata_fn=lambda body, **kwargs: body,
        raise_redispatch_fn=None,
    )

    with pytest.raises(lpe.HTTPException) as exc_info:
        await candidate_loop.handle_alias_route(
            services,
            alias_family="codex",
            alias_model="aawm-test",
            request=request,
            prepared_request_body={},
            max_candidate_attempts=0,
            get_active_cooldown_state_fn=None,
            attempts_metadata_key="attempts",
            skipped_candidates_metadata_key="skipped",
            no_candidate_detail="no candidates",
            log_label="test",
        )

    assert exc_info.value.status_code == 429
    assert (
        lpe._extract_adapter_exception_status_code
        is package.error_signals._extract_adapter_exception_status_code
    )


@pytest.mark.asyncio
async def test_candidate_loop_records_in_flight_pinned_cooldown_without_no_candidate_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = SimpleNamespace(state=SimpleNamespace())
    body = {"model": "basic", "input": "hello", "stream": False}
    detail = {
        "error": {
            "type": "invalid_request_error",
            "code": "aawm_codex_auto_agent_in_flight_provider_cooling_down",
            "message": "pinned session target is cooling down",
        },
        "candidate": {
            "provider": "openai",
            "model": "gpt-5.5-codex",
            "route_family": "codex_responses",
            "lane_key": "codex-oauth:pinned",
            "cooldown_key": "openai:pinned",
        },
        "redispatch_required": True,
    }
    original_exc = HTTPException(
        status_code=429,
        detail=detail,
        headers={"Retry-After": "9"},
    )
    emitted: list[dict[str, Any]] = []
    persisted: list[list[dict[str, Any]]] = []

    async def _select(**_kwargs: Any) -> dict[str, Any]:
        raise original_exc

    async def _perform(**_kwargs: Any) -> object:
        raise AssertionError("pinned cooldown must stop before provider I/O")

    async def _noop_async(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(
        candidate_loop,
        "_session_affinity_mod",
        lambda: SimpleNamespace(
            DEFAULT_COMPETING_RESERVATION_RETRY_ATTEMPTS=0,
            is_replay_safe_session_owner_redispatch_body=lambda _body: False,
            set_competing_reservation_log_deferred=lambda *_a, **_k: None,
            competing_reservation_retry_attempts=lambda *_a, **_k: 0,
        ),
    )
    monkeypatch.setattr(
        lpe,
        "_emit_auto_agent_alias_route_event",
        lambda event, **_kwargs: emitted.append(event),
    )
    monkeypatch.setattr(
        lpe,
        "_persist_auto_agent_alias_audit_only_events_best_effort",
        lambda events, *, request_body=None: persisted.append(events),
    )
    monkeypatch.setattr(
        lpe,
        "_emit_auto_agent_alias_no_candidate_event",
        lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("pinned cooldown is not all-candidates exhaustion")
        ),
    )

    services = SimpleNamespace(
        select_candidate_fn=_select,
        perform_candidate_request_fn=_perform,
        resolve_cooldown_publication_fn=None,
        publish_cooldown_memory_fn=None,
        persist_cooldown_fn=None,
        set_session_affinity_fn=_noop_async,
        add_alias_metadata_fn=lambda request_body, **_kwargs: request_body,
        raise_redispatch_fn=None,
    )

    with pytest.raises(HTTPException) as caught:
        await candidate_loop.handle_alias_route(
            services,
            alias_family="codex_auto_agent",
            alias_model="basic",
            request=request,
            prepared_request_body=body,
            max_candidate_attempts=1,
            get_active_cooldown_state_fn=None,
            attempts_metadata_key="codex_auto_agent_attempts",
            skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
            no_candidate_detail="no candidates",
            log_label="Codex",
        )

    assert caught.value is original_exc
    assert caught.value.detail is detail
    assert caught.value.headers == {"Retry-After": "9"}
    assert len(emitted) == 1
    event = emitted[0]
    assert event["event_type"] == "in_flight_pinned_session_cooldown"
    assert event["candidate_status"] == "pinned_session_cooldown"
    assert event["failure_phase"] == "session_affinity_cooldown"
    assert (
        event["error_code"]
        == "aawm_codex_auto_agent_in_flight_provider_cooling_down"
    )
    assert event["error_type"] == "invalid_request_error"
    assert event["error_status_code"] == 429
    assert event["attempted_provider_call"] is False
    assert event["redispatch_required"] is True
    assert event["fallback_result"] != "no_candidate_available"
    assert len(persisted) == 1
    assert persisted[0][-1] == event


@pytest.mark.asyncio
async def test_candidate_loop_typed_redispatch_429_emits_terminal_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/openai_passthrough/v1/responses",
            "headers": [(b"user-agent", b"codex-cli/1.0")],
            "query_string": b"",
            "server": ("testserver", 80),
            "client": ("testclient", 123),
            "scheme": "http",
        }
    )
    body = {"model": "basic", "input": "hello", "stream": False}
    detail = {
        "error": {
            "type": "invalid_request_error",
            "code": "aawm_codex_auto_agent_redispatch_required",
            "message": "redispatch required",
        },
        "redispatch_required": True,
    }
    original_exc = HTTPException(
        status_code=429,
        detail=detail,
        headers={"Retry-After": "3"},
    )
    pinned_events: list[dict[str, Any]] = []
    no_candidate_events: list[dict[str, Any]] = []

    async def _select(**_kwargs: Any) -> dict[str, Any]:
        raise original_exc

    async def _perform(**_kwargs: Any) -> object:
        raise AssertionError("redispatch-required selection must stop before provider I/O")

    monkeypatch.setattr(
        candidate_loop,
        "_session_affinity_mod",
        lambda: SimpleNamespace(
            DEFAULT_COMPETING_RESERVATION_RETRY_ATTEMPTS=0,
            is_replay_safe_session_owner_redispatch_body=lambda _body: False,
            set_competing_reservation_log_deferred=lambda *_a, **_k: None,
            competing_reservation_retry_attempts=lambda *_a, **_k: 0,
        ),
    )
    monkeypatch.setattr(
        lpe,
        "_emit_auto_agent_alias_pre_attempt_terminal_event",
        lambda **kwargs: pinned_events.append(kwargs),
    )
    monkeypatch.setattr(
        lpe,
        "_emit_auto_agent_alias_no_candidate_event",
        lambda **kwargs: no_candidate_events.append(kwargs),
    )

    services = SimpleNamespace(
        select_candidate_fn=_select,
        perform_candidate_request_fn=_perform,
        resolve_cooldown_publication_fn=None,
        publish_cooldown_memory_fn=None,
        persist_cooldown_fn=None,
        set_session_affinity_fn=None,
        add_alias_metadata_fn=None,
        raise_redispatch_fn=None,
    )

    with pytest.raises(HTTPException) as caught:
        await candidate_loop.handle_alias_route(
            services,
            alias_family="codex_auto_agent",
            alias_model="basic",
            request=request,
            prepared_request_body=body,
            max_candidate_attempts=1,
            get_active_cooldown_state_fn=None,
            attempts_metadata_key="codex_auto_agent_attempts",
            skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
            no_candidate_detail="no candidates",
            log_label="Codex",
        )

    assert caught.value is original_exc
    assert caught.value.detail is detail
    assert caught.value.headers == {"Retry-After": "3"}
    assert len(pinned_events) == 1
    assert pinned_events[0]["event_type"] == "redispatch_required"
    assert pinned_events[0]["candidate_status"] == "redispatch_required"
    assert pinned_events[0]["redispatch_required"] is True
    assert pinned_events[0]["attempts"] == []
    assert no_candidate_events == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "selection_boundary",
    [False, True, "dehydrated"],
    ids=["after-provider-attempt", "selector-boundary", "selector-boundary-dehydrated"],
)
async def test_candidate_loop_provider_429_exhaustion_redispatches_without_killing_session(  # noqa: PLR0915
    selection_boundary: bool | str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # noqa: PLR0915
    """Provider-returned transient 429s must use redispatch telemetry."""

    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/openai_passthrough/v1/responses",
            "headers": [(b"user-agent", b"codex-cli/1.0")],
            "query_string": b"",
            "server": ("testserver", 80),
            "client": ("testclient", 123),
            "scheme": "http",
        }
    )
    body = {"model": "basic", "input": "hello", "stream": False}
    candidate = {
        "provider": "alibaba_token_plan",
        "model": "alibaba_token_plan/qwen3.8-flash",
        "route_family": "codex_alibaba_token_plan_chat_completions_adapter",
    }
    selection = {
        "candidate": candidate,
        "cooldown_key": "alibaba_token_plan:qwen3.8-flash",
        "lane_key": "alibaba_token_plan",
        "selection_reason": "first_choice",
        "skipped": [],
    }
    provider_error = HTTPException(
        status_code=429,
        detail={
            "error": {
                "type": "throttling_error",
                "code": "rate_limited",
                "message": "token-plan quota exhausted",
            }
        },
    )
    provider_error.error_class = "rate_limited"
    terminal_events: list[dict[str, Any]] = []
    no_candidate_events: list[dict[str, Any]] = []
    redispatch_calls: list[dict[str, Any]] = []
    provider_calls: list[dict[str, Any]] = []
    selection_calls = 0

    async def _select(**_kwargs: Any) -> dict[str, Any]:
        nonlocal selection_calls
        selection_calls += 1
        if selection_boundary is True or (
            selection_boundary == "dehydrated" and selection_calls > 1
        ):
            cooling_candidate = {
                **candidate,
                "lane_key": "alibaba_token_plan",
                "cooldown_seconds": 60.0,
                "cooldown_scope": "candidate",
                "attempted_provider_call": True,
                "provider_returned": True,
            }
            if selection_boundary != "dehydrated":
                cooling_candidate.update(
                    {
                        "error_class": "rate_limited",
                        "error_status_code": 429,
                        "error_type": "throttling_error",
                        "error_code": "rate_limited",
                    }
                )
            raise HTTPException(
                status_code=429,
                detail={
                    "error": {
                        "code": (
                            "aawm_codex_auto_agent_all_candidates_cooling_down"
                        ),
                        "type": "rate_limit_error",
                    },
                    "candidates": [cooling_candidate],
                },
            )
        return selection

    async def _perform(**kwargs: Any) -> object:
        provider_calls.append(kwargs)
        raise provider_error

    async def _noop_async(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def _no_active_cooldown(_key: str) -> tuple[float, str]:
        return 0.0, "memory"

    async def _owner_guard(**_kwargs: Any) -> object:
        return SimpleNamespace(
            decision=SimpleNamespace(value="no_session"),
            reservation_token=None,
            held_reservation=False,
            provenance=None,
        )

    class _Admission:
        async def admit_selected_candidate(self, **_kwargs: Any) -> object:
            return SimpleNamespace(allowed=True, lease=None)

        async def release_provider_lane_admission(self, _lease: object) -> None:
            return None

    monkeypatch.setattr(candidate_loop, "alias_routing_state", AliasRoutingStateManager())
    monkeypatch.setattr(
        candidate_loop,
        "_session_affinity_mod",
        lambda: SimpleNamespace(
            DEFAULT_COMPETING_RESERVATION_RETRY_ATTEMPTS=0,
            is_replay_safe_session_owner_redispatch_body=lambda _body: True,
            set_competing_reservation_log_deferred=lambda *_a, **_k: None,
            competing_reservation_retry_attempts=lambda *_a, **_k: 0,
            resolve_canonical_session_identity=lambda *_a, **_k: None,
            get_request_codex_auto_review_parent_session_identity=lambda _request: None,
            get_request_session_owner_lease=lambda _request: None,
            ensure_session_owner_guard_for_request=_owner_guard,
            finalize_session_owner_lease_on_success=_noop_async,
            finalize_session_owner_lease_on_failure=_noop_async,
            build_session_owner_attributes=lambda **_kwargs: {},
        ),
    )
    monkeypatch.setattr(candidate_loop, "_admission_mod", lambda: _Admission())
    monkeypatch.setattr(
        lpe,
        "_record_auto_agent_alias_attempt_started",
        lambda **kwargs: kwargs["prepared_request_body"],
    )
    monkeypatch.setattr(
        lpe,
        "_record_auto_agent_alias_attempt_failure",
        lambda **_kwargs: None,
    )
    monkeypatch.setattr(
        lpe,
        "_emit_auto_agent_alias_pre_attempt_terminal_event",
        lambda **kwargs: terminal_events.append(kwargs),
    )
    monkeypatch.setattr(
        lpe,
        "_emit_auto_agent_alias_no_candidate_event",
        lambda **kwargs: no_candidate_events.append(kwargs),
    )
    monkeypatch.setattr(lpe, "_record_codex_failure_evidence", lambda **_kwargs: None)
    monkeypatch.setattr(
        lpe,
        "_classify_codex_auto_agent_retryable_exhaustion",
        lambda _exc, **_kwargs: "rate_limited",
    )
    monkeypatch.setattr(
        lpe,
        "_plan_codex_oauth_account_failover",
        lambda *_args, **_kwargs: False,
    )

    def _raise_redispatch(**kwargs: Any) -> None:
        redispatch_calls.append(kwargs)
        raise HTTPException(
            status_code=429,
            detail={
                "error": {
                    "code": "aawm_codex_auto_agent_redispatch_required",
                    "type": "rate_limit_error",
                },
                "redispatch_required": True,
            },
            headers={"Retry-After": "1"},
        )

    services = SimpleNamespace(
        select_candidate_fn=_select,
        perform_candidate_request_fn=_perform,
        resolve_cooldown_publication_fn=lambda **_kwargs: candidate_loop.CooldownPublicationPlan(),
        publish_cooldown_memory_fn=_noop_async,
        persist_cooldown_fn=_noop_async,
        set_session_affinity_fn=_noop_async,
        add_alias_metadata_fn=lambda request_body, **_kwargs: request_body,
        raise_redispatch_fn=_raise_redispatch,
    )

    with pytest.raises(HTTPException) as caught:
        await candidate_loop.handle_alias_route(
            services,
            alias_family="codex_auto_agent",
            alias_model="basic",
            request=request,
            prepared_request_body=body,
            max_candidate_attempts=1,
            get_active_cooldown_state_fn=_no_active_cooldown,
            attempts_metadata_key="codex_auto_agent_attempts",
            skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
            no_candidate_detail="no candidates",
            log_label="Codex",
        )

    assert caught.value.status_code == 429
    assert caught.value.detail["redispatch_required"] is True
    assert len(redispatch_calls) == 1
    assert redispatch_calls[0]["error_class"] == "rate_limited"
    assert terminal_events and terminal_events[0]["redispatch_required"] is True
    assert terminal_events[0]["event_type"] == "redispatch_required"
    assert no_candidate_events == []
    if selection_boundary is True:
        assert provider_calls == []
        assert redispatch_calls[0]["attempts"] == []
        assert terminal_events[0]["attempts"] == []
    elif selection_boundary == "dehydrated":
        assert provider_calls


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [500, 408])
async def test_candidate_loop_unclassified_failure_retains_bounded_wait_origin(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    status_code: int,
) -> None:
    from litellm.integrations.aawm_session_history import writer
    from litellm.integrations import aawm_agent_identity
    from litellm.integrations.aawm_session_history.waits import (
        SessionHistoryWaitMiddleware,
    )
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        config_startup,
    )

    checkpoints: list[dict[str, Any]] = []
    monkeypatch.setattr(writer, "_build_session_history_dsn", lambda: "test-dsn")
    monkeypatch.setattr(writer, "_enqueue_session_history_record", checkpoints.append)
    monkeypatch.setattr(
        aawm_agent_identity, "_enqueue_session_history_record", checkpoints.append
    )
    monkeypatch.setattr(candidate_loop, "alias_routing_state", AliasRoutingStateManager())

    candidate = {
        "provider": "openai",
        "model": "gpt-5.4-codex",
        "route_family": "codex_responses",
    }

    def _fail_preflight() -> None:
        try:
            config_startup.compile_directory(tmp_path / "missing")
        except config_startup.ConfigDirectoryError as error:
            failure = RuntimeError("omitted from checkpoint")
            failure.attempted_provider_call = False
            if status_code != 500:
                failure.status_code = status_code
            raise failure from error

    async def _app(_scope, _receive, send) -> None:
        async def _noop_async(*_args: Any, **_kwargs: Any) -> None:
            return None

        async def _owner_guard(**_kwargs: Any) -> object:
            return SimpleNamespace(
                decision=SimpleNamespace(value="no_session"),
                reservation_token=None,
                held_reservation=False,
                provenance=None,
            )

        class _Admission:
            async def admit_selected_candidate(self, **_kwargs: Any) -> object:
                return SimpleNamespace(allowed=True, lease=None)

            async def release_provider_lane_admission(self, _lease: object) -> None:
                return None

        monkeypatch.setattr(
            candidate_loop,
            "_session_affinity_mod",
            lambda: SimpleNamespace(
                DEFAULT_COMPETING_RESERVATION_RETRY_ATTEMPTS=0,
                is_replay_safe_session_owner_redispatch_body=lambda _body: True,
                set_competing_reservation_log_deferred=lambda *_a, **_k: None,
                competing_reservation_retry_attempts=lambda *_a, **_k: 0,
                resolve_canonical_session_identity=lambda *_a, **_k: None,
                get_request_codex_auto_review_parent_session_identity=lambda _request: None,
                get_request_session_owner_lease=lambda _request: None,
                ensure_session_owner_guard_for_request=_owner_guard,
                finalize_session_owner_lease_on_success=_noop_async,
                finalize_session_owner_lease_on_failure=_noop_async,
                build_session_owner_attributes=lambda **_kwargs: {},
            ),
        )
        monkeypatch.setattr(candidate_loop, "_admission_mod", lambda: _Admission())
        monkeypatch.setattr(
            lpe,
            "_classify_codex_auto_agent_retryable_exhaustion",
            lambda _exc, **_kwargs: None,
        )
        monkeypatch.setattr(lpe, "_record_codex_failure_evidence", lambda **_kwargs: None)
        monkeypatch.setattr(
            lpe,
            "_record_auto_agent_alias_attempt_started",
            lambda **kwargs: kwargs["prepared_request_body"],
        )
        monkeypatch.setattr(
            lpe, "_record_auto_agent_alias_attempt_failure", lambda **_kwargs: None
        )
        monkeypatch.setattr(
            lpe, "_emit_auto_agent_alias_no_candidate_event", lambda **_kwargs: None
        )
        monkeypatch.setattr(
            lpe, "_plan_codex_oauth_account_failover", lambda *_args, **_kwargs: False
        )

        async def _perform(**_kwargs: Any) -> object:
            _fail_preflight()
            raise AssertionError("unreachable")

        services = SimpleNamespace(
            select_candidate_fn=AsyncMock(
                return_value={
                    "candidate": candidate,
                    "cooldown_key": "openai:gpt-5.4-codex",
                    "lane_key": "codex-oauth:test",
                    "selection_reason": "first_available",
                    "skipped": [],
                }
            ),
            perform_candidate_request_fn=_perform,
            resolve_cooldown_publication_fn=lambda **_kwargs: (
                candidate_loop.CooldownPublicationPlan()
            ),
            publish_cooldown_memory_fn=lambda **_kwargs: None,
            persist_cooldown_fn=_noop_async,
            set_session_affinity_fn=_noop_async,
            add_alias_metadata_fn=lambda body, **_kwargs: body,
            raise_redispatch_fn=None,
        )
        request = Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/openai_passthrough/v1/responses",
                "headers": [],
            },
            receive=_receive,
        )
        with pytest.raises(ProxyException) as caught:
            await candidate_loop.handle_alias_route(
                services,
                alias_family="codex_auto_agent",
                alias_model="work",
                request=request,
                prepared_request_body={"model": "work", "input": "bounded probe"},
                max_candidate_attempts=1,
                get_active_cooldown_state_fn=AsyncMock(return_value=(0.0, "memory")),
                attempts_metadata_key="attempts",
                skipped_candidates_metadata_key="skipped",
                no_candidate_detail="no candidates",
                log_label="Codex",
            )
        assert int(caught.value.code) == status_code
        await Response(status_code=status_code)(_scope, _receive, send)

    async def _receive() -> dict[str, Any]:
        return {"type": "http.request", "body": b"{}"}

    await SessionHistoryWaitMiddleware(_app)(
        {
            "type": "http",
            "method": "POST",
            "path": "/openai_passthrough/v1/responses",
            "headers": [(b"x-litellm-call-id", b"unclassified-origin")],
        },
        _receive,
        AsyncMock(),
    )

    failure = checkpoints[-1]["metadata"]["wait_accounting"]["terminal_alias_failure"]
    assert failure["exception_type"] == "ConfigDirectoryError"
    assert failure["module"] == config_startup.__name__
    assert failure["function"]
    assert failure["line"] > 0
    assert failure["selected_provider"] == "openai"
    assert failure["selected_model"] == "gpt-5.4-codex"
    assert failure["attempted_provider_call"] is False
    assert "omitted from checkpoint" not in str(failure)
    assert set(failure) == {
        "exception_type",
        "module",
        "function",
        "line",
        "selected_provider",
        "selected_model",
        "attempted_provider_call",
    }


def test_codex_alias_terminal_throttle_preserves_only_proven_upstream_retry_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from email.utils import formatdate

    import httpx

    from litellm.proxy.pass_through_endpoints import pass_through_endpoints as pte
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        attempt_records,
        selection,
    )

    candidate = {
        "provider": "openai",
        "model": "gpt-5.6-sol",
        "route_family": "codex_responses",
    }
    upstream_response = httpx.Response(
        429,
        request=httpx.Request("POST", "https://api.openai.com/v1/responses"),
        headers={
            "Retry-After": "17",
            "X-Provider-Secret": "synthetic-secret",
        },
        json={
            "error": {
                "type": "rate_limit_error",
                "code": "rate_limit_exceeded",
                "message": "Synthetic request throttle.",
            }
        },
    )
    upstream_error = ProxyException(
        message="upstream returned HTTP 429",
        type="rate_limit_error",
        param=None,
        code=429,
    )
    upstream_error.status_code = 429
    upstream_error.detail = upstream_response.content
    upstream_error.response = upstream_response
    upstream_error.upstream_headers = dict(upstream_response.headers)
    upstream_error.attempted_provider_call = True
    upstream_error._aawm_provider_returned = True

    provider_status_error = httpx.HTTPStatusError(
        "upstream HTTP 429",
        request=upstream_response.request,
        response=upstream_response,
    )
    upstream_error.__cause__ = provider_status_error
    attempt: dict[str, Any] = selection._codex_auto_agent_candidate_public_shape(
        candidate
    )
    attempt["attempted_provider_call"] = True
    attempt_records._update_codex_auto_agent_retryable_attempt_record(
        attempt_record=attempt,
        exc=upstream_error,
        error_class="rate_limited",
        cooldown_seconds=0.0,
        cooldown_scope="none",
        alias_model="basic",
        candidate=candidate,
        attempted_provider_call=True,
        provider_returned=True,
    )

    assert attempt["attempted_provider_call"] is True
    assert attempt["provider_status_code"] == 429
    assert attempt["failure_origin"] == "upstream"
    assert attempt["provider_failure_class"] == "rate_limit"
    assert attempt["failure_source"] == "provider_response"
    assert attempt["error_type"] == "rate_limit_error"
    assert attempt["error_code"] == "rate_limit_exceeded"

    stale_selected_candidate = {
        "provider": "anthropic",
        "model": "claude-sonnet-4-5",
        "route_family": "anthropic_messages",
    }
    assert candidate_loop._codex_auto_agent_terminal_retry_after_headers(
        alias_family="codex_auto_agent",
        selected_candidate=stale_selected_candidate,
        last_attempt=attempt,
        exc=upstream_error,
    ) == {"Retry-After": "17"}

    mismatched_attempt = {
        **attempt,
        "provider": "anthropic",
        "route_family": "anthropic_messages",
    }
    assert candidate_loop._codex_auto_agent_terminal_retry_after_headers(
        alias_family="codex_auto_agent",
        selected_candidate=candidate,
        last_attempt=mismatched_attempt,
        exc=upstream_error,
    ) is None

    fixed_now = 1_900_000_000.0
    monkeypatch.setattr(pte.time, "time", lambda: fixed_now)
    upstream_error.upstream_headers = {
        "Retry-After": formatdate(fixed_now + 120, usegmt=True),
        "X-Provider-Secret": "synthetic-secret",
    }
    assert candidate_loop._codex_auto_agent_terminal_retry_after_headers(
        alias_family="codex_auto_agent",
        selected_candidate=stale_selected_candidate,
        last_attempt=attempt,
        exc=upstream_error,
    ) == {"Retry-After": "120"}

    upstream_error.upstream_headers["Retry-After"] = formatdate(
        fixed_now - 120,
        usegmt=True,
    )
    assert candidate_loop._codex_auto_agent_terminal_retry_after_headers(
        alias_family="codex_auto_agent",
        selected_candidate=stale_selected_candidate,
        last_attempt=attempt,
        exc=upstream_error,
    ) is None


@pytest.mark.asyncio
async def test_candidate_loop_records_non_failover_admission_denial_before_raise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/openai_passthrough/v1/responses",
            "headers": [(b"user-agent", b"codex-cli/1.0")],
            "query_string": b"",
            "server": ("testserver", 80),
            "client": ("testclient", 123),
            "scheme": "http",
        }
    )
    body = {"model": "basic", "input": "hello", "stream": False}
    candidate = {
        "provider": "openai",
        "model": "gpt-5.5-codex",
        "route_family": "codex_responses",
        "codex_oauth_account_hash": "account-hash",
        "codex_oauth_lane_key": "codex-oauth:account",
    }
    selection = {
        "candidate": candidate,
        "cooldown_key": "openai:account",
        "lane_key": "codex-oauth:account",
        "selection_reason": "first_choice",
    }
    admission_decision = SimpleNamespace(
        allowed=False,
        reason="capacity_unavailable",
        detail_code="aawm_provider_lane_capacity_unavailable",
        lane_fingerprint="lane-fingerprint",
        provider="openai",
        account_hash="account-hash",
        limit_scope="concurrency",
        exhaustion_kind=None,
    )
    detail = {
        "error": {
            "type": "rate_limit_error",
            "code": "aawm_provider_lane_capacity_unavailable",
            "message": "lane capacity unavailable",
        }
    }
    original_exc = HTTPException(
        status_code=429,
        detail=detail,
        headers={"Retry-After": "4"},
    )
    emitted: list[dict[str, Any]] = []
    persisted: list[list[dict[str, Any]]] = []
    provider_calls: list[dict[str, Any]] = []

    async def _select(**_kwargs: Any) -> dict[str, Any]:
        return selection

    async def _perform(**kwargs: Any) -> object:
        provider_calls.append(kwargs)
        raise AssertionError("admission denial must stop before provider I/O")

    async def _noop_async(*_args: Any, **_kwargs: Any) -> None:
        return None

    class _Admission:
        async def admit_selected_candidate(self, **_kwargs: Any) -> object:
            return admission_decision

        def admission_deny_error_class(self, _decision: object) -> str:
            return "capacity_exhausted"

        def raise_provider_lane_admission_rejected(self, *_args: Any, **_kwargs: Any) -> None:
            raise original_exc

    monkeypatch.setattr(
        candidate_loop,
        "_session_affinity_mod",
        lambda: SimpleNamespace(
            DEFAULT_COMPETING_RESERVATION_RETRY_ATTEMPTS=0,
            is_replay_safe_session_owner_redispatch_body=lambda _body: False,
            set_competing_reservation_log_deferred=lambda *_a, **_k: None,
            competing_reservation_retry_attempts=lambda *_a, **_k: 0,
        ),
    )
    monkeypatch.setattr(candidate_loop, "_admission_mod", lambda: _Admission())
    monkeypatch.setattr(
        lpe,
        "_plan_codex_oauth_account_failover",
        lambda *_args, **_kwargs: False,
    )
    monkeypatch.setattr(
        lpe,
        "_emit_auto_agent_alias_route_event",
        lambda event, **_kwargs: emitted.append(event),
    )
    monkeypatch.setattr(
        lpe,
        "_persist_auto_agent_alias_audit_only_events_best_effort",
        lambda events, *, request_body=None: persisted.append(events),
    )

    services = SimpleNamespace(
        select_candidate_fn=_select,
        perform_candidate_request_fn=_perform,
        resolve_cooldown_publication_fn=None,
        publish_cooldown_memory_fn=None,
        persist_cooldown_fn=None,
        set_session_affinity_fn=_noop_async,
        add_alias_metadata_fn=lambda request_body, **_kwargs: request_body,
        raise_redispatch_fn=None,
    )

    with pytest.raises(HTTPException) as caught:
        await candidate_loop.handle_alias_route(
            services,
            alias_family="codex_auto_agent",
            alias_model="basic",
            request=request,
            prepared_request_body=body,
            max_candidate_attempts=1,
            get_active_cooldown_state_fn=None,
            attempts_metadata_key="codex_auto_agent_attempts",
            skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
            no_candidate_detail="no candidates",
            log_label="Codex",
        )

    assert caught.value is original_exc
    assert caught.value.detail is detail
    assert caught.value.headers == {"Retry-After": "4"}
    assert provider_calls == []
    assert len(emitted) == 1
    event = emitted[0]
    assert event["event_type"] == "provider_lane_admission_rejected"
    assert event["candidate_status"] == "admission_denied"
    assert event["failure_phase"] == "provider_lane_admission"
    assert event["error_code"] == "aawm_provider_lane_capacity_unavailable"
    assert event["failure_class"] == "capacity_exhausted"
    assert event["error_status_code"] == 429
    assert event["attempted_provider_call"] is False
    assert event["admission_reason"] == "capacity_unavailable"
    assert event["admission_detail_code"] == "aawm_provider_lane_capacity_unavailable"
    assert event["admission_lane_fingerprint"] == "lane-fingerprint"
    assert len(persisted) == 1
    assert persisted[0][-1] == event


@pytest.mark.asyncio
async def test_candidate_loop_shared_account_hash_admission_denial_does_not_continue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/openai_passthrough/v1/responses",
            "headers": [(b"user-agent", b"codex-cli/1.0")],
            "query_string": b"",
            "server": ("testserver", 80),
            "client": ("testclient", 123),
            "scheme": "http",
        }
    )
    body = {"model": "basic", "input": "hello", "stream": False}
    candidate = {
        "provider": "openai",
        "model": "gpt-5.5-codex",
        "route_family": "codex_responses",
        "codex_oauth_account_hash": "shared-hash",
        "codex_oauth_lane_key": "codex-oauth:account",
    }
    selection = {
        "candidate": candidate,
        "cooldown_key": "openai:account",
        "lane_key": "codex-oauth:account",
        "selection_reason": "first_choice",
    }
    remaining = {
        "provider": "openai",
        "model": "gpt-5.4",
        "route_family": "codex_responses",
        "codex_oauth_account_hash": "shared-hash",
        "codex_oauth_lane_key": "codex-oauth:other",
        "cooldown_identity_tag": "alias:basic:openai:gpt-5.4:codex_responses",
    }
    cursor_leftover = {
        "provider": "cursor_agent",
        "model": "cursor_agent/cursor-grok-4.6-high",
        "route_family": "codex_cursor_agent_aiserver_adapter",
        "cooldown_identity_tag": "alias:basic:cursor_agent:cursor_agent/cursor-grok-4.6-high:codex_cursor_agent_aiserver_adapter",
    }
    request.state.aawm_alias_selection_context = {
        ("codex", "basic"): SimpleNamespace(
            candidates=(cursor_leftover, candidate, remaining)
        ),
    }
    admission_decision = SimpleNamespace(
        allowed=False,
        reason="capacity_unavailable",
        detail_code="aawm_provider_lane_capacity_unavailable",
        lane_fingerprint="lane-fingerprint",
        provider="openai",
        account_hash="shared-hash",
        limit_scope="concurrency",
        exhaustion_kind=None,
    )
    original_exc = HTTPException(status_code=429, detail="denied")
    selections = {"count": 0}
    provider_calls: list[dict[str, Any]] = []

    async def _select(**_kwargs: Any) -> dict[str, Any]:
        selections["count"] += 1
        return selection

    async def _perform(**kwargs: Any) -> object:
        provider_calls.append(kwargs)
        raise AssertionError("shared-hash denial must not reach provider I/O")

    async def _noop_async(*_args: Any, **_kwargs: Any) -> None:
        return None

    class _Admission:
        async def admit_selected_candidate(self, **_kwargs: Any) -> object:
            return admission_decision

        def admission_deny_error_class(self, _decision: object) -> str:
            return "capacity_exhausted"

        def raise_provider_lane_admission_rejected(self, *_args: Any, **_kwargs: Any) -> None:
            raise original_exc

    monkeypatch.setattr(
        candidate_loop,
        "_session_affinity_mod",
        lambda: SimpleNamespace(
            DEFAULT_COMPETING_RESERVATION_RETRY_ATTEMPTS=0,
            is_replay_safe_session_owner_redispatch_body=lambda _body: False,
            set_competing_reservation_log_deferred=lambda *_a, **_k: None,
            competing_reservation_retry_attempts=lambda *_a, **_k: 0,
        ),
    )
    monkeypatch.setattr(candidate_loop, "_admission_mod", lambda: _Admission())
    monkeypatch.setattr(
        lpe,
        "_plan_codex_oauth_account_failover",
        lambda *_args, **_kwargs: True,
    )
    monkeypatch.setattr(lpe, "_emit_auto_agent_alias_route_event", lambda *_a, **_k: None)
    monkeypatch.setattr(
        lpe,
        "_persist_auto_agent_alias_audit_only_events_best_effort",
        lambda *_a, **_k: None,
    )

    with pytest.raises(HTTPException) as vis:
        await candidate_loop.handle_alias_route(
            SimpleNamespace(
                select_candidate_fn=_select,
                perform_candidate_request_fn=_perform,
                resolve_cooldown_publication_fn=None,
                publish_cooldown_memory_fn=None,
                persist_cooldown_fn=None,
                set_session_affinity_fn=_noop_async,
                add_alias_metadata_fn=lambda request_body, **_kwargs: request_body,
                raise_redispatch_fn=None,
            ),
            alias_family="codex_auto_agent",
            alias_model="basic",
            request=request,
            prepared_request_body=body,
            max_candidate_attempts=3,
            get_active_cooldown_state_fn=None,
            attempts_metadata_key="codex_auto_agent_attempts",
            skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
            no_candidate_detail="no candidates",
            log_label="Codex",
        )

    assert vis.value is original_exc
    assert selections["count"] == 1
    assert provider_calls == []


@pytest.mark.asyncio
async def test_candidate_loop_native_xai_admission_denial_continues_to_managed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/openai_passthrough/v1/responses",
            "headers": [(b"user-agent", b"codex-cli/1.0")],
            "query_string": b"",
            "server": ("testserver", 80),
            "client": ("testclient", 123),
            "scheme": "http",
        }
    )
    body = {"model": "basic", "input": "hello", "stream": False}
    native = {
        "provider": "xai",
        "model": "grok-4",
        "route_family": "codex_grok_native_responses_adapter",
        "account_hash": "native-hash",
        "codex_oauth_lane_key": "grok-native",
    }
    managed = {
        "provider": "xai",
        "model": "grok-4",
        "route_family": "codex_xai_oauth_responses_adapter",
        "xai_oauth_account_hash": "managed-hash",
        "codex_oauth_lane_key": "xai-managed",
    }
    cursor_leftover = {
        "provider": "cursor_agent",
        "model": "cursor_agent/cursor-grok-4.6-high",
        "route_family": "codex_cursor_agent_aiserver_adapter",
        "cooldown_identity_tag": "alias:basic:cursor_agent:cursor_agent/cursor-grok-4.6-high:codex_cursor_agent_aiserver_adapter",
    }
    cooled_openai = {
        "provider": "openai",
        "model": "gpt-5.5-codex",
        "route_family": "codex_responses",
        "codex_oauth_account_hash": "native-hash",
        "codex_oauth_lane_key": "codex-oauth:account",
        "cooldown_identity_tag": "alias:basic:openai:gpt-5.5-codex:codex_responses",
    }
    native_selection = {
        "candidate": native,
        "cooldown_key": "xai:native",
        "lane_key": "grok-native",
        "selection_reason": "first_choice",
    }
    managed_selection = {
        "candidate": managed,
        "cooldown_key": "xai:managed",
        "lane_key": "xai-managed",
        "selection_reason": "independent_lane",
    }
    request.state.aawm_alias_selection_context = {
        ("codex", "basic"): SimpleNamespace(
            candidates=(cursor_leftover, native, cooled_openai, managed)
        ),
    }
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.lane_keys import (
        _codex_auto_agent_candidate_key,
    )
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.policy import (
        CODEX_AUTO_AGENT_CURSOR_AGENT_LANE_KEY,
    )

    family = candidate_loop.alias_routing_state.family("codex")
    family.cooldown_until_monotonic_by_key[
        _codex_auto_agent_candidate_key(
            cursor_leftover,
            CODEX_AUTO_AGENT_CURSOR_AGENT_LANE_KEY,
            cooldown_identity_tag=cursor_leftover["cooldown_identity_tag"],
        )
    ] = __import__("time").monotonic() + 30.0
    family.cooldown_until_monotonic_by_key[
        _codex_auto_agent_candidate_key(
            cooled_openai,
            cooled_openai["codex_oauth_lane_key"],
            cooldown_identity_tag=cooled_openai["cooldown_identity_tag"],
        )
    ] = __import__("time").monotonic() + 12.0
    native_denial = SimpleNamespace(
        allowed=False,
        reason="capacity_unavailable",
        detail_code="aawm_provider_lane_capacity_unavailable",
        lane_fingerprint="native-lane",
        provider="xai",
        account_hash="native-hash",
        limit_scope="concurrency",
        exhaustion_kind=None,
        lease=None,
    )
    managed_admit = SimpleNamespace(
        allowed=True,
        reason="reserved",
        detail_code="ok",
        lane_fingerprint="managed-lane",
        provider="xai",
        account_hash="managed-hash",
        limit_scope="concurrency",
        exhaustion_kind=None,
        lease=None,
    )
    selections: list[str] = []
    provider_calls: list[str] = []
    exclusion_calls: list[dict[str, Any]] = []

    async def _select(**_kwargs: Any) -> dict[str, Any]:
        if not selections:
            selections.append("native")
            return native_selection
        selections.append("managed")
        return managed_selection

    async def _perform(*, candidate: dict[str, Any], **_kwargs: Any) -> object:
        provider_calls.append(str(candidate.get("route_family")))
        from starlette.responses import Response
        return Response(content=b'{"ok":true}', media_type="application/json")

    async def _noop_async(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def _owner_guard(**_kwargs: Any) -> object:
        return SimpleNamespace(
            decision=SimpleNamespace(value="unowned_reserved"),
            reservation_token="t",
            held_reservation=True,
            provenance=None,
        )

    class _Admission:
        async def admit_selected_candidate(self, *, candidate, **_kwargs: Any) -> object:
            if candidate.get("account_hash") == "native-hash":
                return native_denial
            return managed_admit

        def admission_deny_error_class(self, _decision: object) -> str:
            return "capacity_exhausted"

        def raise_provider_lane_admission_rejected(self, *_args: Any, **_kwargs: Any) -> None:
            raise HTTPException(status_code=429, detail="native denied")

        async def release_provider_lane_admission(self, *_args: Any, **_kwargs: Any) -> None:
            return None

    monkeypatch.setattr(
        candidate_loop,
        "_session_affinity_mod",
        lambda: SimpleNamespace(
            DEFAULT_COMPETING_RESERVATION_RETRY_ATTEMPTS=0,
            is_replay_safe_session_owner_redispatch_body=lambda _body: False,
            set_competing_reservation_log_deferred=lambda *_a, **_k: None,
            competing_reservation_retry_attempts=lambda *_a, **_k: 0,
            classify_session_owner_replay_safety_body=lambda _body: SimpleNamespace(
                safe=False
            ),
            resolve_canonical_session_identity=lambda *_a, **_k: None,
            get_request_codex_auto_review_parent_session_identity=lambda *_a, **_k: None,
            build_session_owner_attributes=lambda **_k: {},
            ensure_session_owner_guard_for_request=_owner_guard,
            get_request_session_owner_lease=lambda *_a, **_k: None,
            SessionOwnerGuardDecision=SimpleNamespace(UNOWNED_RESERVED="unowned_reserved"),
            SessionOwnerMutationOutcome=SimpleNamespace(
                CONFLICT="conflict",
                ERROR="error",
                NOT_HELD="not_held",
                PROMOTED="promoted",
                ALREADY_OWNED="already_owned",
                RELEASED="released",
            ),
            request_has_effective_session_identity=lambda _request: False,
            validate_cursor_replay_matches_body=lambda *_a, **_k: False,
            finalize_session_owner_lease_on_success=_noop_async,
            finalize_session_owner_lease_on_failure=_noop_async,
            get_session_owner_continuity_receipt=lambda _request: None,
            record_session_owner_continuity_receipt=lambda *_a, **_k: None,
            bind_deferred_session_owner_lease_to_streaming_response=lambda *_a, **_k: False,
        ),
    )
    monkeypatch.setattr(candidate_loop, "_admission_mod", lambda: _Admission())
    monkeypatch.setattr(lpe, "_plan_codex_oauth_account_failover", lambda *_a, **_k: False)
    monkeypatch.setattr(lpe, "_emit_auto_agent_alias_route_event", lambda *_a, **_k: None)
    monkeypatch.setattr(
        lpe,
        "_persist_auto_agent_alias_audit_only_events_best_effort",
        lambda *_a, **_k: None,
    )
    monkeypatch.setattr(
        lpe,
        "_exclude_codex_auto_agent_request_local_candidate_without_cooldown",
        lambda request, **kwargs: exclusion_calls.append(
            {"request": request, **kwargs}
        ),
    )
    monkeypatch.setattr(lpe, "_record_auto_agent_alias_attempt_failure", lambda **_k: None)
    monkeypatch.setattr(
        lpe,
        "_record_auto_agent_alias_attempt_started",
        lambda **_k: _k["prepared_request_body"],
    )
    monkeypatch.setattr(
        lpe,
        "_record_auto_agent_alias_attempt_success",
        lambda **_k: None,
    )
    async def _no_cooldown(_key: str) -> tuple[float, str]:
        return 0.0, "local_fallback"

    def _noop_plan(**_kwargs: Any) -> object:
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing.interfaces import (
            CooldownPublicationPlan,
        )

        return CooldownPublicationPlan()

    response = await candidate_loop.handle_alias_route(
        SimpleNamespace(
            select_candidate_fn=_select,
            perform_candidate_request_fn=_perform,
            resolve_cooldown_publication_fn=_noop_plan,
            publish_cooldown_memory_fn=None,
            persist_cooldown_fn=None,
            set_session_affinity_fn=_noop_async,
            add_alias_metadata_fn=lambda request_body, **_kwargs: request_body,
            raise_redispatch_fn=None,
        ),
        alias_family="codex_auto_agent",
        alias_model="basic",
        request=request,
        prepared_request_body=body,
        max_candidate_attempts=3,
        get_active_cooldown_state_fn=_no_cooldown,
        attempts_metadata_key="codex_auto_agent_attempts",
        skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
        no_candidate_detail="no candidates",
        log_label="Codex",
    )
    assert selections == ["native", "managed"]
    assert provider_calls == ["codex_xai_oauth_responses_adapter"]
    assert response.body == b'{"ok":true}'
    assert len(exclusion_calls) == 1
    assert exclusion_calls[0]["candidate"] is native


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider_item_reference", "should_fallback"),
    [
        pytest.param(
            False,
            True,
            id="fresh-safe-fallback",
        ),
        pytest.param(
            True,
            False,
            id="unsafe-replay-stays-terminal",
        ),
    ],
)
async def test_candidate_loop_grok_native_stale_version_is_local_preflight(
    monkeypatch: pytest.MonkeyPatch,
    provider_item_reference: bool,
    should_fallback: bool,
) -> None:
    from litellm.secret_managers.grok_native_version_contract import (
        GrokNativeVersionError,
        GrokNativeVersionPreflightError,
    )

    request = Request(
        _starlette_request().scope,
        receive=AsyncMock(
            return_value={"type": "http.request", "body": b"", "more_body": False}
        ),
    )
    preflight_error = GrokNativeVersionError("version cache entry is stale")
    native_candidate = {
        "provider": "xai",
        "model": "xai/grok-4.7",
        "route_family": "codex_grok_native_responses_adapter",
    }
    fallback_candidate = {
        "provider": "openai",
        "model": "gpt-6.2-astra",
        "route_family": "codex_responses",
    }
    selections = [
        {
            "candidate": native_candidate,
            "lane_key": "grok-native",
            "cooldown_key": "xai:grok-4.7",
            "selection_reason": "first_available",
            "request_mode": "fresh",
            "has_account_bound_state": False,
            "in_flight_session": False,
        },
    ]
    if should_fallback:
        selections.append(
            {
                "candidate": fallback_candidate,
                "lane_key": "openai",
                "cooldown_key": "openai:gpt-6.2-astra",
                "selection_reason": "first_available",
                "request_mode": "fresh",
                "skipped": [],
            }
        )
    provider_attempts: list[str] = []
    metadata_attempts: list[list[dict[str, Any]]] = []
    preflight_wrappers: list[GrokNativeVersionPreflightError] = []

    async def _select(**_kwargs: Any) -> dict[str, Any]:
        if not selections:
            raise AssertionError("unexpected second candidate selection")
        return selections.pop(0)

    async def _perform_candidate(
        *,
        candidate: dict[str, Any],
        candidate_body: dict[str, Any],
    ) -> object:
        provider_attempts.append(str(candidate.get("provider")))
        if candidate.get("provider") == "xai":
            try:
                return await codex_candidate_calls._perform_codex_auto_agent_grok_native_responses_request(
                    endpoint="/v1/responses",
                    request=request,
                    user_api_key_dict=None,
                    request_body=candidate_body,
                )
            except GrokNativeVersionPreflightError as exc:
                preflight_wrappers.append(exc)
                raise
        return {"candidate": candidate["model"], "body": candidate_body}

    async def _no_active_cooldown(_key: str) -> tuple[float, str]:
        return 0.0, "memory"

    async def _set_session_affinity(*_args: Any, **_kwargs: Any) -> None:
        return None

    def _add_alias_metadata(body: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        metadata_attempts.append(kwargs["attempts"])
        return body

    def _unexpected_failure_side_effect(**_kwargs: Any) -> None:
        raise AssertionError("local Grok preflight must not publish failure state")

    monkeypatch.setattr(
        lpe.BaseOpenAIPassThroughHandler,
        "_prepare_openai_grok_native_oauth_context",
        AsyncMock(side_effect=preflight_error),
    )
    monkeypatch.setattr(
        lpe,
        "pass_through_request",
        AsyncMock(
            side_effect=AssertionError("Grok preflight must stop before egress")
        ),
    )
    services = SimpleNamespace(
        select_candidate_fn=_select,
        perform_candidate_request_fn=_perform_candidate,
        resolve_cooldown_publication_fn=_unexpected_failure_side_effect,
        publish_cooldown_memory_fn=_unexpected_failure_side_effect,
        persist_cooldown_fn=_unexpected_failure_side_effect,
        set_session_affinity_fn=_set_session_affinity,
        add_alias_metadata_fn=_add_alias_metadata,
        raise_redispatch_fn=None,
    )
    monkeypatch.setattr(
        lpe,
        "_record_codex_failure_evidence",
        _unexpected_failure_side_effect,
    )
    monkeypatch.setattr(
        lpe,
        "_plan_codex_oauth_account_failover",
        lambda *_args, **_kwargs: False,
    )

    prepared_request_body: dict[str, Any] = {
        "model": "expert",
        "input": "hello",
        "stream": False,
    }
    if provider_item_reference:
        prepared_request_body["input"] = [
            {
                "type": "message",
                "role": "user",
                "content": "hello",
                "provider_item_id": "resp_provider_item",
            }
        ]
    route = candidate_loop.handle_alias_route(
        services,
        alias_family="codex_auto_agent",
        alias_model="expert",
        request=request,
        prepared_request_body=prepared_request_body,
        max_candidate_attempts=2,
        get_active_cooldown_state_fn=_no_active_cooldown,
        attempts_metadata_key="codex_auto_agent_attempts",
        skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
        no_candidate_detail="no candidates",
        log_label="Codex",
    )

    if should_fallback:
        response = await route
        assert response["candidate"] == fallback_candidate["model"]
    else:
        with pytest.raises(HTTPException) as exc_info:
            await route
        assert exc_info.value.status_code == 503
    assert provider_attempts == (["xai", "openai"] if should_fallback else ["xai"])
    assert (
        type(preflight_wrappers[0]) is GrokNativeVersionPreflightError,
        preflight_wrappers[0] is not preflight_error,
        preflight_wrappers[0].__cause__ is preflight_error,
        not any(
            hasattr(preflight_error, name)
            for name in (
                "code",
                "failure_phase",
                "status_code",
                "attempted_provider_call",
                "provider_cooldown",
                "provider_attempt_charge",
            )
        ),
    ) == (True, True, True, True)
    lpe.pass_through_request.assert_not_awaited()
    attempt = metadata_attempts[-1][0]
    assert (
        {
            key: attempt.get(key)
            for key in (
                "error_class",
                "error_code",
                "failure_phase",
                "attempted_provider_call",
                "provider_attempt_budget_refunded",
                "provider_cooldown",
                "provider_attempt_charge",
                "cooldown_scope",
                "skip_reason",
            )
        },
        "cooldown_seconds" in attempt,
    ) == (
        {
            "error_class": "candidate_unavailable",
            "error_code": "grok_native_version_preflight",
            "failure_phase": "grok_native_version_preflight",
            "attempted_provider_call": False,
            "provider_attempt_budget_refunded": True,
            "provider_cooldown": False,
            "provider_attempt_charge": False,
            "cooldown_scope": "none",
            "skip_reason": "grok_native_version_preflight",
        },
        False,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("alias", "mode", "failure", "expect_fallback"),
    [
        ("work", "fresh", "local", True),
        ("provider-kimi_code", "fresh", "local", False),
        ("work", "ordinary_continuation", "local", False),
        ("work", "owned", "local", False),
        ("work", "fresh", "untyped", False),
        ("work", "fresh", "attempted", False),
    ],
)
async def test_candidate_loop_kimi_contract_refusal_falls_back_only_for_fresh_alias(
    monkeypatch: pytest.MonkeyPatch,
    alias: str,
    mode: str,
    failure: str,
    expect_fallback: bool,
) -> None:
    import litellm
    from litellm.llms.kimi_code.adapters import adapter as kimi_adapter
    from litellm.secret_managers.kimi_native_contract import KimiNativeContractError

    snapshot = compile_directory(DEFAULT_CONFIG_DIR)
    configured = snapshot_select._resolve_snapshot_alias_candidates(
        alias,
        ingress="codex",
        client_product_label="codex",
        now_utc=datetime(2026, 12, 3, 4, tzinfo=timezone.utc),
        snapshot=snapshot,
    )
    if alias == "provider-kimi_code":
        assert {candidate["provider"] for candidate in configured} == {"kimi_code"}
    # Only the Kimi and OpenAI lanes are eligible in this controlled check.
    eligible = [
        candidate for candidate in configured
        if candidate["provider"] in {"kimi_code", "openai"}
    ]
    request = Request(
        _starlette_request().scope,
        receive=AsyncMock(
            return_value={"type": "http.request", "body": b"", "more_body": False}
        ),
    )
    owned = mode == "owned"
    contract_code = "kimi_code_contract_unavailable"

    def missing_contract() -> None:
        if failure == "untyped":
            raise HTTPException(status_code=503, detail={"error": {"code": contract_code}})
        raise KimiNativeContractError("test descriptor unavailable")

    monkeypatch.setattr(kimi_adapter, "resolve_contract", missing_contract)
    provider_completion = AsyncMock(side_effect=AssertionError("unexpected Kimi egress"))
    monkeypatch.setattr(litellm, "acompletion", provider_completion)
    monkeypatch.setattr(candidate_loop, "alias_routing_state", AliasRoutingStateManager())
    monkeypatch.setattr(lpe, "_record_codex_failure_evidence", lambda **_kwargs: None)
    monkeypatch.setattr(lpe, "_plan_codex_oauth_account_failover", lambda *_a, **_k: False)
    metadata_attempts: list[list[dict[str, Any]]] = []
    published = AsyncMock()

    async def select_candidate(**kwargs: Any) -> dict[str, Any]:
        excluded = kwargs.get("excluded_candidate_keys", ())
        for candidate in eligible:
            provider = candidate["provider"]
            lane = "kimi_code_managed_account" if provider == "kimi_code" else "openai"
            key = f"{provider}:{candidate['model']}:{lane}"
            if key not in excluded:
                return {
                    "candidate": candidate,
                    "lane_key": lane,
                    "cooldown_key": key,
                    "selection_reason": "session_owner_pin" if owned else "first_available",
                    "request_mode": "fresh" if owned else mode,
                    "has_account_bound_state": owned,
                    "in_flight_session": owned,
                    "session_owner_decision": "compatible_owner" if owned else None,
                }
        raise HTTPException(
            status_code=429,
            detail={
                "error": {
                    "code": "aawm_codex_auto_agent_all_candidates_cooling_down"
                }
            },
        )

    async def perform_candidate(
        *, candidate: dict[str, Any], candidate_body: dict[str, Any]
    ) -> object:
        if candidate["provider"] == "openai":
            return candidate["model"]
        try:
            return await codex_candidate_calls._handle_codex_kimi_chat_completions_adapter_route(
                endpoint="/v1/responses",
                request=request,
                fastapi_response=None,
                user_api_key_dict=None,
                prepared_request_body=candidate_body,
                adapter_model=candidate["model"],
                use_alias_candidate_probe=True,
            )
        except HTTPException as exc:
            if failure == "attempted":
                exc.attempted_provider_call = True
            raise

    def add_alias_metadata(body: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        metadata_attempts.append(kwargs["attempts"])
        return body

    services = SimpleNamespace(
        select_candidate_fn=select_candidate,
        perform_candidate_request_fn=perform_candidate,
        resolve_cooldown_publication_fn=lambda **_kwargs: candidate_loop.CooldownPublicationPlan(
            memory_keys=("kimi-test-cooldown",), duration_seconds=60.0, applied_scope="candidate",
        ),
        publish_cooldown_memory_fn=published,
        persist_cooldown_fn=published,
        set_session_affinity_fn=AsyncMock(),
        add_alias_metadata_fn=add_alias_metadata,
        raise_redispatch_fn=None,
    )
    response = candidate_loop.handle_alias_route(
        services,
        alias_family="codex_auto_agent",
        alias_model=alias,
        request=request,
        prepared_request_body={"model": alias, "input": "hello", "stream": False},
        max_candidate_attempts=2,
        get_active_cooldown_state_fn=AsyncMock(return_value=(0.0, "memory")),
        attempts_metadata_key="codex_auto_agent_attempts",
        skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
        no_candidate_detail="no candidates",
        log_label="Codex",
    )
    if not expect_fallback:
        with pytest.raises(HTTPException) as exc_info:
            await response
        if alias == "provider-kimi_code" and failure == "local":
            assert exc_info.value.status_code == 503
            assert exc_info.value.detail["error"] == {
                "message": (
                    "Managed Kimi Code native contract descriptor is "
                    "unavailable or invalid."
                ),
                "type": "service_unavailable",
                "code": contract_code,
            }
        else:
            assert exc_info.value.status_code == 503
    else:
        fallback = next(candidate["model"] for candidate in eligible if candidate["provider"] == "openai")
        assert await response == fallback
        attempt = metadata_attempts[-1][0]
        assert attempt["error_code"] == contract_code
        assert attempt["attempted_provider_call"] is False
        assert attempt["provider_attempt_budget_refunded"] is True
    provider_completion.assert_not_awaited()
    if failure == "local":
        published.assert_not_called()


def _session_owner_no_redis_seam() -> SimpleNamespace:
    async def _owner_guard(**_kwargs: Any) -> object:
        return SimpleNamespace(
            decision=SimpleNamespace(value="no_session"),
            reservation_token=None,
            held_reservation=False,
            provenance=None,
        )

    async def _noop_async(*_args: Any, **_kwargs: Any) -> None:
        return None

    return SimpleNamespace(
        DEFAULT_COMPETING_RESERVATION_RETRY_ATTEMPTS=0,
        is_replay_safe_session_owner_redispatch_body=lambda _body: False,
        set_competing_reservation_log_deferred=lambda *_a, **_k: None,
        competing_reservation_retry_attempts=lambda *_a, **_k: 0,
        classify_session_owner_replay_safety_body=lambda _body: SimpleNamespace(
            safe=False
        ),
        resolve_canonical_session_identity=lambda *_a, **_k: None,
        get_request_codex_auto_review_parent_session_identity=lambda *_a, **_k: None,
        build_session_owner_attributes=lambda **_k: {},
        ensure_session_owner_guard_for_request=_owner_guard,
        get_request_session_owner_lease=lambda *_a, **_k: None,
        SessionOwnerGuardDecision=SimpleNamespace(UNOWNED_RESERVED="unowned_reserved"),
        SessionOwnerMutationOutcome=SimpleNamespace(
            CONFLICT="conflict",
            ERROR="error",
            NOT_HELD="not_held",
            PROMOTED="promoted",
            ALREADY_OWNED="already_owned",
            RELEASED="released",
        ),
        request_has_effective_session_identity=lambda _request: False,
        validate_cursor_replay_matches_body=lambda *_a, **_k: False,
        finalize_session_owner_lease_on_success=_noop_async,
        finalize_session_owner_lease_on_failure=_noop_async,
        get_session_owner_continuity_receipt=lambda _request: None,
        record_session_owner_continuity_receipt=lambda *_a, **_k: None,
        bind_deferred_session_owner_lease_to_streaming_response=lambda *_a, **_k: False,
    )


class _ConcurrentProviderProbe:
    def __init__(self, *, manual_release: bool = False) -> None:
        self.total = 0
        self.current = 0
        self.max_current = 0
        self.lock_acquires = 0
        self.manual_release = manual_release
        self._guard = asyncio.Lock()
        self._entered = asyncio.Event()
        self._release = asyncio.Event()

    @property
    def first_entered(self) -> asyncio.Event:
        return self._entered

    def release_provider(self) -> None:
        self._release.set()

    async def perform(self, *, candidate: dict[str, Any], **_kwargs: Any) -> object:
        from starlette.responses import Response

        async with self._guard:
            self.total += 1
            self.current += 1
            self.max_current = max(self.max_current, self.current)
            if self.total == 1:
                self._entered.set()
        try:
            if self.total == 1:
                await self._entered.wait()
                if not self.manual_release:
                    await asyncio.sleep(0.05)
                    self._release.set()
                await self._release.wait()
            else:
                await self._release.wait()
            return Response(content=b'{"ok":true}', media_type="application/json")
        finally:
            async with self._guard:
                self.current -= 1


async def _run_staggered_provider_requests(
    route_request: Callable[[str], Awaitable[object]],
    *,
    probe: _ConcurrentProviderProbe,
    second_selection_built: asyncio.Event,
    dual_cache: Any,
) -> list[object]:
    first_request = asyncio.create_task(route_request("probe-1"))
    second_request = None
    try:
        await asyncio.wait_for(probe.first_entered.wait(), timeout=5.0)
        second_request = asyncio.create_task(route_request("probe-2"))
        await asyncio.wait_for(second_selection_built.wait(), timeout=5.0)
        assert probe.total == 1
        assert dual_cache.reads == 1
        probe.release_provider()
        return await asyncio.wait_for(
            asyncio.gather(
                first_request, second_request, return_exceptions=True
            ),
            timeout=5.0,
        )
    finally:
        probe.release_provider()
        pending_requests = [first_request]
        if second_request is not None:
            pending_requests.append(second_request)
        await asyncio.wait_for(
            asyncio.gather(*pending_requests, return_exceptions=True), timeout=5.0
        )


def _wrap_probe_lock(state: AliasRoutingStateManager, counter: _ConcurrentProviderProbe):
    class _CountingLock:
        def __init__(self, inner: asyncio.Lock) -> None:
            self._inner = inner

        def locked(self) -> bool:
            return self._inner.locked()

        async def acquire(self) -> None:
            counter.lock_acquires += 1
            await self._inner.acquire()

        def release(self) -> None:
            self._inner.release()

    async def _candidate_probe_lock(*, alias_family: str, cooldown_key: str):
        inner = await AliasRoutingStateManager.candidate_probe_lock(
            state,
            alias_family=alias_family,
            cooldown_key=cooldown_key,
        )
        return _CountingLock(inner)

    return _candidate_probe_lock


def _starlette_request() -> Request:
    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/openai_passthrough/v1/responses",
            "headers": [(b"user-agent", b"codex-cli/1.0")],
            "query_string": b"",
            "server": ("testserver", 80),
            "client": ("testclient", 123),
            "scheme": "http",
        }
    )


def test_admission_remaining_lane_peek_skips_cooled_leftovers() -> None:
    denied = SimpleNamespace(
        account_hash="acct-a",
        lane_fingerprint="lane-a",
        provider="openai",
    )
    assert candidate_loop._admission_denial_shares_account_hash(
        denied,
        remaining_candidate={
            "codex_oauth_account_hash": "acct-a",
            "provider": "openai",
        },
    )
    assert candidate_loop._admission_identities_are_independent(
        denied,
        remaining_candidate={"account_hash": "acct-b", "provider": "xai"},
    )
    assert candidate_loop._admission_identities_are_independent(
        denied,
        remaining_candidate=None,
    )
    native_denied = SimpleNamespace(
        account_hash="native-hash",
        lane_fingerprint="native-lane",
        provider="xai",
    )
    remaining_managed = {
        "provider": "xai",
        "model": "oa_xai/grok-4",
        "xai_oauth_account_hash": "managed-hash",
        "route_family": "codex_xai_oauth_responses_adapter",
        "cooldown_identity_tag": "alias:basic:xai:oa_xai/grok-4:codex_xai_oauth_responses_adapter",
    }
    assert candidate_loop._admission_identities_are_independent(
        native_denied,
        remaining_candidate=remaining_managed,
    )

    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/openai_passthrough/v1/responses",
            "headers": [(b"user-agent", b"codex-cli/1.0")],
            "query_string": b"",
            "server": ("testserver", 80),
            "client": ("testclient", 123),
            "scheme": "http",
        }
    )
    native = {
        "provider": "xai",
        "model": "grok-4",
        "route_family": "codex_grok_native_responses_adapter",
        "account_hash": "native-hash",
        "codex_oauth_lane_key": "grok-native",
    }
    cursor_leftover = {
        "provider": "cursor_agent",
        "model": "cursor_agent/cursor-grok-4.6-high",
        "route_family": "codex_cursor_agent_aiserver_adapter",
        "cooldown_identity_tag": "alias:basic:cursor_agent:cursor_agent/cursor-grok-4.6-high:codex_cursor_agent_aiserver_adapter",
    }
    request.state.aawm_alias_selection_context = {
        ("codex", "basic"): SimpleNamespace(
            candidates=(cursor_leftover, native, remaining_managed)
        ),
    }
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.lane_keys import (
        _codex_auto_agent_candidate_key,
    )
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.policy import (
        CODEX_AUTO_AGENT_CURSOR_AGENT_LANE_KEY,
    )

    candidate_loop.alias_routing_state.family("codex").cooldown_until_monotonic_by_key[
        _codex_auto_agent_candidate_key(
            cursor_leftover,
            CODEX_AUTO_AGENT_CURSOR_AGENT_LANE_KEY,
            cooldown_identity_tag=cursor_leftover["cooldown_identity_tag"],
        )
    ] = __import__("time").monotonic() + 30.0
    remaining = candidate_loop._peek_remaining_admission_candidate(
        request,
        alias_model="basic",
        alias_family="codex_auto_agent",
        denied_candidate=native,
        denied_selection={"lane_key": "grok-native"},
    )
    assert remaining is remaining_managed


@pytest.mark.parametrize(
    "error_class, expected_confirmed",
    [
        ("rate_limited", False),
        ("server_overloaded", False),
        ("capacity_exhausted", False),
    ],
)
def test_provider_capacity_does_not_prefer_failover_without_account_exhaustion(
    error_class: str,
    expected_confirmed: bool,
) -> None:
    """A bare provider 429/overload leaves the same-account retry available."""
    candidate = {
        "provider": "openai",
        "model": "gpt-5.4-codex",
        "codex_oauth_account_hash": "acct1-hash",
        "codex_oauth_lane_key": "codex-oauth:test",
        "codex_oauth_credential_affinity": "interchangeable",
    }
    attempt_record = {
        "attempted_provider_call": True,
        "provider_returned": True,
    }
    assert candidate_loop._codex_oauth_provider_capacity_failover_is_confirmed(
        candidate=candidate,
        selection={"lane_key": "codex-oauth:test"},
        attempt_record=attempt_record,
        error_class=error_class,
        provider_status_code=429,
    ) is expected_confirmed

    attempt_record.update(
        {
            "admission_decision": "confirmed_exhausted",
            "admission_account_hash": "acct1-hash",
        }
    )
    assert candidate_loop._codex_oauth_provider_capacity_failover_is_confirmed(
        candidate=candidate,
        selection={"lane_key": "codex-oauth:test"},
        attempt_record=attempt_record,
        error_class=error_class,
        provider_status_code=429,
    ) is (error_class != "rate_limited")


@pytest.mark.asyncio
async def test_healthy_same_key_traffic_skips_probe_lock_acquire(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cached durable misses remain healthy and allow same-key requests to overlap."""
    candidate = {
        "provider": "openrouter",
        "model": "openrouter/owl-alpha",
        "route_family": "codex_openrouter_completion_adapter",
    }
    selection = {
        "candidate": candidate,
        "cooldown_key": "openrouter:openrouter/owl-alpha:openrouter",
        "lane_key": "openrouter",
        "selection_reason": "first_available",
    }
    probe = _ConcurrentProviderProbe()
    state = AliasRoutingStateManager()
    previous_manager = cooldown_state_mod._manager
    configure_cooldown_state_runtime(manager=state)
    monkeypatch.setattr(candidate_loop, "alias_routing_state", state)

    class _YieldingMissDualCache:
        async def async_get_cache(self, key, raise_on_error=False, **_kwargs: Any):
            await asyncio.sleep(0.001)

    monkeypatch.setattr(
        cooldown_state_mod,
        "get_aawm_alias_routing_dual_cache",
        lambda: _YieldingMissDualCache(),
    )
    monkeypatch.setattr(
        candidate_loop,
        "_session_affinity_mod",
        _session_owner_no_redis_seam,
    )

    class _Admission:
        async def admit_selected_candidate(self, **_kwargs: Any) -> object:
            return SimpleNamespace(allowed=True, lease=None)

        async def release_provider_lane_admission(self, *_a: Any, **_k: Any) -> None:
            return None

    monkeypatch.setattr(candidate_loop, "_admission_mod", lambda: _Admission())
    monkeypatch.setattr(
        state,
        "candidate_probe_lock",
        _wrap_probe_lock(state, probe),
    )
    monkeypatch.setattr(lpe, "_plan_codex_oauth_account_failover", lambda *_a, **_k: False)
    monkeypatch.setattr(
        lpe,
        "_record_auto_agent_alias_attempt_started",
        lambda **_k: _k["prepared_request_body"],
    )
    monkeypatch.setattr(lpe, "_record_auto_agent_alias_attempt_success", lambda **_k: None)
    monkeypatch.setattr(lpe, "_record_auto_agent_alias_attempt_failure", lambda **_k: None)
    monkeypatch.setattr(lpe, "_emit_auto_agent_alias_route_event", lambda *_a, **_k: None)

    async def _select(**_kwargs: Any) -> dict[str, Any]:
        return selection

    primed_cooldown = await cooldown_state_mod._get_codex_auto_agent_active_cooldown_state(
        selection["cooldown_key"]
    )
    assert primed_cooldown == (0.0, "local_fallback")
    assert not primed_cooldown.recovery

    async def _noop_async(*_a: Any, **_k: Any) -> None:
        return None

    async def _one(session_id: str) -> object:
        request = _starlette_request()
        return await candidate_loop.handle_alias_route(
            SimpleNamespace(
                select_candidate_fn=_select,
                perform_candidate_request_fn=probe.perform,
                resolve_cooldown_publication_fn=None,
                publish_cooldown_memory_fn=None,
                persist_cooldown_fn=None,
                set_session_affinity_fn=_noop_async,
                add_alias_metadata_fn=lambda request_body, **_kwargs: request_body,
                raise_redispatch_fn=None,
            ),
            alias_family="codex_auto_agent",
            alias_model="basic",
            request=request,
            prepared_request_body={"model": "basic", "input": session_id},
            max_candidate_attempts=1,
            get_active_cooldown_state_fn=(
                cooldown_state_mod._get_codex_auto_agent_active_cooldown_state
            ),
            attempts_metadata_key="codex_auto_agent_attempts",
            skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
            no_candidate_detail="no candidates",
            log_label="Codex",
        )

    try:
        responses = await asyncio.gather(_one("ok-1"), _one("ok-2"))
        assert all(getattr(r, "body", None) == b'{"ok":true}' for r in responses)
        assert probe.total == 2
        assert probe.max_current > 1
        assert probe.lock_acquires == 0
    finally:
        cooldown_state_mod._manager = previous_manager


@pytest.mark.asyncio
async def test_half_open_post_expiry_probes_single_flight_provider_io(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two post-expiry same-key probes must not both enter provider I/O."""
    candidate = {
        "provider": "openrouter",
        "model": "openrouter/owl-alpha",
        "route_family": "codex_openrouter_completion_adapter",
    }
    cooldown_key = "openrouter:openrouter/owl-alpha:openrouter"
    probe = _ConcurrentProviderProbe(manual_release=True)
    state = AliasRoutingStateManager()
    # Expired leftover cooldown: currently cool, but still a recovery probe.
    state.family("codex").cooldown_until_monotonic_by_key[cooldown_key] = (
        __import__("time").monotonic() - 1.0
    )
    previous_manager = cooldown_state_mod._manager
    configure_cooldown_state_runtime(manager=state)
    monkeypatch.setattr(candidate_loop, "alias_routing_state", state)
    monkeypatch.setattr(
        selection_mod,
        "_get_codex_active_cooldown_state",
        cooldown_state_mod._get_codex_auto_agent_active_cooldown_state,
    )
    monkeypatch.setattr(
        selection_mod,
        "resolve_openrouter_credential_lane_key",
        lambda: "openrouter",
    )

    class _YieldingMissDualCache:
        def __init__(self) -> None:
            self.reads = 0

        async def async_get_cache(self, key, raise_on_error=False, **_kwargs: Any):
            self.reads += 1
            await asyncio.sleep(0.05)
            return None

    dual_cache = _YieldingMissDualCache()
    monkeypatch.setattr(
        cooldown_state_mod,
        "get_aawm_alias_routing_dual_cache",
        lambda: dual_cache,
    )
    monkeypatch.setattr(
        candidate_loop,
        "_session_affinity_mod",
        _session_owner_no_redis_seam,
    )

    class _Admission:
        async def admit_selected_candidate(self, **_kwargs: Any) -> object:
            return SimpleNamespace(allowed=True, lease=None)

        async def release_provider_lane_admission(self, *_a: Any, **_k: Any) -> None:
            return None

    monkeypatch.setattr(candidate_loop, "_admission_mod", lambda: _Admission())
    monkeypatch.setattr(
        state,
        "candidate_probe_lock",
        _wrap_probe_lock(state, probe),
    )
    monkeypatch.setattr(lpe, "_plan_codex_oauth_account_failover", lambda *_a, **_k: False)
    monkeypatch.setattr(
        lpe,
        "_record_auto_agent_alias_attempt_started",
        lambda **_k: _k["prepared_request_body"],
    )
    monkeypatch.setattr(lpe, "_record_auto_agent_alias_attempt_success", lambda **_k: None)
    monkeypatch.setattr(lpe, "_record_auto_agent_alias_attempt_failure", lambda **_k: None)
    monkeypatch.setattr(lpe, "_emit_auto_agent_alias_route_event", lambda *_a, **_k: None)

    selection_calls = 0
    second_selection_built = asyncio.Event()

    async def _select(**_kwargs: Any) -> dict[str, Any]:
        nonlocal selection_calls
        selection_calls += 1
        selected = await selection_mod._build_codex_auto_agent_candidate_state(
            _starlette_request(), candidate_template=candidate
        )
        if selection_calls == 2:
            second_selection_built.set()
        return selected

    async def _noop_async(*_a: Any, **_k: Any) -> None:
        return None

    async def _one(session_id: str) -> object:
        request = _starlette_request()
        return await candidate_loop.handle_alias_route(
            SimpleNamespace(
                select_candidate_fn=_select,
                perform_candidate_request_fn=probe.perform,
                resolve_cooldown_publication_fn=None,
                publish_cooldown_memory_fn=None,
                persist_cooldown_fn=None,
                set_session_affinity_fn=_noop_async,
                add_alias_metadata_fn=lambda request_body, **_kwargs: request_body,
                raise_redispatch_fn=None,
            ),
            alias_family="codex_auto_agent",
            alias_model="basic",
            request=request,
            prepared_request_body={"model": "basic", "input": session_id},
            max_candidate_attempts=1,
            get_active_cooldown_state_fn=(
                cooldown_state_mod._get_codex_auto_agent_active_cooldown_state
            ),
            attempts_metadata_key="codex_auto_agent_attempts",
            skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
            no_candidate_detail="no candidates",
            log_label="Codex",
        )

    try:
        responses = await _run_staggered_provider_requests(
            _one,
            probe=probe,
            second_selection_built=second_selection_built,
            dual_cache=dual_cache,
        )
        successes = [r for r in responses if getattr(r, "body", None) == b'{"ok":true}']
        failures = [r for r in responses if isinstance(r, BaseException)]
        assert len(successes) >= 1, (
            f"half-open probes produced no success (failures={failures!r})"
        )
        assert cooldown_key not in state.family("codex").cooldown_until_monotonic_by_key
        assert probe.max_current == 1
        assert probe.lock_acquires >= 1
    finally:
        cooldown_state_mod._manager = previous_manager


def test_no_io_skipped_selection_records_named_reason_once() -> None:
    attempt: dict[str, Any] = {}
    candidate_loop._record_no_io_skipped_selection(
        attempt, reason=candidate_loop._NO_IO_SKIP_FOLLOWER
    )
    candidate_loop._record_no_io_skipped_selection(
        attempt, reason=candidate_loop._NO_IO_SKIP_PRECHECK_COOLDOWN
    )
    assert attempt["skip_reason"] == "skipped_follower"
    assert attempt["terminal_disposition"] == "skipped"
    attempt["attempted_provider_call"] = True
    candidate_loop._record_no_io_skipped_selection(
        attempt, reason=candidate_loop._NO_IO_SKIP_TOCTOU_COOLDOWN
    )
    assert attempt["skip_reason"] == "skipped_follower"


def test_resolve_failure_plan_classifies_alibaba_model_not_found_as_candidate_unavailable() -> None:
    """Alibaba candidate + structured ModelNotFound -> ``candidate_unavailable``.

    Regression: ``_resolve_failure_plan`` must forward ``candidate`` to the
    retryable classifier. The Alibaba Token Plan unsupported-model guard needs
    trusted provider attribution from the failed candidate; without the
    forwarded candidate the structured ``ModelNotFound`` rejection is never
    classified and the plan loses ``candidate_unavailable``.
    """

    class _StructuredModelNotFound(Exception):
        def __init__(self) -> None:
            super().__init__("ModelNotFound")
            self.status_code = 404
            self._aawm_provider_returned = True
            self.detail = {
                "error": {
                    "type": "invalid_request_error",
                    "code": "ModelNotFound",
                    "message": "Model not exist.",
                }
            }

    exc = _StructuredModelNotFound()
    candidate = {
        "provider": CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER,
        "model": "alibaba_token_plan/qwen3.8-max-preview",
        "route_family": "codex_alibaba_token_plan_chat_completions_adapter",
    }
    captured: dict = {}

    def _capture_publication(**kwargs) -> object:
        captured.update(kwargs)
        return lpe._resolve_auto_agent_cooldown_publication_plan(**kwargs)

    def _fail_if_recording(**kwargs) -> None:
        raise AssertionError("codex failure evidence must not be recorded")

    plan = candidate_loop._resolve_failure_plan(
        resolve_cooldown_publication_fn=_capture_publication,
        record_codex_failure_evidence_fn=_fail_if_recording,
        request=SimpleNamespace(),
        candidate=candidate,
        selection={
            "cooldown_key": (
                "alibaba_token_plan:"
                "alibaba_token_plan/qwen3.8-max-preview:"
                "alibaba_token_plan"
            ),
            "lane_key": CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_LANE_KEY,
        },
        attempt_record={},
        exc=exc,
        codex_failure_evidence_alias=None,
        kimi_failure_metadata_fn=lambda exc, candidate=None: None,
        classify_kimi_fn=lambda metadata: None,
        classify_retryable_fn=package.error_signals._classify_codex_auto_agent_retryable_exhaustion,
        grok_quota_fn=lambda exc, candidate=None: False,
        cooldown_seconds_fn=lambda exc, candidate=None, attempted_provider_call=True: 60,
    )

    assert captured["error_class"] == "candidate_unavailable"
    assert plan.applied_scope == "candidate"
    assert plan.memory_keys == (
        "alibaba_token_plan:"
        "alibaba_token_plan/qwen3.8-max-preview:"
        "alibaba_token_plan",
    )
    assert plan.durable_keys == plan.memory_keys


def test_resolve_failure_plan_propagates_one_alibaba_ttl_to_plan_and_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Alibaba exhaustion resolves its TTL once, then reuses it for telemetry."""

    exc = _StructuredWeeklyExhaustion()
    candidate = {"provider": CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER}
    captured: dict = {}
    attempt_record: dict[str, Any] = {}
    monkeypatch.setattr(
        package.error_signals,
        "_resolve_alibaba_token_plan_exhaustion_cooldown_seconds",
        lambda: 8434.5,
    )

    def _capture_publication(**kwargs) -> object:
        captured.update(kwargs)
        return lpe._resolve_auto_agent_cooldown_publication_plan(**kwargs)

    ttl_calls: list[bool] = []

    def _cooldown_seconds(
        exc: Exception,
        *,
        candidate: Optional[dict[str, Any]] = None,
        attempted_provider_call: bool = True,
    ) -> float:
        ttl_calls.append(attempted_provider_call)
        return lpe._get_codex_auto_agent_cooldown_seconds(
            exc,
            candidate=candidate,
            attempted_provider_call=attempted_provider_call,
        )

    plan = candidate_loop._resolve_failure_plan(
        resolve_cooldown_publication_fn=_capture_publication,
        record_codex_failure_evidence_fn=lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("confirmed exhaustion bypasses failure evidence")
        ),
        request=SimpleNamespace(),
        candidate=candidate,
        selection={
            "cooldown_key": "alibaba:selected",
            "lane_key": CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_LANE_KEY,
        },
        attempt_record=attempt_record,
        exc=exc,
        codex_failure_evidence_alias=None,
        kimi_failure_metadata_fn=lambda exc, candidate=None: None,
        classify_kimi_fn=lambda metadata: None,
        classify_retryable_fn=(
            lambda exc, candidate=None, attempted_provider_call=True: (
                lpe._classify_codex_auto_agent_retryable_exhaustion(
                    exc,
                    candidate=candidate,
                    attempted_provider_call=attempted_provider_call,
                )
            )
        ),
        grok_quota_fn=lambda exc, candidate=None: False,
        cooldown_seconds_fn=_cooldown_seconds,
    )

    assert (
        lpe._get_codex_auto_agent_candidate_cooldown_scope(
            captured["error_class"],
            candidate=candidate,
        )
        == "candidate"
    )
    assert captured["selected_cooldown_key"] == "alibaba:selected"
    assert plan.memory_keys == (
        CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_ACCOUNT_QUOTA_COOLDOWN_KEY,
    )
    assert plan.durable_keys == (
        CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_ACCOUNT_QUOTA_COOLDOWN_KEY,
    )
    assert plan.duration_seconds == 8434.5
    assert captured["cooldown_seconds"] == plan.duration_seconds
    assert ttl_calls == [True]
    assert attempt_record["cooldown_seconds"] == 8434.5
    assert attempt_record["cooldown_scope"] == "candidate"


def test_resolve_failure_plan_local_matching_alibaba_text_does_not_publish_account_ttl() -> None:
    """Unconfirmed matching text stays generic and cannot cool the account."""

    def _capture_publication(**kwargs) -> object:
        captured.update(kwargs)
        return lpe._resolve_auto_agent_cooldown_publication_plan(**kwargs)

    captured: dict[str, Any] = {}
    ttl_calls: list[bool] = []
    exc = _StructuredWeeklyExhaustion()
    exc.attempted_provider_call = False
    candidate = {"provider": CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER}

    def _cooldown_seconds(
        exc: Exception,
        *,
        candidate: Optional[dict[str, Any]] = None,
        attempted_provider_call: bool = True,
    ) -> float:
        ttl_calls.append(attempted_provider_call)
        return lpe._get_codex_auto_agent_cooldown_seconds(
            exc,
            candidate=candidate,
            attempted_provider_call=attempted_provider_call,
        )

    plan = candidate_loop._resolve_failure_plan(
        resolve_cooldown_publication_fn=_capture_publication,
        record_codex_failure_evidence_fn=lambda **kwargs: None,
        request=SimpleNamespace(),
        candidate=candidate,
        selection={"cooldown_key": "alibaba:selected", "lane_key": None},
        attempt_record={},
        exc=exc,
        codex_failure_evidence_alias=None,
        kimi_failure_metadata_fn=lambda exc, candidate=None: None,
        classify_kimi_fn=lambda metadata: None,
        classify_retryable_fn=lpe._classify_codex_auto_agent_retryable_exhaustion,
        grok_quota_fn=lambda exc, candidate=None: False,
        cooldown_seconds_fn=_cooldown_seconds,
    )

    assert captured["error_class"] == "rate_limited"
    assert captured["selected_cooldown_key"] == "alibaba:selected"
    assert ttl_calls == [False]
    assert plan.memory_keys == ("alibaba:selected",)
    assert plan.durable_keys == ("alibaba:selected",)
    assert plan.applied_scope == "candidate"
    assert plan.duration_seconds == 3 * 60 * 60.0


def test_resolve_failure_plan_local_http_exception_after_attempt_does_not_publish_account_ttl() -> None:
    """A local matching HTTPException cannot publish Alibaba account cooldown."""

    exc = HTTPException(
        status_code=429,
        detail={
            "error": {
                "type": "insufficient_quota",
                "code": "token_plan_quota_exhausted",
                "message": "Your five-hour token quota is exhausted.",
            }
        },
    )
    candidate = {"provider": CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER}
    attempt_record = {"attempted_provider_call": True}
    captured: dict[str, Any] = {}

    def _capture_publication(**kwargs) -> object:
        captured.update(kwargs)
        return lpe._resolve_auto_agent_cooldown_publication_plan(**kwargs)

    plan = candidate_loop._resolve_failure_plan(
        resolve_cooldown_publication_fn=_capture_publication,
        record_codex_failure_evidence_fn=lambda **kwargs: None,
        request=SimpleNamespace(),
        candidate=candidate,
        selection={"cooldown_key": "alibaba:selected", "lane_key": None},
        attempt_record=attempt_record,
        exc=exc,
        codex_failure_evidence_alias=None,
        kimi_failure_metadata_fn=lambda exc, candidate=None: None,
        classify_kimi_fn=lambda metadata: None,
        classify_retryable_fn=lpe._classify_codex_auto_agent_retryable_exhaustion,
        grok_quota_fn=lambda exc, candidate=None: False,
        cooldown_seconds_fn=lpe._get_codex_auto_agent_cooldown_seconds,
    )

    assert getattr(exc, "_aawm_provider_returned", False) is False
    assert captured["error_class"] == "rate_limited"
    assert plan.memory_keys == ("alibaba:selected",)
    assert plan.durable_keys == ("alibaba:selected",)
    assert (
        CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_ACCOUNT_QUOTA_COOLDOWN_KEY
        not in plan.memory_keys
    )
    assert (
        CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_ACCOUNT_QUOTA_COOLDOWN_KEY
        not in plan.durable_keys
    )
    assert attempt_record["attempted_provider_call"] is True


def test_resolve_failure_plan_unmarked_proxy_exception_after_attempt_does_not_publish_account_ttl() -> None:
    """ProxyException type alone is not Alibaba provider-returned evidence."""
    message = "Your five-hour token quota is exhausted."
    exc = ProxyException(
        message=message,
        type="rate_limit_error",
        param=None,
        code=429,
    )
    exc.status_code = 429
    exc.detail = {
        "error": {
            "type": "insufficient_quota",
            "code": "token_plan_quota_exhausted",
            "message": message,
        }
    }
    candidate = {"provider": CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_PROVIDER}
    attempt_record = {"attempted_provider_call": True}
    captured: dict[str, Any] = {}

    def _capture_publication(**kwargs) -> object:
        captured.update(kwargs)
        return lpe._resolve_auto_agent_cooldown_publication_plan(**kwargs)

    plan = candidate_loop._resolve_failure_plan(
        resolve_cooldown_publication_fn=_capture_publication,
        record_codex_failure_evidence_fn=lambda **kwargs: None,
        request=SimpleNamespace(),
        candidate=candidate,
        selection={"cooldown_key": "alibaba:selected", "lane_key": None},
        attempt_record=attempt_record,
        exc=exc,
        codex_failure_evidence_alias=None,
        kimi_failure_metadata_fn=lambda exc, candidate=None: None,
        classify_kimi_fn=lambda metadata: None,
        classify_retryable_fn=lpe._classify_codex_auto_agent_retryable_exhaustion,
        grok_quota_fn=lambda exc, candidate=None: False,
        cooldown_seconds_fn=lpe._get_codex_auto_agent_cooldown_seconds,
    )

    assert getattr(exc, "_aawm_provider_returned", False) is False
    assert captured["error_class"] == "rate_limited"
    assert plan.memory_keys == ("alibaba:selected",)
    assert plan.durable_keys == ("alibaba:selected",)
    assert (
        CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_ACCOUNT_QUOTA_COOLDOWN_KEY
        not in plan.memory_keys
    )
    assert (
        CODEX_AUTO_AGENT_ALIBABA_TOKEN_PLAN_ACCOUNT_QUOTA_COOLDOWN_KEY
        not in plan.durable_keys
    )
    assert attempt_record["attempted_provider_call"] is True


def test_resolve_failure_plan_passes_provider_attempt_evidence_to_classifier() -> None:
    """Classifier evidence is propagated from the failure attempt record."""
    classifier_calls: list[bool] = []

    def _classify(
        exc: Exception,
        *,
        candidate: Optional[dict[str, Any]] = None,
        attempted_provider_call: bool = True,
    ) -> Optional[str]:
        classifier_calls.append(attempted_provider_call)
        return "rate_limited"

    plan = candidate_loop._resolve_failure_plan(
        resolve_cooldown_publication_fn=lambda **kwargs: SimpleNamespace(
            applied_scope="candidate",
            duration_seconds=30.0,
            **kwargs,
        ),
        record_codex_failure_evidence_fn=lambda **kwargs: None,
        request=SimpleNamespace(),
        candidate={"provider": "openai"},
        selection={"cooldown_key": "openai:selected", "lane_key": None},
        attempt_record={"attempted_provider_call": False},
        exc=Exception("rate limited"),
        codex_failure_evidence_alias=None,
        kimi_failure_metadata_fn=lambda exc, candidate=None: None,
        classify_kimi_fn=lambda metadata: None,
        classify_retryable_fn=_classify,
        grok_quota_fn=lambda exc, candidate=None: False,
        cooldown_seconds_fn=lambda exc, candidate=None, attempted_provider_call=True: 30.0,
    )

    assert classifier_calls == [False]
    assert plan.applied_scope == "candidate"


@pytest.mark.parametrize("attempted_provider_call", [True, False])
def test_resolve_failure_plan_dispatcher_short_circuits_generic_classifier(
    attempted_provider_call: bool,
) -> None:
    matcher_calls: list[bool] = []
    generic_calls: list[bool] = []
    captured: dict[str, Any] = {}
    candidate = {"provider": "test-provider", "model": "future-model"}

    def _match(
        exc: Exception,
        *,
        candidate: Optional[dict[str, Any]] = None,
        attempted_provider_call: bool = True,
    ) -> SimpleNamespace:
        del exc
        assert candidate == {"provider": "test-provider", "model": "future-model"}
        matcher_calls.append(attempted_provider_call)
        return SimpleNamespace(error_class="candidate_unavailable")

    def _generic_classifier(*args: Any, **kwargs: Any) -> Optional[str]:
        del args
        generic_calls.append(bool(kwargs.get("attempted_provider_call")))
        raise AssertionError("generic classification must be short-circuited")

    def _capture_publication(**kwargs: Any) -> SimpleNamespace:
        captured.update(kwargs)
        return SimpleNamespace(applied_scope="candidate", duration_seconds=30.0, **kwargs)

    plan = candidate_loop._resolve_failure_plan(
        resolve_cooldown_publication_fn=_capture_publication,
        record_codex_failure_evidence_fn=lambda **kwargs: None,
        request=SimpleNamespace(),
        candidate=candidate,
        selection={"cooldown_key": "test:selected", "lane_key": None},
        attempt_record={"attempted_provider_call": attempted_provider_call},
        exc=Exception("provider model unavailable"),
        codex_failure_evidence_alias=None,
        kimi_failure_metadata_fn=lambda exc, candidate=None: None,
        classify_kimi_fn=lambda metadata: None,
        classify_retryable_fn=_generic_classifier,
        grok_quota_fn=lambda exc, candidate=None: False,
        cooldown_seconds_fn=lambda exc, candidate=None, attempted_provider_call=True: 30.0,
        match_provider_attributed_model_unavailable_fn=_match,
    )

    assert matcher_calls == [attempted_provider_call]
    assert generic_calls == []
    assert captured["error_class"] == "candidate_unavailable"
    assert plan.applied_scope == "candidate"


@pytest.mark.parametrize(
    ("status_code", "detail"),
    [
        pytest.param(
            404,
            {"error": {"code": "not_found", "message": "Resource not found"}},
            id="generic",
        ),
        pytest.param(404, None, id="header-only"),
        pytest.param(
            401,
            {"error": {"code": "unauthorized", "message": "Authentication failed"}},
            id="auth",
        ),
    ],
)
def test_resolve_failure_plan_skips_unmatched_cursor_evidence_and_cooldown(
    status_code: int,
    detail: Any,
) -> None:
    candidate = {
        "provider": "cursor_agent",
        "model": "cursor_agent/cursor-grok-4.6-high",
        "route_family": "codex_cursor_agent_aiserver_adapter",
    }
    exc = HTTPException(
        status_code=status_code,
        detail=detail,
        headers={"Retry-After": "30"},
    )
    setattr(exc, "_aawm_provider_returned", True)
    matcher_calls: list[bool] = []
    classifier_calls: list[bool] = []
    evidence_calls: list[dict[str, Any]] = []

    def _match(
        match_exc: Exception,
        *,
        candidate: Optional[dict[str, Any]] = None,
        attempted_provider_call: bool = True,
    ) -> Any:
        matcher_calls.append(attempted_provider_call)
        return candidate_loop._error_signals._match_codex_auto_agent_provider_attributed_model_unavailable(
            match_exc,
            candidate=candidate,
            attempted_provider_call=attempted_provider_call,
        )

    def _classify(
        classify_exc: Exception,
        *,
        candidate: Optional[dict[str, Any]] = None,
        attempted_provider_call: bool = True,
    ) -> str:
        del classify_exc, candidate
        classifier_calls.append(attempted_provider_call)
        return "provider_terminal_error"

    plan = candidate_loop._resolve_failure_plan(
        resolve_cooldown_publication_fn=lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("unmatched Cursor terminal failures must not resolve cooldown")
        ),
        record_codex_failure_evidence_fn=lambda **kwargs: evidence_calls.append(kwargs),
        request=SimpleNamespace(),
        candidate=candidate,
        selection={
            "cooldown_key": "cursor_agent:cursor-grok-4.6-high",
            "lane_key": "cursor_agent_cli",
        },
        attempt_record={"attempted_provider_call": True},
        exc=exc,
        codex_failure_evidence_alias="work",
        kimi_failure_metadata_fn=lambda exc, candidate=None: None,
        classify_kimi_fn=lambda metadata: None,
        classify_retryable_fn=_classify,
        grok_quota_fn=lambda exc, candidate=None: False,
        cooldown_seconds_fn=lambda exc, candidate=None, attempted_provider_call=True: 30.0,
        match_provider_attributed_model_unavailable_fn=_match,
    )

    assert matcher_calls == [True]
    assert classifier_calls == [True]
    assert evidence_calls == []
    assert plan.applied_scope == "none"
    assert plan.memory_keys == ()
    assert plan.durable_keys == ()
    assert plan.request_local_action is None


@pytest.mark.parametrize("status_code", [400, 404])
def test_resolve_failure_plan_records_matched_cursor_evidence_for_candidate_cooldown(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
) -> None:
    candidate = {
        "provider": "cursor_agent",
        "model": "cursor_agent/cursor-grok-4.6-high",
        "route_family": "codex_cursor_agent_aiserver_adapter",
    }
    exc = HTTPException(
        status_code=status_code,
        detail={
            "error": {
                "code": "model_not_found",
                "message": "Model cursor-grok-4.6-high was not found.",
            }
        },
    )
    setattr(exc, "_aawm_provider_returned", True)
    matcher_calls: list[bool] = []
    evidence_calls: list[dict[str, Any]] = []
    publication: dict[str, Any] = {}

    def _match(
        match_exc: Exception,
        *,
        candidate: Optional[dict[str, Any]] = None,
        attempted_provider_call: bool = True,
    ) -> Any:
        matcher_calls.append(attempted_provider_call)
        return candidate_loop._error_signals._match_codex_auto_agent_provider_attributed_model_unavailable(
            match_exc,
            candidate=candidate,
            attempted_provider_call=attempted_provider_call,
        )

    def _capture_publication(**kwargs: Any) -> Any:
        publication.update(kwargs)
        return lpe._resolve_auto_agent_cooldown_publication_plan(**kwargs)

    monkeypatch.setattr(
        lpe._codex_failure_evidence_gate,
        "current_decision",
        lambda **kwargs: SimpleNamespace(should_cool=True, duration_seconds=30.0),
    )

    plan = candidate_loop._resolve_failure_plan(
        resolve_cooldown_publication_fn=_capture_publication,
        record_codex_failure_evidence_fn=lambda **kwargs: evidence_calls.append(kwargs),
        request=SimpleNamespace(),
        candidate=candidate,
        selection={
            "cooldown_key": "cursor_agent:cursor-grok-4.6-high",
            "lane_key": "cursor_agent_cli",
        },
        attempt_record={"attempted_provider_call": True},
        exc=exc,
        codex_failure_evidence_alias="work",
        kimi_failure_metadata_fn=lambda exc, candidate=None: None,
        classify_kimi_fn=lambda metadata: None,
        classify_retryable_fn=lambda exc, candidate=None, attempted_provider_call=True: (
            "provider_terminal_error"
        ),
        grok_quota_fn=lambda exc, candidate=None: False,
        cooldown_seconds_fn=lambda exc, candidate=None, attempted_provider_call=True: 30.0,
        match_provider_attributed_model_unavailable_fn=_match,
    )

    assert matcher_calls == [True]
    assert len(evidence_calls) == 1
    assert evidence_calls[0]["canonical_alias"] == "work"
    assert evidence_calls[0]["cooldown_key"] == "cursor_agent:cursor-grok-4.6-high"
    assert publication["error_class"] == "candidate_unavailable"
    assert plan.applied_scope == "candidate"
    assert plan.memory_keys == ("cursor_agent:cursor-grok-4.6-high",)
    assert plan.durable_keys == ("cursor_agent:cursor-grok-4.6-high",)


def test_resolve_failure_plan_preserves_openrouter_model_unavailable_evidence_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    candidate = {
        "provider": "openrouter",
        "model": "openrouter/future-model",
        "route_family": "codex_openrouter_completion_adapter",
    }
    exc = HTTPException(
        status_code=404,
        detail={"error": {"message": "No endpoints found for this model"}},
    )
    setattr(exc, "_aawm_provider_returned", True)
    evidence_calls: list[dict[str, Any]] = []
    publication: dict[str, Any] = {}

    def _capture_publication(**kwargs: Any) -> Any:
        publication.update(kwargs)
        return lpe._resolve_auto_agent_cooldown_publication_plan(**kwargs)

    monkeypatch.setattr(
        lpe._codex_failure_evidence_gate,
        "current_decision",
        lambda **kwargs: SimpleNamespace(should_cool=True, duration_seconds=30.0),
    )

    plan = candidate_loop._resolve_failure_plan(
        resolve_cooldown_publication_fn=_capture_publication,
        record_codex_failure_evidence_fn=lambda **kwargs: evidence_calls.append(kwargs),
        request=SimpleNamespace(),
        candidate=candidate,
        selection={
            "cooldown_key": "openrouter:future-model",
            "lane_key": "openrouter",
        },
        attempt_record={"attempted_provider_call": True},
        exc=exc,
        codex_failure_evidence_alias="work",
        kimi_failure_metadata_fn=lambda exc, candidate=None: None,
        classify_kimi_fn=lambda metadata: None,
        classify_retryable_fn=(
            candidate_loop._error_signals._classify_codex_auto_agent_retryable_exhaustion
        ),
        grok_quota_fn=lambda exc, candidate=None: False,
        cooldown_seconds_fn=lambda exc, candidate=None, attempted_provider_call=True: 30.0,
    )

    assert len(evidence_calls) == 1
    assert publication["error_class"] == "candidate_unavailable"
    assert plan.applied_scope == "candidate"
    assert plan.memory_keys == ("openrouter:future-model",)
    assert plan.durable_keys == ("openrouter:future-model",)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status_code", "detail", "expected_terminal"),
    [
        pytest.param(
            404,
            {"error": {"code": "not_found", "message": "Resource not found"}},
            True,
            id="generic",
        ),
        pytest.param(404, None, True, id="header-only"),
        pytest.param(
            404,
            {
                "error": {
                    "code": "not_found",
                    "message": (
                        "Model cursor-grok-4.6-high was not found at the endpoint"
                    ),
                }
            },
            True,
            id="wrong-endpoint",
        ),
        pytest.param(
            404,
            {
                "error": {
                    "code": "item_not_found",
                    "message": "Item cursor-grok-4.6-high was not found",
                }
            },
            True,
            id="missing-item",
        ),
        pytest.param(
            422,
            {
                "error": {
                    "code": "invalid_request",
                    "message": "Cursor Agent request body is malformed",
                }
            },
            True,
            id="malformed",
        ),
        pytest.param(
            401,
            {
                "error": {
                    "code": "unauthorized",
                    "message": "Cursor Agent authentication failed",
                }
            },
            True,
            id="auth",
        ),
        pytest.param(
            404,
            {
                "error": {
                    "code": "model_not_found",
                    "message": "Model cursor-grok-4.6-high was not found.",
                }
            },
            False,
            id="selected-model-unavailable",
        ),
    ],
)
async def test_candidate_loop_advances_only_for_matched_cursor_model_unavailable(  # noqa: PLR0915
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    detail: Any,
    expected_terminal: bool,
) -> None:
    cursor_candidate = {
        "provider": "cursor_agent",
        "model": "cursor_agent/cursor-grok-4.6-high",
        "route_family": "codex_cursor_agent_aiserver_adapter",
    }
    second_candidate = {
        "provider": "xai",
        "model": "xai/grok-4.6",
        "route_family": "codex_responses",
    }
    selections = [
        {
            "candidate": cursor_candidate,
            "lane_key": "cursor_agent_cli",
            "cooldown_key": "cursor_agent:cursor-grok-4.6-high",
            "selection_reason": "first_available",
            "skipped": [],
        },
        {
            "candidate": second_candidate,
            "lane_key": "xai",
            "cooldown_key": "xai:xai/grok-4.6",
            "selection_reason": "next_available",
            "skipped": [],
        },
    ]
    source_exc = ProxyException(
        message=(
            str(detail.get("error", {}).get("message"))
            if isinstance(detail, dict)
            else "Cursor Agent provider returned an empty error response"
        ),
        type=(
            "authentication_error"
            if status_code in {401, 403}
            else "upstream_error"
        ),
        param="model",
        code=status_code,
        headers={"x-cursor-provider-error": "true"},
    )
    source_exc.status_code = status_code
    source_exc.detail = detail
    source_exc.body = detail
    source_exc.attempted_provider_call = True
    source_exc._aawm_provider_returned = True

    request = SimpleNamespace(state=SimpleNamespace())
    selection_calls: list[dict[str, Any]] = []
    provider_calls: list[str] = []
    evidence_calls: list[dict[str, Any]] = []
    publication_plans: list[Any] = []
    exclusion_calls: list[dict[str, Any]] = []
    request_local_cooldown_calls: list[dict[str, Any]] = []
    failure_records: list[dict[str, Any]] = []
    terminal_events: list[dict[str, Any]] = []

    async def _select(**kwargs: Any) -> dict[str, Any]:
        selection_calls.append(kwargs)
        if not selections:
            raise AssertionError("candidate loop selected more than two candidates")
        return selections.pop(0)

    async def _perform(
        *,
        candidate: dict[str, Any],
        candidate_body: dict[str, Any],
    ) -> object:
        provider_calls.append(candidate["provider"])
        if candidate["provider"] == "cursor_agent":
            raise source_exc
        return {"candidate": candidate["model"], "body": candidate_body}

    async def _no_active_cooldown(_key: str) -> tuple[float, str]:
        return 0.0, "memory"

    async def _noop_async(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def _owner_guard(**_kwargs: Any) -> object:
        return SimpleNamespace(
            decision=SimpleNamespace(value="no_session"),
            reservation_token=None,
            held_reservation=False,
            provenance=None,
        )

    async def _capture_publication(*, plan: Any, **_kwargs: Any) -> None:
        publication_plans.append(plan)

    class _Admission:
        async def admit_selected_candidate(self, **_kwargs: Any) -> object:
            return SimpleNamespace(allowed=True, lease=None)

        async def release_provider_lane_admission(self, _lease: object) -> None:
            return None

    session_affinity_seam = SimpleNamespace(
        is_replay_safe_session_owner_redispatch_body=lambda _body: True,
        resolve_canonical_session_identity=lambda *_args, **_kwargs: None,
        get_request_codex_auto_review_parent_session_identity=lambda _request: None,
        build_session_owner_attributes=lambda **_kwargs: {},
        ensure_session_owner_guard_for_request=_owner_guard,
        get_request_session_owner_lease=lambda _request: None,
        finalize_session_owner_lease_on_success=_noop_async,
        finalize_session_owner_lease_on_failure=_noop_async,
    )

    monkeypatch.setattr(candidate_loop, "alias_routing_state", AliasRoutingStateManager())
    monkeypatch.setattr(
        candidate_loop,
        "_session_affinity_mod",
        lambda: session_affinity_seam,
    )
    monkeypatch.setattr(candidate_loop, "_admission_mod", lambda: _Admission())
    monkeypatch.setattr(
        lpe,
        "_record_auto_agent_alias_attempt_started",
        lambda **kwargs: kwargs["prepared_request_body"],
    )
    monkeypatch.setattr(
        lpe,
        "_record_codex_failure_evidence",
        lambda **kwargs: evidence_calls.append(kwargs),
    )
    monkeypatch.setattr(
        lpe,
        "_record_auto_agent_alias_attempt_failure",
        lambda **kwargs: failure_records.append(kwargs),
    )
    monkeypatch.setattr(
        lpe,
        "_emit_auto_agent_alias_no_candidate_event",
        lambda **kwargs: terminal_events.append(kwargs),
    )
    monkeypatch.setattr(
        lpe,
        "_exclude_codex_auto_agent_request_local_candidate_without_cooldown",
        lambda request, **kwargs: exclusion_calls.append(
            {"request": request, **kwargs}
        ),
    )
    monkeypatch.setattr(
        lpe,
        "_apply_request_local_cooldown_from_plan",
        lambda request, **kwargs: request_local_cooldown_calls.append(
            {"request": request, **kwargs}
        ),
    )
    monkeypatch.setattr(
        lpe,
        "_plan_codex_oauth_account_failover",
        lambda *_args, **_kwargs: False,
    )
    monkeypatch.setattr(
        lpe,
        "execute_cooldown_publication_transaction",
        _capture_publication,
    )
    monkeypatch.setattr(
        lpe._codex_failure_evidence_gate,
        "current_decision",
        lambda **_kwargs: SimpleNamespace(should_cool=True, duration_seconds=30.0),
    )

    services = SimpleNamespace(
        select_candidate_fn=_select,
        perform_candidate_request_fn=_perform,
        resolve_cooldown_publication_fn=lpe._resolve_auto_agent_cooldown_publication_plan,
        publish_cooldown_memory_fn=lambda **_kwargs: None,
        persist_cooldown_fn=_noop_async,
        set_session_affinity_fn=_noop_async,
        add_alias_metadata_fn=lambda body, **_kwargs: body,
        raise_redispatch_fn=None,
    )
    route_kwargs = {
        "services": services,
        "alias_family": "codex_auto_agent",
        "alias_model": "work",
        "request": request,
        "prepared_request_body": {"model": "work", "input": "dispatch basic"},
        "max_candidate_attempts": 2,
        "get_active_cooldown_state_fn": _no_active_cooldown,
        "attempts_metadata_key": "codex_auto_agent_attempts",
        "skipped_candidates_metadata_key": "codex_auto_agent_skipped_candidates",
        "no_candidate_detail": "no candidates",
        "log_label": "Codex",
    }

    if expected_terminal:
        with pytest.raises(HTTPException) as caught:
            await candidate_loop.handle_alias_route(**route_kwargs)

        assert caught.value.status_code == status_code
        assert caught.value.detail == detail
        assert caught.value.body == source_exc.body
        assert caught.value.code == source_exc.code
        assert caught.value.headers == source_exc.headers
        assert len(selection_calls) == 1
        assert provider_calls == ["cursor_agent"]
        assert evidence_calls == []
        assert publication_plans == []
        assert len(failure_records) == 1
        terminal_attempt = failure_records[0]["attempt_record"]
        assert terminal_attempt["status"] == "terminal_provider_error_no_cooldown"
        assert terminal_attempt["error_class"] == "provider_terminal_error"
        assert terminal_attempt["cooldown_scope"] == "none"
        assert "cooldown_seconds" not in terminal_attempt
        assert len(terminal_events) == 1
        assert terminal_events[0]["exc"] is caught.value
    else:
        response = await candidate_loop.handle_alias_route(**route_kwargs)

        assert response["candidate"] == second_candidate["model"]
        assert len(selection_calls) == 2
        assert provider_calls == ["cursor_agent", "xai"]
        assert len(evidence_calls) == 1
        assert len(publication_plans) == 1
        assert publication_plans[0].applied_scope == "candidate"
        assert failure_records[0]["attempt_record"]["error_class"] == (
            "candidate_unavailable"
        )

    assert exclusion_calls == []
    assert request_local_cooldown_calls == []
    assert getattr(request.state, "aawm_alias_request_local_excluded_keys", None) is None
    assert getattr(request.state, "aawm_alias_request_local_cooldown_until", None) is None


def test_resolve_failure_plan_classifies_coding_plan_1113_as_terminal_routing() -> None:
    class _InsufficientBalance(Exception):
        def __init__(self) -> None:
            super().__init__("Insufficient balance")
            self.status_code = 429
            self.detail = {
                "error": {
                    "type": "invalid_request_error",
                    "code": 1113,
                    "message": "Insufficient balance",
                }
            }

    exc = _InsufficientBalance()
    candidate = {
        "provider": CODEX_AUTO_AGENT_ZAI_CODING_PLAN_PROVIDER,
        "model": "zai_coding_plan/glm-5.3",
        "route_family": "codex_zai_coding_plan_chat_completions_adapter",
    }
    captured: dict = {}

    def _capture_publication(**kwargs) -> object:
        captured.update(kwargs)
        return lpe._resolve_auto_agent_cooldown_publication_plan(**kwargs)

    plan = candidate_loop._resolve_failure_plan(
        resolve_cooldown_publication_fn=_capture_publication,
        record_codex_failure_evidence_fn=lambda **kwargs: None,
        request=SimpleNamespace(),
        candidate=candidate,
        selection={
            "cooldown_key": f"{CODEX_AUTO_AGENT_ZAI_CODING_PLAN_PROVIDER}:default",
            "lane_key": None,
        },
        attempt_record={},
        exc=exc,
        codex_failure_evidence_alias=None,
        kimi_failure_metadata_fn=lambda exc, candidate=None: None,
        classify_kimi_fn=lambda metadata: None,
        classify_retryable_fn=package.error_signals._classify_codex_auto_agent_retryable_exhaustion,
        grok_quota_fn=lambda exc, candidate=None: False,
        cooldown_seconds_fn=lambda exc, candidate=None, attempted_provider_call=True: 60,
    )

    assert captured["error_class"] == "provider_terminal_error"
    assert plan.applied_scope == "candidate"


@pytest.mark.asyncio
async def test_candidate_loop_non_401_provider_terminal_error_does_not_rotate_account(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/openai_passthrough/v1/responses",
            "headers": [
                (b"user-agent", b"codex-cli/1.0"),
                (b"originator", b"codex_cli_rs"),
            ],
            "query_string": b"",
            "server": ("testserver", 80),
            "client": ("testclient", 123),
            "scheme": "http",
        }
    )
    body = {"model": "basic", "input": "hello", "stream": False}
    candidate = {
        "provider": "openai",
        "model": "gpt-5.3-codex",
        "route_family": "codex_responses",
        "codex_oauth_account_label": "account-test",
        "codex_oauth_account_hash": "hash-account-test",
        "codex_oauth_lane_key": "codex-oauth:test",
        "codex_oauth_credential_affinity": "interchangeable",
    }
    selection = {
        "candidate": candidate,
        "alias_model": "basic",
        "lane_key": "codex-oauth:test",
        "cooldown_key": "codex-oauth:test",
        "selection_reason": "first_choice",
        "skipped": [],
    }
    provider_calls: list[dict[str, Any]] = []
    rotation_calls: list[dict[str, Any]] = []

    class _ProviderTerminalError(HTTPException):
        def __init__(self) -> None:
            super().__init__(
                status_code=403,
                detail={
                    "error": {
                        "message": "provider rejected request",
                        "type": "invalid_request_error",
                        "code": "aawm_auto_agent_failed_responses_payload",
                    }
                },
            )

    async def _select(**_kwargs) -> dict[str, Any]:
        return selection

    async def _perform(
        *,
        candidate: dict[str, Any],
        candidate_body: dict[str, Any],
    ) -> object:
        provider_calls.append(
            {"candidate": dict(candidate), "body": dict(candidate_body)}
        )
        raise _ProviderTerminalError()

    def _plan_account_failover(_request, **kwargs) -> bool:
        rotation_calls.append(kwargs)
        return False

    async def _no_active_cooldown(_key: str) -> tuple[float, str]:
        return 0.0, "memory"

    async def _noop_async(*_args, **_kwargs) -> None:
        return None

    async def _execute_publication(
        *,
        plan,
        publish_cooldown_memory_fn,
        **_kwargs,
    ):
        publish_cooldown_memory_fn(
            keys=plan.memory_keys,
            seconds=plan.duration_seconds,
            allow_ttl_shrink=plan.allow_ttl_shrink,
        )
        return None

    def _publish_cooldown(*, keys, seconds, **_kwargs) -> None:
        for key in keys:
            request.state.__dict__.setdefault("_test_cooldowns", {})[key] = seconds

    class _Admission:
        async def admit_selected_candidate(self, **_kwargs):
            return SimpleNamespace(allowed=True, lease=None)

        async def release_provider_lane_admission(self, _lease):
            return None

    async def _ensure_session_owner_guard(**_kwargs):
        return SimpleNamespace(
            decision=SimpleNamespace(value="no_session"),
            reservation_token=None,
            held_reservation=False,
            provenance=None,
        )

    session_affinity = SimpleNamespace(
        is_replay_safe_session_owner_redispatch_body=lambda _body: False,
        resolve_canonical_session_identity=lambda *_args, **_kwargs: None,
        get_request_codex_auto_review_parent_session_identity=lambda _request: None,
        build_session_owner_attributes=lambda **_kwargs: {},
        ensure_session_owner_guard_for_request=_ensure_session_owner_guard,
        get_request_session_owner_lease=lambda _request: None,
        finalize_session_owner_lease_on_success=_noop_async,
        finalize_session_owner_lease_on_failure=_noop_async,
        get_session_owner_record=lambda **_kwargs: (None, None, None),
        request_has_effective_session_identity=lambda _request: False,
        build_session_owner_provenance=lambda **_kwargs: {},
        reset_released_request_session_owner_guard=lambda _request: False,
        SessionOwnerMutationOutcome=SimpleNamespace(
            CONFLICT="conflict",
            ERROR="error",
            NOT_HELD="not_held",
        ),
    )
    services = SimpleNamespace(
        select_candidate_fn=_select,
        perform_candidate_request_fn=_perform,
        resolve_cooldown_publication_fn=lpe._resolve_auto_agent_cooldown_publication_plan,
        publish_cooldown_memory_fn=_publish_cooldown,
        persist_cooldown_fn=_noop_async,
        set_session_affinity_fn=_noop_async,
        add_alias_metadata_fn=lpe._add_codex_auto_agent_alias_metadata,
        raise_redispatch_fn=lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("non-401 terminal failure must not redispatch")
        ),
    )

    monkeypatch.setattr(
        candidate_loop, "_session_affinity_mod", lambda: session_affinity
    )
    monkeypatch.setattr(candidate_loop, "_admission_mod", lambda: _Admission())
    monkeypatch.setattr(
        lpe,
        "_codex_oauth_candidate_slot",
        lambda candidate: candidate["codex_oauth_account_hash"],
    )
    monkeypatch.setattr(
        lpe, "_plan_codex_oauth_account_failover", _plan_account_failover
    )
    monkeypatch.setattr(
        lpe,
        "_classify_codex_auto_agent_retryable_exhaustion",
        lambda exc, *, candidate=None, attempted_provider_call=True: "provider_terminal_error"
        if getattr(exc, "status_code", None) == 403
        else None,
    )
    monkeypatch.setattr(lpe, "_record_codex_failure_evidence", lambda **_kwargs: None)
    monkeypatch.setattr(
        lpe, "execute_cooldown_publication_transaction", _execute_publication
    )
    monkeypatch.setattr(
        lpe,
        "_persist_auto_agent_alias_audit_only_events_best_effort",
        lambda events, *, request_body=None: None,
    )
    monkeypatch.setattr(
        lpe, "_emit_auto_agent_alias_route_event", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(
        "litellm.proxy.aawm_runtime_error_logging.persist_agent_terminal_error",
        lambda **_kwargs: True,
    )

    with pytest.raises(HTTPException) as caught:
        await candidate_loop.handle_alias_route(
            services,
            alias_family="codex_auto_agent",
            alias_model="basic",
            request=request,
            prepared_request_body=body,
            max_candidate_attempts=1,
            get_active_cooldown_state_fn=_no_active_cooldown,
            attempts_metadata_key="codex_auto_agent_attempts",
            skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
            no_candidate_detail="no candidates",
            log_label="Codex",
        )

    assert len(provider_calls) == 1
    assert len(rotation_calls) == 1
    assert rotation_calls[0]["provider_status_code"] == 403
    assert caught.value.status_code == 502
    assert caught.value.detail["error"]["type"] == "provider_terminal_error"
    assert not hasattr(
        request.state, "aawm_codex_oauth_request_local_failover_context"
    )


def test_resolve_failure_plan_preserves_genuine_quota_transient_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict = {}
    evidence_decision_calls: list[dict] = []

    def _capture_publication(**kwargs) -> object:
        captured.update(kwargs)
        return lpe._resolve_auto_agent_cooldown_publication_plan(**kwargs)

    def _current_decision(*, canonical_alias: str, cooldown_key: str):
        evidence_decision_calls.append(
            {
                "canonical_alias": canonical_alias,
                "cooldown_key": cooldown_key,
            }
        )
        return SimpleNamespace(should_cool=True, duration_seconds=30.0)

    monkeypatch.setattr(
        lpe._codex_failure_evidence_gate,
        "current_decision",
        _current_decision,
    )

    recorded: list[dict] = []

    def _record_failure_evidence(**kwargs) -> None:
        recorded.append(kwargs)

    class _GenuineQuotaTransientError(HTTPException):
        def __init__(self) -> None:
            super().__init__(
                status_code=429,
                detail={
                    "error": {
                        "code": "rate_limit_exceeded",
                        "message": "provider is temporarily rate limited",
                    }
                },
            )

    plan = candidate_loop._resolve_failure_plan(
        resolve_cooldown_publication_fn=_capture_publication,
        record_codex_failure_evidence_fn=_record_failure_evidence,
        request=SimpleNamespace(),
        candidate={"provider": "openai", "model": "supported", "route_family": "codex_responses"},
        selection={"cooldown_key": "openai:supported", "lane_key": "lane-b"},
        attempt_record={"attempted_provider_call": True},
        exc=_GenuineQuotaTransientError(),
        codex_failure_evidence_alias="work",
        kimi_failure_metadata_fn=lambda exc, candidate=None: None,
        classify_kimi_fn=lambda metadata: None,
        classify_retryable_fn=lambda exc, candidate=None, attempted_provider_call=True: "rate_limited",
        grok_quota_fn=lambda exc, candidate=None: True,
        cooldown_seconds_fn=lambda exc, candidate=None, attempted_provider_call=True: 30.0,
    )

    assert captured["error_class"] == "rate_limited"
    assert captured["grok_account_quota_exhausted"] is True
    assert evidence_decision_calls == [
        {"canonical_alias": "work", "cooldown_key": "openai:supported"}
    ]
    assert plan.applied_scope == "candidate"
    assert plan.memory_keys == ("openai:supported",)
    assert plan.durable_keys == ("openai:supported",)
    assert plan.duration_seconds == 30.0
    assert plan.grok_account_quota_exhausted is True
    assert plan.request_local_action is None
    assert len(recorded) == 1
    assert recorded[0]["cooldown_seconds"] is None


def test_classify_codex_fresh_auth_failure_accepts_fresh_generic_401() -> None:
    result = candidate_loop._classify_codex_fresh_auth_failure(
        HTTPException(status_code=401, detail="generic provider auth failure"),
        candidate={
            "provider": "openai",
            "model": "gpt-5.5",
            "route_family": "codex_responses",
        },
        selection={"cooldown_key": "openai:default"},
        is_codex_alias=True,
        has_continuation_state=False,
        has_previous_response_id=False,
        attempted_provider_call=True,
    )

    assert result == "provider_terminal_error"


@pytest.mark.parametrize(
    (
        "status_code",
        "detail",
        "has_continuation_state",
        "has_previous_response_id",
        "has_account_bound_state",
        "attempted_provider_call",
    ),
    [
        pytest.param(
            401,
            "generic provider auth failure",
            True,
            False,
            False,
            True,
            id="continuation-state",
        ),
        pytest.param(
            401,
            "generic provider auth failure",
            False,
            True,
            False,
            True,
            id="previous-response-id",
        ),
        pytest.param(
            401,
            "generic provider auth failure",
            False,
            False,
            True,
            True,
            id="account-bound-state",
        ),
        pytest.param(
            401,
            "generic provider auth failure",
            False,
            False,
            False,
            False,
            id="provider-call-not-attempted",
        ),
        pytest.param(
            403,
            "generic provider auth failure",
            False,
            False,
            False,
            True,
            id="non-401",
        ),
        pytest.param(
            401,
            {"error": {"code": "token_invalidated"}},
            False,
            False,
            False,
            True,
            id="direct-codex-token-invalidated",
        ),
    ],
)
def test_classify_codex_fresh_auth_failure_rejects_non_fresh_or_direct_token_invalidated(
    status_code: int,
    detail: object,
    has_continuation_state: bool,
    has_previous_response_id: bool,
    has_account_bound_state: bool,
    attempted_provider_call: bool,
) -> None:
    result = candidate_loop._classify_codex_fresh_auth_failure(
        HTTPException(status_code=status_code, detail=detail),
        candidate={
            "provider": "openai",
            "model": "gpt-5.5",
            "route_family": "codex_responses",
        },
        selection={
            "cooldown_key": "openai:default",
            "has_account_bound_state": has_account_bound_state,
        },
        is_codex_alias=True,
        has_continuation_state=has_continuation_state,
        has_previous_response_id=has_previous_response_id,
        attempted_provider_call=attempted_provider_call,
    )

    assert result is None


def test_resolve_failure_plan_uses_fresh_auth_after_normal_classifiers_return_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    normal_calls: list[str] = []

    def _normal_classifier(name: str):
        def _classify(*args, **kwargs):
            normal_calls.append(name)
            return None

        return _classify

    monkeypatch.setattr(
        candidate_loop,
        "_classify_codex_cohere_candidate_failure",
        _normal_classifier("cohere"),
    )
    monkeypatch.setattr(
        candidate_loop,
        "_classify_codex_zai_coding_plan_candidate_failure",
        _normal_classifier("zai"),
    )

    captured: dict = {}

    def _capture_publication(**kwargs) -> SimpleNamespace:
        captured.update(kwargs)
        return SimpleNamespace(**kwargs)

    plan = candidate_loop._resolve_failure_plan(
        resolve_cooldown_publication_fn=_capture_publication,
        record_codex_failure_evidence_fn=lambda **kwargs: None,
        request=SimpleNamespace(),
        candidate={
            "provider": "openai",
            "model": "gpt-5.5",
            "route_family": "codex_responses",
        },
        selection={"cooldown_key": "openai:default", "lane_key": None},
        attempt_record={},
        exc=HTTPException(status_code=401, detail="generic provider auth failure"),
        codex_failure_evidence_alias="work",
        kimi_failure_metadata_fn=lambda exc, candidate=None: None,
        classify_kimi_fn=_normal_classifier("kimi"),
        classify_retryable_fn=_normal_classifier("retryable"),
        grok_quota_fn=lambda exc, candidate=None: False,
        cooldown_seconds_fn=lambda exc, candidate=None, attempted_provider_call=True: 60,
        fresh_codex_auth_error_class="provider_terminal_error",
    )

    assert normal_calls == ["kimi", "cohere", "zai", "retryable"]
    assert captured["error_class"] == "provider_terminal_error"
    assert plan.error_class == "provider_terminal_error"


class _IneligibleCandidateError(HTTPException):
    def __init__(self) -> None:
        super().__init__(
            status_code=503,
            detail={
                "error": {
                    "code": "aawm_codex_auto_agent_candidate_ineligible",
                }
            },
        )
        self.candidate_status = "ineligible"
        self.ineligibility_reason = "unsupported"


def test_resolve_failure_plan_ineligible_short_circuits_evidence_and_publication() -> None:
    captured: dict = {}

    def _capture_publication(**kwargs) -> SimpleNamespace:
        captured.update(kwargs)
        return SimpleNamespace(**kwargs)

    plan = candidate_loop._resolve_failure_plan(
        resolve_cooldown_publication_fn=_capture_publication,
        record_codex_failure_evidence_fn=lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("codex failure evidence must not be recorded")
        ),
        request=SimpleNamespace(),
        candidate={"provider": "openai", "model": "unsupported", "route_family": "codex_responses"},
        selection={"cooldown_key": "openai:unsupported", "lane_key": None},
        attempt_record={},
        exc=_IneligibleCandidateError(),
        codex_failure_evidence_alias="work",
        kimi_failure_metadata_fn=lambda exc, candidate=None: (_ for _ in ()).throw(
            AssertionError("classification must short-circuit")
        ),
        classify_kimi_fn=lambda metadata: (_ for _ in ()).throw(
            AssertionError("classification must short-circuit")
        ),
        classify_retryable_fn=lambda exc, candidate=None, attempted_provider_call=True: (_ for _ in ()).throw(
            AssertionError("classification must short-circuit")
        ),
        grok_quota_fn=lambda exc, candidate=None: (_ for _ in ()).throw(
            AssertionError("quota classification must not run")
        ),
        cooldown_seconds_fn=lambda exc, candidate=None, attempted_provider_call=True: (_ for _ in ()).throw(
            AssertionError("cooldown seconds must not run")
        ),
    )

    assert captured == {}
    assert plan.memory_keys == ()
    assert plan.durable_keys == ()
    assert plan.duration_seconds == 0.0
    assert plan.applied_scope == "none"
    assert plan.request_local_action is None
    assert plan.grok_account_quota_exhausted is False
    assert plan.kimi_failure_metadata is None
    assert plan.allow_ttl_shrink is False


@pytest.mark.asyncio
async def test_candidate_loop_skips_preflight_cooldown_without_recording_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/openai_passthrough/v1/responses",
            "headers": [(b"user-agent", b"codex-cli/1.0")],
            "query_string": b"",
            "server": ("testserver", 80),
            "client": ("testclient", 123),
            "scheme": "http",
        }
    )
    body = {"model": "basic", "input": "hello", "stream": False}
    selections = [
        {
            "candidate": {
                "provider": "openai",
                "model": "cooling-down",
                "route_family": "codex_responses",
            },
            "lane_key": "lane-cooling-down",
            "cooldown_key": "openai:cooling-down",
            "selection_reason": "first_available",
            "skipped": [],
        },
        {
            "candidate": {
                "provider": "openai",
                "model": "egress",
                "route_family": "codex_responses",
            },
            "lane_key": "lane-egress",
            "cooldown_key": "openai:egress",
            "selection_reason": "first_available",
            "skipped": [],
        },
    ]
    provider_calls: list[str] = []
    metadata_attempts: list[list[dict[str, Any]]] = []

    async def _select(**_kwargs: Any) -> dict[str, Any]:
        return selections.pop(0)

    async def _active_cooldown(key: str) -> tuple[float, str]:
        return (12.0, "memory") if key == "openai:cooling-down" else (0.0, "memory")

    async def _perform(
        *,
        candidate: dict[str, Any],
        candidate_body: dict[str, Any],
    ) -> object:
        provider_calls.append(candidate["model"])
        return {"candidate": candidate["model"], "body": candidate_body}

    async def _noop_async(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(candidate_loop, "alias_routing_state", AliasRoutingStateManager())

    def _add_alias_metadata(body: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        metadata_attempts.append(kwargs["attempts"])
        return body

    services = SimpleNamespace(
        select_candidate_fn=_select,
        perform_candidate_request_fn=_perform,
        resolve_cooldown_publication_fn=None,
        publish_cooldown_memory_fn=None,
        persist_cooldown_fn=None,
        set_session_affinity_fn=_noop_async,
        add_alias_metadata_fn=_add_alias_metadata,
        raise_redispatch_fn=None,
    )

    response = await candidate_loop.handle_alias_route(
        services,
        alias_family="codex_auto_agent",
        alias_model="basic",
        request=request,
        prepared_request_body=body,
        max_candidate_attempts=2,
        get_active_cooldown_state_fn=_active_cooldown,
        attempts_metadata_key="attempts",
        skipped_candidates_metadata_key="skipped",
        no_candidate_detail="no candidates",
        log_label="Codex",
    )

    assert response["candidate"] == "egress"
    assert provider_calls == ["egress"]
    assert metadata_attempts
    attempts = metadata_attempts[-1]
    assert all(captured is attempts for captured in metadata_attempts)
    assert [attempt["model"] for attempt in attempts] == ["egress"]
    assert attempts[0]["attempted_provider_call"] is True


@pytest.mark.asyncio
async def test_candidate_loop_metadata_failure_does_not_record_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/openai_passthrough/v1/responses",
            "headers": [(b"user-agent", b"codex-cli/1.0")],
            "query_string": b"",
            "server": ("testserver", 80),
            "client": ("testclient", 123),
            "scheme": "http",
        }
    )
    captured_attempts: list[list[dict[str, Any]]] = []
    provider_calls: list[str] = []

    async def _select(**_kwargs: Any) -> dict[str, Any]:
        return {
            "candidate": {
                "provider": "openai",
                "model": "metadata-failure",
                "route_family": "codex_responses",
            },
            "lane_key": "lane-metadata-failure",
            "cooldown_key": "openai:metadata-failure",
            "selection_reason": "first_available",
            "skipped": [],
        }

    async def _perform(
        *,
        candidate: dict[str, Any],
        candidate_body: dict[str, Any],
    ) -> object:
        provider_calls.append(candidate["model"])
        return candidate_body

    async def _no_active_cooldown(_key: str) -> tuple[float, str]:
        return 0.0, "memory"

    async def _noop_async(*_args: Any, **_kwargs: Any) -> None:
        return None

    def _fail_attempt_start(**kwargs: Any) -> dict[str, Any]:
        captured_attempts.append(kwargs["attempts"])
        raise asyncio.CancelledError

    monkeypatch.setattr(candidate_loop, "alias_routing_state", AliasRoutingStateManager())
    monkeypatch.setattr(
        lpe,
        "_record_auto_agent_alias_attempt_started",
        _fail_attempt_start,
    )
    services = SimpleNamespace(
        select_candidate_fn=_select,
        perform_candidate_request_fn=_perform,
        resolve_cooldown_publication_fn=None,
        publish_cooldown_memory_fn=None,
        persist_cooldown_fn=None,
        set_session_affinity_fn=_noop_async,
        add_alias_metadata_fn=lambda body, **_kwargs: body,
        raise_redispatch_fn=None,
    )

    with pytest.raises(asyncio.CancelledError):
        await candidate_loop.handle_alias_route(
            services,
            alias_family="codex_auto_agent",
            alias_model="basic",
            request=request,
            prepared_request_body={"model": "basic", "input": "hello"},
            max_candidate_attempts=1,
            get_active_cooldown_state_fn=_no_active_cooldown,
            attempts_metadata_key="attempts",
            skipped_candidates_metadata_key="skipped",
            no_candidate_detail="no candidates",
            log_label="Codex",
        )

    assert provider_calls == []
    assert captured_attempts == [[]]


@pytest.mark.asyncio
async def test_candidate_loop_lease_wrapper_failure_does_not_record_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/openai_passthrough/v1/responses",
            "headers": [(b"user-agent", b"codex-cli/1.0")],
            "query_string": b"",
            "server": ("testserver", 80),
            "client": ("testclient", 123),
            "scheme": "http",
        }
    )
    metadata_attempts: list[list[dict[str, Any]]] = []
    provider_calls: list[str] = []

    async def _select(**_kwargs: Any) -> dict[str, Any]:
        return {
            "candidate": {
                "provider": "openai",
                "model": "lease-failure",
                "route_family": "codex_responses",
            },
            "lane_key": "lane-lease-failure",
            "cooldown_key": "openai:lease-failure",
            "selection_reason": "first_available",
            "skipped": [],
        }

    async def _perform(
        *,
        candidate: dict[str, Any],
        candidate_body: dict[str, Any],
    ) -> object:
        provider_calls.append(candidate["model"])
        return candidate_body

    async def _no_active_cooldown(_key: str) -> tuple[float, str]:
        return 0.0, "memory"

    async def _noop_async(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def _fail_before_callback(
        _lease: object,
        _callback: object,
    ) -> object:
        raise asyncio.CancelledError

    def _add_alias_metadata(body: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        metadata_attempts.append(kwargs["attempts"])
        return body

    monkeypatch.setattr(candidate_loop, "alias_routing_state", AliasRoutingStateManager())
    monkeypatch.setattr(
        session_affinity,
        "run_with_session_owner_lease_renewal",
        _fail_before_callback,
    )
    services = SimpleNamespace(
        select_candidate_fn=_select,
        perform_candidate_request_fn=_perform,
        resolve_cooldown_publication_fn=None,
        publish_cooldown_memory_fn=None,
        persist_cooldown_fn=None,
        set_session_affinity_fn=_noop_async,
        add_alias_metadata_fn=_add_alias_metadata,
        raise_redispatch_fn=None,
    )

    with pytest.raises(asyncio.CancelledError):
        await candidate_loop.handle_alias_route(
            services,
            alias_family="codex_auto_agent",
            alias_model="basic",
            request=request,
            prepared_request_body={"model": "basic", "input": "hello"},
            max_candidate_attempts=1,
            get_active_cooldown_state_fn=_no_active_cooldown,
            attempts_metadata_key="attempts",
            skipped_candidates_metadata_key="skipped",
            no_candidate_detail="no candidates",
            log_label="Codex",
        )

    assert provider_calls == []
    assert metadata_attempts == [[]]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "alias_model",
    ("aawm-test", "codex-auto-review", "auto-review"),
)
async def test_candidate_loop_ineligible_falls_through_without_request_local_state(  # noqa: PLR0915
    monkeypatch: pytest.MonkeyPatch,
    alias_model: str,
) -> None:
    request = SimpleNamespace(state=SimpleNamespace())
    alias_routing_state = AliasRoutingStateManager()
    monkeypatch.setattr(
        candidate_loop,
        "alias_routing_state",
        alias_routing_state,
    )
    selections = [
        {
            "candidate": {
                "provider": "openai",
                "model": "unsupported",
                "route_family": "codex_responses",
            },
            "lane_key": "lane-a",
            "cooldown_key": "openai:unsupported",
            "selection_reason": "first_available",
        },
        {
            "candidate": {
                "provider": "openai",
                "model": "supported",
                "route_family": "codex_responses",
            },
            "lane_key": "lane-b",
            "cooldown_key": "openai:supported",
            "selection_reason": "first_available",
            "skipped": [],
        },
    ]
    provider_calls: list[str] = []
    provider_attempt_snapshots: list[list[tuple[str, bool]]] = []
    selection_kwargs: list[dict] = []
    replay_safety_results: list[
        session_affinity.SessionOwnerReplaySafetyResult
    ] = []
    original_classifier = (
        session_affinity.classify_session_owner_replay_safety_body
    )

    def _classify_replay_safety(
        request_body: dict,
    ) -> session_affinity.SessionOwnerReplaySafetyResult:
        result = original_classifier(request_body)
        replay_safety_results.append(result)
        return result

    monkeypatch.setattr(
        session_affinity,
        "classify_session_owner_replay_safety_body",
        _classify_replay_safety,
    )

    async def _perform_candidate(
        *,
        candidate: dict,
        candidate_body: dict,
    ) -> object:
        provider_calls.append(candidate["model"])
        provider_attempt_snapshots.append(
            [
                (attempt["model"], attempt["attempted_provider_call"])
                for attempt in request.state.aawm_alias_request_outcome["attempts"]
            ]
        )
        if candidate["model"] == "unsupported":
            raise _IneligibleCandidateError()
        return {"candidate": candidate["model"], "body": candidate_body}

    async def _select(**kwargs) -> dict:
        if not selections:
            raise AssertionError("selection called more than twice")
        selection_kwargs.append(kwargs)
        return selections.pop(0)

    async def _no_active_cooldown(_cooldown_key: str) -> tuple[float, str]:
        return 0.0, "memory"

    async def _set_session_affinity(*_args, **_kwargs) -> None:
        return None

    metadata_attempts: list[list[dict]] = []

    def _add_alias_metadata(body: dict, **kwargs) -> dict:
        metadata_attempts.append(kwargs["attempts"])
        return body

    services = SimpleNamespace(
        select_candidate_fn=_select,
        perform_candidate_request_fn=_perform_candidate,
        resolve_cooldown_publication_fn=lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("ineligible path must not resolve publication")
        ),
        publish_cooldown_memory_fn=lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("ineligible path must not publish cooldown memory")
        ),
        persist_cooldown_fn=lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("ineligible path must not persist cooldown")
        ),
        set_session_affinity_fn=_set_session_affinity,
        add_alias_metadata_fn=_add_alias_metadata,
        raise_redispatch_fn=lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("ineligible path must not signal redispatch")
        ),
    )

    def _fail_noop(_name: str):
        def _noop(*_args, **_kwargs):
            raise AssertionError(f"{_name} must not run")

        return _noop

    def _no_account_failover(*_args, **_kwargs) -> bool:
        return False

    for name in (
        "_record_codex_failure_evidence",
        "_exclude_codex_auto_agent_request_local_candidate_without_cooldown",
        "_apply_request_local_cooldown_from_plan",
    ):
        monkeypatch.setattr(lpe, name, _fail_noop(name))

    monkeypatch.setattr(
        lpe,
        "_plan_codex_oauth_account_failover",
        _no_account_failover,
    )
    prepared_request_body = (
        {
            "model": alias_model,
            "input": [
                {
                    "type": "reasoning",
                    "id": "rs_adapter_carried_reasoning",
                    "summary": None,
                    "encrypted_content": None,
                    "content": None,
                    "internal_chat_message_metadata_passthrough": {
                        "turn_id": "turn-adapter-item",
                    },
                }
            ],
        }
        if alias_model in {"codex-auto-review", "auto-review"}
        else {}
    )
    response = await candidate_loop.handle_alias_route(
        services,
        alias_family="codex",
        alias_model=alias_model,
        request=request,
        prepared_request_body=prepared_request_body,
        max_candidate_attempts=2,
        get_active_cooldown_state_fn=_no_active_cooldown,
        attempts_metadata_key="attempts",
        skipped_candidates_metadata_key="skipped",
        no_candidate_detail="no candidates",
        log_label="test",
    )

    assert response["candidate"] == "supported"
    assert provider_calls == ["unsupported", "supported"]
    assert provider_attempt_snapshots == [
        [("unsupported", True)],
        [("unsupported", True), ("supported", True)],
    ]
    assert selection_kwargs[0]["excluded_candidate_keys"] == frozenset()
    assert selection_kwargs[1]["excluded_candidate_keys"] == frozenset(
        {"openai:unsupported"}
    )
    assert len(replay_safety_results) == 1
    if alias_model in {"codex-auto-review", "auto-review"}:
        assert replay_safety_results[0].safe is True
        assert selection_kwargs[0]["_replay_safety"] is replay_safety_results[0]
        assert selection_kwargs[1]["_replay_safety"] is replay_safety_results[0]
    else:
        assert "_replay_safety" not in selection_kwargs[0]
        assert "_replay_safety" not in selection_kwargs[1]
    assert metadata_attempts
    assert all(captured is metadata_attempts[0] for captured in metadata_attempts)
    attempts = metadata_attempts[-1]
    assert len(attempts) == 2
    assert attempts[0]["status"] == "candidate_ineligible_no_cooldown"
    assert attempts[0]["error_class"] == "candidate_deterministically_ineligible"
    assert attempts[0]["cooldown_scope"] == "none"
    assert attempts[0]["candidate_status"] == "ineligible"
    assert attempts[0]["ineligibility_reason"] == "unsupported"
    assert "cooldown_seconds" not in attempts[0]
    assert getattr(
        request.state,
        "aawm_alias_request_local_excluded_keys",
        None,
    ) is None
    assert getattr(
        request.state,
        "aawm_alias_request_local_cooldown_until",
        None,
    ) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "with_provider_item_reference",
    [False, True],
    ids=["fresh-falls-through", "provider-item-reference-stays-terminal"],
)
async def test_candidate_loop_nous_credential_preflight_uses_eligible_alias_fallback(  # noqa: PLR0915
    monkeypatch: pytest.MonkeyPatch,
    with_provider_item_reference: bool,
) -> None:
    request = SimpleNamespace(state=SimpleNamespace())
    alias_routing_state = AliasRoutingStateManager()
    monkeypatch.setattr(
        candidate_loop,
        "alias_routing_state",
        alias_routing_state,
    )
    nous_candidate = {
        "provider": "nous",
        "model": "nous/hermes-3",
        "route_family": "codex_nous_chat_completions_adapter",
    }
    fallback_candidate = {
        "provider": "openrouter",
        "model": "openrouter/fallback",
        "route_family": "codex_openrouter_responses_adapter",
    }
    selections = [
        {
            "candidate": nous_candidate,
            "lane_key": "nous",
            "cooldown_key": "nous:hermes-3",
            "selection_reason": "first_available",
            "request_mode": "fresh",
        },
    ]
    if not with_provider_item_reference:
        selections.append(
            {
                "candidate": fallback_candidate,
                "lane_key": "openrouter",
                "cooldown_key": "openrouter:fallback",
                "selection_reason": "first_available",
                "skipped": [],
                "request_mode": "fresh",
            }
        )
    preflight_error = ProxyException(
        message="Nous credential preflight failed.",
        type="invalid_request_error",
        param="model",
        code=400,
    )
    preflight_error.status_code = 400
    preflight_error.failure_phase = "credential_file_missing"
    preflight_error.attempted_provider_call = False
    preflight_error.provider_cooldown = False
    preflight_error.provider_attempt_charge = False
    preflight_error.detail = {
        "error": {
            "message": "Nous credential preflight failed.",
            "type": "invalid_request_error",
            "code": "nous_credential_preflight",
            "phase": "credential_file_missing",
            "attempted_provider_call": False,
        }
    }
    provider_calls: list[str] = []
    selection_kwargs: list[dict[str, Any]] = []
    metadata_attempts: list[list[dict[str, Any]]] = []
    publication_calls: list[dict[str, Any]] = []
    evidence_calls: list[dict[str, Any]] = []

    async def _select(**kwargs: Any) -> dict[str, Any]:
        selection_kwargs.append(kwargs)
        if not selections:
            raise AssertionError("selection called more than twice")
        return selections.pop(0)

    async def _perform_candidate(
        *,
        candidate: dict[str, Any],
        candidate_body: dict[str, Any],
    ) -> object:
        provider_calls.append(str(candidate.get("provider")))
        if candidate.get("provider") == "nous":
            raise preflight_error
        return {"candidate": candidate["model"], "body": candidate_body}

    async def _no_active_cooldown(_cooldown_key: str) -> tuple[float, str]:
        return 0.0, "memory"

    async def _set_session_affinity(*_args: Any, **_kwargs: Any) -> None:
        return None

    def _add_alias_metadata(body: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
        metadata_attempts.append(kwargs["attempts"])
        return body

    services = SimpleNamespace(
        select_candidate_fn=_select,
        perform_candidate_request_fn=_perform_candidate,
        resolve_cooldown_publication_fn=lambda **kwargs: (
            publication_calls.append(kwargs)
            or candidate_loop.CooldownPublicationPlan(
                memory_keys=("nous:hermes-3",),
                duration_seconds=60.0,
                applied_scope="candidate",
            )
        ),
        publish_cooldown_memory_fn=lambda **kwargs: publication_calls.append(kwargs),
        persist_cooldown_fn=lambda **kwargs: publication_calls.append(kwargs),
        set_session_affinity_fn=_set_session_affinity,
        add_alias_metadata_fn=_add_alias_metadata,
        raise_redispatch_fn=None,
    )

    monkeypatch.setattr(
        lpe,
        "_record_codex_failure_evidence",
        lambda **kwargs: evidence_calls.append(kwargs),
    )
    monkeypatch.setattr(
        lpe,
        "_plan_codex_oauth_account_failover",
        lambda *_args, **_kwargs: False,
    )

    prepared_request_body: dict[str, Any] = {
        "model": "basic",
        "input": "hello",
        "stream": False,
    }
    if with_provider_item_reference:
        prepared_request_body["input"] = [
            {
                "type": "message",
                "role": "user",
                "content": "hello",
                "provider_item_id": "resp_provider_item",
            }
        ]
    route = candidate_loop.handle_alias_route(
        services,
        alias_family="codex_auto_agent",
        alias_model="basic",
        request=request,
        prepared_request_body=prepared_request_body,
        max_candidate_attempts=2,
        get_active_cooldown_state_fn=_no_active_cooldown,
        attempts_metadata_key="codex_auto_agent_attempts",
        skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
        no_candidate_detail="no candidates",
        log_label="Codex",
    )

    if with_provider_item_reference:
        try:
            await route
        except ProxyException as exc:
            assert exc.status_code == 400
            assert exc.detail["error"]["code"] == "nous_credential_preflight"
        else:
            pytest.fail(
                "provider item reference unexpectedly fell through: "
                f"providers={provider_calls}, selections={len(selection_kwargs)}"
            )
        assert provider_calls == ["nous"]
        assert len(selection_kwargs) == 1
        return

    response = await route
    assert response["candidate"] == fallback_candidate["model"]
    assert provider_calls == ["nous", "openrouter"]
    assert selection_kwargs[0]["excluded_candidate_keys"] == frozenset()
    assert selection_kwargs[1]["excluded_candidate_keys"] == frozenset(
        {"nous:hermes-3"}
    )
    assert metadata_attempts
    attempts = metadata_attempts[-1]
    assert len(attempts) == 2
    nous_attempt = attempts[0]
    assert nous_attempt["status"] == "candidate_ineligible_no_cooldown"
    assert nous_attempt["error_class"] == "candidate_deterministically_ineligible"
    assert nous_attempt["error_code"] == "nous_credential_preflight"
    assert nous_attempt["failure_phase"] == "credential_file_missing"
    assert nous_attempt["attempted_provider_call"] is False
    assert nous_attempt["provider_cooldown"] is False
    assert nous_attempt["provider_attempt_charge"] is False
    assert nous_attempt["provider_attempt_budget_refunded"] is True
    assert nous_attempt["cooldown_scope"] == "none"
    assert "cooldown_seconds" not in nous_attempt
    assert publication_calls == []
    assert evidence_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("non_capacity_terminal", [False, True])
async def test_candidate_loop_capacity_retries_use_one_request_coordinator(  # noqa: PLR0915
    monkeypatch: pytest.MonkeyPatch,
    non_capacity_terminal: bool,
) -> None:
    monkeypatch.setenv("AAWM_LITELLM_ENVIRONMENT", "litellm-alpha")
    namespace = "openai-054-driver-test"
    monkeypatch.setenv("AAWM_ALIAS_ROUTING_STATE_NAMESPACE", namespace)
    target_url = "https://chatgpt.com/backend-api/codex/responses"
    monkeypatch.setattr(
        lpe,
        "_codex_oauth_responses_target_url",
        lambda: target_url,
    )
    monkeypatch.setattr(
        pre_commit_retry_module,
        "_resolve_redis_for_capacity_wakeup",
        lambda: None,
    )

    request = SimpleNamespace(
        state=SimpleNamespace(),
        url=SimpleNamespace(path="/openai_passthrough/v1/responses"),
    )

    async def _is_disconnected() -> bool:
        return False

    request.is_disconnected = _is_disconnected

    candidate = {
        "provider": "openai",
        "model": "gpt-5.4-codex",
        "route_family": "codex_responses",
        "codex_oauth_account_hash": "acct1-hash",
        "codex_oauth_lane_key": "codex-oauth:test",
        "codex_oauth_credential_affinity": "interchangeable",
    }
    target_identity = _build_openai_capacity_target_identity(
        provider="openai",
        model=candidate["model"],
        upstream_url=target_url,
    )
    selection_calls: list[dict[str, Any]] = []
    provider_calls: list[str] = []
    waits: list[float] = []
    reentry_snapshots: list[tuple[bool, float, float]] = []
    failure_records: list[dict[str, Any]] = []
    wait_metadata: list[dict[str, Any]] = []
    retry_logs: list[Any] = []
    terminal_logs: list[dict[str, Any]] = []
    success_response = SimpleNamespace(status_code=201)
    terminal_failure = HTTPException(status_code=401, detail="Invalid credential")
    setattr(terminal_failure, "error_class", "provider_terminal_error")

    async def _select(**kwargs: Any) -> dict[str, Any]:
        selection_calls.append(kwargs)
        return {
            "candidate": dict(candidate),
            "lane_key": "codex-oauth:test",
            "cooldown_key": "openai:gpt-5.4-codex",
            "selection_reason": "first_available",
            "skipped": [],
        }

    async def _perform(
        *,
        candidate: dict[str, Any],
        candidate_body: dict[str, Any],
    ) -> object:
        del candidate_body
        provider_calls.append(candidate["model"])
        coordinator = request.state.aawm_openai_capacity_retry
        reentered = get_or_create_openai_alpha_capacity_retry_coordinator(
            request,
            target_identity=target_identity,
            namespace=namespace,
        )
        reentry_snapshots.append(
            (
                reentered is coordinator,
                coordinator._start_monotonic,
                coordinator.deadline_seconds,
            )
        )
        if len(provider_calls) <= 2:
            raise ResponsesStreamPreCommitFailure(
                error_class="server_overloaded",
                classification="transient_capacity",
                retryable=True,
                message="overloaded",
                status_code=502,
            )
        if non_capacity_terminal:
            raise terminal_failure
        return success_response

    async def _no_active_cooldown(_key: str) -> tuple[float, str]:
        return 0.0, "memory"

    async def _noop_async(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def _sleep_with_wakeup(
        _coordinator: object,
        wait_seconds: float,
        **metadata: Any,
    ) -> str:
        waits.append(wait_seconds)
        wait_metadata.append(metadata)
        return "timer"

    class _Admission:
        async def admit_selected_candidate(self, **_kwargs: Any) -> object:
            return SimpleNamespace(allowed=True, lease=None)

        async def release_provider_lane_admission(self, _lease: object) -> None:
            return None

    session_affinity_seam = _session_owner_no_redis_seam()
    session_affinity_seam.is_replay_safe_session_owner_redispatch_body = (
        lambda _body: True
    )
    session_affinity_seam.classify_session_owner_replay_safety_body = (
        lambda _body: SimpleNamespace(safe=True)
    )

    monkeypatch.setattr(candidate_loop, "alias_routing_state", AliasRoutingStateManager())
    monkeypatch.setattr(
        candidate_loop,
        "_session_affinity_mod",
        lambda: session_affinity_seam,
    )
    monkeypatch.setattr(candidate_loop, "_admission_mod", lambda: _Admission())
    monkeypatch.setattr(
        pre_commit_retry_module.OpenAIAlphaCapacityRetryCoordinator,
        "sleep_with_wakeup",
        _sleep_with_wakeup,
    )
    monkeypatch.setattr(
        pre_commit_retry_module, "_emit_capacity_retry_log", retry_logs.append
    )
    monkeypatch.setattr(
        pre_commit_retry_module,
        "_emit_openai_capacity_terminal_log",
        lambda **kwargs: terminal_logs.append(kwargs),
    )
    monkeypatch.setattr(
        lpe,
        "_emit_auto_agent_alias_no_candidate_event",
        lambda **_kwargs: None,
    )
    monkeypatch.setattr(
        lpe,
        "_record_auto_agent_alias_attempt_started",
        lambda **kwargs: kwargs["prepared_request_body"],
    )
    monkeypatch.setattr(
        lpe,
        "_record_auto_agent_alias_attempt_failure",
        lambda **kwargs: failure_records.append(kwargs),
    )
    monkeypatch.setattr(
        lpe,
        "_record_auto_agent_alias_attempt_success",
        lambda **kwargs: kwargs["attempt_record"],
    )
    monkeypatch.setattr(
        lpe,
        "_record_codex_failure_evidence",
        lambda **_kwargs: None,
    )
    monkeypatch.setattr(
        lpe,
        "_classify_codex_auto_agent_retryable_exhaustion",
        lambda exc, **_kwargs: getattr(exc, "error_class", None),
    )
    monkeypatch.setattr(
        lpe,
        "_plan_codex_oauth_account_failover",
        lambda *_args, **_kwargs: False,
    )

    services = SimpleNamespace(
        select_candidate_fn=_select,
        perform_candidate_request_fn=_perform,
        resolve_cooldown_publication_fn=lpe._resolve_auto_agent_cooldown_publication_plan,
        publish_cooldown_memory_fn=lambda **_kwargs: None,
        persist_cooldown_fn=_noop_async,
        set_session_affinity_fn=_noop_async,
        add_alias_metadata_fn=lambda body, **_kwargs: body,
        raise_redispatch_fn=None,
    )

    with pytest.raises(HTTPException) if non_capacity_terminal else nullcontext():
        response = await candidate_loop.handle_alias_route(
            services,
            alias_family="codex_auto_agent",
            alias_model="work",
            request=request,
            prepared_request_body={"model": "work", "input": "dispatch basic"},
            max_candidate_attempts=1,
            get_active_cooldown_state_fn=_no_active_cooldown,
            attempts_metadata_key="codex_auto_agent_attempts",
            skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
            no_candidate_detail="no candidates",
            log_label="Codex",
        )

    coordinator = request.state.aawm_openai_capacity_retry
    if not non_capacity_terminal:
        assert response is success_response
    assert provider_calls == ["gpt-5.4-codex"] * 3
    assert waits == [30.0, 60.0]
    assert wait_metadata == [
        {"error_class": "server_overloaded", "status_code": 502},
    ] * 2
    assert [(entry.error_class, entry.status_code) for entry in retry_logs] == [
        ("server_overloaded", 502),
    ] * 2
    assert len(terminal_logs) == 1
    assert terminal_logs[0]["terminal_reason"] == (
        "non_capacity_error" if non_capacity_terminal else "success"
    )
    assert terminal_logs[0]["error_class"] == (
        "provider_terminal_error" if non_capacity_terminal else "success"
    )
    assert terminal_logs[0]["status_code"] == (
        401 if non_capacity_terminal else 201
    )
    assert len(failure_records) == (3 if non_capacity_terminal else 2)
    assert len(selection_calls) == 1
    assert coordinator.retry_count == 2
    assert coordinator.target_identity == target_identity
    assert coordinator.deadline_seconds == 7200.0
    assert all(snapshot[0] for snapshot in reentry_snapshots)
    assert len({snapshot[1] for snapshot in reentry_snapshots}) == 1
    assert {snapshot[2] for snapshot in reentry_snapshots} == {7200.0}


@pytest.mark.asyncio
@pytest.mark.parametrize("expiry_mode", ["planner_deadline", "in_flight"])
@pytest.mark.parametrize(
    "failure_kind", ["sse", "raw_http", "wrapped_json_bytes", "wrapped_text_bytes"]
)
async def test_candidate_loop_capacity_expiry_preserves_upstream_failure(  # noqa: PLR0915
    expiry_mode: str,
    failure_kind: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx
    from unittest.mock import AsyncMock, MagicMock, patch

    from fastapi.exception_handlers import http_exception_handler
    from litellm.proxy._types import ProxyException
    from litellm.proxy.pass_through_endpoints import pass_through_endpoints as pte

    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        _PassthroughHiddenRetryBudgetTimeout,
    )

    monkeypatch.setenv("AAWM_LITELLM_ENVIRONMENT", "litellm-alpha")
    monkeypatch.setenv("AAWM_ALIAS_ROUTING_STATE_NAMESPACE", "openai-054-expiry-test")
    target_url = "https://chatgpt.com/backend-api/codex/responses"
    monkeypatch.setattr(
        lpe,
        "_codex_oauth_responses_target_url",
        lambda: target_url,
    )

    request = SimpleNamespace(
        state=SimpleNamespace(),
        url=SimpleNamespace(path="/openai_passthrough/v1/responses"),
    )

    async def _is_disconnected() -> bool:
        return False

    request.is_disconnected = _is_disconnected
    candidate = {
        "provider": "openai",
        "model": "gpt-5.4-codex",
        "route_family": "codex_responses",
    }
    target_identity = _build_openai_capacity_target_identity(
        provider="openai",
        model=candidate["model"],
        upstream_url=target_url,
    )
    selection_calls: list[dict[str, Any]] = []
    provider_calls: list[int] = []
    waits: list[float] = []
    publication_calls: list[str] = []
    failover_calls: list[dict[str, Any]] = []
    redispatch_calls: list[dict[str, Any]] = []
    failure_records: list[dict[str, Any]] = []
    terminal_records: list[tuple[str, Optional[str], Optional[int]]] = []
    emitted: list[dict[str, Any]] = []
    persisted: list[list[dict[str, Any]]] = []
    monkeypatch.setattr(
        lpe, "_emit_auto_agent_alias_route_event",
        lambda event, **_kwargs: emitted.append(event),
    )
    monkeypatch.setattr(
        lpe, "_persist_auto_agent_alias_audit_only_events_best_effort",
        lambda events, **_kwargs: persisted.append(events),
    )
    upstream_detail = {
        "error": {
            "message": "upstream overloaded body",
            "type": "server_error",
            "code": "server_overloaded",
            "retryable": True,
        }
    }
    raw_body = json.dumps(upstream_detail)

    class _Coordinator:
        def __init__(self) -> None:
            self.target_identity = target_identity
            self.retry_count = 0
            self.elapsed_seconds = 0.0
            self.remaining_seconds = 3600.0
            self.budget = SimpleNamespace(
                deadline_seconds=0.0 if expiry_mode == "planner_deadline" else 7200.0
            )
            self.terminal_reason = ""

        async def signal_success(self) -> None:
            return None

        async def sleep_with_wakeup(
            self, wait_seconds: float, **_metadata: Any
        ) -> str:
            waits.append(wait_seconds)
            return "timer"

        def record_retry(self, _wakeup_reason: str, **_metadata: Any) -> None:
            self.retry_count += 1

        def record_terminal(
            self,
            reason: str,
            *,
            error_class: Optional[str] = None,
            status_code: Optional[int] = None,
        ) -> None:
            terminal_records.append((reason, error_class, status_code))
            self.terminal_reason = reason

    coordinator = _Coordinator()

    async def _select(**kwargs: Any) -> dict[str, Any]:
        selection_calls.append(kwargs)
        return {
            "candidate": dict(candidate),
            "lane_key": "codex-oauth:test",
            "cooldown_key": "openai:gpt-5.4-codex",
            "selection_reason": "first_available",
            "skipped": [],
        }

    async def _perform(
        *,
        candidate: dict[str, Any],
        candidate_body: dict[str, Any],
    ) -> object:
        del candidate_body
        provider_calls.append(len(provider_calls) + 1)
        if expiry_mode == "in_flight" and len(provider_calls) == 2:
            coordinator.remaining_seconds = 0.0
            raise _PassthroughHiddenRetryBudgetTimeout(
                "upstream request timed out"
            )
        if failure_kind.startswith("wrapped_"):
            body = (
                raw_body.encode()
                if failure_kind == "wrapped_json_bytes"
                else b"upstream overloaded body"
            )
            upstream_response = httpx.Response(
                529,
                request=httpx.Request("POST", target_url),
                content=body,
                headers={"Retry-After": "17", "Content-Type": "application/json"},
            )
            upstream_response.headers.update(
                {"Content-Length": "1", "Transfer-Encoding": "chunked",
                 "Content-Encoding": "gzip"}
            )
            mock_request = MagicMock(spec=Request)
            mock_request.method = "POST"
            mock_request.url = SimpleNamespace(
                path="/openai_passthrough/v1/responses"
            )
            mock_request.headers = {"content-type": "application/json"}
            mock_request.query_params = {}
            mock_request.state = SimpleNamespace()
            mock_request.is_disconnected = AsyncMock(return_value=False)
            custom_body = {"model": candidate["model"], "stream": True}
            client = MagicMock()
            client.client.send = AsyncMock(return_value=upstream_response)

            async def run_with_renewal(_lease, operation):
                return await operation()

            with patch.object(
                pte, "_aawm_session_owner_pre_send_guard", new=AsyncMock()
            ), patch.object(
                session_affinity, "get_request_session_owner_lease", return_value=None
            ), patch.object(
                session_affinity, "run_with_session_owner_lease_renewal",
                new=run_with_renewal,
            ), patch.object(
                session_affinity, "finalize_request_session_owner_lease",
                new=AsyncMock(),
            ), patch.object(
                pte, "get_async_httpx_client", return_value=client
            ), patch(
                "litellm.proxy.proxy_server.proxy_logging_obj"
            ) as logging_obj:
                logging_obj.pre_call_hook = AsyncMock(return_value=custom_body)
                logging_obj.post_call_failure_hook = AsyncMock()
                with pytest.raises(ProxyException) as wrapped:
                    await pte.pass_through_request(
                        request=mock_request,
                        target=target_url,
                        custom_headers={},
                        user_api_key_dict=MagicMock(),
                        custom_body=custom_body,
                        custom_llm_provider="openai",
                        stream=True,
                        caller_managed_hidden_retry=True,
                    )
            client.client.send.assert_awaited_once()
            assert wrapped.value.detail == body
            assert wrapped.value.upstream_headers["retry-after"] == "17"
            assert "Retry-After" not in wrapped.value.headers
            wrapped.value.error_class = "server_overloaded"
            raise wrapped.value
        if failure_kind == "raw_http":
            upstream_request = httpx.Request("POST", target_url)
            upstream_response = httpx.Response(
                529,
                request=upstream_request,
                text=raw_body,
            )
            upstream_response.headers.update(
                {
                    "Retry-After": "999999",
                    "Content-Length": "1",
                    "Transfer-Encoding": "chunked",
                    "Content-Encoding": "gzip",
                    "X-Upstream-Trace": "capacity-123",
                }
            )
            raw_failure = httpx.HTTPStatusError(
                "server_overloaded",
                request=upstream_request,
                response=upstream_response,
            )
            setattr(raw_failure, "error_class", "server_overloaded")
            raise raw_failure
        raise ResponsesStreamPreCommitFailure(
            error_class="server_overloaded",
            classification="transient_capacity",
            retryable=True,
            retry_after_seconds=23.0,
            error_code="server_overloaded",
            error_type="server_error",
            status_code=529,
            message="upstream overloaded body",
        )

    async def _no_active_cooldown(_key: str) -> tuple[float, str]:
        return 0.0, "memory"

    async def _noop_async(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def _persist_or_publish(*_args: Any, **_kwargs: Any) -> None:
        publication_calls.append("publication")

    async def _owner_guard(**_kwargs: Any) -> object:
        return SimpleNamespace(
            decision=SimpleNamespace(value="no_session"),
            reservation_token=None,
            held_reservation=False,
            provenance=None,
        )

    class _Admission:
        async def admit_selected_candidate(self, **_kwargs: Any) -> object:
            return SimpleNamespace(allowed=True, lease=None)

        async def release_provider_lane_admission(self, _lease: object) -> None:
            return None

    session_affinity_seam = SimpleNamespace(
        is_replay_safe_session_owner_redispatch_body=lambda _body: True,
        resolve_canonical_session_identity=lambda *_args, **_kwargs: None,
        get_request_codex_auto_review_parent_session_identity=lambda _request: None,
        build_session_owner_attributes=lambda **_kwargs: {},
        ensure_session_owner_guard_for_request=_owner_guard,
        get_request_session_owner_lease=lambda _request: None,
        finalize_session_owner_lease_on_success=_noop_async,
        finalize_session_owner_lease_on_failure=_noop_async,
    )

    monkeypatch.setattr(candidate_loop, "alias_routing_state", AliasRoutingStateManager())
    monkeypatch.setattr(
        candidate_loop,
        "_session_affinity_mod",
        lambda: session_affinity_seam,
    )
    monkeypatch.setattr(candidate_loop, "_admission_mod", lambda: _Admission())
    monkeypatch.setattr(
        candidate_loop,
        "get_or_create_openai_alpha_capacity_retry_coordinator",
        lambda request, **_kwargs: (
            setattr(request.state, "aawm_openai_capacity_retry", coordinator)
            or coordinator
        ),
    )
    monkeypatch.setattr(
        lpe,
        "_record_auto_agent_alias_attempt_started",
        lambda **kwargs: kwargs["prepared_request_body"],
    )
    monkeypatch.setattr(
        lpe,
        "_record_auto_agent_alias_attempt_failure",
        lambda **kwargs: failure_records.append(kwargs),
    )
    monkeypatch.setattr(
        lpe,
        "_record_auto_agent_alias_attempt_success",
        lambda **kwargs: kwargs["attempt_record"],
    )
    monkeypatch.setattr(
        lpe,
        "_emit_auto_agent_alias_no_candidate_event",
        lambda **_kwargs: None,
    )
    monkeypatch.setattr(
        lpe,
        "_record_codex_failure_evidence",
        lambda **_kwargs: None,
    )
    monkeypatch.setattr(
        lpe,
        "_classify_codex_auto_agent_retryable_exhaustion",
        lambda exc, **_kwargs: getattr(exc, "error_class", None),
    )
    monkeypatch.setattr(
        lpe,
        "_plan_codex_oauth_account_failover",
        lambda *args, **kwargs: (
            failover_calls.append({"args": args, "kwargs": kwargs}) or False
        ),
    )

    services = SimpleNamespace(
        select_candidate_fn=_select,
        perform_candidate_request_fn=_perform,
        resolve_cooldown_publication_fn=lambda **_kwargs: (
            candidate_loop.CooldownPublicationPlan()
        ),
        publish_cooldown_memory_fn=_persist_or_publish,
        persist_cooldown_fn=_persist_or_publish,
        set_session_affinity_fn=_noop_async,
        add_alias_metadata_fn=lambda body, **_kwargs: body,
        raise_redispatch_fn=lambda **kwargs: redispatch_calls.append(kwargs),
    )

    with pytest.raises(HTTPException) as exc_info:
        await candidate_loop.handle_alias_route(
            services,
            alias_family="codex_auto_agent",
            alias_model="work",
            request=request,
            prepared_request_body={"model": "work", "input": "dispatch basic"},
            max_candidate_attempts=1,
            get_active_cooldown_state_fn=_no_active_cooldown,
            attempts_metadata_key="codex_auto_agent_attempts",
            skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
            no_candidate_detail="no candidates",
            log_label="Codex",
        )

    assert provider_calls == ([1] if expiry_mode == "planner_deadline" else [1, 2])
    assert len(selection_calls) == 1
    assert waits == ([] if expiry_mode == "planner_deadline" else [15.0])
    assert publication_calls == []
    assert failover_calls == []
    assert redispatch_calls == []
    assert len(failure_records) == len(provider_calls)
    assert terminal_records == [("deadline_exhausted", "server_overloaded", 529)]
    assert exc_info.value.status_code == 529
    expected_detail = (
        raw_body if failure_kind == "raw_http"
        else "upstream overloaded body" if failure_kind == "wrapped_text_bytes"
        else upstream_detail
    )
    assert exc_info.value.detail == expected_detail
    assert exc_info.value.headers == {
        "Retry-After": (
            "7200" if failure_kind == "raw_http"
            else "17" if failure_kind.startswith("wrapped_") else "23"
        ),
    }
    assert getattr(exc_info.value, "_aawm_openai_capacity_expired", False) is True
    assert len(emitted) == 1
    event = emitted[0]
    assert event["event_type"] == "openai_capacity_retry_deadline_exhausted"
    assert event["terminal_outcome"] == "retryable_upstream_capacity_exhausted"
    assert event["fallback_result"] == "capacity_retry_deadline_exhausted"
    assert event["agent_session_killed"] is False
    assert event["redispatch_required"] is False
    assert event["retryable"] is True
    assert event["attempted_provider_call"] is True
    assert event["failure_phase"] == "openai_capacity_retry_deadline"
    assert event["failure_class"] == "server_overloaded"
    assert event["error_status_code"] == 529
    assert persisted[-1][-1] == event
    response = await http_exception_handler(request, exc_info.value)
    assert response.status_code == 529
    assert json.loads(response.body) == {"detail": expected_detail}
    assert response.headers["retry-after"] == exc_info.value.headers["Retry-After"]
    assert "transfer-encoding" not in response.headers
    assert "content-encoding" not in response.headers
    assert int(response.headers["content-length"]) == len(response.body)


@pytest.mark.asyncio
async def test_candidate_loop_preserves_committed_raw_openai_overload_without_replay(  # noqa: PLR0915
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx
    from unittest.mock import AsyncMock, MagicMock

    from litellm.proxy import proxy_server
    from litellm.proxy.pass_through_endpoints import pass_through_endpoints as pte
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.provider_call_ledger import (
        get_request_openai_wire_commitment,
        is_openai_wire_replay_prohibited,
    )

    monkeypatch.setattr(
        lpe,
        "_codex_auto_agent_request_has_continuation_state",
        lambda _body: False,
    )
    monkeypatch.setattr(
        lpe,
        "_get_codex_auto_agent_native_grok_continuation_transient_max_attempts",
        lambda: 1,
    )
    monkeypatch.setattr(
        lpe,
        "_is_auto_agent_alias_in_flight_cooldown_http_exception",
        lambda _exc: False,
    )
    monkeypatch.setattr(
        lpe,
        "_get_safe_kimi_code_probe_failure_metadata",
        lambda _exc, *, candidate: None,
    )
    monkeypatch.setattr(
        lpe,
        "_classify_kimi_code_auto_agent_probe_failure",
        lambda _metadata: None,
    )
    monkeypatch.setattr(
        lpe,
        "_classify_codex_auto_agent_retryable_exhaustion",
        lambda _exc, **_kwargs: "capacity_exhausted",
    )
    monkeypatch.setattr(
        lpe,
        "_is_codex_auto_agent_grok_account_quota_exhaustion",
        lambda _exc, *, candidate: False,
    )
    monkeypatch.setattr(
        lpe,
        "_get_codex_auto_agent_cooldown_seconds",
        lambda _exc, *, candidate: 0.0,
    )
    monkeypatch.setattr(
        lpe,
        "_record_codex_failure_evidence",
        lambda **_kwargs: None,
    )
    monkeypatch.setenv("AAWM_LITELLM_ENVIRONMENT", "litellm-alpha")
    monkeypatch.setenv(
        "AAWM_ALIAS_ROUTING_STATE_NAMESPACE",
        "openai080-committed-alias-retry",
    )
    monkeypatch.setattr(
        pte,
        "_is_openai_alpha_capacity_retry_target",
        lambda **_kwargs: False,
    )
    monkeypatch.setattr(
        candidate_loop._error_signals,
        "_is_openai_alpha_capacity_retry_enabled",
        lambda **_kwargs: False,
    )
    planner_calls: list[dict[str, Any]] = []

    def _plan_retry(**kwargs: Any) -> dict[str, Any]:
        planner_calls.append(kwargs)
        raise AssertionError("committed requests must bypass retry planning")

    monkeypatch.setattr(
        candidate_loop._error_signals,
        "plan_responses_pre_commit_retry",
        _plan_retry,
    )

    async def _unexpected_retry_wait(*args: Any, **kwargs: Any) -> None:
        raise AssertionError(
            f"committed requests must not wait before retry: {args!r} {kwargs!r}"
        )

    monkeypatch.setattr(
        candidate_loop.asyncio,
        "sleep",
        _unexpected_retry_wait,
    )
    request = _starlette_request()
    request.scope["raw_path"] = b"/openai_passthrough/v1/responses"
    request.scope["headers"] = [
        (b"content-type", b"application/json"),
        (b"user-agent", b"codex-cli/1.0"),
    ]
    monkeypatch.setattr(request, "is_disconnected", AsyncMock(return_value=False))
    candidate = {
        "provider": "openai",
        "model": "gpt-5.4",
        "route_family": "codex_responses",
    }
    prepared_body = {
        "model": "work",
        "input": "search for current conditions",
        "tools": [
            {
                "type": "mcp",
                "server_label": "weather",
                "server_url": "https://mcp.example.test",
            }
        ],
    }
    upstream_detail = {
        "error": {
            "type": "server_error",
            "code": "server_overloaded",
            "message": "The selected model is at capacity.",
        }
    }
    sent_requests: list[httpx.Request] = []

    async def _dispatch(upstream_request: httpx.Request) -> httpx.Response:
        if sent_requests:
            raise AssertionError("committed request must not be sent twice")
        sent_requests.append(upstream_request)
        return httpx.Response(
            status_code=529,
            headers={
                "content-type": "application/json",
                "retry-after": "17",
            },
            json=upstream_detail,
            request=upstream_request,
        )

    client = httpx.AsyncClient(
        transport=httpx.MockTransport(_dispatch),
        timeout=2.0,
    )
    monkeypatch.setattr(
        pte,
        "get_async_httpx_client",
        lambda *_args, **_kwargs: SimpleNamespace(client=client),
    )
    monkeypatch.setattr(pte, "_aawm_session_owner_pre_send_guard", AsyncMock())

    async def _run_with_renewal(*, request: Any, operation: Any) -> Any:
        _ = request
        return await operation()

    monkeypatch.setattr(
        pte,
        "_aawm_run_with_session_owner_lease_renewal",
        _run_with_renewal,
    )
    monkeypatch.setattr(
        pte,
        "_aawm_session_owner_on_upstream_result",
        AsyncMock(),
    )
    monkeypatch.setattr(
        proxy_server,
        "proxy_logging_obj",
        SimpleNamespace(
            pre_call_hook=AsyncMock(return_value=prepared_body),
            post_call_failure_hook=AsyncMock(return_value=None),
        ),
    )

    session_owner_seam = _session_owner_no_redis_seam()

    class _Admission:
        async def admit_selected_candidate(self, **_kwargs: Any) -> object:
            return SimpleNamespace(allowed=True, lease=None)

        async def release_provider_lane_admission(
            self,
            _lease: object,
        ) -> None:
            return None

    monkeypatch.setattr(
        candidate_loop,
        "alias_routing_state",
        AliasRoutingStateManager(),
    )
    monkeypatch.setattr(
        candidate_loop,
        "_session_affinity_mod",
        lambda: session_owner_seam,
    )
    monkeypatch.setattr(candidate_loop, "_admission_mod", lambda: _Admission())
    selection_calls: list[None] = []
    provider_attempts: list[None] = []
    failure_records: list[dict[str, Any]] = []
    monkeypatch.setattr(
        lpe,
        "_record_auto_agent_alias_attempt_failure",
        lambda **kwargs: failure_records.append(kwargs),
    )

    async def _select(**_kwargs: Any) -> dict[str, Any]:
        if selection_calls:
            raise AssertionError(
                "committed request must not re-enter alias selection"
            )
        selection_calls.append(None)
        return {
            "candidate": dict(candidate),
            "lane_key": "openai",
            "cooldown_key": "openai:gpt-5.4",
            "selection_reason": "first_available",
            "skipped": [],
        }

    async def _perform(
        *,
        candidate: dict[str, Any],
        candidate_body: dict[str, Any],
    ) -> object:
        if provider_attempts:
            raise AssertionError(
                "committed request must not re-enter provider dispatch"
            )
        provider_attempts.append(None)
        return await pte.pass_through_request(
            request=request,
            target="https://api.openai.com/v1/responses",
            custom_headers={},
            user_api_key_dict=MagicMock(),
            custom_body={**candidate_body, "model": candidate["model"]},
            custom_llm_provider="openai",
            stream=True,
            caller_managed_hidden_retry=True,
        )

    async def _zero_cooldown(_key: str) -> tuple[float, str]:
        return 0.0, "memory"

    async def _noop_async(*_args: Any, **_kwargs: Any) -> None:
        return None

    services = SimpleNamespace(
        select_candidate_fn=_select,
        perform_candidate_request_fn=_perform,
        resolve_cooldown_publication_fn=lambda **_kwargs: (
            candidate_loop.CooldownPublicationPlan()
        ),
        publish_cooldown_memory_fn=_noop_async,
        persist_cooldown_fn=_noop_async,
        set_session_affinity_fn=_noop_async,
        add_alias_metadata_fn=lambda body, **_kwargs: body,
        raise_redispatch_fn=lambda **_kwargs: None,
    )

    try:
        with pytest.raises(HTTPException) as caught:
            await candidate_loop.handle_alias_route(
                services,
                alias_family="codex_auto_agent",
                alias_model="work",
                request=request,
                prepared_request_body=prepared_body,
                max_candidate_attempts=2,
                get_active_cooldown_state_fn=_zero_cooldown,
                attempts_metadata_key="codex_auto_agent_attempts",
                skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
                no_candidate_detail="no candidates",
                log_label="Codex",
            )

        assert len(selection_calls) == 1
        assert len(provider_attempts) == 1
        assert len(sent_requests) == 1
        assert planner_calls == []
        assert caught.value.status_code == 529
        assert caught.value.detail == upstream_detail
        assert caught.value.detail["error"]["code"] == "server_overloaded"
        assert getattr(caught.value, "_aawm_provider_returned", False) is True
        assert len(failure_records) == 1
        wire_commitment = get_request_openai_wire_commitment(request)
        assert is_openai_wire_replay_prohibited(wire_commitment)
        assert wire_commitment["precommit_commitment_reason"] == (
            "provider_execution_possible"
        )
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_candidate_loop_capacity_expiry_without_prior_failure_returns_504(  # noqa: PLR0915
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AAWM_LITELLM_ENVIRONMENT", "litellm-alpha")
    monkeypatch.setenv("AAWM_ALIAS_ROUTING_STATE_NAMESPACE", "openai-054-expiry-test")
    target_url = "https://chatgpt.com/backend-api/codex/responses"
    monkeypatch.setattr(
        lpe,
        "_codex_oauth_responses_target_url",
        lambda: target_url,
    )
    request = SimpleNamespace(
        state=SimpleNamespace(),
        url=SimpleNamespace(path="/openai_passthrough/v1/responses"),
    )
    candidate = {
        "provider": "openai",
        "model": "gpt-5.4-codex",
        "route_family": "codex_responses",
    }
    provider_calls: list[None] = []
    publication_calls: list[None] = []
    redispatch_calls: list[dict[str, Any]] = []
    terminal_records: list[tuple[str, Optional[str], Optional[int]]] = []
    emitted: list[dict[str, Any]] = []
    persisted: list[list[dict[str, Any]]] = []
    monkeypatch.setattr(
        lpe, "_emit_auto_agent_alias_route_event",
        lambda event, **_kwargs: emitted.append(event),
    )
    monkeypatch.setattr(
        lpe, "_persist_auto_agent_alias_audit_only_events_best_effort",
        lambda events, **_kwargs: persisted.append(events),
    )

    class _Coordinator:
        target_identity = "openai:gpt-5.4-codex@chatgpt.com/backend-api/codex/responses"
        retry_count = 0
        elapsed_seconds = 7200.0
        remaining_seconds = 0.0
        budget = SimpleNamespace(deadline_seconds=7200.0)
        terminal_reason = ""

        def record_terminal(
            self,
            reason: str,
            *,
            error_class: Optional[str] = None,
            status_code: Optional[int] = None,
        ) -> None:
            terminal_records.append((reason, error_class, status_code))
            self.terminal_reason = reason

    coordinator = _Coordinator()

    async def _select(**_kwargs: Any) -> dict[str, Any]:
        return {
            "candidate": dict(candidate),
            "lane_key": "codex-oauth:test",
            "cooldown_key": "openai:gpt-5.4-codex",
            "selection_reason": "first_available",
            "skipped": [],
        }

    async def _perform(**_kwargs: Any) -> object:
        provider_calls.append(None)
        return {"unexpected": True}

    async def _no_active_cooldown(_key: str) -> tuple[float, str]:
        return 0.0, "memory"

    async def _noop_async(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def _owner_guard(**_kwargs: Any) -> object:
        return SimpleNamespace(
            decision=SimpleNamespace(value="no_session"),
            reservation_token=None,
            held_reservation=False,
            provenance=None,
        )

    class _Admission:
        async def admit_selected_candidate(self, **_kwargs: Any) -> object:
            raise AssertionError("expired alias must stop before lane admission")

        async def release_provider_lane_admission(self, _lease: object) -> None:
            return None

    session_affinity_seam = SimpleNamespace(
        is_replay_safe_session_owner_redispatch_body=lambda _body: True,
        resolve_canonical_session_identity=lambda *_args, **_kwargs: None,
        get_request_codex_auto_review_parent_session_identity=lambda _request: None,
        build_session_owner_attributes=lambda **_kwargs: {},
        ensure_session_owner_guard_for_request=_owner_guard,
        get_request_session_owner_lease=lambda _request: None,
        finalize_session_owner_lease_on_success=_noop_async,
        finalize_session_owner_lease_on_failure=_noop_async,
    )

    monkeypatch.setattr(candidate_loop, "alias_routing_state", AliasRoutingStateManager())
    monkeypatch.setattr(
        candidate_loop,
        "_session_affinity_mod",
        lambda: session_affinity_seam,
    )
    monkeypatch.setattr(candidate_loop, "_admission_mod", lambda: _Admission())
    monkeypatch.setattr(
        candidate_loop,
        "get_or_create_openai_alpha_capacity_retry_coordinator",
        lambda request, **_kwargs: (
            setattr(request.state, "aawm_openai_capacity_retry", coordinator)
            or coordinator
        ),
    )
    monkeypatch.setattr(
        lpe,
        "_record_auto_agent_alias_attempt_started",
        lambda **kwargs: kwargs["prepared_request_body"],
    )
    monkeypatch.setattr(
        lpe,
        "_record_auto_agent_alias_attempt_failure",
        lambda **_kwargs: None,
    )
    monkeypatch.setattr(
        lpe,
        "_emit_auto_agent_alias_no_candidate_event",
        lambda **_kwargs: None,
    )

    async def _publish(*_args: Any, **_kwargs: Any) -> None:
        publication_calls.append(None)

    services = SimpleNamespace(
        select_candidate_fn=_select,
        perform_candidate_request_fn=_perform,
        resolve_cooldown_publication_fn=lambda **_kwargs: (
            candidate_loop.CooldownPublicationPlan()
        ),
        publish_cooldown_memory_fn=_publish,
        persist_cooldown_fn=_publish,
        set_session_affinity_fn=_noop_async,
        add_alias_metadata_fn=lambda body, **_kwargs: body,
        raise_redispatch_fn=lambda **kwargs: redispatch_calls.append(kwargs),
    )

    with pytest.raises(HTTPException) as exc_info:
        await candidate_loop.handle_alias_route(
            services,
            alias_family="codex_auto_agent",
            alias_model="work",
            request=request,
            prepared_request_body={"model": "work", "input": "dispatch basic"},
            max_candidate_attempts=1,
            get_active_cooldown_state_fn=_no_active_cooldown,
            attempts_metadata_key="codex_auto_agent_attempts",
            skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
            no_candidate_detail="no candidates",
            log_label="Codex",
        )

    assert provider_calls == []
    assert publication_calls == []
    assert redispatch_calls == []
    assert terminal_records == [("deadline_exhausted", "upstream_timeout", 504)]
    assert exc_info.value.status_code == 504
    assert exc_info.value.headers == {"Retry-After": "10"}
    assert "all_candidates_unavailable" not in str(exc_info.value.detail)
    assert len(emitted) == 1
    event = emitted[0]
    assert event["terminal_outcome"] == "retryable_upstream_capacity_exhausted"
    assert event["fallback_result"] == "capacity_retry_deadline_exhausted"
    assert event["agent_session_killed"] is False
    assert event["retryable"] is True
    assert event["attempted_provider_call"] is False
    assert event["error_status_code"] == 504
    assert persisted[-1][-1] == event


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "phase",
    ("io_disconnect", "wait_disconnect", "wait_cancel"),
)
async def test_candidate_loop_alpha_disconnect_cancels_io_or_wait(  # noqa: PLR0915
    monkeypatch: pytest.MonkeyPatch,
    phase: str,
) -> None:
    monkeypatch.setenv("AAWM_LITELLM_ENVIRONMENT", "litellm-alpha")
    namespace = "openai-054-alias-disconnect-test"
    monkeypatch.setenv("AAWM_ALIAS_ROUTING_STATE_NAMESPACE", namespace)
    target_url = "https://chatgpt.com/backend-api/codex/responses"
    monkeypatch.setattr(lpe, "_codex_oauth_responses_target_url", lambda: target_url)
    monkeypatch.setattr(
        pre_commit_retry_module,
        "_resolve_redis_for_capacity_wakeup",
        lambda: None,
    )
    monkeypatch.setattr(
        pre_commit_retry_module,
        "_CLIENT_DISCONNECT_POLL_SECONDS",
        0.001,
    )

    disconnect_requested = False
    disconnect_polls = 0
    request = SimpleNamespace(
        state=SimpleNamespace(),
        url=SimpleNamespace(path="/openai_passthrough/v1/responses"),
    )

    async def _is_disconnected() -> bool:
        nonlocal disconnect_polls
        disconnect_polls += 1
        return disconnect_requested

    request.is_disconnected = _is_disconnected
    candidate = {
        "provider": "openai",
        "model": "gpt-5.4-codex",
        "route_family": "codex_responses",
    }
    selection_calls: list[dict[str, Any]] = []
    provider_calls: list[str] = []
    failure_records: list[dict[str, Any]] = []
    terminal_logs: list[dict[str, Any]] = []
    cooldown_calls: list[dict[str, Any]] = []
    wait_calls: list[dict[str, Any]] = []
    provider_started = asyncio.Event()
    provider_cancelled = asyncio.Event()
    wait_started = asyncio.Event()
    wait_cancelled = asyncio.Event()

    async def _select(**kwargs: Any) -> dict[str, Any]:
        selection_calls.append(kwargs)
        return {
            "candidate": dict(candidate),
            "lane_key": "codex-oauth:test",
            "cooldown_key": "openai:gpt-5.4-codex",
            "selection_reason": "first_available",
            "skipped": [],
        }

    async def _perform(
        *,
        candidate: dict[str, Any],
        candidate_body: dict[str, Any],
    ) -> object:
        del candidate_body
        provider_calls.append(candidate["model"])
        if phase == "io_disconnect":
            provider_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                provider_cancelled.set()
                raise
        if len(provider_calls) == 1:
            raise ResponsesStreamPreCommitFailure(
                error_class="server_overloaded",
                classification="transient_capacity",
                retryable=True,
                message="overloaded",
                status_code=502,
            )
        raise AssertionError("disconnect/cancellation must prevent another call")

    async def _no_active_cooldown(_key: str) -> tuple[float, str]:
        return 0.0, "memory"

    async def _noop_async(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def _owner_guard(**_kwargs: Any) -> object:
        return SimpleNamespace(
            decision=SimpleNamespace(value="no_session"),
            reservation_token=None,
            held_reservation=False,
            provenance=None,
        )

    async def _sleep_with_wakeup(
        _coordinator: object,
        wait_seconds: float,
        **metadata: Any,
    ) -> str:
        wait_calls.append(
            {
                "wait_seconds": wait_seconds,
                "metadata": metadata,
            }
        )
        wait_started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            wait_cancelled.set()
            raise

    class _Admission:
        async def admit_selected_candidate(self, **_kwargs: Any) -> object:
            return SimpleNamespace(allowed=True, lease=None)

        async def release_provider_lane_admission(self, _lease: object) -> None:
            return None

    session_affinity_seam = SimpleNamespace(
        is_replay_safe_session_owner_redispatch_body=lambda _body: True,
        resolve_canonical_session_identity=lambda *_args, **_kwargs: None,
        get_request_codex_auto_review_parent_session_identity=lambda _request: None,
        build_session_owner_attributes=lambda **_kwargs: {},
        ensure_session_owner_guard_for_request=_owner_guard,
        get_request_session_owner_lease=lambda _request: None,
        finalize_session_owner_lease_on_success=_noop_async,
        finalize_session_owner_lease_on_failure=_noop_async,
    )

    monkeypatch.setattr(candidate_loop, "alias_routing_state", AliasRoutingStateManager())
    monkeypatch.setattr(
        candidate_loop,
        "_session_affinity_mod",
        lambda: session_affinity_seam,
    )
    monkeypatch.setattr(candidate_loop, "_admission_mod", lambda: _Admission())
    monkeypatch.setattr(
        pre_commit_retry_module.OpenAIAlphaCapacityRetryCoordinator,
        "sleep_with_wakeup",
        _sleep_with_wakeup,
    )
    monkeypatch.setattr(
        pre_commit_retry_module,
        "_emit_openai_capacity_terminal_log",
        lambda **kwargs: terminal_logs.append(kwargs),
    )
    monkeypatch.setattr(
        lpe,
        "_emit_auto_agent_alias_no_candidate_event",
        lambda **_kwargs: None,
    )
    monkeypatch.setattr(
        lpe,
        "_record_auto_agent_alias_attempt_started",
        lambda **kwargs: kwargs["prepared_request_body"],
    )
    monkeypatch.setattr(
        lpe,
        "_record_auto_agent_alias_attempt_failure",
        lambda **kwargs: failure_records.append(kwargs),
    )
    monkeypatch.setattr(
        lpe,
        "_record_auto_agent_alias_attempt_success",
        lambda **kwargs: kwargs["attempt_record"],
    )
    monkeypatch.setattr(
        lpe,
        "_record_codex_failure_evidence",
        lambda **_kwargs: None,
    )
    monkeypatch.setattr(
        lpe,
        "_classify_codex_auto_agent_retryable_exhaustion",
        lambda exc, **_kwargs: getattr(exc, "error_class", None),
    )
    monkeypatch.setattr(
        lpe,
        "_plan_codex_oauth_account_failover",
        lambda *_args, **_kwargs: False,
    )
    monkeypatch.setattr(
        lpe,
        "execute_cooldown_publication_transaction",
        lambda **kwargs: cooldown_calls.append(kwargs),
    )

    services = SimpleNamespace(
        select_candidate_fn=_select,
        perform_candidate_request_fn=_perform,
        resolve_cooldown_publication_fn=lpe._resolve_auto_agent_cooldown_publication_plan,
        publish_cooldown_memory_fn=lambda **_kwargs: None,
        persist_cooldown_fn=_noop_async,
        set_session_affinity_fn=_noop_async,
        add_alias_metadata_fn=lambda body, **_kwargs: body,
        raise_redispatch_fn=None,
    )
    route_task = asyncio.create_task(
        candidate_loop.handle_alias_route(
            services,
            alias_family="codex_auto_agent",
            alias_model="work",
            request=request,
            prepared_request_body={"model": "work", "input": "dispatch basic"},
            max_candidate_attempts=1,
            get_active_cooldown_state_fn=_no_active_cooldown,
            attempts_metadata_key="codex_auto_agent_attempts",
            skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
            no_candidate_detail="no candidates",
            log_label="Codex",
        )
    )

    if phase == "io_disconnect":
        await asyncio.wait_for(provider_started.wait(), timeout=1.0)
        disconnect_requested = True
    else:
        await asyncio.wait_for(wait_started.wait(), timeout=1.0)
        if phase == "wait_disconnect":
            disconnect_requested = True
        else:
            route_task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(route_task, timeout=1.0)

    assert provider_calls == ["gpt-5.4-codex"]
    assert len(selection_calls) == 1
    assert (
        provider_cancelled.is_set()
        if phase == "io_disconnect"
        else wait_cancelled.is_set()
    )
    assert len(terminal_logs) == 1
    assert terminal_logs[0]["terminal_reason"] == (
        "cancelled" if phase == "wait_cancel" else "client_disconnected"
    )
    assert terminal_logs[0]["error_class"] == (
        "client_disconnected" if phase == "io_disconnect" else "server_overloaded"
    )
    assert terminal_logs[0]["status_code"] == (
        None if phase == "io_disconnect" else 502
    )
    assert len(wait_calls) == (0 if phase == "io_disconnect" else 1)
    assert len(failure_records) == (0 if phase == "io_disconnect" else 1)
    assert cooldown_calls == []
    assert request.state.aawm_openai_capacity_retry.retry_count == 0

    polls_after_exit = disconnect_polls
    await asyncio.sleep(0.02)
    assert disconnect_polls == polls_after_exit


def test_cursor_continuation_unavailable_origin_is_tool_output_without_retained_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import logging
    from io import StringIO

    from litellm.llms.cursor_agent.connect import CursorConnectError
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
        codex_candidate_calls,
    )

    origin = codex_candidate_calls._cursor_continuation_unavailable_origin(
        previous_response_id="cursor-unretained",
        replay_state={"retained_session": None, "messages": []},
    )
    assert origin["producer"] == "tool_output_without_retained_session"
    assert origin["has_previous_response_id"] is True
    assert origin["has_replay_state"] is True
    assert origin["retained_session_present"] is False
    no_identity = codex_candidate_calls._cursor_continuation_unavailable_origin()
    assert no_identity["producer"] == "tool_output_without_continuation_identity"
    assert no_identity["has_previous_response_id"] is False
    assert no_identity["has_replay_state"] is False
    monkeypatch.delenv("AAWM_ALIAS_ROUTE_LOG_HEALTHY", raising=False)
    route_logger = logging.getLogger("LiteLLM AAWM Route")
    stream = StringIO()
    handler = logging.StreamHandler(stream)
    handler.setLevel(logging.WARNING)
    route_logger.addHandler(handler)
    try:
        codex_candidate_calls._maybe_raise_cursor_tool_output_without_retained_session(
            cursor_tool_outputs=[("pwd-call", "/workspace")],
            previous_response_id=None,
            replay_state=None,
            retained_session=None,
        )
        with pytest.raises(CursorConnectError) as exc_info:
            codex_candidate_calls._raise_cursor_session_continuation_unavailable(
                previous_response_id="cursor-unretained",
                replay_state={"retained_session": None, "messages": []},
            )
    finally:
        route_logger.removeHandler(handler)
    logged = stream.getvalue()
    assert "tool_output_without_continuation_identity" not in logged
    assert "cursor_continuation_marker_origin producer=tool_output_without_retained_session" in logged
    assert "retained_session_present=false" in logged
    assert "cursor-unretained" not in logged
    assert (
        getattr(exc_info.value, "_cursor_continuation_marker_origin")["producer"]
        == "tool_output_without_retained_session"
    )


def test_cursor_continuation_identity_less_origin_logs_when_healthy_flag_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import logging
    from io import StringIO

    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
        codex_candidate_calls,
    )

    monkeypatch.setenv("AAWM_ALIAS_ROUTE_LOG_HEALTHY", "1")
    route_logger = logging.getLogger("LiteLLM AAWM Route")
    stream = StringIO()
    handler = logging.StreamHandler(stream)
    handler.setLevel(logging.WARNING)
    route_logger.addHandler(handler)
    try:
        codex_candidate_calls._maybe_raise_cursor_tool_output_without_retained_session(
            cursor_tool_outputs=[("pwd-call", "/workspace")],
            previous_response_id=None,
            replay_state=None,
            retained_session=None,
        )
    finally:
        route_logger.removeHandler(handler)
    logged = stream.getvalue()
    assert (
        "cursor_continuation_marker_origin producer=tool_output_without_continuation_identity"
        in logged
    )


@pytest.mark.asyncio
async def test_candidate_loop_preserves_cursor_ineligible_terminal_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.llms.cursor_agent.connect import CursorConnectProtocolError
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
        codex_candidate_calls,
    )

    request = SimpleNamespace(state=SimpleNamespace())
    candidate = {
        "provider": "cursor_agent",
        "model": "cursor_agent/cursor-grok-4.6-high",
        "route_family": "codex_cursor_agent_aiserver_adapter",
    }
    selection = {
        "candidate": candidate,
        "lane_key": "cursor_agent_cli",
        "cooldown_key": "cursor_agent:cursor-grok-4.6-high",
        "selection_reason": "first_available",
        "skipped": [],
    }
    with pytest.raises(ProxyException) as mapped_exc_info:
        codex_candidate_calls._raise_cursor_agent_alias_error(
            exc=CursorConnectProtocolError(
                "Cursor Agent requested unsupported local exec operation field 4."
            ),
            candidate=candidate,
        )
    mapped_exc = mapped_exc_info.value

    async def _select(**_kwargs: Any) -> dict[str, Any]:
        return selection

    async def _perform(**_kwargs: Any) -> object:
        raise mapped_exc

    async def _no_active_cooldown(_key: str) -> tuple[float, str]:
        return 0.0, "memory"

    async def _noop_async(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def _owner_guard(**_kwargs: Any) -> object:
        return SimpleNamespace(
            decision=SimpleNamespace(value="no_session"),
            reservation_token=None,
            held_reservation=False,
            provenance=None,
        )

    session_affinity_seam = SimpleNamespace(
        is_replay_safe_session_owner_redispatch_body=lambda _body: True,
        resolve_canonical_session_identity=lambda *_args, **_kwargs: None,
        get_request_codex_auto_review_parent_session_identity=lambda _request: None,
        build_session_owner_attributes=lambda **_kwargs: {},
        ensure_session_owner_guard_for_request=_owner_guard,
        get_request_session_owner_lease=lambda _request: None,
        finalize_session_owner_lease_on_success=_noop_async,
        finalize_session_owner_lease_on_failure=_noop_async,
    )

    class _Admission:
        async def admit_selected_candidate(self, **_kwargs: Any) -> object:
            return SimpleNamespace(allowed=True, lease=None)

        async def release_provider_lane_admission(self, _lease: object) -> None:
            return None

    failure_records: list[dict[str, Any]] = []
    terminal_events: list[dict[str, Any]] = []
    monkeypatch.setattr(candidate_loop, "alias_routing_state", AliasRoutingStateManager())
    monkeypatch.setattr(
        candidate_loop,
        "_session_affinity_mod",
        lambda: session_affinity_seam,
    )
    monkeypatch.setattr(candidate_loop, "_admission_mod", lambda: _Admission())
    monkeypatch.setattr(
        lpe,
        "_record_auto_agent_alias_attempt_started",
        lambda **kwargs: kwargs["prepared_request_body"],
    )
    monkeypatch.setattr(
        lpe,
        "_record_auto_agent_alias_attempt_failure",
        lambda **kwargs: failure_records.append(kwargs),
    )
    monkeypatch.setattr(
        lpe,
        "_emit_auto_agent_alias_no_candidate_event",
        lambda **kwargs: terminal_events.append(kwargs),
    )
    monkeypatch.setattr(
        lpe,
        "_plan_codex_oauth_account_failover",
        lambda *_args, **_kwargs: False,
    )

    services = SimpleNamespace(
        select_candidate_fn=_select,
        perform_candidate_request_fn=_perform,
        resolve_cooldown_publication_fn=lpe._resolve_auto_agent_cooldown_publication_plan,
        publish_cooldown_memory_fn=None,
        persist_cooldown_fn=None,
        set_session_affinity_fn=_noop_async,
        add_alias_metadata_fn=lambda body, **_kwargs: body,
        raise_redispatch_fn=None,
    )

    with pytest.raises(HTTPException) as caught:
        await candidate_loop.handle_alias_route(
            services,
            alias_family="codex_auto_agent",
            alias_model="work",
            request=request,
            prepared_request_body={"model": "work", "input": "dispatch basic"},
            max_candidate_attempts=1,
            get_active_cooldown_state_fn=_no_active_cooldown,
            attempts_metadata_key="codex_auto_agent_attempts",
            skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
            no_candidate_detail="no candidates",
            log_label="Codex",
        )

    terminal_exc = caught.value
    assert terminal_exc.status_code == 400
    assert terminal_exc.detail is mapped_exc.detail
    assert mapped_exc.type == "invalid_request_error"
    assert (
        terminal_exc.detail["error"]["code"]
        == "aawm_codex_auto_agent_candidate_ineligible"
    )
    assert terminal_exc.candidate_status == "ineligible"
    assert terminal_exc.ineligibility_reason == "unsupported"
    assert terminal_exc.failure_phase == "candidate_preflight"
    assert terminal_exc.attempted_provider_call is True
    assert len(failure_records) == 1
    assert failure_records[0]["attempt_record"]["error_class"] == (
        "candidate_deterministically_ineligible"
    )
    assert len(terminal_events) == 1
    assert terminal_events[0]["exc"] is terminal_exc
    assert terminal_events[0]["exc"].status_code == 400
    assert terminal_events[0]["exc"].detail["error"]["code"] == (
        "aawm_codex_auto_agent_candidate_ineligible"
    )
    assert terminal_events[0]["exc"].candidate_status == "ineligible"
    assert terminal_events[0]["exc"].ineligibility_reason == "unsupported"
    assert terminal_events[0]["exc"].failure_phase == "candidate_preflight"
    assert terminal_events[0]["exc"].attempted_provider_call is True


@pytest.mark.asyncio
async def test_candidate_loop_fresh_cursor_ineligible_does_not_consume_attempt_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.llms.cursor_agent.connect import CursorConnectProtocolError
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
        codex_candidate_calls,
    )

    cursor_candidate = {
        "provider": "cursor_agent",
        "model": "cursor_agent/cursor-grok-4.6-high",
        "route_family": "codex_cursor_agent_aiserver_adapter",
    }
    xai_candidate = {
        "provider": "xai",
        "model": "xai/grok-4.6",
        "route_family": "codex_responses",
    }
    selections = [
        {
            "candidate": cursor_candidate,
            "lane_key": "cursor_agent_cli",
            "cooldown_key": "cursor_agent:cursor-grok-4.6-high",
            "selection_reason": "first_available",
            "skipped": [],
        },
        {
            "candidate": xai_candidate,
            "lane_key": "xai",
            "cooldown_key": "xai:xai/grok-4.6",
            "selection_reason": "next_available",
            "skipped": [],
        },
    ]
    request = SimpleNamespace(state=SimpleNamespace())
    selection_calls: list[dict[str, Any]] = []
    provider_calls: list[str] = []
    failure_records: list[dict[str, Any]] = []
    with pytest.raises(ProxyException) as mapped_exc_info:
        codex_candidate_calls._raise_cursor_agent_alias_error(
            exc=CursorConnectProtocolError(
                "Cursor Agent requested unsupported local exec operation field 4."
            ),
            candidate=cursor_candidate,
        )
    mapped_exc = mapped_exc_info.value

    async def _select(**kwargs: Any) -> dict[str, Any]:
        selection_calls.append(kwargs)
        if not selections:
            raise AssertionError("candidate loop selected more than two candidates")
        return selections.pop(0)

    async def _perform(
        *,
        candidate: dict[str, Any],
        candidate_body: dict[str, Any],
    ) -> object:
        provider_calls.append(candidate["provider"])
        if candidate["provider"] == "cursor_agent":
            raise mapped_exc
        return {"candidate": candidate["model"], "body": candidate_body}

    async def _no_active_cooldown(_key: str) -> tuple[float, str]:
        return 0.0, "memory"

    async def _noop_async(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def _owner_guard(**_kwargs: Any) -> object:
        return SimpleNamespace(
            decision=SimpleNamespace(value="no_session"),
            reservation_token=None,
            held_reservation=False,
            provenance=None,
        )

    session_affinity_seam = SimpleNamespace(
        is_replay_safe_session_owner_redispatch_body=lambda _body: True,
        resolve_canonical_session_identity=lambda *_args, **_kwargs: None,
        get_request_codex_auto_review_parent_session_identity=lambda _request: None,
        build_session_owner_attributes=lambda **_kwargs: {},
        ensure_session_owner_guard_for_request=_owner_guard,
        get_request_session_owner_lease=lambda _request: None,
        finalize_session_owner_lease_on_success=_noop_async,
        finalize_session_owner_lease_on_failure=_noop_async,
    )

    class _Admission:
        async def admit_selected_candidate(self, **_kwargs: Any) -> object:
            return SimpleNamespace(allowed=True, lease=None)

        async def release_provider_lane_admission(self, _lease: object) -> None:
            return None

    monkeypatch.setattr(candidate_loop, "alias_routing_state", AliasRoutingStateManager())
    monkeypatch.setattr(
        candidate_loop,
        "_session_affinity_mod",
        lambda: session_affinity_seam,
    )
    monkeypatch.setattr(candidate_loop, "_admission_mod", lambda: _Admission())
    monkeypatch.setattr(
        lpe,
        "_record_auto_agent_alias_attempt_started",
        lambda **kwargs: kwargs["prepared_request_body"],
    )
    monkeypatch.setattr(
        lpe,
        "_record_auto_agent_alias_attempt_failure",
        lambda **kwargs: failure_records.append(kwargs),
    )
    def _fail_noop(_name: str):
        def _noop(*_args: Any, **_kwargs: Any):
            raise AssertionError(f"{_name} must not run")

        return _noop

    for name in (
        "_record_codex_failure_evidence",
        "_exclude_codex_auto_agent_request_local_candidate_without_cooldown",
        "_apply_request_local_cooldown_from_plan",
    ):
        monkeypatch.setattr(lpe, name, _fail_noop(name))
    monkeypatch.setattr(
        lpe,
        "_plan_codex_oauth_account_failover",
        lambda *_args, **_kwargs: False,
    )

    services = SimpleNamespace(
        select_candidate_fn=_select,
        perform_candidate_request_fn=_perform,
        resolve_cooldown_publication_fn=lpe._resolve_auto_agent_cooldown_publication_plan,
        publish_cooldown_memory_fn=None,
        persist_cooldown_fn=None,
        set_session_affinity_fn=_noop_async,
        add_alias_metadata_fn=lambda body, **_kwargs: body,
        raise_redispatch_fn=None,
    )

    response = await candidate_loop.handle_alias_route(
        services,
        alias_family="codex_auto_agent",
        alias_model="work",
        request=request,
        prepared_request_body={"model": "work", "input": "dispatch basic"},
        max_candidate_attempts=1,
        get_active_cooldown_state_fn=_no_active_cooldown,
        attempts_metadata_key="codex_auto_agent_attempts",
        skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
        no_candidate_detail="no candidates",
        log_label="Codex",
    )

    assert response == {
        "candidate": xai_candidate["model"],
        "body": {"model": "work", "input": "dispatch basic"},
    }
    assert provider_calls == ["cursor_agent", "xai"]
    assert selection_calls[0]["excluded_candidate_keys"] == frozenset()
    assert selection_calls[1]["excluded_candidate_keys"] == frozenset(
        {"cursor_agent:cursor-grok-4.6-high"}
    )
    assert mapped_exc.type == "invalid_request_error"
    assert mapped_exc.attempted_provider_call is True
    assert len(failure_records) == 1
    assert failure_records[0]["attempt_record"]["error_class"] == (
        "candidate_deterministically_ineligible"
    )
    assert failure_records[0]["attempt_record"]["attempted_provider_call"] is True


@pytest.mark.asyncio
async def test_candidate_loop_cursor_session_continuation_is_session_scoped(  # noqa: PLR0915
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.llms.cursor_agent.connect import CursorConnectError
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
        codex_candidate_calls,
    )

    candidate = {
        "provider": "cursor_agent",
        "model": "cursor_agent/cursor-grok-4.6-high",
        "route_family": "codex_cursor_agent_aiserver_adapter",
    }
    selection = {
        "candidate": candidate,
        "lane_key": "cursor_agent_cli",
        "cooldown_key": "cursor_agent:cursor-grok-4.6-high",
        "selection_reason": "first_available",
    }
    continuation_body = {
        "model": "work",
        "previous_response_id": "resp-unretained",
        "input": [
            {
                "type": "reasoning",
                "id": "rs_provider_owned",
            },
            {
                "type": "function_call_output",
                "call_id": "call-1",
                "output": "pwd output",
            }
        ],
    }
    fresh_body = {"model": "work", "input": "run pwd"}
    source_exc = CursorConnectError(
        "Cursor retained session unavailable",
        status_code=409,
    )
    setattr(
        source_exc,
        codex_candidate_calls._CURSOR_SESSION_CONTINUATION_FAILURE_MARKER,
        True,
    )
    with pytest.raises(ProxyException) as mapped_exc_info:
        codex_candidate_calls._raise_cursor_agent_alias_error(
            exc=source_exc,
            candidate=candidate,
        )
    mapped_exc = mapped_exc_info.value
    replay_safe_classifier = (
        session_affinity.is_replay_safe_session_owner_redispatch_body
    )
    assert replay_safe_classifier(continuation_body) is False
    stripped_continuation_body = dict(continuation_body)
    stripped_continuation_body.pop("previous_response_id")
    assert replay_safe_classifier(stripped_continuation_body) is False

    routing_state = AliasRoutingStateManager()
    monkeypatch.setattr(candidate_loop, "alias_routing_state", routing_state)
    selection_calls: list[dict[str, Any]] = []
    provider_calls: list[dict[str, Any]] = []
    failure_records: list[dict[str, Any]] = []
    terminal_events: list[dict[str, Any]] = []
    publication_calls: list[dict[str, Any]] = []
    evidence_calls: list[dict[str, Any]] = []

    async def _select(**kwargs: Any) -> dict[str, Any]:
        selection_calls.append(kwargs)
        return dict(selection)

    async def _perform(
        *,
        candidate: dict[str, Any],
        candidate_body: dict[str, Any],
    ) -> object:
        provider_calls.append(
            {"candidate": candidate, "body": candidate_body}
        )
        if "previous_response_id" in candidate_body:
            raise mapped_exc
        return {"candidate": candidate["model"]}

    async def _no_active_cooldown(_key: str) -> tuple[float, str]:
        return 0.0, "memory"

    async def _noop_async(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def _owner_guard(**_kwargs: Any) -> object:
        return SimpleNamespace(
            decision=SimpleNamespace(value="no_session"),
            reservation_token=None,
            held_reservation=False,
            provenance=None,
        )

    class _Admission:
        async def admit_selected_candidate(self, **_kwargs: Any) -> object:
            return SimpleNamespace(allowed=True, lease=None)

        async def release_provider_lane_admission(self, _lease: object) -> None:
            return None

    session_affinity_seam = SimpleNamespace(
        DEFAULT_COMPETING_RESERVATION_RETRY_ATTEMPTS=(
            session_affinity.DEFAULT_COMPETING_RESERVATION_RETRY_ATTEMPTS
        ),
        set_competing_reservation_log_deferred=(
            session_affinity.set_competing_reservation_log_deferred
        ),
        is_replay_safe_session_owner_redispatch_body=replay_safe_classifier,
        classify_session_owner_replay_safety_body=(
            session_affinity.classify_session_owner_replay_safety_body
        ),
        validate_cursor_replay_matches_body=(
            session_affinity.validate_cursor_replay_matches_body
        ),
        resolve_canonical_session_identity=lambda *_args, **_kwargs: None,
        get_request_codex_auto_review_parent_session_identity=lambda _request: None,
        build_session_owner_attributes=lambda **_kwargs: {},
        ensure_session_owner_guard_for_request=_owner_guard,
        get_request_session_owner_lease=lambda _request: None,
        finalize_session_owner_lease_on_success=_noop_async,
        finalize_session_owner_lease_on_failure=_noop_async,
        reset_released_request_session_owner_guard=lambda _request: False,
        get_session_owner_continuity_receipt=lambda _request: None,
        SessionOwnerMutationOutcome=SimpleNamespace(
            CONFLICT="conflict",
            ERROR="error",
            NOT_HELD="not_held",
        ),
    )

    def _unsafe_rebuild(
        _body: dict[str, Any],
        *,
        continuation_exc: Exception,
        rejection_diagnostic_out: dict[str, Any],
    ) -> dict[str, Any]:
        _ = continuation_exc
        rejection_diagnostic_out.clear()
        return {
            "model": "work",
            "input": [
                {
                    "type": "reasoning",
                    "id": "rs_id_only",
                }
            ],
        }

    def _record_failure(**kwargs: Any) -> None:
        failure_records.append(kwargs)

    async def _capture_publication(**kwargs: Any) -> None:
        publication_calls.append(kwargs)

    monkeypatch.setattr(
        candidate_loop,
        "_session_affinity_mod",
        lambda: session_affinity_seam,
    )
    monkeypatch.setattr(candidate_loop, "_admission_mod", lambda: _Admission())
    monkeypatch.setattr(
        codex_candidate_calls,
        "_build_cursor_replay_safe_fresh_dispatch_body",
        _unsafe_rebuild,
    )
    monkeypatch.setattr(
        lpe,
        "_record_auto_agent_alias_attempt_failure",
        _record_failure,
    )
    monkeypatch.setattr(
        lpe,
        "_emit_auto_agent_alias_no_candidate_event",
        lambda **kwargs: terminal_events.append(kwargs),
    )
    monkeypatch.setattr(
        lpe,
        "execute_cooldown_publication_transaction",
        _capture_publication,
    )
    monkeypatch.setattr(
        lpe,
        "_record_codex_failure_evidence",
        lambda **kwargs: evidence_calls.append(kwargs),
    )
    monkeypatch.setattr(
        lpe,
        "_exclude_codex_auto_agent_request_local_candidate_without_cooldown",
        lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("session-scoped failure must not exclude the candidate")
        ),
    )
    monkeypatch.setattr(
        lpe,
        "_apply_request_local_cooldown_from_plan",
        lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("session-scoped failure must not apply request-local state")
        ),
    )

    with pytest.raises(HTTPException) as caught:
        await candidate_loop.handle_alias_route(
            SimpleNamespace(
                select_candidate_fn=_select,
                perform_candidate_request_fn=_perform,
                resolve_cooldown_publication_fn=lpe._resolve_auto_agent_cooldown_publication_plan,
                publish_cooldown_memory_fn=_capture_publication,
                persist_cooldown_fn=_capture_publication,
                set_session_affinity_fn=_noop_async,
                add_alias_metadata_fn=lambda body, **_kwargs: body,
                raise_redispatch_fn=lambda **_kwargs: (_ for _ in ()).throw(
                    AssertionError("session-scoped failure must not redispatch")
                ),
            ),
            alias_family="codex_auto_agent",
            alias_model="work",
            request=SimpleNamespace(headers={}, state=SimpleNamespace()),
            prepared_request_body=continuation_body,
            max_candidate_attempts=1,
            get_active_cooldown_state_fn=_no_active_cooldown,
            attempts_metadata_key="attempts",
            skipped_candidates_metadata_key="skipped",
            no_candidate_detail="no candidates",
            log_label="Codex",
        )

    assert caught.value.status_code == 409
    assert caught.value.detail["error"]["code"] == (
        "aawm_codex_auto_agent_candidate_ineligible"
    )
    assert caught.value.candidate_status == "ineligible"
    assert caught.value.ineligibility_reason == "preflight_skipped"
    assert caught.value.failure_phase == "cursor_session_continuation"
    assert caught.value.attempted_provider_call is False
    assert len(provider_calls) == 1
    assert len(failure_records) == 1
    rejection_field = codex_candidate_calls._CURSOR_REPLAY_FRESH_DISPATCH_REJECT_FIELD
    expected_rejection = {
        "stage": "rebuilt_body_replay_unsafe",
        "reason": "id_only_reasoning_reference",
    }
    assert terminal_events[0]["extra_fields"][rejection_field] == expected_rejection
    assert "aawm_passthrough_request_shape_summary" in (
        terminal_events[0]["extra_fields"]
    )
    assert failure_records[0]["attempt_record"][rejection_field] == (
        expected_rejection
    )
    assert failure_records[0]["error_class"] == "continuation_state_unavailable"
    attempt_record = failure_records[0]["attempt_record"]
    assert attempt_record["status"] == "retryable_no_cooldown"
    assert attempt_record["cooldown_scope"] == "none"
    assert attempt_record.get("cooldown_seconds", 0.0) == 0.0
    assert attempt_record["attempted_provider_call"] is False
    assert attempt_record["failure_phase"] == "cursor_session_continuation"
    assert attempt_record["source_error"]
    assert evidence_calls == []
    assert publication_calls == []
    assert terminal_events and terminal_events[0]["exc"].status_code == 409
    assert routing_state.codex.cooldown_until_monotonic_by_key == {}
    assert routing_state.codex.candidate_semantic_ineligibility_by_key == {}
    assert selection_calls[0]["excluded_candidate_keys"] == frozenset()

    fresh_response = await candidate_loop.handle_alias_route(
        SimpleNamespace(
            select_candidate_fn=_select,
            perform_candidate_request_fn=_perform,
            resolve_cooldown_publication_fn=lpe._resolve_auto_agent_cooldown_publication_plan,
            publish_cooldown_memory_fn=_capture_publication,
            persist_cooldown_fn=_capture_publication,
            set_session_affinity_fn=_noop_async,
            add_alias_metadata_fn=lambda body, **_kwargs: body,
            raise_redispatch_fn=None,
        ),
        alias_family="codex_auto_agent",
        alias_model="work",
        request=SimpleNamespace(headers={}, state=SimpleNamespace()),
        prepared_request_body=fresh_body,
        max_candidate_attempts=1,
        get_active_cooldown_state_fn=_no_active_cooldown,
        attempts_metadata_key="attempts",
        skipped_candidates_metadata_key="skipped",
        no_candidate_detail="no candidates",
        log_label="Codex",
    )

    assert fresh_response == {"candidate": candidate["model"]}
    assert len(provider_calls) == 2
    assert selection_calls[1]["excluded_candidate_keys"] == frozenset()


@pytest.mark.asyncio
async def test_candidate_loop_cursor_full_history_continuation_uses_fresh_next_candidate(  # noqa: PLR0915
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.llms.cursor_agent.connect import CursorConnectError
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
        codex_candidate_calls,
    )

    cursor_candidate = {
        "provider": "cursor_agent",
        "model": "cursor_agent/cursor-grok-4.6-high",
        "route_family": "codex_cursor_agent_aiserver_adapter",
    }
    fallback_candidate = {
        "provider": "openrouter",
        "model": "openrouter/fallback",
        "route_family": "codex_openrouter_responses_adapter",
    }
    replay_messages = [
        {
            "role": "user",
            "content": "Complete the original assignment in /workspace.",
        },
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "pwd-call",
                    "type": "function",
                    "function": {
                        "name": "exec_command",
                        "arguments": '{"cmd":"pwd","workdir":"/workspace"}',
                    },
                }
            ],
        },
    ]
    replay_tools = [
        {
            "type": "function",
            "function": {"name": "exec_command"},
        }
    ]
    selections = [
        {
            "candidate": cursor_candidate,
            "lane_key": "cursor_agent_cli",
            "cooldown_key": "cursor_agent:cursor-grok-4.6-high",
            "selection_reason": "first_available",
            "has_account_bound_state": True,
            "in_flight_session": True,
        },
        {
            "candidate": fallback_candidate,
            "lane_key": "openrouter",
            "cooldown_key": "openrouter:fallback",
            "selection_reason": "next_available",
            "has_account_bound_state": True,
            "in_flight_session": True,
        },
    ]
    prepared_body = {
        "model": "work",
        "previous_response_id": "cursor-unretained",
        "tools": replay_tools,
        "input": [
            {
                "type": "function_call_output",
                "call_id": "pwd-call",
                "output": "/workspace",
            },
        ],
    }
    codex_candidate_calls._store_cursor_replay_state(
        "cursor-unretained",
        messages=replay_messages,
        tools=replay_tools,
    )
    replay_state = codex_candidate_calls._peek_cursor_replay_state(
        "cursor-unretained"
    )
    origin = codex_candidate_calls._cursor_continuation_unavailable_origin(
        previous_response_id="cursor-unretained",
        replay_state=replay_state,
    )
    assert origin["producer"] == "tool_output_without_retained_session"
    assert origin["has_previous_response_id"] is True
    assert origin["has_replay_state"] is True
    assert origin["retained_session_present"] is False
    with pytest.raises(CursorConnectError) as source_exc_info:
        codex_candidate_calls._raise_cursor_session_continuation_unavailable(
            previous_response_id="cursor-unretained",
            replay_state=replay_state,
        )
    source_exc = source_exc_info.value
    assert getattr(source_exc, "_cursor_continuation_marker_origin")["producer"] == (
        "tool_output_without_retained_session"
    )
    with pytest.raises(ProxyException) as mapped_exc_info:
        codex_candidate_calls._raise_cursor_agent_alias_error(
            exc=source_exc,
            candidate=cursor_candidate,
        )
    mapped_exc = mapped_exc_info.value
    candidate_bodies: list[dict[str, Any]] = []
    metadata_input_bodies: list[tuple[str, dict[str, Any]]] = []
    owner_guard_bodies: list[dict[str, Any]] = []
    rebuilt_request_body = (
        codex_candidate_calls._build_cursor_replay_safe_fresh_dispatch_body(
            prepared_body,
            continuation_exc=mapped_exc,
        )
    )
    assert rebuilt_request_body is not None
    replay_safe_classifier = (
        session_affinity.is_replay_safe_session_owner_redispatch_body
    )
    assert replay_safe_classifier(rebuilt_request_body) is True

    routing_state = AliasRoutingStateManager()
    monkeypatch.setattr(candidate_loop, "alias_routing_state", routing_state)
    selection_calls: list[dict[str, Any]] = []
    selected_candidates: list[dict[str, Any]] = []
    provider_calls: list[str] = []
    classifier_calls: list[dict[str, Any]] = []
    publication_calls: list[dict[str, Any]] = []

    async def _select(**kwargs: Any) -> dict[str, Any]:
        selection_calls.append(kwargs)
        if not selections:
            raise AssertionError("candidate loop selected more than two candidates")
        selected = dict(selections.pop(0))
        selected_candidates.append(selected)
        return selected

    async def _perform(
        *,
        candidate: dict[str, Any],
        candidate_body: dict[str, Any],
    ) -> object:
        assert candidate_body["model"] == candidate["model"]
        candidate_bodies.append(candidate_body)
        provider_calls.append(str(candidate["provider"]))
        if candidate["provider"] == "cursor_agent":
            assert candidate_body["previous_response_id"] == "cursor-unretained"
            raise mapped_exc
        assert "previous_response_id" not in candidate_body
        assert candidate_body["input"] == rebuilt_request_body["input"]
        assert candidate_body["tools"] == replay_tools
        assert replay_safe_classifier(candidate_body) is True
        return {"candidate": candidate["model"]}

    async def _no_active_cooldown(_key: str) -> tuple[float, str]:
        return 0.0, "memory"

    async def _noop_async(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def _owner_guard(**kwargs: Any) -> object:
        owner_guard_bodies.append(kwargs["request_body"])
        return SimpleNamespace(
            decision=SimpleNamespace(value="no_session"),
            reservation_token=None,
            held_reservation=False,
            provenance=None,
        )

    class _Admission:
        async def admit_selected_candidate(self, **_kwargs: Any) -> object:
            return SimpleNamespace(allowed=True, lease=None)

        async def release_provider_lane_admission(self, _lease: object) -> None:
            return None

    def _classify_rebuilt_request(body: dict[str, Any]) -> bool:
        classifier_calls.append(body)
        return replay_safe_classifier(body)

    def _add_candidate_metadata(
        body: dict[str, Any],
        *,
        selection: dict[str, Any],
        **_kwargs: Any,
    ) -> dict[str, Any]:
        metadata_input_bodies.append(
            (str(selection["candidate"]["provider"]), body)
        )
        rebuilt = dict(body)
        rebuilt["model"] = selection["candidate"]["model"]
        return rebuilt

    session_affinity_seam = SimpleNamespace(
        DEFAULT_COMPETING_RESERVATION_RETRY_ATTEMPTS=(
            session_affinity.DEFAULT_COMPETING_RESERVATION_RETRY_ATTEMPTS
        ),
        set_competing_reservation_log_deferred=(
            session_affinity.set_competing_reservation_log_deferred
        ),
        is_replay_safe_session_owner_redispatch_body=_classify_rebuilt_request,
        validate_cursor_replay_matches_body=(
            session_affinity.validate_cursor_replay_matches_body
        ),
        set_validated_cursor_replay=session_affinity.set_validated_cursor_replay,
        resolve_canonical_session_identity=lambda *_args, **_kwargs: None,
        get_request_codex_auto_review_parent_session_identity=lambda _request: None,
        build_session_owner_attributes=lambda **_kwargs: {},
        ensure_session_owner_guard_for_request=_owner_guard,
        get_request_session_owner_lease=lambda _request: None,
        finalize_session_owner_lease_on_success=_noop_async,
        finalize_session_owner_lease_on_failure=_noop_async,
        reset_released_request_session_owner_guard=lambda _request: False,
        get_session_owner_continuity_receipt=lambda _request: None,
        SessionOwnerMutationOutcome=SimpleNamespace(
            CONFLICT="conflict",
            ERROR="error",
            NOT_HELD="not_held",
        ),
    )

    async def _capture_publication(**kwargs: Any) -> None:
        publication_calls.append(kwargs)

    monkeypatch.setattr(
        candidate_loop,
        "_session_affinity_mod",
        lambda: session_affinity_seam,
    )
    monkeypatch.setattr(candidate_loop, "_admission_mod", lambda: _Admission())
    monkeypatch.setattr(
        lpe,
        "execute_cooldown_publication_transaction",
        _capture_publication,
    )

    response = await candidate_loop.handle_alias_route(
        SimpleNamespace(
            select_candidate_fn=_select,
            perform_candidate_request_fn=_perform,
            resolve_cooldown_publication_fn=lpe._resolve_auto_agent_cooldown_publication_plan,
            publish_cooldown_memory_fn=_capture_publication,
            persist_cooldown_fn=_capture_publication,
            set_session_affinity_fn=_noop_async,
            add_alias_metadata_fn=_add_candidate_metadata,
            raise_redispatch_fn=lambda **_kwargs: (_ for _ in ()).throw(
                AssertionError("self-contained continuation must try the next candidate")
            ),
        ),
        alias_family="codex_auto_agent",
        alias_model="work",
        request=SimpleNamespace(state=SimpleNamespace()),
        prepared_request_body=prepared_body,
        max_candidate_attempts=2,
        get_active_cooldown_state_fn=_no_active_cooldown,
        attempts_metadata_key="attempts",
        skipped_candidates_metadata_key="skipped",
        no_candidate_detail="no candidates",
        log_label="Codex",
    )

    assert response == {"candidate": fallback_candidate["model"]}
    assert provider_calls == ["cursor_agent", "openrouter"]
    assert selection_calls[0]["excluded_candidate_keys"] == frozenset()
    assert selection_calls[1]["excluded_candidate_keys"] == frozenset(
        {"cursor_agent:cursor-grok-4.6-high"}
    )
    assert selection_calls[0]["request_body"] is prepared_body
    assert selection_calls[1]["request_body"]["input"] == rebuilt_request_body["input"]
    assert all(
        selected["has_account_bound_state"] is True
        and selected["in_flight_session"] is True
        for selected in selected_candidates
    )
    assert classifier_calls[0] is prepared_body
    rebuilt_classifier_body = next(
        body for body in classifier_calls if body["input"] == rebuilt_request_body["input"]
    )
    assert rebuilt_classifier_body == rebuilt_request_body
    assert owner_guard_bodies[-1]["input"] == rebuilt_request_body["input"]
    assert all(
        body is prepared_body
        for provider, body in metadata_input_bodies
        if provider == "cursor_agent"
    )
    assert all(
        body["input"] == rebuilt_request_body["input"]
        for provider, body in metadata_input_bodies
        if provider == "openrouter"
    )
    assert candidate_bodies[0]["previous_response_id"] == "cursor-unretained"
    assert "previous_response_id" not in candidate_bodies[1]
    assert candidate_bodies[1]["input"] == [
        {
            "role": "user",
            "content": "Complete the original assignment in /workspace.",
        },
        {
            "type": "function_call",
            "call_id": "pwd-call",
            "name": "exec_command",
            "arguments": '{"cmd":"pwd","workdir":"/workspace"}',
        },
        {
            "type": "function_call_output",
            "call_id": "pwd-call",
            "output": "/workspace",
        },
    ]
    assert replay_safe_classifier(candidate_bodies[1]) is True
    assert publication_calls == []
    assert routing_state.codex.cooldown_until_monotonic_by_key == {}
    assert routing_state.codex.candidate_semantic_ineligibility_by_key == {}


@pytest.mark.asyncio
async def test_candidate_loop_cursor_continuation_refunds_slot_before_xai_failover(  # noqa: PLR0915
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.llms.cursor_agent.connect import CursorConnectError
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
        codex_candidate_calls,
    )

    cursor_candidate = {
        "provider": "cursor_agent",
        "model": "cursor_agent/cursor-grok-4.6-high",
        "route_family": "codex_cursor_agent_aiserver_adapter",
    }
    native_xai_candidate = {
        "provider": "xai",
        "model": "xai/grok-4.6",
        "route_family": "codex_grok_native_responses_adapter",
    }
    managed_xai_candidate = {
        "provider": "xai",
        "model": "oa_xai/grok-4.6",
        "route_family": "codex_xai_oauth_responses_adapter",
    }
    turn_id = "01a06269-1662-7c02-a81a-031c450f8606"
    function_names = (
        "exec_command",
        "write_stdin",
        "view_image",
        "get_goal",
        "create_goal",
        "update_goal",
        "list_mcp_resources",
        "list_mcp_resource_templates",
        "read_mcp_resource",
        "request_user_input",
        "request_plugin_install",
    )
    replay_tools = [
        {
            "type": "function",
            "name": name,
            "description": f"Run the {name} tool.",
            "parameters": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
            "strict": False,
        }
        for name in function_names
    ]
    replay_tools.extend(
        [
            {
                "type": "custom",
                "name": "apply_patch",
                "description": "Apply a patch.",
            },
            {
                "description": (
                    "# Tool discovery\n\n"
                    "Searches over deferred tool metadata with BM25 and "
                    "exposes matching tools for the next model call.\n\n"
                    "You have access to tools from the following sources:\n"
                    "- Codex: Built-in tools.\n"
                    "Some of the tools may not have been provided to you "
                    "upfront, and you should use this tool (`tool_search`) "
                    "to search for the required tools."
                ),
                "execution": "client",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": (
                                "Search query for deferred tools."
                            ),
                        },
                        "limit": {
                            "type": "number",
                            "description": (
                                "Maximum number of tools to return. "
                                "Defaults to 8."
                            ),
                        },
                    },
                    "required": ["query"],
                    "additionalProperties": False,
                },
                "type": "tool_search",
            },
            {
                "type": "web_search",
                "filters": {"allowed_domains": ["example.com"]},
            },
        ]
    )
    assert len(replay_tools) == 14
    assert set(replay_tools[12]) == {
        "description",
        "execution",
        "parameters",
        "type",
    }
    selections = [
        {
            "candidate": cursor_candidate,
            "lane_key": "cursor_agent_cli",
            "cooldown_key": "cursor_agent:cursor-grok-4.6-high",
            "selection_reason": "first_available",
            "has_account_bound_state": True,
            "in_flight_session": True,
        },
        {
            "candidate": native_xai_candidate,
            "lane_key": "xai_native",
            "cooldown_key": "xai:grok-4.6",
            "selection_reason": "next_available",
            "has_account_bound_state": True,
            "in_flight_session": True,
        },
        {
            "candidate": managed_xai_candidate,
            "lane_key": "xai_managed",
            "cooldown_key": "oa_xai:grok-4.6",
            "selection_reason": "next_available",
            "has_account_bound_state": True,
            "in_flight_session": True,
        },
    ]
    prepared_body = {
        "model": "work",
        "tools": replay_tools,
        "message_id": "cursor-message-snake",
        "messageId": "cursor-message-camel",
        "conversation_id": "cursor-conversation-snake",
        "conversationId": "cursor-conversation-camel",
        "conversation_group_id": "cursor-group-snake",
        "conversationGroupId": "cursor-group-camel",
        "run_id": "cursor-run-snake",
        "runId": "cursor-run-camel",
        "agent_session_id": "cursor-session-snake",
        "agentSessionId": "cursor-session-camel",
        "input": [
            {
                "type": "message",
                "id": "msg_01a06269-1827-79d2-b3a5-41d50a2fad1a",
                "role": "developer",
                "content": [
                    {"type": "input_text", "text": "model instructions"},
                    {"type": "input_text", "text": "developer instructions"},
                    {"type": "input_text", "text": "memory instructions"},
                    {"type": "input_text", "text": "skill instructions"},
                    {"type": "input_text", "text": "permission instructions"},
                    {"type": "input_text", "text": "app instructions"},
                ],
                "internal_chat_message_metadata_passthrough": {
                    "turn_id": turn_id,
                    "create_time": 1788357449.7673376,
                    "content_item_kinds": [
                        "model_switch.instructions",
                        "generic.developer_instructions",
                        "memories.instructions",
                        "host_skills.instructions",
                        "permissions.instructions",
                        "apps.instructions",
                    ],
                },
            },
            {
                "type": "message",
                "id": "msg_01a06269-1827-79d2-b3a5-41ed4566fa70",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "plugin recommendations"},
                    {"type": "input_text", "text": "AGENTS instructions"},
                    {"type": "input_text", "text": "environment context"},
                ],
                "internal_chat_message_metadata_passthrough": {
                    "turn_id": turn_id,
                    "create_time": 1788357449.7673385,
                    "content_item_kinds": [
                        "plugins.recommendations",
                        "agents_md.instructions",
                        "environments.environment_context",
                    ],
                },
            },
            {
                "type": "message",
                "id": "msg_01a06269-1847-7802-a387-e9c9ef8d2032",
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": "Complete the original assignment in /workspace.",
                    }
                ],
                "internal_chat_message_metadata_passthrough": {
                    "turn_id": turn_id,
                    "create_time": 1788357449.79907,
                    "content_item_kinds": ["user.text"],
                },
            },
            {
                "type": "message",
                "id": "msg_resp_277feeae9f69433ab4e4ef2597a25db8",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "I will run pwd first.",
                    }
                ],
                "internal_chat_message_metadata_passthrough": {
                    "turn_id": turn_id,
                    "content_item_kinds": ["unknown"],
                },
            },
            {
                "type": "function_call",
                "id": "fc_a4335d9d-8539-9945-bdc7-f14243b0e9b8_0",
                "name": "exec_command",
                "arguments": '{"cmd":"pwd","workdir":"/workspace"}',
                "call_id": "call-8ef73738-1b5f-4aab-8789-fa1f309bb320-0",
                "internal_chat_message_metadata_passthrough": {
                    "turn_id": turn_id,
                },
            },
            {
                "type": "function_call_output",
                "id": "fco_01a06269-2d51-7de0-a7e3-bddda588ad80",
                "call_id": "call-8ef73738-1b5f-4aab-8789-fa1f309bb320-0",
                "output": "/workspace",
                "internal_chat_message_metadata_passthrough": {
                    "turn_id": turn_id,
                    "create_time": 1788357455.1854475,
                },
            },
        ],
    }
    for item in prepared_body["input"]:
        item.pop("internal_chat_message_metadata_passthrough", None)
    assert [set(item) for item in prepared_body["input"]] == [
        {"type", "id", "role", "content"},
        {"type", "id", "role", "content"},
        {"type", "id", "role", "content"},
        {"type", "id", "role", "content"},
        {"type", "id", "name", "arguments", "call_id"},
        {"type", "id", "call_id", "output"},
    ]
    with pytest.raises(CursorConnectError) as source_exc_info:
        codex_candidate_calls._raise_cursor_session_continuation_unavailable()
    source_exc = source_exc_info.value
    with pytest.raises(ProxyException) as mapped_exc_info:
        codex_candidate_calls._raise_cursor_agent_alias_error(
            exc=source_exc,
            candidate=cursor_candidate,
        )
    mapped_exc = mapped_exc_info.value
    rebuilt_request_body = (
        codex_candidate_calls._build_cursor_replay_safe_fresh_dispatch_body(
            prepared_body,
            continuation_exc=mapped_exc,
        )
    )
    assert rebuilt_request_body is not None
    assert all(
        field not in rebuilt_request_body
        for field in (
            "previous_response_id",
            "message_id",
            "messageId",
            "conversation_id",
            "conversationId",
            "conversation_group_id",
            "conversationGroupId",
            "run_id",
            "runId",
            "agent_session_id",
            "agentSessionId",
        )
    )
    assert rebuilt_request_body["input"][2] == {
        "role": "user",
        "content": "Complete the original assignment in /workspace.",
    }
    assert rebuilt_request_body["input"][-1] == {
        "type": "function_call_output",
        "call_id": "call-8ef73738-1b5f-4aab-8789-fa1f309bb320-0",
        "output": "/workspace",
    }
    replay_safe_classifier = (
        session_affinity.is_replay_safe_session_owner_redispatch_body
    )
    assert replay_safe_classifier(rebuilt_request_body) is True

    routing_state = AliasRoutingStateManager()
    monkeypatch.setattr(candidate_loop, "alias_routing_state", routing_state)
    selection_calls: list[dict[str, Any]] = []
    provider_calls: list[str] = []
    candidate_bodies: list[dict[str, Any]] = []
    metadata_input_bodies: list[tuple[str, dict[str, Any]]] = []
    classifier_calls: list[dict[str, Any]] = []
    metadata_attempts: list[list[dict[str, Any]]] = []
    publication_calls: list[dict[str, Any]] = []

    async def _select(**kwargs: Any) -> dict[str, Any]:
        selection_calls.append(kwargs)
        if not selections:
            raise AssertionError("candidate loop selected more than three candidates")
        return dict(selections.pop(0))

    async def _perform(
        *,
        candidate: dict[str, Any],
        candidate_body: dict[str, Any],
    ) -> object:
        provider_calls.append(candidate["model"])
        candidate_bodies.append(candidate_body)
        if candidate["provider"] == "cursor_agent":
            assert "previous_response_id" not in candidate_body
            assert candidate_body["input"] is prepared_body["input"]
            raise mapped_exc
        assert "previous_response_id" not in candidate_body
        assert candidate_body["input"] == rebuilt_request_body["input"]
        assert candidate_body["tools"] == replay_tools
        assert all(
            field not in candidate_body
            for field in (
                "message_id",
                "messageId",
                "conversation_id",
                "conversationId",
                "conversation_group_id",
                "conversationGroupId",
                "run_id",
                "runId",
                "agent_session_id",
                "agentSessionId",
            )
        )
        assert replay_safe_classifier(candidate_body) is True
        if candidate["model"] == "xai/grok-4.6":
            raise HTTPException(
                status_code=429,
                detail={"error": {"code": "rate_limit_exceeded"}},
            )
        return {"candidate": candidate["model"]}

    async def _no_active_cooldown(_key: str) -> tuple[float, str]:
        return 0.0, "memory"

    async def _noop_async(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def _owner_guard(**_kwargs: Any) -> object:
        return SimpleNamespace(
            decision=SimpleNamespace(value="no_session"),
            reservation_token=None,
            held_reservation=False,
            provenance=None,
        )

    class _Admission:
        async def admit_selected_candidate(self, **_kwargs: Any) -> object:
            return SimpleNamespace(allowed=True, lease=None)

        async def release_provider_lane_admission(self, _lease: object) -> None:
            return None

    def _classify_rebuilt_request(body: dict[str, Any]) -> bool:
        classifier_calls.append(body)
        return replay_safe_classifier(body)

    def _add_candidate_metadata(
        body: dict[str, Any],
        *,
        selection: dict[str, Any],
        attempts: list[dict[str, Any]],
        **_kwargs: Any,
    ) -> dict[str, Any]:
        metadata_input_bodies.append(
            (str(selection["candidate"]["provider"]), body)
        )
        metadata_attempts.append(attempts)
        rebuilt = dict(body)
        rebuilt["model"] = selection["candidate"]["model"]
        return rebuilt

    session_affinity_seam = SimpleNamespace(
        DEFAULT_COMPETING_RESERVATION_RETRY_ATTEMPTS=(
            session_affinity.DEFAULT_COMPETING_RESERVATION_RETRY_ATTEMPTS
        ),
        set_competing_reservation_log_deferred=(
            session_affinity.set_competing_reservation_log_deferred
        ),
        is_replay_safe_session_owner_redispatch_body=_classify_rebuilt_request,
        validate_cursor_replay_matches_body=(
            session_affinity.validate_cursor_replay_matches_body
        ),
        set_validated_cursor_replay=session_affinity.set_validated_cursor_replay,
        resolve_canonical_session_identity=lambda *_args, **_kwargs: None,
        get_request_codex_auto_review_parent_session_identity=lambda _request: None,
        build_session_owner_attributes=lambda **_kwargs: {},
        ensure_session_owner_guard_for_request=_owner_guard,
        get_request_session_owner_lease=lambda _request: None,
        finalize_session_owner_lease_on_success=_noop_async,
        finalize_session_owner_lease_on_failure=_noop_async,
        reset_released_request_session_owner_guard=lambda _request: False,
        get_session_owner_continuity_receipt=lambda _request: None,
        SessionOwnerMutationOutcome=SimpleNamespace(
            CONFLICT="conflict",
            ERROR="error",
            NOT_HELD="not_held",
        ),
    )

    async def _capture_publication(**kwargs: Any) -> None:
        publication_calls.append(kwargs)

    monkeypatch.setattr(
        candidate_loop,
        "_session_affinity_mod",
        lambda: session_affinity_seam,
    )
    monkeypatch.setattr(candidate_loop, "_admission_mod", lambda: _Admission())
    monkeypatch.setattr(lpe, "_record_codex_failure_evidence", lambda **_kwargs: None)
    monkeypatch.setattr(
        lpe,
        "_plan_codex_oauth_account_failover",
        lambda *_args, **_kwargs: False,
    )
    monkeypatch.setattr(
        lpe,
        "_exclude_codex_auto_agent_request_local_candidate_without_cooldown",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        lpe,
        "execute_cooldown_publication_transaction",
        _capture_publication,
    )

    response = await candidate_loop.handle_alias_route(
        SimpleNamespace(
            select_candidate_fn=_select,
            perform_candidate_request_fn=_perform,
            resolve_cooldown_publication_fn=lpe._resolve_auto_agent_cooldown_publication_plan,
            publish_cooldown_memory_fn=_capture_publication,
            persist_cooldown_fn=_capture_publication,
            set_session_affinity_fn=_noop_async,
            add_alias_metadata_fn=_add_candidate_metadata,
                raise_redispatch_fn=lambda **_kwargs: (_ for _ in ()).throw(
                    AssertionError("this regression must not redispatch")
                ),
        ),
        alias_family="codex_auto_agent",
        alias_model="work",
        request=SimpleNamespace(state=SimpleNamespace()),
        prepared_request_body=prepared_body,
        max_candidate_attempts=2,
        get_active_cooldown_state_fn=_no_active_cooldown,
        attempts_metadata_key="attempts",
        skipped_candidates_metadata_key="skipped",
        no_candidate_detail="no candidates",
        log_label="Codex",
    )

    assert response == {"candidate": managed_xai_candidate["model"]}
    assert provider_calls == [
        cursor_candidate["model"],
        native_xai_candidate["model"],
        managed_xai_candidate["model"],
    ]
    assert len(selection_calls) == 3
    assert selection_calls[0]["excluded_candidate_keys"] == frozenset()
    assert selection_calls[1]["excluded_candidate_keys"] == frozenset(
        {"cursor_agent:cursor-grok-4.6-high"}
    )
    assert selection_calls[2]["excluded_candidate_keys"] == frozenset(
        {"cursor_agent:cursor-grok-4.6-high"}
    )
    assert all(
        "previous_response_id" not in body for body in candidate_bodies
    )
    assert candidate_bodies[1]["input"][-2:] == [
        {
            "type": "function_call",
            "call_id": "call-8ef73738-1b5f-4aab-8789-fa1f309bb320-0",
            "name": "exec_command",
            "arguments": '{"cmd":"pwd","workdir":"/workspace"}',
        },
        {
            "type": "function_call_output",
            "call_id": "call-8ef73738-1b5f-4aab-8789-fa1f309bb320-0",
            "output": "/workspace",
        },
    ]
    assert all(
        "id" not in item
        and "internal_chat_message_metadata_passthrough" not in item
        for item in candidate_bodies[1]["input"]
    )
    assert candidate_bodies[2]["input"] == candidate_bodies[1]["input"]
    assert classifier_calls[0] is prepared_body
    assert classifier_calls[1] == rebuilt_request_body
    assert metadata_input_bodies[0][1] is prepared_body
    assert metadata_attempts
    assert all(captured is metadata_attempts[0] for captured in metadata_attempts)
    attempts = metadata_attempts[-1]
    assert attempts[0]["status"] == "retryable_no_cooldown"
    assert attempts[0]["error_class"] == "continuation_state_unavailable"
    assert attempts[0]["attempted_provider_call"] is False
    assert attempts[0]["cooldown_scope"] == "none"
    assert attempts[0].get("cooldown_seconds", 0.0) == 0.0
    assert attempts[0]["failure_phase"] == "cursor_session_continuation"
    assert attempts[0]["source_error"]
    assert attempts[1]["error_class"] == "rate_limited"
    assert publication_calls == []
    assert routing_state.codex.cooldown_until_monotonic_by_key == {}
    assert routing_state.codex.candidate_semantic_ineligibility_by_key == {}


def _ohmypi_many_function_calls_body(
    *,
    function_call_count: int,
    include_cursor_reasoning: bool = True,
) -> dict[str, Any]:
    """Ohmypi-shaped sota-xai skip body with completed function_call pairs."""

    body: dict[str, Any] = {
        "model": "sota-xai",
        "tools": [
            {
                "type": "function",
                "name": "glob",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                },
            }
        ],
        "input": [{"role": "user", "content": "run many tools"}],
    }
    if include_cursor_reasoning:
        body["input"].append(
            {
                "type": "reasoning",
                "encrypted_content": "cursor-owned-ciphertext-must-not-leak",
                "summary": [{"type": "summary_text", "text": "workspace listing"}],
            }
        )
    for index in range(function_call_count):
        call_id = f"call-{index:04d}"
        body["input"].extend(
            [
                {
                    "type": "function_call",
                    "name": "glob",
                    "call_id": call_id,
                    "arguments": '{"path":"*"}',
                    "aawm_route_identity": {"alias": "sota-xai"},
                },
                {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": f"out-{index}\n",
                },
            ]
        )
    return body


def _ohmypi_sota_xai_round3_history_body() -> dict[str, Any]:
    """Round-3 Ohmypi sota-xai skip body representative of alpha-error e08b20ec."""

    return {
        "model": "sota-xai",
        "tools": [
            {
                "type": "function",
                "name": "glob",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                },
            }
        ],
        "input": [
            {"role": "user", "content": "just a test"},
            {
                "type": "message",
                "role": "assistant",
                "content": "I'm here. Test received — all good.",
                "aawm_route_identity": {"alias": "sota-xai"},
            },
            {"role": "user", "content": "how about now"},
            {
                "type": "message",
                "role": "assistant",
                "content": "I'll check the current workspace.",
                "aawm_route_identity": {"alias": "sota-xai"},
            },
            {
                "type": "function_call",
                "name": "glob",
                "call_id": "call-62b9d1ee-22f3-4301-8747-2935d56f4f69-0",
                "arguments": '{"path":"*"}',
                "aawm_route_identity": {"alias": "sota-xai"},
            },
            {
                "type": "function_call_output",
                "call_id": "call-62b9d1ee-22f3-4301-8747-2935d56f4f69-0",
                "output": "tiny_test.bed\n",
            },
            {
                "type": "reasoning",
                "encrypted_content": "cursor-owned-ciphertext-must-not-leak",
                "summary": [{"type": "summary_text", "text": "workspace listing"}],
            },
            {"role": "user", "content": "just 1 more test"},
            {
                "type": "message",
                "role": "assistant",
                "content": "Still here.",
                "aawm_route_identity": {"alias": "sota-xai"},
            },
        ],
    }


def _mapped_cursor_continuation_proxy_exception(
    cursor_candidate: dict[str, Any],
    *,
    previous_response_id: Optional[str] = None,
    replay_state: Any = None,
) -> ProxyException:
    from litellm.llms.cursor_agent.connect import CursorConnectError
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
        codex_candidate_calls,
    )

    if previous_response_id is not None and replay_state is not None:
        with pytest.raises(CursorConnectError) as source_exc_info:
            codex_candidate_calls._raise_cursor_session_continuation_unavailable(
                previous_response_id=previous_response_id,
                replay_state=replay_state,
            )
        source_exc = source_exc_info.value
    else:
        source_exc = CursorConnectError(
            "missing retained session",
            status_code=409,
        )
        setattr(
            source_exc,
            codex_candidate_calls._CURSOR_SESSION_CONTINUATION_FAILURE_MARKER,
            True,
        )
    with pytest.raises(ProxyException) as mapped_exc_info:
        codex_candidate_calls._raise_cursor_agent_alias_error(
            exc=source_exc,
            candidate=cursor_candidate,
        )
    return mapped_exc_info.value


def _install_session_owner_redis_test_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> Any:
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        durable as durable_mod,
    )
    from tests.test_litellm.proxy.pass_through_endpoints.test_d1_612_session_affinity import (
        _FakeDualCache,
        _FakeRedisCache,
    )

    redis_cache = _FakeRedisCache()
    monkeypatch.setattr(
        durable_mod,
        "get_aawm_alias_routing_dual_cache",
        lambda: _FakeDualCache(redis_cache),
    )
    monkeypatch.setattr(
        durable_mod,
        "get_aawm_alias_routing_state_namespace",
        lambda: "test-ns",
    )
    return redis_cache


def _cursor_skip_rebind_handle_alias_harness(  # noqa: PLR0915
    monkeypatch: pytest.MonkeyPatch,
    *,
    leftover: Any,
    suppress_request_call_id: bool = False,
    gate_replay_safe: Optional[bool] = None,
    rebuilt_body_override: Optional[dict[str, Any]] = None,
    use_ohmypi_round3_body: bool = False,
    use_ohmypi_function_call_count: Optional[int] = None,
    include_previous_response_id: bool = False,
    drive_shipped_builder: bool = False,
    use_native_owner_lifecycle: bool = False,
    expect_rebuild: bool = True,
) -> SimpleNamespace:
    """Drive ``handle_alias_route`` Cursor skip with the real rebind helper."""

    from starlette.datastructures import State

    from litellm.llms.cursor_agent.connect import CursorConnectError
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
        codex_candidate_calls,
    )
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        attempt_records,
    )

    cursor_candidate = {
        "provider": "cursor_agent",
        "model": "cursor_agent/cursor-grok-4.6-high",
        "route_family": "codex_cursor_agent_aiserver_adapter",
    }
    xai_candidate = {
        "provider": "xai",
        "model": "xai/grok-4.6",
        "route_family": "codex_grok_native_responses_adapter",
    }
    replay_messages: list[dict[str, Any]] = []
    replay_tools: list[dict[str, Any]] = []
    selections = [
        {
            "candidate": cursor_candidate,
            "lane_key": "cursor_agent_cli",
            "cooldown_key": "cursor_agent:cursor-grok-4.6-high",
            "selection_reason": "first_available",
            "has_account_bound_state": True,
            "in_flight_session": True,
        },
        {
            "candidate": xai_candidate,
            "lane_key": "xai_native",
            "cooldown_key": "xai:grok-4.6",
            "selection_reason": "next_available",
            "has_account_bound_state": True,
            "in_flight_session": True,
        },
    ]
    if use_ohmypi_function_call_count is not None:
        prepared_body = _ohmypi_many_function_calls_body(
            function_call_count=use_ohmypi_function_call_count,
        )
        if include_previous_response_id:
            prepared_body = {
                **prepared_body,
                "previous_response_id": "cursor-unretained-ohmypi",
            }
        replay_tools = prepared_body["tools"]
        mapped_exc = _mapped_cursor_continuation_proxy_exception(cursor_candidate)
    elif use_ohmypi_round3_body:
        prepared_body = _ohmypi_sota_xai_round3_history_body()
        if include_previous_response_id:
            prepared_body = {
                **prepared_body,
                "previous_response_id": "cursor-unretained-ohmypi",
            }
        replay_tools = prepared_body["tools"]
        mapped_exc = _mapped_cursor_continuation_proxy_exception(cursor_candidate)
    else:
        replay_messages = [
            {
                "role": "user",
                "content": "Complete the original assignment in /workspace.",
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "pwd-call",
                        "type": "function",
                        "function": {
                            "name": "exec_command",
                            "arguments": '{"cmd":"pwd","workdir":"/workspace"}',
                        },
                    }
                ],
            },
        ]
        replay_tools = [{"type": "function", "function": {"name": "exec_command"}}]
        prepared_body = {
            "model": "sota-xai",
            "previous_response_id": "cursor-unretained",
            "tools": replay_tools,
            "input": [
                {
                    "type": "function_call_output",
                    "call_id": "pwd-call",
                    "output": "/workspace",
                },
            ],
        }
        codex_candidate_calls._store_cursor_replay_state(
            "cursor-unretained",
            messages=replay_messages,
            tools=replay_tools,
        )
        replay_state = codex_candidate_calls._peek_cursor_replay_state(
            "cursor-unretained"
        )
        with pytest.raises(CursorConnectError) as source_exc_info:
            codex_candidate_calls._raise_cursor_session_continuation_unavailable(
                previous_response_id="cursor-unretained",
                replay_state=replay_state,
            )
        with pytest.raises(ProxyException) as mapped_exc_info:
            codex_candidate_calls._raise_cursor_agent_alias_error(
                exc=source_exc_info.value,
                candidate=cursor_candidate,
            )
        mapped_exc = mapped_exc_info.value
    if rebuilt_body_override is not None:
        rebuilt_request_body = dict(rebuilt_body_override)
    else:
        rebuilt_request_body = (
            codex_candidate_calls._build_cursor_replay_safe_fresh_dispatch_body(
                prepared_body,
                continuation_exc=mapped_exc,
            )
        )
    if expect_rebuild:
        assert rebuilt_request_body is not None
    else:
        assert rebuilt_request_body is None

    class _NoCallIdState(State):
        def __setattr__(self, name: str, value: Any) -> None:
            if name == "aawm_alias_request_litellm_call_id":
                return
            super().__setattr__(name, value)

    request = SimpleNamespace(
        headers={},
        state=_NoCallIdState() if suppress_request_call_id else State(),
    )
    session_affinity.set_request_session_owner_lease(request, leftover)

    if rebuilt_body_override is not None and not drive_shipped_builder:
        monkeypatch.setattr(
            codex_candidate_calls,
            "_build_cursor_replay_safe_fresh_dispatch_body",
            lambda *_args, **_kwargs: dict(rebuilt_body_override),
        )
    if suppress_request_call_id:
        monkeypatch.setattr(
            attempt_records,
            "_bind_auto_agent_alias_request_identity",
            lambda _request: None,
        )
        monkeypatch.setattr(
            session_affinity,
            "resolve_canonical_session_identity",
            lambda *_args, **_kwargs: None,
        )

    routing_state = AliasRoutingStateManager()
    monkeypatch.setattr(candidate_loop, "alias_routing_state", routing_state)
    selection_calls: list[dict[str, Any]] = []
    provider_calls: list[str] = []
    candidate_bodies: list[dict[str, Any]] = []
    metadata_attempts: list[list[dict[str, Any]]] = []
    guard_calls: list[dict[str, Any]] = []
    finalize_calls: list[tuple[Any, dict[str, Any], Any]] = []
    redis_cache = None
    if use_native_owner_lifecycle:
        redis_cache = _install_session_owner_redis_test_runtime(monkeypatch)

    async def _select(**kwargs: Any) -> dict[str, Any]:
        selection_calls.append(kwargs)
        if not selections:
            raise AssertionError("candidate loop selected more than two candidates")
        return dict(selections.pop(0))

    async def _perform(
        *,
        candidate: dict[str, Any],
        candidate_body: dict[str, Any],
    ) -> object:
        provider_calls.append(str(candidate["provider"]))
        candidate_bodies.append(candidate_body)
        if candidate["provider"] == "cursor_agent":
            if include_previous_response_id or (
                not use_ohmypi_round3_body and use_ohmypi_function_call_count is None
            ):
                assert candidate_body.get("previous_response_id") == prepared_body.get(
                    "previous_response_id"
                )
            raise mapped_exc
        assert "previous_response_id" not in candidate_body
        if use_ohmypi_round3_body or use_ohmypi_function_call_count is not None:
            assert rebuilt_request_body is not None
            assert candidate_body["input"] == rebuilt_request_body["input"]
            assert all(
                item.get("type") != "reasoning"
                for item in candidate_body.get("input", [])
            )
            assert "cursor-owned-ciphertext-must-not-leak" not in json.dumps(
                candidate_body
            )
            function_calls = [
                item
                for item in candidate_body.get("input", [])
                if item.get("type") == "function_call"
            ]
            assert function_calls
            if use_ohmypi_function_call_count is not None:
                assert len(function_calls) == use_ohmypi_function_call_count
                assert [item["call_id"] for item in function_calls] == [
                    f"call-{index:04d}"
                    for index in range(use_ohmypi_function_call_count)
                ]
            else:
                assert function_calls[0]["call_id"] == (
                    "call-62b9d1ee-22f3-4301-8747-2935d56f4f69-0"
                )
        return {"candidate": candidate["model"]}

    async def _no_active_cooldown(_key: str) -> tuple[float, str]:
        return 0.0, "memory"

    async def _noop_async(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def _noop_owner_guard(**_kwargs: Any) -> object:
        return SimpleNamespace(
            decision=SimpleNamespace(value="no_session"),
            reservation_token=None,
            held_reservation=False,
            provenance=None,
        )

    async def _native_owner_guard(**kwargs: Any) -> object:
        guard_calls.append(kwargs)
        return await session_affinity.ensure_session_owner_guard_for_request(**kwargs)

    async def _native_finalize(lease: Any, **kwargs: Any) -> object:
        result = await session_affinity.finalize_session_owner_lease_on_success(
            lease,
            **kwargs,
        )
        finalize_calls.append((lease, kwargs, result))
        return result

    async def _owner_guard(**kwargs: Any) -> object:
        if use_native_owner_lifecycle:
            candidate = kwargs.get("candidate") or {}
            if candidate.get("provider") == "xai":
                return await _native_owner_guard(**kwargs)
        return await _noop_owner_guard(**kwargs)

    class _Admission:
        async def admit_selected_candidate(self, **_kwargs: Any) -> object:
            return SimpleNamespace(allowed=True, lease=None)

        async def release_provider_lane_admission(self, _lease: object) -> None:
            return None

    def _add_candidate_metadata(
        body: dict[str, Any],
        *,
        selection: dict[str, Any],
        attempts: list[dict[str, Any]],
        **_kwargs: Any,
    ) -> dict[str, Any]:
        metadata_attempts.append(attempts)
        rebuilt = dict(body)
        rebuilt["model"] = selection["candidate"]["model"]
        return rebuilt

    def _gate_replay_safe(body: dict[str, Any]) -> bool:
        if gate_replay_safe is not None:
            return gate_replay_safe
        return session_affinity.is_replay_safe_session_owner_redispatch_body(body)

    def _rebind_cursor_skip(
        request: Any,
        *,
        rebuilt_body: Any,
        base_session_identity: Any = None,
    ) -> bool:
        # handle_alias_route always binds a request call-id. Strip it here so
        # the real helper can still exercise its no-identity False path.
        if suppress_request_call_id:
            state = getattr(request, "state", None)
            if state is not None:
                setattr(state, "aawm_alias_request_litellm_call_id", None)
                setattr(state, "aawm_alias_request_context", None)
            leftover_now = session_affinity.get_request_session_owner_lease(request)
            if leftover_now is not None:
                leftover_now.session_identity = None
            base_session_identity = None
        return session_affinity.rebind_request_session_owner_after_cursor_replay_skip(
            request,
            rebuilt_body=rebuilt_body,
            base_session_identity=base_session_identity,
        )

    session_affinity_seam = SimpleNamespace(
        DEFAULT_COMPETING_RESERVATION_RETRY_ATTEMPTS=(
            session_affinity.DEFAULT_COMPETING_RESERVATION_RETRY_ATTEMPTS
        ),
        set_competing_reservation_log_deferred=(
            session_affinity.set_competing_reservation_log_deferred
        ),
        is_replay_safe_session_owner_redispatch_body=_gate_replay_safe,
        classify_session_owner_replay_safety_body=(
            session_affinity.classify_session_owner_replay_safety_body
        ),
        validate_cursor_replay_matches_body=(
            session_affinity.validate_cursor_replay_matches_body
        ),
        set_validated_cursor_replay=session_affinity.set_validated_cursor_replay,
        resolve_canonical_session_identity=(
            session_affinity.resolve_canonical_session_identity
        ),
        get_request_codex_auto_review_parent_session_identity=(
            session_affinity.get_request_codex_auto_review_parent_session_identity
        ),
        build_session_owner_attributes=(
            session_affinity.build_session_owner_attributes
            if use_native_owner_lifecycle
            else (lambda **_kwargs: {})
        ),
        ensure_session_owner_guard_for_request=_owner_guard,
        get_request_session_owner_lease=(
            session_affinity.get_request_session_owner_lease
        ),
        set_request_session_owner_lease=(
            session_affinity.set_request_session_owner_lease
        ),
        activate_session_owner_redispatch_effective_identity=(
            session_affinity.activate_session_owner_redispatch_effective_identity
        ),
        clear_non_held_request_session_owner_lease=(
            session_affinity.clear_non_held_request_session_owner_lease
        ),
        reset_released_request_session_owner_guard=(
            session_affinity.reset_released_request_session_owner_guard
        ),
        get_request_effective_session_identity=(
            session_affinity.get_request_effective_session_identity
        ),
        request_has_effective_session_identity=(
            session_affinity.request_has_effective_session_identity
        ),
        rebind_request_session_owner_after_cursor_replay_skip=_rebind_cursor_skip,
        raise_session_owner_redispatch_required=(
            session_affinity.raise_session_owner_redispatch_required
        ),
        get_session_owner_continuity_receipt=(
            session_affinity.get_session_owner_continuity_receipt
        ),
        finalize_session_owner_lease_on_success=(
            _native_finalize if use_native_owner_lifecycle else _noop_async
        ),
        finalize_session_owner_lease_on_failure=(
            session_affinity.finalize_session_owner_lease_on_failure
            if use_native_owner_lifecycle
            else _noop_async
        ),
        SessionOwnerMutationOutcome=session_affinity.SessionOwnerMutationOutcome,
        SessionOwnerGuardDecision=session_affinity.SessionOwnerGuardDecision,
    )

    monkeypatch.setattr(
        candidate_loop,
        "_session_affinity_mod",
        lambda: session_affinity_seam,
    )
    monkeypatch.setattr(candidate_loop, "_admission_mod", lambda: _Admission())
    monkeypatch.setattr(lpe, "_record_codex_failure_evidence", lambda **_kwargs: None)
    monkeypatch.setattr(
        lpe,
        "_plan_codex_oauth_account_failover",
        lambda *_args, **_kwargs: False,
    )
    monkeypatch.setattr(
        lpe,
        "_exclude_codex_auto_agent_request_local_candidate_without_cooldown",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        lpe,
        "execute_cooldown_publication_transaction",
        _noop_async,
    )

    async def _run() -> object:
        return await candidate_loop.handle_alias_route(
            SimpleNamespace(
                select_candidate_fn=_select,
                perform_candidate_request_fn=_perform,
                resolve_cooldown_publication_fn=(
                    lpe._resolve_auto_agent_cooldown_publication_plan
                ),
                publish_cooldown_memory_fn=_noop_async,
                persist_cooldown_fn=_noop_async,
                set_session_affinity_fn=_noop_async,
                add_alias_metadata_fn=_add_candidate_metadata,
                raise_redispatch_fn=lambda **_kwargs: (_ for _ in ()).throw(
                    AssertionError("failed Cursor skip rebind must not use alias redispatch")
                ),
            ),
            alias_family="codex_auto_agent",
            alias_model="sota-xai",
            request=request,
            prepared_request_body=prepared_body,
            max_candidate_attempts=2,
            get_active_cooldown_state_fn=_no_active_cooldown,
            attempts_metadata_key="attempts",
            skipped_candidates_metadata_key="skipped",
            no_candidate_detail="no candidates",
            log_label="Codex",
        )

    return SimpleNamespace(
        run=_run,
        request=request,
        leftover=leftover,
        provider_calls=provider_calls,
        selection_calls=selection_calls,
        candidate_bodies=candidate_bodies,
        metadata_attempts=metadata_attempts,
        guard_calls=guard_calls,
        finalize_calls=finalize_calls,
        rebuilt_request_body=rebuilt_request_body,
        prepared_body=prepared_body,
        xai_candidate=xai_candidate,
        redis_cache=redis_cache,
    )


@pytest.mark.asyncio
async def test_candidate_loop_cursor_skip_failed_rebind_no_identity_raises_before_xai(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    leftover = session_affinity.SessionOwnerLease(
        session_identity=None,
        reservation_token=None,
        held_reservation=False,
        decision=session_affinity.SessionOwnerGuardDecision.UNOWNED_RESERVED.value,
    )
    harness = _cursor_skip_rebind_handle_alias_harness(
        monkeypatch,
        leftover=leftover,
        suppress_request_call_id=True,
    )

    with pytest.raises(HTTPException) as caught:
        await harness.run()

    assert caught.value.status_code == 409
    detail = caught.value.detail
    assert detail["error"]["code"] == "aawm_session_owner_redispatch_required"
    assert detail["failure_phase"] == "session_owner_redispatch_missing_identity"
    assert detail["attempted_provider_call"] is False
    assert detail.get("canonical_session_identity") is None
    assert harness.provider_calls == ["cursor_agent"]
    assert len(harness.selection_calls) == 1
    assert session_affinity.get_request_session_owner_lease(harness.request) is None
    assert session_affinity.get_request_effective_session_identity(harness.request) is None
    attempts = harness.metadata_attempts[-1]
    assert attempts[0]["attempted_provider_call"] is False
    assert attempts[0]["provider_attempt_budget_refunded"] is True


@pytest.mark.asyncio
async def test_candidate_loop_cursor_skip_failed_rebind_live_reservation_preserves_lease(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    leftover = session_affinity.SessionOwnerLease(
        session_identity="cursor-live",
        reservation_token="tok-live",
        held_reservation=True,
        released=False,
        promoted=False,
    )
    harness = _cursor_skip_rebind_handle_alias_harness(
        monkeypatch,
        leftover=leftover,
    )

    with pytest.raises(HTTPException) as caught:
        await harness.run()

    assert caught.value.status_code == 409
    detail = caught.value.detail
    assert detail["error"]["code"] == "aawm_session_owner_redispatch_required"
    assert detail["failure_phase"] == "session_owner_held_lease_on_identity_transition"
    assert detail["attempted_provider_call"] is False
    assert harness.provider_calls == ["cursor_agent"]
    assert len(harness.selection_calls) == 1
    assert session_affinity.get_request_session_owner_lease(harness.request) is leftover
    assert leftover.held_reservation is True
    assert leftover.reservation_token == "tok-live"


@pytest.mark.asyncio
async def test_candidate_loop_cursor_skip_failed_rebind_promoted_owner_preserves_lease(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    leftover = session_affinity.SessionOwnerLease(
        session_identity="cursor-owned",
        reservation_token="tok-owned",
        held_reservation=False,
        promoted=True,
    )
    harness = _cursor_skip_rebind_handle_alias_harness(
        monkeypatch,
        leftover=leftover,
    )

    with pytest.raises(HTTPException) as caught:
        await harness.run()

    assert caught.value.status_code == 409
    detail = caught.value.detail
    assert detail["error"]["code"] == "aawm_session_owner_redispatch_required"
    assert detail["failure_phase"] == "session_owner_request_lease_identity_conflict"
    assert detail["attempted_provider_call"] is False
    assert harness.provider_calls == ["cursor_agent"]
    assert len(harness.selection_calls) == 1
    assert session_affinity.get_request_session_owner_lease(harness.request) is leftover
    assert leftover.promoted is True


@pytest.mark.asyncio
async def test_candidate_loop_cursor_skip_failed_rebind_previous_response_id_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    leftover = session_affinity.SessionOwnerLease(
        session_identity="cursor-turn-1",
        held_reservation=False,
        reservation_token=None,
    )
    unsafe_body = {
        "model": "sota-xai",
        "previous_response_id": "resp_cursor_owned",
        "input": [{"type": "function_call_output", "call_id": "x", "output": "."}],
    }
    harness = _cursor_skip_rebind_handle_alias_harness(
        monkeypatch,
        leftover=leftover,
        gate_replay_safe=True,
        rebuilt_body_override=unsafe_body,
    )

    with pytest.raises(HTTPException) as caught:
        await harness.run()

    assert caught.value.status_code == 409
    detail = caught.value.detail
    assert detail["error"]["code"] == "aawm_session_owner_redispatch_required"
    assert detail["failure_phase"] == "session_owner_redispatch_previous_response_id"
    assert detail["attempted_provider_call"] is False
    assert harness.provider_calls == ["cursor_agent"]
    assert len(harness.selection_calls) == 1
    assert session_affinity.get_request_session_owner_lease(harness.request) is leftover
    assert session_affinity.get_request_effective_session_identity(harness.request) is None


@pytest.mark.asyncio
async def test_candidate_loop_cursor_skip_successful_rebind_still_tries_next_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    leftover = session_affinity.SessionOwnerLease(
        session_identity="cursor-turn-1",
        cache_key="cursor-turn-1",
        reservation_token=None,
        held_reservation=False,
        decision=session_affinity.SessionOwnerGuardDecision.UNOWNED_RESERVED.value,
    )
    harness = _cursor_skip_rebind_handle_alias_harness(
        monkeypatch,
        leftover=leftover,
    )

    response = await harness.run()

    assert response == {"candidate": harness.xai_candidate["model"]}
    assert harness.provider_calls == ["cursor_agent", "xai"]
    assert len(harness.selection_calls) == 2
    assert harness.selection_calls[1]["excluded_candidate_keys"] == frozenset(
        {"cursor_agent:cursor-grok-4.6-high"}
    )
    assert session_affinity.get_request_session_owner_lease(harness.request) is None
    effective = session_affinity.get_request_effective_session_identity(harness.request)
    assert effective is not None
    assert effective.startswith(
        session_affinity._SESSION_OWNER_REDISPATCH_EFFECTIVE_IDENTITY_PREFIX
    )


@pytest.mark.asyncio
async def test_candidate_loop_ohmypi_cursor_skip_handoff_promotes_native_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    leftover = session_affinity.SessionOwnerLease(
        session_identity="cursor-turn-ohmypi",
        cache_key="cursor-turn-ohmypi",
        reservation_token=None,
        held_reservation=False,
        decision=session_affinity.SessionOwnerGuardDecision.UNOWNED_RESERVED.value,
    )
    harness = _cursor_skip_rebind_handle_alias_harness(
        monkeypatch,
        leftover=leftover,
        use_ohmypi_round3_body=True,
        drive_shipped_builder=True,
        use_native_owner_lifecycle=True,
    )

    response = await harness.run()

    assert response == {"candidate": harness.xai_candidate["model"]}
    assert harness.provider_calls == ["cursor_agent", "xai"]
    assert len(harness.selection_calls) == 2
    assert harness.selection_calls[0]["request_body"] is harness.prepared_body
    assert harness.selection_calls[1]["request_body"]["input"] == (
        harness.rebuilt_request_body["input"]
    )
    assert "previous_response_id" not in harness.selection_calls[1]["request_body"]
    assert "previous_response_id" not in harness.rebuilt_request_body
    assert "previous_response_id" not in harness.prepared_body
    assert all(
        item.get("type") != "reasoning" for item in harness.candidate_bodies[1]["input"]
    )
    assert "cursor-owned-ciphertext-must-not-leak" not in json.dumps(
        harness.candidate_bodies[1]
    )
    effective = session_affinity.get_request_effective_session_identity(harness.request)
    assert effective is not None
    assert effective.startswith(
        session_affinity._SESSION_OWNER_REDISPATCH_EFFECTIVE_IDENTITY_PREFIX
    )
    assert harness.guard_calls
    assert all(
        call["candidate"]["provider"] == "xai" for call in harness.guard_calls
    )
    assert harness.finalize_calls
    _lease, _kwargs, finalize_result = harness.finalize_calls[-1]
    assert finalize_result is not None
    assert finalize_result.outcome is session_affinity.SessionOwnerMutationOutcome.PROMOTED
    assert _lease.promoted is True
    promoted_lease = session_affinity.get_request_session_owner_lease(harness.request)
    assert promoted_lease is not None
    assert promoted_lease.promoted is True
    assert promoted_lease.session_identity == effective


@pytest.mark.asyncio
async def test_candidate_loop_ohmypi_cursor_skip_failed_rebind_live_reservation_before_xai(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    leftover = session_affinity.SessionOwnerLease(
        session_identity="cursor-live",
        reservation_token="tok-live",
        held_reservation=True,
        released=False,
        promoted=False,
    )
    harness = _cursor_skip_rebind_handle_alias_harness(
        monkeypatch,
        leftover=leftover,
        use_ohmypi_round3_body=True,
        drive_shipped_builder=True,
    )

    with pytest.raises(HTTPException) as caught:
        await harness.run()

    assert caught.value.status_code == 409
    detail = caught.value.detail
    assert detail["error"]["code"] == "aawm_session_owner_redispatch_required"
    assert detail["failure_phase"] == "session_owner_held_lease_on_identity_transition"
    assert detail["attempted_provider_call"] is False
    assert harness.provider_calls == ["cursor_agent"]
    assert len(harness.selection_calls) == 1
    assert session_affinity.get_request_session_owner_lease(harness.request) is leftover
    assert leftover.held_reservation is True
    assert leftover.reservation_token == "tok-live"
    assert "cursor-owned-ciphertext-must-not-leak" not in json.dumps(
        harness.rebuilt_request_body
    )
    assert any(
        item.get("type") == "function_call"
        for item in harness.rebuilt_request_body["input"]
    )


@pytest.mark.asyncio
async def test_candidate_loop_ohmypi_cursor_skip_failed_rebind_previous_response_id_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    leftover = session_affinity.SessionOwnerLease(
        session_identity="cursor-turn-ohmypi",
        held_reservation=False,
        reservation_token=None,
    )
    unsafe_body = {
        **_ohmypi_sota_xai_round3_history_body(),
        "previous_response_id": "resp_cursor_owned",
    }
    harness = _cursor_skip_rebind_handle_alias_harness(
        monkeypatch,
        leftover=leftover,
        use_ohmypi_round3_body=True,
        gate_replay_safe=True,
        rebuilt_body_override=unsafe_body,
    )

    with pytest.raises(HTTPException) as caught:
        await harness.run()

    assert caught.value.status_code == 409
    detail = caught.value.detail
    assert detail["error"]["code"] == "aawm_session_owner_redispatch_required"
    assert detail["failure_phase"] == "session_owner_redispatch_previous_response_id"
    assert detail["attempted_provider_call"] is False
    assert harness.provider_calls == ["cursor_agent"]
    assert len(harness.selection_calls) == 1
    assert session_affinity.get_request_session_owner_lease(harness.request) is leftover
    assert session_affinity.get_request_effective_session_identity(harness.request) is None


@pytest.mark.asyncio
async def test_candidate_loop_ohmypi_cursor_skip_handoff_38_function_call_pairs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
        codex_candidate_calls,
    )

    leftover = session_affinity.SessionOwnerLease(
        session_identity="cursor-turn-ohmypi-38",
        cache_key="cursor-turn-ohmypi-38",
        reservation_token=None,
        held_reservation=False,
        decision=session_affinity.SessionOwnerGuardDecision.UNOWNED_RESERVED.value,
    )
    harness = _cursor_skip_rebind_handle_alias_harness(
        monkeypatch,
        leftover=leftover,
        use_ohmypi_function_call_count=38,
        drive_shipped_builder=True,
        use_native_owner_lifecycle=True,
    )

    response = await harness.run()

    assert response == {"candidate": harness.xai_candidate["model"]}
    assert harness.provider_calls == ["cursor_agent", "xai"]
    assert len(harness.selection_calls) == 2
    rebuilt_input = harness.rebuilt_request_body["input"]
    assert harness.selection_calls[1]["request_body"]["input"] == rebuilt_input
    assert "previous_response_id" not in harness.selection_calls[1]["request_body"]
    function_calls = [
        item for item in rebuilt_input if item.get("type") == "function_call"
    ]
    function_outputs = [
        item for item in rebuilt_input if item.get("type") == "function_call_output"
    ]
    assert len(function_calls) == 38
    assert len(function_outputs) == 38
    assert all(item.get("type") != "reasoning" for item in rebuilt_input)
    assert "cursor-owned-ciphertext-must-not-leak" not in json.dumps(
        harness.candidate_bodies[1]
    )
    effective = session_affinity.get_request_effective_session_identity(harness.request)
    assert effective is not None
    assert effective.startswith(
        session_affinity._SESSION_OWNER_REDISPATCH_EFFECTIVE_IDENTITY_PREFIX
    )
    _lease, _kwargs, finalize_result = harness.finalize_calls[-1]
    assert (
        finalize_result.outcome
        is session_affinity.SessionOwnerMutationOutcome.PROMOTED
    )
    assert 43 <= codex_candidate_calls._CURSOR_REPLAY_MAX_STOCK_FUNCTION_CALLS


@pytest.mark.asyncio
async def test_candidate_loop_ohmypi_cursor_skip_handoff_43_function_call_pairs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    leftover = session_affinity.SessionOwnerLease(
        session_identity="cursor-turn-ohmypi-43",
        cache_key="cursor-turn-ohmypi-43",
        reservation_token=None,
        held_reservation=False,
        decision=session_affinity.SessionOwnerGuardDecision.UNOWNED_RESERVED.value,
    )
    harness = _cursor_skip_rebind_handle_alias_harness(
        monkeypatch,
        leftover=leftover,
        use_ohmypi_function_call_count=43,
        drive_shipped_builder=True,
        use_native_owner_lifecycle=True,
    )

    response = await harness.run()

    assert response == {"candidate": harness.xai_candidate["model"]}
    assert harness.provider_calls == ["cursor_agent", "xai"]
    rebuilt_input = harness.rebuilt_request_body["input"]
    function_calls = [
        item for item in rebuilt_input if item.get("type") == "function_call"
    ]
    function_outputs = [
        item for item in rebuilt_input if item.get("type") == "function_call_output"
    ]
    assert len(function_calls) == 43
    assert len(function_outputs) == 43
    _lease, _kwargs, finalize_result = harness.finalize_calls[-1]
    assert (
        finalize_result.outcome
        is session_affinity.SessionOwnerMutationOutcome.PROMOTED
    )


@pytest.mark.asyncio
async def test_candidate_loop_ohmypi_cursor_skip_rejects_oversized_function_call_graph(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
        codex_candidate_calls,
    )

    leftover = session_affinity.SessionOwnerLease(
        session_identity="cursor-turn-ohmypi-oversize",
        held_reservation=False,
        reservation_token=None,
    )
    oversized = codex_candidate_calls._CURSOR_REPLAY_MAX_STOCK_FUNCTION_CALLS + 1
    harness = _cursor_skip_rebind_handle_alias_harness(
        monkeypatch,
        leftover=leftover,
        use_ohmypi_function_call_count=oversized,
        drive_shipped_builder=True,
        expect_rebuild=False,
    )

    with pytest.raises(HTTPException) as caught:
        await harness.run()

    assert caught.value.status_code == 409
    assert caught.value.detail["error"]["code"] == (
        "aawm_codex_auto_agent_candidate_ineligible"
    )
    assert harness.provider_calls == ["cursor_agent"]
    assert len(harness.selection_calls) == 1
    attempts = harness.metadata_attempts[-1]
    reject = attempts[0][
        codex_candidate_calls._CURSOR_REPLAY_FRESH_DISPATCH_REJECT_FIELD
    ]
    assert reject["reason"] == "function_call_count"
    assert reject["stage"] == "stock_full_history"
    assert attempts[0]["error_class"] == "continuation_state_unavailable"
    assert attempts[0]["attempted_provider_call"] is False
    assert 43 < oversized


@pytest.mark.asyncio
async def test_candidate_loop_cursor_sanitized_proto_structure_reaches_attempt_and_terminal_audit(  # noqa: PLR0915
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.llms.cursor_agent.connect import (
        CursorConnectProtocolError,
    )
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
        codex_candidate_calls,
    )

    candidate = {
        "provider": "cursor_agent",
        "model": "cursor_agent/cursor-grok-4.6-high",
        "route_family": "codex_cursor_agent_aiserver_adapter",
    }
    selection = {
        "candidate": candidate,
        "lane_key": "cursor_agent_cli",
        "cooldown_key": "cursor_agent:cursor-grok-4.6-high",
        "selection_reason": "first_available",
        "skipped": [],
    }
    secret_prompt = "PROMPT_VALUE_MUST_NOT_APPEAR"
    secret_output = "OUTPUT_VALUE_MUST_NOT_APPEAR"
    secret_tool_description = "TOOL_SCHEMA_MUST_NOT_APPEAR"
    body = {
        "model": "work",
        "previous_response_id": "cursor-unretained",
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": secret_prompt,
            },
            {
                "type": "function_call_output",
                "call_id": "call-opaque-secret",
                "output": secret_output,
            },
        ],
        "stream": False,
        "tools": [
            {
                "type": "function",
                "name": "secret-tool",
                "description": secret_tool_description,
                "parameters": {"type": "object"},
            },
            {"type": "custom", "description": secret_tool_description},
        ],
    }
    expected_structure = {
        "fields": [
            {
                "field_number": 1,
                "wire_type": 0,
                "payload_length": 1,
            },
            {
                "field_number": 4,
                "wire_type": 2,
                "payload_length": 12,
                "nested_fields": [
                    {
                        "field_number": 2,
                        "wire_type": 2,
                        "payload_length": 16,
                    }
                ],
            },
        ]
    }
    source_exc = CursorConnectProtocolError(
        "Cursor Agent requested unsupported local exec operation field 4.",
        body={
            "fields": [
                {
                    "field_number": 1,
                    "wire_type": 0,
                    "payload_length": 1,
                    "value": "secret-command",
                },
                {
                    "field_number": 4,
                    "wire_type": 2,
                    "payload_length": 12,
                    "nested_fields": [
                        {
                            "field_number": 2,
                            "wire_type": 2,
                            "payload_length": 16,
                            "value": "/secret/workspace",
                        }
                    ],
                },
            ],
            "raw": b"opaque-provider-bytes",
        },
    )
    setattr(
        source_exc,
        codex_candidate_calls._CURSOR_SESSION_CONTINUATION_FAILURE_MARKER,
        True,
    )
    with pytest.raises(ProxyException) as mapped_exc_info:
        codex_candidate_calls._raise_cursor_agent_alias_error(
            exc=source_exc,
            candidate=candidate,
        )
    mapped_exc = mapped_exc_info.value
    field_name = codex_candidate_calls._CURSOR_SANITIZED_PROTO_STRUCTURE_FIELD
    assert mapped_exc.detail[field_name] == expected_structure
    assert getattr(
        mapped_exc,
        codex_candidate_calls._CURSOR_SESSION_CONTINUATION_FAILURE_MARKER,
    )

    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/openai_passthrough/v1/responses",
            "headers": [
                (b"user-agent", b"codex-cli/1.0"),
                (b"originator", b"codex_cli_rs"),
            ],
            "query_string": b"",
            "server": ("testserver", 80),
            "client": ("testclient", 123),
            "scheme": "http",
        }
    )
    failure_records: list[dict[str, Any]] = []
    persisted: list[list[dict[str, Any]]] = []
    terminal_records: list[dict[str, Any]] = []
    cooldown_memory_publications: list[dict[str, Any]] = []
    cooldown_persistences: list[dict[str, Any]] = []
    builder_results: list[object] = []
    original_builder = (
        codex_candidate_calls._build_cursor_replay_safe_fresh_dispatch_body
    )

    def _build_and_record(*args: Any, **kwargs: Any) -> object:
        result = original_builder(*args, **kwargs)
        builder_results.append(result)
        return result

    monkeypatch.setattr(
        codex_candidate_calls,
        "_build_cursor_replay_safe_fresh_dispatch_body",
        _build_and_record,
    )

    async def _select(**_kwargs: Any) -> dict[str, Any]:
        return selection

    async def _perform(**_kwargs: Any) -> object:
        raise mapped_exc

    async def _no_active_cooldown(_key: str) -> tuple[float, str]:
        return 0.0, "memory"

    async def _noop_async(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def _owner_guard(**_kwargs: Any) -> object:
        return SimpleNamespace(
            decision=SimpleNamespace(value="no_session"),
            reservation_token=None,
            held_reservation=False,
            provenance=None,
        )

    class _Admission:
        async def admit_selected_candidate(self, **_kwargs: Any) -> object:
            return SimpleNamespace(allowed=True, lease=None)

        async def release_provider_lane_admission(self, _lease: object) -> None:
            return None

    def _record_failure(**kwargs: Any) -> None:
        failure_records.append(kwargs)

    def _capture_cooldown_memory_publication(**kwargs: Any) -> None:
        cooldown_memory_publications.append(kwargs)

    async def _capture_cooldown_persistence(**kwargs: Any) -> None:
        cooldown_persistences.append(kwargs)

    def _add_metadata(
        candidate_body: dict[str, Any],
        *,
        attempts: list[dict[str, Any]],
        **_kwargs: Any,
    ) -> dict[str, Any]:
        return {
            **candidate_body,
            "litellm_metadata": {"codex_auto_agent_attempts": attempts},
        }

    session_affinity = SimpleNamespace(
        DEFAULT_COMPETING_RESERVATION_RETRY_ATTEMPTS=0,
        set_competing_reservation_log_deferred=lambda *_a, **_k: None,
        is_replay_safe_session_owner_redispatch_body=lambda _body: False,
        validate_cursor_replay_matches_body=lambda *_args, **_kwargs: False,
        resolve_canonical_session_identity=lambda *_args, **_kwargs: None,
        get_request_codex_auto_review_parent_session_identity=lambda _request: None,
        build_session_owner_attributes=lambda **_kwargs: {},
        ensure_session_owner_guard_for_request=_owner_guard,
        get_request_session_owner_lease=lambda _request: None,
        finalize_session_owner_lease_on_success=_noop_async,
        finalize_session_owner_lease_on_failure=_noop_async,
        reset_released_request_session_owner_guard=lambda _request: False,
        get_session_owner_continuity_receipt=lambda _request: None,
        SessionOwnerMutationOutcome=SimpleNamespace(
            CONFLICT="conflict",
            ERROR="error",
            NOT_HELD="not_held",
        ),
    )

    class _Services(SimpleNamespace):
        pass

    services = _Services(
        select_candidate_fn=_select,
        perform_candidate_request_fn=_perform,
        resolve_cooldown_publication_fn=lpe._resolve_auto_agent_cooldown_publication_plan,
        publish_cooldown_memory_fn=_capture_cooldown_memory_publication,
        persist_cooldown_fn=_capture_cooldown_persistence,
        set_session_affinity_fn=_noop_async,
        add_alias_metadata_fn=_add_metadata,
        raise_redispatch_fn=lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("Cursor protocol ineligibility must not redispatch")
        ),
    )

    monkeypatch.setattr(candidate_loop, "alias_routing_state", AliasRoutingStateManager())
    monkeypatch.setattr(candidate_loop, "_session_affinity_mod", lambda: session_affinity)
    monkeypatch.setattr(candidate_loop, "_admission_mod", lambda: _Admission())
    monkeypatch.setattr(
        lpe,
        "_record_auto_agent_alias_attempt_failure",
        _record_failure,
    )
    monkeypatch.setattr(
        lpe,
        "_persist_auto_agent_alias_audit_only_events_best_effort",
        lambda events, *, request_body=None: persisted.append(events),
    )
    monkeypatch.setattr(
        lpe,
        "_emit_auto_agent_alias_route_event",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "litellm.proxy.aawm_runtime_error_logging.persist_agent_terminal_error",
        lambda **kwargs: terminal_records.append(kwargs) or True,
    )

    with pytest.raises(HTTPException) as caught:
        await candidate_loop.handle_alias_route(
            services,
            alias_family="codex_auto_agent",
            alias_model="work",
            request=request,
            prepared_request_body=body,
            max_candidate_attempts=1,
            get_active_cooldown_state_fn=_no_active_cooldown,
            attempts_metadata_key="codex_auto_agent_attempts",
            skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
            no_candidate_detail="no candidates",
            log_label="Codex",
        )

    assert caught.value.status_code == 409
    assert caught.value.detail["error"]["code"] == (
        "aawm_codex_auto_agent_candidate_ineligible"
    )
    assert caught.value.detail[field_name] == expected_structure
    assert builder_results == [None]
    assert len(failure_records) == 1
    attempt = failure_records[0]["attempt_record"]
    assert attempt[field_name] == expected_structure
    assert attempt["error_class"] == "continuation_state_unavailable"
    assert attempt["cooldown_scope"] == "none"
    assert attempt.get("cooldown_seconds", 0.0) == 0.0
    assert attempt["attempted_provider_call"] is False
    assert attempt["failure_phase"] == "cursor_session_continuation"
    rejection_field = codex_candidate_calls._CURSOR_REPLAY_FRESH_DISPATCH_REJECT_FIELD
    expected_rejection = {
        "stage": "fresh_body_copy",
        "reason": "replay_state_lookup",
    }
    assert attempt[rejection_field] == expected_rejection
    assert attempt["schema_rejection"]["category"] == "cursor_replay"
    assert attempt["schema_rejection"]["reason"] == "replay_state_lookup"
    assert cooldown_memory_publications == []
    assert cooldown_persistences == []
    assert len(persisted) == 1
    terminal_event = persisted[0][-1]
    assert terminal_event["event_type"] == "no_candidate_available"
    assert terminal_event["failure_class"] == "continuation_state_unavailable"
    assert terminal_event["failure_class"] not in {
        "provider_terminal_error",
        "unclassified",
    }
    assert terminal_event["schema_rejection"] == attempt["schema_rejection"]
    assert terminal_event[rejection_field] == expected_rejection
    assert (
        terminal_event["attempts"][0]["error_class"]
        == "continuation_state_unavailable"
    )
    assert terminal_event["attempts"][0][field_name] == expected_structure
    assert terminal_event["attempts"][0][rejection_field] == expected_rejection
    expected_request_shape_summary = {
        "body_container_type": "object",
        "body_top_level_keys": [
            "input",
            "model",
            "previous_response_id",
            "stream",
            "tools",
        ],
        "previous_response_id_state": "nonempty",
        "input_container_type": "array",
        "input_item_count": 2,
        "input_item_type_counts": {
            "function_call_output": 1,
            "message": 1,
        },
        "input_item_shape_samples": [
            {
                "index": 0,
                "container_type": "object",
                "type": "message",
                "keys": ["content", "role", "type"],
            },
            {
                "index": 1,
                "container_type": "object",
                "type": "function_call_output",
                "keys": ["call_id", "output", "type"],
            },
        ],
        "tool_count": 2,
        "tool_type_counts": {"custom": 1, "function": 1},
    }
    assert (
        terminal_event["aawm_passthrough_request_shape_summary"]
        == expected_request_shape_summary
    )
    assert len(terminal_records) == 1
    terminal_context = terminal_records[0]["error_context"]
    assert terminal_context["attempts"][0][field_name] == expected_structure
    assert terminal_context[rejection_field] == expected_rejection
    assert terminal_context["attempts"][0][rejection_field] == expected_rejection
    assert (
        terminal_context["aawm_passthrough_request_shape_summary"]
        == expected_request_shape_summary
    )
    from litellm.proxy.aawm_runtime_error_logging import (
        build_agent_terminal_error_record,
    )

    terminal_record = build_agent_terminal_error_record(
        error_context=terminal_context,
        terminal_outcome="agent_session_terminated",
        fallback_result="no_candidate_available",
        redispatch_required=False,
        agent_session_killed=True,
    )
    assert (
        terminal_record["context"]["aawm_passthrough_request_shape_summary"]
        == expected_request_shape_summary
    )
    assert terminal_record["context"][rejection_field] == expected_rejection
    assert terminal_record["context"]["attempts"][0][rejection_field] == (
        expected_rejection
    )

    serialized = json.dumps(
        {
            "attempt": attempt,
            "terminal_event": terminal_event,
            "terminal_context": terminal_context,
            "terminal_detail": caught.value.detail,
        }
    )
    assert "secret-command" not in serialized
    assert "/secret/workspace" not in serialized
    assert "opaque-provider-bytes" not in serialized
    assert secret_prompt not in serialized
    assert secret_output not in serialized
    assert secret_tool_description not in serialized
    assert "cursor-unretained" not in serialized
    assert '"value"' not in serialized
    assert '"raw"' not in serialized


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", (400, 422))
@pytest.mark.parametrize("include_failure_metadata", (True, False))
async def test_candidate_loop_kimi_invalid_request_persists_terminal_inventory_before_raise(
    monkeypatch: pytest.MonkeyPatch,
    status_code: int,
    include_failure_metadata: bool,
) -> None:
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/openai_passthrough/v1/responses",
            "headers": [
                (b"user-agent", b"codex-cli/1.0"),
                (b"originator", b"codex_cli_rs"),
            ],
            "query_string": b"",
            "server": ("testserver", 80),
            "client": ("testclient", 123),
            "scheme": "http",
        }
    )
    body = {"model": "kimi-terminal-test", "input": "hello", "stream": False}
    candidate = {
        "provider": "kimi_code",
        "model": "kimi_code/k3-high",
        "route_family": "codex_kimi_chat_completions_adapter",
        "last_resort": True,
    }
    selection = {
        "candidate": candidate,
        "lane_key": "kimi_code_managed_account",
        "cooldown_key": "kimi_code:kimi_code/k3-high:kimi_code_managed_account",
        "selection_reason": "last_resort",
        "skipped": [],
    }

    class _KimiInvalidRequest(RuntimeError):
        def __init__(self) -> None:
            super().__init__("Managed Kimi Code rejected the request shape.")
            self.status_code = status_code
            self.detail = {
                "error": {
                    "message": "Managed Kimi Code rejected the request shape.",
                    "type": "invalid_request_error",
                    "code": "kimi_code_invalid_request",
                }
            }
            if include_failure_metadata:
                self.kimi_code_probe_failure_metadata = {
                    "kind": "malformed",
                    "scope": "none",
                    "upstream_id": "k3",
                    "metadata_gate": "none",
                    "status_code": status_code,
                    "trace_id": "trace-candidate-loop",
                    "reset_reason": "malformed_provider_response",
                }

    async def _select(**_kwargs) -> dict[str, Any]:
        return selection

    async def _perform(**_kwargs) -> object:
        raise _KimiInvalidRequest()

    async def _no_active_cooldown(_key: str) -> tuple[float, str]:
        return 0.0, "memory"

    async def _noop_async(*_args, **_kwargs) -> None:
        return None

    def _add_metadata(
        candidate_body: dict[str, Any],
        *,
        attempts: list[dict[str, Any]],
        **_kwargs,
    ) -> dict[str, Any]:
        return {
            **candidate_body,
            "litellm_metadata": {"codex_auto_agent_attempts": attempts},
        }

    services = SimpleNamespace(
        select_candidate_fn=_select,
        perform_candidate_request_fn=_perform,
        resolve_cooldown_publication_fn=lpe._resolve_auto_agent_cooldown_publication_plan,
        publish_cooldown_memory_fn=lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("Kimi invalid requests must not publish cooldown memory")
        ),
        persist_cooldown_fn=lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("Kimi invalid requests must not persist cooldown state")
        ),
        set_session_affinity_fn=_noop_async,
        add_alias_metadata_fn=_add_metadata,
        raise_redispatch_fn=lambda **_kwargs: (_ for _ in ()).throw(
            AssertionError("Kimi invalid requests must not signal redispatch")
        ),
    )

    async def _owner_lookup(**_kwargs):
        return None, None, None

    async def _owner_guard(**_kwargs):
        return SimpleNamespace(
            decision=SimpleNamespace(value="no_session"),
            reservation_token=None,
            held_reservation=False,
            provenance=None,
        )

    session_affinity = SimpleNamespace(
        is_replay_safe_session_owner_redispatch_body=lambda _body: False,
        resolve_canonical_session_identity=lambda *_args, **_kwargs: None,
        get_request_codex_auto_review_parent_session_identity=lambda _request: None,
        build_session_owner_attributes=lambda **_kwargs: {},
        ensure_session_owner_guard_for_request=_owner_guard,
        get_request_session_owner_lease=lambda _request: None,
        finalize_session_owner_lease_on_success=_noop_async,
        finalize_session_owner_lease_on_failure=_noop_async,
        get_session_owner_record=_owner_lookup,
        request_has_effective_session_identity=lambda _request: False,
        build_session_owner_provenance=lambda **_kwargs: {},
        reset_released_request_session_owner_guard=lambda _request: False,
        SessionOwnerMutationOutcome=SimpleNamespace(
            CONFLICT="conflict",
            ERROR="error",
            NOT_HELD="not_held",
        ),
    )

    class _Admission:
        async def admit_selected_candidate(self, **_kwargs):
            return SimpleNamespace(allowed=True, lease=None)

        async def release_provider_lane_admission(self, _lease):
            return None

    persisted: list[list[dict[str, Any]]] = []
    terminal_records: list[dict[str, Any]] = []
    monkeypatch.setattr(candidate_loop, "alias_routing_state", AliasRoutingStateManager())
    monkeypatch.setattr(candidate_loop, "_session_affinity_mod", lambda: session_affinity)
    monkeypatch.setattr(candidate_loop, "_admission_mod", lambda: _Admission())
    monkeypatch.setattr(lpe, "_record_codex_failure_evidence", lambda **_kwargs: None)
    monkeypatch.setattr(lpe, "_plan_codex_oauth_account_failover", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(
        lpe,
        "_persist_auto_agent_alias_audit_only_events_best_effort",
        lambda events, *, request_body=None: persisted.append(events),
    )
    monkeypatch.setattr(lpe, "_emit_auto_agent_alias_route_event", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        "litellm.proxy.aawm_runtime_error_logging.persist_agent_terminal_error",
        lambda **kwargs: terminal_records.append(kwargs) or True,
    )

    with pytest.raises(HTTPException) as caught:
        await candidate_loop.handle_alias_route(
            services,
            alias_family="codex_auto_agent",
            alias_model=body["model"],
            request=request,
            prepared_request_body=body,
            max_candidate_attempts=1,
            get_active_cooldown_state_fn=_no_active_cooldown,
            attempts_metadata_key="codex_auto_agent_attempts",
            skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
            no_candidate_detail="no candidates",
            log_label="Codex",
        )

    assert caught.value.status_code == status_code
    assert caught.value.detail["error"]["code"] == "kimi_code_invalid_request"
    assert len(persisted) == 1
    terminal_event = persisted[0][-1]
    assert terminal_event["event_type"] == "no_candidate_available"
    assert terminal_event["error_status_code"] == status_code
    assert terminal_event["candidate_count"] == 1
    assert terminal_event["candidates"][0]["model"] == "kimi_code/k3-high"
    assert terminal_event["candidates"][0]["terminal_disposition"] == "attempted"
    assert terminal_event["candidates"][0]["reason"] == "kimi_code_no_cooldown"
    assert terminal_event["attempts"][0]["cooldown_scope"] == "none"
    assert terminal_event["attempts"][0]["request_outcome"] == "failed"
    assert len(terminal_records) == 1
    assert terminal_records[0]["error_context"]["candidate_count"] == 1


@pytest.mark.asyncio
async def test_candidate_loop_compiled_basic_failure_matrix_reaches_luna_and_accounts_terminal_inventory(  # noqa: PLR0915
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    previous_snapshot = snapshot_select.set_active_routing_snapshot(
        compile_directory(DEFAULT_CONFIG_DIR)
    )
    # 15:00 UTC is 23:00 at +08:00, inside Alibaba's 22:00-08:00 window.
    fixed_schedule_now = datetime(2026, 9, 1, 15, 0, tzinfo=timezone.utc)
    schedule_predicate = snapshot_select._is_snapshot_candidate_in_schedule_window

    def _fixed_schedule_predicate(candidate: Any, *, now_utc: datetime) -> bool:
        _ = now_utc
        return schedule_predicate(candidate, now_utc=fixed_schedule_now)

    monkeypatch.setattr(
        snapshot_select,
        "_is_snapshot_candidate_in_schedule_window",
        _fixed_schedule_predicate,
    )
    cooldowns: dict[str, float] = {}
    persisted: list[list[dict[str, Any]]] = []

    async def _noop_async(*_args, **_kwargs) -> None:
        return None

    async def _owner_lookup(**_kwargs):
        return None, None, None

    async def _owner_guard(**_kwargs):
        return SimpleNamespace(
            decision=SimpleNamespace(value="no_session"),
            reservation_token=None,
            held_reservation=False,
            provenance=None,
        )

    session_affinity = SimpleNamespace(
        is_replay_safe_session_owner_redispatch_body=lambda _body: False,
        resolve_canonical_session_identity=lambda *_args, **_kwargs: None,
        get_request_codex_auto_review_parent_session_identity=lambda _request: None,
        build_session_owner_attributes=lambda **_kwargs: {},
        ensure_session_owner_guard_for_request=_owner_guard,
        get_request_session_owner_lease=lambda _request: None,
        finalize_session_owner_lease_on_success=_noop_async,
        finalize_session_owner_lease_on_failure=_noop_async,
        get_session_owner_record=_owner_lookup,
        request_has_effective_session_identity=lambda _request: False,
        build_session_owner_provenance=lambda **_kwargs: {},
        reset_released_request_session_owner_guard=lambda _request: False,
        SessionOwnerMutationOutcome=SimpleNamespace(
            CONFLICT="conflict",
            ERROR="error",
            NOT_HELD="not_held",
        ),
    )

    class _Admission:
        async def admit_selected_candidate(self, **_kwargs):
            return SimpleNamespace(allowed=True, lease=None)

        async def release_provider_lane_admission(self, _lease):
            return None

    async def _active_cooldown(key: str) -> tuple[float, str]:
        return cooldowns.get(key, 0.0), "memory"

    async def _codex_oauth_contexts(
        _request,
        *,
        candidate_template: dict[str, Any],
        affinity=None,
    ) -> list[dict[str, Any]]:
        _ = affinity
        return [
            {
                "candidate": {
                    **candidate_template,
                    "codex_oauth_account_label": "account-test",
                    "codex_oauth_account_hash": "account-hash-test",
                    "codex_oauth_lane_key": "codex-oauth:test",
                    "codex_oauth_credential_affinity": "interchangeable",
                },
                "lane_key": "codex-oauth:test",
                "auth_status": "ready",
            }
        ]

    async def _execute_publication(
        *,
        plan,
        publish_cooldown_memory_fn,
        **_kwargs,
    ):
        publish_cooldown_memory_fn(
            keys=plan.memory_keys,
            seconds=plan.duration_seconds,
            allow_ttl_shrink=plan.allow_ttl_shrink,
        )
        return None

    def _publish_cooldown(
        *,
        keys,
        seconds: float,
        allow_ttl_shrink: bool = False,
    ) -> None:
        _ = allow_ttl_shrink
        for key in keys:
            cooldowns[key] = seconds

    async def _no_openrouter_quota(
        *,
        candidate,
        cooldown_seconds,
        cooldown_state_source,
        skip_reason,
    ):
        _ = candidate
        return cooldown_seconds, cooldown_state_source, skip_reason

    async def _no_openrouter_adapter_cooldown(_model: str) -> float:
        return 0.0

    monkeypatch.setattr(candidate_loop, "_session_affinity_mod", lambda: session_affinity)
    monkeypatch.setattr(candidate_loop, "_admission_mod", lambda: _Admission())
    monkeypatch.setattr(lpe, "_session_affinity_mod", lambda: session_affinity)
    monkeypatch.setattr(lpe, "_get_codex_auto_agent_active_cooldown_state", _active_cooldown)
    monkeypatch.setattr(
        lpe,
        "_get_openrouter_adapter_active_cooldown_seconds",
        _no_openrouter_adapter_cooldown,
    )
    monkeypatch.setattr(
        lpe,
        "_apply_openrouter_durable_quota_candidate_cooldown",
        _no_openrouter_quota,
    )
    monkeypatch.setattr(lpe, "_apply_cohere_local_quota_state", lambda state: state)
    monkeypatch.setattr(lpe, "_resolve_codex_oauth_account_candidate_contexts", _codex_oauth_contexts)
    monkeypatch.setattr(lpe._aawm_selection, "_hydrate_codex_oauth_quota_observations", _noop_async)
    monkeypatch.setattr(lpe, "_get_codex_auto_agent_session_affinity", lambda _key: _noop_async())
    monkeypatch.setattr(lpe, "_record_codex_failure_evidence", lambda **_kwargs: None)
    monkeypatch.setattr(lpe, "_plan_codex_oauth_account_failover", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(lpe, "execute_cooldown_publication_transaction", _execute_publication)
    monkeypatch.setattr(
        lpe._codex_failure_evidence_gate,
        "current_decision",
        lambda **_kwargs: SimpleNamespace(should_cool=True, duration_seconds=30.0),
    )
    monkeypatch.setattr(
        lpe,
        "_persist_auto_agent_alias_audit_only_events_best_effort",
        lambda events, *, request_body=None: persisted.append(events),
    )
    monkeypatch.setattr(lpe, "_emit_auto_agent_alias_route_event", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        "litellm.proxy.aawm_runtime_error_logging.persist_agent_terminal_error",
        lambda **_kwargs: True,
    )

    def _request(*, claude_origin: bool = False) -> Request:
        return Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/openai_passthrough/v1/responses",
                "headers": [
                    (
                        b"user-agent",
                        b"claude-code/1.0" if claude_origin else b"codex-cli/1.0",
                    ),
                    (
                        b"originator",
                        b"claude-code" if claude_origin else b"codex_cli_rs",
                    ),
                ],
                "query_string": b"",
                "server": ("testserver", 80),
                "client": ("testclient", 123),
                "scheme": "http",
            }
        )

    def _failure_for(model: str) -> Exception:
        if model in {
            "openrouter/cohere/north-mini-code:free",
            "alibaba_token_plan/deepseek-v4-flash-0731",
            "zai_coding_plan/glm-5.3-flash",
        }:
            return _IneligibleCandidateError()
        if model == "big-pickle":
            return HTTPException(status_code=401, detail="generic provider auth failure")
        if model == "deepseek-v4-flash-free":
            return HTTPException(
                status_code=400,
                detail={
                    "error": {
                        "code": "OPENROUTER_INVALID_CHAT_MESSAGE",
                        "message": "adapter rejected message shape",
                    }
                },
            )
        if model == "cursor_agent/composer-2.5":
            return HTTPException(status_code=504, detail="adapter timed out")
        return HTTPException(
            status_code=429,
            detail={"error": {"code": "rate_limit_exceeded"}},
        )

    async def _run(*, success_model: str | None):
        cooldowns.clear()
        request = _request()
        body = {"model": "basic", "input": "hello", "stream": False}
        calls: list[tuple[str, dict[str, Any]]] = []

        async def _perform(
            *,
            candidate: dict[str, Any],
            candidate_body: dict[str, Any],
        ) -> object:
            calls.append((candidate["model"], candidate_body))
            if candidate["model"] == success_model:
                return {"model": candidate["model"], "body": candidate_body}
            raise _failure_for(candidate["model"])

        services = SimpleNamespace(
            select_candidate_fn=lpe._select_codex_auto_agent_candidate,
            perform_candidate_request_fn=_perform,
            resolve_cooldown_publication_fn=lpe._resolve_auto_agent_cooldown_publication_plan,
            publish_cooldown_memory_fn=_publish_cooldown,
            persist_cooldown_fn=_noop_async,
            set_session_affinity_fn=_noop_async,
            add_alias_metadata_fn=lpe._add_codex_auto_agent_alias_metadata,
            raise_redispatch_fn=lambda **_kwargs: (_ for _ in ()).throw(
                AssertionError("fresh basic traversal must not signal redispatch")
            ),
        )
        client_product = lpe._extract_auto_agent_alias_client_product_label(
            request,
            body,
        )
        enumeration = lpe._resolve_aawm_alias_selection_enumeration(
            request,
            "basic",
            ingress="codex",
            client_product_label=client_product,
        )
        return await candidate_loop.handle_alias_route(
            services,
            alias_family="codex_auto_agent",
            alias_model="basic",
            request=request,
            prepared_request_body=body,
            max_candidate_attempts=len(enumeration.candidates),
            get_active_cooldown_state_fn=_active_cooldown,
            attempts_metadata_key="codex_auto_agent_attempts",
            skipped_candidates_metadata_key="codex_auto_agent_skipped_candidates",
            no_candidate_detail="no candidates",
            log_label="Codex",
        ), calls

    try:
        monkeypatch.setattr(candidate_loop, "alias_routing_state", AliasRoutingStateManager())
        luna_response, luna_calls = await _run(success_model="gpt-5.6-luna")
        assert luna_response["model"] == "gpt-5.6-luna"
        assert [model for model, _body in luna_calls] == [
            "cohere/north-mini-code-1-0",
            "openrouter/cohere/north-mini-code:free",
            "big-pickle",
            "alibaba_token_plan/deepseek-v4-flash-0731",
            "zai_coding_plan/glm-5.3-flash",
            "cursor_agent/composer-2.5",
            "gpt-5.6-luna",
        ]
        luna_body = luna_calls[-1][1]
        assert luna_body["model"] == "gpt-5.6-luna"
        assert luna_body["reasoning"] == {"effort": "low"}

        monkeypatch.setattr(candidate_loop, "alias_routing_state", AliasRoutingStateManager())
        early_response, early_calls = await _run(success_model="big-pickle")
        assert early_response["model"] == "big-pickle"
        assert [model for model, _body in early_calls] == [
            "cohere/north-mini-code-1-0",
            "openrouter/cohere/north-mini-code:free",
            "big-pickle",
        ]
        assert all(model != "gpt-5.6-luna" for model, _body in early_calls)

        claude_request = _request(claude_origin=True)
        claude_body = {"model": "basic", "input": "hello", "stream": False}
        claude_product = lpe._extract_auto_agent_alias_client_product_label(
            claude_request,
            claude_body,
        )
        assert claude_product == "Claude/1.0"
        claude_candidates = lpe._resolve_aawm_alias_selection_enumeration(
            claude_request,
            "basic",
            ingress="codex",
            client_product_label=claude_product,
        ).candidates
        assert len(claude_candidates) == 6
        assert all(
            candidate["model"] != "gpt-5.6-luna"
            for candidate in claude_candidates
        )

        monkeypatch.setattr(candidate_loop, "alias_routing_state", AliasRoutingStateManager())
        with pytest.raises(HTTPException) as caught:
            await _run(success_model=None)
        assert caught.value.status_code == 429
        terminal_event = persisted[-1][-1]
        inventory = terminal_event["candidates"]
        assert [candidate["model"] for candidate in inventory] == [
            "cohere/north-mini-code-1-0",
            "openrouter/cohere/north-mini-code:free",
            "big-pickle",
            "alibaba_token_plan/deepseek-v4-flash-0731",
            "zai_coding_plan/glm-5.3-flash",
            "cursor_agent/composer-2.5",
            "gpt-5.6-luna",
        ]
        assert [
            (candidate["terminal_disposition"], candidate["reason"])
            for candidate in inventory
        ] == [
            ("attempted", "rate_limited"),
            ("attempted", "candidate_deterministically_ineligible"),
            ("attempted", "provider_terminal_error"),
            ("attempted", "candidate_deterministically_ineligible"),
            ("attempted", "candidate_deterministically_ineligible"),
            ("attempted", "upstream_timeout"),
            ("attempted", "rate_limited"),
        ]
        assert inventory[-1]["reasoning_effort"] == "low"
        assert terminal_event["candidate_count"] == len(inventory) == 7
    finally:
        snapshot_select.set_active_routing_snapshot(previous_snapshot)
