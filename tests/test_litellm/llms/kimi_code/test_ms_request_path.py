"""MS-042/054/055/056 request-path wires.

These tests enter the production selection builder and the candidate-loop
transport/retry helpers. They fail if those functions stop calling the
metadata gate, the quota table, the parallel gate, or policy.retryable.
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from litellm.llms.kimi_code.failure_policy import policy_for_kimi_code_failure
from litellm.llms.kimi_code.metadata_gate import KimiMetadataGate
from litellm.llms.kimi_code.parallel_admission import KimiParallelGate
from litellm.llms.kimi_code.quota_identity import (
    KimiQuotaTable,
    account_hash_from_snapshot,
    cooldown_key,
    identity_key,
    kimi_quota_identity,
)
from litellm.llms.kimi_code.request_path import (
    KimiParallelLimitError,
    kimi_retry_disposition,
    publish_kimi_response_cooldown_key,
    run_kimi_parallel_attempt,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
    candidate_loop,
    lane_keys,
    selection,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.admission import (
    reset_admission_state_for_tests,
)
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.state import (
    AliasRoutingStateManager,
)

_NOW = 1_700_000_000.0
_ACCOUNT = "ab" * 8
_OTHER_ACCOUNT = "cd" * 8


def _k3_payload() -> dict:
    return {
        "data": [
            {
                "id": "k3",
                "context_length": 1000,
                "max_output_tokens": 100,
                "supports_reasoning": True,
            }
        ]
    }


def _kimi_candidate(**extra: object) -> dict:
    candidate = {"provider": "kimi_code", "model": "k3", "account_hash": _ACCOUNT}
    candidate.update(extra)
    return candidate


async def _zero_cooldown(_key: str) -> tuple[float, str]:
    return 0.0, "test"


def _request() -> SimpleNamespace:
    return SimpleNamespace(headers={}, state=SimpleNamespace())


def _configure_selection() -> None:
    selection.configure_selection_runtime(
        get_codex_active_cooldown_state=_zero_cooldown,
        get_anthropic_active_cooldown_state=_zero_cooldown,
        get_anthropic_merged_codex_openai_cooldown_state=_zero_cooldown,
        set_codex_cooldown=_zero_cooldown,
        set_anthropic_cooldown=_zero_cooldown,
        get_codex_session_affinity=_zero_cooldown,
        get_anthropic_session_affinity=_zero_cooldown,
        get_openrouter_adapter_active_cooldown_seconds=_zero_cooldown,
        extract_client_product_label=lambda _request, _body: None,
        resolve_codex_session_key=lambda *_args, **_kwargs: None,
        resolve_anthropic_session_key=lambda *_args, **_kwargs: None,
        has_continuation_state=lambda _value: False,
        has_account_bound_state=lambda _value: False,
        is_grok_account_quota_candidate=lambda _candidate: False,
        get_grok_account_quota_lane_cooldown_key=lambda _candidate, _lane: None,
        is_kimi_code_candidate=lambda candidate: (
            isinstance(candidate, dict) and candidate.get("provider") == "kimi_code"
        ),
        get_kimi_managed_account_cooldown_key=lambda: "kimi-managed-account",
    )


def setup_module() -> None:
    lane_keys.__dict__.setdefault(
        "_safe_get_request_headers",
        lambda request: dict(getattr(request, "headers", {}) or {}),
    )
    _configure_selection()


def teardown_module() -> None:
    selection.bind_kimi_request_gates(metadata_gate=None, quota_table=None)
    reset_admission_state_for_tests()


@pytest.fixture(autouse=True)
def _clear_gates() -> None:
    selection.bind_kimi_request_gates(metadata_gate=None, quota_table=None)
    reset_admission_state_for_tests()
    yield
    selection.bind_kimi_request_gates(metadata_gate=None, quota_table=None)
    reset_admission_state_for_tests()


@pytest.mark.asyncio
async def test_selection_skips_kimi_when_metadata_gate_says_absent() -> None:
    gate = KimiMetadataGate(allowlist=frozenset({"k3"}))
    selection.bind_kimi_request_gates(metadata_gate=gate, quota_table=None)

    state = await selection._build_codex_auto_agent_candidate_state(
        _request(),
        candidate_template=_kimi_candidate(),
    )

    assert state["skip_reason"] == "metadata_absent"
    assert state["candidate"]["provider"] == "kimi_code"


@pytest.mark.asyncio
async def test_selection_keeps_kimi_when_metadata_is_present() -> None:
    gate = KimiMetadataGate(allowlist=frozenset({"k3"}))
    gate.observe(_k3_payload(), now=time.time())
    selection.bind_kimi_request_gates(metadata_gate=gate, quota_table=None)

    state = await selection._build_codex_auto_agent_candidate_state(
        _request(),
        candidate_template=_kimi_candidate(),
    )

    assert state.get("skip_reason") is None


@pytest.mark.asyncio
async def test_selection_does_not_enable_a_model_outside_the_allowlist() -> None:
    gate = KimiMetadataGate(allowlist=frozenset({"k3"}))
    gate.observe(
        {"data": [{"id": "gpt-x", "context_length": 1000, "supports_reasoning": True}]},
        now=time.time(),
    )
    selection.bind_kimi_request_gates(metadata_gate=gate, quota_table=None)

    state = await selection._build_codex_auto_agent_candidate_state(
        _request(),
        candidate_template=_kimi_candidate(model="gpt-x"),
    )

    assert state["skip_reason"] == "metadata_unknown_model"
    assert "gpt-x" not in gate.allowlist


@pytest.mark.asyncio
async def test_selection_suppresses_only_the_exhausted_account_and_model() -> None:
    table = KimiQuotaTable()
    identity = kimi_quota_identity(model="k3", account_hash=_ACCOUNT, dimension="model")
    table.hydrate(identity, exhausted=True, observed_at=time.time(), polling_enabled=True)
    selection.bind_kimi_request_gates(metadata_gate=None, quota_table=table)

    exhausted = await selection._build_codex_auto_agent_candidate_state(
        _request(),
        candidate_template=_kimi_candidate(),
    )
    other_account = await selection._build_codex_auto_agent_candidate_state(
        _request(),
        candidate_template=_kimi_candidate(account_hash=_OTHER_ACCOUNT),
    )
    other_model = await selection._build_codex_auto_agent_candidate_state(
        _request(),
        candidate_template=_kimi_candidate(model="k3-256k"),
    )

    assert exhausted["skip_reason"] == "quota_suppressed"
    assert exhausted["kimi_quota_cooldown_key"] == cooldown_key(identity)
    assert exhausted["kimi_quota_cooldown_key"] == identity_key(identity)
    assert other_account.get("skip_reason") is None
    assert other_model.get("skip_reason") is None


@pytest.mark.asyncio
async def test_selection_records_plan_exhaustion_as_global_dimension() -> None:
    table = KimiQuotaTable()
    identity = kimi_quota_identity(model="k3", account_hash=_ACCOUNT, dimension="plan")
    table.hydrate(identity, exhausted=True, observed_at=time.time(), polling_enabled=True)
    selection.bind_kimi_request_gates(metadata_gate=None, quota_table=table)

    state = await selection._build_codex_auto_agent_candidate_state(
        _request(),
        candidate_template=_kimi_candidate(model="k3-256k"),
    )

    assert state["skip_reason"] == "quota_global_dimension"
    published = publish_kimi_response_cooldown_key(
        {"model": "k3-256k", "account_hash": _ACCOUNT, "dimension": "plan"}
    )
    assert state["kimi_quota_cooldown_key"] == published


@pytest.mark.asyncio
async def test_selection_leaves_a_non_kimi_candidate_ungated() -> None:
    gate = KimiMetadataGate(allowlist=frozenset({"k3"}))
    table = KimiQuotaTable()
    table.hydrate(
        kimi_quota_identity(model="k3", account_hash=_ACCOUNT, dimension="model"),
        exhausted=True,
        observed_at=time.time(),
        polling_enabled=True,
    )
    selection.bind_kimi_request_gates(metadata_gate=gate, quota_table=table)

    state = await selection._build_codex_auto_agent_candidate_state(
        _request(),
        candidate_template={"provider": "openai", "model": "gpt-5.4"},
    )

    assert state.get("skip_reason") is None
    assert "kimi_quota_cooldown_key" not in state


def test_candidate_loop_keeps_non_retryable_kimi_kinds_off_the_retry_path() -> None:
    metadata = {
        "kind": "quota",
        "scope": "managed_account",
        "upstream_id": "k3",
        "metadata_gate": "present",
        "status_code": 429,
        "trace_id": "trace-ms042",
        "reset_reason": "quota",
    }
    policy = kimi_retry_disposition(_kimi_candidate(), metadata)

    assert policy is not None
    assert policy.retryable is False
    assert policy.kind == "quota"
    assert policy_for_kimi_code_failure(metadata).retryable is False
    assert "kimi_retry_disposition" in _code_names(candidate_loop.handle_alias_route)


def test_candidate_loop_still_retries_capacity_and_ignores_other_providers() -> None:
    capacity = {
        "kind": "provider_capacity",
        "scope": "managed_account",
        "upstream_id": "k3",
        "metadata_gate": "present",
        "status_code": 503,
        "trace_id": "trace-ms042",
        "reset_reason": "capacity",
    }

    assert kimi_retry_disposition(_kimi_candidate(), capacity) is None
    assert kimi_retry_disposition({"provider": "openai", "model": "gpt-5.4"}, capacity) is None


def test_candidate_loop_builds_a_parallel_gate_only_for_limited_kimi() -> None:
    limited = candidate_loop._kimi_parallel_gate_for_candidate(
        _kimi_candidate(parallel_limit=2)
    )
    unlimited = candidate_loop._kimi_parallel_gate_for_candidate(_kimi_candidate())
    other = candidate_loop._kimi_parallel_gate_for_candidate(
        {"provider": "openai", "model": "gpt-5.4", "parallel_limit": 2, "account_hash": _ACCOUNT}
    )

    assert isinstance(limited, KimiParallelGate)
    assert limited.limit == 2
    assert unlimited is None
    assert other is None
    transport = _nested_transport()
    assert "_kimi_parallel_gate_for_candidate" in transport.co_names
    assert "run_kimi_parallel_attempt" in transport.co_names


def _nested_transport():
    """Return the attempt closure that calls the provider transport."""

    found = _find_code(candidate_loop.handle_alias_route.__code__, "_perform_candidate_request")
    if found is None:
        raise AssertionError("candidate loop no longer defines _perform_candidate_request")
    return found


def _code_names(function: object) -> set[str]:
    names: set[str] = set()

    def walk(code: object) -> None:
        names.update(getattr(code, "co_names", ()))
        for constant in getattr(code, "co_consts", ()):
            if getattr(constant, "co_code", None) is not None:
                walk(constant)

    walk(function.__code__)  # type: ignore[attr-defined]
    return names


def _find_code(code: object, name: str) -> object | None:
    if getattr(code, "co_name", "") == name:
        return code
    for constant in getattr(code, "co_consts", ()):
        if getattr(constant, "co_code", None) is None:
            continue
        found = _find_code(constant, name)
        if found is not None:
            return found
    return None


def _alias_services(
    candidate: dict[str, Any],
    contacts: list[str],
    publications: list[object],
    *,
    response_factory,
):
    async def _select(**_kwargs: Any) -> dict[str, Any]:
        return {
            "candidate": dict(candidate),
            "lane_key": "kimi-code:k3",
            "cooldown_key": "kimi-code:k3",
            "selection_reason": "first_available",
            "skipped": [],
        }

    async def _perform(*, candidate: dict[str, Any], candidate_body: dict[str, Any]) -> object:
        contacts.append(str(candidate.get("model")))
        return response_factory(candidate_body)

    async def _no_cooldown(_key: str) -> tuple[float, str]:
        return 0.0, "memory"

    async def _noop_async(*_args: Any, **_kwargs: Any) -> None:
        return None

    def _resolve(**kwargs: Any) -> object:
        publications.append(kwargs.get("cooldown_seconds"))
        from litellm.proxy.pass_through_endpoints.aawm_alias_routing.interfaces import (
            CooldownPublicationPlan,
        )

        return CooldownPublicationPlan()

    def _publish(*_args: Any, **_kwargs: Any) -> None:
        publications.append("memory")

    return SimpleNamespace(
        select_candidate_fn=_select,
        perform_candidate_request_fn=_perform,
        resolve_cooldown_publication_fn=_resolve,
        publish_cooldown_memory_fn=_publish,
        persist_cooldown_fn=None,
        set_session_affinity_fn=_noop_async,
        add_alias_metadata_fn=lambda body, **_kwargs: body,
        raise_redispatch_fn=None,
    )


async def _one_alias_route(services: SimpleNamespace, request: Request) -> object:
    return await candidate_loop.handle_alias_route(
        services,
        alias_family="codex_auto_agent",
        alias_model="basic",
        request=request,
        prepared_request_body={"model": "basic", "input": "hello", "stream": False},
        max_candidate_attempts=1,
        get_active_cooldown_state_fn=_zero_cooldown,
        attempts_metadata_key="attempts",
        skipped_candidates_metadata_key="skipped",
        no_candidate_detail="no candidates",
        log_label="Codex",
    )


def _route_request() -> Request:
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


@pytest.mark.asyncio
async def test_candidate_loop_denies_the_extra_call_without_capacity_cooldown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Limit 1 holds one stream. Call 2 raises before provider contact and publishes nothing."""

    reset_admission_state_for_tests()
    monkeypatch.setattr(candidate_loop, "alias_routing_state", AliasRoutingStateManager())
    contacts: list[str] = []
    publications: list[object] = []

    async def chunks():
        yield b"data: hi\n\n"

    services = _alias_services(
        _kimi_candidate(parallel_limit=1, route_family="kimi_code_chat"),
        contacts,
        publications,
        response_factory=lambda _body: SimpleNamespace(body_iterator=chunks()),
    )
    request = _route_request()
    try:
        held = await _one_alias_route(services, request)
        with pytest.raises(KimiParallelLimitError) as blocked:
            await _one_alias_route(services, request)
    finally:
        monkeypatch.undo()
        _configure_selection()

    assert contacts == ["k3"]
    assert publications == []
    assert blocked.value.provider_contact is False
    assert blocked.value.attempted_provider_call is False
    assert getattr(blocked.value, "kimi_code_probe_failure_metadata", None) is None
    received = [chunk async for chunk in held.body_iterator]
    assert received == [b"data: hi\n\n"]


@pytest.mark.asyncio
async def test_candidate_loop_releases_on_completion_and_admits_the_next_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """N finished handle_alias_route calls free the lease, so call N+1 is admitted."""

    if "run_kimi_parallel_attempt" not in getattr(_nested_transport(), "co_names", ()):
        raise AssertionError("candidate loop no longer calls run_kimi_parallel_attempt")
    reset_admission_state_for_tests()
    monkeypatch.setattr(candidate_loop, "alias_routing_state", AliasRoutingStateManager())
    contacts: list[str] = []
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
    candidate = _kimi_candidate(parallel_limit=1, route_family="kimi_code_chat")

    async def _select(**_kwargs: Any) -> dict[str, Any]:
        return {
            "candidate": dict(candidate),
            "lane_key": "kimi-code:k3",
            "cooldown_key": "kimi-code:k3",
            "selection_reason": "first_available",
            "skipped": [],
        }

    async def _perform(*, candidate: dict[str, Any], candidate_body: dict[str, Any]) -> dict[str, Any]:
        contacts.append(str(candidate.get("model")))
        return {"ok": True, "body": candidate_body}

    async def _no_cooldown(_key: str) -> tuple[float, str]:
        return 0.0, "memory"

    async def _noop_async(*_args: Any, **_kwargs: Any) -> None:
        return None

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

    async def _one_route() -> object:
        return await candidate_loop.handle_alias_route(
            services,
            alias_family="codex_auto_agent",
            alias_model="basic",
            request=request,
            prepared_request_body={"model": "basic", "input": "hello", "stream": False},
            max_candidate_attempts=1,
            get_active_cooldown_state_fn=_no_cooldown,
            attempts_metadata_key="attempts",
            skipped_candidates_metadata_key="skipped",
            no_candidate_detail="no candidates",
            log_label="Codex",
        )

    try:
        first = await _one_route()
        second = await _one_route()
    finally:
        monkeypatch.undo()
        _configure_selection()

    assert contacts == ["k3", "k3"]
    assert first["ok"] is True
    assert second["ok"] is True


@pytest.mark.asyncio
async def test_candidate_loop_holds_a_stream_until_the_iterator_ends() -> None:
    reset_admission_state_for_tests()
    runner = run_kimi_parallel_attempt
    gate = KimiParallelGate(limit=1, account_hash=_ACCOUNT)

    async def chunks():
        yield b"data: hi\n\n"

    async def transport(**_kwargs: object) -> SimpleNamespace:
        return SimpleNamespace(body_iterator=chunks())

    response = await runner(
        _kimi_candidate(parallel_limit=1),
        transport,
        gate=gate,
        candidate_body={},
    )
    blocked = gate.try_acquire(now=time.time())
    assert blocked.allowed is False
    received = [chunk async for chunk in response.body_iterator]
    assert received == [b"data: hi\n\n"]
    assert gate.try_acquire(now=time.time()).allowed is True


def test_account_hash_from_a_snapshot_token_is_not_the_token() -> None:
    digest = account_hash_from_snapshot("token-account-a-ms055")
    assert digest != "token-account-a-ms055"
    assert len(digest) == 16


def test_terminal_http_exception_is_the_non_retryable_shape() -> None:
    policy = kimi_retry_disposition(
        _kimi_candidate(),
        {"kind": "malformed", "scope": "none"},
    )
    assert policy is not None
    terminal = HTTPException(
        status_code=policy.http_status,
        detail={"error": {"code": policy.error_code, "type": policy.kind}},
    )
    assert terminal.status_code == 400
    assert terminal.detail["error"]["type"] == "malformed"
