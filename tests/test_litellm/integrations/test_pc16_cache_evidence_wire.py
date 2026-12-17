"""Live PC16 cache-evidence wire. Calls the shipped helpers only."""

import json
from types import SimpleNamespace

import httpx
import pytest

from litellm.integrations.aawm_session_history.pc16_cache_accounting import (
    attach_pc16_generation_evidence,
    note_pc16_provider_send,
)
from litellm.integrations.aawm_session_history.pc16_cache_comparison import (
    clear_pc16_predecessor_registry,
    record_pc16_durable_acceptance,
)
from litellm.integrations.aawm_session_history.writer import (
    _flush_session_history_batch,
    _session_history_finish_worker_batch,
)

_ACCOUNT = "ab" * 32
_RAW = "RAW-PC16-WIRE-do-not-store"


def _server_account() -> str:
    from litellm.proxy.pass_through_endpoints.providers.opencode_zen.runtime import (
        _selected_zen_provider_account_hash,
    )

    selected = _selected_zen_provider_account_hash.get()
    if isinstance(selected, str) and selected:
        return selected
    return _ACCOUNT


@pytest.fixture(autouse=True)
def _isolated_pc16_registry():
    from litellm.proxy.pass_through_endpoints.providers.opencode_zen.runtime import (
        _remember_selected_zen_provider_account_hash,
        _selected_zen_provider_account_hash,
    )

    previous = _selected_zen_provider_account_hash.get()
    _remember_selected_zen_provider_account_hash("pc16-wire-account")
    clear_pc16_predecessor_registry()
    yield
    clear_pc16_predecessor_registry()
    _selected_zen_provider_account_hash.set(previous)


def _details(cached_tokens, *, present=True):
    return SimpleNamespace(
        cached_tokens=cached_tokens,
        cached_tokens_field_present=present,
    )


def _body(messages):
    return {
        "model": "gpt-6-luna",
        "messages": messages,
        "tools": [{"name": "bash", "description": _RAW}],
        "prompt_cache_key": "pc16-cache-key",
        "temperature": 0,
        "store": False,
        "system": "instructions",
    }


def _kwargs(
    attempt_id,
    *,
    principal="principal-a",
    messages=None,
    body=None,
    headers=None,
    session="session-a",
    provider="openai",
    model="gpt-6-luna",
    account=None,
    workload=None,
    is_ordinary=False,
    memory_token=False,
    thread_source=None,
    compaction=False,
    retries=None,
    alias=None,
    start_time=None,
    end_time=None,
    proxy_body=None,
    metadata_principal=None,
):
    metadata = {
        "session_id": session,
        "provider_account_hash": _server_account() if account is None else account,
        "logical_call_id": attempt_id,
    }
    if workload is not None:
        metadata["workload_type"] = workload
    if is_ordinary is True:
        metadata["is_ordinary"] = True
        metadata["is_subagent"] = True
        metadata["is_memory"] = True
    if memory_token is True:
        from litellm.integrations.aawm_session_history.pc16_cache_accounting import (
            _PC16_MEMORY_TOKEN,
        )

        metadata["workload_type"] = "agent_memory"
        metadata["_pc16_memory_token"] = _PC16_MEMORY_TOKEN
    if thread_source is not None:
        metadata["thread_source"] = thread_source
    if compaction:
        metadata["compaction"] = True
    if alias is not None:
        metadata["requested_model_alias"] = alias
    if metadata_principal is not None:
        metadata["api_key_hash"] = metadata_principal
        metadata["user_api_key_hash"] = metadata_principal
    kwargs = {
        "litellm_call_id": attempt_id,
        "custom_llm_provider": provider,
        "model": model,
        "call_type": "completion",
        "user_api_key_dict": SimpleNamespace(api_key_hash=principal) if principal else None,
        "litellm_params": {"metadata": metadata},
        "standard_logging_object": {"metadata": {}, "request_tags": []},
    }
    if start_time is not None:
        kwargs["start_time"] = start_time
    if end_time is not None:
        kwargs["end_time"] = end_time
    if messages is not None:
        kwargs["messages"] = messages
    if retries is not None:
        kwargs["standard_logging_object"]["attempted_retries"] = retries
    if proxy_body is not None:
        kwargs["litellm_params"]["proxy_server_request"] = {"body": proxy_body, "headers": {}}
    envelope = {"model": model, "messages": [{"role": "user", "content": "envelope-not-sent"}]}
    additional: dict = {"complete_input_dict": envelope}
    if headers is not None:
        additional["headers"] = headers
    logging = SimpleNamespace(model_call_details={"additional_args": additional})
    if body is not None:
        note_pc16_provider_send(
            logging,
            httpx.Request(
                "POST",
                "https://pc16.invalid/v1/chat/completions",
                content=json.dumps(body).encode("utf-8"),
            ),
        )
    kwargs["litellm_logging_obj"] = logging
    kwargs["additional_args"] = additional
    return metadata, kwargs


def _attach(attempt_id, **overrides):
    usage = overrides.pop("usage", None)
    resolved_provider = overrides.pop("resolved_provider", None)
    metadata, kwargs = _kwargs(attempt_id, **overrides)
    evidence = attach_pc16_generation_evidence(
        metadata=metadata,
        kwargs=kwargs,
        usage=usage,
        resolved_provider=resolved_provider or kwargs["custom_llm_provider"],
        wire_model=kwargs["model"],
        inbound_alias=overrides.get("alias"),
        call_type="completion",
        environment="alpha",
        deployed_revision="rev",
    )
    return metadata, evidence


def _message(text):
    return {"role": "user", "content": text}


def _accept(metadata, end_time=1_000.0, start_time=None):
    evidence = metadata.get("pc16_cache_evidence_v1") if isinstance(metadata, dict) else None
    bounded = evidence.get("bounded_attempt") if isinstance(evidence, dict) else None
    # A row clock must not be the only clock, and it must not replace one the
    # attempt already stored. Compaction keeps an explicit null so a later
    # stamp can order it. These arguments are the dispatch clocks for the
    # other attempts in this file.
    if isinstance(bounded, dict) and bounded.get("compaction") is not True:
        if start_time is not None and bounded.get("started_at") is None:
            bounded["started_at"] = start_time
        if bounded.get("completed_at") is None:
            bounded["completed_at"] = end_time
    record = {"metadata": metadata, "end_time": end_time}
    if start_time is not None:
        record["start_time"] = start_time
    record_pc16_durable_acceptance([record])


def _flush_ok(monkeypatch: pytest.MonkeyPatch, records):
    async def _ok(persisted):
        report = {}
        for record in persisted:
            metadata = record.get("metadata") if isinstance(record, dict) else None
            evidence = metadata.get("pc16_cache_evidence_v1") if isinstance(metadata, dict) else None
            attempt_id = evidence.get("attempt_id") if isinstance(evidence, dict) else None
            if isinstance(attempt_id, str) and attempt_id:
                report[attempt_id] = evidence
        return {"pc16_retained_evidence": report}

    monkeypatch.setattr(
        "litellm.integrations.aawm_session_history.writer._get_persist_session_history_records",
        lambda: _ok,
    )
    assert _flush_session_history_batch(records) is True


def test_attach_persists_native_cache_counts_on_the_evidence_object():
    explicit_metadata, explicit = _attach(
        "explicit-zero",
        body=_body([_message("hello")]),
        usage=SimpleNamespace(prompt_tokens=11, prompt_tokens_details=_details(0)),
    )
    assert explicit_metadata["pc16_cache_evidence_v1"] is explicit
    assert explicit["cached_read"]["state"] == "explicit_zero"
    assert explicit["cached_read"]["count"] == 0

    _missing_metadata, missing = _attach("missing-usage", body=_body([_message("hello")]))
    assert missing["cached_read"]["state"] == "missing"
    assert missing["input"]["state"] == "missing"

    _historical_metadata, historical = _attach(
        "historical-zero",
        body=_body([_message("hello")]),
        usage={"prompt_tokens": 8, "cached_tokens": 0},
    )
    assert historical["cached_read"]["state"] == "unknown"
    assert historical["cached_read"]["presence"] == "missing"
    assert historical["cached_read"]["count"] is None

    _write_metadata, written = _attach(
        "cache-write",
        body=_body([_message("hello")]),
        usage={"input_tokens": 20, "cache_creation_input_tokens": 6},
    )
    assert written["cached_read"]["state"] == "missing"
    assert written["cache_write"]["state"] == "cache_creation"
    assert written["cache_write"]["count"] == 6

    proxy_metadata, proxy = _attach(
        "proxy-cache",
        body=_body([_message("hello")]),
        usage=SimpleNamespace(prompt_tokens=10, prompt_tokens_details=_details(7)),
    )
    proxy_metadata_kwargs = proxy_metadata
    del proxy_metadata_kwargs
    metadata, kwargs = _kwargs(
        "proxy-cache-hit",
        body=_body([_message("hello")]),
    )
    kwargs["cache_hit"] = True
    evidence = attach_pc16_generation_evidence(
        metadata=metadata,
        kwargs=kwargs,
        usage=SimpleNamespace(prompt_tokens=10, prompt_tokens_details=_details(7)),
        resolved_provider="openai",
        wire_model="gpt-6-luna",
        environment="alpha",
    )
    assert evidence is metadata["pc16_cache_evidence_v1"]
    assert proxy["cached_read"]["state"] == "positive"
    assert evidence["cached_read"]["state"] == "proxy_response_cache"
    assert evidence["cached_read"]["state"] != "positive"
    assert evidence["cached_read"]["count"] is None


def test_matching_final_wire_prefix_is_append_only_only_after_durable_acceptance():
    first_metadata, first = _attach(
        "attempt-1",
        messages=[_message("ingress-only")],
        body=_body([_message("m0"), _message("m1")]),
    )
    assert first["comparison"]["append_only"] is None
    assert first["comparison"]["reason"] == "missing_baseline"
    assert _RAW not in json.dumps(first["bounded_attempt"])

    _later_metadata, later = _attach(
        "attempt-2",
        body=_body([_message("m0"), _message("m1"), _message("m2")]),
    )
    assert later["comparison"]["reason"] == "missing_baseline"
    assert later["comparison"]["append_only"] is None

    _accept(first_metadata)
    _matched_metadata, matched = _attach(
        "attempt-3",
        messages=[_message("m0"), _message(_RAW)],
        body=_body([_message("m0"), _message("m1"), _message("m2")]),
    )
    assert matched["comparison"]["availability"] == "available"
    assert matched["comparison"]["append_only"] is True
    assert matched["comparison"]["first_changed_position"] is None
    assert matched["comparison"]["predecessor_attempt_id"] == first["attempt_id"]
    assert matched["comparison"]["ingress_outbound"]["relation"] == "changed"
    rendered = json.dumps(matched)
    assert _RAW not in rendered
    assert "pc16-cache-key" not in rendered

    _changed_metadata, changed = _attach(
        "attempt-4",
        body=_body([_message("m0"), _message("mx"), _message("m2")]),
    )
    assert changed["comparison"]["append_only"] is False
    assert changed["comparison"]["first_changed_position"] == 1

    retry_metadata, _retry = _attach(
        "attempt-retry",
        retries=1,
        body=_body([_message("m0"), _message("retry-body")]),
    )
    _accept(retry_metadata)
    _after_retry_metadata, after_retry = _attach(
        "attempt-5",
        body=_body([_message("m0"), _message("m1"), _message("m2")]),
    )
    assert after_retry["comparison"]["predecessor_attempt_id"] == first["attempt_id"]
    assert after_retry["comparison"]["append_only"] is True


def test_unsuccessful_flush_does_not_seed_a_predecessor(monkeypatch: pytest.MonkeyPatch):
    metadata, evidence = _attach(
        "unflushed",
        body=_body([_message("m0"), _message("m1")]),
    )
    record = {"metadata": metadata, "end_time": 50}
    assert evidence["bounded_attempt"]["final_wire"] is True

    def _fail(_records):
        raise RuntimeError("persist failed")

    monkeypatch.setattr(
        "litellm.integrations.aawm_session_history.writer._get_persist_session_history_records",
        lambda: _fail,
    )
    assert _flush_session_history_batch([record]) is False
    _session_history_finish_worker_batch([record], persisted=False)

    _next_metadata, nxt = _attach(
        "after-failed-flush",
        body=_body([_message("m0"), _message("m1"), _message("m2")]),
    )
    assert nxt["comparison"]["reason"] == "missing_baseline"
    assert nxt["comparison"]["append_only"] is None
    assert nxt["comparison"]["predecessor_attempt_id"] is None


def test_two_principals_do_not_share_a_predecessor():
    first_metadata, first = _attach(
        "principal-a-attempt",
        principal="hash-a",
        body=_body([_message("m0")]),
    )
    _accept(first_metadata)
    _other_metadata, other = _attach(
        "principal-b-attempt",
        principal="hash-b",
        body=_body([_message("m0"), _message("m1")]),
    )
    assert other["comparison"]["reason"] == "missing_baseline"
    assert other["comparison"]["predecessor_attempt_id"] is None
    assert other["comparison"]["append_only"] is None
    _same_metadata, same = _attach(
        "principal-a-followup",
        principal="hash-a",
        body=_body([_message("m0"), _message("m1")]),
    )
    assert same["comparison"]["predecessor_attempt_id"] == first["attempt_id"]
    assert same["comparison"]["append_only"] is True
    del _same_metadata


def test_missing_principal_is_identity_unavailable_even_with_a_client_header():
    _metadata, evidence = _attach(
        "no-principal",
        principal=None,
        metadata_principal="cd" * 32,
        headers={
            "x-principal": "forged",
            "x-litellm-user-api-key-hash": "forged-hash",
            "x-api-key-hash": "forged-hash",
        },
        body=_body([_message("m0")]),
    )
    assert evidence["comparison"]["availability"] == "unavailable"
    assert evidence["comparison"]["reason"] == "identity_unavailable"
    assert evidence["comparison"]["append_only"] is None
    assert "bounded_attempt" not in evidence
    rendered = json.dumps(evidence)
    assert "forged" not in rendered
    assert "cd" * 32 not in rendered


def test_missing_final_wire_does_not_match_inbound_text():
    ingress = [_message("m0"), _message("m1"), _message("m2")]
    first_metadata, _first = _attach(
        "final-wire",
        body=_body([_message("m0"), _message("m1")]),
    )
    _accept(first_metadata)
    _metadata, inbound_only = _attach(
        "inbound-only",
        messages=ingress,
        body=None,
        proxy_body=_body(ingress),
    )
    assert inbound_only["comparison"]["reason"] == "final_wire_unavailable"
    assert inbound_only["comparison"]["append_only"] is None
    assert inbound_only["comparison"]["predecessor_attempt_id"] is None
    assert inbound_only["comparison"]["append_only"] is not True
    assert "bounded_attempt" not in inbound_only

    _empty_metadata, empty_lists = _attach(
        "empty-final",
        messages=[_message("m0"), _message("m1")],
        body={"model": "gpt-6-luna", "messages": []},
    )
    assert empty_lists["comparison"]["reason"] == "final_wire_unavailable"
    assert empty_lists["comparison"]["append_only"] is not True


def test_validation_header_one_versus_absence_and_alias_does_not_override_provider():
    from litellm.integrations.aawm_session_history.pc16_cache_accounting import (
        PC16_REDUCED_SERVER_CONTEXT_KEY,
    )

    echoed_metadata, echoed_kwargs = _kwargs(
        "validation-echoed",
        headers={"X-AAWM-Cache-Validation": "1"},
        body=_body([_message("m0")]),
        workload="ordinary",
    )
    echoed = attach_pc16_generation_evidence(
        metadata=echoed_metadata,
        kwargs=echoed_kwargs,
        resolved_provider="openai",
        wire_model="gpt-6-luna",
        environment="alpha",
    )
    assert echoed["classification"]["validation_marker"] == "absent"
    assert echoed["classification"]["workload"] != "validation"

    marked_metadata, marked_kwargs = _kwargs(
        "validation",
        body=_body([_message("m0")]),
        workload="ordinary",
    )
    marked_kwargs["litellm_params"][PC16_REDUCED_SERVER_CONTEXT_KEY] = {"validation": True}
    marked = attach_pc16_generation_evidence(
        metadata=marked_metadata,
        kwargs=marked_kwargs,
        resolved_provider="openai",
        wire_model="gpt-6-luna",
        environment="alpha",
    )
    assert marked["classification"]["validation_marker"] == "present"
    assert marked["classification"]["workload"] == "validation"

    _plain_metadata, plain = _attach(
        "ordinary",
        body=_body([_message("m0")]),
    )
    assert plain["classification"]["validation_marker"] == "absent"
    assert plain["classification"]["workload"] == "unknown"
    assert plain["classification"]["workload_source"] == "absent"

    _launched_metadata, launched = _attach(
        "launched-ordinary",
        workload="ordinary",
        body=_body([_message("m0")]),
    )
    assert launched["classification"]["workload"] == "unknown"
    assert launched["classification"]["workload_source"] == "absent"

    _flagged_metadata, flagged = _attach(
        "flagged-ordinary",
        is_ordinary=True,
        body=_body([_message("m0")]),
    )
    assert flagged["classification"]["workload"] == "unknown"
    assert flagged["classification"]["workload_source"] == "absent"

    _review_metadata, review = _attach(
        "caller-auto-review",
        alias="codex-auto-review",
        body=_body([_message("m0")]),
    )
    assert review["classification"]["workload"] == "unknown"
    assert review["classification"]["workload_source"] == "absent"

    _child_metadata, child = _attach(
        "caller-subagent",
        thread_source="subagent",
        body=_body([_message("m0")]),
    )
    assert child["classification"]["workload"] == "unknown"
    assert child["classification"]["workload_source"] == "absent"

    _other_metadata, other = _attach(
        "not-validation",
        headers={"x-aawm-cache-validation": "0"},
        body=_body([_message("m0")]),
    )
    assert other["classification"]["validation_marker"] == "absent"
    assert other["classification"]["workload"] != "validation"

    _nous_metadata, nous = _attach(
        "nous-alias",
        provider="nous",
        model="upstage/solar-mini",
        alias="sota-nous",
        resolved_provider="nous",
        body=_body([_message("m0")]),
    )
    assert nous["resolved_provider"] == "nous"
    assert nous["classification"]["resolved_provider"] == "nous"
    assert nous["classification"]["workload"] == "unknown"
    assert nous["alias"] == "sota-nous"

    _xai_metadata, xai = _attach(
        "xai-alias",
        provider="openai",
        model="grok-build",
        alias="sota-xai",
        body=_body([_message("m0")]),
    )
    assert xai["resolved_provider"] == "xai"
    assert xai["classification"]["resolved_provider"] == "xai"
    assert xai["alias"] == "sota-xai"


def _untrusted_ordinary_body() -> dict:
    return {
        "model": "gpt-6-luna",
        "messages": [{"role": "user", "content": "stock"}],
        "metadata": {
            "is_ordinary": True,
            "is_subagent": True,
            "is_auto_review": True,
            "is_memory": True,
            "is_synthetic": True,
            "workload_type": "synthetic",
            "thread_source": "subagent",
            "requested_model_alias": "codex-auto-review",
            "inbound_model_alias": "chatgpt/codex-auto-review",
            "_pc16_ordinary_token": "forged",
            "source": {"subagent": True, "thread_source": "subagent"},
        },
    }


def _classify_workload(metadata, kwargs):
    from litellm.integrations.aawm_session_history.pc16_cache_accounting import (
        _server_workload_flags,
        _shipped_classification,
    )
    from litellm.integrations.aawm_session_history.pc16_cache_classification import (
        build_pc16_classification,
    )

    flags = _server_workload_flags(dict(metadata), kwargs)
    classified = _shipped_classification(
        build_pc16_classification,
        identity={
            "logical_call_id": "stock-logical",
            "attempt_id": "stock-attempt",
            "terminal_outcome": "completed",
            "dispatch_kind": "primary",
        },
        metadata=dict(metadata),
        kwargs=kwargs,
        count_metadata={},
        comparison={"availability": "unavailable", "reason": "missing_baseline"},
    )
    return flags, classified


def _http_request(path: str, body: dict, headers: dict[str, str]):
    from fastapi import Request

    raw = json.dumps(body).encode("utf-8")
    sent = False

    async def receive():
        nonlocal sent
        if sent:
            return {"type": "http.request", "body": b"", "more_body": False}
        sent = True
        return {"type": "http.request", "body": raw, "more_body": False}

    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("utf-8"),
        "query_string": b"",
        "headers": [
            (key.lower().encode("utf-8"), value.encode("utf-8"))
            for key, value in headers.items()
        ],
        "client": ("127.0.0.1", 1234),
        "server": ("test", 80),
    }
    return Request(scope, receive)


def _callback_evidence(
    metadata: dict,
    *,
    headers: dict | None = None,
    body: dict | None = None,
    request=None,
):
    proxy_body = body if isinstance(body, dict) else {"metadata": metadata}
    call = {
        "litellm_params": {
            "metadata": metadata,
            "proxy_server_request": {"headers": headers or {}, "body": proxy_body},
        },
        "passthrough_logging_payload": {"request_body": proxy_body},
    }
    if headers is not None:
        call["additional_args"] = {"headers": headers}
    evidence = attach_pc16_generation_evidence(
        metadata=metadata,
        kwargs=call,
        resolved_provider="openai",
        wire_model="gpt-6-luna",
        call_type="aresponses",
        environment="alpha",
        deployed_revision="rev",
        request=request,
    )
    return evidence


def _history_result() -> dict:
    return {
        "id": "resp-pc16-handoff",
        "model": "gpt-6-luna",
        "usage": {
            "prompt_tokens": 9,
            "completion_tokens": 1,
            "total_tokens": 10,
        },
    }


def _session_history_record(kwargs: dict):
    """Production history builder. It does not take a request argument."""

    from litellm.integrations.aawm_agent_identity import _build_session_history_record

    params = kwargs.get("litellm_params")
    if not isinstance(params, dict):
        params = {}
        kwargs["litellm_params"] = params
    metadata = params.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
        params["metadata"] = metadata
    metadata.setdefault("session_id", "pc16-handoff")
    metadata.setdefault("logical_call_id", "logical-pc16-handoff")
    kwargs.setdefault("litellm_call_id", "call-pc16-handoff")
    kwargs.setdefault("custom_llm_provider", "openai")
    kwargs.setdefault("call_type", "completion")
    kwargs.setdefault("model", "gpt-6-luna")
    kwargs.setdefault("standard_logging_object", {"metadata": {}, "request_tags": []})
    kwargs.setdefault("passthrough_logging_payload", {"request_body": {}})
    return _build_session_history_record(
        kwargs=kwargs,
        result=_history_result(),
        start_time="2026-12-16T00:00:00Z",
        end_time="2026-12-16T00:00:01Z",
    )


def _history_classification(kwargs: dict) -> dict:
    record = _session_history_record(kwargs)
    assert record is not None
    evidence = record["metadata"]["pc16_cache_evidence_v1"]
    return evidence["classification"]


def _passthrough_logging_kwargs(request, body: dict, principal):
    from datetime import datetime

    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.proxy.pass_through_endpoints import pass_through_endpoints as endpoints
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        HttpPassThroughEndpointHelpers,
    )
    from litellm.types.passthrough_endpoints.pass_through_endpoints import (
        PassthroughStandardLoggingPayload,
    )

    # End-user lookup imports the proxy app. The handoff under test does not.
    previous_end_user = endpoints.get_end_user_id_from_request_body
    endpoints.get_end_user_id_from_request_body = lambda **_kwargs: None
    try:
        logging_obj = LiteLLMLoggingObj(
            model="gpt-6-luna",
            messages=[],
            stream=True,
            call_type="pass_through_endpoint",
            start_time=datetime.now(),
            litellm_call_id="call-pc16-passthrough",
            function_id="pc16-passthrough",
        )
        kwargs = HttpPassThroughEndpointHelpers._init_kwargs_for_pass_through_endpoint(
            request=request,
            user_api_key_dict=principal,
            passthrough_logging_payload=PassthroughStandardLoggingPayload(
                url="https://pc16.invalid/v1/responses",
                request_body=body,
            ),
            logging_obj=logging_obj,
            _parsed_body=body,
            litellm_call_id="call-pc16-passthrough",
        )
    finally:
        endpoints.get_end_user_id_from_request_body = previous_end_user
    return kwargs, logging_obj


def _install_responses_route(monkeypatch: pytest.MonkeyPatch) -> dict:
    from fastapi import Response

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.pass_through_endpoints import llm_passthrough_endpoints as routes

    parsed: list[dict] = []
    real_get_request_body = routes.get_request_body

    async def _capture_request_body(request):
        body = await real_get_request_body(request)
        parsed.append(body)
        return body

    async def _handler(**kwargs):
        del kwargs
        return Response(status_code=200)

    monkeypatch.setattr(routes, "get_request_body", _capture_request_body)
    monkeypatch.setattr(routes, "maybe_proxy_muse_code_responses", _async_none)
    monkeypatch.setattr(routes, "_should_use_direct_codex_oauth_inventory", lambda *_a, **_k: False)
    monkeypatch.setattr(routes, "_should_preserve_openai_client_auth", lambda *_a, **_k: True)
    monkeypatch.setattr(
        routes.BaseOpenAIPassThroughHandler,
        "_base_openai_pass_through_handler",
        _handler,
    )
    return {
        "routes": routes,
        "parsed": parsed,
        "principal": UserAPIKeyAuth(api_key="sk-pc16-server-principal"),
        "empty": UserAPIKeyAuth(),
        "headers": {"content-type": "application/json", "originator": "codex_cli"},
    }


async def _post_responses(route: dict, body: dict, principal, headers: dict | None = None):
    from fastapi import Response

    request = _http_request(
        "/openai_passthrough/v1/responses",
        body,
        headers or route["headers"],
    )
    route["last_request"] = request
    await route["routes"].openai_proxy_route(
        "v1/responses",
        request,
        Response(),
        principal,
    )
    return route["parsed"][-1]


@pytest.mark.asyncio
async def test_responses_passthrough_ordinary_survives_callback_not_copies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from copy import deepcopy

    route = _install_responses_route(monkeypatch)
    parsed = await _post_responses(route, _untrusted_ordinary_body(), route["principal"])
    request = route["last_request"]
    shallow = dict(parsed)
    copied = deepcopy(parsed)
    evidence = _callback_evidence({}, request=request)
    assert evidence["classification"]["workload"] == "ordinary"
    assert evidence["classification"]["workload_source"] == "ingress"
    assert evidence["classification"]["session_relation"] == "unknown"
    rendered = json.dumps(parsed)
    assert "pc16_server_validation_marker" not in rendered
    assert "object at" not in rendered
    assert _callback_evidence({}, body=shallow)["classification"]["workload"] == "unknown"
    assert _callback_evidence({}, body=copied)["classification"]["workload"] == "unknown"


@pytest.mark.asyncio
async def test_empty_principal_and_chat_completions_stay_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import Response

    route = _install_responses_route(monkeypatch)
    empty_parsed = await _post_responses(route, _untrusted_ordinary_body(), route["empty"])
    assert "litellm_metadata" not in empty_parsed
    assert empty_parsed["metadata"]["_pc16_ordinary_token"] == "forged"
    empty_evidence = _callback_evidence(
        dict(empty_parsed["metadata"]),
        request=route["last_request"],
    )
    assert empty_evidence["classification"]["workload"] == "unknown"
    assert empty_evidence["classification"]["workload_source"] == "absent"

    chat_body = _untrusted_ordinary_body()
    chat_request = _http_request(
        "/openai_passthrough/v1/chat/completions",
        chat_body,
        route["headers"],
    )
    await route["routes"].openai_proxy_route(
        "v1/chat/completions",
        chat_request,
        Response(),
        route["principal"],
    )
    assert "litellm_metadata" not in route["parsed"][-1]
    chat_evidence = _callback_evidence(
        dict(route["parsed"][-1]["metadata"]),
        request=chat_request,
    )
    assert chat_evidence["classification"]["workload"] == "unknown"


def _install_quota_exempt_inventory(monkeypatch: pytest.MonkeyPatch, route: dict) -> None:
    from litellm.proxy.common_utils.http_parsing_utils import (
        _safe_set_request_parsed_body,
    )
    from litellm.proxy.pass_through_endpoints.aawm_request_policy.observability_metadata import (
        _merge_litellm_metadata,
    )

    async def _select(request, request_body=None, **kwargs):
        del kwargs
        merged = _merge_litellm_metadata(
            request_body if isinstance(request_body, dict) else {},
            extra_fields={"codex_oauth_direct_inventory": True},
        )
        _safe_set_request_parsed_body(request, merged)
        return (
            SimpleNamespace(headers={"authorization": "Bearer server"}),
            {"ordinary_quota_applicable": False},
            merged,
        )

    monkeypatch.setattr(route["routes"], "_should_use_direct_codex_oauth_inventory", lambda *_a, **_k: True)
    monkeypatch.setattr(
        route["routes"]._aawm_codex_oauth,
        "select_and_bind_direct_codex_oauth_inventory",
        _select,
    )


@pytest.mark.asyncio
async def test_cached_inventory_body_stays_unknown_when_client_claims_child(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import Response

    from litellm.proxy.common_utils.http_parsing_utils import (
        _safe_get_request_parsed_body,
    )

    route = _install_responses_route(monkeypatch)
    _install_quota_exempt_inventory(monkeypatch, route)
    # The inventory bind proves the route. A client child header is not
    # ordinary work and is not a server child association. Quota exemption
    # still is not a child label.
    request = _http_request(
        "/openai_passthrough/v1/responses",
        _untrusted_ordinary_body(),
        {"content-type": "application/json", "x-openai-subagent": "child-agent"},
    )
    await route["routes"].openai_proxy_route(
        "v1/responses",
        request,
        Response(),
        route["principal"],
    )
    cached = _safe_get_request_parsed_body(request)
    assert isinstance(cached, dict)
    cached_evidence = _callback_evidence(cached["litellm_metadata"], request=request)
    assert cached_evidence["classification"]["workload"] == "unknown"
    assert cached_evidence["classification"]["workload"] != "ordinary"
    assert cached_evidence["classification"]["workload"] != "subagent"
    assert "_pc16_" not in json.dumps(cached["litellm_metadata"])


@pytest.mark.asyncio
async def test_inventory_bind_without_child_claim_is_ordinary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import Response

    from litellm.proxy.common_utils.http_parsing_utils import (
        _safe_get_request_parsed_body,
    )

    route = _install_responses_route(monkeypatch)
    _install_quota_exempt_inventory(monkeypatch, route)
    request = _http_request(
        "/openai_passthrough/v1/responses",
        _untrusted_ordinary_body(),
        {"content-type": "application/json"},
    )
    await route["routes"].openai_proxy_route(
        "v1/responses",
        request,
        Response(),
        route["principal"],
    )
    cached = _safe_get_request_parsed_body(request)
    assert isinstance(cached, dict)
    evidence = _callback_evidence(cached["litellm_metadata"], request=request)
    assert evidence["classification"]["workload"] == "ordinary"
    assert _callback_evidence({})["classification"]["workload"] == "unknown"
    assert evidence["classification"]["workload_source"] == "ingress"
    assert "_pc16_" not in json.dumps(cached["litellm_metadata"])


@pytest.mark.asyncio
async def test_codex_native_client_subagent_header_stays_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import Response

    route = _install_responses_route(monkeypatch)
    request = _http_request(
        "/openai_passthrough/v1/responses",
        _untrusted_ordinary_body(),
        {
            "content-type": "application/json",
            "originator": "codex_cli",
            "user-agent": "codex-cli",
            "x-openai-subagent": "child-agent",
        },
    )
    await route["routes"].openai_proxy_route(
        "v1/responses",
        request,
        Response(),
        route["principal"],
    )
    parsed = route["parsed"][-1]
    evidence = _callback_evidence({}, request=request)
    assert evidence["classification"]["workload"] == "unknown"
    assert evidence["classification"]["workload"] != "ordinary"
    assert evidence["classification"]["workload"] != "subagent"
    rendered = json.dumps(parsed)
    assert "pc16_server_validation_marker" not in rendered
    assert "object at" not in rendered


@pytest.mark.asyncio
async def test_server_auto_review_survives_a_client_subagent_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import Response

    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.session_affinity import (
        activate_codex_auto_review_session_identity,
    )

    route = _install_responses_route(monkeypatch)
    review_request = _http_request(
        "/openai_passthrough/v1/responses",
        _untrusted_ordinary_body(),
        {**route["headers"], "x-openai-subagent": "child-agent"},
    )
    assert activate_codex_auto_review_session_identity(
        request=review_request,
        parent_session_identity="session-parent",
    )
    await route["routes"].openai_proxy_route(
        "v1/responses",
        review_request,
        Response(),
        route["principal"],
    )
    review_body = route["parsed"][-1]
    review_evidence = _callback_evidence({}, request=review_request)
    assert review_evidence["classification"]["workload"] == "auto_review"
    assert review_evidence["classification"]["workload_source"] == "ingress"
    rendered = json.dumps(review_body)
    assert "pc16_server_validation_marker" not in rendered
    assert "object at" not in rendered


def test_passed_server_subagent_value_is_subagent_at_the_callback() -> None:
    from litellm.integrations.aawm_session_history.pc16_cache_accounting import (
        note_pc16_codex_responses_ingress,
    )
    from litellm.proxy._types import UserAPIKeyAuth

    body = _untrusted_ordinary_body()
    request = _http_request(
        "/openai_passthrough/v1/responses",
        body,
        {"content-type": "application/json", "x-openai-subagent": "child-agent"},
    )
    assert note_pc16_codex_responses_ingress(
        body,
        request=request,
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-pc16-server-principal"),
        server_established=True,
        subagent_header="server-child",
    )
    evidence = _callback_evidence({}, request=request)
    assert evidence["classification"]["workload"] == "subagent"
    assert evidence["classification"]["workload_source"] == "ingress"
    rendered = json.dumps(body)
    assert "pc16_server_validation_marker" not in rendered
    assert "object at" not in rendered


@pytest.mark.asyncio
async def test_deep_copied_marker_is_absent_from_alias_log_and_durable_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from copy import deepcopy

    from fastapi import Response

    from litellm.integrations.aawm_session_history.record import (
        _build_session_history_db_payload,
    )
    from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        audit_persist,
    )

    route = _install_responses_route(monkeypatch)
    request = _http_request(
        "/openai_passthrough/v1/responses",
        _untrusted_ordinary_body(),
        route["headers"],
    )
    await route["routes"].openai_proxy_route(
        "v1/responses",
        request,
        Response(),
        route["principal"],
    )
    parsed = route["parsed"][-1]
    copied_before_callback = deepcopy(parsed)
    leaked = safe_dumps(copied_before_callback)
    assert "object at" not in leaked
    assert "pc16_server_validation_marker" not in leaked
    logged_metadata: dict = {}
    evidence = _callback_evidence(logged_metadata, request=request)
    assert evidence["classification"]["workload"] == "ordinary"
    assert "object at" not in json.dumps(parsed)

    durable_metadata = dict(logged_metadata)
    durable_metadata["_pc16_ordinary_token"] = object()
    payload = _build_session_history_db_payload(
        {"metadata": durable_metadata, "tool_names": [], "litellm_wheel_versions": {}}
    )
    rendered = next(item for item in payload if isinstance(item, str) and "ordinary" in item)
    assert '"workload": "ordinary"' in rendered or '"workload":"ordinary"' in rendered
    assert "_pc16_" not in rendered
    assert "object at" not in rendered

    logged: list[str] = []
    monkeypatch.setattr(audit_persist, "_record_auto_agent_alias_route_status_rollup", lambda _event: None)
    monkeypatch.setattr(audit_persist, "_aawm_alias_route_verbose_json_enabled", lambda: True)
    monkeypatch.setattr(audit_persist, "_aawm_alias_route_healthy_json_enabled", lambda: True)
    monkeypatch.setattr(audit_persist.verbose_aawm_route_logger, "info", logged.append)
    audit_persist._emit_auto_agent_alias_route_event(
        {
            "event_type": "candidate_failed",
            "alias_model": "codex-auto-agent",
            "failure_class": "marker",
            "metadata": durable_metadata,
        }
    )
    assert logged
    assert '"workload":"ordinary"' in logged[0]
    assert "_pc16_" not in logged[0]
    assert "object at" not in logged[0]


@pytest.mark.asyncio
async def test_alias_deepcopy_keeps_the_ordinary_workload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing import (
        attempt_records,
    )

    route = _install_responses_route(monkeypatch)
    request = _http_request(
        "/openai_passthrough/v1/responses",
        _untrusted_ordinary_body(),
        route["headers"],
    )
    from fastapi import Response

    await route["routes"].openai_proxy_route(
        "v1/responses",
        request,
        Response(),
        route["principal"],
    )
    stamped = route["parsed"][-1]
    copied = attempt_records._add_codex_auto_agent_alias_metadata(
        stamped,
        request=request,
        selection={
            "candidate": {
                "provider": "openai",
                "model": "gpt-5",
                "route_family": "codex_responses",
                "last_resort": False,
            },
            "lane_key": "openai:gpt-5",
            "alias_model": "codex-auto-agent",
            "selection_reason": "round_robin",
            "skipped": [],
        },
        attempts=[],
    )
    copied_evidence = _callback_evidence(copied["litellm_metadata"], request=request)
    assert _callback_evidence(dict(copied["litellm_metadata"]))["classification"]["workload"] == "unknown"
    assert copied_evidence["classification"]["workload"] == "ordinary"
    assert copied_evidence["classification"]["workload_source"] == "ingress"
    rendered = json.dumps(copied["litellm_metadata"])
    assert "pc16_server_validation_marker" not in rendered
    assert "object at" not in rendered


@pytest.mark.asyncio
async def test_muse_return_keeps_the_established_workload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import Response

    from litellm.proxy.pass_through_endpoints import muse_code_gateway as muse

    route = _install_responses_route(monkeypatch)
    monkeypatch.setenv(muse.AAWM_MUSE_CODE_FACADE_ENABLED_ENV, "1")
    monkeypatch.setattr(muse, "load_muse_code_server_bearer", lambda: "server-bearer")
    captured: dict = {}

    async def _send(**kwargs):
        captured["body"] = kwargs.get("provider_bound_body")
        transport = httpx.MockTransport(lambda _request: httpx.Response(200, json={"id": "muse-ok"}))
        client = httpx.AsyncClient(transport=transport)
        upstream = client.build_request("POST", "https://example.test/v1/responses")
        return client, await client.send(upstream)

    monkeypatch.setattr(muse, "_send_upstream_with_transient_retry", _send)
    monkeypatch.setattr(route["routes"], "maybe_proxy_muse_code_responses", muse.maybe_proxy_muse_code_responses)
    body = _untrusted_ordinary_body()
    body["model"] = "muse-test"
    muse_request = _http_request(
        "/openai_passthrough/v1/responses",
        body,
        {
            **route["headers"],
            "authorization": "Bearer inbound",
            "session_id": "pc16-muse-session",
        },
    )
    await route["routes"].openai_proxy_route(
        "v1/responses",
        muse_request,
        Response(),
        route["principal"],
    )
    provider_body = captured["body"]
    assert isinstance(provider_body, dict)
    native_kwargs = muse._build_native_muse_session_history_kwargs(
        request=muse_request,
        request_payload={"model": "muse-test"},
        terminal={
            "response_id": "resp-muse-ordinary",
            "response_model": "muse-test",
            "usage": {"input_tokens": 1, "output_tokens": 1},
        },
        upstream_request_id="upstream-muse-ordinary",
        provider_bound_body=provider_body,
    )
    assert native_kwargs is not None
    assert "request" not in native_kwargs
    held = _history_classification(native_kwargs)
    assert held["workload"] == "ordinary"
    assert held["workload_source"] == "ingress"
    rendered = json.dumps(provider_body)
    assert "pc16_server_validation_marker" not in rendered
    assert "pc16_reduced_server_context" not in rendered
    assert "object at" not in rendered


class _MuseByteStream(httpx.AsyncByteStream):
    def __init__(self, chunks: tuple[bytes, ...]) -> None:
        self._chunks = chunks

    async def __aiter__(self):
        for chunk in self._chunks:
            yield chunk

    async def aclose(self) -> None:
        return None


def _muse_completed_sse() -> bytes:
    event = {
        "type": "response.completed",
        "response": {
            "id": "resp_pc16_muse_ingress",
            "object": "response",
            "status": "completed",
            "model": "muse-spark-1.3-contributor",
            "usage": {"input_tokens": 3, "output_tokens": 1, "total_tokens": 4},
        },
    }
    return (
        b"event: response.completed\n"
        b"data: " + json.dumps(event, separators=(",", ":")).encode() + b"\n\n"
        b"data: [DONE]\n\n"
    )


def _install_muse_transport(monkeypatch: pytest.MonkeyPatch) -> list:
    from litellm.proxy.pass_through_endpoints import muse_code_gateway as muse

    sent: list = []
    sse = _muse_completed_sse()

    def _handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(
            200,
            stream=_MuseByteStream((sse,)),
            headers={
                "content-type": "text/event-stream",
                "x-request-id": "upstream-pc16-muse",
            },
            request=request,
        )

    monkeypatch.setenv(muse.AAWM_MUSE_CODE_FACADE_ENABLED_ENV, "1")
    monkeypatch.setenv(muse.AAWM_MUSE_CODE_HIDDEN_RETRY_BUDGET_SECONDS_ENV, "0")
    monkeypatch.setattr(muse, "load_muse_code_server_bearer", lambda: "server-bearer")
    monkeypatch.setattr(muse, "_get_upstream_transport", lambda: httpx.MockTransport(_handler))
    return sent


async def _consume_streaming_response(response) -> None:
    iterator = getattr(response, "body_iterator", None)
    if iterator is None:
        return
    async for _chunk in iterator:
        pass


async def _capture_stream_callbacks(invoke) -> list[dict]:
    from litellm.integrations.aawm_agent_identity import aawm_agent_identity_instance

    captured: list[dict] = []

    async def _capture(callback_kwargs, _response, _start, _end):
        captured.append(callback_kwargs)

    patch = pytest.MonkeyPatch()
    patch.setattr(aawm_agent_identity_instance, "async_log_success_event", _capture)
    try:
        await invoke()
    finally:
        patch.undo()
    return captured


def _muse_stream_body() -> dict:
    return {"model": "muse-spark-1.3-contributor", "input": "ping", "stream": True}


def _codex_muse_request(session_id: str):
    return _http_request(
        "/openai_passthrough/v1/responses",
        _muse_stream_body(),
        {
            "content-type": "application/json",
            "originator": "codex_cli",
            "session_id": session_id,
        },
    )


def _assert_callbacks(callbacks: list[dict], *, workload: str, marker: str, principal) -> None:
    from litellm.proxy.pass_through_endpoints.muse_code_gateway import (
        _MUSE_CARRIED_PROJECTION,
    )

    assert callbacks
    for callback_kwargs in callbacks:
        assert "request" not in callback_kwargs
        assert callback_kwargs.get("user_api_key_dict") == principal
        classified = _history_classification(callback_kwargs)
        assert classified["workload"] == workload
        assert classified["validation_marker"] == marker
        rendered = json.dumps(callback_kwargs.get("user_api_key_dict"))
        assert "object at" not in rendered
        assert "sk-" not in rendered
        assert "server-bearer" not in rendered
        assert "muse-client-bearer" not in rendered
        assert _MUSE_CARRIED_PROJECTION not in (callback_kwargs.get("user_api_key_dict") or {})


async def _post_openai_muse(route: dict, request, principal):
    from fastapi import Response

    response = await route["routes"].openai_proxy_route(
        "v1/responses",
        request,
        Response(),
        principal,
    )
    await _consume_streaming_response(response)


@pytest.mark.asyncio
async def test_openai_route_carries_only_the_verified_muse_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.pass_through_endpoints import muse_code_gateway as muse

    route = _install_responses_route(monkeypatch)
    sent = _install_muse_transport(monkeypatch)
    monkeypatch.setattr(
        route["routes"],
        "maybe_proxy_muse_code_responses",
        muse.maybe_proxy_muse_code_responses,
    )
    request = _codex_muse_request("pc16-muse-verified-principal")
    callbacks = await _capture_stream_callbacks(
        lambda: _post_openai_muse(route, request, route["principal"])
    )
    hashed = route["principal"].token
    assert isinstance(hashed, str)
    outbound = sent[-1]
    assert hashed.encode("utf-8") not in outbound.content
    assert hashed not in json.dumps(dict(outbound.headers))
    assert b"sk-pc16-server-principal" not in outbound.content
    _assert_callbacks(
        callbacks,
        workload="ordinary",
        marker="absent",
        principal={"token": hashed},
    )
    assert not isinstance(callbacks[0].get("user_api_key_dict"), UserAPIKeyAuth)
    assert callbacks[0] and _history_classification(callbacks[0])["workload_source"] == "ingress"


@pytest.mark.asyncio
async def test_unverified_openai_route_does_not_carry_a_muse_principal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.pass_through_endpoints import muse_code_gateway as muse

    route = _install_responses_route(monkeypatch)
    _install_muse_transport(monkeypatch)
    monkeypatch.setattr(
        route["routes"],
        "maybe_proxy_muse_code_responses",
        muse.maybe_proxy_muse_code_responses,
    )
    request = _codex_muse_request("pc16-muse-unverified-principal")
    request.state.aawm_prompt_cache_auth_unverified = True
    callbacks = await _capture_stream_callbacks(
        lambda: _post_openai_muse(route, request, route["principal"])
    )
    _assert_callbacks(callbacks, workload="unknown", marker="absent", principal=None)
    hashed = route["principal"].token
    assert isinstance(hashed, str)
    assert hashed not in json.dumps(callbacks, default=str)


@pytest.mark.asyncio
async def test_forged_muse_token_projection_stays_untrusted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.pass_through_endpoints import muse_code_gateway as muse

    route = _install_responses_route(monkeypatch)
    _install_muse_transport(monkeypatch)
    hashed = route["principal"].token
    assert isinstance(hashed, str)
    request = _codex_muse_request("pc16-muse-forged-principal")

    async def _forged():
        response = await muse.maybe_proxy_muse_code_responses(
            request,
            principal={"token": hashed},
        )
        await _consume_streaming_response(response)

    callbacks = await _capture_stream_callbacks(_forged)
    _assert_callbacks(callbacks, workload="unknown", marker="absent", principal=None)


@pytest.mark.asyncio
async def test_native_muse_responses_validation_survives_auth_entrypoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    marked = await _native_muse_auth_case(monkeypatch, validation=True)
    _assert_native_muse_case(marked, workload="validation", marker="present")
    unmarked = await _native_muse_auth_case(monkeypatch, validation=False)
    _assert_native_muse_case(unmarked, workload="unknown", marker="absent")


async def _native_muse_auth_case(monkeypatch: pytest.MonkeyPatch, *, validation: bool) -> dict:
    from litellm.proxy.pass_through_endpoints import muse_code_gateway as muse

    bearer = "muse-client-bearer-not-a-principal"
    headers = {
        "content-type": "application/json",
        "authorization": f"Bearer {bearer}",
        "user-agent": "muse-build/1.4.25",
        "x-client-id": "tbh:exec",
        "x-tbh-session-id": "11111111-1111-1111-1111-111111111111",
    }
    if validation:
        headers["x-aawm-cache-validation"] = "1"
    sent = _install_muse_transport(monkeypatch)
    request = _http_request("/v1/responses", _muse_stream_body(), headers)
    captured: dict = {}

    async def _invoke():
        captured["auth"] = await muse.muse_code_or_user_api_key_auth(request)
        await _consume_streaming_response(request.scope.get("muse_code_passthrough_response"))

    callbacks = await _capture_stream_callbacks(_invoke)
    return {
        "auth": captured["auth"],
        "callbacks": callbacks,
        "outbound": sent[-1],
        "bearer": bearer,
        "validation": validation,
    }


def _assert_native_muse_case(case: dict, *, workload: str, marker: str) -> None:
    from litellm.proxy._types import aawm_check_api_key_rewrote_credential

    auth = case["auth"]
    outbound = case["outbound"]
    assert auth.api_key is None
    assert auth.token is None
    assert aawm_check_api_key_rewrote_credential(auth) is False
    assert case["bearer"].encode("utf-8") not in outbound.content
    if case["validation"]:
        assert b"x-aawm-cache-validation" not in outbound.content
        assert "x-aawm-cache-validation" not in {name.lower() for name in outbound.headers}
    _assert_callbacks(case["callbacks"], workload=workload, marker=marker, principal=None)
    if workload == "validation":
        assert _history_classification(case["callbacks"][0])["workload_source"] == "ingress"
        rendered = json.dumps(case["callbacks"], default=str)
        assert "pc16_server_validation_marker" not in rendered


def _muse_terminal() -> dict:
    return {
        "response_id": "resp-muse-history",
        "response_model": "muse-test",
        "usage": {"input_tokens": 2, "output_tokens": 1},
    }


async def _capture_muse_callback_kwargs(recorder, **kwargs):
    from litellm.integrations.aawm_agent_identity import aawm_agent_identity_instance

    captured: dict = {}

    async def _capture(callback_kwargs, _response, _start, _end):
        captured["kwargs"] = callback_kwargs

    patch = pytest.MonkeyPatch()
    patch.setattr(aawm_agent_identity_instance, "async_log_success_event", _capture)
    try:
        await recorder(**kwargs)
    finally:
        patch.undo()
    assert "kwargs" in captured
    assert "request" not in captured["kwargs"]
    return captured["kwargs"]


@pytest.mark.asyncio
async def test_muse_callbacks_carry_reduced_context_without_request() -> None:
    from datetime import UTC, datetime

    from litellm.integrations.aawm_session_history.pc16_cache_accounting import (
        note_pc16_codex_responses_ingress,
    )
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.pass_through_endpoints import muse_code_gateway as muse

    verified = UserAPIKeyAuth(api_key="sk-pc16-server-principal")
    permissive = UserAPIKeyAuth(
        api_key="permissive-bearer",
        user_id="codex-user",
        end_user_id="codex-end-user",
    )
    cases = (
        ("ordinary", verified, False, {"content-type": "application/json"}, "ordinary", "absent"),
        (
            "validation",
            permissive,
            True,
            {"content-type": "application/json", "x-aawm-cache-validation": "1"},
            "validation",
            "present",
        ),
        (
            "unmarked",
            permissive,
            True,
            {"content-type": "application/json"},
            "unknown",
            "absent",
        ),
    )
    for name, principal, unverified, headers, workload, marker in cases:
        body = _untrusted_ordinary_body()
        body["model"] = "muse-test"
        body["pc16_reduced_server_context"] = {"workload": "subagent", "validation": True, "forged": True}
        request = _http_request(
            "/openai_passthrough/v1/responses",
            body,
            {**headers, "session_id": f"pc16-muse-{name}"},
        )
        if unverified:
            request.state.aawm_prompt_cache_auth_unverified = True
        assert note_pc16_codex_responses_ingress(
            body,
            request=request,
            user_api_key_dict=principal,
        ) is (workload == "ordinary")
        projected = muse._muse_callback_principal(principal, request)
        if unverified:
            assert projected is None
        else:
            assert isinstance(projected, dict)
            assert set(projected) == {"token"}
            assert not isinstance(projected, UserAPIKeyAuth)
        started = datetime.now(UTC)
        common = {
            "request": request,
            "request_payload": {"model": "muse-test"},
            "terminal": _muse_terminal(),
            "upstream_request_id": f"upstream-{name}",
            "start_time": started,
            "end_time": started,
            "user_api_key_dict": projected,
        }
        native_kwargs = await _capture_muse_callback_kwargs(
            muse._record_native_muse_session_history_success,
            **common,
        )
        adapted_kwargs = await _capture_muse_callback_kwargs(
            muse._record_adapted_muse_session_history_success,
            provider_bound_body=body,
            output_chunks=b"",
            record_tool_activity=False,
            inbound_model_alias=None,
            **common,
        )
        for callback_kwargs in (native_kwargs, adapted_kwargs):
            assert callback_kwargs.get("user_api_key_dict") == projected
            classified = _history_classification(callback_kwargs)
            assert classified["workload"] == workload
            assert classified["validation_marker"] == marker
        proxy_only = {
            "litellm_params": {
                "metadata": {},
                "proxy_server_request": adapted_kwargs["litellm_params"]["proxy_server_request"],
            }
        }
        proxy_classified = _history_classification(proxy_only)
        assert proxy_classified["workload"] == workload
        assert proxy_classified["validation_marker"] == marker
        rendered = json.dumps(body)
        assert "object at" not in rendered
        assert body["pc16_reduced_server_context"]["forged"] is True
        assert body["metadata"]["_pc16_ordinary_token"] == "forged"


@pytest.mark.asyncio
async def test_memory_token_wins_and_validation_header_stays_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.integrations.aawm_session_history.pc16_cache_accounting import (
        _PC16_MEMORY_TOKEN,
    )

    route = _install_responses_route(monkeypatch)
    memory_holder = {"_pc16_memory_token": _PC16_MEMORY_TOKEN}
    memory_evidence = _callback_evidence(memory_holder)
    assert memory_evidence["classification"]["workload"] == "memory"
    assert memory_evidence["classification"]["workload_source"] == "ingress"
    assert "_pc16_" not in json.dumps(memory_holder)

    validation_headers = {**route["headers"], "x-aawm-cache-validation": "1"}
    validation_parsed = await _post_responses(
        route,
        _untrusted_ordinary_body(),
        route["principal"],
        validation_headers,
    )
    validation_request = route["last_request"]
    rendered_validation = json.dumps(validation_parsed)
    assert "pc16_server_validation_marker" not in rendered_validation
    assert "object at" not in rendered_validation
    validation_evidence = _callback_evidence({}, request=validation_request)
    assert validation_evidence["classification"]["validation_marker"] == "present"
    assert validation_evidence["classification"]["workload"] == "validation"
    unrelated = _callback_evidence({})
    assert unrelated["classification"]["validation_marker"] == "absent"
    assert unrelated["classification"]["workload"] != "validation"
    forged = _callback_evidence(
        {"pc16_server_validation_marker": "present", "thread_source": "subagent"},
    )
    assert forged["classification"]["validation_marker"] == "absent"
    assert forged["classification"]["workload"] == "unknown"


@pytest.mark.asyncio
async def test_responses_api_stamps_ordinary_for_verified_codex_principal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    from fastapi import Response

    from litellm.proxy.response_api_endpoints import endpoints

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.session_affinity import (
        session_owner_body_fingerprint,
    )

    route = _install_responses_route(monkeypatch)
    permissive = UserAPIKeyAuth(
        api_key="permissive-bearer",
        user_id="codex-user",
        end_user_id="codex-end-user",
    )
    cases = (
        ("ordinary", route["principal"], route["headers"], False, "ordinary", "ingress", "absent"),
        (
            "validation",
            route["principal"],
            {**route["headers"], "x-aawm-cache-validation": "1"},
            False,
            "validation",
            "ingress",
            "present",
        ),
        (
            "unverified",
            permissive,
            {"content-type": "application/json", "originator": "codex_cli"},
            True,
            "unknown",
            "absent",
            "absent",
        ),
        (
            "validation-unverified",
            permissive,
            {
                "content-type": "application/json",
                "originator": "codex_cli",
                "x-aawm-cache-validation": "1",
            },
            True,
            "validation",
            "ingress",
            "present",
        ),
    )
    prepared = []
    for name, principal, headers, unverified, workload, source, marker in cases:
        body = _untrusted_ordinary_body()
        if name == "unverified":
            body["pc16_reduced_server_context"] = {
                "workload": "ordinary",
                "validation": True,
            }
        before = session_owner_body_fingerprint(body)
        request = _http_request("/v1/responses", body, headers)
        if unverified:
            request.state.aawm_prompt_cache_auth_unverified = True
        prepared.append(
            {
                "name": name,
                "body": body,
                "request": request,
                "principal": principal,
                "before": before,
                "workload": workload,
                "source": source,
                "marker": marker,
            }
        )

    recorded: list[dict] = []

    class _Processor:
        def __init__(self, data):
            self.data = data

        async def base_process_llm_request(self, **kwargs):
            recorded.append({"data": self.data, "request": kwargs["request"]})
            return {"id": "responses"}

    fake_proxy = types.ModuleType("litellm.proxy.proxy_server")

    def _missing_proxy_attr(name: str):
        del name
        return None

    fake_proxy.__getattr__ = _missing_proxy_attr
    fake_proxy._read_request_body = _read_plain_body(prepared[0]["body"])
    for name in (
        "general_settings",
        "llm_router",
        "native_background_mode",
        "polling_cache_ttl",
        "polling_via_cache_enabled",
        "proxy_config",
        "proxy_logging_obj",
        "redis_usage_cache",
        "select_data_generator",
        "user_api_base",
        "user_max_tokens",
        "user_model",
        "user_request_timeout",
        "user_temperature",
        "version",
        "premium_user",
    ):
        setattr(fake_proxy, name, None)
    previous = sys.modules.get("litellm.proxy.proxy_server")
    sys.modules["litellm.proxy.proxy_server"] = fake_proxy
    monkeypatch.setattr(endpoints, "ProxyBaseLLMRequestProcessing", _Processor)
    try:
        for case in prepared:
            fake_proxy._read_request_body = _read_plain_body(case["body"])
            result = await endpoints.responses_api(
                request=case["request"],
                fastapi_response=Response(),
                user_api_key_dict=case["principal"],
            )
            assert result == {"id": "responses"}
        assert len(recorded) == len(prepared)
        for case, call in zip(prepared, recorded, strict=True):
            await _assert_responses_logging_carrier(case, call)
        assert prepared[0]["body"]["metadata"].get("_pc16_ordinary_token") == "forged"
    finally:
        if previous is None:
            sys.modules.pop("litellm.proxy.proxy_server", None)
        else:
            sys.modules["litellm.proxy.proxy_server"] = previous


async def _assert_responses_logging_carrier(case: dict, call: dict) -> None:
    from unittest.mock import Mock

    from litellm.litellm_core_utils.get_litellm_params import get_litellm_params
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.session_affinity import (
        session_owner_body_fingerprint,
        set_validated_cursor_replay,
        validate_cursor_replay_matches_body,
    )

    assert call["data"] is case["body"]
    enriched = await add_litellm_data_to_request(
        data=case["body"],
        request=case["request"],
        user_api_key_dict=case["principal"],
        proxy_config=Mock(),
        general_settings={},
        version="test",
    )
    params = get_litellm_params(**enriched)
    proxy = params.get("proxy_server_request")
    assert isinstance(proxy, dict)
    logged = _history_classification(
        {"litellm_params": params, "model": enriched.get("model")}
    )
    assert logged["workload"] == case["workload"], case["name"]
    assert logged["workload_source"] == case["source"]
    assert logged["validation_marker"] == case["marker"]
    replay_body = proxy.get("body")
    assert isinstance(replay_body, dict)
    assert session_owner_body_fingerprint(replay_body) == case["before"]
    set_validated_cursor_replay(
        case["request"],
        body=replay_body,
        stage="pc16",
        reason="exact",
    )
    assert validate_cursor_replay_matches_body(case["request"], body=replay_body) is True
    original_model = replay_body["model"]
    replay_body["model"] = "changed-model"
    assert validate_cursor_replay_matches_body(case["request"], body=replay_body) is False
    replay_body["model"] = original_model
    assert validate_cursor_replay_matches_body(case["request"], body=replay_body) is True
    stripped = dict(proxy)
    stripped.pop("pc16_reduced_server_context", None)
    echoed = _history_classification(
        {
            "litellm_params": {
                "metadata": {},
                "proxy_server_request": stripped,
            }
        }
    )
    assert echoed["workload"] == "unknown"
    assert echoed["validation_marker"] == "absent"


@pytest.mark.asyncio
async def test_unverified_permissive_bearer_stays_unknown_at_the_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import Response

    from litellm.proxy._types import UserAPIKeyAuth

    route = _install_responses_route(monkeypatch)
    permissive = UserAPIKeyAuth(
        api_key="permissive-bearer",
        user_id="codex-user",
        end_user_id="codex-end-user",
    )
    unverified = _http_request(
        "/openai_passthrough/v1/responses",
        _untrusted_ordinary_body(),
        {
            "content-type": "application/json",
            "originator": "codex_cli",
            "user-agent": "codex-cli",
        },
    )
    unverified.state.aawm_prompt_cache_auth_unverified = True
    await route["routes"].openai_proxy_route(
        "v1/responses",
        unverified,
        Response(),
        permissive,
    )
    parsed = route["parsed"][-1]
    assert "litellm_metadata" not in parsed
    evidence = _callback_evidence(dict(parsed["metadata"]), request=unverified)
    assert evidence["classification"]["workload"] == "unknown"
    assert evidence["classification"]["workload_source"] == "absent"
    assert evidence["classification"]["workload"] != "ordinary"

    hashed_unverified = _http_request(
        "/openai_passthrough/v1/responses",
        _untrusted_ordinary_body(),
        {
            "content-type": "application/json",
            "originator": "codex_cli",
            "user-agent": "codex-cli",
        },
    )
    hashed_unverified.state.aawm_prompt_cache_auth_unverified = True
    await route["routes"].openai_proxy_route(
        "v1/responses",
        hashed_unverified,
        Response(),
        route["principal"],
    )
    hashed_parsed = route["parsed"][-1]
    assert "litellm_metadata" not in hashed_parsed
    hashed_evidence = _callback_evidence(dict(hashed_parsed["metadata"]), request=hashed_unverified)
    assert hashed_evidence["classification"]["workload"] == "unknown"
    assert hashed_evidence["classification"]["workload_source"] == "absent"

    recognized = _http_request(
        "/openai_passthrough/v1/responses",
        _untrusted_ordinary_body(),
        {"content-type": "application/json", "originator": "not-a-codex-client"},
    )
    await route["routes"].openai_proxy_route(
        "v1/responses",
        recognized,
        Response(),
        route["principal"],
    )
    ordinary = _callback_evidence({}, request=recognized)
    assert ordinary["classification"]["workload"] == "ordinary"
    assert ordinary["classification"]["workload_source"] == "ingress"


@pytest.mark.asyncio
async def test_process_marker_removal_keeps_non_string_keys_at_the_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import Response

    from litellm.integrations.aawm_session_history.pc16_cache_accounting import (
        without_pc16_process_markers,
    )

    nested = {1: "one", 2: "two"}
    untouched = {"keep": nested}
    assert without_pc16_process_markers(untouched) is untouched
    assert untouched["keep"][1] == "one"
    assert untouched["keep"][2] == "two"

    route = _install_responses_route(monkeypatch)
    request = _http_request(
        "/openai_passthrough/v1/responses",
        _untrusted_ordinary_body(),
        {"content-type": "application/json", "originator": "not-a-codex-client"},
    )
    await route["routes"].openai_proxy_route(
        "v1/responses",
        request,
        Response(),
        route["principal"],
    )
    body = route["parsed"][-1]
    body["keep"] = nested
    body[3] = "three"
    marked = {"keep": nested, 3: "three", "_pc16_ordinary_token": object()}
    stripped = without_pc16_process_markers(marked)
    assert stripped is not marked
    assert "_pc16_ordinary_token" not in stripped
    assert stripped["keep"] is nested
    assert stripped["keep"] == {1: "one", 2: "two"}
    assert stripped[3] == "three"
    assert body["keep"] is nested
    evidence = _callback_evidence({}, request=request)
    assert evidence["classification"]["workload"] == "ordinary"
    assert evidence["classification"]["workload_source"] == "ingress"
    assert body["keep"][1] == "one"
    assert body["keep"][2] == "two"
    assert body[3] == "three"


def test_unrelated_callback_kwargs_do_not_inherit_validation() -> None:
    from litellm.integrations.aawm_session_history.pc16_cache_accounting import (
        PC16_REDUCED_SERVER_CONTEXT_KEY,
        stamp_pc16_server_validation_marker,
    )
    from litellm.proxy._types import UserAPIKeyAuth

    body = {"model": "gpt-6-luna"}
    request = _http_request(
        "/openai_passthrough/v1/responses",
        body,
        {"content-type": "application/json", "x-aawm-cache-validation": "1"},
    )
    stamped: dict = {}
    assert stamp_pc16_server_validation_marker(
        stamped,
        request.headers,
        request=request,
    )
    principal = UserAPIKeyAuth(api_key="sk-pc16-server-principal")
    logging_kwargs, _logging_obj = _passthrough_logging_kwargs(request, body, principal)
    held = _history_classification(logging_kwargs)
    assert held["validation_marker"] == "present"
    assert held["workload"] == "validation"

    unrelated = _history_classification(
        {
            "litellm_params": {
                "metadata": {
                    "session_id": "pc16-unrelated",
                    "logical_call_id": "logical-unrelated",
                    PC16_REDUCED_SERVER_CONTEXT_KEY: {"validation": True, "copied": True},
                    "validation_marker": "present",
                    "x-aawm-cache-validation": "1",
                },
                "proxy_server_request": {
                    "headers": {"x-aawm-cache-validation": "1"},
                    "body": {"model": "gpt-6-luna", "x-aawm-cache-validation": "1"},
                },
            }
        }
    )
    assert unrelated["validation_marker"] == "absent"
    assert unrelated["workload"] != "validation"
    detached: dict = {"validation_marker": "present"}
    assert (
        stamp_pc16_server_validation_marker(
            detached,
            {"x-aawm-cache-validation": "1"},
        )
        is False
    )
    detached_history = _history_classification(
        {"litellm_params": {"metadata": detached, "proxy_server_request": {"headers": {}, "body": {}}}}
    )
    assert detached_history["validation_marker"] == "absent"
    assert "pc16_server_validation_marker" not in stamped
    assert "pc16_server_validation_marker" not in detached


async def _capture_pre_stamp_fingerprints(monkeypatch: pytest.MonkeyPatch, route: dict) -> list:
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.session_affinity import (
        session_owner_body_fingerprint,
    )

    current = route["routes"].get_request_body
    seen: list = []

    async def _capture(request):
        body = await current(request)
        seen.append(session_owner_body_fingerprint(body))
        return body

    monkeypatch.setattr(route["routes"], "get_request_body", _capture)
    return seen


@pytest.mark.asyncio
async def test_server_stamp_keeps_exact_body_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi import Response

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.pass_through_endpoints.aawm_alias_routing.session_affinity import (
        session_owner_body_fingerprint,
        set_validated_cursor_replay,
        validate_cursor_replay_matches_body,
    )

    route = _install_responses_route(monkeypatch)
    before = await _capture_pre_stamp_fingerprints(monkeypatch, route)

    async def _one(*, principal, headers, unverified: bool, workload: str) -> None:
        request = _http_request(
            "/openai_passthrough/v1/responses",
            _untrusted_ordinary_body(),
            headers,
        )
        if unverified:
            request.state.aawm_prompt_cache_auth_unverified = True
        await route["routes"].openai_proxy_route(
            "v1/responses",
            request,
            Response(),
            principal,
        )
        parsed = route["parsed"][-1]
        assert before[-1] is not None
        assert session_owner_body_fingerprint(parsed) == before[-1]
        rendered = json.dumps(parsed)
        assert "pc16_server_validation_marker" not in rendered
        assert "object at" not in rendered
        set_validated_cursor_replay(request, body=parsed, stage="pc16", reason="exact")
        assert validate_cursor_replay_matches_body(request, body=parsed) is True
        original = parsed["model"]
        parsed["model"] = "changed-model"
        assert validate_cursor_replay_matches_body(request, body=parsed) is False
        parsed["model"] = original
        assert validate_cursor_replay_matches_body(request, body=parsed) is True
        evidence = _callback_evidence({}, request=request)
        assert evidence["classification"]["workload"] == workload

    await _one(
        principal=route["principal"],
        headers=route["headers"],
        unverified=False,
        workload="ordinary",
    )
    await _one(
        principal=route["principal"],
        headers={**route["headers"], "x-aawm-cache-validation": "1"},
        unverified=False,
        workload="validation",
    )
    await _one(
        principal=UserAPIKeyAuth(
            api_key="permissive-bearer",
            user_id="codex-user",
            end_user_id="codex-end-user",
        ),
        headers={**route["headers"], "x-aawm-cache-validation": "1"},
        unverified=True,
        workload="validation",
    )


async def _async_none(*_args, **_kwargs):
    return None


def _json_value(value) -> bool:
    try:
        json.dumps(value)
    except TypeError:
        return False
    return True


def _read_plain_body(body):
    async def _read(request=None):
        del request
        return body

    return _read


async def _read_plain(request):
    del request
    return _untrusted_ordinary_body()


def test_compaction_boundary_blocks_the_first_post_compaction_request():
    original_metadata, original = _attach(
        "before-compaction",
        body=_body([_message("m0"), _message("m1")]),
    )
    _accept(original_metadata)
    compaction_metadata, compaction = _attach(
        "compaction",
        compaction=True,
        body=_body([_message("summary")]),
    )
    assert compaction["comparison"]["reason"] == "compaction_boundary"
    assert compaction["classification"]["phase"] == "compaction"
    _accept(compaction_metadata)

    _post_metadata, post = _attach(
        "post-compaction",
        body=_body([_message("m0"), _message("m1"), _message("m2")]),
    )
    assert post["comparison"]["reason"] == "compaction_boundary"
    assert post["comparison"]["append_only"] is None
    assert post["comparison"]["predecessor_attempt_id"] is None
    assert post["comparison"]["predecessor_attempt_id"] != original["attempt_id"]
    assert post["classification"]["phase"] == "post_compaction"


def test_diagnostic_failure_does_not_raise(monkeypatch: pytest.MonkeyPatch):
    def _boom(*, current, predecessor=None, **_kwargs):
        raise RuntimeError("comparison failed")

    def _classify(*, headers=None, **_kwargs):
        raise RuntimeError("classification failed")

    monkeypatch.setattr(
        "litellm.integrations.aawm_session_history.pc16_cache_comparison.build_pc16_comparison",
        _boom,
    )
    monkeypatch.setattr(
        "litellm.integrations.aawm_session_history.pc16_cache_classification.build_pc16_classification",
        _classify,
    )
    _metadata, evidence = _attach(
        "diagnostic",
        body=_body([_message("m0")]),
    )
    assert evidence is not None
    assert evidence["comparison"]["reason"] == "diagnostic_failure"
    assert evidence["classification"]["workload"] == "unknown"
    assert "bounded_attempt" not in evidence


def test_identical_ingress_and_outbound_are_not_a_false_change():
    messages = [_message("m0"), _message("m1")]
    first_metadata, _first = _attach(
        "same-body-1",
        messages=messages,
        body=_body(messages),
    )
    _accept(first_metadata, start_time=10, end_time=20)
    matched_metadata, matched = _attach(
        "same-body-2",
        messages=messages,
        body=_body(messages),
        start_time=30,
        end_time=40,
    )
    assert matched["comparison"]["availability"] == "available"
    assert matched["comparison"]["ingress_outbound"]["relation"] == "identical"
    assert matched["comparison"]["ingress_outbound"]["first_changed_position"] is None
    assert matched["comparison"]["fields"]["tools"] == "equal"
    assert matched["comparison"]["fields"]["cache_key"] == "equal"
    assert matched["bounded_attempt"]["cache_key_digest"]
    assert matched["classification"]["first_followup"] is True
    rendered = json.dumps(matched)
    assert "pc16-cache-key" not in rendered
    assert _RAW not in rendered
    _accept(matched_metadata, start_time=30, end_time=40)

    changed_messages = [_message("m0"), _message("mutated")]
    _changed_metadata, changed = _attach(
        "same-body-3",
        messages=changed_messages,
        body=_body(messages),
        start_time=50,
        end_time=60,
    )
    assert changed["comparison"]["ingress_outbound"]["relation"] == "changed"
    assert changed["classification"]["first_followup"] is False


def test_fingerprint_over_the_bound_is_unavailable_on_the_wire():
    messages = [_message(f"bound-message-{index}-secret") for index in range(41)]
    _metadata, evidence = _attach(
        "over-bound",
        messages=messages,
        body=_body(messages),
    )
    assert evidence["comparison"]["availability"] == "unavailable"
    assert evidence["comparison"]["reason"] == "comparison_exceeded_bound"
    assert evidence["comparison"]["append_only"] is None
    rendered = json.dumps(evidence)
    assert "bound-message-40-secret" not in rendered
    assert "pc16-cache-key" not in rendered


def test_session_relation_follows_durable_evidence_not_comparison_reason():
    first_metadata, first = _attach(
        "relation-first",
        session="relation-session",
        body=_body([_message("m0")]),
        start_time=90,
        end_time=100,
    )
    assert first["comparison"]["reason"] == "missing_baseline"
    assert first["classification"]["session_relation"] == "unknown"
    assert first["classification"]["session_relation"] != "new_session"
    assert first["classification"]["phase"] is None
    _accept(first_metadata, start_time=90, end_time=100)

    second_metadata, second = _attach(
        "relation-second",
        session="relation-session",
        body=_body([_message("m0"), _message("m1")]),
        start_time=110,
        end_time=120,
    )
    assert second["classification"]["session_relation"] == "same_session"
    assert second["classification"]["phase"] == "warm"
    assert second["classification"]["first_followup"] is True
    assert second_metadata["pc16_cache_evidence_v1"]["classification"]["first_followup"] is True
    _accept(second_metadata, start_time=110, end_time=120)

    _third_metadata, third = _attach(
        "relation-third",
        session="relation-session",
        body=_body([_message("m0"), _message("m1"), _message("m2")]),
        start_time=130,
        end_time=140,
    )
    assert third["classification"]["session_relation"] == "same_session"
    assert third["classification"]["phase"] == "warm"
    assert third["classification"]["first_followup"] is False

    boundary_metadata, _boundary = _attach(
        "relation-boundary",
        session="gap-session",
        body=_body([_message("gap")]),
        start_time=1_090,
        end_time=1_100,
    )
    _accept(boundary_metadata, start_time=1_090, end_time=1_100)
    _exact_metadata, exact = _attach(
        "relation-exact-600",
        session="gap-session",
        body=_body([_message("gap"), _message("still")]),
        start_time=1_690,
        end_time=1_700,
    )
    assert exact["classification"]["session_relation"] == "same_session"
    assert exact["classification"]["ten_minute_convention_seconds"] == 600
    _idle_metadata, idle = _attach(
        "relation-idle",
        session="gap-session",
        body=_body([_message("gap"), _message("later")]),
        start_time=1_701,
        end_time=1_711,
    )
    assert idle["classification"]["session_relation"] == "idle_gap"
    assert idle["classification"]["phase"] == "cold"
    assert idle["classification"]["ten_minute_convention_seconds"] == 600

    original_metadata, original = _attach(
        "scope-original",
        session="scope-session",
        provider="openai",
        model="gpt-6-luna",
        body=_body([_message("scope")]),
        start_time=10,
        end_time=20,
    )
    _accept(original_metadata, start_time=10, end_time=20)
    switched_metadata, switched = _attach(
        "scope-switched",
        session="scope-session",
        provider="anthropic",
        model="claude-sonnet",
        body=_body([_message("scope"), _message("other-provider")]),
        start_time=30,
        end_time=40,
    )
    assert switched["comparison"]["reason"] == "scope_mismatch"
    assert switched["classification"]["session_relation"] == "scope_change"
    assert switched["comparison"]["predecessor_attempt_id"] is None
    assert switched["classification"]["phase"] == "cold"
    _accept(switched_metadata, start_time=30, end_time=40)
    _returned_metadata, returned = _attach(
        "scope-returned",
        session="scope-session",
        provider="openai",
        model="gpt-6-luna",
        body=_body([_message("scope"), _message("back")]),
        start_time=50,
        end_time=60,
    )
    assert returned["classification"]["session_relation"] == "scope_change"
    assert returned["comparison"]["predecessor_attempt_id"] is None
    assert returned["comparison"]["predecessor_attempt_id"] != original["attempt_id"]

    _missing_session_metadata, missing_session = _attach(
        "relation-no-session",
        session="",
        body=_body([_message("m0")]),
        start_time=10,
        end_time=20,
    )
    assert missing_session["classification"]["session_relation"] == "unknown"
    assert missing_session["classification"]["session_relation"] != "scope_change"
    _missing_principal_metadata, missing_principal = _attach(
        "relation-no-principal",
        principal=None,
        body=_body([_message("m0")]),
        start_time=10,
        end_time=20,
    )
    assert missing_principal["classification"]["session_relation"] == "unknown"
    assert missing_principal["classification"]["session_relation"] != "same_session"


def _alias_logging_kwargs(proxy_server_request: dict, metadata: dict) -> dict:
    from litellm.integrations.aawm_session_history.pc16_cache_accounting import (
        PC16_REDUCED_SERVER_CONTEXT_KEY,
    )

    forged = dict(metadata)
    forged["validation_marker"] = "present"
    forged["x-aawm-cache-validation"] = "1"
    forged[PC16_REDUCED_SERVER_CONTEXT_KEY] = {"validation": "true"}
    return {
        "litellm_params": {
            "metadata": forged,
            "proxy_server_request": proxy_server_request,
        }
    }


def _assert_alias_history_validation(logging_kwargs: dict, body_text: str) -> None:
    assert "pc16_server_validation_marker" not in body_text
    assert "object at" not in body_text
    assert "pc16_reduced_server_context" not in body_text
    classification = _history_classification(logging_kwargs)
    assert classification["validation_marker"] == "present"
    assert classification["workload"] == "validation"


def _assert_forged_metadata_stays_absent(metadata: dict) -> None:
    forged = dict(metadata)
    forged["validation_marker"] = "present"
    forged["x-aawm-cache-validation"] = "1"
    classification = _history_classification(
        {
            "litellm_params": {
                "metadata": forged,
                "proxy_server_request": {
                    "headers": {"x-aawm-cache-validation": "1"},
                    "body": {"validation_marker": "present"},
                },
            }
        }
    )
    assert classification["validation_marker"] == "absent"
    assert classification["workload"] != "validation"


def test_alias_paths_keep_the_server_validation_marker(monkeypatch: pytest.MonkeyPatch):
    from litellm.integrations.aawm_session_history.pc16_cache_accounting import (
        PC16_SERVER_VALIDATION_MARKER,
    )
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
        codex_candidate_calls,
    )

    monkeypatch.setattr(
        codex_candidate_calls,
        "_get_proxy_shared_aiohttp_session",
        lambda: None,
        raising=False,
    )
    request = _http_request(
        "/openai_passthrough/v1/responses",
        {"model": "command-a"},
        {"X-AAWM-Cache-Validation": "1", "Authorization": "Bearer secret"},
    )
    cohere_body = {"model": "command-a", "x-aawm-cache-validation": "1"}
    cohere_metadata: dict = {
        "validation_marker": "present",
        "x-aawm-cache-validation": "1",
    }
    cohere_proxy = codex_candidate_calls._cohere_proxy_server_request(
        request=request,
        prepared_request_body=cohere_body,
        litellm_metadata=cohere_metadata,
    )
    assert cohere_proxy["headers"] == {}
    assert PC16_SERVER_VALIDATION_MARKER not in cohere_metadata
    assert "validation_marker" not in cohere_metadata
    assert "x-aawm-cache-validation" not in cohere_metadata
    _assert_alias_history_validation(
        _alias_logging_kwargs(cohere_proxy, cohere_metadata),
        json.dumps(cohere_body),
    )
    _assert_forged_metadata_stays_absent(cohere_metadata)

    opencode_body = {"model": "opencode/zen", "validation_marker": "present"}
    opencode_metadata: dict = {"validation_marker": "caller"}
    opencode_kwargs = codex_candidate_calls._build_opencode_zen_completion_call_kwargs(
        completion_kwargs={"model": "opencode/zen"},
        api_key="sk-test",
        target_base_url="https://opencode.example",
        litellm_metadata=opencode_metadata,
        request=request,
        use_alias_candidate_probe=False,
        request_body=opencode_body,
    )
    opencode_kwargs["proxy_server_request"]["headers"] = {}
    assert opencode_kwargs["proxy_server_request"]["headers"] == {}
    assert PC16_SERVER_VALIDATION_MARKER not in opencode_metadata
    assert "validation_marker" not in opencode_metadata
    _assert_alias_history_validation(
        _alias_logging_kwargs(opencode_kwargs["proxy_server_request"], opencode_metadata),
        json.dumps(opencode_body),
    )
    _assert_forged_metadata_stays_absent(opencode_metadata)

    grok_body = {
        "model": "grok-3",
        "litellm_metadata": {"validation_marker": "present"},
        "x-aawm-cache-validation": "1",
    }
    grok_request = _http_request(
        "/openai_passthrough/v1/responses",
        grok_body,
        {"x-aawm-cache-validation": "1"},
    )
    codex_candidate_calls.stamp_grok_native_pc16_validation(grok_request, grok_body)
    grok_kwargs, _grok_logging = _passthrough_logging_kwargs(
        grok_request,
        grok_body,
        UserAPIKeyAuth(api_key="sk-pc16-server-principal"),
    )
    grok_kwargs["litellm_params"]["proxy_server_request"]["headers"] = {}
    grok_kwargs["litellm_params"]["metadata"]["validation_marker"] = "present"
    grok_kwargs["litellm_params"]["metadata"]["x-aawm-cache-validation"] = "1"
    assert grok_kwargs["litellm_params"]["proxy_server_request"]["headers"] == {}
    assert PC16_SERVER_VALIDATION_MARKER not in grok_body["litellm_metadata"]
    assert "validation_marker" not in grok_body["litellm_metadata"]
    assert "x-aawm-cache-validation" not in grok_body["litellm_metadata"]
    _assert_alias_history_validation(grok_kwargs, json.dumps(grok_body))
    _assert_forged_metadata_stays_absent(grok_body["litellm_metadata"])

    _caller_memory_metadata, caller_memory = _attach(
        "caller-agent-memory",
        workload="agent_memory",
        body=_body([_message("m0")]),
    )
    assert caller_memory["classification"]["workload"] == "unknown"
    assert caller_memory["classification"]["workload_source"] == "absent"

    _memory_metadata, memory = _attach(
        "agent-memory",
        memory_token=True,
        body=_body([_message("m0")]),
    )
    assert memory["classification"]["workload"] == "memory"
    assert memory["classification"]["workload_source"] == "ingress"


def test_responses_ingress_reduced_evidence_reaches_history() -> None:
    from litellm.integrations.aawm_session_history.pc16_cache_accounting import (
        PC16_REDUCED_SERVER_CONTEXT_KEY,
        note_pc16_codex_responses_ingress,
    )
    from litellm.proxy._types import UserAPIKeyAuth

    principal = UserAPIKeyAuth(api_key="sk-pc16-server-principal")

    def _recorded(headers: dict[str, str]) -> tuple[dict, dict]:
        body = {"model": "gpt-6-luna"}
        request = _http_request("/openai_passthrough/v1/responses", body, headers)
        assert note_pc16_codex_responses_ingress(
            body,
            request=request,
            user_api_key_dict=principal,
        )
        kwargs, _logging_obj = _passthrough_logging_kwargs(request, body, principal)
        kwargs["litellm_params"]["proxy_server_request"]["headers"] = {}
        rendered = json.dumps(body)
        assert "pc16_server_validation_marker" not in rendered
        assert "object at" not in rendered
        assert "pc16_reduced_server_context" not in rendered
        return kwargs["litellm_params"][PC16_REDUCED_SERVER_CONTEXT_KEY], _history_classification(kwargs)

    ordinary_reduced, ordinary = _recorded(
        {"content-type": "application/json", "originator": "codex_cli"},
    )
    assert ordinary_reduced == {"workload": "ordinary"}
    assert ordinary["workload"] == "ordinary"
    assert ordinary["validation_marker"] == "absent"
    assert ordinary["workload_source"] == "ingress"

    validation_reduced, validation = _recorded(
        {"content-type": "application/json", "x-aawm-cache-validation": "1"},
    )
    assert validation_reduced["workload"] == "ordinary"
    assert validation_reduced["validation"] is True
    assert validation["validation_marker"] == "present"
    assert validation["workload"] == "validation"


@pytest.mark.asyncio
async def test_streaming_success_and_failure_carry_reduced_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.integrations.aawm_agent_identity import AawmAgentIdentity
    from litellm.integrations.aawm_session_history.pc16_cache_accounting import (
        note_pc16_codex_responses_ingress,
    )
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.pass_through_endpoints.streaming_handler import (
        PassThroughStreamingHandler,
    )

    queued: list = []
    monkeypatch.setattr(
        "litellm.integrations.aawm_agent_identity._enqueue_session_history_record",
        queued.append,
    )
    principal = UserAPIKeyAuth(api_key="sk-pc16-server-principal")
    body = {"model": "gpt-6-luna"}
    request = _http_request(
        "/openai_passthrough/v1/responses",
        body,
        {"content-type": "application/json", "x-aawm-cache-validation": "1"},
    )
    assert note_pc16_codex_responses_ingress(
        body,
        request=request,
        user_api_key_dict=principal,
    )
    assert request.state._pc16_server_validation is True
    kwargs, logging_obj = _passthrough_logging_kwargs(request, body, principal)
    kwargs["litellm_params"]["metadata"]["session_id"] = "pc16-stream"
    kwargs["model"] = "gpt-6-luna"
    kwargs["custom_llm_provider"] = "openai"
    kwargs["standard_logging_object"] = {"metadata": {}, "request_tags": []}
    logging_obj.model_call_details["litellm_params"] = {}
    PassThroughStreamingHandler._sync_logging_obj_model_call_details_from_kwargs(
        logging_obj,
        kwargs,
    )
    details = logging_obj.model_call_details
    identity = AawmAgentIdentity()
    await identity.async_log_success_event(
        details,
        _history_result(),
        "2026-12-16T00:00:00Z",
        "2026-12-16T00:00:01Z",
    )
    failure_details = dict(details)
    failure_params = dict(details["litellm_params"])
    failure_params["metadata"] = dict(details["litellm_params"]["metadata"])
    failure_details["litellm_params"] = failure_params
    await identity.async_log_failure_event(
        failure_details,
        None,
        "2026-12-16T00:00:00Z",
        "2026-12-16T00:00:01Z",
    )
    assert len(queued) == 2
    for record in queued:
        classification = record["metadata"]["pc16_cache_evidence_v1"]["classification"]
        assert classification["validation_marker"] == "present"
        assert classification["workload"] == "validation"


def test_caller_supplied_evidence_is_discarded_even_when_attach_raises(
    monkeypatch: pytest.MonkeyPatch,
):
    metadata, kwargs = _kwargs("caller-evidence", body=_body([_message("m0")]))
    metadata["pc16_cache_evidence_v1"] = {
        "comparison": {"append_only": True, "reason": "forged-caller"},
        "classification": {"workload": "subagent"},
        "marker": "CALLER-SECRET-EVIDENCE",
    }
    metadata["pc16_comparison"] = {"append_only": True, "marker": "CALLER-COMPARISON"}
    metadata["pc16_classification"] = {"workload": "synthetic", "marker": "CALLER-CLASSIFICATION"}
    evidence = attach_pc16_generation_evidence(
        metadata=metadata,
        kwargs=kwargs,
        resolved_provider="openai",
        wire_model="gpt-6-luna",
        environment="alpha",
    )
    rendered = json.dumps(metadata)
    assert "CALLER-SECRET-EVIDENCE" not in rendered
    assert "CALLER-COMPARISON" not in rendered
    assert "CALLER-CLASSIFICATION" not in rendered
    assert "forged-caller" not in rendered
    assert evidence is metadata["pc16_cache_evidence_v1"]
    assert evidence["comparison"]["append_only"] is None
    assert evidence["classification"]["workload"] != "subagent"

    def _boom(**_kwargs):
        raise RuntimeError("later step failed")

    monkeypatch.setattr(
        "litellm.integrations.aawm_session_history.pc16_cache_accounting.build_pc16_attempt_evidence",
        _boom,
    )
    failed_metadata, failed_kwargs = _kwargs("caller-evidence-raise", body=_body([_message("m0")]))
    failed_metadata["pc16_cache_evidence_v1"] = {"marker": "CALLER-SECRET-EVIDENCE"}
    failed_metadata["pc16_classification"] = {"workload": "synthetic", "marker": "CALLER-CLASSIFICATION"}
    failed = attach_pc16_generation_evidence(
        metadata=failed_metadata,
        kwargs=failed_kwargs,
        resolved_provider="openai",
        wire_model="gpt-6-luna",
        environment="alpha",
    )
    failed_rendered = json.dumps(failed_metadata)
    assert "CALLER-SECRET-EVIDENCE" not in failed_rendered
    assert "CALLER-CLASSIFICATION" not in failed_rendered
    assert failed["comparison"]["reason"] == "diagnostic_failure"
    assert failed["classification"]["workload"] == "unknown"
    assert failed_metadata["pc16_cache_evidence_v1"] is failed


def test_out_of_order_flush_does_not_replace_a_newer_predecessor(
    monkeypatch: pytest.MonkeyPatch,
):
    newer_metadata, newer = _attach(
        "newer-dispatch",
        messages=[_message("m0")],
        body=_body([_message("m0"), _message("newer")]),
        start_time=50,
        end_time=60,
    )
    older_metadata, older = _attach(
        "older-dispatch",
        messages=[_message("m0")],
        body=_body([_message("m0"), _message("older")]),
        start_time=10,
        end_time=80,
    )
    _flush_ok(
        monkeypatch,
        [{"metadata": newer_metadata, "start_time": 50, "end_time": 60}],
    )
    _flush_ok(
        monkeypatch,
        [{"metadata": older_metadata, "start_time": 10, "end_time": 80}],
    )
    _follow_metadata, follow = _attach(
        "after-out-of-order",
        body=_body([_message("m0"), _message("newer"), _message("tail")]),
        start_time=90,
        end_time=100,
    )
    assert follow["comparison"]["predecessor_attempt_id"] == newer["attempt_id"]
    assert follow["comparison"]["predecessor_attempt_id"] != older["attempt_id"]
    assert follow["comparison"]["append_only"] is True


def _handler_logging(envelope):
    additional = {"complete_input_dict": dict(envelope), "outbound_watermark": {"upstream_sent": True}}
    return SimpleNamespace(model_call_details={"additional_args": additional}), additional


async def _post_through_handler(body, logging):
    import httpx
    from starlette.requests import Request

    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        HttpPassThroughEndpointHelpers,
    )

    observed = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        observed["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(200, json={"id": "upstream"})

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "https",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 9),
        "server": ("example.test", 443),
    }
    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        response = await HttpPassThroughEndpointHelpers.non_streaming_http_request_handler(
            request=Request(scope),
            async_client=client,
            url=httpx.URL("https://example.test/v1/chat/completions"),
            headers={"content-type": "application/json"},
            _parsed_body=body,
            prefer_stream_for_unknown_content=True,
            logging_obj=logging,
        )
        await response.aclose()
    return observed


@pytest.mark.asyncio
async def test_passthrough_handler_stamps_a_receipt_and_keeps_the_envelope():
    """The production non-streaming send stamps the receipt. A helper call is not this proof."""

    from litellm.integrations.aawm_session_history.pc16_cache_accounting import (
        _PC16_PROVIDER_SEND,
        _PC16_SEND_TOKEN,
    )

    envelope = {"model": "gpt-6-luna", "messages": [{"role": "user", "content": "envelope-not-sent"}]}
    first_body = _body([_message("m0")])
    later_body = _body([_message("m0"), _message("m1")])
    first_logging, first_additional = _handler_logging(envelope)
    later_logging, later_additional = _handler_logging(envelope)
    first_observed = await _post_through_handler(first_body, first_logging)
    later_observed = await _post_through_handler(later_body, later_logging)

    assert first_observed["body"]["messages"] == first_body["messages"]
    assert later_observed["body"]["messages"] == later_body["messages"]
    assert first_additional["complete_input_dict"] == envelope
    assert later_additional["complete_input_dict"] == envelope
    receipt = first_additional[_PC16_PROVIDER_SEND]
    assert receipt["_token"] is _PC16_SEND_TOKEN
    assert receipt["upstream_sent"] is True
    rendered_receipt = json.dumps({key: value for key, value in receipt.items() if key != "_token"})
    assert _RAW not in rendered_receipt
    assert "envelope-not-sent" not in rendered_receipt
    assert "m0" not in rendered_receipt

    forged_metadata, forged_kwargs = _kwargs("handler-forged", body=None)
    forged_kwargs["additional_args"][_PC16_PROVIDER_SEND] = {
        "upstream_sent": True,
        "message_fingerprint": receipt["message_fingerprint"],
        "_token": object(),
    }
    forged_kwargs["additional_args"]["outbound_watermark"] = {"upstream_sent": True}
    forged = attach_pc16_generation_evidence(
        metadata=forged_metadata,
        kwargs=forged_kwargs,
        resolved_provider="openai",
        wire_model="gpt-6-luna",
        environment="alpha",
    )
    assert forged["comparison"]["reason"] == "final_wire_unavailable"

    def _evidence(attempt_id, logging, additional, start, end):
        metadata, kwargs = _kwargs(attempt_id, body=None, start_time=start, end_time=end)
        kwargs["litellm_logging_obj"] = logging
        kwargs["additional_args"] = additional
        return metadata, attach_pc16_generation_evidence(
            metadata=metadata,
            kwargs=kwargs,
            resolved_provider="openai",
            wire_model="gpt-6-luna",
            environment="alpha",
        )

    first_metadata, first = _evidence("handler-first", first_logging, first_additional, 10, 20)
    assert first["comparison"]["reason"] != "final_wire_unavailable"
    assert first["bounded_attempt"]["final_wire"] is True
    _accept(first_metadata, start_time=10, end_time=20)
    _later_metadata, later = _evidence("handler-later", later_logging, later_additional, 30, 40)
    assert later["comparison"]["predecessor_attempt_id"] == first["attempt_id"]
    assert later["comparison"]["append_only"] is True
    assert later["classification"]["phase"] == "warm"
    assert later["classification"]["first_followup"] is True


def test_scope_switch_is_not_bridged(monkeypatch: pytest.MonkeyPatch):
    original_metadata, original = _attach(
        "route-a",
        model="gpt-6-luna",
        body=_body([_message("m0"), _message("m1")]),
        start_time=10,
        end_time=20,
    )
    switched_metadata, _switched = _attach(
        "route-b",
        model="gpt-6-terra",
        body=_body([_message("other")]),
        start_time=30,
        end_time=40,
    )
    _flush_ok(
        monkeypatch,
        [{"metadata": original_metadata, "start_time": 10, "end_time": 20}],
    )
    _flush_ok(
        monkeypatch,
        [{"metadata": switched_metadata, "start_time": 30, "end_time": 40}],
    )
    _returned_metadata, returned = _attach(
        "route-a-again",
        model="gpt-6-luna",
        body=_body([_message("m0"), _message("m1"), _message("m2")]),
        start_time=50,
        end_time=60,
    )
    assert returned["comparison"]["availability"] == "unavailable"
    assert returned["comparison"]["reason"] == "scope_mismatch"
    assert returned["comparison"]["append_only"] is None
    assert returned["comparison"]["predecessor_attempt_id"] is None
    assert returned["comparison"]["predecessor_attempt_id"] != original["attempt_id"]


_REGISTRY_MARKERS = frozenset(
    {
        "_pc16_overlap",
        "_pc16_first_followup",
        "_pc16_session_relation",
        "_pc16_session_gap",
        "_pc16_seq",
        "_pc16_sort_stamp",
        "_pc16_chain_truncated",
    }
)


def _evidence_marker_paths(value):
    found = []
    if isinstance(value, dict):
        for key, item in value.items():
            if key in _REGISTRY_MARKERS:
                found.append(key)
            found.extend(_evidence_marker_paths(item))
    elif isinstance(value, list):
        for item in value:
            found.extend(_evidence_marker_paths(item))
    return found


def _prefix_body(length):
    texts = ["m0" if index == 0 else f"m{index}" for index in range(length)]
    return _body([_message(text) for text in texts])


def test_stored_attempt_drops_registry_markers(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.integrations.aawm_session_history import pc16_cache_comparison

    chain_bound = pc16_cache_comparison._PREDECESSOR_CHAIN_BOUND
    total = chain_bound + 2
    session = "pc16-marker-session"
    for index in range(total):
        start = 1_000 + (index * 10)
        metadata, _evidence = _attach(
            f"seed-{index}",
            session=session,
            body=_prefix_body(index + 1),
            start_time=start,
            end_time=start + 5,
        )
        _accept(metadata, start_time=start, end_time=start + 5)

    assert len(pc16_cache_comparison._PREDECESSOR_REGISTRY) == 1
    chain = next(iter(pc16_cache_comparison._PREDECESSOR_REGISTRY.values()))
    assert len(chain) == chain_bound
    assert all(item.get("_pc16_chain_truncated") is True for item in chain)
    oldest_index = total - chain_bound
    assert any(item.get("attempt_id") == f"seed-{oldest_index}" for item in chain)

    real_bound = pc16_cache_comparison.bound_pc16_request

    def _marked_bound(parts):
        bounded = real_bound(parts)
        bounded["_pc16_chain_truncated"] = True
        bounded["_pc16_sort_stamp"] = 42.0
        bounded["_pc16_seq"] = 9
        return bounded

    monkeypatch.setattr(pc16_cache_comparison, "bound_pc16_request", _marked_bound)
    oldest_start = 1_000 + (oldest_index * 10)
    _oldest_metadata, oldest = _attach(
        "select-oldest",
        session=session,
        body=_prefix_body(oldest_index + 2),
        start_time=oldest_start + 6,
        end_time=oldest_start + 7,
    )
    assert oldest["comparison"]["predecessor_attempt_id"] == f"seed-{oldest_index}"
    assert oldest["comparison"]["append_only"] is True
    assert oldest["classification"]["phase"] == "warm"
    assert oldest["classification"]["first_followup"] is None
    assert _evidence_marker_paths(oldest) == []
    assert all(item.get("_pc16_chain_truncated") is True for item in chain)

    newest_start = 1_000 + ((total - 1) * 10)
    _latest_metadata, latest = _attach(
        "select-newest",
        session=session,
        body=_prefix_body(total + 1),
        start_time=newest_start + 6,
        end_time=newest_start + 7,
    )
    assert latest["comparison"]["predecessor_attempt_id"] == f"seed-{total - 1}"
    assert latest["comparison"]["append_only"] is True
    assert latest["classification"]["phase"] == "warm"
    assert latest["classification"]["first_followup"] is False
    assert _evidence_marker_paths(latest) == []


def test_unstamped_compaction_stamp_stays_in_registry_not_evidence() -> None:
    from litellm.integrations.aawm_session_history import pc16_cache_comparison

    session = "pc16-stamp-session"
    first_metadata, first = _attach(
        "stamped-1",
        session=session,
        body=_prefix_body(1),
        start_time=10,
        end_time=11,
    )
    _accept(first_metadata, start_time=10, end_time=11)
    second_metadata, _second = _attach(
        "stamped-2",
        session=session,
        body=_prefix_body(2),
        start_time=20,
        end_time=21,
    )
    _accept(second_metadata, start_time=20, end_time=21)
    compact_metadata, compact = _attach(
        "compact-unstamped",
        session=session,
        compaction=True,
        body=_body([_message("summary")]),
    )
    assert compact["bounded_attempt"]["started_at"] is None
    assert compact["bounded_attempt"]["completed_at"] is None
    assert _evidence_marker_paths(compact) == []
    record_pc16_durable_acceptance([{"metadata": compact_metadata}])

    assert len(pc16_cache_comparison._PREDECESSOR_REGISTRY) == 1
    chain = next(iter(pc16_cache_comparison._PREDECESSOR_REGISTRY.values()))
    stored = next(item for item in chain if item.get("attempt_id") == "compact-unstamped")
    assert stored.get("_pc16_sort_stamp") == 20.0
    assert first["attempt_id"] == "stamped-1"

    _blocked_metadata, blocked = _attach(
        "at-frontier",
        session=session,
        body=_prefix_body(3),
        start_time=30,
        end_time=31,
    )
    assert blocked["comparison"]["reason"] == "compaction_boundary"
    assert blocked["comparison"]["predecessor_attempt_id"] is None
    assert _evidence_marker_paths(blocked) == []

    later_metadata, later = _attach(
        "after-stamped",
        session=session,
        body=_prefix_body(3),
        start_time=30,
        end_time=31,
    )
    _accept(later_metadata, start_time=30, end_time=31)
    _follow_metadata, follow = _attach(
        "after-later",
        session=session,
        body=_prefix_body(4),
        start_time=40,
        end_time=41,
    )
    assert follow["comparison"]["reason"] is None
    assert follow["comparison"]["predecessor_attempt_id"] == later["attempt_id"]
    assert follow["comparison"]["append_only"] is True
    assert follow["classification"]["phase"] == "warm"
    assert follow["classification"]["first_followup"] is True
    assert _evidence_marker_paths(follow) == []
    assert stored.get("_pc16_sort_stamp") == 20.0
