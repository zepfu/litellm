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
        metadata["attempted_retries"] = retries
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
    _marked_metadata, marked = _attach(
        "validation",
        headers={"X-AAWM-Cache-Validation": "1"},
        body=_body([_message("m0")]),
        workload="ordinary",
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
        "server-auto-review",
        alias="codex-auto-review",
        body=_body([_message("m0")]),
    )
    assert review["classification"]["workload"] == "auto_review"
    assert review["classification"]["workload_source"] == "ingress"

    _child_metadata, child = _attach(
        "server-subagent",
        thread_source="subagent",
        body=_body([_message("m0")]),
    )
    assert child["classification"]["workload"] == "subagent"
    assert child["classification"]["workload_source"] == "ingress"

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
    assert first["classification"]["phase"] == "cold"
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


def test_alias_paths_keep_the_server_validation_marker(monkeypatch: pytest.MonkeyPatch):
    from litellm.integrations.aawm_session_history.pc16_cache_accounting import (
        PC16_SERVER_VALIDATION_MARKER,
    )
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import (
        codex_candidate_calls,
    )

    monkeypatch.setattr(
        codex_candidate_calls,
        "_get_proxy_shared_aiohttp_session",
        lambda: None,
        raising=False,
    )
    request = SimpleNamespace(
        headers={"X-AAWM-Cache-Validation": "1", "Authorization": "Bearer secret"},
    )
    cohere_metadata: dict = {
        "validation_marker": "present",
        "x-aawm-cache-validation": "1",
    }
    cohere_proxy = codex_candidate_calls._cohere_proxy_server_request(
        request=request,
        prepared_request_body={"model": "command-a", "x-aawm-cache-validation": "1"},
        litellm_metadata=cohere_metadata,
    )
    assert cohere_proxy["headers"] == {}
    assert cohere_metadata[PC16_SERVER_VALIDATION_MARKER] == "present"
    assert "validation_marker" not in cohere_metadata
    assert "x-aawm-cache-validation" not in cohere_metadata

    opencode_metadata: dict = {"validation_marker": "caller"}
    opencode_kwargs = codex_candidate_calls._build_opencode_zen_completion_call_kwargs(
        completion_kwargs={"model": "opencode/zen"},
        api_key="sk-test",
        target_base_url="https://opencode.example",
        litellm_metadata=opencode_metadata,
        request=request,
        use_alias_candidate_probe=False,
        request_body={"model": "opencode/zen", "validation_marker": "present"},
    )
    opencode_kwargs["proxy_server_request"]["headers"] = {}
    assert opencode_metadata[PC16_SERVER_VALIDATION_MARKER] == "present"
    assert "validation_marker" not in opencode_metadata

    grok_body = {
        "model": "grok-3",
        "litellm_metadata": {"validation_marker": "present"},
        "x-aawm-cache-validation": "1",
    }
    codex_candidate_calls.stamp_grok_native_pc16_validation(
        SimpleNamespace(headers={"x-aawm-cache-validation": 1}),
        grok_body,
    )
    extra_headers: dict = {}
    assert extra_headers == {}
    assert grok_body["litellm_metadata"][PC16_SERVER_VALIDATION_MARKER] == "present"
    assert "x-aawm-cache-validation" not in grok_body["litellm_metadata"]
    assert "validation_marker" not in grok_body["litellm_metadata"]

    for marker_metadata in (cohere_metadata, opencode_metadata, grok_body["litellm_metadata"]):
        copied, copied_kwargs = _kwargs(
            "validation-copied",
            body=_body([_message("m0")]),
            headers={},
        )
        copied[PC16_SERVER_VALIDATION_MARKER] = marker_metadata[PC16_SERVER_VALIDATION_MARKER]
        copied_evidence = attach_pc16_generation_evidence(
            metadata=copied,
            kwargs=copied_kwargs,
            resolved_provider="openai",
            wire_model="gpt-6-luna",
            environment="alpha",
        )
        assert copied_evidence["classification"]["validation_marker"] == "absent"

        live, live_kwargs = _kwargs(
            "validation-stamped",
            body=_body([_message("m0")]),
            headers={},
        )
        live.update(marker_metadata)
        evidence = attach_pc16_generation_evidence(
            metadata=live,
            kwargs=live_kwargs,
            resolved_provider="openai",
            wire_model="gpt-6-luna",
            environment="alpha",
        )
        assert evidence["classification"]["validation_marker"] == "present"
        assert evidence["classification"]["workload"] == "validation"
        assert evidence["classification"]["workload_source"] == "ingress"
        assert "x-aawm-cache-validation" not in json.dumps(evidence)
        assert evidence is live["pc16_cache_evidence_v1"]

    forged_metadata, forged_kwargs = _kwargs(
        "validation-forged",
        body={
            **_body([_message("m0")]),
            "x-aawm-cache-validation": "1",
            "validation_marker": "present",
        },
        headers={},
    )
    forged_metadata["validation_marker"] = "present"
    forged_metadata["x-aawm-cache-validation"] = "1"
    forged = attach_pc16_generation_evidence(
        metadata=forged_metadata,
        kwargs=forged_kwargs,
        resolved_provider="openai",
        wire_model="gpt-6-luna",
        environment="alpha",
    )
    assert forged["classification"]["validation_marker"] == "absent"
    assert forged["classification"]["workload"] != "validation"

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
