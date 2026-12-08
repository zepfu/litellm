"""Egress cache attribution for Alibaba, Kimi, and Z.AI adapters."""

from __future__ import annotations

import pytest

from litellm.integrations.aawm_agent_identity import (
    _build_session_history_metadata,
    _build_session_history_record,
    _cached_token_presence,
    _normalize_provider_cache_family,
    _resolve_provider_cache_state,
    _session_history_provider_from_route_family,
)
from litellm.responses.litellm_completion_transformation.transformation import (
    LiteLLMCompletionResponsesConfig,
)
from litellm.types.utils import (
    ModelResponse,
    PromptTokensDetailsWrapper,
    Usage,
)


def test_adapter_route_families_are_egress_providers_not_openai() -> None:
    cases = {
        "codex_alibaba_token_plan_chat_completions_adapter": "alibaba_token_plan",
        "anthropic_alibaba_token_plan_chat_completions_adapter": "alibaba_token_plan",
        "codex_kimi_chat_completions_adapter": "kimi_code",
        "anthropic_kimi_chat_completions_adapter": "kimi_code",
        "codex_zai_coding_plan_chat_completions_adapter": "zai_coding_plan",
        "anthropic_zai_coding_plan_chat_completions_adapter": "zai_coding_plan",
    }
    for route_family, egress in cases.items():
        metadata = {"passthrough_route_family": route_family}
        assert _normalize_provider_cache_family("openai", "gpt-5.4", metadata) == egress
        assert _session_history_provider_from_route_family(route_family) == egress

    native = {"passthrough_route_family": "codex_responses"}
    assert _normalize_provider_cache_family("openai", "gpt-5.4", native) == "openai"
    assert _session_history_provider_from_route_family("codex_responses") == "openai"
    assert _session_history_provider_from_route_family("openai_responses") == "openai"


def _record_kwargs(
    *,
    route_family: str,
    provider: str,
    model: str,
    metadata: dict | None = None,
) -> dict:
    merged = {
        "session_id": "session-adapter-cache",
        "passthrough_route_family": route_family,
    }
    if metadata:
        merged.update(metadata)
    return {
        "model": model,
        "custom_llm_provider": provider,
        "call_type": "pass_through_endpoint",
        "litellm_call_id": f"call-{route_family}",
        "litellm_params": {"metadata": merged},
        "standard_logging_object": {"metadata": {}, "request_tags": []},
        "passthrough_logging_payload": {
            "request_body": {
                "model": model,
                "input": "adapter ingress",
                "prompt_cache_key": "inbound-codex-key",
            }
        },
    }


def test_inbound_only_cache_key_is_not_an_upstream_attempt_for_adapter_egress() -> None:
    for route_family, provider, model in (
        (
            "codex_alibaba_token_plan_chat_completions_adapter",
            "alibaba_token_plan",
            "qwen3.8-max-preview",
        ),
        ("codex_kimi_chat_completions_adapter", "kimi_code", "kimi-k2"),
        (
            "codex_zai_coding_plan_chat_completions_adapter",
            "zai_coding_plan",
            "glm-4.6",
        ),
    ):
        record = _build_session_history_record(
            kwargs=_record_kwargs(
                route_family=route_family,
                provider=provider,
                model=model,
            ),
            result={
                "id": f"resp-{provider}",
                "usage": {
                    "prompt_tokens": 20,
                    "completion_tokens": 4,
                    "total_tokens": 24,
                },
                "choices": [{"message": {"role": "assistant", "content": "ok"}}],
            },
            start_time=None,
            end_time=None,
        )
        assert record is not None
        assert record["provider"] == provider
        assert (
            record["provider_cache_miss_reason"]
            != "prompt_cache_key_requested_without_hit"
        )
        assert record["metadata"]["prompt_cache_key_present_at_ingress"] is True
        assert (
            record["metadata"]["prompt_cache_key_present_on_final_provider_body"]
            == "unknown"
        )
        assert "inbound-codex-key" not in str(record["metadata"])


@pytest.mark.parametrize(
    ("final_body", "expected"),
    (
        (None, "unknown"),
        ({"model": "glm-4.6", "messages": []}, False),
        ({"model": "glm-4.6", "prompt_cache_key": "still-sent"}, True),
    ),
)
def test_final_send_cache_key_presence_is_unknown_absent_or_present(
    final_body, expected
) -> None:
    metadata = {
        "passthrough_route_family": "codex_zai_coding_plan_chat_completions_adapter",
        "prompt_cache_key_present_at_ingress": True,
    }
    if final_body is not None:
        metadata["final_provider_request_body"] = final_body
    state = _resolve_provider_cache_state(
        provider="zai_coding_plan",
        model="glm-4.6",
        usage_obj={"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11},
        metadata=metadata,
        request_body={"prompt_cache_key": "inbound-only"},
    )
    assert state is not None
    assert state["prompt_cache_key_present_on_final_provider_body"] is expected
    assert state["prompt_cache_key_present_at_ingress"] is True
    if expected is not True:
        assert state.get("miss_reason") != "prompt_cache_key_requested_without_hit"
    else:
        assert state["miss_reason"] == "prompt_cache_key_requested_without_hit"
    assert "inbound-only" not in str(state)
    assert "still-sent" not in str(state)


def test_native_openai_prompt_cache_key_attempt_is_unchanged() -> None:
    record = _build_session_history_record(
        kwargs=_record_kwargs(
            route_family="codex_responses",
            provider="openai",
            model="gpt-5.4",
        ),
        result={
            "id": "resp-openai",
            "usage": {"input_tokens": 42, "output_tokens": 7, "total_tokens": 49},
            "choices": [{"message": {"role": "assistant", "content": "ok"}}],
        },
        start_time=None,
        end_time=None,
    )
    assert record is not None
    assert record["provider"] == "openai"
    assert record["provider_cache_attempted"] is True
    assert (
        record["provider_cache_miss_reason"]
        == "prompt_cache_key_requested_without_hit"
    )


class _FreshUsage:
    def __init__(self) -> None:
        self.prompt_tokens = 10
        self.prompt_tokens_details = None


def test_positive_cached_tokens_survive_the_usage_dict_round_trip() -> None:
    """model_dump drops model_fields_set. The stamp must keep a positive count."""
    from litellm.integrations.aawm_agent_identity.usage_extract import (
        _coerce_usage_object_to_dict,
    )

    usage = Usage(
        prompt_tokens=100,
        completion_tokens=1,
        total_tokens=101,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=7),
    )
    assert _cached_token_presence(usage)["cached_tokens_state"] == "positive"
    dumped = _coerce_usage_object_to_dict(usage)
    assert dumped is not None
    assert dumped["cached_tokens_state"] == "positive"
    assert dumped["cached_tokens"] == 7
    assert _cached_token_presence(dumped) == {
        "cached_tokens_state": "positive",
        "cached_tokens": 7,
    }
    historical = {"prompt_tokens_details": {"cached_tokens": 0}}
    assert _cached_token_presence(historical)["cached_tokens_state"] == "unknown"


def test_chat_completions_explicit_zero_is_not_an_omitted_counter() -> None:
    """A details object exists in both cases. Only a set counter is a report."""
    explicit = Usage(
        prompt_tokens=100,
        completion_tokens=1,
        total_tokens=101,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=0),
    )
    omitted = Usage(prompt_tokens=100, completion_tokens=1, total_tokens=101)
    omitted.prompt_tokens_details = PromptTokensDetailsWrapper()
    explicit_state = _cached_token_presence(explicit)
    omitted_state = _cached_token_presence(omitted)
    assert explicit_state["cached_tokens_state"] == "explicit_zero"
    assert explicit_state["cached_tokens"] == 0
    assert omitted_state["cached_tokens_state"] == "missing"
    assert omitted_state["cached_tokens"] is None


def test_fresh_usage_without_token_details_is_missing_not_unknown() -> None:
    fresh = _cached_token_presence(_FreshUsage())
    assert fresh["cached_tokens_state"] == "missing"
    assert fresh["cached_tokens"] is None

    historical = _cached_token_presence(
        {"prompt_tokens_details": {"cached_tokens": 0}}
    )
    assert historical["cached_tokens_state"] == "unknown"


def test_cached_token_presence_is_captured_before_compatibility_zero() -> None:
    present = Usage(
        prompt_tokens=100,
        completion_tokens=5,
        total_tokens=105,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=40),
    )
    explicit_zero = Usage(
        prompt_tokens=100,
        completion_tokens=5,
        total_tokens=105,
        prompt_tokens_details=PromptTokensDetailsWrapper(
            cached_tokens=0,
            text_tokens=100,
        ),
    )
    missing = Usage(
        prompt_tokens=100,
        completion_tokens=5,
        total_tokens=105,
        prompt_tokens_details=PromptTokensDetailsWrapper(text_tokens=100),
    )
    transformed = {
        "positive": (
            LiteLLMCompletionResponsesConfig._transform_chat_completion_usage_to_responses_usage(
                present
            )
        ),
        "explicit_zero": (
            LiteLLMCompletionResponsesConfig._transform_chat_completion_usage_to_responses_usage(
                explicit_zero
            )
        ),
        "missing": (
            LiteLLMCompletionResponsesConfig._transform_chat_completion_usage_to_responses_usage(
                missing
            )
        ),
    }
    assert transformed["positive"].input_tokens_details.cached_tokens == 40
    assert transformed["explicit_zero"].input_tokens_details.cached_tokens == 0
    assert transformed["missing"].input_tokens_details.cached_tokens == 0
    for name, expected in (
        ("positive", True),
        ("explicit_zero", True),
        ("missing", False),
    ):
        usage = transformed[name]
        dumped = usage.model_dump()
        assert "cached_tokens_field_present" not in dumped
        assert "cached_tokens_field_present" not in dumped.get("input_tokens_details", {})
        assert "cached_tokens_field_present" not in usage.dict()
        assert getattr(usage, "_aawm_cached_tokens_field_present") is expected
        assert not hasattr(usage.input_tokens_details, "cached_tokens_field_present")

    states = {
        name: _resolve_provider_cache_state(
            provider="kimi_code",
            model="kimi-k2",
            usage_obj=usage,
            metadata={
                "passthrough_route_family": "codex_kimi_chat_completions_adapter"
            },
            request_body={"model": "kimi-k2"},
        )
        for name, usage in transformed.items()
    }
    assert states["positive"]["cached_tokens_state"] == "positive"
    assert states["positive"]["cached_tokens"] == 40
    assert states["explicit_zero"]["cached_tokens_state"] == "explicit_zero"
    assert states["explicit_zero"]["cached_tokens"] == 0
    assert states["missing"]["cached_tokens_state"] == "missing"
    assert states["missing"]["cached_tokens"] is None
    assert states["missing"].get("miss_reason") != "cached_tokens_reported_zero"


def test_model_response_usage_keeps_compatibility_zero_while_cache_state_says_missing() -> (
    None
):
    response = ModelResponse(
        id="chatcmpl-missing-cache",
        model="glm-4.6",
        choices=[],
        usage=Usage(
            prompt_tokens=12,
            completion_tokens=3,
            total_tokens=15,
            prompt_tokens_details=PromptTokensDetailsWrapper(text_tokens=12),
        ),
    )
    transformed = (
        LiteLLMCompletionResponsesConfig._transform_chat_completion_usage_to_responses_usage(
            response
        )
    )
    assert transformed.input_tokens_details.cached_tokens == 0
    state = _resolve_provider_cache_state(
        provider="zai_coding_plan",
        model="glm-4.6",
        usage_obj=transformed,
        metadata={
            "passthrough_route_family": (
                "codex_zai_coding_plan_chat_completions_adapter"
            )
        },
        request_body=None,
    )
    assert state["cached_tokens_state"] == "missing"
    assert state["cached_tokens"] is None


def test_cache_presence_fields_survive_session_history_metadata_projection() -> None:
    raw_key = "must-not-persist-cache-key"
    metadata = {
        "prompt_cache_key_present_at_ingress": True,
        "prompt_cache_key_present_on_final_provider_body": "unknown",
        "cached_tokens_state": "missing",
        "prompt_cache_key": raw_key,
    }
    projected = _build_session_history_metadata(
        metadata=metadata,
        request_tags=[],
        tenant_id=None,
    )
    assert projected["prompt_cache_key_present_at_ingress"] is True
    assert projected["prompt_cache_key_present_on_final_provider_body"] == "unknown"
    assert projected["cached_tokens_state"] == "missing"
    assert "prompt_cache_key" not in projected
    assert raw_key not in str(projected)

    explicit_zero_usage = (
        LiteLLMCompletionResponsesConfig._transform_chat_completion_usage_to_responses_usage(
            Usage(
                prompt_tokens=8,
                completion_tokens=2,
                total_tokens=10,
                prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=0),
            )
        )
    )
    record = _build_session_history_record(
        kwargs=_record_kwargs(
            route_family="codex_kimi_chat_completions_adapter",
            provider="kimi_code",
            model="kimi-k2",
            metadata={
                "prompt_cache_key_present_at_ingress": False,
                "prompt_cache_key_present_on_final_provider_body": False,
                "cached_tokens_state": "explicit_zero",
                "prompt_cache_key": raw_key,
            },
        ),
        result={
            "id": "resp-kimi-presence",
            "usage": explicit_zero_usage,
            "choices": [{"message": {"role": "assistant", "content": "ok"}}],
        },
        start_time=None,
        end_time=None,
    )
    assert record is not None
    stored = record["metadata"]
    assert stored["prompt_cache_key_present_at_ingress"] is False
    assert stored["prompt_cache_key_present_on_final_provider_body"] is False
    assert stored["cached_tokens_state"] == "explicit_zero"
    assert "prompt_cache_key" not in stored
    assert raw_key not in str(stored)
