"""Ohmypi openai-responses streams must emit a terminal Responses event.

OpenRouter adapter traffic wraps LiteLLMCompletionStreamingIterator. When the
underlying CustomStreamWrapper ends, the iterator must still emit
response.completed (or failed/incomplete) so Ohmypi does not loop on
"OpenAI responses stream closed before a terminal response event was received".
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Optional
from unittest.mock import AsyncMock, MagicMock

import pytest

from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.sse import (
    _responses_sse_from_iterator,
)
from litellm.responses.litellm_completion_transformation.streaming_iterator import (
    LiteLLMCompletionStreamingIterator,
)
from litellm.types.llms.openai import ResponsesAPIStreamEvents
from litellm.types.utils import (
    Delta,
    ModelResponseStream,
    PromptTokensDetails,
    StreamingChoices,
    Usage,
)
from litellm.utils import ModelResponseListIterator

_TERMINAL_EVENT_TYPES = {
    ResponsesAPIStreamEvents.RESPONSE_COMPLETED,
    ResponsesAPIStreamEvents.RESPONSE_FAILED,
    ResponsesAPIStreamEvents.RESPONSE_INCOMPLETE,
    "response.completed",
    "response.failed",
    "response.incomplete",
}


def _pong_model_response_stream_chunks(
    *,
    response_id: str,
    model: str,
    finish_reason: str = "stop",
) -> list[ModelResponseStream]:
    """Real chat.completion.chunk objects that assemble to assistant content PONG."""
    return [
        ModelResponseStream(
            id=response_id,
            created=1234567890,
            model=model,
            object="chat.completion.chunk",
            system_fingerprint=None,
            choices=[
                StreamingChoices(
                    finish_reason=None,
                    index=0,
                    delta=Delta(
                        provider_specific_fields=None,
                        content="PO",
                        role="assistant",
                        function_call=None,
                        tool_calls=None,
                        audio=None,
                    ),
                    logprobs=None,
                )
            ],
            provider_specific_fields={},
            usage=None,
        ),
        ModelResponseStream(
            id=response_id,
            created=1234567890,
            model=model,
            object="chat.completion.chunk",
            system_fingerprint=None,
            choices=[
                StreamingChoices(
                    finish_reason=None,
                    index=0,
                    delta=Delta(
                        provider_specific_fields=None,
                        content="NG",
                        role="assistant",
                        function_call=None,
                        tool_calls=None,
                        audio=None,
                    ),
                    logprobs=None,
                )
            ],
            provider_specific_fields={},
            usage=None,
        ),
        ModelResponseStream(
            id=response_id,
            created=1234567890,
            model=model,
            object="chat.completion.chunk",
            system_fingerprint=None,
            choices=[
                StreamingChoices(
                    finish_reason=finish_reason,
                    index=0,
                    delta=Delta(
                        provider_specific_fields=None,
                        content="",
                        role="assistant",
                        function_call=None,
                        tool_calls=None,
                        audio=None,
                    ),
                    logprobs=None,
                )
            ],
            provider_specific_fields={},
            usage=None,
        ),
    ]


def _real_custom_stream_wrapper(
    *,
    model: str,
    completion_stream: Optional[Iterable[Any]],
    response_id: Optional[str] = None,
    stream_options: Optional[dict[str, Any]] = None,
) -> CustomStreamWrapper:
    logging_obj = MagicMock()
    logging_obj.async_success_handler = AsyncMock(return_value=None)
    logging_obj.success_handler = MagicMock()
    logging_obj._llm_caching_handler = None
    logging_obj.model_call_details = {"litellm_params": {}}
    logging_obj.completion_start_time = None
    wrapper = CustomStreamWrapper(
        completion_stream=completion_stream,
        model=model,
        logging_obj=logging_obj,
        custom_llm_provider="openrouter",
        stream_options=stream_options,
    )
    wrapper.response_id = response_id
    return wrapper


def _event_type(event: Any) -> Any:
    value = getattr(event, "type", None)
    if value is None and isinstance(event, dict):
        value = event.get("type")
    if hasattr(value, "value"):
        return value.value
    return value


def _completed_output_text(event: Any) -> str:
    response = getattr(event, "response", None)
    if response is None and isinstance(event, dict):
        response = event.get("response")
    output_text = getattr(response, "output_text", None)
    if isinstance(output_text, str) and output_text:
        return output_text
    assembled: list[str] = []
    output_items = getattr(response, "output", None)
    if output_items is None and isinstance(response, dict):
        output_items = response.get("output")
    for item in output_items or []:
        item_type = getattr(item, "type", None)
        if item_type is None and isinstance(item, dict):
            item_type = item.get("type")
        if item_type != "message":
            continue
        content = getattr(item, "content", None)
        if content is None and isinstance(item, dict):
            content = item.get("content")
        for part in content or []:
            text = getattr(part, "text", None)
            if text is None and isinstance(part, dict):
                text = part.get("text")
            if isinstance(text, str) and text:
                assembled.append(text)
    return "".join(assembled)


async def _exhaust_async_iterator(iterator: LiteLLMCompletionStreamingIterator) -> list[Any]:
    events: list[Any] = []
    async for event in iterator:
        events.append(event)
    return events


@pytest.mark.asyncio
async def test_completion_streaming_iterator_empty_wrapper_emits_response_completed():
    """An immediately empty CustomStreamWrapper still needs response.completed."""
    model = "openrouter/qwen/qwen3.6-flash:none"
    wrapper = _real_custom_stream_wrapper(
        model=model,
        completion_stream=ModelResponseListIterator(model_responses=[]),
        response_id="chatcmpl-ohmypi-basic-empty",
    )
    iterator = LiteLLMCompletionStreamingIterator(
        model=model,
        litellm_custom_stream_wrapper=wrapper,
        request_input="Reply with exactly the word PONG.",
        responses_api_request={},
        custom_llm_provider="openrouter",
    )

    events = await _exhaust_async_iterator(iterator)
    event_types = [_event_type(event) for event in events]

    assert any(
        event_type in _TERMINAL_EVENT_TYPES for event_type in event_types
    ), (
        "empty completion wrapper must emit a terminal Responses event; "
        f"got {event_types}"
    )
    assert "response.completed" in event_types


@pytest.mark.asyncio
async def test_completion_streaming_iterator_pong_chunks_emit_response_completed():
    """PONG chat chunks must finish with response.completed carrying PONG text."""
    model = "openrouter/qwen/qwen3.6-flash:none"
    response_id = "chatcmpl-ohmypi-basic"
    wrapper = _real_custom_stream_wrapper(
        model=model,
        completion_stream=ModelResponseListIterator(
            model_responses=_pong_model_response_stream_chunks(
                response_id=response_id,
                model=model,
            )
        ),
        response_id=response_id,
    )
    iterator = LiteLLMCompletionStreamingIterator(
        model=model,
        litellm_custom_stream_wrapper=wrapper,
        request_input="Reply with exactly the word PONG.",
        responses_api_request={},
        custom_llm_provider="openrouter",
    )

    events = await _exhaust_async_iterator(iterator)
    event_types = [_event_type(event) for event in events]
    completed_events = [
        event
        for event in events
        if _event_type(event)
        in {ResponsesAPIStreamEvents.RESPONSE_COMPLETED, "response.completed"}
    ]

    assert completed_events, (
        "PONG completion stream must emit response.completed; "
        f"got {event_types}"
    )
    assembled = _completed_output_text(completed_events[-1])
    assert "PONG" in assembled, assembled


@pytest.mark.asyncio
async def test_completion_streaming_iterator_preserves_usage_details_from_dict_snapshots():
    """Dict snapshots assembled at stream end must retain nested usage details."""
    model = "zai_coding_plan/glm-5.3"
    response_id = "chatcmpl-coding-plan-usage"
    chunks = _pong_model_response_stream_chunks(
        response_id=response_id,
        model=model,
    )
    chunks[-1].usage = Usage(
        prompt_tokens=17501,
        completion_tokens=40,
        total_tokens=17541,
        prompt_tokens_details=PromptTokensDetails(cached_tokens=17472),
        completion_tokens_details={"reasoning_tokens": 0},
    )
    wrapper = _real_custom_stream_wrapper(
        model=model,
        completion_stream=ModelResponseListIterator(model_responses=chunks),
        response_id=response_id,
        stream_options={"include_usage": True},
    )
    iterator = LiteLLMCompletionStreamingIterator(
        model=model,
        litellm_custom_stream_wrapper=wrapper,
        request_input="Reply with exactly the word PONG.",
        responses_api_request={},
        custom_llm_provider="zai_coding_plan",
    )

    events = await _exhaust_async_iterator(iterator)
    completed = next(
        event
        for event in events
        if _event_type(event)
        in {ResponsesAPIStreamEvents.RESPONSE_COMPLETED, "response.completed"}
    )
    response = completed.response
    assert response.usage.input_tokens == 17501
    assert response.usage.output_tokens == 40
    assert response.usage.total_tokens == 17541
    assert response.usage.input_tokens_details.cached_tokens == 17472
    assert response.usage.output_tokens_details.reasoning_tokens == 0


@pytest.mark.asyncio
async def test_completion_streaming_iterator_length_emits_matching_incomplete_terminal():
    """A token-capped chat stream must not use response.completed for incomplete."""
    model = "openrouter/qwen/qwen3.6-flash:none"
    response_id = "chatcmpl-ohmypi-output-limit"
    wrapper = _real_custom_stream_wrapper(
        model=model,
        completion_stream=ModelResponseListIterator(
            model_responses=_pong_model_response_stream_chunks(
                response_id=response_id,
                model=model,
                finish_reason="length",
            )
        ),
        response_id=response_id,
    )
    iterator = LiteLLMCompletionStreamingIterator(
        model=model,
        litellm_custom_stream_wrapper=wrapper,
        request_input="Reply with exactly the word PONG.",
        responses_api_request={},
        custom_llm_provider="openrouter",
    )

    chunks = await _collect_sse_chunks(iterator)
    terminal_payload = next(
        _sse_data_payload(chunk)
        for chunk in chunks
        if _sse_event_name(chunk) in {"response.completed", "response.incomplete"}
    )
    terminal_response = terminal_payload["response"]
    created_response = next(
        _sse_data_payload(chunk)["response"]
        for chunk in chunks
        if _sse_event_name(chunk) == "response.created"
    )

    assert terminal_payload["type"] == "response.incomplete"
    assert terminal_response["status"] == "incomplete"
    assert terminal_response["incomplete_details"] == {"reason": "max_output_tokens"}
    assert terminal_response["id"] == created_response["id"]
    terminal_usage = terminal_response["usage"]
    assert terminal_usage is not None
    assert terminal_response["usage"]["output_tokens"] == 2
    assert terminal_usage["total_tokens"] == (
        terminal_usage["input_tokens"] + terminal_usage["output_tokens"]
    )
    assert terminal_response["output"][0]["content"][0]["text"] == "PONG"


@pytest.mark.asyncio
async def test_interactions_receives_capped_text_and_terminal():
    from litellm.interactions.litellm_responses_transformation.streaming_iterator import (
        LiteLLMResponsesInteractionsStreamingIterator,
    )

    model = "openrouter/qwen/qwen3.6-flash:none"
    response_id = "chatcmpl-interactions-limit"
    chunks = _pong_model_response_stream_chunks(response_id=response_id, model=model, finish_reason="length")
    wrapper = _real_custom_stream_wrapper(
        model=model,
        completion_stream=ModelResponseListIterator(model_responses=chunks),
        response_id=response_id,
    )
    stream = LiteLLMCompletionStreamingIterator(
        model=model, litellm_custom_stream_wrapper=wrapper, request_input="PONG",
        responses_api_request={}, custom_llm_provider="openrouter",
    )
    interactions = LiteLLMResponsesInteractionsStreamingIterator(
        model=model, litellm_custom_stream_wrapper=stream, request_input="PONG", optional_params={},
    )
    events = [event async for event in interactions]
    assert [event.event_type for event in events[-2:]] == ["content.stop", "interaction.complete"]
    assert events[-1].status == "incomplete"
    assert events[-1].outputs == [{"type": "text", "text": "PONG"}]


@pytest.mark.asyncio
async def test_completion_streaming_iterator_emits_terminal_when_transform_raises():
    """_emit_response_terminal_event may raise after response.created was sent.

    `_ensure_terminal_done_event` currently only swallows StopAsyncIteration /
    StopIteration. A transform/usage/pydantic failure on the terminal event
    must still return a terminal Responses event instead of aborting the
    iterator, or Ohmypi retries until the budget is exhausted.
    """
    model = "openrouter/qwen/qwen3.6-flash:none"
    response_id = "chatcmpl-ohmypi-transform-fail"
    wrapper = _real_custom_stream_wrapper(
        model=model,
        completion_stream=ModelResponseListIterator(
            model_responses=_pong_model_response_stream_chunks(
                response_id=response_id,
                model=model,
            )
        ),
        response_id=response_id,
    )
    iterator = LiteLLMCompletionStreamingIterator(
        model=model,
        litellm_custom_stream_wrapper=wrapper,
        request_input="Reply with exactly the word PONG.",
        responses_api_request={},
        custom_llm_provider="openrouter",
    )

    def _raise_transform_failed(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("transform failed")

    iterator._emit_response_terminal_event = _raise_transform_failed  # type: ignore[method-assign]

    events = await _exhaust_async_iterator(iterator)
    event_types = [_event_type(event) for event in events]

    assert "response.created" in event_types, event_types
    assert any(
        event_type in _TERMINAL_EVENT_TYPES for event_type in event_types
    ), (
        "terminal-event transform failure must still emit a terminal "
        f"Responses event; got {event_types}"
    )


def _sse_event_name(chunk: str) -> Optional[str]:
    first_line = chunk.split("\n", 1)[0]
    if first_line.startswith("event: "):
        return first_line[len("event: ") :]
    return None


def _sse_data_payload(chunk: str) -> Any:
    for line in chunk.splitlines():
        if not line.startswith("data: "):
            continue
        raw = line[len("data: ") :]
        if raw == "[DONE]":
            return "[DONE]"
        return json.loads(raw)
    return None


async def _collect_sse_chunks(iterator: LiteLLMCompletionStreamingIterator) -> list[str]:
    chunks: list[str] = []
    async for chunk in _responses_sse_from_iterator(iterator):
        chunks.append(chunk if isinstance(chunk, str) else str(chunk))
    return chunks


@pytest.mark.asyncio
async def test_completion_streaming_iterator_wrapper_error_after_created_emits_sse_completed():
    """Live OpenRouter wrap: wrapper exception after response.created must still
    close Ohmypi with response.completed, not only response.failed.

    `_perform_codex_auto_agent_openrouter_completion_request` wraps
    LiteLLMCompletionStreamingIterator in `_responses_sse_from_iterator`
    without on_stream_error. Ohmypi OpenAI treats only
    response.completed / response.incomplete / response.done as a successful
    terminal event. A sparse response.failed inject still throws
    "OpenAI responses stream closed before a terminal response event was received".
    """
    model = "openrouter/qwen/qwen3.6-flash:none"
    wrapper = _real_custom_stream_wrapper(
        model=model,
        completion_stream=ModelResponseListIterator(
            model_responses=_pong_model_response_stream_chunks(
                response_id="chatcmpl-ohmypi-wrapper-fail",
                model=model,
            )
        ),
        response_id="chatcmpl-ohmypi-wrapper-fail",
    )
    iterator = LiteLLMCompletionStreamingIterator(
        model=model,
        litellm_custom_stream_wrapper=wrapper,
        request_input="Reply with exactly the word PONG.",
        responses_api_request={},
        custom_llm_provider="openrouter",
    )

    async def _raise_openrouter_chunk_failed(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("openrouter chunk failed")

    wrapper.__anext__ = _raise_openrouter_chunk_failed  # type: ignore[method-assign]

    chunks = await _collect_sse_chunks(iterator)
    event_names = [_sse_event_name(chunk) for chunk in chunks]

    assert "response.created" in event_names, chunks
    assert "response.completed" in event_names, (
        "Ohmypi OpenAI requires event: response.completed after a post-created "
        "wrapper exception; response.failed alone is not a terminal success "
        f"event; got {event_names}"
    )
    assert chunks[-1] == "data: [DONE]\n\n", chunks
    assert event_names[-1] is None and _sse_data_payload(chunks[-1]) == "[DONE]"

    created_payload = next(
        _sse_data_payload(chunk)
        for chunk in chunks
        if _sse_event_name(chunk) == "response.created"
    )
    completed_payload = next(
        _sse_data_payload(chunk)
        for chunk in chunks
        if _sse_event_name(chunk) == "response.completed"
    )
    created_response = created_payload["response"]
    completed_response = completed_payload["response"]
    assert completed_payload.get("type") == "response.completed"
    assert completed_response["id"] == created_response["id"]
    assert completed_response["object"] == "response"
    assert isinstance(completed_response["created_at"], int)
    assert completed_response.get("status")
