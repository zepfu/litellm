import asyncio
from unittest.mock import MagicMock

import pytest

from litellm.llms.kimi_code.adapters.responses_streaming import (
    KimiCodexResponsesStreamingIterator,
)
from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.sse import (
    _responses_sse_from_iterator,
)
from litellm.types.llms.openai import ResponsesAPIStreamEvents
from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices, Usage


class _AsyncChunkStream:
    def __init__(self, chunks, *, error=None):
        self._chunks = iter(chunks)
        self.logging_obj = MagicMock()
        self.error = error
        self.close_count = 0

    async def __anext__(self):
        try:
            return next(self._chunks)
        except StopIteration:
            if self.error is not None:
                error, self.error = self.error, None
                raise error
            raise StopAsyncIteration

    async def aclose(self):
        self.close_count += 1


async def _collect_events(iterator):
    events = []
    while True:
        try:
            events.append(await iterator.__anext__())
        except StopAsyncIteration:
            return events


def _chunk(delta: Delta, *, finish_reason=None, usage=None) -> ModelResponseStream:
    return ModelResponseStream(
        id="chatcmpl-kimi",
        created=1,
        model="k3",
        object="chat.completion.chunk",
        choices=[
            StreamingChoices(
                index=0,
                finish_reason=finish_reason,
                delta=delta,
            )
        ],
        usage=usage,
    )


@pytest.mark.asyncio
async def test_kimi_item_done_order_matches_stock_output_history():
    stream = _AsyncChunkStream(
        [
            _chunk(
                Delta(
                    role="assistant",
                    reasoning_content="Inspecting the request.",
                    tool_calls=[
                        {
                            "index": 0,
                            "id": "call_first",
                            "type": "function",
                            "function": {
                                "name": "first_tool",
                                "arguments": '{"a":',
                            },
                        },
                        {
                            "index": 1,
                            "id": "call_second",
                            "type": "function",
                            "function": {
                                "name": "second_tool",
                                "arguments": '{"b":',
                            },
                        },
                    ],
                )
            ),
            _chunk(
                Delta(
                    role="assistant",
                    reasoning_content="Checking details.",
                    content="Preparing the calls.",
                )
            ),
            _chunk(Delta(role="assistant", content="Running both tools.")),
            _chunk(
                Delta(
                    role="assistant",
                    tool_calls=[
                        {
                            "index": 0,
                            "id": "call_first",
                            "function": {"arguments": "1}"},
                        },
                        {
                            "index": 1,
                            "id": "call_second",
                            "function": {"arguments": "2}"},
                        },
                    ],
                )
            ),
            _chunk(
                Delta(role="assistant"),
                finish_reason="tool_calls",
                usage=Usage(prompt_tokens=5, completion_tokens=4, total_tokens=9),
            ),
        ]
    )
    iterator = KimiCodexResponsesStreamingIterator(
        model="kimi_code/k3",
        litellm_custom_stream_wrapper=stream,
        request_input="Inspect and act.",
        responses_api_request={},
        custom_llm_provider="kimi_code",
    )

    events = await _collect_events(iterator)

    added_items = [
        (position, event)
        for position, event in enumerate(events)
        if event.type == ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED
    ]
    reasoning_position, reasoning_event = next(
        (position, event)
        for position, event in added_items
        if event.item.type == "reasoning"
    )
    message_position, message_event = next(
        (position, event)
        for position, event in added_items
        if event.item.type == "message"
    )
    tool_added = [
        (position, event)
        for position, event in added_items
        if event.item.type == "function_call"
    ]
    text_position = next(
        position
        for position, event in enumerate(events)
        if event.type == ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA
    )
    reasoning_delta_positions = [
        position
        for position, event in enumerate(events)
        if event.type == ResponsesAPIStreamEvents.REASONING_SUMMARY_TEXT_DELTA
    ]
    done_items = [
        (position, event)
        for position, event in enumerate(events)
        if event.type == ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE
    ]
    done_signatures = [
        (event.item.type, event.output_index) for _, event in done_items
    ]
    argument_deltas = [
        (position, event)
        for position, event in enumerate(events)
        if event.type == ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DELTA
    ]
    arguments_done = {
        event.output_index: event.arguments
        for event in events
        if event.type == ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DONE
    }

    assert [
        reasoning_event.output_index,
        message_event.output_index,
        *(event.output_index for _, event in tool_added),
    ] == [0, 1, 2, 3]
    assert reasoning_position < message_position < min(
        position for position, _ in tool_added
    )
    assert text_position < min(position for position, _ in tool_added)
    assert done_signatures == [
        ("reasoning", 0),
        ("message", 1),
        ("function_call", 2),
        ("function_call", 3),
    ]
    reasoning_done_position, reasoning_done = next(
        (position, event)
        for position, event in done_items
        if event.item.type == "reasoning"
    )
    assert max(reasoning_delta_positions) < reasoning_done_position
    assert reasoning_done.item.summary[0]["text"] == (
        "Inspecting the request.Checking details."
    )
    message_done = done_items[1][1]
    assert message_done.item.content[0]["text"] == (
        "Preparing the calls.Running both tools."
    )
    assert {
        event.output_index: event.item.call_id for _, event in done_items[2:]
    } == {2: "call_first", 3: "call_second"}
    assert {
        event.output_index: event.item.arguments for _, event in done_items[2:]
    } == {2: '{"a":1}', 3: '{"b":2}'}
    assert arguments_done == {2: '{"a":1}', 3: '{"b":2}'}
    completed = next(
        event
        for event in events
        if event.type == ResponsesAPIStreamEvents.RESPONSE_COMPLETED
    )
    assert completed.response.usage.input_tokens == 5
    assert completed.response.usage.output_tokens == 4
    for output_index, expected_arguments in arguments_done.items():
        item_added_position = next(
            position
            for position, event in tool_added
            if event.output_index == output_index
        )
        call_delta_events = [
            (position, event)
            for position, event in argument_deltas
            if event.output_index == output_index
        ]
        assert item_added_position < min(position for position, _ in call_delta_events)
        assert "".join(event.delta for _, event in call_delta_events) == expected_arguments


@pytest.mark.asyncio
async def test_tool_only_kimi_terminal_still_finishes_calls_before_completion():
    stream = _AsyncChunkStream(
        [
            _chunk(
                Delta(
                    role="assistant",
                    tool_calls=[
                        {
                            "index": 0,
                            "id": "call_only",
                            "type": "function",
                            "function": {"name": "only_tool", "arguments": "{}"},
                        }
                    ],
                )
            ),
            _chunk(Delta(role="assistant"), finish_reason="tool_calls"),
        ]
    )
    iterator = KimiCodexResponsesStreamingIterator(
        model="kimi_code/k3",
        litellm_custom_stream_wrapper=stream,
        request_input="Call the tool.",
        responses_api_request={},
        custom_llm_provider="kimi_code",
    )

    events = await _collect_events(iterator)
    done_items = [
        (position, event)
        for position, event in enumerate(events)
        if event.type == ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE
    ]
    completed_position = next(
        position
        for position, event in enumerate(events)
        if event.type == ResponsesAPIStreamEvents.RESPONSE_COMPLETED
    )

    assert len(done_items) == 1
    done_position, done_event = done_items[0]
    assert done_position < completed_position
    assert done_event.output_index == 0
    assert done_event.item.call_id == "call_only"
    assert done_event.item.arguments == "{}"


@pytest.mark.parametrize(
    "stream_error",
    [RuntimeError("upstream stream failed"), asyncio.CancelledError()],
)
@pytest.mark.asyncio
async def test_sse_owner_closes_upstream_once_and_preserves_stream_errors(stream_error):
    stream = _AsyncChunkStream(
        [_chunk(Delta(role="assistant", content="Started."))],
        error=stream_error,
    )
    iterator = KimiCodexResponsesStreamingIterator(
        model="kimi_code/k3",
        litellm_custom_stream_wrapper=stream,
        request_input="Generate text.",
        responses_api_request={},
        custom_llm_provider="kimi_code",
    )
    sse_stream = _responses_sse_from_iterator(iterator)

    with pytest.raises(type(stream_error)) as exc_info:
        async for _ in sse_stream:
            pass

    assert exc_info.value is stream_error
    assert stream.close_count == 1
