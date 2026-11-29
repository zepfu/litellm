from unittest.mock import MagicMock

import pytest

from litellm.llms.kimi_code.adapters.responses_streaming import (
    KimiCodexResponsesStreamingIterator,
)
from litellm.types.llms.openai import ResponsesAPIStreamEvents
from litellm.types.utils import Delta, ModelResponseStream, StreamingChoices


class _AsyncChunkStream:
    def __init__(self, chunks):
        self._chunks = iter(chunks)
        self.logging_obj = MagicMock()

    async def __anext__(self):
        try:
            return next(self._chunks)
        except StopIteration:
            raise StopAsyncIteration


def _chunk(delta: Delta, *, finish_reason=None) -> ModelResponseStream:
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
    )


@pytest.mark.asyncio
async def test_same_turn_text_chunk_precedes_deferred_kimi_tool_calls():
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
            _chunk(Delta(role="assistant"), finish_reason="tool_calls"),
        ]
    )
    iterator = KimiCodexResponsesStreamingIterator(
        model="kimi_code/k3",
        litellm_custom_stream_wrapper=stream,
        request_input="Inspect and act.",
        responses_api_request={},
        custom_llm_provider="kimi_code",
    )

    events = []
    while True:
        try:
            events.append(await iterator.__anext__())
        except StopAsyncIteration:
            break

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
    assert arguments_done == {2: '{"a":1}', 3: '{"b":2}'}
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
