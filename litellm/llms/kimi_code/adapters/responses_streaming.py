"""Kimi Code streaming behavior for the Codex Responses adapter."""

from __future__ import annotations

from typing import Any

from litellm.responses.litellm_completion_transformation.streaming_iterator import (
    LiteLLMCompletionStreamingIterator,
)
from litellm.types.llms.openai import ResponsesAPIStreamEvents
from litellm.types.utils import ModelResponseStream


class KimiCodexResponsesStreamingIterator(LiteLLMCompletionStreamingIterator):
    """Keep Kimi assistant text ahead of same-turn function calls."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._kimi_codex_text_seen = False
        self._kimi_tool_name_by_call_id: dict[str, str] = {}
        self._kimi_provider_id_by_call_id: dict[str, str] = {}
        self._kimi_deferred_call_ids: set[str] = set()
        self._kimi_terminal_message_done_pending = False

    def _should_emit_pending_tool_events(self) -> bool:
        if self._kimi_terminal_message_done_pending:
            return self.sent_output_item_done_event
        return self._kimi_codex_text_seen

    def _should_emit_pending_tool_events_before_default_done_events(self) -> bool:
        return not self._message_output_item_added

    def _reindex_kimi_tool_events(self, *, first_index: int) -> None:
        call_ids = sorted(
            self._tool_output_index_by_call_id,
            key=self._tool_output_index_by_call_id.__getitem__,
        )
        index_map = {}
        for offset, call_id in enumerate(call_ids):
            old_index = self._tool_output_index_by_call_id[call_id]
            new_index = first_index + offset
            index_map[old_index] = new_index
            self._tool_output_index_by_call_id[call_id] = new_index

        for event in self._pending_tool_events:
            old_index = self._response_event_field(event, "output_index")
            if old_index in index_map:
                setattr(event, "output_index", index_map[old_index])

        self._next_tool_output_index = (
            max(self._tool_output_index_by_call_id.values()) + 1
            if call_ids
            else first_index
        )

    def _reserve_kimi_message_index(self) -> None:
        if self._message_output_index is None:
            self._message_output_index = (
                self._reasoning_output_index + 1
                if self._reasoning_output_index is not None
                else 0
            )
        self._reindex_kimi_tool_events(
            first_index=self._message_output_index + 1
        )

    def _get_or_assign_message_output_index(self) -> int:
        self._reserve_kimi_message_index()
        return super()._get_or_assign_message_output_index()

    def _get_or_assign_reasoning_output_index(self) -> int:
        if (
            self._reasoning_output_index is None
            and self._message_output_index is None
        ):
            self._reasoning_output_index = 0
            self._reindex_kimi_tool_events(first_index=1)
            return self._reasoning_output_index
        return super()._get_or_assign_reasoning_output_index()

    def _queue_tool_call_delta_events(self, tool_calls: object) -> None:
        if self._kimi_codex_text_seen:
            super()._queue_tool_call_delta_events(tool_calls)
            return

        pending_count = len(self._pending_tool_events)
        sequence_number = self._sequence_number
        super()._queue_tool_call_delta_events(tool_calls)

        if isinstance(tool_calls, list):
            for tool_call in tool_calls:
                index = self._normalize_tool_call_index(tool_call)
                call_id = (
                    tool_call.get("id")
                    if isinstance(tool_call, dict)
                    else getattr(tool_call, "id", None)
                )
                if not call_id and index is not None:
                    call_id = self._tool_call_id_by_index.get(index)
                if not call_id:
                    continue

                provider_id = str(call_id)
                _, resolved_call_id = self._resolve_tool_stream_identity(provider_id)
                self._kimi_provider_id_by_call_id[resolved_call_id] = provider_id
                if resolved_call_id in self._tool_args_by_call_id:
                    self._kimi_deferred_call_ids.add(resolved_call_id)

                function = (
                    tool_call.get("function")
                    if isinstance(tool_call, dict)
                    else getattr(tool_call, "function", None)
                )
                name = (
                    function.get("name")
                    if isinstance(function, dict)
                    else getattr(function, "name", None)
                )
                if name:
                    self._kimi_tool_name_by_call_id[resolved_call_id] = str(name)

        del self._pending_tool_events[pending_count:]
        self._sequence_number = sequence_number

    def _materialize_kimi_tool_events(self) -> None:
        for call_id in sorted(
            self._kimi_deferred_call_ids,
            key=self._tool_output_index_by_call_id.__getitem__,
        ):
            if call_id not in self._tool_args_by_call_id:
                continue
            arguments = self._tool_args_by_call_id.pop(call_id)
            provider_id = self._kimi_provider_id_by_call_id.get(call_id, call_id)
            call_index = next(
                (
                    index
                    for index, existing_id in self._tool_call_id_by_index.items()
                    if existing_id == provider_id
                ),
                None,
            )
            tool_call = {
                "id": provider_id,
                "function": {
                    "name": self._kimi_tool_name_by_call_id.get(call_id, ""),
                    "arguments": arguments,
                },
            }
            if call_index is not None:
                tool_call["index"] = call_index
            super()._queue_tool_call_delta_events([tool_call])
            self._kimi_deferred_call_ids.discard(call_id)

    def _queue_final_tool_call_done_events(self, litellm_complete_object) -> None:
        self._materialize_kimi_tool_events()
        super()._queue_final_tool_call_done_events(litellm_complete_object)
        if self._message_output_item_added:
            self._kimi_terminal_message_done_pending = True

    @staticmethod
    def _component_chunk(
        chunk: ModelResponseStream, component: str
    ) -> ModelResponseStream:
        projected = chunk.model_copy(deep=True)
        for choice in projected.choices:
            delta = choice.delta
            if component != "text":
                delta.content = None
            if component != "reasoning":
                if hasattr(delta, "reasoning_content"):
                    delta.reasoning_content = None
                if hasattr(delta, "thinking_blocks"):
                    delta.thinking_blocks = None
            if component != "tools":
                delta.tool_calls = None
                if hasattr(delta, "function_call"):
                    delta.function_call = None
        return projected

    def _ensure_output_item_for_chunk(self, chunk: ModelResponseStream) -> None:
        if not chunk.choices:
            super()._ensure_output_item_for_chunk(chunk)
            return

        delta = chunk.choices[0].delta
        has_reasoning = bool(
            getattr(delta, "reasoning_content", None)
            or getattr(delta, "thinking_blocks", None)
        )
        has_text = bool(getattr(delta, "content", None))

        if has_reasoning:
            super()._ensure_output_item_for_chunk(
                self._component_chunk(chunk, "reasoning")
            )
        if has_text:
            self._reserve_kimi_message_index()
            self._kimi_codex_text_seen = True
            if not has_reasoning:
                super()._ensure_output_item_for_chunk(
                    self._component_chunk(chunk, "text")
                )
        elif not has_reasoning:
            super()._ensure_output_item_for_chunk(chunk)

    @staticmethod
    def _is_tool_event(event: Any) -> bool:
        event_type = (
            event.get("type") if isinstance(event, dict) else getattr(event, "type", None)
        )
        if hasattr(event_type, "value"):
            event_type = event_type.value

        if event_type in {
            ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DELTA,
            ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DONE,
        }:
            return True
        if event_type not in {
            ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED,
            ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE,
        }:
            return False

        item = event.get("item") if isinstance(event, dict) else getattr(event, "item", None)
        item_type = item.get("type") if isinstance(item, dict) else getattr(item, "type", None)
        return item_type == "function_call"

    def _queue_kimi_response_event(self, event: Any) -> None:
        if self._is_tool_event(event):
            self._pending_tool_events.insert(0, event)
        else:
            self._pending_response_events.append(event)

    def _transform_chat_completion_chunk_to_response_api_chunk(
        self, chunk: ModelResponseStream
    ):
        if not chunk.choices:
            return super()._transform_chat_completion_chunk_to_response_api_chunk(chunk)

        delta = chunk.choices[0].delta
        components = []
        if (
            getattr(delta, "reasoning_content", None)
            or getattr(delta, "thinking_blocks", None)
        ):
            components.append("reasoning")
        if getattr(delta, "content", None):
            components.append("text")
        if getattr(delta, "tool_calls", None):
            components.append("tools")

        if len(components) <= 1:
            event = super()._transform_chat_completion_chunk_to_response_api_chunk(chunk)
            if event is not None:
                self._queue_kimi_response_event(event)
            if "text" in components:
                self._materialize_kimi_tool_events()
            return None

        for component in components:
            if component == "text" and "reasoning" in components:
                super()._ensure_output_item_for_chunk(
                    self._component_chunk(chunk, "text")
                )
            event = super()._transform_chat_completion_chunk_to_response_api_chunk(
                self._component_chunk(chunk, component)
            )
            if event is not None:
                self._queue_kimi_response_event(event)
            if component == "text":
                self._materialize_kimi_tool_events()
        return None

    def _should_propagate_stream_errors(self) -> bool:
        return True

    def _clear_kimi_pending_events(self) -> None:
        self._pending_response_events.clear()
        self._pending_tool_events.clear()
        self._tool_args_by_call_id.clear()
        self._tool_output_index_by_call_id.clear()
        self._tool_call_id_by_index.clear()
        self._tool_item_id_by_call_id.clear()
        self._kimi_tool_name_by_call_id.clear()
        self._kimi_provider_id_by_call_id.clear()
        self._kimi_deferred_call_ids.clear()
        self._kimi_terminal_message_done_pending = False
        self.collected_chat_completion_chunks.clear()
        self._accumulated_reasoning_content_parts.clear()
        self._kimi_codex_text_seen = False

    async def __anext__(self):
        try:
            return await super().__anext__()
        except StopAsyncIteration:
            raise
        except BaseException:
            self._clear_kimi_pending_events()
            raise

    def __next__(self):
        try:
            return super().__next__()
        except StopIteration:
            raise
        except BaseException:
            self._clear_kimi_pending_events()
            close = getattr(self.litellm_custom_stream_wrapper, "close", None)
            if callable(close):
                try:
                    close()
                except BaseException:
                    pass
            raise

    async def aclose(self) -> None:
        self._clear_kimi_pending_events()
