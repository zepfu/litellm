import hashlib
import time
import uuid
from typing import Any, Dict, List, Optional, Union, cast

import litellm
from litellm.main import stream_chunk_builder
from litellm.responses.litellm_completion_transformation.function_call_identity import (
    resolve_responses_function_call_identity,
)
from litellm.responses.litellm_completion_transformation.transformation import (
    LiteLLMCompletionResponsesConfig,
)
from litellm.responses.streaming_iterator import ResponsesAPIStreamingIterator
from litellm.responses.utils import ResponsesAPIRequestUtils
from litellm.types.llms.openai import (
    PART_UNION_TYPES,
    BaseLiteLLMOpenAIResponseObject,
    ContentPartAddedEvent,
    ContentPartDoneEvent,
    ContentPartDonePartOutputText,
    FunctionCallArgumentsDeltaEvent,
    FunctionCallArgumentsDoneEvent,
    OutputItemAddedEvent,
    OutputItemDoneEvent,
    OutputTextAnnotationAddedEvent,
    OutputTextDeltaEvent,
    OutputTextDoneEvent,
    ReasoningSummaryPartDoneEvent,
    ReasoningSummaryTextDeltaEvent,
    ReasoningSummaryTextDoneEvent,
    ResponseCompletedEvent,
    ResponseCreatedEvent,
    ResponseIncompleteEvent,
    ResponseInProgressEvent,
    ResponseInputParam,
    ResponsesAPIOptionalRequestParams,
    ResponsesAPIResponse,
    ResponsesAPIStreamEvents,
    ResponsesAPIStreamingResponse,
)
from litellm.types.utils import Delta as ChatCompletionDelta
from litellm.types.utils import (
    ModelResponse,
    ModelResponseStream,
    StreamingChoices,
    TextCompletionResponse,
)


class LiteLLMCompletionStreamingIterator(ResponsesAPIStreamingIterator):
    """
    Async iterator for processing streaming responses from the Responses API.
    """

    def __init__(
        self,
        model: str,
        litellm_custom_stream_wrapper: litellm.CustomStreamWrapper,
        request_input: Union[str, ResponseInputParam],
        responses_api_request: ResponsesAPIOptionalRequestParams,
        custom_llm_provider: Optional[str] = None,
        litellm_metadata: Optional[dict] = None,
    ):
        self.model: str = model
        self.litellm_custom_stream_wrapper: litellm.CustomStreamWrapper = (
            litellm_custom_stream_wrapper
        )
        self.request_input: Union[str, ResponseInputParam] = request_input
        self.responses_api_request: ResponsesAPIOptionalRequestParams = (
            responses_api_request
        )
        self.custom_llm_provider: Optional[str] = custom_llm_provider
        self.litellm_metadata: Optional[dict] = (
            litellm_metadata if isinstance(litellm_metadata, dict) else {}
        )
        # Store lightweight dict snapshots for stream_chunk_builder to reduce
        # repeated Pydantic attribute access in end-of-stream assembly.
        self.collected_chat_completion_chunks: List[Dict[str, Any]] = []
        self.finished: bool = False
        self.litellm_logging_obj = litellm_custom_stream_wrapper.logging_obj
        self.sent_response_created_event: bool = False
        self.sent_response_in_progress_event: bool = False
        self.sent_output_item_added_event: bool = False
        self.sent_content_part_added_event: bool = False
        self.sent_output_text_done_event: bool = False
        self.sent_output_content_part_done_event: bool = False
        self.sent_output_item_done_event: bool = False
        self.sent_annotation_events: bool = False
        self.litellm_model_response: Optional[
            Union[ModelResponse, TextCompletionResponse]
        ] = None
        self.final_text: str = ""
        self._cached_item_id: Optional[str] = None
        self._cached_response_id: Optional[str] = None
        self._pending_tool_events: List[BaseLiteLLMOpenAIResponseObject] = []
        self._tool_output_index_by_call_id: dict[str, int] = {}
        self._tool_args_by_call_id: dict[str, str] = {}
        self._tool_call_id_by_index: dict[int, str] = {}
        # Provider tool/call_id -> Responses function_call item id (fc_*).
        self._tool_item_id_by_call_id: dict[str, str] = {}
        self._ambiguous_tool_call_indexes: set[int] = set()
        self._next_tool_output_index: int = 0
        self._message_output_index: Optional[int] = None
        self._reasoning_output_index: Optional[int] = None
        self._message_output_item_added = False
        self._reasoning_output_item_added = False
        self._final_tool_events_queued: bool = False
        self._sequence_number: int = 0
        self._cached_reasoning_item_id: Optional[str] = None
        self._sent_reasoning_summary_text_done_event: bool = False
        self._sent_reasoning_summary_part_done_event: bool = False
        self._reasoning_summary_text: str = ""
        # -- GENERIC RESPONSE-EVENTS PENDING QUEUE as required by fix --
        self._pending_response_events: List[BaseLiteLLMOpenAIResponseObject] = []
        self._reasoning_active = False
        self._reasoning_done_emitted = False
        self._reasoning_item_id: Optional[str] = None
        self._accumulated_reasoning_content_parts: List[str] = []
        # Per-stream accumulation of provider_specific_fields from chat-completion
        # chunks (e.g. code_interpreter_results). Instance-local to avoid leakage.
        self._accumulated_provider_specific_fields: Dict[str, Any] = {}
        self._responses_stream_event_types: List[str] = []
        self._responses_stream_event_counts: Dict[str, int] = {}
        self._responses_stream_tool_state_by_call_id: Dict[str, Dict[str, Any]] = {}

    @staticmethod
    def _response_event_field(value: Any, field: str) -> Any:
        if isinstance(value, dict):
            return value.get(field)
        return getattr(value, field, None)

    def _response_stream_metadata_targets(self) -> List[dict]:
        targets: List[dict] = []
        if isinstance(self.litellm_metadata, dict):
            targets.append(self.litellm_metadata)

        model_call_details = getattr(
            self.litellm_logging_obj, "model_call_details", None
        )
        if isinstance(model_call_details, dict):
            litellm_params = model_call_details.get("litellm_params")
            if isinstance(litellm_params, dict):
                metadata = litellm_params.get("metadata")
                if isinstance(metadata, dict) and all(
                    metadata is not target for target in targets
                ):
                    targets.append(metadata)
        return targets

    def _record_response_stream_event(
        self,
        event: BaseLiteLLMOpenAIResponseObject,
    ) -> BaseLiteLLMOpenAIResponseObject:
        event_type = self._response_event_field(event, "type")
        if hasattr(event_type, "value"):
            event_type = event_type.value
        if not isinstance(event_type, str) or not event_type:
            return event

        if event_type not in self._responses_stream_event_types:
            self._responses_stream_event_types.append(event_type)
        self._responses_stream_event_counts[event_type] = (
            self._responses_stream_event_counts.get(event_type, 0) + 1
        )

        item = self._response_event_field(event, "item")
        item_type = self._response_event_field(item, "type")
        if item_type in {
            "function_call",
            "local_shell_call",
            "apply_patch_call",
            "custom_tool_call",
            "mcp_call",
        }:
            call_id = self._response_event_field(item, "call_id")
            item_id = self._response_event_field(item, "id")
            if not isinstance(call_id, str) or not call_id:
                call_id = item_id if isinstance(item_id, str) else None
            if isinstance(call_id, str) and call_id:
                # OPENAI-007 diagnostics: keep bounded provider call_id and the
                # generated/native fc_* item id. Never include arguments/content.
                if item_type == "function_call":
                    if not isinstance(item_id, str) or not item_id:
                        item_id, _ = self._resolve_tool_stream_identity(call_id)
                    else:
                        # Ensure stream maps stay consistent with emitted ids.
                        self._tool_item_id_by_call_id.setdefault(call_id, item_id)
                existing = self._responses_stream_tool_state_by_call_id.get(
                    call_id, {}
                )
                tool_name = self._response_event_field(item, "name")
                if not isinstance(tool_name, str) or not tool_name:
                    tool_name = str(item_type)
                arguments = self._response_event_field(item, "arguments")
                if not isinstance(arguments, str):
                    arguments = ""
                updated = {
                    "type": str(item_type),
                    "name": tool_name,
                    "call_id": call_id,
                    "arguments_compacted": True,
                    "arguments_hash": existing.get("arguments_hash"),
                    "arguments_size_bytes": existing.get(
                        "arguments_size_bytes", 0
                    ),
                }
                if item_type == "function_call" and isinstance(item_id, str) and item_id:
                    updated["id"] = item_id
                if arguments:
                    encoded_arguments = arguments.encode("utf-8")
                    updated["arguments_hash"] = hashlib.sha256(
                        encoded_arguments
                    ).hexdigest()
                    updated["arguments_size_bytes"] = len(encoded_arguments)
                self._responses_stream_tool_state_by_call_id[call_id] = updated

        tool_state = list(
            self._responses_stream_tool_state_by_call_id.values()
        )
        tool_names = [
            item["name"]
            for item in tool_state
            if isinstance(item.get("name"), str) and item.get("name")
        ]
        for metadata in self._response_stream_metadata_targets():
            metadata["responses_stream_event_types"] = list(
                self._responses_stream_event_types
            )
            metadata["responses_stream_event_counts"] = dict(
                self._responses_stream_event_counts
            )
            metadata["responses_stream_tool_call_count"] = len(tool_state)
            metadata["responses_stream_tool_names"] = tool_names
            metadata["responses_stream_tool_state"] = [
                dict(item) for item in tool_state
            ]
        return event

    def _get_or_assign_tool_output_index(self, call_id: str) -> int:
        existing = self._tool_output_index_by_call_id.get(call_id)
        if existing is not None:
            return existing
        used_indexes = {
            index
            for index in (
                self._message_output_index,
                self._reasoning_output_index,
                *self._tool_output_index_by_call_id.values(),
            )
            if index is not None
        }
        idx = self._next_tool_output_index
        while idx in used_indexes:
            idx += 1
        self._next_tool_output_index = idx + 1
        self._tool_output_index_by_call_id[call_id] = idx
        return idx

    def _get_or_assign_named_output_index(self, *, item_type: str) -> int:
        if item_type == "message" and self._message_output_index is not None:
            return self._message_output_index
        if item_type == "reasoning" and self._reasoning_output_index is not None:
            return self._reasoning_output_index

        used_indexes = set(self._tool_output_index_by_call_id.values())
        if self._message_output_index is not None:
            used_indexes.add(self._message_output_index)
        if self._reasoning_output_index is not None:
            used_indexes.add(self._reasoning_output_index)

        output_index = 0
        while output_index in used_indexes:
            output_index += 1
        if item_type == "message":
            self._message_output_index = output_index
        else:
            self._reasoning_output_index = output_index
        self._next_tool_output_index = max(
            self._next_tool_output_index,
            output_index + 1,
        )
        return output_index

    def _get_or_assign_message_output_index(self) -> int:
        return self._get_or_assign_named_output_index(item_type="message")

    def _get_or_assign_reasoning_output_index(self) -> int:
        return self._get_or_assign_named_output_index(item_type="reasoning")

    def _normalize_tool_call_index(self, tool_call: object) -> Optional[int]:
        idx_raw = (
            tool_call.get("index")
            if isinstance(tool_call, dict)
            else getattr(tool_call, "index", None)
        )
        if idx_raw is None:
            return None
        try:
            return int(idx_raw)
        except (TypeError, ValueError):
            return None

    def _is_reasoning_end(self, chunk):
        delta = chunk.choices[0].delta

        # if this indicates reasoning content, don't consider reasoning ended
        if hasattr(delta, "reasoning_content") and delta.reasoning_content:
            return False
        if hasattr(delta, "thinking_blocks") and delta.thinking_blocks:
            return False

        return (
            delta.content
            or delta.function_call
            or delta.tool_calls
            or chunk.choices[0].finish_reason is not None
        )

    def _resolve_tool_stream_identity(self, provider_tool_id: str) -> tuple[str, str]:
        """
        Resolve Responses item id + call_id for a streamed Chat Completions tool id.

        ``call_id`` remains the upstream provider id. ``item_id`` is a stable
        native-looking ``fc_*`` value for non-native provider ids, and is reused
        for output_item.added/done and function_call_arguments.* item_id fields.
        """
        existing = self._tool_item_id_by_call_id.get(provider_tool_id)
        if existing is not None:
            return existing, provider_tool_id
        item_id, call_id = resolve_responses_function_call_identity(provider_tool_id)
        if call_id:
            self._tool_item_id_by_call_id[call_id] = item_id
        return item_id, call_id

    def _queue_tool_call_delta_events(self, tool_calls: object) -> None:

        """
        Convert chat-completions streaming `tool_calls` deltas into Responses API streaming events.

        We emit:
        - response.output_item.added (function_call)
        - response.function_call_arguments.delta (split into smaller chunks to match OpenAI behavior)

        Note: Some providers (like Bedrock) send tool call arguments in one large chunk.
        We split these into smaller deltas to match OpenAI's token-by-token streaming behavior.
        """
        if not isinstance(tool_calls, list):
            return

        for tc in tool_calls:
            tc_index = self._normalize_tool_call_index(tc)
            call_id_raw = (
                tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)
            )
            call_id = ""

            if call_id_raw:
                call_id = str(call_id_raw)
                if tc_index is not None:
                    existing_call_id = self._tool_call_id_by_index.get(tc_index)
                    if existing_call_id is not None and existing_call_id != call_id:
                        # Reusing the same index for multiple call_ids is ambiguous for id-less deltas.
                        # Guard against silent misrouting by disabling index fallback for this index.
                        self._ambiguous_tool_call_indexes.add(tc_index)
                    self._tool_call_id_by_index[tc_index] = call_id
            elif tc_index is not None:
                if tc_index in self._ambiguous_tool_call_indexes:
                    continue
                mapped_call_id = self._tool_call_id_by_index.get(tc_index)
                if mapped_call_id:
                    call_id = mapped_call_id

            if not call_id:
                continue

            fn = (
                tc.get("function")
                if isinstance(tc, dict)
                else getattr(tc, "function", None)
            )
            fn_name = ""
            fn_args_delta = ""
            if isinstance(fn, dict):
                fn_name = str(fn.get("name") or "")
                fn_args_delta = str(fn.get("arguments") or "")
            else:
                fn_name = str(getattr(fn, "name", "") or "")
                fn_args_delta = str(getattr(fn, "arguments", "") or "")

            item_id, call_id = self._resolve_tool_stream_identity(call_id)
            output_index = self._get_or_assign_tool_output_index(call_id)

            if call_id not in self._tool_args_by_call_id:
                self._tool_args_by_call_id[call_id] = ""
                self._sequence_number += 1
                event = OutputItemAddedEvent(
                    type=ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED,
                    output_index=output_index,
                    item=BaseLiteLLMOpenAIResponseObject(
                        **{
                            "type": "function_call",
                            "id": item_id,
                            "call_id": call_id,
                            "name": fn_name,
                            "arguments": "",
                            "status": "in_progress",
                        }
                    ),
                )
                event.__dict__["sequence_number"] = self._sequence_number
                self._pending_tool_events.append(event)

            if fn_args_delta:
                self._tool_args_by_call_id[call_id] += fn_args_delta

                # Split large argument deltas into smaller chunks to match OpenAI's streaming behavior
                # This is especially important for providers like Bedrock that send complete arguments at once
                chunk_size = 10  # Match typical OpenAI delta size
                for i in range(0, len(fn_args_delta), chunk_size):
                    delta_chunk = fn_args_delta[i : i + chunk_size]
                    self._sequence_number += 1
                    delta_event: BaseLiteLLMOpenAIResponseObject = (
                        FunctionCallArgumentsDeltaEvent(
                            type=ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DELTA,
                            item_id=item_id,
                            output_index=output_index,
                            delta=delta_chunk,
                        )
                    )
                    # Add sequence_number as extra field (BaseLiteLLMOpenAIResponseObject allows extra fields)
                    delta_event.__dict__["sequence_number"] = self._sequence_number
                    self._pending_tool_events.append(delta_event)

    def _queue_final_tool_call_done_events(
        self, litellm_complete_object: ModelResponse
    ) -> None:
        """
        Ensure tool calls that were not streamed as deltas still get emitted before response.completed.
        """
        if self._final_tool_events_queued:
            return
        self._final_tool_events_queued = True

        try:
            message = litellm_complete_object.choices[0].message  # type: ignore
            tool_calls = getattr(message, "tool_calls", None)
        except Exception:
            tool_calls = None

        if not tool_calls or not isinstance(tool_calls, list):
            return

        for tc in tool_calls:
            call_id_raw = (
                tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)
            )
            if not call_id_raw:
                continue
            call_id = str(call_id_raw)
            item_id, call_id = self._resolve_tool_stream_identity(call_id)
            output_index = self._get_or_assign_tool_output_index(call_id)

            fn = (
                tc.get("function")
                if isinstance(tc, dict)
                else getattr(tc, "function", None)
            )
            fn_name = ""
            fn_args = ""
            if isinstance(fn, dict):
                fn_name = str(fn.get("name") or "")
                fn_args = str(fn.get("arguments") or "")
            else:
                fn_name = str(getattr(fn, "name", "") or "")
                fn_args = str(getattr(fn, "arguments", "") or "")

            # Track if this is a new tool call that wasn't streamed
            is_new_tool_call = call_id not in self._tool_args_by_call_id

            # If we never sent output_item.added for this call_id, emit it now.
            if is_new_tool_call:
                self._tool_args_by_call_id[call_id] = ""
                self._sequence_number += 1
                event = OutputItemAddedEvent(
                    type=ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED,
                    output_index=output_index,
                    item=BaseLiteLLMOpenAIResponseObject(
                        **{
                            "type": "function_call",
                            "id": item_id,
                            "call_id": call_id,
                            "name": fn_name,
                            "arguments": "",
                            "status": "in_progress",
                        }
                    ),
                )
                event.__dict__["sequence_number"] = self._sequence_number
                self._pending_tool_events.append(event)

            final_args = fn_args or self._tool_args_by_call_id.get(call_id, "")

            # Emit delta events for arguments that weren't streamed yet
            # This handles cases where Bedrock sends the complete tool call at the end
            already_streamed = self._tool_args_by_call_id.get(call_id, "")
            remaining_args = final_args[len(already_streamed) :] if final_args else ""

            if remaining_args:
                # Split into smaller chunks to match OpenAI's streaming behavior
                chunk_size = 10  # Match typical OpenAI delta size
                for i in range(0, len(remaining_args), chunk_size):
                    delta_chunk = remaining_args[i : i + chunk_size]
                    self._sequence_number += 1
                    delta_event = FunctionCallArgumentsDeltaEvent(
                        type=ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DELTA,
                        item_id=item_id,
                        output_index=output_index,
                        delta=delta_chunk,
                    )
                    delta_event.__dict__["sequence_number"] = self._sequence_number
                    self._pending_tool_events.append(delta_event)

            self._sequence_number += 1
            done_event = FunctionCallArgumentsDoneEvent(
                type=ResponsesAPIStreamEvents.FUNCTION_CALL_ARGUMENTS_DONE,
                item_id=item_id,
                output_index=output_index,
                arguments=final_args,
            )
            done_event.__dict__["sequence_number"] = self._sequence_number
            self._pending_tool_events.append(done_event)

            self._sequence_number += 1
            item_done_event = OutputItemDoneEvent(
                type=ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE,
                output_index=output_index,
                sequence_number=self._sequence_number,
                item=BaseLiteLLMOpenAIResponseObject(
                    **{
                        "type": "function_call",
                        "id": item_id,
                        "call_id": call_id,
                        "name": fn_name,
                        "arguments": final_args,
                        "status": "completed",
                    }
                ),
            )
            self._pending_tool_events.append(item_done_event)

    def _default_response_created_event_data(self) -> dict:
        # Use cached response ID if available, otherwise generate a new one
        if self._cached_response_id is None:
            self._cached_response_id = f"resp_{str(uuid.uuid4())}"

        response_created_event_data = {
            "id": self._cached_response_id,
            "object": "response",
            "created_at": int(time.time()),
            "status": "in_progress",
            "error": None,
            "incomplete_details": None,
            "instructions": self.responses_api_request.get("instructions", None),
            "max_output_tokens": None,
            "model": self.model,
            "output": [],
            "parallel_tool_calls": True,
            "previous_response_id": None,
            "reasoning": {"effort": None, "summary": None},
            "store": True,
        }
        if "temperature" in self.responses_api_request:
            response_created_event_data["temperature"] = self.responses_api_request[
                "temperature"
            ]
        if "text" in self.responses_api_request:
            response_created_event_data["text"] = self.responses_api_request["text"]
        if "tool_choice" in self.responses_api_request:
            # Transform tool_choice from dict format (e.g., {"type": "auto"}) to string format
            response_created_event_data["tool_choice"] = (
                LiteLLMCompletionResponsesConfig._transform_tool_choice(
                    self.responses_api_request["tool_choice"]
                )
                or "auto"
            )
        else:
            response_created_event_data["tool_choice"] = "auto"
        if "tools" in self.responses_api_request:
            response_created_event_data["tools"] = self.responses_api_request["tools"]
        else:
            response_created_event_data["tools"] = []
        if "top_p" in self.responses_api_request:
            response_created_event_data["top_p"] = self.responses_api_request["top_p"]
        else:
            response_created_event_data["top_p"] = 1.0
        if "truncation" in self.responses_api_request:
            response_created_event_data["truncation"] = self.responses_api_request[
                "truncation"
            ]
        if "user" in self.responses_api_request:
            response_created_event_data["user"] = self.responses_api_request["user"]
        if "metadata" in self.responses_api_request:
            response_created_event_data["metadata"] = self.responses_api_request[
                "metadata"
            ]
        # Encode the same way as response.completed so Ohmypi sees one identity.
        return ResponsesAPIRequestUtils._update_responses_api_response_id_with_model_id(
            responses_api_response=response_created_event_data,
            custom_llm_provider=self.custom_llm_provider,
            litellm_metadata=self.litellm_metadata,
        )

    def create_response_created_event(self) -> ResponseCreatedEvent:
        """
        data: {"type":"response.created","response":{"id":"resp_67c9fdcecf488190bdd9a0409de3a1ec07b8b0ad4e5eb654","object":"response","created_at":1741290958,"status":"in_progress","error":null,"incomplete_details":null,"instructions":"You are a helpful assistant.","max_output_tokens":null,"model":"gpt-4.1-2025-04-14","output":[],"parallel_tool_calls":true,"previous_response_id":null,"reasoning":{"effort":null,"summary":null},"store":true,"temperature":1.0,"text":{"format":{"type":"text"}},"tool_choice":"auto","tools":[],"top_p":1.0,"truncation":"disabled","usage":null,"user":null,"metadata":{}}}

        """
        response_created_event_data = self._default_response_created_event_data()
        self._sequence_number += 1
        event = ResponseCreatedEvent(
            type=ResponsesAPIStreamEvents.RESPONSE_CREATED,
            response=ResponsesAPIResponse(**response_created_event_data),
        )
        event.__dict__["sequence_number"] = self._sequence_number
        return event

    def create_response_in_progress_event(self) -> ResponseInProgressEvent:
        response_in_progress_event_data = self._default_response_created_event_data()
        response_in_progress_event_data["status"] = "in_progress"
        self._sequence_number += 1
        event = ResponseInProgressEvent(
            type=ResponsesAPIStreamEvents.RESPONSE_IN_PROGRESS,
            response=ResponsesAPIResponse(**response_in_progress_event_data),
        )
        event.__dict__["sequence_number"] = self._sequence_number
        return event

    def create_output_item_added_event(self) -> OutputItemAddedEvent:
        if self._cached_item_id is None:
            self._cached_item_id = f"msg_{str(uuid.uuid4())}"

        output_index = self._get_or_assign_message_output_index()
        self._sequence_number += 1
        event = OutputItemAddedEvent(
            type=ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED,
            output_index=output_index,
            item=BaseLiteLLMOpenAIResponseObject(
                **{
                    "id": self._cached_item_id,
                    "type": "message",
                    "status": "in_progress",
                    "role": "assistant",
                    "content": [],
                }
            ),
        )
        event.__dict__["sequence_number"] = self._sequence_number
        return event

    def create_content_part_added_event(self) -> ContentPartAddedEvent:
        if self._cached_item_id is None:
            self._cached_item_id = f"msg_{str(uuid.uuid4())}"

        output_index = self._get_or_assign_message_output_index()
        self._sequence_number += 1
        event = ContentPartAddedEvent(
            type=ResponsesAPIStreamEvents.CONTENT_PART_ADDED,
            item_id=self._cached_item_id,
            output_index=output_index,
            content_index=0,
            part=BaseLiteLLMOpenAIResponseObject(
                **{"type": "output_text", "text": "", "annotations": []}
            ),
        )
        event.__dict__["sequence_number"] = self._sequence_number
        return event

    @staticmethod
    def _copy_provider_field_value(value: Any) -> Any:
        """Copy mutable provider field values to avoid shared state.

        Lists of dicts (e.g. code_interpreter_results) copy each dict entry so
        downstream mutation of stamped ModelResponse fields cannot leak back
        into the iterator accumulator.
        """
        if isinstance(value, list):
            return [
                dict(item) if isinstance(item, dict) else item for item in value
            ]
        if isinstance(value, dict):
            return dict(value)
        return value

    @classmethod
    def _copy_provider_specific_fields(cls, fields: Dict[str, Any]) -> Dict[str, Any]:
        return {
            key: cls._copy_provider_field_value(value) for key, value in fields.items()
        }

    @staticmethod
    def _merge_list_provider_field_values(
        existing: List[Any], incoming: List[Any]
    ) -> List[Any]:
        """
        Merge list-valued provider_specific_fields without silent overwrite or
        duplicate growth.

        Providers may emit list fields either:
        - cumulatively (each chunk has the full list so far), or
        - incrementally (each chunk has only new items).

        Prefer the cumulative form when detectable; otherwise append only items
        not already present (equality-based) while preserving order.

        For list items that are dicts with a stable ``id`` key (e.g.
        ``code_interpreter_results``), merge by id with last-write-wins so later
        emissions can enrich earlier entries (container_id, outputs) without
        creating duplicates.
        """
        if not existing:
            return [
                dict(item) if isinstance(item, dict) else item for item in incoming
            ]
        if not incoming:
            return [
                dict(item) if isinstance(item, dict) else item for item in existing
            ]

        # Cumulative: incoming is existing plus zero-or-more suffix items.
        if len(incoming) >= len(existing) and incoming[: len(existing)] == existing:
            return [
                dict(item) if isinstance(item, dict) else item for item in incoming
            ]

        # Incoming is a prefix/subset of what we already have — keep existing.
        if len(existing) >= len(incoming) and existing[: len(incoming)] == incoming:
            return [
                dict(item) if isinstance(item, dict) else item for item in existing
            ]

        # Dict items with stable ids: last-write-wins per id, first-seen order.
        combined = list(existing) + list(incoming)
        if all(
            isinstance(item, dict) and item.get("id") not in (None, "")
            for item in combined
        ):
            by_id: Dict[str, Any] = {}
            order: List[str] = []
            for item in combined:
                item_id = str(item["id"])
                if item_id not in by_id:
                    order.append(item_id)
                by_id[item_id] = dict(item)
            return [by_id[item_id] for item_id in order]

        # Incremental: append only new items (preserve first-seen order).
        merged = [
            dict(item) if isinstance(item, dict) else item for item in existing
        ]
        for item in incoming:
            candidate = dict(item) if isinstance(item, dict) else item
            if candidate not in merged:
                merged.append(candidate)
        return merged

    def _merge_provider_specific_fields(self, src: dict) -> None:
        """
        Merge provider_specific_fields from one streaming chunk into the
        instance-local accumulator.

        Merge semantics:
        - Missing keys are added.
        - Scalar / non-list values use last-value-wins.
        - List values use cumulative-or-incremental merge that neither silently
          drops earlier items nor grows quadratically from repeated cumulative
          emissions.
        - Stored values are copied so callers cannot mutate accumulated state.
        """
        for key, val in src.items():
            if val is None:
                continue
            existing = self._accumulated_provider_specific_fields.get(key)
            if (
                existing is not None
                and isinstance(val, list)
                and isinstance(existing, list)
            ):
                self._accumulated_provider_specific_fields[key] = (
                    self._merge_list_provider_field_values(existing, val)
                )
            else:
                self._accumulated_provider_specific_fields[key] = (
                    self._copy_provider_field_value(val)
                )

    def _accumulate_provider_specific_fields_from_chunk(
        self, chunk: ModelResponseStream
    ) -> None:
        """Collect provider_specific_fields from chunk and delta surfaces."""
        for src in (
            getattr(chunk, "provider_specific_fields", None),
            getattr(
                chunk.choices[0].delta if chunk.choices else None,
                "provider_specific_fields",
                None,
            ),
        ):
            if src and isinstance(src, dict):
                self._merge_provider_specific_fields(src)

    def _merge_stamped_provider_fields(
        self, dest: Dict[str, Any], stamped: Dict[str, Any]
    ) -> None:
        """Merge stamped fields into dest without dropping ordered list values."""
        for key, val in stamped.items():
            if val is None:
                continue
            existing = dest.get(key)
            if (
                existing is not None
                and isinstance(val, list)
                and isinstance(existing, list)
            ):
                dest[key] = self._merge_list_provider_field_values(existing, val)
            else:
                dest[key] = self._copy_provider_field_value(val)

    def _stamp_accumulated_provider_specific_fields(
        self, response: ModelResponse
    ) -> None:
        """
        Attach stream-accumulated provider_specific_fields onto the aggregated
        ModelResponse used for the terminal response.completed event.

        Stamps both:
        - ``response._hidden_params["provider_specific_fields"]`` (generic
          passthrough + RR-063 streaming reconstruction path)
        - each choice message's ``provider_specific_fields`` (preferred
          non-streaming / message-level reconstruction surface)

        List-valued keys (notably ``code_interpreter_results``) are merged with
        the same ordered semantics as per-chunk accumulation so RR-063 receives
        a complete, ordered list even when intermediate stream_chunk_builder
        message fields only saw a partial last-value-wins view.
        """
        if not self._accumulated_provider_specific_fields:
            return

        stamped = self._copy_provider_specific_fields(
            self._accumulated_provider_specific_fields
        )

        if not hasattr(response, "_hidden_params") or response._hidden_params is None:
            response._hidden_params = {}
        hidden_psf = response._hidden_params.setdefault("provider_specific_fields", {})
        if not isinstance(hidden_psf, dict):
            hidden_psf = {}
            response._hidden_params["provider_specific_fields"] = hidden_psf
        self._merge_stamped_provider_fields(hidden_psf, stamped)

        for choice in getattr(response, "choices", None) or []:
            message = getattr(choice, "message", None)
            if message is None:
                continue
            existing_msg_psf = getattr(message, "provider_specific_fields", None)
            if not isinstance(existing_msg_psf, dict):
                existing_msg_psf = {}
            self._merge_stamped_provider_fields(existing_msg_psf, stamped)
            try:
                message.provider_specific_fields = existing_msg_psf
            except Exception:
                # Fall back to setattr for objects that store fields loosely.
                setattr(message, "provider_specific_fields", existing_msg_psf)

    def create_litellm_model_response(
        self,
    ) -> Optional[ModelResponse]:
        response = cast(
            Optional[ModelResponse],
            stream_chunk_builder(
                chunks=self.collected_chat_completion_chunks,
                logging_obj=self.litellm_logging_obj,
            ),
        )
        if response is not None:
            self._stamp_accumulated_provider_specific_fields(response)
        return response

    @staticmethod
    def _snapshot_chunk_for_stream_chunk_builder(
        chunk: ModelResponseStream,
    ) -> Dict[str, Any]:
        """
        Convert a streaming chunk into a plain dict for end-of-stream assembly.
        Keep _hidden_params so downstream usage/header behavior is preserved.
        """
        chunk_dict = chunk.model_dump()
        hidden_params = getattr(chunk, "_hidden_params", None)
        if hidden_params is not None:
            chunk_dict["_hidden_params"] = (
                dict(hidden_params)
                if isinstance(hidden_params, dict)
                else hidden_params
            )
        return chunk_dict

    def create_reasoning_summary_text_done_event(
        self,
        reasoning_item_id: str,
        reasoning_content: str,
        sequence_number: int,
    ) -> ReasoningSummaryTextDoneEvent:
        """
        Create response.reasoning_summary_text.done event.

        Example:
        {
            "type": "response.reasoning_summary_text.done",
            "item_id": "rs_0c5dae30e53172980069708ba2f59c8197b71ca9820edad07c",
            "output_index": 0,
            "sequence_number": 97,
            "summary_index": 0,
            "text": "**Clarifying the first humans**\n\nThe  I'm addressing the user's specific interest."
        }
        """
        return ReasoningSummaryTextDoneEvent(
            type=ResponsesAPIStreamEvents.REASONING_SUMMARY_TEXT_DONE,
            item_id=reasoning_item_id,
            output_index=self._get_or_assign_reasoning_output_index(),
            sequence_number=sequence_number,
            summary_index=0,
            text=reasoning_content,
        )

    def create_reasoning_summary_part_done_event(
        self,
        reasoning_item_id: str,
        reasoning_content: str,
        sequence_number: int,
    ) -> ReasoningSummaryPartDoneEvent:
        """
        Create response.reasoning_summary_part.done event.

        Example:
        {
            "type": "response.reasoning_summary_part.done",
            "item_id": "rs_0c5dae30e53172980069708ba2f59c8197b71ca9820edad07c",
            "output_index": 0,
            "part": {
                "type": "summary_text",
                "text": "**Clarifying the first humans**\n\nThe  earlier hominins. It feels important to ensure I'm addressing the user's specific interest."
            },
            "sequence_number": 98,
            "summary_index": 0
        }
        """
        return ReasoningSummaryPartDoneEvent(
            type=ResponsesAPIStreamEvents.REASONING_SUMMARY_PART_DONE,
            item_id=reasoning_item_id,
            output_index=self._get_or_assign_reasoning_output_index(),
            sequence_number=sequence_number,
            summary_index=0,
            part=BaseLiteLLMOpenAIResponseObject(
                **{
                    "type": "summary_text",
                    "text": reasoning_content,
                }
            ),
        )

    def create_output_text_done_event(
        self, litellm_complete_object: ModelResponse
    ) -> OutputTextDoneEvent:
        if self._cached_item_id is None:
            self._cached_item_id = f"msg_{str(uuid.uuid4())}"

        return OutputTextDoneEvent(
            type=ResponsesAPIStreamEvents.OUTPUT_TEXT_DONE,
            item_id=self._cached_item_id,
            output_index=self._get_or_assign_message_output_index(),
            content_index=0,
            text=getattr(litellm_complete_object.choices[0].message, "content", "")  # type: ignore
            or "",
        )

    def create_output_content_part_done_event(
        self, litellm_complete_object: ModelResponse
    ) -> ContentPartDoneEvent:
        if self._cached_item_id is None:
            self._cached_item_id = f"msg_{str(uuid.uuid4())}"

        text = getattr(litellm_complete_object.choices[0].message, "content", "") or ""  # type: ignore
        annotations = getattr(litellm_complete_object.choices[0].message, "annotations", None)  # type: ignore

        response_annotations = LiteLLMCompletionResponsesConfig._transform_chat_completion_annotations_to_response_output_annotations(
            annotations=annotations
        )
        part: Optional[PART_UNION_TYPES] = ContentPartDonePartOutputText(
            type="output_text",
            text=text,
            annotations=response_annotations,  # type: ignore
            logprobs=None,
        )

        return ContentPartDoneEvent(
            type=ResponsesAPIStreamEvents.CONTENT_PART_DONE,
            item_id=self._cached_item_id,
            output_index=self._get_or_assign_message_output_index(),
            content_index=0,
            part=part,
        )

    def create_output_item_done_event(
        self, litellm_complete_object: ModelResponse
    ) -> OutputItemDoneEvent:
        if self._cached_item_id is None:
            self._cached_item_id = f"msg_{str(uuid.uuid4())}"

        text = self.litellm_model_response.choices[0].message.content or ""  # type: ignore
        annotations = getattr(self.litellm_model_response.choices[0].message, "annotations", None)  # type: ignore

        response_annotations = LiteLLMCompletionResponsesConfig._transform_chat_completion_annotations_to_response_output_annotations(
            annotations=annotations
        )
        return OutputItemDoneEvent(
            type=ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE,
            output_index=self._get_or_assign_message_output_index(),
            sequence_number=1,
            item=BaseLiteLLMOpenAIResponseObject(
                **{
                    "id": self._cached_item_id,
                    "status": "completed",
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": text,
                            "annotations": response_annotations,
                        }
                    ],
                }
            ),
        )

    def create_reasoning_output_item_done_event(
        self,
        reasoning_item_id: str,
        reasoning_content: str,
        sequence_number: int,
    ) -> OutputItemDoneEvent:
        """
        Create response.output_item.done event for reasoning items.

        Example:
        {
            "type": "response.output_item.done",
            "output_index": 0,
            "sequence_number": 99,
            "item": {
                "id": "rs_0c5dae30e53172980069708ba2f59c8197b71ca9820edad07c",
                "type": "reasoning",
                "summary": [
                    {
                        "type": "summary_text",
                        "text": "**Clarifying the first humans**..."
                    }
                ]
            }
        }
        """
        return OutputItemDoneEvent(
            type=ResponsesAPIStreamEvents.OUTPUT_ITEM_DONE,
            output_index=self._get_or_assign_reasoning_output_index(),
            sequence_number=sequence_number,
            item=BaseLiteLLMOpenAIResponseObject(
                **{
                    "id": reasoning_item_id,
                    "type": "reasoning",
                    "summary": [
                        {
                            "type": "summary_text",
                            "text": reasoning_content,
                        }
                    ],
                }
            ),
        )

    def return_default_done_events(
        self, litellm_complete_object: ModelResponse
    ) -> Optional[BaseLiteLLMOpenAIResponseObject]:
        if not self._message_output_item_added:
            self.sent_output_text_done_event = True
            self.sent_output_content_part_done_event = True
            self.sent_output_item_done_event = True
            return None
        if self.sent_output_text_done_event is False:
            self.sent_output_text_done_event = True
            return self.create_output_text_done_event(litellm_complete_object)
        if self.sent_output_content_part_done_event is False:
            self.sent_output_content_part_done_event = True
            return self.create_output_content_part_done_event(litellm_complete_object)
        if self.sent_output_item_done_event is False:
            self.sent_output_item_done_event = True
            return self.create_output_item_done_event(litellm_complete_object)
        return None

    def return_default_initial_events(
        self,
    ) -> Optional[BaseLiteLLMOpenAIResponseObject]:
        if self.sent_response_created_event is False:
            self.sent_response_created_event = True
            return self.create_response_created_event()
        elif self.sent_response_in_progress_event is False:
            self.sent_response_in_progress_event = True
            return self.create_response_in_progress_event()
        return None

    def is_stream_finished(self) -> bool:
        if (
            self.sent_output_text_done_event is True
            and self.sent_output_content_part_done_event is True
            and self.sent_output_item_done_event is True
        ):
            return True
        return False

    def _minimal_terminal_model_response(self) -> ModelResponse:
        response_id = self._cached_response_id
        if not response_id:
            wrapper = self.litellm_custom_stream_wrapper
            response_id = getattr(wrapper, "id", None) or getattr(
                wrapper, "response_id", None
            )
        if not isinstance(response_id, str) or not response_id:
            response_id = f"resp_{uuid.uuid4()}"
        if self._cached_response_id is None:
            self._cached_response_id = response_id
        return ModelResponse(
            id=response_id,
            created=int(time.time()),
            model=self.model,
            choices=[],
        )

    def _should_propagate_stream_errors(self) -> bool:
        # The Cohere adapter has an outer SSE error owner; preserve failures for it
        # instead of converting them into a synthetic successful completion.
        return self.custom_llm_provider == "cohere"

    def _should_emit_pending_tool_events(self) -> bool:
        return True

    def _should_emit_pending_tool_events_before_default_done_events(self) -> bool:
        return True

    def _fallback_terminal_response_event(self) -> ResponseCompletedEvent:
        response_data = self._default_response_created_event_data()
        response_data["status"] = "completed"
        self.finished = True
        return ResponseCompletedEvent(
            type=ResponsesAPIStreamEvents.RESPONSE_COMPLETED,
            response=ResponsesAPIResponse(**response_data),
        )

    def _ensure_terminal_done_event(
        self, sync_mode: bool = True
    ) -> BaseLiteLLMOpenAIResponseObject:
        try:
            return self.common_done_event_logic(sync_mode=sync_mode)
        except Exception:
            if self._should_propagate_stream_errors():
                raise
            return self._fallback_terminal_response_event()

    def common_done_event_logic(
        self, sync_mode: bool = True
    ) -> BaseLiteLLMOpenAIResponseObject:
        # Ohmypi requires a terminal Responses event before the iterator ends.
        # Never raise StopIteration/StopAsyncIteration from this path.
        if not self.litellm_model_response or isinstance(
            self.litellm_model_response, TextCompletionResponse
        ):
            assembled = self.create_litellm_model_response()
            if assembled is not None:
                self.litellm_model_response = assembled
            elif not isinstance(self.litellm_model_response, ModelResponse):
                self.litellm_model_response = self._minimal_terminal_model_response()
        if isinstance(self.litellm_model_response, ModelResponse):
            # Queue any final tool events before closing the response items.
            self._queue_final_tool_call_done_events(self.litellm_model_response)
            if (
                self._pending_tool_events
                and self._should_emit_pending_tool_events_before_default_done_events()
            ):
                return self._pending_tool_events.pop(0)

            done_event = self.return_default_done_events(self.litellm_model_response)
            if done_event:
                return done_event

            if self._pending_tool_events:
                return self._pending_tool_events.pop(0)

            self.finished = self.is_stream_finished()
            response_terminal_event = self._emit_response_completed_event(
                self.litellm_model_response
            )
            if response_terminal_event is not None:
                self.finished = True
                return response_terminal_event

        fallback = self._fallback_terminal_response_event()
        self.finished = True
        return fallback

    def _queue_reasoning_done_events(self) -> None:
        if not self._reasoning_active or self._reasoning_done_emitted:
            return

        reasoning_content = "".join(self._accumulated_reasoning_content_parts)
        reasoning_item_id = (
            self._reasoning_item_id
            or self._cached_reasoning_item_id
            or f"rs_{uuid.uuid4()}"
        )
        self._sequence_number += 1
        text_done_event = self.create_reasoning_summary_text_done_event(
            reasoning_item_id=reasoning_item_id,
            reasoning_content=reasoning_content,
            sequence_number=self._sequence_number,
        )
        self._sequence_number += 1
        part_done_event = self.create_reasoning_summary_part_done_event(
            reasoning_item_id=reasoning_item_id,
            reasoning_content=reasoning_content,
            sequence_number=self._sequence_number,
        )
        self._sequence_number += 1
        output_item_done_event = self.create_reasoning_output_item_done_event(
            reasoning_item_id=reasoning_item_id,
            reasoning_content=reasoning_content,
            sequence_number=self._sequence_number,
        )
        self._pending_response_events.extend(
            [text_done_event, part_done_event, output_item_done_event]
        )
        self._reasoning_done_emitted = True
        self._reasoning_active = False

    def _ensure_output_item_for_chunk(self, chunk: ModelResponseStream) -> None:
        if not chunk.choices:
            return
        delta = chunk.choices[0].delta
        reasoning_content = getattr(delta, "reasoning_content", None)
        if reasoning_content:
            self._reasoning_active = True
            if not self._reasoning_output_item_added:
                self._cached_reasoning_item_id = (
                    self._cached_reasoning_item_id or f"rs_{uuid.uuid4()}"
                )
                self._reasoning_item_id = self._cached_reasoning_item_id
                self._sequence_number += 1
                event = OutputItemAddedEvent(
                    type=ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED,
                    output_index=self._get_or_assign_reasoning_output_index(),
                    item=BaseLiteLLMOpenAIResponseObject(
                        **{
                            "id": self._cached_reasoning_item_id,
                            "type": "reasoning",
                            "status": "in_progress",
                            "summary": None,
                        }
                    ),
                )
                event.__dict__["sequence_number"] = self._sequence_number
                self._pending_response_events.append(event)
                self._reasoning_output_item_added = True
                self.sent_output_item_added_event = True
            return

        if self._reasoning_active and self._is_reasoning_end(chunk):
            self._queue_reasoning_done_events()

        if getattr(delta, "tool_calls", None):
            return

        if not self._get_delta_string_from_streaming_choices(chunk.choices):
            return

        if self._message_output_item_added:
            return
        self._cached_item_id = self._cached_item_id or f"msg_{uuid.uuid4()}"
        self._sequence_number += 1
        event = OutputItemAddedEvent(
            type=ResponsesAPIStreamEvents.OUTPUT_ITEM_ADDED,
            output_index=self._get_or_assign_message_output_index(),
            item=BaseLiteLLMOpenAIResponseObject(
                **{
                    "id": self._cached_item_id,
                    "type": "message",
                    "role": "assistant",
                    "status": "in_progress",
                    "content": [],
                }
            ),
        )
        event.__dict__["sequence_number"] = self._sequence_number
        self._pending_response_events.append(event)
        self._message_output_item_added = True
        self.sent_output_item_added_event = True
        self.sent_content_part_added_event = True
        self._pending_response_events.append(
            self.create_content_part_added_event()
        )

    async def __anext__(
        self,
    ) -> Union[
        ResponsesAPIStreamingResponse,
        ResponseCompletedEvent,
        BaseLiteLLMOpenAIResponseObject,
    ]:
        try:
            while True:
                if self.finished is True:
                    raise StopAsyncIteration

                result = self.return_default_initial_events()
                if result:
                    return self._record_response_stream_event(result)
                # Emit any pending output_item or other response events before reading a new chunk
                if self._pending_response_events:
                    return self._record_response_stream_event(
                        self._pending_response_events.pop(0)
                    )
                # Emit any pending tool events before reading a new chunk
                if self._pending_tool_events and self._should_emit_pending_tool_events():
                    return self._record_response_stream_event(
                        self._pending_tool_events.pop(0)
                    )

                try:
                    chunk = await self.litellm_custom_stream_wrapper.__anext__()
                    if chunk is not None:
                        chunk = cast(ModelResponseStream, chunk)
                        self._accumulate_provider_specific_fields_from_chunk(chunk)
                        self.collected_chat_completion_chunks.append(
                            self._snapshot_chunk_for_stream_chunk_builder(chunk)
                        )
                        delta = chunk.choices[0].delta if chunk.choices else None
                        reasoning_content = (
                            getattr(delta, "reasoning_content", None)
                            if delta is not None
                            else None
                        )
                        if isinstance(reasoning_content, str) and reasoning_content:
                            self._accumulated_reasoning_content_parts.append(
                                reasoning_content
                            )
                        self._ensure_output_item_for_chunk(chunk)
                        response_api_chunk = (
                            self._transform_chat_completion_chunk_to_response_api_chunk(
                                chunk
                            )
                        )
                        if response_api_chunk:
                            self._pending_response_events.append(response_api_chunk)

                    if self._pending_response_events:
                        return self._record_response_stream_event(
                            self._pending_response_events.pop(0)
                        )

                except StopAsyncIteration:
                    return self._record_response_stream_event(
                        self._ensure_terminal_done_event(sync_mode=False)
                    )

        except StopAsyncIteration:
            if self.finished:
                raise
            return self._record_response_stream_event(
                self._ensure_terminal_done_event(sync_mode=False)
            )
        except Exception as e:
            if self._should_propagate_stream_errors():
                raise
            # After response.created, wrapper/transform errors must still
            # close Ohmypi with a terminal Responses event. Only re-raise
            # once finished so the next pull becomes StopAsyncIteration.
            if self.finished:
                raise e
            return self._record_response_stream_event(
                self._ensure_terminal_done_event(sync_mode=False)
            )

    def __iter__(self):
        return self

    def __next__(
        self,
    ) -> Union[
        ResponsesAPIStreamingResponse,
        ResponseCompletedEvent,
        BaseLiteLLMOpenAIResponseObject,
    ]:
        try:
            while True:
                if self.finished is True:
                    raise StopIteration
                result = self.return_default_initial_events()
                if result:
                    return self._record_response_stream_event(result)
                # Emit any pending output_item or other response events before reading a new chunk
                if self._pending_response_events:
                    return self._record_response_stream_event(
                        self._pending_response_events.pop(0)
                    )
                # Emit any pending tool events before reading a new chunk
                if self._pending_tool_events and self._should_emit_pending_tool_events():
                    return self._record_response_stream_event(
                        self._pending_tool_events.pop(0)
                    )
                try:
                    chunk = self.litellm_custom_stream_wrapper.__next__()
                    self._accumulate_provider_specific_fields_from_chunk(
                        cast(ModelResponseStream, chunk)
                    )
                    self.collected_chat_completion_chunks.append(
                        self._snapshot_chunk_for_stream_chunk_builder(
                            cast(ModelResponseStream, chunk)
                        )
                    )
                    delta = chunk.choices[0].delta if chunk.choices else None
                    reasoning_content = (
                        getattr(delta, "reasoning_content", None)
                        if delta is not None
                        else None
                    )
                    if isinstance(reasoning_content, str) and reasoning_content:
                        self._accumulated_reasoning_content_parts.append(
                            reasoning_content
                        )
                    self._ensure_output_item_for_chunk(chunk)
                    response_api_chunk = (
                        self._transform_chat_completion_chunk_to_response_api_chunk(
                            chunk
                        )
                    )
                    if self._pending_response_events:
                        if response_api_chunk:
                            self._pending_response_events.append(response_api_chunk)
                        return self._record_response_stream_event(
                            self._pending_response_events.pop(0)
                        )
                    if response_api_chunk:
                        return self._record_response_stream_event(
                            response_api_chunk
                        )
                    # Otherwise, loop to next chunk
                except StopIteration:
                    return self._record_response_stream_event(
                        self._ensure_terminal_done_event(sync_mode=True)
                    )
        except StopIteration:
            if self.finished:
                raise
            return self._record_response_stream_event(
                self._ensure_terminal_done_event(sync_mode=True)
            )
        except Exception as e:
            if self._should_propagate_stream_errors():
                raise
            if self.finished:
                raise e
            return self._record_response_stream_event(
                self._ensure_terminal_done_event(sync_mode=True)
            )

    def _transform_chat_completion_chunk_to_response_api_chunk(
        self, chunk: ModelResponseStream
    ) -> Optional[ResponsesAPIStreamingResponse]:
        """
        Transform a chat completion chunk to a response API chunk.

        This currently handles emitting the OutputTextDeltaEvent, which is used by other tools using the responses API
        and the ReasoningSummaryTextDeltaEvent, which is used by the responses API to emit reasoning content.
        It also handles emitting annotation.added events when annotations are detected in the chunk.
        """
        if self._cached_item_id is None and chunk.id:
            self._cached_item_id = chunk.id
        item_id = self._cached_item_id or chunk.id

        # Check if this chunk has annotations first (before processing text/reasoning)
        # This ensures we detect and queue annotation events from the annotation chunk
        if chunk.choices and hasattr(chunk.choices[0].delta, "annotations"):
            annotations = chunk.choices[0].delta.annotations
            if annotations and self.sent_annotation_events is False:
                self.sent_annotation_events = True
                # Store annotation events to emit them one by one
                if not hasattr(self, "_pending_annotation_events"):
                    response_annotations = LiteLLMCompletionResponsesConfig._transform_chat_completion_annotations_to_response_output_annotations(
                        annotations=annotations
                    )
                    self._pending_annotation_events = []
                    for idx, annotation in enumerate(response_annotations):
                        annotation_dict = (
                            annotation.model_dump()
                            if hasattr(annotation, "model_dump")
                            else dict(annotation)
                        )
                        event = OutputTextAnnotationAddedEvent(
                            type=ResponsesAPIStreamEvents.OUTPUT_TEXT_ANNOTATION_ADDED,
                            item_id=item_id,
                            output_index=self._get_or_assign_message_output_index(),
                            content_index=0,
                            annotation_index=idx,
                            annotation=annotation_dict,
                        )
                        self._pending_annotation_events.append(event)
        # Priority 1: Handle reasoning content (highest priority)
        if (
            chunk.choices
            and hasattr(chunk.choices[0].delta, "reasoning_content")
            and chunk.choices[0].delta.reasoning_content
        ):
            reasoning_content = chunk.choices[0].delta.reasoning_content

            return ReasoningSummaryTextDeltaEvent(
                type=ResponsesAPIStreamEvents.REASONING_SUMMARY_TEXT_DELTA,
                item_id=(
                    self._reasoning_item_id
                    or self._cached_reasoning_item_id
                    or f"rs_{hash(str(reasoning_content))}"
                ),
                output_index=self._get_or_assign_reasoning_output_index(),
                delta=reasoning_content,
            )

        # Priority 2: Handle text deltas
        delta_content = self._get_delta_string_from_streaming_choices(chunk.choices)
        if delta_content:
            self._sequence_number += 1
            text_delta_event = OutputTextDeltaEvent(
                type=ResponsesAPIStreamEvents.OUTPUT_TEXT_DELTA,
                item_id=item_id,
                output_index=self._get_or_assign_message_output_index(),
                content_index=0,
                delta=delta_content,
            )
            text_delta_event.__dict__["sequence_number"] = self._sequence_number
            return text_delta_event

        # Priority 3: Handle tool call deltas (if any) -> queue events and emit them
        # For each tool call delta, we emit events one at a time to match OpenAI's streaming behavior
        if (
            chunk.choices
            and hasattr(chunk.choices[0].delta, "tool_calls")
            and chunk.choices[0].delta.tool_calls
        ):
            self._queue_tool_call_delta_events(chunk.choices[0].delta.tool_calls)
            # Return one pending tool event at a time
            if self._pending_tool_events:
                return self._pending_tool_events.pop(0)

        # Priority 4: If we have pending annotation events, emit the next one
        # This happens when the current chunk has no text/reasoning content
        if (
            hasattr(self, "_pending_annotation_events")
            and self._pending_annotation_events
        ):
            event = self._pending_annotation_events.pop(0)
            return event

        # Priority 5: If we have pending tool events (from earlier chunk), emit the next one
        if self._pending_tool_events:
            return self._pending_tool_events.pop(0)

        return None

    def _get_delta_string_from_streaming_choices(
        self, choices: List[StreamingChoices]
    ) -> str:
        """
        Get the delta string from the streaming choices

        For now this collected the first choice's delta string.

        It's unclear how users expect litellm to translate multiple-choices-per-chunk to the responses API output.
        """
        if not choices:
            return ""
        choice = choices[0]
        chat_completion_delta: ChatCompletionDelta = choice.delta
        return chat_completion_delta.content or ""

    def _emit_response_completed_event(
        self, litellm_model_response: ModelResponse
    ) -> Optional[ResponsesAPIStreamingResponse]:
        try:
            if not litellm_model_response:
                return None
            # Add cost to usage object if include_cost_in_streaming_usage is True
            if (
                litellm.include_cost_in_streaming_usage
                and self.litellm_logging_obj is not None
            ):
                usage = getattr(litellm_model_response, "usage", None)
                if usage is not None:
                    setattr(
                        usage,
                        "cost",
                        self.litellm_logging_obj._response_cost_calculator(
                            result=litellm_model_response
                        ),
                    )

            # Transform the response
            responses_api_response = LiteLLMCompletionResponsesConfig.transform_chat_completion_response_to_responses_api_response(
                request_input=self.request_input,
                chat_completion_response=litellm_model_response,
                responses_api_request=self.responses_api_request,
            )

            if self._cached_reasoning_item_id:
                for item in responses_api_response.output:
                    if getattr(item, "type", None) == "reasoning":
                        item.id = self._cached_reasoning_item_id

            def terminal_output_order(item: Any) -> tuple[int, int]:
                item_type = getattr(item, "type", None)
                if item_type == "message":
                    return (0, self._get_or_assign_message_output_index())
                if item_type == "reasoning":
                    return (0, self._get_or_assign_reasoning_output_index())
                if item_type == "function_call":
                    return (
                        0,
                        self._get_or_assign_tool_output_index(item.call_id),
                    )
                if item_type == "code_interpreter_call":
                    index = self._tool_output_index_by_call_id.get(item.id)
                    if index is not None:
                        return (0, index)
                return (1, 0)

            # The converter groups by type; the wire indexes follow arrival order.
            responses_api_response.output.sort(key=terminal_output_order)

            # Use the cached response ID to ensure consistency across all events
            if self._cached_response_id:
                responses_api_response.id = self._cached_response_id

            # Encode the response ID to match non-streaming behavior
            encoded_response = ResponsesAPIRequestUtils._update_responses_api_response_id_with_model_id(
                responses_api_response=responses_api_response,
                custom_llm_provider=self.custom_llm_provider,
                litellm_metadata=self.litellm_metadata,
            )

            if encoded_response.status == "completed":
                return ResponseCompletedEvent(
                    type=ResponsesAPIStreamEvents.RESPONSE_COMPLETED,
                    response=encoded_response,
                )
            incomplete_details = encoded_response.incomplete_details
            incomplete_reason = (
                incomplete_details.get("reason")
                if isinstance(incomplete_details, dict)
                else getattr(incomplete_details, "reason", None)
            )
            if (
                encoded_response.status == "incomplete"
                and incomplete_reason == "max_output_tokens"
            ):
                return ResponseIncompleteEvent(
                    type=ResponsesAPIStreamEvents.RESPONSE_INCOMPLETE,
                    response=encoded_response,
                )
            return ResponseCompletedEvent(
                type=ResponsesAPIStreamEvents.RESPONSE_COMPLETED,
                response=encoded_response,
            )
        except Exception:
            if self._should_propagate_stream_errors():
                raise
            return None
