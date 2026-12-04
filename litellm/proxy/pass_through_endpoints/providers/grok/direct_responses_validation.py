"""Post-upstream literal tool-call validation for direct `/grok/v1/responses`.

Reuses Grok Composer repair. Direct Grok is not alias routing: malformed
literal tool text is a retryable 502 with content-free intake and no Redis
cooldown.

Streaming repair is bounded best-effort for `Tool label:` blocks: a marker
inside the peek window repairs; the collection ceiling rejects a marked
stream that never completes inside the bound.

Printed angle-bracket tool stanzas with a standalone `<tool_call>` line
followed by a tool-like invocation or named parameter tag are withheld at every
stream position. A match in bounded prefetch returns a typed 502 before
handoff; a later match closes the stream with a structured `response.failed`
terminal. Neither path forwards the stanza or a successful terminal.
"""

from __future__ import annotations

import json
import re
from typing import Any, AsyncIterator, Optional

from fastapi import Response
from fastapi.responses import StreamingResponse

from litellm._logging import verbose_proxy_logger
from litellm.integrations.aawm_agent_quality_rules import (
    is_malformed_grok_literal_tool_label_transcript_text,
)
from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.repetitive_output import (
    _STREAM_CLEANUP_ATTR,
    _close_stream_resource,
    _encode_sse_block,
    extract_visible_text_from_responses_event,
    inherit_or_wrap_passthrough_streaming_response,
    _parse_sse_event_block,
)
from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.sse import (
    _ensure_responses_sse_sequence_number,
    _iter_sse_event_blocks_with_separator,
    _serialize_responses_adapter_response,
)
from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime.openai_responses_events import (
    responses_event_pipeline_from_response,
)
from litellm.types.passthrough_endpoints.pass_through_endpoints import EndpointType
from litellm.llms.anthropic.experimental_pass_through.providers.grok import (
    composer_repair,
)
from litellm.llms.anthropic.experimental_pass_through.providers.grok.side_channel import (
    _normalize_grok_endpoint_path,
)
from litellm.proxy._types import ProxyException
from litellm.proxy.aawm_runtime_error_logging import (
    schedule_persist_malformed_tool_call_detection,
)

DIRECT_GROK_RESPONSES_ADAPTER = "direct_grok_responses"
DIRECT_GROK_RESPONSES_ADAPTER_LABEL = "Direct Grok Responses"
_LITERAL_TOOL_LABEL_LINE_RE = re.compile(r"(?im)^Tool label:\s*\S")
_ANGLE_BRACKET_TOOL_CALL_OPENER = "<tool_call>"
_ANGLE_BRACKET_PARAMETER_TAG_RE = re.compile(
    r"<parameter\s+name\s*=\s*(['\"])[^'\"]+\1[^>]*>",
    re.IGNORECASE,
)
_ANGLE_BRACKET_PARAMETER_TAG_PREFIX = "<parameter"
_ANGLE_BRACKET_ARGUMENT_ASSIGNMENT_PREFIX_RE = re.compile(
    r"\s*[A-Za-z_][A-Za-z0-9_]*\s*="
)
_MALFORMED_TOOL_CALL_ERROR_CODE = "aawm_auto_agent_malformed_tool_call_text"
_MALFORMED_TOOL_CALL_FAILURE_KIND = "malformed_tool_call"


def _passthrough_host() -> Any:
    from litellm.proxy.pass_through_endpoints import llm_passthrough_endpoints as lpe

    return lpe


def is_direct_grok_json_responses_endpoint(endpoint: str) -> bool:
    path = _normalize_grok_endpoint_path(endpoint)
    return path == "/responses" or path.startswith("/responses/")


def should_validate_direct_grok_responses(
    *,
    endpoint: str,
    request: Any,
    raw_body_passthrough: bool,
    request_body: Any,
) -> bool:
    if raw_body_passthrough:
        return False
    method = str(getattr(request, "method", "") or "").upper()
    if method not in {"POST", "PUT", "PATCH"}:
        return False
    if not isinstance(request_body, dict):
        return False
    return is_direct_grok_json_responses_endpoint(endpoint)


def _chunk_size(chunk: object) -> int:
    if isinstance(chunk, (bytes, bytearray)):
        return len(chunk)
    return len(str(chunk).encode("utf-8", errors="replace"))


def _decode_stream_chunks(chunks: list[Any]) -> str:
    parts: list[str] = []
    for chunk in chunks:
        if isinstance(chunk, bytes):
            parts.append(chunk.decode("utf-8", errors="replace"))
        elif isinstance(chunk, str):
            parts.append(chunk)
        else:
            parts.append(str(chunk))
    return "".join(parts)


def _response_body_output_text(response_body: dict[str, Any]) -> str:
    output = response_body.get("output")
    if not isinstance(output, list):
        return ""
    parts: list[str] = []
    for item in output:
        if not isinstance(item, dict) or item.get("type") != "message":
            continue
        content = item.get("content")
        if isinstance(content, str):
            parts.append(content)
            continue
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") not in {"text", "output_text"}:
                continue
            text = part.get("text")
            if isinstance(text, str):
                parts.append(text)
    return "\n".join(parts)


def _iter_sse_event_payloads(rendered: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line in rendered.splitlines():
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            events.append(parsed)
    return events


def _text_has_literal_tool_label_marker(text: str) -> bool:
    if not isinstance(text, str) or not text.strip():
        return False
    if is_malformed_grok_literal_tool_label_transcript_text(text):
        return True
    return _LITERAL_TOOL_LABEL_LINE_RE.search(text) is not None


def _buffered_sse_has_literal_tool_label_marker(chunks: list[Any]) -> bool:
    rendered = _decode_stream_chunks(chunks)
    if "Tool label:" not in rendered:
        return False
    texts: list[str] = []
    for event in _iter_sse_event_payloads(rendered):
        delta = event.get("delta")
        if isinstance(delta, str):
            texts.append(delta)
        text = event.get("text")
        if isinstance(text, str):
            texts.append(text)
        response = event.get("response")
        if isinstance(response, dict):
            texts.append(_response_body_output_text(response))
    assembled = "".join(texts)
    if assembled:
        return _text_has_literal_tool_label_marker(assembled)
    return True


class _StandaloneToolCallOpenerScanner:
    """Recognize a standalone opener only when followed by tool-like syntax."""

    def __init__(self) -> None:
        self._line_has_only_horizontal_whitespace = True
        self._candidate = ""
        self._awaiting_signature = False
        self._signature_kind = ""
        self._signature_text = ""

    @property
    def pending(self) -> bool:
        return bool(self._candidate) or self._awaiting_signature

    def _reset_signature(self) -> None:
        self._awaiting_signature = False
        self._signature_kind = ""
        self._signature_text = ""

    def _parameter_tag_can_match(self) -> bool:
        candidate = self._signature_text.lower()
        prefix = _ANGLE_BRACKET_PARAMETER_TAG_PREFIX
        if len(candidate) <= len(prefix):
            return prefix.startswith(candidate)
        return candidate.startswith(prefix) and candidate[len(prefix)].isspace()

    def feed(self, text: str) -> bool:
        if not isinstance(text, str) or not text:
            return False
        normalized = text.replace("\r\n", "\n").replace("\r", "\n")
        for character in normalized:
            if self._awaiting_signature:
                if not self._signature_kind:
                    if character in " \t":
                        continue
                    if character == "\n":
                        self._reset_signature()
                        self._line_has_only_horizontal_whitespace = True
                        continue
                    if character == "<":
                        self._signature_kind = "parameter"
                        self._signature_text = character
                        continue
                    if character.isalpha() or character == "_":
                        self._signature_kind = "invocation_name"
                        self._signature_text = character
                        continue
                    self._reset_signature()
                    self._line_has_only_horizontal_whitespace = False
                    continue

                if self._signature_kind == "invocation_name":
                    if character.isalnum() or character == "_":
                        self._signature_text += character
                        continue
                    if character == "(":
                        self._signature_kind = "invocation_arguments"
                        self._signature_text = ""
                        continue
                    self._reset_signature()
                    self._line_has_only_horizontal_whitespace = character == "\n"
                    continue

                if self._signature_kind == "invocation_arguments":
                    if character == "=":
                        self._signature_text += character
                        if _ANGLE_BRACKET_ARGUMENT_ASSIGNMENT_PREFIX_RE.fullmatch(
                            self._signature_text
                        ):
                            return True
                    elif character == ")":
                        self._signature_kind = "invocation_after_close"
                        self._signature_text = ""
                    elif character == ",":
                        self._signature_text = ""
                    elif character == "\n":
                        self._reset_signature()
                        self._line_has_only_horizontal_whitespace = True
                    else:
                        self._signature_text += character
                    continue

                if self._signature_kind == "invocation_after_close":
                    if character in " \t":
                        continue
                    if character == "=":
                        return True
                    self._reset_signature()
                    self._line_has_only_horizontal_whitespace = character == "\n"
                    continue

                if self._signature_kind == "parameter":
                    if character == "\n":
                        self._reset_signature()
                        self._line_has_only_horizontal_whitespace = True
                        continue
                    self._signature_text += character
                    if character == ">":
                        if _ANGLE_BRACKET_PARAMETER_TAG_RE.fullmatch(
                            self._signature_text
                        ):
                            return True
                        self._reset_signature()
                        self._line_has_only_horizontal_whitespace = False
                        continue
                    if not self._parameter_tag_can_match():
                        self._reset_signature()
                        self._line_has_only_horizontal_whitespace = False
                    continue

            if self._candidate == _ANGLE_BRACKET_TOOL_CALL_OPENER:
                if character in " \t":
                    continue
                if character == "\n":
                    self._candidate = ""
                    self._awaiting_signature = True
                    continue
                self._candidate = ""
                self._line_has_only_horizontal_whitespace = False
                continue

            if self._candidate:
                expected = _ANGLE_BRACKET_TOOL_CALL_OPENER[len(self._candidate)]
                if character == expected:
                    self._candidate += character
                    continue
                self._candidate = ""
                self._line_has_only_horizontal_whitespace = character == "\n"
                continue

            if self._line_has_only_horizontal_whitespace:
                if character in " \t":
                    continue
                if character == "<":
                    self._candidate = character
                    continue
            self._line_has_only_horizontal_whitespace = character == "\n"
        return False


def _response_snapshot_text(payload: Any) -> str:
    """Read final visible text from Responses item and terminal snapshots."""
    if not isinstance(payload, dict):
        return ""
    event_type = payload.get("type")
    if event_type == "response.output_text.done":
        text = payload.get("text")
        return text if isinstance(text, str) else ""
    if event_type in {
        "response.content_part.added",
        "response.content_part.done",
    }:
        part = payload.get("part")
        if isinstance(part, dict) and part.get("type") == "output_text":
            text = part.get("text")
            return text if isinstance(text, str) else ""
    if event_type == "response.output_item.done":
        item = payload.get("item")
        return _response_body_output_text({"output": [item]})
    if event_type in {"response.completed", "response.failed", "response.incomplete"}:
        response = payload.get("response")
        if isinstance(response, dict):
            return _response_body_output_text(response)
    return ""


def _contains_malformed_standalone_tool_stanza(text: str) -> bool:
    scanner = _StandaloneToolCallOpenerScanner()
    return scanner.feed(text)


def _scan_sse_block_for_malformed_tool_stanza(
    event_block: Any,
    scanner: _StandaloneToolCallOpenerScanner,
) -> tuple[bool, Optional[int]]:
    last_sequence_number: Optional[int] = None
    for event in _parse_sse_event_block(event_block):
        payload = getattr(event, "payload", None)
        if not isinstance(payload, dict):
            continue
        sequence_number = payload.get("sequence_number")
        if (
            isinstance(sequence_number, bool)
            or not isinstance(sequence_number, int)
            or sequence_number < 0
        ):
            sequence_number = getattr(event, "sequence_number", None)
        if (
            isinstance(sequence_number, int)
            and not isinstance(sequence_number, bool)
            and sequence_number >= 0
        ):
            last_sequence_number = max(
                last_sequence_number if last_sequence_number is not None else 0,
                sequence_number,
            )
        if payload.get("type") == "response.output_text.delta":
            delta = extract_visible_text_from_responses_event(payload)
            if delta and scanner.feed(delta):
                return True, last_sequence_number
        snapshot_text = _response_snapshot_text(payload)
        if snapshot_text and _contains_malformed_standalone_tool_stanza(
            snapshot_text
        ):
            return True, last_sequence_number
    return False, last_sequence_number


async def _iterate_sse_blocks(chunks: list[Any]) -> AsyncIterator[Any]:
    for chunk in chunks:
        yield chunk


async def _prefetched_stream_has_standalone_tool_call(
    chunks: list[Any],
) -> bool:
    scanner = _StandaloneToolCallOpenerScanner()
    async for event_block, _ in _iter_sse_event_blocks_with_separator(
        _iterate_sse_blocks(chunks)
    ):
        malformed, _ = _scan_sse_block_for_malformed_tool_stanza(
            event_block, scanner
        )
        if malformed:
            return True
    return False


def _build_angle_bracket_failed_terminal_chunks(
    *,
    request_body: Optional[dict[str, Any]],
    sequence_number: int,
    event_pipeline: Any,
) -> list[bytes]:
    """Build the structured failed terminal for a withheld opener after handoff."""
    from litellm.proxy.pass_through_endpoints.streaming_handler import (
        PassThroughStreamingHandler,
    )

    message = "Direct Grok Responses returned malformed literal tool-call text."
    failure_context = {
        "failure_kind": _MALFORMED_TOOL_CALL_FAILURE_KIND,
        "error_code": _MALFORMED_TOOL_CALL_ERROR_CODE,
        "error_message": message,
        "responses_api_terminal": True,
        "model": _adapter_model(request_body, {}),
        "terminal_error_payload": {
            "type": "invalid_request_error",
            "code": _MALFORMED_TOOL_CALL_ERROR_CODE,
            "failure_kind": _MALFORMED_TOOL_CALL_FAILURE_KIND,
            "message": message,
            "param": "model",
        },
    }
    chunks, payload = PassThroughStreamingHandler._build_post_first_byte_terminal_stream_chunks(
        endpoint_type=EndpointType.OPENAI,
        url_route="/grok/v1/responses",
        custom_llm_provider="xai",
        failure_context=failure_context,
    )
    _ensure_responses_sse_sequence_number(
        payload,
        sequence_number=sequence_number,
    )
    serialized = _serialize_responses_adapter_response(payload)
    chunks[0] = (
        "event: response.failed\ndata: " + serialized + "\n\n"
    ).encode("utf-8")
    return PassThroughStreamingHandler._attach_responses_terminal_events(
        chunks,
        event_pipeline=event_pipeline,
        event_type="response.failed",
        payload=payload,
    )


async def _iterate_with_angle_bracket_stanza_withhold(
    body_iterator: Any,
    *,
    request: Any,
    request_body: Optional[dict[str, Any]],
    endpoint: Optional[str],
    upstream_cleanup: Any,
    event_pipeline: Any,
) -> AsyncIterator[Any]:
    """Forward SSE while withholding only a possible standalone opener line."""
    sse_iter = _iter_sse_event_blocks_with_separator(body_iterator)
    scanner = _StandaloneToolCallOpenerScanner()
    pending: list[bytes] = []
    pending_bytes = 0
    last_sequence_number = 0
    closed_sse = False
    host = _passthrough_host()
    max_pending_blocks = host._AAWM_VALIDATE_RESPONSES_STREAM_MAX_BUFFERED_CHUNKS
    max_pending_bytes = host._AAWM_VALIDATE_RESPONSES_STREAM_MAX_BUFFERED_BYTES

    def _record_malformed_output() -> None:
        request_payload = {
            "status": "incomplete",
            "model": _adapter_model(request_body, {}),
            "output": [
                {
                    "type": "message",
                    "content": [
                        {
                            "type": "output_text",
                            "text": _ANGLE_BRACKET_TOOL_CALL_OPENER,
                        }
                    ],
                }
            ],
        }
        _schedule_direct_grok_malformed_tool_call_detection(
            response_body=request_payload,
            request=request,
            request_body=request_body,
            endpoint=endpoint,
        )

    def _failure_terminal() -> list[bytes]:
        _record_malformed_output()
        return _build_angle_bracket_failed_terminal_chunks(
            request_body=request_body,
            sequence_number=last_sequence_number + 1,
            event_pipeline=event_pipeline,
        )

    async def _close_stream_resources() -> None:
        nonlocal closed_sse
        if not closed_sse:
            closed_sse = True
            await _close_stream_resource(
                sse_iter,
                "Failed to close direct Grok SSE iterator",
            )
        await _close_stream_resource(
            body_iterator,
            "Failed to close direct Grok body iterator",
        )
        if upstream_cleanup is not None:
            try:
                await upstream_cleanup()
            except BaseException:
                verbose_proxy_logger.debug(
                    "Failed to close inherited direct Grok stream resources",
                    exc_info=True,
                )

    try:
        async for event_block, had_separator in sse_iter:
            encoded = _encode_sse_block(event_block, had_separator)
            pending.append(encoded)
            pending_bytes += len(encoded)
            malformed, block_sequence_number = (
                _scan_sse_block_for_malformed_tool_stanza(event_block, scanner)
            )
            if block_sequence_number is not None:
                last_sequence_number = max(
                    last_sequence_number,
                    block_sequence_number,
                )
            if malformed:
                for chunk in _failure_terminal():
                    yield chunk
                return
            if scanner.pending:
                if (
                    len(pending) > max_pending_blocks
                    or pending_bytes > max_pending_bytes
                ):
                    for chunk in _failure_terminal():
                        yield chunk
                    return
                continue
            for held_block in pending:
                yield held_block
            pending.clear()
            pending_bytes = 0
        # An incomplete opener or signature at EOF is ambiguous prose; flush
        # the bounded pending blocks unchanged.
        for held_block in pending:
            yield held_block
    finally:
        await _close_stream_resources()



def _with_angle_bracket_stanza_withhold(
    response: StreamingResponse,
    *,
    request: Any,
    request_body: Optional[dict[str, Any]],
    endpoint: Optional[str],
) -> StreamingResponse:
    """Bind the stanza withhold seam onto a peeked response.

    The peeked response already owns the inherited guard and cleanup
    callbacks. The seam closes the body iterator and inherited cleanup in
    its own ``finally``, and the new ``StreamingResponse`` inherits the
    response-level lifecycle so terminal selection, prefetch abort, and
    background ownership keep their existing owners.
    """
    original_iterator = response.body_iterator
    upstream_cleanup = getattr(response, _STREAM_CLEANUP_ATTR, None)
    seam_iterator = _iterate_with_angle_bracket_stanza_withhold(
        original_iterator,
        request=request,
        request_body=request_body,
        endpoint=endpoint,
        upstream_cleanup=upstream_cleanup,
        event_pipeline=responses_event_pipeline_from_response(response),
    )
    wrapped = StreamingResponse(
        seam_iterator,
        headers=_copy_headers_without_content_length(response.headers),
        status_code=response.status_code,
        media_type=response.media_type or "text/event-stream",
    )
    return inherit_or_wrap_passthrough_streaming_response(wrapped, source_response=response)


async def _close_peeked_response(response: StreamingResponse) -> None:
    await _close_stream_resource(
        response.body_iterator,
        "Failed to close prefetched direct Grok stream",
    )
    cleanup = getattr(response, _STREAM_CLEANUP_ATTR, None)
    if callable(cleanup):
        try:
            await cleanup()
        except BaseException:
            verbose_proxy_logger.debug(
                "Failed to close prefetched direct Grok stream resources",
                exc_info=True,
            )


def _decode_http_response_body(body: Any) -> str:
    host = _passthrough_host()
    decode = getattr(host, "_decode_http_response_body", None)
    if callable(decode):
        return decode(body)
    return bytes(body).decode("utf-8", errors="replace")


def _adapter_model(request_body: Optional[dict[str, Any]], response_body: dict[str, Any]) -> str:
    for source in (request_body, response_body):
        if not isinstance(source, dict):
            continue
        model = source.get("model")
        if isinstance(model, str) and model.strip():
            return model.strip()
    return "grok-build"


def _intake_context(
    *,
    host: Any,
    request: Any,
    request_body: Optional[dict[str, Any]],
    endpoint: Optional[str],
) -> dict[str, Any]:
    context = host._build_malformed_tool_call_intake_context(
        request,
        request_body,
        adapter=DIRECT_GROK_RESPONSES_ADAPTER,
        provider="xai",
        model_alias=(
            request_body.get("model")
            if isinstance(request_body, dict) and isinstance(request_body.get("model"), str)
            else None
        ),
    )
    context["redispatch_required"] = False
    context["terminal_outcome"] = "malformed_tool_call_rejected"
    context["fallback_result"] = "none"
    context["route_family"] = DIRECT_GROK_RESPONSES_ADAPTER
    if endpoint and not context.get("endpoint"):
        context["endpoint"] = endpoint
    advertised_tools = host._build_advertised_openai_function_tools_index(request_body)
    context["advertised_tool_count"] = len(advertised_tools)
    return context


def _raise_direct_grok_malformed_tool_call(
    *,
    response_body: dict[str, Any],
    request: Any,
    request_body: Optional[dict[str, Any]],
    endpoint: Optional[str] = None,
    stream_event_summaries: Optional[list[dict[str, Any]]] = None,
) -> None:
    adapter_model = _adapter_model(request_body, response_body)
    intake_context = _schedule_direct_grok_malformed_tool_call_detection(
        response_body=response_body,
        request=request,
        request_body=request_body,
        endpoint=endpoint,
        stream_event_summaries=stream_event_summaries,
    )
    diagnostic = {
        "adapter": DIRECT_GROK_RESPONSES_ADAPTER,
        "route": "direct_grok_responses",
        "adapter_model": adapter_model,
        "response_id": response_body.get("id"),
        "status": response_body.get("status"),
        "advertised_tool_count": intake_context.get("advertised_tool_count"),
    }
    if stream_event_summaries is not None:
        diagnostic["stream_events"] = stream_event_summaries
    exc = ProxyException(
        message="Direct Grok Responses returned malformed literal tool-call text.",
        type="invalid_request_error",
        param="model",
        code=502,
    )
    setattr(
        exc,
        "detail",
        {
            "error": {
                "message": exc.message,
                "code": _MALFORMED_TOOL_CALL_ERROR_CODE,
                "type": "invalid_request_error",
                "failure_kind": _MALFORMED_TOOL_CALL_FAILURE_KIND,
            },
            "failure_kind": _MALFORMED_TOOL_CALL_FAILURE_KIND,
            "diagnostic": diagnostic,
        },
    )
    raise exc


def _schedule_direct_grok_malformed_tool_call_detection(
    *,
    response_body: dict[str, Any],
    request: Any,
    request_body: Optional[dict[str, Any]],
    endpoint: Optional[str] = None,
    stream_event_summaries: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    host = _passthrough_host()
    adapter_model = _adapter_model(request_body, response_body)
    intake_context = _intake_context(
        host=host,
        request=request,
        request_body=request_body,
        endpoint=endpoint,
    )
    try:
        schedule_persist_malformed_tool_call_detection(
            response_body=response_body,
            adapter_model=adapter_model,
            adapter=DIRECT_GROK_RESPONSES_ADAPTER,
            adapter_label=DIRECT_GROK_RESPONSES_ADAPTER_LABEL,
            intake_context=intake_context,
            stream_event_summaries=stream_event_summaries,
        )
    except Exception:
        verbose_proxy_logger.exception(
            "Failed to schedule direct Grok malformed tool-call detection intake"
        )
    return intake_context


def _repair_or_reject_response_body(
    response_body: dict[str, Any],
    *,
    request: Any,
    request_body: Optional[dict[str, Any]],
    endpoint: Optional[str] = None,
    stream_event_summaries: Optional[list[dict[str, Any]]] = None,
) -> Optional[dict[str, Any]]:
    if _contains_malformed_standalone_tool_stanza(
        _response_body_output_text(response_body)
    ):
        _raise_direct_grok_malformed_tool_call(
            response_body=response_body,
            request=request,
            request_body=request_body,
            endpoint=endpoint,
            stream_event_summaries=stream_event_summaries,
        )
    host = _passthrough_host()
    runtime = host._get_anthropic_grok_composer_repair_runtime()
    repaired_body = composer_repair.try_repair_literal_tool_call_response_body(
        runtime,
        response_body,
        request_body=request_body,
    )
    if isinstance(repaired_body, dict):
        return repaired_body
    if composer_repair.response_body_has_structured_tool_calls(response_body):
        return None
    if host._is_codex_auto_agent_malformed_tool_call_text_output(
        response_body
    ) or composer_repair.response_body_has_literal_tool_label_blocks(
        runtime, response_body
    ):
        _raise_direct_grok_malformed_tool_call(
            response_body=response_body,
            request=request,
            request_body=request_body,
            endpoint=endpoint,
            stream_event_summaries=stream_event_summaries,
        )
    return None


def _copy_headers_without_content_length(headers: Any) -> dict[str, Any]:
    copied = dict(headers or {})
    for name in list(copied):
        if str(name).lower() == "content-length":
            copied.pop(name, None)
    return copied


class _ReplayAsyncIterator:
    """Replay buffered chunks while allowing stream metadata to be attached."""

    def __init__(self, chunks: list[Any]) -> None:
        self._chunks = iter(chunks)
        self._closed = False

    def __aiter__(self) -> "_ReplayAsyncIterator":
        return self

    async def __anext__(self) -> Any:
        if self._closed:
            raise StopAsyncIteration
        try:
            return next(self._chunks)
        except StopIteration:
            self._closed = True
            raise StopAsyncIteration from None

    async def aclose(self) -> None:
        self._closed = True


def _streaming_response_from_chunks(
    chunks: list[Any],
    *,
    response: StreamingResponse,
) -> StreamingResponse:
    return StreamingResponse(
        _ReplayAsyncIterator(chunks),
        headers=_copy_headers_without_content_length(response.headers),
        status_code=response.status_code,
        media_type=response.media_type or "text/event-stream",
    )


async def _extend_marked_stream_until_exhausted_or_ceiling(
    peek: Any,
    *,
    max_chunks: int,
    max_bytes: int,
) -> Optional[list[Any]]:
    chunks = list(peek.buffered_chunks)
    nbytes = peek.buffered_bytes
    skip = len(peek.buffered_chunks)
    seen = 0
    async for chunk in peek.response.body_iterator:
        if seen < skip:
            seen += 1
            continue
        size = _chunk_size(chunk)
        if len(chunks) >= max_chunks or nbytes + size > max_bytes:
            return None
        chunks.append(chunk)
        nbytes += size
    return chunks


async def _validate_direct_grok_streaming_response(
    response: StreamingResponse,
    *,
    request: Any,
    request_body: Optional[dict[str, Any]],
    endpoint: Optional[str] = None,
) -> StreamingResponse:
    """Bound-peek direct Grok SSE and repair literal tool-call text.

    Marker inside the peek window: collect to the ceiling, repair, re-emit.
    Marker after the peek window: forwarded lazily through the angle-bracket
    stanza withhold seam, which fails closed at any stream position.
    Collection ceiling: reject a marked stream that is still incomplete.
    """
    host = _passthrough_host()
    max_chunks = host._AAWM_VALIDATE_RESPONSES_STREAM_MAX_BUFFERED_CHUNKS
    max_bytes = host._AAWM_VALIDATE_RESPONSES_STREAM_MAX_BUFFERED_BYTES
    peek = await host._aawm_alias_streaming.peek_streaming_response(
        response,
        max_chunks=max_chunks,
        max_bytes=max_bytes,
        terminalizer=host._aawm_alias_streaming._get_stream_timeout_terminalizer(
            response
        ),
    )
    if await _prefetched_stream_has_standalone_tool_call(peek.buffered_chunks):
        await _close_peeked_response(peek.response)
        _raise_direct_grok_malformed_tool_call(
            response_body={
                "status": "incomplete",
                "model": _adapter_model(request_body, {}),
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {
                                "type": "output_text",
                                "text": _ANGLE_BRACKET_TOOL_CALL_OPENER,
                            }
                        ],
                    }
                ],
            },
            request=request,
            request_body=request_body,
            endpoint=endpoint,
        )
    has_marker = _buffered_sse_has_literal_tool_label_marker(peek.buffered_chunks)
    if not has_marker:
        return _with_angle_bracket_stanza_withhold(
            peek.response,
            request=request,
            request_body=request_body,
            endpoint=endpoint,
        )

    collected_chunks: Optional[list[Any]]
    if peek.exhausted:
        collected_chunks = list(peek.buffered_chunks)
    elif peek.stop_reason in {"chunk_limit", "byte_limit"}:
        _raise_direct_grok_malformed_tool_call(
            response_body={
                "status": "incomplete",
                "model": _adapter_model(request_body, {}),
                "output": [],
            },
            request=request,
            request_body=request_body,
            endpoint=endpoint,
        )
        raise AssertionError("unreachable")
    else:
        collected_chunks = await _extend_marked_stream_until_exhausted_or_ceiling(
            peek,
            max_chunks=max_chunks,
            max_bytes=max_bytes,
        )
        if collected_chunks is None:
            _raise_direct_grok_malformed_tool_call(
                response_body={
                    "status": "incomplete",
                    "model": _adapter_model(request_body, {}),
                    "output": [],
                },
                request=request,
                request_body=request_body,
                endpoint=endpoint,
            )
            raise AssertionError("unreachable")

    replay = _streaming_response_from_chunks(collected_chunks, response=response)
    event_summaries: list[dict[str, Any]] = []
    try:
        response_body = await host._collect_responses_response_from_stream(
            replay,
            event_summaries=event_summaries,
        )
    except Exception:
        _raise_direct_grok_malformed_tool_call(
            response_body={
                "status": "incomplete",
                "model": _adapter_model(request_body, {}),
                "output": [],
            },
            request=request,
            request_body=request_body,
            endpoint=endpoint,
            stream_event_summaries=event_summaries or None,
        )
        raise AssertionError("unreachable")

    if not isinstance(response_body, dict):
        return _streaming_response_from_chunks(collected_chunks, response=response)

    repaired_body = _repair_or_reject_response_body(
        response_body,
        request=request,
        request_body=request_body,
        endpoint=endpoint,
        stream_event_summaries=event_summaries,
    )
    if repaired_body is None:
        return _streaming_response_from_chunks(collected_chunks, response=response)
    return StreamingResponse(
        host._responses_sse_from_repaired_response_body(repaired_body),
        headers=_copy_headers_without_content_length(response.headers),
        status_code=response.status_code,
        media_type=response.media_type or "text/event-stream",
    )


def _validate_direct_grok_json_response(
    response: Response,
    *,
    request: Any,
    request_body: Optional[dict[str, Any]],
    endpoint: Optional[str] = None,
) -> Response:
    try:
        response_body = json.loads(_decode_http_response_body(response.body))
    except Exception:
        return response
    if not isinstance(response_body, dict):
        return response
    repaired_body = _repair_or_reject_response_body(
        response_body,
        request=request,
        request_body=request_body,
        endpoint=endpoint,
    )
    if repaired_body is None:
        return response
    return Response(
        content=json.dumps(repaired_body),
        media_type=response.media_type or "application/json",
        status_code=response.status_code,
        headers=_copy_headers_without_content_length(response.headers),
    )


async def validate_direct_grok_responses_payload(
    response: Any,
    *,
    request: Any,
    request_body: Optional[dict[str, Any]] = None,
    endpoint: Optional[str] = None,
) -> Any:
    status_code = getattr(response, "status_code", None)
    try:
        if status_code is not None and int(status_code) >= 400:
            return response
    except (TypeError, ValueError):
        pass
    if isinstance(response, StreamingResponse):
        return await _validate_direct_grok_streaming_response(
            response,
            request=request,
            request_body=request_body,
            endpoint=endpoint,
        )
    if isinstance(response, Response):
        return _validate_direct_grok_json_response(
            response,
            request=request,
            request_body=request_body,
            endpoint=endpoint,
        )
    return response
