"""XAI-011: repair literal tool-call text on direct /grok/v1/responses."""

from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import Request, Response
from fastapi.responses import StreamingResponse
from starlette.datastructures import Headers, QueryParams

from litellm.proxy._types import ProxyException
from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
    grok_proxy_route,
)

# Reuse the D1-419 / D1-439 / D1-472 dump format from the Codex Grok native
# suite: bounded `Tool label:` / `Correlation ref:` / `Input payload:` blocks.
# Do not invent a second parser or a new transcript shape.


def _search_replace_tool_request_body() -> dict[str, Any]:
    return {
        "model": "grok-build",
        "input": "Apply the four advertised search_replace calls.",
        "stream": False,
        "tools": [
            {
                "type": "function",
                "name": "search_replace",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "file_path": {"type": "string"},
                        "old_string": {"type": "string"},
                        "new_string": {"type": "string"},
                    },
                    "required": ["file_path", "old_string", "new_string"],
                    "additionalProperties": False,
                },
            }
        ],
    }


def _search_replace_literal_blocks() -> tuple[str, list[str], list[dict[str, str]]]:
    payloads = [
        {
            "file_path": "/tmp/xai011_a.py",
            "old_string": "alpha",
            "new_string": "alpha-fixed",
        },
        {
            "file_path": "/tmp/xai011_b.py",
            "old_string": "beta",
            "new_string": "beta-fixed",
        },
        {
            "file_path": "/tmp/xai011_c.py",
            "old_string": "gamma",
            "new_string": "gamma-fixed",
        },
        {
            "file_path": "/tmp/xai011_d.py",
            "old_string": "delta",
            "new_string": "delta-fixed",
        },
    ]
    call_ids = [
        "call-xai011-search_replace-1",
        "call-xai011-search_replace-2",
        "call-xai011-search_replace-3",
        "call-xai011-search_replace-4",
    ]
    preface = "I'll update the four advertised files now."
    blocks = [preface]
    for call_id, payload in zip(call_ids, payloads):
        blocks.append(
            "Tool label: search_replace\n"
            f"Correlation ref: {call_id}\n"
            f"Input payload: {json.dumps(payload, ensure_ascii=False)}"
        )
    return "\n".join(blocks), call_ids, payloads


def _literal_tool_response_payload(literal_text: str) -> dict[str, Any]:
    return {
        "id": "resp_xai011_direct_grok",
        "object": "response",
        "status": "completed",
        "model": "grok-build",
        "output": [
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": literal_text}],
            }
        ],
    }


def _direct_grok_request(*, endpoint: str = "v1/responses") -> MagicMock:
    request = MagicMock(spec=Request)
    request.method = "POST"
    request.url = f"http://localhost:4000/grok/{endpoint}"
    request.headers = Headers(
        {
            "authorization": "Bearer oidc-token",
            "x-litellm-api-key": "litellm-test-key",
            "x-xai-token-auth": "xai-grok-cli",
            "x-grok-session-id": "session_xai011",
            "user-agent": "grok-shell/0.2.50",
            "content-type": "application/json",
        }
    )
    request.query_params = QueryParams({})
    request.cookies = {}
    return request


async def _invoke_direct_grok_responses(
    *,
    request_body: dict[str, Any],
    upstream_response: Any,
    endpoint: str = "v1/responses",
) -> Any:
    request = _direct_grok_request(endpoint=endpoint)
    with patch(
        "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.user_api_key_auth",
        AsyncMock(return_value=MagicMock()),
    ), patch(
        "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.get_request_body",
        AsyncMock(return_value=request_body),
    ), patch(
        "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints.pass_through_request",
        AsyncMock(return_value=upstream_response),
    ):
        return await grok_proxy_route(
            endpoint=endpoint,
            request=request,
            fastapi_response=MagicMock(spec=Response),
        )


def _function_calls(response_body: dict[str, Any]) -> list[dict[str, Any]]:
    output = response_body.get("output")
    if not isinstance(output, list):
        return []
    return [
        item
        for item in output
        if isinstance(item, dict) and item.get("type") == "function_call"
    ]


async def _collect_stream_text(response: StreamingResponse) -> str:
    chunks: list[str] = []
    async for chunk in response.body_iterator:
        if isinstance(chunk, bytes):
            chunks.append(chunk.decode("utf-8"))
        else:
            chunks.append(str(chunk))
    return "".join(chunks)


async def _wait_for_intake_records(tmp_path, *, timeout_s: float = 1.0) -> list[dict[str, Any]]:
    log_path = tmp_path / "malformed-error.jsonl"
    deadline = asyncio.get_running_loop().time() + timeout_s
    while asyncio.get_running_loop().time() < deadline:
        if log_path.exists():
            lines = [
                line
                for line in log_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            if lines:
                return [json.loads(line) for line in lines]
        await asyncio.sleep(0.01)
    raise AssertionError(f"malformed-error.jsonl was not written under {tmp_path}")


def _assert_malformed_reject(exc: ProxyException) -> None:
    assert str(exc.code) == "502"
    detail = exc.detail
    assert isinstance(detail, dict)
    error = detail.get("error")
    assert isinstance(error, dict)
    assert error["code"] == "aawm_auto_agent_malformed_tool_call_text"
    failure_kind = detail.get("failure_kind") or error.get("failure_kind")
    assert failure_kind == "malformed_tool_call"


def _enable_malformed_intake(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("LITELLM_AAWM_MALFORMED_ERROR_LOG_ENABLED", "1")
    monkeypatch.setenv("LITELLM_AAWM_ERROR_LOG_DIR", str(tmp_path))
    monkeypatch.setenv("LITELLM_AAWM_ERROR_LOG_ENV", "test")


@pytest.mark.asyncio
async def test_direct_grok_nonstream_repairs_four_advertised_search_replace_blocks():
    literal_text, call_ids, payloads = _search_replace_literal_blocks()
    upstream = Response(
        content=json.dumps(_literal_tool_response_payload(literal_text)),
        media_type="application/json",
    )

    response = await _invoke_direct_grok_responses(
        request_body=_search_replace_tool_request_body(),
        upstream_response=upstream,
    )

    assert isinstance(response, Response)
    assert not isinstance(response, StreamingResponse)
    repaired = json.loads(response.body)
    rendered = json.dumps(repaired)
    assert repaired["id"] == "resp_xai011_direct_grok"
    assert "I'll update the four advertised files now." in rendered
    assert "Tool label:" not in rendered
    assert "Input payload:" not in rendered
    function_calls = _function_calls(repaired)
    assert len(function_calls) == 4
    assert [item["name"] for item in function_calls] == ["search_replace"] * 4
    assert [item["call_id"] for item in function_calls] == call_ids
    assert [json.loads(item["arguments"]) for item in function_calls] == payloads


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("literal_text", "tools"),
    [
        (
            "Tool label: not_advertised_tool\n"
            "Correlation ref: call-xai011-unknown\n"
            'Input payload: {"file_path": "/tmp/x.py", "old_string": "a", "new_string": "b"}',
            _search_replace_tool_request_body()["tools"],
        ),
        (
            "Tool label: search_replace\n"
            "Correlation ref: call-xai011-invalid-json\n"
            'Input payload: {"file_path": "/tmp/x.py"',
            _search_replace_tool_request_body()["tools"],
        ),
        (
            "Tool label: search_replace\n"
            "Correlation ref: call-xai011-schema-invalid\n"
            'Input payload: {"file_path": "/tmp/x.py", "old_string": "a"}',
            _search_replace_tool_request_body()["tools"],
        ),
    ],
)
async def test_direct_grok_nonstream_malformed_literal_blocks_return_502_and_intake(
    monkeypatch,
    tmp_path,
    literal_text,
    tools,
):
    _enable_malformed_intake(monkeypatch, tmp_path)
    request_body = _search_replace_tool_request_body()
    request_body["tools"] = tools
    upstream = Response(
        content=json.dumps(_literal_tool_response_payload(literal_text)),
        media_type="application/json",
    )

    with pytest.raises(ProxyException) as exc_info:
        await _invoke_direct_grok_responses(
            request_body=request_body,
            upstream_response=upstream,
        )

    _assert_malformed_reject(exc_info.value)
    records = await _wait_for_intake_records(tmp_path)
    assert records
    record = records[0]
    assert record["failure_kind"] == "malformed_tool_call"
    assert record["error_code"] == "aawm_auto_agent_malformed_tool_call_text"
    assert record["adapter"] == "direct_grok_responses"
    assert record["terminal_outcome"] == "malformed_tool_call_rejected"
    assert record.get("redispatch_required") is False


@pytest.mark.asyncio
async def test_direct_grok_nonstream_context_note_history_dialect_repairs_advertised_tool():
    """Advertised Context-note dumps become launchable function_call items.

    Commit-era characterization expected 502 because repair skipped any
    Context-note line. Invert: /grok/v1/responses must repair an advertised
    tool dump into output[].type == function_call. Unknown-tool and
    invalid-JSON dumps stay 502.
    """
    from litellm.llms.anthropic.experimental_pass_through.providers.grok import (
        normalization,
    )

    history_block = normalization.format_function_call_input_message(
        {
            "name": "search_replace",
            "call_id": "call-c9d1aa12-e8c4-4c32-8e16-e7e3c8c9d0e4-0",
            "arguments": {
                "file_path": "/tmp/xai011_a.py",
                "old_string": "alpha",
                "new_string": "alpha-fixed",
            },
        }
    )
    literal_text = (
        "HEAD still has the dummy 5-byte Connect envelope. I'll inspect the file.\n"
        + history_block
    )
    request_body = _search_replace_tool_request_body()
    upstream = Response(
        content=json.dumps(_literal_tool_response_payload(literal_text)),
        media_type="application/json",
    )

    response = await _invoke_direct_grok_responses(
        request_body=request_body,
        upstream_response=upstream,
    )

    assert isinstance(response, Response)
    repaired = json.loads(response.body)
    rendered = json.dumps(repaired)
    assert "Tool label:" not in rendered
    assert "Input payload:" not in rendered
    function_calls = _function_calls(repaired)
    assert [item.get("type") for item in function_calls] == ["function_call"]
    assert function_calls[0]["name"] == "search_replace"
    assert function_calls[0]["call_id"] == (
        "call-c9d1aa12-e8c4-4c32-8e16-e7e3c8c9d0e4-0"
    )
    assert json.loads(function_calls[0]["arguments"]) == {
        "file_path": "/tmp/xai011_a.py",
        "old_string": "alpha",
        "new_string": "alpha-fixed",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "literal_text",
    [
        (
            "[Context note - prior assistant step; not an executable tool invocation]\n"
            "Tool label: not_advertised_tool\n"
            "Correlation ref: call-xai047-unknown\n"
            'Input payload: {"file_path": "/tmp/x.py", "old_string": "a", "new_string": "b"}'
        ),
        (
            "[Context note - prior assistant step; not an executable tool invocation]\n"
            "Tool label: search_replace\n"
            "Correlation ref: call-xai047-invalid-json\n"
            'Input payload: {"file_path": "/tmp/x.py"'
        ),
    ],
)
async def test_direct_grok_nonstream_context_note_unknown_or_invalid_dumps_return_502(
    monkeypatch,
    tmp_path,
    literal_text,
):
    _enable_malformed_intake(monkeypatch, tmp_path)
    upstream = Response(
        content=json.dumps(_literal_tool_response_payload(literal_text)),
        media_type="application/json",
    )

    with pytest.raises(ProxyException) as vis:
        await _invoke_direct_grok_responses(
            request_body=_search_replace_tool_request_body(),
            upstream_response=upstream,
        )

    _assert_malformed_reject(vis.value)
    records = await _wait_for_intake_records(tmp_path)
    assert records
    assert records[0]["adapter"] == "direct_grok_responses"
    assert records[0]["error_code"] == "aawm_auto_agent_malformed_tool_call_text"


@pytest.mark.asyncio
async def test_direct_grok_nonstream_quoted_tool_label_prose_without_payload_is_unchanged():
    prose = (
        'The docs may mention a "Tool label:" heading as an example, '
        "but this turn is ordinary assistant prose with no payload block."
    )
    payload = _literal_tool_response_payload(prose)
    upstream = Response(content=json.dumps(payload), media_type="application/json")

    response = await _invoke_direct_grok_responses(
        request_body=_search_replace_tool_request_body(),
        upstream_response=upstream,
    )

    assert isinstance(response, Response)
    assert json.loads(response.body) == payload
    assert response is upstream


@pytest.mark.asyncio
async def test_direct_grok_stream_without_literal_marker_forwards_original_sse():
    function_call = {
        "id": "fc_xai011_typed_read_file",
        "type": "function_call",
        "call_id": "call_xai011_typed_read_file",
        "name": "read_file",
        "arguments": '{"path":"/tmp/example"}',
        "status": "completed",
    }
    original_chunks = [
        (
            "event: response.output_text.delta\n"
            'data: {"type": "response.output_text.delta", "sequence_number": 1, "delta": "hello from grok"}\n\n'
        ).encode("utf-8"),
        (
            "event: response.output_item.done\n"
            "data: "
            + json.dumps(
                {
                    "type": "response.output_item.done",
                    "sequence_number": 2,
                    "output_index": 1,
                    "item": function_call,
                }
            )
            + "\n\n"
        ).encode("utf-8"),
        (
            "event: response.completed\n"
            "data: "
            + json.dumps(
                {
                    "type": "response.completed",
                    "sequence_number": 3,
                    "response": {
                        "id": "resp_xai011_stream_ok",
                        "status": "completed",
                        "output": [
                            {
                                "type": "message",
                                "role": "assistant",
                                "content": [
                                    {
                                        "type": "output_text",
                                        "text": "hello from grok",
                                    }
                                ],
                            },
                            function_call,
                        ],
                    },
                }
            )
            + "\n\n"
        ).encode("utf-8"),
    ]

    async def _chunks():
        for chunk in original_chunks:
            yield chunk

    upstream = StreamingResponse(_chunks(), media_type="text/event-stream")
    request_body = _search_replace_tool_request_body()
    request_body["stream"] = True

    response = await _invoke_direct_grok_responses(
        request_body=request_body,
        upstream_response=upstream,
    )

    assert isinstance(response, StreamingResponse)
    rendered = await _collect_stream_text(response)
    assert rendered == b"".join(original_chunks).decode("utf-8")
    assert "Tool label:" not in rendered
    assert '"type": "function_call"' in rendered


@pytest.mark.asyncio
async def test_direct_grok_stream_repairs_literal_marker_into_function_call_events():
    literal_text, call_ids, payloads = _search_replace_literal_blocks()
    response_body = _literal_tool_response_payload(literal_text)

    async def _chunks():
        yield (
            "event: response.completed\n"
            + "data: "
            + json.dumps({"type": "response.completed", "response": response_body})
            + "\n\n"
        ).encode("utf-8")

    upstream = StreamingResponse(_chunks(), media_type="text/event-stream")
    request_body = _search_replace_tool_request_body()
    request_body["stream"] = True

    response = await _invoke_direct_grok_responses(
        request_body=request_body,
        upstream_response=upstream,
    )

    assert isinstance(response, StreamingResponse)
    rendered = await _collect_stream_text(response)
    assert "Tool label:" not in rendered
    assert "Input payload:" not in rendered
    assert "event: response.output_item.added" in rendered
    assert '"type": "function_call"' in rendered
    assert '"name": "search_replace"' in rendered
    assert "event: response.function_call_arguments.done" in rendered
    assert "event: response.completed" in rendered
    completed_event = None
    for line in rendered.splitlines():
        if not line.startswith("data:"):
            continue
        try:
            event = json.loads(line.partition(":")[2].strip())
        except json.JSONDecodeError:
            continue
        if event.get("type") == "response.completed":
            completed_event = event
            break
    assert completed_event is not None
    function_calls = _function_calls(completed_event["response"])
    assert len(function_calls) == 4
    assert [item["call_id"] for item in function_calls] == call_ids
    assert [json.loads(item["arguments"]) for item in function_calls] == payloads
    assert "I'll update the four advertised files now." in json.dumps(
        completed_event["response"]
    )


@pytest.mark.asyncio
async def test_direct_grok_stream_incomplete_literal_marker_at_ceiling_returns_502(
    monkeypatch,
    tmp_path,
):
    from litellm.proxy.pass_through_endpoints import llm_passthrough_endpoints as lpe

    _enable_malformed_intake(monkeypatch, tmp_path)
    monkeypatch.setattr(lpe, "_AAWM_VALIDATE_RESPONSES_STREAM_MAX_BUFFERED_CHUNKS", 2)

    marker_chunk = (
        "event: response.output_text.delta\n"
        'data: {"type": "response.output_text.delta", '
        '"delta": "Tool label: search_replace\\nCorrelation ref: call-xai011-partial\\n"}\n\n'
    ).encode("utf-8")
    filler_chunk = (
        "event: response.output_text.delta\n"
        'data: {"type": "response.output_text.delta", "delta": "still generating"}\n\n'
    ).encode("utf-8")

    async def _chunks():
        yield marker_chunk
        for _ in range(6):
            yield filler_chunk

    upstream = StreamingResponse(_chunks(), media_type="text/event-stream")
    request_body = _search_replace_tool_request_body()
    request_body["stream"] = True

    with pytest.raises(ProxyException) as exc_info:
        response = await _invoke_direct_grok_responses(
            request_body=request_body,
            upstream_response=upstream,
        )
        if isinstance(response, StreamingResponse):
            await _collect_stream_text(response)

    _assert_malformed_reject(exc_info.value)
    records = await _wait_for_intake_records(tmp_path)
    assert records
    assert records[0]["failure_kind"] == "malformed_tool_call"
    assert records[0]["adapter"] == "direct_grok_responses"



def _response_delta_chunk(delta: str, *, sequence_number: int = 0) -> bytes:
    return (
        "event: response.output_text.delta\n"
        + "data: "
        + json.dumps(
            {
                "type": "response.output_text.delta",
                "sequence_number": sequence_number,
                "delta": delta,
            }
        )
        + "\n\n"
    ).encode("utf-8")


def _response_completed_chunk(text: str, *, sequence_number: int = 0) -> bytes:
    return (
        "event: response.completed\n"
        + "data: "
        + json.dumps(
            {
                "type": "response.completed",
                "sequence_number": sequence_number,
                "response": _literal_tool_response_payload(text),
            }
        )
        + "\n\n"
    ).encode("utf-8")


def _response_output_item_done_chunk(
    text: str, *, sequence_number: int = 0
) -> bytes:
    item = _literal_tool_response_payload(text)["output"][0]
    return (
        "event: response.output_item.done\n"
        + "data: "
        + json.dumps(
            {
                "type": "response.output_item.done",
                "sequence_number": sequence_number,
                "output_index": 0,
                "item": item,
            }
        )
        + "\n\n"
    ).encode("utf-8")


def _response_content_part_chunk(
    event_type: str,
    text: str,
    *,
    sequence_number: int,
) -> bytes:
    return (
        f"event: {event_type}\n"
        + "data: "
        + json.dumps(
            {
                "type": event_type,
                "sequence_number": sequence_number,
                "item_id": "msg_xai011_markup",
                "output_index": 0,
                "content_index": 0,
                "part": {"type": "output_text", "text": text},
            }
        )
        + "\n\n"
    ).encode("utf-8")


def _angle_bracket_tool_stanza(
    *, include_parameter_element: bool = False
) -> tuple[str, str]:
    preface = "I will inspect the fixture."
    lines = [preface, "<tool_call>"]
    if include_parameter_element:
        lines.append('<parameter name="query">fixture</parameter>')
    lines.extend(
        [
            "read_file(path=/tmp/example)",
            "grep(pattern)=fixture, path=/tmp/example",
        ]
    )
    return preface, "\n".join(lines)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "malformed_source",
    ["stream_delta", "output_item_snapshot", "terminal_snapshot"],
)
async def test_direct_grok_stream_angle_bracket_tool_stanza_rejects_before_handoff(
    monkeypatch,
    tmp_path,
    malformed_source,
):
    _enable_malformed_intake(monkeypatch, tmp_path)
    preface, malformed = _angle_bracket_tool_stanza(
        include_parameter_element=malformed_source == "output_item_snapshot"
    )
    if malformed_source == "stream_delta":
        split_at = len(preface) + 1 + len("<tool_")
        deltas = [malformed[:split_at], malformed[split_at:]]
    else:
        deltas = [f"{preface}\nSafe output."]

    async def _chunks():
        for index, delta in enumerate(deltas):
            yield _response_delta_chunk(delta, sequence_number=index)
        if malformed_source == "output_item_snapshot":
            yield _response_output_item_done_chunk(malformed, sequence_number=2)
        elif malformed_source == "terminal_snapshot":
            yield _response_completed_chunk(malformed, sequence_number=2)
        else:
            yield _response_completed_chunk(malformed, sequence_number=2)

    upstream = StreamingResponse(_chunks(), media_type="text/event-stream")
    request_body = _search_replace_tool_request_body()
    request_body["stream"] = True

    with pytest.raises(ProxyException) as exc_info:
        await _invoke_direct_grok_responses(
            request_body=request_body,
            upstream_response=upstream,
        )

    _assert_malformed_reject(exc_info.value)
    records = await _wait_for_intake_records(tmp_path)
    assert records[0]["failure_kind"] == "malformed_tool_call"
    assert records[0]["adapter"] == "direct_grok_responses"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "malformed_source",
    [
        "stream_delta",
        "multiline_invocation",
        "content_part_added",
        "content_part_done",
    ],
)
async def test_direct_grok_stream_late_angle_bracket_stanza_emits_failed_terminal(
    monkeypatch,
    tmp_path,
    malformed_source,
):
    """A stanza after committed safe output closes with a structured failure."""
    from litellm.proxy.pass_through_endpoints import llm_passthrough_endpoints as lpe

    _enable_malformed_intake(monkeypatch, tmp_path)
    # Bound the real peek so the first frames are forwarded before the
    # stanza arrives through the lazy continuation.
    monkeypatch.setattr(lpe, "_AAWM_VALIDATE_RESPONSES_STREAM_MAX_BUFFERED_CHUNKS", 1)

    preface, malformed = _angle_bracket_tool_stanza()
    safe_frames = ["First safe frame. ", "Second safe frame. "]
    stanza_tail = malformed[len(preface) + len("\n<tool_") :]

    async def _chunks():
        for index, frame in enumerate(safe_frames):
            yield _response_delta_chunk(frame, sequence_number=index)
        if malformed_source == "stream_delta":
            yield _response_delta_chunk(f"{preface}\n<tool_", sequence_number=2)
            yield _response_delta_chunk(stanza_tail, sequence_number=3)
            yield _response_completed_chunk(malformed, sequence_number=4)
        elif malformed_source == "multiline_invocation":
            yield _response_delta_chunk(
                f"{preface}\n<tool_call>\nwrite(name=value,\n",
                sequence_number=2,
            )
        else:
            event_type = (
                "response.content_part.added"
                if malformed_source == "content_part_added"
                else "response.content_part.done"
            )
            yield _response_content_part_chunk(
                event_type,
                malformed,
                sequence_number=2,
            )
            yield _response_output_item_done_chunk(malformed, sequence_number=3)
            yield _response_completed_chunk(malformed, sequence_number=4)

    upstream = StreamingResponse(_chunks(), media_type="text/event-stream")
    request_body = _search_replace_tool_request_body()
    request_body["stream"] = True

    response = await _invoke_direct_grok_responses(
        request_body=request_body,
        upstream_response=upstream,
    )
    assert isinstance(response, StreamingResponse)
    forwarded = await _collect_stream_text(response)

    assert "First safe frame. " in forwarded
    assert "Second safe frame. " in forwarded
    assert "event: response.failed" in forwarded
    assert "aawm_auto_agent_malformed_tool_call_text" in forwarded
    assert "data: [DONE]" in forwarded
    assert "<tool_call>" not in forwarded
    assert "<tool_" not in forwarded
    assert "grep(pattern)=fixture" not in forwarded
    assert "write(name=value," not in forwarded
    assert "event: response.completed" not in forwarded
    assert "I will inspect the fixture." not in forwarded
    assert "response.function_call_arguments" not in forwarded
    failed_event = next(
        json.loads(line.partition(":")[2].strip())
        for line in forwarded.splitlines()
        if line.startswith("data:")
        and json.loads(line.partition(":")[2].strip()).get("type")
        == "response.failed"
    )
    expected_sequence_number = 4 if malformed_source == "stream_delta" else 3
    assert failed_event["sequence_number"] == expected_sequence_number
    records = await _wait_for_intake_records(tmp_path)
    assert records[0]["failure_kind"] == "malformed_tool_call"
    assert records[0]["adapter"] == "direct_grok_responses"


@pytest.mark.asyncio
@pytest.mark.parametrize("prose_kind", ["inline", "xml_fragment"])
async def test_direct_grok_stream_prose_opener_is_forwarded_before_eof(
    monkeypatch, prose_kind
):
    from litellm.proxy.pass_through_endpoints import llm_passthrough_endpoints as lpe

    monkeypatch.setattr(lpe, "_AAWM_VALIDATE_RESPONSES_STREAM_MAX_BUFFERED_CHUNKS", 1)
    release_upstream = asyncio.Event()
    safe_deltas = (
        ["Docs say <tool_", "call> is a literal label."]
        if prose_kind == "inline"
        else [
            "The XML fragment is:\n<tool_call>\n",
            "</tool_call>\nThat element is empty.",
        ]
    )

    async def _chunks():
        for sequence_number, delta in enumerate(safe_deltas):
            yield _response_delta_chunk(delta, sequence_number=sequence_number)
        await release_upstream.wait()

    upstream = StreamingResponse(_chunks(), media_type="text/event-stream")
    request_body = _search_replace_tool_request_body()
    request_body["stream"] = True

    response = await _invoke_direct_grok_responses(
        request_body=request_body,
        upstream_response=upstream,
    )
    assert isinstance(response, StreamingResponse)
    iterator = response.body_iterator.__aiter__()
    try:
        first_chunk = await asyncio.wait_for(iterator.__anext__(), timeout=1)
        if prose_kind == "inline":
            assert b"Docs say <tool_" in first_chunk
        else:
            assert b"The XML fragment is:" in first_chunk
            assert b"<tool_call>" in first_chunk
    finally:
        release_upstream.set()
        await iterator.aclose()


@pytest.mark.asyncio
async def test_direct_grok_json_mixed_tool_text_rejects_standalone_opener(
    monkeypatch,
    tmp_path,
):
    _enable_malformed_intake(monkeypatch, tmp_path)
    literal_text, _, _ = _search_replace_literal_blocks()
    response_body = _literal_tool_response_payload(
        f"{literal_text}\n<tool_call>\nread_file(path=/tmp/example)"
    )
    upstream = Response(
        content=json.dumps(response_body),
        media_type="application/json",
    )

    with pytest.raises(ProxyException) as exc_info:
        await _invoke_direct_grok_responses(
            request_body=_search_replace_tool_request_body(),
            upstream_response=upstream,
        )

    _assert_malformed_reject(exc_info.value)
    records = await _wait_for_intake_records(tmp_path)
    assert records[0]["failure_kind"] == "malformed_tool_call"
    assert records[0]["adapter"] == "direct_grok_responses"
