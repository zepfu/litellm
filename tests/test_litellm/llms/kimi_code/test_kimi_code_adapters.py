import asyncio
import json
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import pytest_asyncio
from fastapi import HTTPException
from starlette.responses import Response, StreamingResponse

import litellm

from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.llms.kimi_code.adapters.adapter import (
    KIMI_CODE_MANAGED_CREDENTIAL_SENTINEL,
    normalize_kimi_code_chat_completions_adapter_model_name,
    prepare_anthropic_kimi_chat_completions_adapter_route,
    prepare_codex_kimi_chat_completions_adapter_route,
)
from litellm.llms.kimi_code.chat.transformation import (
    KIMI_CODE_API_BASE,
    KIMI_CODE_CHAT_COMPLETIONS_URL,
    KIMI_CODE_CREDENTIAL_PATH_ENV,
)
from litellm.llms.openai.common_utils import OpenAIError
from litellm.proxy import proxy_server
from litellm.proxy.pass_through_endpoints.aawm_alias_routing import adapter_config
from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
    _handle_anthropic_kimi_chat_completions_adapter_route,
    _handle_codex_kimi_chat_completions_adapter_route,
    _prepare_codex_kimi_chat_completions_adapter_route,
    _resolve_anthropic_kimi_chat_completions_adapter_model,
    _resolve_codex_kimi_chat_completions_adapter_model,
)
from litellm.responses.litellm_completion_transformation.transformation import (
    LiteLLMCompletionResponsesConfig,
)
from litellm.utils import _invalidate_model_cost_lowercase_map, get_model_info


_RETAINED_COMPATIBILITY_MAPPINGS = {
    "kimi_code/k3-low": "low",
    "kimi_code/k3-high": "high",
    "kimi_code/k3-max": "max",
}


@pytest.fixture(autouse=True)
def _use_current_kimi_code_model_metadata(monkeypatch):
    model_cost = dict(litellm.model_cost)
    model_cost.update(
        {
            "kimi_code/k3": {
                "custom_tool_function_adapters": ["apply_patch"],
                "default_reasoning_effort": "high",
                "litellm_provider": "kimi_code",
                "max_input_tokens": 1048576,
                "mode": "chat",
                "namespace_tool_function_adapters": {
                    "collaboration": [
                        "followup_task",
                        "interrupt_agent",
                        "list_agents",
                        "send_message",
                        "spawn_agent",
                        "wait_agent",
                    ]
                },
                "supports_high_reasoning_effort": True,
                "supports_low_reasoning_effort": True,
                "supports_max_reasoning_effort": True,
                "supports_reasoning": True,
                "supports_vision": True,
                "unsupported_hosted_tools": [
                    "custom",
                    "image_generation",
                    "namespace",
                    "tool_search",
                    "web_search",
                ],
                "unsupported_input_item_types": [
                    "custom_tool_call",
                    "custom_tool_call_output",
                ],
            },
            "kimi_code/k3.1-pro": {
                "custom_tool_function_adapters": ["apply_patch"],
                "litellm_provider": "kimi_code",
                "max_input_tokens": 1048576,
                "mode": "chat",
                "namespace_tool_function_adapters": {
                    "collaboration": [
                        "followup_task",
                        "interrupt_agent",
                        "list_agents",
                        "send_message",
                        "spawn_agent",
                        "wait_agent",
                    ]
                },
                "supports_reasoning": True,
                "supports_vision": True,
                "unsupported_hosted_tools": [
                    "custom",
                    "image_generation",
                    "namespace",
                    "tool_search",
                    "web_search",
                ],
                "unsupported_input_item_types": [
                    "custom_tool_call",
                    "custom_tool_call_output",
                ],
                "unsupported_request_params": ["max_output_tokens"],
            },
            "kimi_code/kimi-for-coding": {
                "litellm_provider": "kimi_code",
                "max_input_tokens": 262144,
                "mode": "chat",
                "supports_reasoning": True,
                "supports_vision": True,
            },
            "kimi_code/kimi-for-coding-highspeed": {
                "litellm_provider": "kimi_code",
                "max_input_tokens": 262144,
                "mode": "chat",
                "supports_reasoning": True,
                "supports_vision": True,
            },
        }
    )
    monkeypatch.setattr(litellm, "model_cost", model_cost)
    _invalidate_model_cost_lowercase_map()
    get_model_info.cache_clear()
    yield
    _invalidate_model_cost_lowercase_map()
    get_model_info.cache_clear()


@pytest_asyncio.fixture(autouse=True)
async def _cleanup_kimi_adapter_async_resources(monkeypatch):
    def _close_logging_coroutine(async_coroutine, metadata=None):
        _ = metadata
        close = getattr(async_coroutine, "close", None)
        if callable(close):
            close()

    monkeypatch.setattr(
        GLOBAL_LOGGING_WORKER,
        "ensure_initialized_and_enqueue",
        _close_logging_coroutine,
    )
    yield
    await GLOBAL_LOGGING_WORKER.stop()
    await litellm.close_litellm_async_clients()


def _write_credentials(path: Path) -> None:
    path.write_text(
        json.dumps(
            {
                "access_token": "current-access-token",
                "expires_at": time.time() + 300,
            }
        ),
        encoding="utf-8",
    )
    os.chmod(path, 0o600)


def _collaboration_namespace_tool() -> dict:
    return {
        "type": "namespace",
        "name": "collaboration",
        "description": "Spawn and manage sub-agents.",
        "tools": [
            {
                "type": "function",
                "name": "spawn_agent",
                "description": "Spawn a child agent.",
                "strict": False,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "task_name": {"type": "string"},
                        "message": {"type": "string"},
                    },
                    "required": ["task_name", "message"],
                    "additionalProperties": False,
                },
            },
            {
                "type": "function",
                "name": "wait_agent",
                "description": "Wait for child activity.",
                "strict": False,
                "parameters": {
                    "type": "object",
                    "properties": {"timeout_ms": {"type": "integer"}},
                    "additionalProperties": False,
                },
            },
        ],
    }


def _request() -> MagicMock:
    request = MagicMock()
    request.headers = {}
    request.scope = {}
    return request


async def _stream_text(response: StreamingResponse) -> str:
    chunks = []
    body_iterator = response.body_iterator
    try:
        async for chunk in body_iterator:
            chunks.append(chunk if isinstance(chunk, bytes) else chunk.encode())
    finally:
        aclose = getattr(body_iterator, "aclose", None)
        if callable(aclose):
            await aclose()
        # OpenAI's AsyncStream closes nested SSE/httpx async generators on
        # successive loop turns after the outer response iterator is closed.
        for _ in range(16):
            await asyncio.sleep(0)
    return b"".join(chunks).decode()


@pytest.mark.parametrize(
    ("model", "expected"),
    (
        ("kimi_code/k3", "kimi_code/k3"),
        ("kimi_code/k3-low", "kimi_code/k3-low"),
        ("kimi_code/k3-high", "kimi_code/k3-high"),
        ("kimi_code/k3-max", "kimi_code/k3-max"),
        ("kimi_code/kimi-for-coding", "kimi_code/kimi-for-coding"),
        ("kimi_code/k3-preview", "kimi_code/k3-preview"),
        ("kimi_code/k4-preview", "kimi_code/k4-preview"),
        (" kimi_code/k4-preview ", "kimi_code/k4-preview"),
        ("k3", None),
        ("moonshot/k3", None),
        ("kimi_code/", None),
        ("kimi_code/  ", None),
        ("kimi_code/k3/preview", None),
        ("", None),
        (None, None),
        (42, None),
    ),
)
def test_should_normalize_any_explicit_kimi_code_namespaced_model(model, expected):
    assert normalize_kimi_code_chat_completions_adapter_model_name(model) == expected


@pytest.mark.asyncio
async def test_should_translate_responses_tools_continuation_and_k3_effort():
    plan = await prepare_codex_kimi_chat_completions_adapter_route(
        request=MagicMock(),
        adapter_model="kimi_code/k3",
        prepared_request_body={
            "model": "kimi_code/k3",
            "input": [
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": "inspect"}],
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_read",
                    "output": "result",
                },
            ],
            "tools": [
                {
                    "type": "function",
                    "name": "read_file",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                    },
                }
            ],
            "parallel_tool_calls": True,
            "reasoning": {"effort": "medium"},
            "stream": True,
            "litellm_metadata": {"trace_id": "trace-kimi"},
        },
    )

    completion_kwargs = plan.perform_kwargs["completion_kwargs"]
    assert plan.config is adapter_config.CODEX_KIMI_CHAT_COMPLETIONS
    assert plan.target_url == KIMI_CODE_CHAT_COMPLETIONS_URL
    assert plan.api_base == KIMI_CODE_API_BASE
    assert plan.api_key == KIMI_CODE_MANAGED_CREDENTIAL_SENTINEL
    assert plan.client_requested_stream is True
    assert completion_kwargs["model"] == "k3"
    assert completion_kwargs["custom_llm_provider"] == "kimi_code"
    assert completion_kwargs["num_retries"] == 0
    assert completion_kwargs["reasoning_effort"] == "high"
    assert completion_kwargs["parallel_tool_calls"] is True
    assert completion_kwargs["tools"][0]["function"]["name"] == "read_file"
    assert completion_kwargs["metadata"]["trace_id"] == "trace-kimi"
    assert completion_kwargs["messages"][-1]["role"] == "tool"
    assert completion_kwargs["messages"][-1]["tool_call_id"] == "call_read"
    metadata = plan.prepared_request_body["litellm_metadata"]
    assert metadata["passthrough_route_family"] == ("codex_kimi_chat_completions_adapter")
    assert metadata["kimi_code_adapter_key"] == "kimi_code/k3"
    assert metadata["kimi_code_upstream_model"] == "k3"
    assert adapter_config.CODEX_KIMI_CHAT_COMPLETIONS.tag_prefix in metadata["tags"]
    assert metadata["langfuse_spans"][-1]["name"] == (adapter_config.CODEX_KIMI_CHAT_COMPLETIONS.span_name)


@pytest.mark.asyncio
async def test_should_apply_k3_1_pro_codex_request_shape_policy():
    plan = await _prepare_codex_kimi_chat_completions_adapter_route(
        request=_request(),
        adapter_model="kimi_code/k3.1-pro",
        prepared_request_body={
            "model": "kimi_code/k3.1-pro",
            "input": [
                {"role": "user", "content": "inspect"},
            ],
            "tools": [
                {
                    "type": "custom",
                    "name": "apply_patch",
                    "description": "Apply a patch to files in the workspace.",
                },
                {
                    "type": "web_search",
                },
            ],
            "max_output_tokens": 1048576,
            "stream": False,
        },
    )

    completion_kwargs = plan.perform_kwargs["completion_kwargs"]
    assert completion_kwargs["model"] == "k3.1-pro"
    tools = completion_kwargs["tools"]
    assert len(tools) == 1
    assert tools[0]["type"] == "function"
    assert tools[0]["function"]["name"] == "apply_patch"
    assert "max_output_tokens" not in plan.prepared_request_body
    assert plan.prepared_request_body["input"] == [
        {"role": "user", "content": "inspect"}
    ]


@pytest.mark.asyncio
async def test_should_normalize_forced_tool_choice_to_auto_for_k3_default_thinking():
    plan = await _prepare_codex_kimi_chat_completions_adapter_route(
        request=_request(),
        prepared_request_body={
            "model": "kimi_code/k3",
            "input": [{"role": "user", "content": "inspect"}],
            "tools": [
                {
                    "type": "custom",
                    "name": "apply_patch",
                    "description": "Apply a patch to files in the workspace.",
                },
                {"type": "function", "name": "read_file", "parameters": {"type": "object", "properties": {}}},
            ],
            "tool_choice": {
                "type": "custom",
                "name": "apply_patch",
            },
            "stream": False,
        },
        adapter_model="kimi_code/k3",
    )

    completion_kwargs = plan.perform_kwargs["completion_kwargs"]
    assert completion_kwargs["tool_choice"] == "auto"
    assert "reasoning_effort" not in completion_kwargs
    assert completion_kwargs["tools"][0]["type"] == "custom"
    assert completion_kwargs["tools"][0]["name"] == "apply_patch"
    assert completion_kwargs["tools"][1]["function"]["name"] == "read_file"


@pytest.mark.asyncio
async def test_should_preserve_scalar_required_tool_choice_for_k3_reasoning():
    plan = await _prepare_codex_kimi_chat_completions_adapter_route(
        request=_request(),
        prepared_request_body={
            "model": "kimi_code/k3-max",
            "input": [{"role": "user", "content": "inspect"}],
            "tools": [
                {
                    "type": "function",
                    "name": "read_file",
                    "parameters": {"type": "object", "properties": {}},
                }
            ],
            "tool_choice": "required",
            "reasoning": {"effort": "max"},
            "stream": False,
        },
        adapter_model="kimi_code/k3-max",
    )

    completion_kwargs = plan.perform_kwargs["completion_kwargs"]
    assert completion_kwargs["tool_choice"] == "required"
    assert completion_kwargs["reasoning_effort"] == "max"


@pytest.mark.asyncio
async def test_should_restore_codex_agent_task_payload_for_kimi():
    task_payload = (
        "You are Child A. Run two parallel command batches and return the "
        "required completion marker."
    )
    ordinary_encrypted_reasoning = {
        "type": "reasoning",
        "id": "rs_opaque",
        "summary": [],
        "encrypted_content": "opaque-provider-continuation-state",
    }

    plan = await prepare_codex_kimi_chat_completions_adapter_route(
        request=MagicMock(),
        adapter_model="kimi_code/k3-max",
        prepared_request_body={
            "model": "kimi_code/k3-max",
            "input": [
                {
                    "type": "agent_message",
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": (
                                "Message Type: NEW_TASK\n"
                                "Task name: /root/child_a\n"
                                "Sender: /root\n"
                                "Payload:\n"
                            ),
                        },
                        {
                            "type": "encrypted_content",
                            "encrypted_content": task_payload,
                        },
                    ],
                },
                ordinary_encrypted_reasoning,
            ],
        },
    )

    prepared_input = plan.prepared_request_body["input"]
    assert prepared_input[0]["content"] == [
        {
            "type": "input_text",
            "text": (
                "Message Type: NEW_TASK\n"
                "Task name: /root/child_a\n"
                "Sender: /root\n"
                "Payload:\n"
                f"{task_payload}"
            ),
        }
    ]
    assert prepared_input[1] == ordinary_encrypted_reasoning

    completion_kwargs = plan.perform_kwargs["completion_kwargs"]
    assert completion_kwargs["model"] == "k3"
    assert completion_kwargs["reasoning_effort"] == "max"
    assert completion_kwargs["messages"] == [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "Message Type: NEW_TASK\n"
                        "Task name: /root/child_a\n"
                        "Sender: /root\n"
                        "Payload:\n"
                        f"{task_payload}"
                    ),
                }
            ],
        }
    ]
    metadata = plan.prepared_request_body["litellm_metadata"]
    assert metadata["kimi_code_codex_agent_task_payload_restored"] is True
    assert metadata["kimi_code_codex_agent_task_payload_restored_count"] == 1
    assert metadata["kimi_code_codex_agent_task_payload_restored_chars"] == len(
        task_payload
    )
    assert "codex-kimi-agent-task-payload-restored" in metadata["tags"]


@pytest.mark.asyncio
async def test_should_leave_nonempty_agent_payload_and_opaque_state_unchanged():
    encrypted_part = {
        "type": "encrypted_content",
        "encrypted_content": "opaque-state-that-is-not-a-missing-task",
    }
    request_input = [
        {
            "type": "agent_message",
            "role": "user",
            "content": [
                {
                    "type": "input_text",
                    "text": (
                        "Message Type: MESSAGE\n"
                        "Task name: /root/child_a\n"
                        "Sender: /root\n"
                        "Payload:\n"
                        "The task is already visible."
                    ),
                },
                encrypted_part,
            ],
        }
    ]

    plan = await prepare_codex_kimi_chat_completions_adapter_route(
        request=MagicMock(),
        adapter_model="kimi_code/k3-high",
        prepared_request_body={
            "model": "kimi_code/k3-high",
            "input": request_input,
        },
    )

    assert plan.prepared_request_body["input"] == request_input
    assert (
        "kimi_code_codex_agent_task_payload_restored"
        not in plan.prepared_request_body["litellm_metadata"]
    )
    assert plan.perform_kwargs["completion_kwargs"]["messages"] == [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "Message Type: MESSAGE\n"
                        "Task name: /root/child_a\n"
                        "Sender: /root\n"
                        "Payload:\n"
                        "The task is already visible."
                    ),
                }
            ],
        }
    ]


@pytest.mark.asyncio
async def test_should_use_responses_session_history_for_continuation(monkeypatch):
    restored_assistant_message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "exec_command:0",
                "type": "function",
                "function": {
                    "name": "exec_command",
                    "arguments": '{"cmd":"pwd"}',
                },
            }
        ],
    }
    tool_result_message = {
        "role": "tool",
        "tool_call_id": "exec_command:0",
        "content": "/workspace",
    }
    empty_assistant_message = {"role": "assistant", "content": []}
    later_user_message = {"role": "user", "content": "continue"}
    session_handler = AsyncMock(
        return_value={
            "model": "k3",
            "messages": [
                restored_assistant_message,
                later_user_message,
                tool_result_message,
                empty_assistant_message,
            ],
            "custom_llm_provider": "kimi_code",
            "metadata": {"trace_id": "trace-kimi-continuation"},
            "litellm_trace_id": "session-trace-kimi",
            "stream": True,
        }
    )
    monkeypatch.setattr(
        LiteLLMCompletionResponsesConfig,
        "async_responses_api_session_handler",
        session_handler,
    )

    plan = await prepare_codex_kimi_chat_completions_adapter_route(
        request=MagicMock(),
        adapter_model="kimi_code/k3",
        prepared_request_body={
            "model": "kimi_code/k3",
            "input": "continue",
            "previous_response_id": "resp_prior",
            "stream": True,
            "litellm_metadata": {"trace_id": "trace-kimi-continuation"},
        },
    )

    session_handler.assert_awaited_once()
    handler_kwargs = session_handler.await_args.kwargs
    assert handler_kwargs["previous_response_id"] == "resp_prior"
    assert handler_kwargs["litellm_completion_request"]["stream"] is True
    assert handler_kwargs["litellm_completion_request"]["metadata"]["trace_id"] == "trace-kimi-continuation"
    completion_kwargs = plan.perform_kwargs["completion_kwargs"]
    assert completion_kwargs["messages"] == [
        {
            "role": "assistant",
            "tool_calls": restored_assistant_message["tool_calls"],
        },
        tool_result_message,
        later_user_message,
    ]
    assert completion_kwargs["messages"][1] is tool_result_message
    assert "content" not in completion_kwargs["messages"][0]
    assert completion_kwargs["messages"][0]["tool_calls"][0]["function"]["arguments"] == '{"cmd":"pwd"}'
    assert sum(message["role"] == "assistant" for message in completion_kwargs["messages"]) == 1
    assert completion_kwargs["metadata"]["trace_id"] == "trace-kimi-continuation"
    assert completion_kwargs["metadata"]["kimi_code_chat_message_shape_sanitized"] is True
    assert completion_kwargs["metadata"]["kimi_code_chat_message_shape_removed_empty_message_count"] == 1
    assert completion_kwargs["metadata"]["kimi_code_chat_message_shape_stripped_tool_call_content_count"] == 1
    assert completion_kwargs["litellm_trace_id"] == "session-trace-kimi"
    assert plan.client_requested_stream is True


@pytest.mark.asyncio
async def test_should_preserve_custom_tool_outputs_before_kimi_filtering(
    monkeypatch,
):
    assistant_message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "exec_command:0",
                "type": "function",
                "function": {
                    "name": "exec_command",
                    "arguments": '{"cmd":"pwd"}',
                },
            },
            {
                "id": "exec_command:1",
                "type": "function",
                "function": {
                    "name": "exec_command",
                    "arguments": '{"cmd":"git status --short"}',
                },
            },
        ],
    }

    async def session_handler(
        *,
        previous_response_id,
        litellm_completion_request,
    ):
        assert previous_response_id == "resp_live_kimi_continuation"
        assert litellm_completion_request["messages"] == [
            {
                "role": "tool",
                "tool_call_id": "exec_command:1",
                "content": "clean",
            },
            {
                "role": "tool",
                "tool_call_id": "exec_command:0",
                "content": "/workspace",
            },
        ]
        return {
            **litellm_completion_request,
            "messages": [
                assistant_message,
                {"role": "user", "content": "continue"},
                *litellm_completion_request["messages"],
            ],
            "litellm_trace_id": "trace-live-kimi-continuation",
        }

    monkeypatch.setattr(
        LiteLLMCompletionResponsesConfig,
        "async_responses_api_session_handler",
        AsyncMock(side_effect=session_handler),
    )

    plan = await _prepare_codex_kimi_chat_completions_adapter_route(
        request=MagicMock(),
        adapter_model="kimi_code/k3-high",
        prepared_request_body={
            "model": "kimi_code/k3-high",
            "input": [
                {
                    "type": "custom_tool_call_output",
                    "call_id": "exec_command:1",
                    "output": "clean",
                },
                {
                    "type": "custom_tool_call_output",
                    "call_id": "exec_command:0",
                    "output": "/workspace",
                },
            ],
            "previous_response_id": "resp_live_kimi_continuation",
            "stream": True,
        },
    )

    completion_kwargs = plan.perform_kwargs["completion_kwargs"]
    assert completion_kwargs["messages"] == [
        {
            "role": "assistant",
            "tool_calls": assistant_message["tool_calls"],
        },
        {
            "role": "tool",
            "tool_call_id": "exec_command:0",
            "content": "/workspace",
        },
        {
            "role": "tool",
            "tool_call_id": "exec_command:1",
            "content": "clean",
        },
        {"role": "user", "content": "continue"},
    ]
    assert completion_kwargs["litellm_trace_id"] == ("trace-live-kimi-continuation")
    assert completion_kwargs["num_retries"] == 0
    assert all(
        item.get("type") != "custom_tool_call_output"
        for item in plan.prepared_request_body["input"]
        if isinstance(item, dict)
    )


@pytest.mark.asyncio
async def test_should_use_full_codex_replay_without_prisma_session_database(
    monkeypatch,
):
    monkeypatch.setattr(proxy_server, "prisma_client", None)

    plan = await _prepare_codex_kimi_chat_completions_adapter_route(
        request=MagicMock(),
        adapter_model="kimi_code/k3-high",
        prepared_request_body={
            "model": "kimi_code/k3-high",
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": "Run pwd and report the result.",
                        }
                    ],
                },
                {
                    "type": "function_call",
                    "call_id": "exec_command:0",
                    "name": "exec_command",
                    "arguments": '{"cmd":"pwd"}',
                },
                {
                    "type": "custom_tool_call_output",
                    "call_id": "exec_command:0",
                    "output": "/workspace",
                },
            ],
            "previous_response_id": "chatcmpl-prior-kimi-response",
            "tools": [
                {
                    "type": "function",
                    "name": "exec_command",
                    "description": "Run a shell command.",
                    "parameters": {
                        "type": "object",
                        "properties": {"cmd": {"type": "string"}},
                        "required": ["cmd"],
                    },
                }
            ],
        },
    )

    assert plan.perform_kwargs["completion_kwargs"]["messages"] == [
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": "Run pwd and report the result.",
                }
            ],
        },
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "exec_command:0",
                    "type": "function",
                    "function": {
                        "name": "exec_command",
                        "arguments": '{"cmd":"pwd"}',
                    },
                    "index": 0,
                }
            ],
        },
        {
            "role": "tool",
            "content": "/workspace",
            "tool_call_id": "exec_command:0",
        },
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tool_name", "tool_input"),
    [
        ("exec", "text(1)"),
        ("apply_patch", "*** Begin Patch\n*** End Patch"),
    ],
)
async def test_should_preserve_paired_custom_tool_history(tool_name, tool_input):
    call_id = f"{tool_name}:42"
    plan = await _prepare_codex_kimi_chat_completions_adapter_route(
        request=_request(),
        adapter_model="kimi_code/k3",
        prepared_request_body={
            "model": "kimi_code/k3",
            "input": [
                {"role": "user", "content": "Continue."},
                {
                    "type": "custom_tool_call",
                    "id": "ctc_42",
                    "call_id": call_id,
                    "name": tool_name,
                    "input": tool_input,
                    "status": "completed",
                },
                {
                    "type": "custom_tool_call_output",
                    "id": "cto_42",
                    "call_id": call_id,
                    "output": [
                        {"type": "input_text", "text": "/workspace"},
                    ],
                },
            ],
            "tools": [{"type": "custom", "name": tool_name}],
        },
    )

    messages = plan.perform_kwargs["completion_kwargs"]["messages"]
    assert messages[0] == {"role": "user", "content": "Continue."}
    assistant_message = messages[1]
    assert assistant_message["role"] == "assistant"
    assert "content" not in assistant_message
    assert len(assistant_message["tool_calls"]) == 1
    tool_call = assistant_message["tool_calls"][0]
    assert tool_call["id"] == call_id
    assert tool_call["type"] == "function"
    assert tool_call["function"]["name"] == tool_name
    assert json.loads(tool_call["function"]["arguments"]) == {"input": tool_input}
    assert messages[2:] == [
        {
            "role": "tool",
            "tool_call_id": call_id,
            "content": "/workspace",
        }
    ]


@pytest.mark.asyncio
async def test_should_preserve_adjacent_kimi_tool_result_order(
    monkeypatch,
):
    assistant_message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_first",
                "type": "function",
                "function": {"name": "first_tool", "arguments": '{"first":1}'},
            },
            {
                "id": "call_second",
                "type": "function",
                "function": {"name": "second_tool", "arguments": '{"second":2}'},
            },
        ],
    }
    first_result = {
        "role": "tool",
        "tool_call_id": "call_first",
        "content": "first",
    }
    second_result = {
        "role": "tool",
        "tool_call_id": "call_second",
        "content": "second",
    }
    later_message = {"role": "user", "content": "after tools"}
    session_handler = AsyncMock(
        return_value={
            "model": "k3",
            "messages": [
                assistant_message,
                second_result,
                first_result,
                later_message,
            ],
            "custom_llm_provider": "kimi_code",
        }
    )
    monkeypatch.setattr(
        LiteLLMCompletionResponsesConfig,
        "async_responses_api_session_handler",
        session_handler,
    )

    plan = await prepare_codex_kimi_chat_completions_adapter_route(
        request=MagicMock(),
        adapter_model="kimi_code/k3-max",
        prepared_request_body={
            "model": "kimi_code/k3-max",
            "input": "continue",
            "previous_response_id": "resp_two_tools",
        },
    )

    messages = plan.perform_kwargs["completion_kwargs"]["messages"]
    assert messages == [
        {
            "role": "assistant",
            "tool_calls": assistant_message["tool_calls"],
        },
        second_result,
        first_result,
        later_message,
    ]
    assert messages[0]["tool_calls"] == assistant_message["tool_calls"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("messages", "error_match"),
    (
        (
            [
                {
                    "role": "tool",
                    "tool_call_id": "exec_command:0",
                    "content": "orphaned",
                }
            ],
            "tool result for unknown tool_call_id 'exec_command:0'",
        ),
        (
            [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "exec_command:0",
                            "type": "function",
                            "function": {
                                "name": "exec_command",
                                "arguments": "{}",
                            },
                        }
                    ],
                }
            ],
            "missing tool results for tool_call_id(s): 'exec_command:0'",
        ),
        (
            [
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "exec_command:0",
                            "type": "function",
                            "function": {"name": "exec_command", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "user", "content": "A turn before the result."},
                {
                    "role": "tool",
                    "tool_call_id": "exec_command:0",
                    "content": "The pending result.",
                },
            ],
            "cannot represent an intervening turn",
        ),
    ),
)
async def test_should_reject_invalid_kimi_tool_result_history(monkeypatch, messages, error_match):
    monkeypatch.setattr(
        LiteLLMCompletionResponsesConfig,
        "async_responses_api_session_handler",
        AsyncMock(
            return_value={
                "model": "k3",
                "messages": messages,
                "custom_llm_provider": "kimi_code",
            }
        ),
    )

    with pytest.raises(HTTPException) as exc_info:
        await prepare_codex_kimi_chat_completions_adapter_route(
            request=MagicMock(),
            adapter_model="kimi_code/k3-high",
            prepared_request_body={
                "model": "kimi_code/k3-high",
                "input": "continue",
                "previous_response_id": "resp_invalid_tools",
            },
        )
    error = exc_info.value
    assert error.status_code == 400
    assert error.attempted_provider_call is False
    assert error.detail["error"]["code"] == "kimi_code_invalid_tool_result_history"
    assert error_match in error.detail["error"]["message"]


@pytest.mark.asyncio
async def test_should_preserve_anthropic_tools_and_remove_only_k2_effort_control():
    request_body = {
        "model": "kimi_code/kimi-for-coding",
        "max_tokens": 64,
        "messages": [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "call_1",
                        "name": "Read",
                        "input": {"path": "a"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "call_1",
                        "content": "ok",
                    }
                ],
            },
        ],
        "thinking": {"type": "enabled", "budget_tokens": 1024},
        "tools": [{"name": "Read", "input_schema": {"type": "object"}}],
        "parallel_tool_calls": True,
        "litellm_metadata": {"trace_id": "trace-anthropic"},
    }
    plan = await prepare_anthropic_kimi_chat_completions_adapter_route(
        request=MagicMock(),
        adapter_model="kimi_code/kimi-for-coding",
        prepared_request_body=request_body,
    )

    assert plan.target_url == KIMI_CODE_CHAT_COMPLETIONS_URL
    assert plan.api_key == KIMI_CODE_MANAGED_CREDENTIAL_SENTINEL
    assert plan.perform_kwargs["custom_llm_provider"] == "kimi_code"
    assert plan.prepared_request_body["messages"] == request_body["messages"]
    assert plan.prepared_request_body["tools"] == request_body["tools"]
    assert "thinking" not in plan.prepared_request_body
    assert "Bash" not in str(plan.prepared_request_body)
    assert "opencode" not in str(plan.prepared_request_body).lower()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("adapter_key", "upstream_model", "forced_effort"),
    (
        ("kimi_code/k3-low", "k3", "low"),
        ("kimi_code/k3-high", "k3", "high"),
        ("kimi_code/k3-max", "k3", "max"),
        ("kimi_code/kimi-for-coding", "kimi-for-coding", None),
        (
            "kimi_code/kimi-for-coding-highspeed",
            "kimi-for-coding-highspeed",
            None,
        ),
    ),
)
async def test_should_preserve_adapter_key_and_send_exact_upstream_model(adapter_key, upstream_model, forced_effort):
    codex_plan = await prepare_codex_kimi_chat_completions_adapter_route(
        request=MagicMock(),
        adapter_model=adapter_key,
        prepared_request_body={
            "model": adapter_key,
            "input": "hello",
            "reasoning": {"effort": "low"},
        },
    )
    anthropic_plan = await prepare_anthropic_kimi_chat_completions_adapter_route(
        request=MagicMock(),
        adapter_model=adapter_key,
        prepared_request_body={
            "model": adapter_key,
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 64,
            "thinking": {"type": "enabled", "budget_tokens": 1024},
        },
    )

    completion_kwargs = codex_plan.perform_kwargs["completion_kwargs"]
    assert completion_kwargs["model"] == upstream_model
    assert codex_plan.prepared_request_body["litellm_metadata"]["kimi_code_adapter_candidate"] == adapter_key
    assert anthropic_plan.perform_kwargs["model_for_upstream"] == upstream_model
    assert (
        anthropic_plan.prepared_request_body["litellm_metadata"]["passthrough_route_family"]
        == "anthropic_kimi_chat_completions_adapter"
    )
    assert (
        "route:anthropic_kimi_chat_completions_adapter"
        in anthropic_plan.prepared_request_body["litellm_metadata"]["tags"]
    )
    if forced_effort is None:
        assert "reasoning_effort" not in completion_kwargs
        assert "reasoning_effort" not in anthropic_plan.perform_kwargs["extra_handler_kwargs"]
    else:
        assert completion_kwargs["reasoning_effort"] == forced_effort
        assert anthropic_plan.perform_kwargs["extra_handler_kwargs"]["reasoning_effort"] == forced_effort


def test_should_require_prefixed_direct_adapter_keys():
    assert (
        _resolve_codex_kimi_chat_completions_adapter_model({"model": "kimi_code/k3-high"}, "/v1/responses")
        == "kimi_code/k3-high"
    )
    assert (
        _resolve_anthropic_kimi_chat_completions_adapter_model({"model": "kimi_code/k3-max"}, "/v1/messages")
        == "kimi_code/k3-max"
    )
    assert _resolve_codex_kimi_chat_completions_adapter_model({"model": "k3"}, "/v1/responses") is None
    assert _resolve_anthropic_kimi_chat_completions_adapter_model({"model": "k3"}, "/v1/messages") is None


@pytest.mark.asyncio
async def test_should_admit_synthetic_future_namespaced_model_without_python_enumeration():
    """A future config-selected `kimi_code/<model-id>` routes without code changes."""
    adapter_key = "kimi_code/k4-preview"

    codex_plan = await prepare_codex_kimi_chat_completions_adapter_route(
        request=MagicMock(),
        adapter_model=adapter_key,
        prepared_request_body={
            "model": adapter_key,
            "input": "hello",
            "reasoning": {"effort": "high"},
        },
    )
    anthropic_plan = await prepare_anthropic_kimi_chat_completions_adapter_route(
        request=MagicMock(),
        adapter_model=adapter_key,
        prepared_request_body={
            "model": adapter_key,
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 64,
        },
    )

    completion_kwargs = codex_plan.perform_kwargs["completion_kwargs"]
    assert completion_kwargs["model"] == "k4-preview"
    # A future non-K3 model never gets a synthesized reasoning effort.
    assert "reasoning_effort" not in completion_kwargs
    assert codex_plan.prepared_request_body["litellm_metadata"]["kimi_code_upstream_model"] == "k4-preview"
    assert anthropic_plan.perform_kwargs["model_for_upstream"] == "k4-preview"
    assert "reasoning_effort" not in anthropic_plan.perform_kwargs["extra_handler_kwargs"]


def test_should_resolve_synthetic_future_namespaced_model_through_model_resolution():
    assert (
        _resolve_codex_kimi_chat_completions_adapter_model({"model": "kimi_code/k4-preview"}, "/v1/responses")
        == "kimi_code/k4-preview"
    )
    assert (
        _resolve_anthropic_kimi_chat_completions_adapter_model({"model": "kimi_code/k4-preview"}, "/v1/messages")
        == "kimi_code/k4-preview"
    )
    assert (
        _resolve_codex_kimi_chat_completions_adapter_model({"model": "moonshot/k4-preview"}, "/v1/responses")
        is None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("adapter_key", "forced_effort"),
    tuple(_RETAINED_COMPATIBILITY_MAPPINGS.items()),
)
async def test_should_retain_k3_semantic_compatibility_mappings(adapter_key, forced_effort):
    """k3-low/k3-high/k3-max remain semantic mappings to K3 with forced effort."""
    plan = await prepare_codex_kimi_chat_completions_adapter_route(
        request=MagicMock(),
        adapter_model=adapter_key,
        prepared_request_body={
            "model": adapter_key,
            "input": "hello",
        },
    )

    completion_kwargs = plan.perform_kwargs["completion_kwargs"]
    assert completion_kwargs["model"] == "k3"
    assert completion_kwargs["reasoning_effort"] == forced_effort
    assert plan.prepared_request_body["litellm_metadata"]["kimi_code_adapter_key"] == adapter_key
    assert plan.prepared_request_body["litellm_metadata"]["kimi_code_upstream_model"] == "k3"


@pytest.mark.asyncio
async def test_should_run_codex_nonstream_through_hot_read_kimi_provider(monkeypatch, tmp_path, respx_mock):
    credentials_path = tmp_path / "kimi-code.json"
    _write_credentials(credentials_path)
    monkeypatch.setenv(KIMI_CODE_CREDENTIAL_PATH_ENV, str(credentials_path))
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    order = []

    def upstream(request):
        assert order == ["annotated"]
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-kimi",
                "object": "chat.completion",
                "created": 1,
                "model": "k3",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "reasoning": "inspect",
                            "content": "done",
                            "tool_calls": [
                                {
                                    "id": "call_read",
                                    "type": "function",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": '{"path":"a"}',
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {
                    "prompt_tokens": 12,
                    "completion_tokens": 7,
                    "total_tokens": 19,
                    "prompt_tokens_details": {"cached_tokens": 4},
                    "completion_tokens_details": {"reasoning_tokens": 3},
                },
            },
        )

    respx_mock.post(KIMI_CODE_CHAT_COMPLETIONS_URL).mock(side_effect=upstream)
    with (
        patch(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints._annotate_request_scope_for_adapted_access_log",
            side_effect=lambda *_args: (
                order.append("annotated") if not order else None
            ),
        ),
        patch(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints._emit_adapted_route_access_log",
        ) as emit_route_log,
        patch(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints._record_adapted_completed_route_rollup_turn",
        ) as record_completed_turn,
    ):
        response = await _handle_codex_kimi_chat_completions_adapter_route(
            endpoint="/v1/responses",
            request=_request(),
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=MagicMock(),
            prepared_request_body={
                "model": "kimi_code/k3-high",
                "input": "inspect",
                "tools": [
                    {
                        "type": "function",
                        "name": "read_file",
                        "parameters": {"type": "object"},
                    }
                ],
                "stream": False,
                "litellm_metadata": {"trace_id": "trace-codex"},
            },
            adapter_model="kimi_code/k3-high",
        )

    assert emit_route_log.call_count == 1
    assert emit_route_log.call_args.kwargs["target_url"] == (
        KIMI_CODE_CHAT_COMPLETIONS_URL
    )
    assert emit_route_log.call_args.kwargs["request_body"]["model"] == (
        "kimi_code/k3-high"
    )
    assert record_completed_turn.call_count == 1
    response_text = response.body.decode()
    assert "inspect" in response_text
    assert "done" in response_text
    assert "call_read" in response_text
    assert "read_file" in response_text
    request = respx_mock.calls[0].request
    upstream_body = json.loads(request.content)
    assert upstream_body["model"] == "k3"
    assert upstream_body["thinking"]["effort"] == "high"
    assert request.headers["Authorization"] == "Bearer current-access-token"
    assert KIMI_CODE_MANAGED_CREDENTIAL_SENTINEL not in request.headers["Authorization"]
    assert "opencode" not in json.dumps(upstream_body).lower()


@pytest.mark.asyncio
async def test_should_filter_base_k3_mixed_tools_on_final_wire(
    monkeypatch,
    tmp_path,
    respx_mock,
):
    credentials_path = tmp_path / "kimi-code.json"
    _write_credentials(credentials_path)
    monkeypatch.setenv(KIMI_CODE_CREDENTIAL_PATH_ENV, str(credentials_path))
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    ordinary_function_names = [
        "exec_command",
        "write_stdin",
        "list_mcp_resources",
        "list_mcp_resource_templates",
        "read_mcp_resource",
        "update_plan",
        "request_user_input",
        "request_plugin_install",
        "view_image",
        "get_goal",
        "create_goal",
        "update_goal",
        "read_file",
    ]
    ordinary_function_tools = [
        {
            "type": "function",
            "name": name,
            "parameters": {"type": "object", "properties": {}},
        }
        for name in ordinary_function_names
    ]

    plan = await _prepare_codex_kimi_chat_completions_adapter_route(
        request=_request(),
        prepared_request_body={
            "model": "kimi_code/k3",
            "input": [{"role": "user", "content": "apply the patch"}],
            "tools": [
                *ordinary_function_tools,
                {
                    "type": "custom",
                    "name": "apply_patch",
                    "description": "Apply a patch to files in the workspace.",
                },
                {"type": "tool_search", "name": "tool_search"},
                {"type": "web_search", "name": "web_search"},
            ],
            "tool_choice": "auto",
            "reasoning": {"effort": "xhigh"},
            "stream": False,
        },
        adapter_model="kimi_code/k3",
    )
    respx_mock.post(KIMI_CODE_CHAT_COMPLETIONS_URL).respond(
        json={
            "id": "chatcmpl-kimi",
            "object": "chat.completion",
            "created": 1,
            "model": "k3",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "done"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 12,
                "completion_tokens": 1,
                "total_tokens": 13,
            },
        }
    )

    litellm.completion(
        **plan.perform_kwargs["completion_kwargs"],
        api_key=plan.api_key,
        api_base=plan.api_base,
    )

    upstream_body = json.loads(respx_mock.calls[0].request.content)
    assert all(tool["type"] == "function" for tool in upstream_body["tools"])
    assert [tool["function"]["name"] for tool in upstream_body["tools"]] == [
        *ordinary_function_names,
        "apply_patch",
    ]
    assert upstream_body["tool_choice"] == "auto"
    assert upstream_body["thinking"]["effort"] == "max"
    upstream_body_json = json.dumps(upstream_body)
    assert "tool_search" not in upstream_body_json
    assert "web_search" not in upstream_body_json


@pytest.mark.asyncio
async def test_should_flatten_collaboration_namespace_and_restore_nonstream_call(
    monkeypatch,
    tmp_path,
    respx_mock,
):
    credentials_path = tmp_path / "kimi-code.json"
    _write_credentials(credentials_path)
    monkeypatch.setenv(KIMI_CODE_CREDENTIAL_PATH_ENV, str(credentials_path))
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    spawn_arguments = {
        "task_name": "child_a",
        "message": "Inspect the release documentation.",
    }

    respx_mock.post(KIMI_CODE_CHAT_COMPLETIONS_URL).respond(
        json={
            "id": "chatcmpl-kimi",
            "object": "chat.completion",
            "created": 1,
            "model": "k3",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_spawn",
                                "type": "function",
                                "function": {
                                    "name": "spawn_agent",
                                    "arguments": json.dumps(spawn_arguments),
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {
                "prompt_tokens": 12,
                "completion_tokens": 7,
                "total_tokens": 19,
            },
        }
    )

    response = await _handle_codex_kimi_chat_completions_adapter_route(
        endpoint="/v1/responses",
        request=_request(),
        fastapi_response=MagicMock(spec=Response),
        user_api_key_dict=MagicMock(),
        prepared_request_body={
            "model": "kimi_code/k3-max",
            "input": [
                {"role": "user", "content": "dispatch the child"},
                {
                    "type": "function_call",
                    "call_id": "call_prior_spawn",
                    "namespace": "collaboration",
                    "name": "spawn_agent",
                    "arguments": json.dumps(spawn_arguments),
                },
                {
                    "type": "function_call_output",
                    "call_id": "call_prior_spawn",
                    "output": "child started",
                },
            ],
            "tools": [_collaboration_namespace_tool()],
            "tool_choice": {
                "type": "function",
                "namespace": "collaboration",
                "name": "spawn_agent",
            },
            "stream": False,
        },
        adapter_model="kimi_code/k3-max",
    )

    upstream_body = json.loads(respx_mock.calls[0].request.content)
    assert [tool["function"]["name"] for tool in upstream_body["tools"]] == [
        "spawn_agent",
        "wait_agent",
    ]
    assert upstream_body["tool_choice"] == {
        "type": "function",
        "function": {"name": "spawn_agent"},
    }
    assert upstream_body["messages"][-2]["role"] == "assistant"
    assert upstream_body["messages"][-2]["tool_calls"][0]["function"]["name"] == (
        "spawn_agent"
    )
    assert upstream_body["messages"][-1]["role"] == "tool"
    assert upstream_body["messages"][-1]["tool_call_id"] == "call_prior_spawn"

    response_body = json.loads(response.body)
    function_call = next(
        item for item in response_body["output"] if item["type"] == "function_call"
    )
    assert function_call["name"] == "spawn_agent"
    assert function_call["namespace"] == "collaboration"
    assert json.loads(function_call["arguments"]) == spawn_arguments


@pytest.mark.asyncio
async def test_should_restore_collaboration_namespace_in_stream(
    monkeypatch,
    tmp_path,
    respx_mock,
):
    credentials_path = tmp_path / "kimi-code.json"
    _write_credentials(credentials_path)
    monkeypatch.setenv(KIMI_CODE_CREDENTIAL_PATH_ENV, str(credentials_path))
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    stream_body = "\n\n".join(
        [
            'data: {"id":"chatcmpl-kimi","object":"chat.completion.chunk","created":1,"model":"k3","choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_spawn","type":"function","function":{"name":"spawn_agent","arguments":"{\\"task_name\\":\\"child_a\\",\\"message\\":\\"inspect\\"}"}}]},"finish_reason":null}]}',
            'data: {"id":"chatcmpl-kimi","object":"chat.completion.chunk","created":1,"model":"k3","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls","usage":{"prompt_tokens":5,"completion_tokens":4,"total_tokens":9}}]}',
            "data: [DONE]",
            "",
        ]
    )
    respx_mock.post(KIMI_CODE_CHAT_COMPLETIONS_URL).respond(
        content=stream_body.encode(),
        headers={"content-type": "text/event-stream"},
    )

    response = await _handle_codex_kimi_chat_completions_adapter_route(
        endpoint="/v1/responses",
        request=_request(),
        fastapi_response=MagicMock(spec=Response),
        user_api_key_dict=MagicMock(),
        prepared_request_body={
            "model": "kimi_code/k3-max",
            "input": "dispatch the child",
            "tools": [_collaboration_namespace_tool()],
            "stream": True,
        },
        adapter_model="kimi_code/k3-max",
    )

    event_text = await _stream_text(response)

    assert '"spawn_agent"' in event_text
    assert '"collaboration"' in event_text
    assert "response.function_call_arguments.done" in event_text
    upstream_body = json.loads(respx_mock.calls[0].request.content)
    assert [tool["function"]["name"] for tool in upstream_body["tools"]] == [
        "spawn_agent",
        "wait_agent",
    ]


@pytest.mark.asyncio
async def test_should_emit_codex_stream_terminal_usage_and_tool_events(monkeypatch, tmp_path, respx_mock):
    credentials_path = tmp_path / "kimi-code.json"
    _write_credentials(credentials_path)
    monkeypatch.setenv(KIMI_CODE_CREDENTIAL_PATH_ENV, str(credentials_path))
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    stream_body = "\n\n".join(
        [
            'data: {"id":"chatcmpl-kimi","object":"chat.completion.chunk","created":1,"model":"k3","choices":[{"index":0,"delta":{"reasoning":"inspect","content":"working","tool_calls":[{"index":0,"id":"call_apply_patch","type":"function","function":{"name":"apply_patch","arguments":"{\\"input\\":\\"*** Begin Patch\\\\n*** End Patch\\"}"}}]},"finish_reason":null}]}',
            'data: {"id":"chatcmpl-kimi","object":"chat.completion.chunk","created":1,"model":"k3","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls","usage":{"prompt_tokens":5,"completion_tokens":4,"total_tokens":9}}]}',
            "data: [DONE]",
            "",
        ]
    )
    respx_mock.post(KIMI_CODE_CHAT_COMPLETIONS_URL).respond(
        content=stream_body.encode(),
        headers={"content-type": "text/event-stream"},
    )

    with (
        patch(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints._emit_adapted_route_access_log",
        ) as emit_route_log,
        patch(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints._record_adapted_completed_route_rollup_turn",
        ) as record_completed_turn,
    ):
        response = await _handle_codex_kimi_chat_completions_adapter_route(
            endpoint="/v1/responses",
            request=_request(),
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=MagicMock(),
            prepared_request_body={
                "model": "kimi_code/k3-max",
                "input": "inspect",
                "tools": [
                    {
                        "type": "custom",
                        "name": "apply_patch",
                        "description": "Apply a patch to files in the workspace.",
                    },
                    {"type": "custom", "name": "exec_command"},
                ],
                "stream": True,
            },
            adapter_model="kimi_code/k3-max",
        )

        assert emit_route_log.call_count == 1
        assert record_completed_turn.call_count == 0
        event_text = await _stream_text(response)
        assert record_completed_turn.call_count == 1

    assert "response.completed" in event_text
    assert "call_apply_patch" in event_text
    assert "apply_patch" in event_text
    assert "custom_tool_call" in event_text
    assert "response.function_call_arguments.done" not in event_text
    assert "inspect" in event_text
    assert "working" in event_text
    assert "input_tokens" in event_text
    upstream_body = json.loads(respx_mock.calls[0].request.content)
    assert all(tool["type"] == "function" for tool in upstream_body["tools"])
    assert "exec_command" not in json.dumps(upstream_body)


@pytest.mark.asyncio
async def test_should_run_anthropic_nonstream_tool_continuation_with_variant_effort(monkeypatch, tmp_path, respx_mock):
    credentials_path = tmp_path / "kimi-code.json"
    _write_credentials(credentials_path)
    monkeypatch.setenv(KIMI_CODE_CREDENTIAL_PATH_ENV, str(credentials_path))
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    order = []

    def upstream(request):
        assert order == ["annotated"]
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-kimi",
                "object": "chat.completion",
                "created": 1,
                "model": "k3",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "reasoning": "continue",
                            "content": "result",
                            "tool_calls": [
                                {
                                    "id": "call_next",
                                    "type": "function",
                                    "function": {
                                        "name": "Write",
                                        "arguments": '{"path":"b"}',
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {
                    "prompt_tokens": 8,
                    "completion_tokens": 6,
                    "total_tokens": 14,
                },
            },
        )

    respx_mock.post(KIMI_CODE_CHAT_COMPLETIONS_URL).mock(side_effect=upstream)
    with (
        patch(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints._annotate_request_scope_for_adapted_access_log",
            side_effect=lambda *_args: order.append("annotated"),
        ),
        patch(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints._emit_adapted_route_access_log",
        ) as emit_route_log,
        patch(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints._record_adapted_completed_route_rollup_turn",
        ) as record_completed_turn,
    ):
        response = await _handle_anthropic_kimi_chat_completions_adapter_route(
            endpoint="/v1/messages",
            request=_request(),
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=MagicMock(),
            prepared_request_body={
                "model": "kimi_code/k3-low",
                "max_tokens": 64,
                "messages": [
                    {"role": "user", "content": "read"},
                    {
                        "role": "assistant",
                        "content": [
                            {
                                "type": "tool_use",
                                "id": "call_read",
                                "name": "Read",
                                "input": {"path": "a"},
                            }
                        ],
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "call_read",
                                "content": "contents",
                            }
                        ],
                    },
                ],
                "tools": [
                    {"name": "Read", "input_schema": {"type": "object"}},
                    {"name": "Write", "input_schema": {"type": "object"}},
                ],
                "parallel_tool_calls": True,
                "stream": False,
            },
            adapter_model="kimi_code/k3-low",
        )

    emit_route_log.assert_called_once()
    emitted_rollup_kwargs = emit_route_log.call_args.kwargs["rollup_kwargs"]
    emitted_metadata = emitted_rollup_kwargs["litellm_params"]["metadata"]
    assert (
        "route:anthropic_kimi_chat_completions_adapter"
        in emitted_metadata["tags"]
    )
    record_completed_turn.assert_called_once_with(
        emitted_rollup_kwargs,
        adapter_label="Kimi Code",
    )
    response_text = response.body.decode()
    assert "thinking" in response_text
    assert "continue" in response_text
    assert "tool_use" in response_text
    assert "call_next" in response_text
    request = respx_mock.calls[0].request
    upstream_body = json.loads(request.content)
    assert upstream_body["model"] == "k3"
    assert upstream_body["thinking"]["effort"] == "low"
    assert upstream_body["parallel_tool_calls"] is True
    assert upstream_body["messages"][-1]["role"] == "tool"
    assert upstream_body["messages"][-1]["tool_call_id"] == "call_read"
    assert request.headers["Authorization"] == "Bearer current-access-token"
    assert not any("opencode" in key.lower() for key in request.headers)


@pytest.mark.asyncio
async def test_should_emit_anthropic_streaming_thinking_tool_and_terminal_events(monkeypatch, tmp_path, respx_mock):
    credentials_path = tmp_path / "kimi-code.json"
    _write_credentials(credentials_path)
    monkeypatch.setenv(KIMI_CODE_CREDENTIAL_PATH_ENV, str(credentials_path))
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    stream_body = "\n\n".join(
        [
            'data: {"id":"chatcmpl-kimi","object":"chat.completion.chunk","created":1,"model":"k3","choices":[{"index":0,"delta":{"reasoning":"think","content":"work","tool_calls":[{"index":0,"id":"call_write","type":"function","function":{"name":"Write","arguments":"{}"}}]},"finish_reason":null}]}',
            'data: {"id":"chatcmpl-kimi","object":"chat.completion.chunk","created":1,"model":"k3","choices":[{"index":0,"delta":{},"finish_reason":"tool_calls","usage":{"prompt_tokens":7,"completion_tokens":5,"total_tokens":12}}]}',
            "data: [DONE]",
            "",
        ]
    )
    respx_mock.post(KIMI_CODE_CHAT_COMPLETIONS_URL).respond(
        content=stream_body.encode(),
        headers={"content-type": "text/event-stream"},
    )

    with (
        patch(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints._emit_adapted_route_access_log",
        ) as emit_route_log,
        patch(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints._record_adapted_completed_route_rollup_turn",
        ) as record_completed_turn,
    ):
        response = await _handle_anthropic_kimi_chat_completions_adapter_route(
            endpoint="/v1/messages",
            request=_request(),
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=MagicMock(),
            prepared_request_body={
                "model": "kimi_code/k3-max",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "work"}],
                "tools": [{"name": "Write", "input_schema": {"type": "object"}}],
                "stream": True,
            },
            adapter_model="kimi_code/k3-max",
        )

        emit_route_log.assert_called_once()
        emitted_rollup_kwargs = emit_route_log.call_args.kwargs["rollup_kwargs"]
        record_completed_turn.assert_not_called()
        event_text = await _stream_text(response)
        record_completed_turn.assert_called_once_with(
            emitted_rollup_kwargs,
            adapter_label="Kimi Code",
        )

    assert "thinking_delta" in event_text
    assert "think" in event_text
    assert "work" in event_text
    assert "tool_use" in event_text
    assert "call_write" in event_text
    assert "message_delta" in event_text
    assert "input_tokens" in event_text
    assert "output_tokens" in event_text
    assert "message_stop" in event_text


class _KimiAdapterFailure(RuntimeError):
    def __init__(self, *, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.error_code = "token_expired" if status_code == 401 else "upstream_error"
        self.headers = {"x-trace-id": "trace-safe"}


def _quota_failure(failure_shape: str, raw_provider_detail: str) -> Exception:
    """Build a quota failure in the direct or ``litellm``-mapped shape.

    ``litellm.acompletion`` maps the OpenAI adapter's ``OpenAIError`` to its
    own ``RateLimitError``, whose response is always a synthetic empty 429.
    The structured provider body survives only on the immediate
    ``__context__`` wrapper.
    """

    if failure_shape == "direct":
        return _KimiAdapterFailure(
            status_code=403,
            message=raw_provider_detail,
        )
    provider_failure = OpenAIError(
        status_code=429,
        message=raw_provider_detail,
        headers={"x-trace-id": "trace-safe"},
        body={
            "error": {
                "message": raw_provider_detail,
                "type": "exceeded_current_quota_error",
            }
        },
    )
    mapped = litellm.RateLimitError(
        message=f"RateLimitError: Kimi_codeException - {raw_provider_detail}",
        llm_provider="kimi_code",
        model="k3",
        response=provider_failure.response,
    )
    mapped.__context__ = provider_failure
    return mapped


@pytest.mark.asyncio
async def test_should_return_one_bounded_400_for_direct_invalid_kimi_request_shape():
    raw_provider_detail = "text content is empty: raw-provider-detail"
    upstream_failure = _KimiAdapterFailure(
        status_code=400,
        message=raw_provider_detail,
    )
    completion_mock = AsyncMock(side_effect=upstream_failure)

    with (
        patch("litellm.acompletion", new=completion_mock),
        pytest.raises(HTTPException) as caught,
    ):
        await _handle_codex_kimi_chat_completions_adapter_route(
            endpoint="/v1/responses",
            request=_request(),
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=MagicMock(),
            prepared_request_body={
                "model": "kimi_code/k3-high",
                "input": "hello",
                "stream": False,
            },
            adapter_model="kimi_code/k3-high",
            use_alias_candidate_probe=False,
        )

    assert caught.value.status_code == 400
    assert caught.value.detail == {
        "error": {
            "message": "Managed Kimi Code rejected the request shape.",
            "type": "invalid_request_error",
            "code": "kimi_code_invalid_request",
        }
    }
    assert raw_provider_detail not in json.dumps(caught.value.detail)
    assert completion_mock.await_count == 1
    assert not hasattr(caught.value, "kimi_code_probe_failure_metadata")


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", (400, 422))
async def test_should_preserve_safe_probe_metadata_for_invalid_kimi_request_shape(
    status_code,
):
    raw_provider_detail = "text content is empty: raw-provider-detail"
    upstream_failure = _KimiAdapterFailure(
        status_code=status_code,
        message=raw_provider_detail,
    )
    completion_mock = AsyncMock(side_effect=upstream_failure)

    with (
        patch("litellm.acompletion", new=completion_mock),
        pytest.raises(_KimiAdapterFailure) as caught,
    ):
        await _handle_codex_kimi_chat_completions_adapter_route(
            endpoint="/v1/responses",
            request=_request(),
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=MagicMock(),
            prepared_request_body={
                "model": "kimi_code/k3-high",
                "input": "hello",
                "stream": False,
            },
            adapter_model="kimi_code/k3-high",
            use_alias_candidate_probe=True,
        )

    assert caught.value is upstream_failure
    assert completion_mock.await_count == 1
    assert caught.value.kimi_code_probe_failure_metadata == {
        "kind": "malformed",
        "scope": "none",
        "upstream_id": "k3",
        "metadata_gate": "none",
        "status_code": status_code,
        "trace_id": "trace-safe",
        "reset_reason": "malformed_provider_response",
    }
    assert caught.value.detail == {
        "error": {
            "message": "Managed Kimi Code rejected the request shape.",
            "type": "invalid_request_error",
            "code": "kimi_code_invalid_request",
        }
    }
    assert raw_provider_detail not in json.dumps(caught.value.detail)
    assert raw_provider_detail not in json.dumps(
        caught.value.kimi_code_probe_failure_metadata
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", (False, True))
@pytest.mark.parametrize("status_code", (400, 401))
async def test_should_return_bounded_401_for_direct_managed_auth_failure(
    stream,
    status_code,
):
    raw_secret = "raw-expired-token-detail"
    upstream_failure = _KimiAdapterFailure(
        status_code=status_code,
        message=f"access token is expired: {raw_secret}",
    )

    with (
        patch(
            "litellm.acompletion",
            new=AsyncMock(side_effect=upstream_failure),
        ),
        patch(
            "scripts.kimi_oauth_refresh.refresh_kimi_oauth_auth_file",
        ) as refresh_mock,
        pytest.raises(HTTPException) as caught,
    ):
        await _handle_codex_kimi_chat_completions_adapter_route(
            endpoint="/v1/responses",
            request=_request(),
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=MagicMock(),
            prepared_request_body={
                "model": "kimi_code/k3-high",
                "input": "hello",
                "stream": stream,
            },
            adapter_model="kimi_code/k3-high",
        )

    assert caught.value.status_code == 401
    assert caught.value.detail == {
        "error": {
            "message": (
                "Managed Kimi Code authentication requires the shared "
                "credential to be refreshed."
            ),
            "type": "authentication_error",
            "code": "kimi_code_auth_refresh_required",
        }
    }
    assert raw_secret not in json.dumps(caught.value.detail)
    refresh_mock.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", (400, 401))
async def test_should_preserve_alias_probe_auth_metadata_and_original_failure(
    status_code,
):
    upstream_failure = _KimiAdapterFailure(
        status_code=status_code,
        message="access token is expired: raw-provider-detail",
    )

    with (
        patch(
            "litellm.acompletion",
            new=AsyncMock(side_effect=upstream_failure),
        ),
        pytest.raises(_KimiAdapterFailure) as caught,
    ):
        await _handle_codex_kimi_chat_completions_adapter_route(
            endpoint="/v1/responses",
            request=_request(),
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=MagicMock(),
            prepared_request_body={
                "model": "kimi_code/k3-high",
                "input": "hello",
                "stream": False,
            },
            adapter_model="kimi_code/k3-high",
            use_alias_candidate_probe=True,
        )

    assert caught.value is upstream_failure
    assert upstream_failure.kimi_code_probe_failure_metadata == {
        "kind": "refresh_required_auth",
        "scope": "managed_account",
        "upstream_id": "k3",
        "metadata_gate": "none",
        "status_code": status_code,
        "trace_id": "trace-safe",
        "reset_reason": "refresh_required",
    }
    assert "raw-provider-detail" not in json.dumps(
        upstream_failure.kimi_code_probe_failure_metadata
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_shape", ["direct", "mapped_rate_limit"])
@pytest.mark.parametrize("stream", [False, True])
async def test_should_return_bounded_429_for_direct_managed_quota_failure(
    failure_shape,
    stream,
):
    """Both the direct and the mapped ``litellm`` quota shapes stay bounded."""

    raw_provider_detail = (
        "billing cycle usage limit reached"
        if failure_shape == "direct"
        else "You've reached your 5-hour usage limit."
    ) + ": raw-provider-detail"
    upstream_failure = _quota_failure(failure_shape, raw_provider_detail)

    with (
        patch(
            "litellm.acompletion",
            new=AsyncMock(side_effect=upstream_failure),
        ),
        pytest.raises(HTTPException) as caught,
    ):
        await _handle_codex_kimi_chat_completions_adapter_route(
            endpoint="/v1/responses",
            request=_request(),
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=MagicMock(),
            prepared_request_body={
                "model": "kimi_code/k3-high",
                "input": "hello",
                "stream": stream,
            },
            adapter_model="kimi_code/k3-high",
        )

    assert caught.value.status_code == 429
    assert caught.value.detail == {
        "error": {
            "message": "Managed Kimi Code usage quota is exhausted.",
            "type": "rate_limit_error",
            "code": "kimi_code_quota_exhausted",
        }
    }
    assert raw_provider_detail not in json.dumps(caught.value.detail)
    assert not hasattr(caught.value, "kimi_code_probe_failure_metadata")


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_shape", ["direct", "mapped_rate_limit"])
async def test_should_preserve_alias_probe_quota_metadata_and_original_failure(
    failure_shape,
):
    raw_provider_detail = (
        "billing cycle usage limit reached"
        if failure_shape == "direct"
        else "You've reached your 5-hour usage limit."
    ) + ": raw-provider-detail"
    upstream_failure = _quota_failure(failure_shape, raw_provider_detail)

    with (
        patch(
            "litellm.acompletion",
            new=AsyncMock(side_effect=upstream_failure),
        ),
        pytest.raises(type(upstream_failure)) as caught,
    ):
        await _handle_codex_kimi_chat_completions_adapter_route(
            endpoint="/v1/responses",
            request=_request(),
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=MagicMock(),
            prepared_request_body={
                "model": "kimi_code/k3-high",
                "input": "hello",
                "stream": False,
            },
            adapter_model="kimi_code/k3-high",
            use_alias_candidate_probe=True,
        )

    assert caught.value is upstream_failure
    assert upstream_failure.kimi_code_probe_failure_metadata == {
        "kind": "quota",
        "scope": "managed_account",
        "upstream_id": "k3",
        "metadata_gate": "none",
        "status_code": 403 if failure_shape == "direct" else 429,
        "trace_id": "trace-safe",
        "reset_reason": "quota_exhausted",
    }
    assert "raw-provider-detail" not in json.dumps(
        upstream_failure.kimi_code_probe_failure_metadata
    )


@pytest.mark.asyncio
async def test_should_leave_unrelated_direct_failure_unchanged():
    upstream_failure = _KimiAdapterFailure(
        status_code=500,
        message="unrelated internal failure",
    )

    with (
        patch(
            "litellm.acompletion",
            new=AsyncMock(side_effect=upstream_failure),
        ),
        pytest.raises(_KimiAdapterFailure) as caught,
    ):
        await _handle_codex_kimi_chat_completions_adapter_route(
            endpoint="/v1/responses",
            request=_request(),
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=MagicMock(),
            prepared_request_body={
                "model": "kimi_code/k3-high",
                "input": "hello",
                "stream": False,
            },
            adapter_model="kimi_code/k3-high",
        )

    assert caught.value is upstream_failure
    assert not hasattr(upstream_failure, "kimi_code_probe_failure_metadata")


# ---------------------------------------------------------------------------
# Adapter parity: both adapters use the shared contract resolver
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_should_use_shared_contract_resolver_for_endpoint_parity(
    monkeypatch,
    tmp_path,
):
    """Both Codex and Anthropic adapters resolve the same endpoint via the
    shared contract module, never hardcoding a generic Moonshot base."""
    credentials_path = tmp_path / "kimi-code.json"
    _write_credentials(credentials_path)
    monkeypatch.setenv(KIMI_CODE_CREDENTIAL_PATH_ENV, str(credentials_path))

    codex_plan = await prepare_codex_kimi_chat_completions_adapter_route(
        request=_request(),
        prepared_request_body={
            "model": "kimi_code/k3",
            "input": "hello",
            "stream": False,
        },
        adapter_model="kimi_code/k3",
    )
    anthropic_plan = await prepare_anthropic_kimi_chat_completions_adapter_route(
        request=_request(),
        prepared_request_body={
            "model": "kimi_code/k3",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "hello"}],
            "stream": False,
        },
        adapter_model="kimi_code/k3",
    )

    # Both must resolve to the same Kimi-native endpoint
    assert codex_plan.target_url == anthropic_plan.target_url
    assert codex_plan.target_url == "https://api.kimi.com/coding/v1/chat/completions"
    assert codex_plan.api_base == anthropic_plan.api_base
    assert codex_plan.api_base == "https://api.kimi.com/coding/v1"

    # Neither may reference the generic Moonshot API
    assert "moonshot" not in codex_plan.target_url
    assert "moonshot" not in anthropic_plan.target_url
    assert "moonshot" not in codex_plan.api_base
    assert "moonshot" not in anthropic_plan.api_base


@pytest.mark.asyncio
async def test_should_use_contract_descriptor_when_available(
    monkeypatch,
    tmp_path,
):
    """When a valid contract descriptor is mounted, both adapters use its
    base_url and the shared resolver."""
    import json as _json
    import time as _time
    from litellm.secret_managers.kimi_native_contract import (
        KIMI_NATIVE_BASE_URL,
        KIMI_NATIVE_CONTRACT_PATH_ENV,
        KIMI_NATIVE_SCHEMA_VERSION,
        compute_canonical_digest,
    )

    credentials_path = tmp_path / "kimi-code.json"
    _write_credentials(credentials_path)
    monkeypatch.setenv(KIMI_CODE_CREDENTIAL_PATH_ENV, str(credentials_path))

    now = _time.time()
    contract_payload = {
        "schema_version": KIMI_NATIVE_SCHEMA_VERSION,
        "client_name": "kimi-code",
        "client_version": "2.0.0",
        "base_url": KIMI_NATIVE_BASE_URL,
        "user_agent": "kimi-code-cli/2.0.0",
        "issued_at": now - 60,
        "expires_at": now + 3600,
        "x_msh_platform": "kimi_code_cli",
        "x_msh_version": "2.0.0",
        "x_msh_device_name": "aawm-service-node",
        "x_msh_device_model": "aawm-managed",
        "x_msh_os_version": "linux-6.x",
        "x_msh_device_id": "0d3f8a2e-7b14-4c6a-9e5f-a1b2c3d4e5f6",
    }
    contract_payload["digest"] = compute_canonical_digest(contract_payload)
    contract_path = tmp_path / "contract.json"
    contract_path.write_text(_json.dumps(contract_payload), encoding="utf-8")
    monkeypatch.setenv(KIMI_NATIVE_CONTRACT_PATH_ENV, str(contract_path))

    codex_plan = await prepare_codex_kimi_chat_completions_adapter_route(
        request=_request(),
        prepared_request_body={
            "model": "kimi_code/k3",
            "input": "hello",
            "stream": False,
        },
        adapter_model="kimi_code/k3",
    )

    assert codex_plan.target_url == "https://api.kimi.com/coding/v1/chat/completions"
    assert codex_plan.api_base == KIMI_NATIVE_BASE_URL


# ---------------------------------------------------------------------------
# MS-030/MS-031: descriptor-present adapter consumer tests
# ---------------------------------------------------------------------------


def _write_contract_descriptor(
    tmp_path,
    monkeypatch,
    *,
    client_version: str = "0.29.1",
):
    """Write a valid contract descriptor and set the env path."""
    import time as _time
    from litellm.secret_managers.kimi_native_contract import (
        KIMI_NATIVE_BASE_URL,
        KIMI_NATIVE_CONTRACT_PATH_ENV,
        KIMI_NATIVE_SCHEMA_VERSION,
        compute_canonical_digest,
    )

    now = _time.time()
    payload = {
        "schema_version": KIMI_NATIVE_SCHEMA_VERSION,
        "client_name": "kimi-code",
        "client_version": client_version,
        "base_url": KIMI_NATIVE_BASE_URL,
        "user_agent": f"kimi-code-cli/{client_version}",
        "issued_at": now - 60,
        "expires_at": now + 3600,
        "x_msh_platform": "kimi_code_cli",
        "x_msh_version": client_version,
        "x_msh_device_name": "aawm-service-node",
        "x_msh_device_model": "aawm-managed",
        "x_msh_os_version": "linux-6.x",
        "x_msh_device_id": "0d3f8a2e-7b14-4c6a-9e5f-a1b2c3d4e5f6",
    }
    payload["digest"] = compute_canonical_digest(payload)
    contract_path = tmp_path / "contract.json"
    contract_path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setenv(KIMI_NATIVE_CONTRACT_PATH_ENV, str(contract_path))
    return contract_path


@pytest.mark.asyncio
async def test_should_use_builtin_identity_when_contract_required_but_missing_codex(
    monkeypatch,
    tmp_path,
):
    """MS-035: Codex adapter continues with the conservative built-in
    identity when the contract is required but the descriptor is absent; the
    route no longer fails solely for contract unavailability."""
    from litellm.secret_managers.kimi_native_contract import (
        KIMI_NATIVE_CONTRACT_PATH_ENV,
        KIMI_NATIVE_CONTRACT_REQUIRED_ENV,
    )

    credentials_path = tmp_path / "kimi-code.json"
    _write_credentials(credentials_path)
    monkeypatch.setenv(KIMI_CODE_CREDENTIAL_PATH_ENV, str(credentials_path))
    monkeypatch.delenv(KIMI_NATIVE_CONTRACT_PATH_ENV, raising=False)
    monkeypatch.setenv(KIMI_NATIVE_CONTRACT_REQUIRED_ENV, "true")

    plan = await prepare_codex_kimi_chat_completions_adapter_route(
        request=_request(),
        prepared_request_body={
            "model": "kimi_code/k3",
            "input": "hello",
            "stream": False,
        },
        adapter_model="kimi_code/k3",
    )

    assert plan.target_url == "https://api.kimi.com/coding/v1/chat/completions"
    assert plan.api_base == "https://api.kimi.com/coding/v1"


@pytest.mark.asyncio
async def test_should_use_builtin_identity_when_contract_required_but_missing_anthropic(
    monkeypatch,
    tmp_path,
):
    """MS-035: Anthropic adapter continues with the conservative built-in
    identity when the contract is required but the descriptor is absent; the
    route no longer fails solely for contract unavailability."""
    from litellm.secret_managers.kimi_native_contract import (
        KIMI_NATIVE_CONTRACT_PATH_ENV,
        KIMI_NATIVE_CONTRACT_REQUIRED_ENV,
    )

    credentials_path = tmp_path / "kimi-code.json"
    _write_credentials(credentials_path)
    monkeypatch.setenv(KIMI_CODE_CREDENTIAL_PATH_ENV, str(credentials_path))
    monkeypatch.delenv(KIMI_NATIVE_CONTRACT_PATH_ENV, raising=False)
    monkeypatch.setenv(KIMI_NATIVE_CONTRACT_REQUIRED_ENV, "true")

    plan = await prepare_anthropic_kimi_chat_completions_adapter_route(
        request=_request(),
        prepared_request_body={
            "model": "kimi_code/k3",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "hello"}],
            "stream": False,
        },
        adapter_model="kimi_code/k3",
    )

    assert plan.target_url == "https://api.kimi.com/coding/v1/chat/completions"
    assert plan.api_base == "https://api.kimi.com/coding/v1"


@pytest.mark.asyncio
async def test_should_emit_descriptor_headers_through_codex_adapter_e2e(
    monkeypatch,
    tmp_path,
    respx_mock,
):
    """End-to-end: descriptor-present Codex adapter request carries descriptor
    UA, all six X-Msh headers, Content-Type, and omits caller spoof headers."""
    credentials_path = tmp_path / "kimi-code.json"
    _write_credentials(credentials_path)
    monkeypatch.setenv(KIMI_CODE_CREDENTIAL_PATH_ENV, str(credentials_path))
    _write_contract_descriptor(tmp_path, monkeypatch, client_version="0.29.1")
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)

    respx_mock.post(KIMI_CODE_CHAT_COMPLETIONS_URL).respond(
        json={
            "id": "chatcmpl-kimi",
            "object": "chat.completion",
            "created": 1,
            "model": "k3",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "done"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
    )

    with (
        patch(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints._emit_adapted_route_access_log",
        ),
        patch(
            "litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints._record_adapted_completed_route_rollup_turn",
        ),
    ):
        await _handle_codex_kimi_chat_completions_adapter_route(
            endpoint="/v1/responses",
            request=_request(),
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=MagicMock(),
            prepared_request_body={
                "model": "kimi_code/k3",
                "input": "hello",
                "stream": False,
            },
            adapter_model="kimi_code/k3",
        )

    assert len(respx_mock.calls) == 1
    request = respx_mock.calls[0].request
    assert request.headers["User-Agent"] == "kimi-code-cli/0.29.1"
    assert request.headers["X-Msh-Platform"] == "kimi_code_cli"
    assert request.headers["X-Msh-Version"] == "0.29.1"
    assert request.headers["X-Msh-Device-Name"] == "aawm-service-node"
    assert request.headers["X-Msh-Device-Model"] == "aawm-managed"
    assert request.headers["X-Msh-Os-Version"] == "linux-6.x"
    assert request.headers["X-Msh-Device-Id"] == "0d3f8a2e-7b14-4c6a-9e5f-a1b2c3d4e5f6"
    assert request.headers["Content-Type"] == "application/json"
