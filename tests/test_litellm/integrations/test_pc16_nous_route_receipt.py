"""Nous OpenAI-like HTTP posts stamp the built request, not adapter kwargs."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest
from fastapi import Response

from litellm.integrations.aawm_session_history.pc16_cache_accounting import (
    _PC16_SEND_TOKEN,
    note_pc16_provider_send,
)
_SECRET = "secret-nous-body"


def _chat_response(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-nous-receipt",
            "object": "chat.completion",
            "created": 1,
            "model": "stealth/ox-alpha",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "PONG"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
        },
        request=request,
    )


def _logging_obj(messages: list[dict[str, str]]) -> Any:
    from litellm.litellm_core_utils.litellm_logging import Logging

    return Logging(
        model="stealth/ox-alpha",
        messages=messages,
        stream=False,
        call_type="completion",
        start_time=0,
        litellm_call_id="nous-receipt-call",
        function_id="nous-receipt",
    )


def _assert_receipt_digests_request(
    request: httpx.Request,
    logging_obj: Any,
    envelope: dict[str, Any],
) -> None:
    additional = logging_obj.model_call_details["additional_args"]
    assert additional["complete_input_dict"] is envelope
    assert _SECRET in json.loads(request.content)["messages"][0]["content"]
    receipt = additional["pc16_provider_send"]
    probe_additional: dict[str, Any] = {}
    note_pc16_provider_send(
        SimpleNamespace(model_call_details={"additional_args": probe_additional}),
        request,
    )
    assert probe_additional["pc16_provider_send"]["message_fingerprint"] == receipt["message_fingerprint"]
    assert receipt["_token"] is _PC16_SEND_TOKEN
    assert receipt["upstream_sent"] is True
    rendered = json.dumps({key: value for key, value in receipt.items() if key != "_token"})
    assert _SECRET not in rendered
    assert "pc16_provider_send" not in envelope


def _messages() -> list[dict[str, str]]:
    return [{"role": "user", "content": f"Reply with exactly the word PONG. {_SECRET}"}]


def _mock_transport(sent: list[httpx.Request]) -> httpx.MockTransport:
    def _handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return _chat_response(request)

    return httpx.MockTransport(_handler)


@pytest.mark.asyncio
async def test_nous_sdk_client_stamps_the_built_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
    from litellm.llms.openai.openai import OpenAIChatCompletion

    messages = _messages()
    logging_obj = _logging_obj(messages)
    sent: list[httpx.Request] = []
    monkeypatch.setattr(
        AsyncHTTPHandler,
        "_create_async_transport",
        staticmethod(lambda *args, **kwargs: _mock_transport(sent)),
    )

    response = await OpenAIChatCompletion().acompletion(
        messages=messages,
        optional_params={},
        litellm_params={},
        provider_config=litellm.NousChatConfig(),
        model="stealth/ox-alpha",
        model_response=litellm.ModelResponse(),
        logging_obj=logging_obj,
        timeout=httpx.Timeout(5.0),
        api_key="fixture-nous-sdk-async",
        api_base="https://inference-api.nousresearch.com/v1",
        max_retries=0,
    )

    envelope = logging_obj.model_call_details["additional_args"]["complete_input_dict"]
    assert len(sent) == 1
    assert json.loads(sent[0].content)["messages"] == envelope["messages"]
    _assert_receipt_digests_request(sent[0], logging_obj, envelope)
    assert response.choices[0].message.content == "PONG"


def test_nous_sdk_sync_client_stamps_the_built_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    from litellm.llms.openai.openai import OpenAIChatCompletion

    messages = _messages()
    logging_obj = _logging_obj(messages)
    sent: list[httpx.Request] = []

    def _handle_request(self: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        del self
        sent.append(request)
        return _chat_response(request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", _handle_request)
    response = OpenAIChatCompletion().completion(
        model_response=litellm.ModelResponse(),
        timeout=httpx.Timeout(5.0),
        optional_params={},
        litellm_params={},
        logging_obj=logging_obj,
        model="stealth/ox-alpha",
        messages=messages,
        api_key="fixture-nous-sdk-sync",
        api_base="https://inference-api.nousresearch.com/v1",
        custom_llm_provider="nous",
    )

    envelope = logging_obj.model_call_details["additional_args"]["complete_input_dict"]
    assert len(sent) == 1
    assert json.loads(sent[0].content)["messages"] == envelope["messages"]
    _assert_receipt_digests_request(sent[0], logging_obj, envelope)
    assert response.choices[0].message.content == "PONG"


@pytest.mark.asyncio
async def test_nous_credential_preflight_does_not_stamp_provider_send(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy._types import ProxyException
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import codex_candidate_calls
    from litellm.secret_managers import hermes_nous_auth
    from litellm.secret_managers.hermes_nous_auth import NousCredentialPreflightError

    sent: list[httpx.Request] = []

    async def _forbid_async_send(self: httpx.AsyncClient, request: httpx.Request, *args: Any, **kwargs: Any):
        del self, args, kwargs
        sent.append(request)
        raise AssertionError("credential preflight must not send")

    def _forbid_sync_send(self: httpx.Client, request: httpx.Request, *args: Any, **kwargs: Any):
        del self, args, kwargs
        sent.append(request)
        raise AssertionError("credential preflight must not send")

    def _raise_preflight() -> str:
        raise NousCredentialPreflightError(
            "Nous credential file is missing.",
            phase="credential_file_missing",
        )

    monkeypatch.setattr(httpx.AsyncClient, "send", _forbid_async_send)
    monkeypatch.setattr(httpx.Client, "send", _forbid_sync_send)
    monkeypatch.setattr(hermes_nous_auth, "load_nous_invoke_jwt", _raise_preflight)
    import litellm

    host: dict[str, Any] = {
        "__builtins__": __builtins__,
        "litellm": litellm,
        "httpx": httpx,
        "Response": Response,
        "HttpPassThroughEndpointHelpers": MagicMock(),
        "_annotate_request_scope_for_adapted_access_log": MagicMock(),
        "_build_adapted_route_rollup_kwargs": MagicMock(return_value={}),
        "_emit_adapted_route_access_log": MagicMock(),
        "BaseOpenAIPassThroughHandler": MagicMock(_assemble_headers=MagicMock(return_value={})),
    }
    codex_candidate_calls.install(host)
    bound = host["_handle_codex_nous_chat_completions_adapter_route"]
    with pytest.raises(ProxyException) as exc_info:
        await bound(
            endpoint="/v1/responses",
            request=MagicMock(headers={}, scope={}, state=MagicMock()),
            fastapi_response=MagicMock(spec=Response),
            user_api_key_dict=MagicMock(),
            prepared_request_body={
                "model": "nous/stealth/ox-alpha",
                "input": "Reply with exactly the word PONG.",
                "stream": False,
            },
            adapter_model="stealth/ox-alpha",
            use_alias_candidate_probe=False,
        )

    raised = exc_info.value
    assert raised.attempted_provider_call is False
    assert sent == []
    rendered = json.dumps(raised.detail)
    assert "pc16_provider_send" not in rendered
