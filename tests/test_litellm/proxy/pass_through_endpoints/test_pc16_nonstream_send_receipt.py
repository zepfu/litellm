"""Non-stream pass-through history callbacks receive the prepared-send receipt."""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest
from starlette.requests import Request

_SECRET = "secret-nous-body"


def _request() -> Request:
    return Request(
        {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "https",
            "path": "/v1/chat/completions",
            "raw_path": b"/v1/chat/completions",
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
            "client": ("127.0.0.1", 9),
            "server": ("inference-api.nousresearch.com", 443),
        }
    )


def _sent_body() -> dict[str, Any]:
    return {
        "model": "stealth/ox-alpha",
        "messages": [
            {
                "role": "user",
                "content": f"Reply with exactly the word PONG. {_SECRET}",
            }
        ],
    }


def _minimal_hashed_principal() -> dict[str, str]:
    """Hash an sk- test key the way UserAPIKeyAuth stores it.

    The callback receives only that hash. A raw key, a typed 64-hex string,
    and a hashed-jwt value are not a principal.
    """

    from litellm.proxy._types import UserAPIKeyAuth

    authenticated = UserAPIKeyAuth(api_key="sk-pc16-nonstream-receipt")
    token = authenticated.token
    assert isinstance(token, str) and token
    assert not token.startswith(("sk-", "bearer ", "hashed-jwt-"))
    return {"token": token}


def _message_fingerprint(messages: list[dict[str, str]]) -> list[Any]:
    from litellm.integrations.aawm_session_history.pc16_cache_comparison import (
        bound_pc16_request,
    )

    bounded = bound_pc16_request(
        {
            "attempt_id": "provider-send",
            "messages": messages,
            "outbound": messages,
        }
    )
    fingerprint = bounded["message_fingerprint"]
    assert isinstance(fingerprint, list) and fingerprint
    return fingerprint


class _HistoryCallback:
    def __init__(self) -> None:
        self.kwargs: dict[str, Any] | None = None

    async def async_log_success_event(
        self,
        kwargs: dict[str, Any],
        response_obj: Any,
        start_time: datetime,
        end_time: datetime,
    ) -> None:
        self.kwargs = kwargs
        from litellm.integrations.aawm_agent_identity import (
            aawm_agent_identity_instance,
        )

        await aawm_agent_identity_instance.async_log_success_event(
            kwargs,
            response_obj,
            start_time,
            end_time,
        )


def _logging_obj(additional: dict[str, Any], sent_body: dict[str, Any]) -> MagicMock:
    logging_obj = MagicMock()
    logging_obj.call_type = "pass_through_endpoint"
    logging_obj.dynamic_success_callbacks = None
    logging_obj.dynamic_async_success_callbacks = None
    logging_obj.model_call_details = {
        "additional_args": additional,
        "messages": [
            {"role": "user", "content": sent_body["messages"][0]["content"]},
        ],
        "litellm_params": {"metadata": {}},
    }
    return logging_obj


async def _send_nonstream(
    logging_obj: MagicMock,
    sent_body: dict[str, Any],
) -> dict[str, Any]:
    from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
        HttpPassThroughEndpointHelpers,
    )

    sent: list[httpx.Request] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return httpx.Response(
            200,
            json={"id": "chatcmpl-nous-receipt", "object": "chat.completion"},
            request=request,
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        response = await HttpPassThroughEndpointHelpers.non_streaming_http_request_handler(
            request=_request(),
            async_client=client,
            url=httpx.URL("https://inference-api.nousresearch.com/v1/chat/completions"),
            headers={"content-type": "application/json"},
            _parsed_body=sent_body,
            prefer_stream_for_unknown_content=True,
            logging_obj=logging_obj,
        )
        await response.aclose()
    assert len(sent) == 1
    observed = json.loads(sent[0].content)
    assert observed["messages"] == sent_body["messages"]
    return observed


@pytest.mark.asyncio
async def test_nonstream_passthrough_history_callback_receives_send_receipt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.pass_through_endpoints.success_handler import (
        PassThroughEndpointLogging,
    )

    envelope = {"messages": [{"role": "user", "content": "envelope-not-sent"}]}
    additional: dict[str, Any] = {"complete_input_dict": envelope}
    sent_body = _sent_body()
    logging_obj = _logging_obj(additional, sent_body)
    observed = await _send_nonstream(logging_obj, sent_body)
    assert additional["complete_input_dict"] is envelope

    queued: list[dict[str, Any]] = []
    monkeypatch.setattr(
        "litellm.integrations.aawm_agent_identity._enqueue_session_history_record",
        queued.append,
    )
    history = _HistoryCallback()
    logging_obj.get_combined_callback_list.side_effect = [[], [history]]
    start = datetime.now()
    await PassThroughEndpointLogging()._handle_logging(
        logging_obj=logging_obj,
        standard_logging_response_object={
            "id": "chatcmpl-nous-receipt",
            "model": "stealth/ox-alpha",
            "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
        },
        result="",
        start_time=start,
        end_time=start + timedelta(seconds=1),
        cache_hit=False,
        model="stealth/ox-alpha",
        custom_llm_provider="nous",
        call_type="pass_through_endpoint",
        litellm_call_id="nous-nonstream-receipt",
        user_api_key_dict=_minimal_hashed_principal(),
        litellm_params={
            "metadata": {
                "session_id": "pc16-nonstream-receipt",
                "logical_call_id": "nous-nonstream-receipt",
                "litellm_environment": "dev",
                "client_name": "codex-tui",
                "passthrough_route_family": "nous_chat",
                "user_api_key_request_route": "/v1/chat/completions",
            }
        },
        standard_logging_object={
            "metadata": {},
            "request_tags": [],
            "model": "stealth/ox-alpha",
        },
        standard_callback_dynamic_params={"turn_off_message_logging": True},
    )

    assert additional["complete_input_dict"] is envelope
    assert history.kwargs is not None
    callback_additional = history.kwargs["additional_args"]
    assert "complete_input_dict" not in callback_additional
    receipt = callback_additional["pc16_provider_send"]
    expected = _message_fingerprint(observed["messages"])
    assert receipt["message_fingerprint"] == expected
    assert receipt["upstream_sent"] is True
    visible = {key: value for key, value in receipt.items() if key != "_token"}
    rendered_receipt = json.dumps(visible)
    assert _SECRET not in rendered_receipt
    assert "envelope-not-sent" not in rendered_receipt
    assert history.kwargs["messages"] == [
        {"role": "user", "content": "redacted-by-litellm"}
    ]
    assert len(queued) == 1
    evidence = queued[0]["metadata"]["pc16_cache_evidence_v1"]
    assert evidence["comparison"]["reason"] != "final_wire_unavailable"
    assert evidence["bounded_attempt"]["message_fingerprint"] == expected
    rendered_evidence = json.dumps(evidence)
    assert _SECRET not in rendered_evidence
    assert "envelope-not-sent" not in rendered_evidence
    assert "sk-pc16-nonstream-receipt" not in rendered_evidence
    assert _message_fingerprint(envelope["messages"]) != expected
