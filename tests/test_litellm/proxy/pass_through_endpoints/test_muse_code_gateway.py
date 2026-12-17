import asyncio
import json
import logging
from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx
import pytest
from fastapi import FastAPI, HTTPException, Request, Response

from litellm._logging import (
    AawmRouteAccessLogReplacementFilter,
    clear_aawm_route_access_log_replacements,
    verbose_proxy_logger,
)
from litellm.proxy.aawm_route_logging import (
    clear_aawm_route_rollups,
    flush_aawm_route_rollups,
)
from litellm.proxy.pass_through_endpoints import muse_code_gateway
from litellm.proxy.response_api_endpoints import endpoints as responses_endpoints


class _RawAsyncByteStream(httpx.AsyncByteStream):
    def __init__(self, chunks: tuple[bytes, ...]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk

    async def aclose(self) -> None:
        return None


class _FailingRawAsyncByteStream(httpx.AsyncByteStream):
    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield b"event: response.created\ndata: {\"type\":\"response.created\"}\n\n"
        raise httpx.ReadError("Bearer upstream-stream-secret")

    async def aclose(self) -> None:
        return None


def _app() -> FastAPI:
    app = FastAPI()
    app.include_router(muse_code_gateway.router)
    app.include_router(responses_endpoints.router)
    return app


def _request(
    app: FastAPI,
    method: str,
    path: str,
    *,
    client_host: str = "127.0.0.1",
    content: bytes = b"",
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    async def _send() -> httpx.Response:
        transport = httpx.ASGITransport(
            app=app,
            client=(client_host, 49152),
        )
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            return await client.request(
                method,
                path,
                content=content,
                headers={} if headers is None else headers,
            )

    return asyncio.run(_send())


def _bearer_headers(token: str = "meta-oauth-secret-token") -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _muse_identity_headers(token: str = "meta-oauth-secret-token") -> dict[str, str]:
    return {
        **_bearer_headers(token),
        "x-client-id": "tbh:exec",
        "user-agent": "muse-build/1.1.1 (non-interactive; linux-x86_64; build abc)",
        "x-tbh-session-id": "11111111-1111-1111-1111-111111111111",
        "x-meta-ai-gateway-session-id": "11111111-1111-1111-1111-111111111111",
        "traceparent": "00-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-bbbbbbbbbbbbbbbb-01",
        "content-type": "application/json",
        "accept": "text/event-stream",
    }


def _build_uvicorn_access_record(
    *,
    method: str,
    full_path: str,
    status_code: int,
    client_addr: str = "172.18.0.1:49152",
) -> logging.LogRecord:
    return logging.LogRecord(
        name="uvicorn.access",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg='%s - "%s %s HTTP/%s" %d',
        args=(client_addr, method, full_path, "1.1", status_code),
        exc_info=None,
    )


def _set_upstream(
    monkeypatch: pytest.MonkeyPatch,
    handler: Any,
) -> list[httpx.Request]:
    requests: list[httpx.Request] = []

    def _recording_handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    monkeypatch.setattr(
        muse_code_gateway,
        "_get_upstream_transport",
        lambda: httpx.MockTransport(_recording_handler),
    )
    return requests


def _capture_muse_success_callback(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[Any, Any, Any, Any]]:
    from litellm.integrations.aawm_agent_identity import (
        aawm_agent_identity_instance,
    )

    records: list[tuple[Any, Any, Any, Any]] = []

    async def capture(kwargs: Any, result: Any, start_time: Any, end_time: Any) -> None:
        records.append((kwargs, result, start_time, end_time))

    monkeypatch.setattr(
        aawm_agent_identity_instance,
        "async_log_success_event",
        capture,
    )
    return records


def _muse_responses_payload(*, stream: bool = True) -> dict[str, Any]:
    return {
        "model": "muse-spark-1.3-contributor",
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": "Reply with the single word pong.",
            }
        ],
        "stream": stream,
        "store": False,
        "previous_response_id": "resp_meta_native_not_litellm",
        "prompt_cache_key": "tbh:main:11111111-1111-1111-1111-111111111111",
        "tools": [
            {
                "type": "namespace",
                "name": "muse",
                "description": "Muse Code tool set.",
                "tools": [
                    {
                        "type": "function",
                        "name": "bash",
                        "strict": True,
                        "parameters": {
                            "type": "object",
                            "additionalProperties": False,
                            "properties": {},
                            "required": [],
                        },
                    }
                ],
            }
        ],
    }


def _muse_responses_body(*, stream: bool = True) -> bytes:
    return json.dumps(_muse_responses_payload(stream=stream)).encode("utf-8")


def _muse_completed_sse(response: dict[str, Any]) -> bytes:
    event = {"type": "response.completed", "response": response}
    return (
        b"event: response.completed\n"
        + b"data: "
        + json.dumps(event, separators=(",", ":")).encode("utf-8")
        + b"\n\n"
        b"data: [DONE]\n\n"
    )


def _codex_responses_request(
    body: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
) -> Request:
    body_bytes = json.dumps(body).encode("utf-8")
    delivered = False

    async def _receive() -> dict[str, Any]:
        nonlocal delivered
        if delivered:
            return {"type": "http.disconnect"}
        delivered = True
        return {"type": "http.request", "body": body_bytes, "more_body": False}

    request_headers = {
        "content-type": "application/json",
        "user-agent": "codex-cli/0.144.6",
        **(headers or {}),
    }
    return Request(
        {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/openai_passthrough/v1/responses",
            "raw_path": b"/openai_passthrough/v1/responses",
            "query_string": b"",
            "headers": [
                (name.lower().encode("latin-1"), value.encode("latin-1"))
                for name, value in request_headers.items()
            ],
            "client": ("127.0.0.1", 1234),
            "server": ("testserver", 80),
        },
        _receive,
    )


@pytest.fixture(autouse=True)
def enable_muse_facade(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AAWM_MUSE_CODE_FACADE_ENABLED", "1")
    monkeypatch.setenv("AAWM_ROUTE_ROLLUP_INTERVAL_SECONDS", "60")
    monkeypatch.setenv("AAWM_MUSE_CODE_HIDDEN_RETRY_BUDGET_SECONDS", "5")

    async def _instant_sleep(*_args: object, **_kwargs: object) -> None:
        return None

    monkeypatch.setattr(muse_code_gateway.asyncio, "sleep", _instant_sleep)


@pytest.fixture(autouse=True)
def clear_gateway_route_log_state() -> Iterator[None]:
    clear_aawm_route_access_log_replacements()
    clear_aawm_route_rollups()
    yield
    clear_aawm_route_access_log_replacements()
    clear_aawm_route_rollups()


def test_muse_catalog_forwards_bearer_to_meta_and_returns_upstream_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog = {
        "object": "list",
        "data": [
            {
                "id": "muse-spark-1.3-contributor",
                "object": "model",
                "created": 1788320726,
                "owned_by": "meta",
            }
        ],
    }
    requests = _set_upstream(
        monkeypatch,
        lambda request: httpx.Response(
            200,
            json=catalog,
            headers={"content-type": "application/json"},
            request=request,
        ),
    )

    response = _request(
        _app(),
        "GET",
        "/muse-code/models",
        headers={
            **_bearer_headers(),
            "x-client-id": "tbh:exec",
            "user-agent": "muse-build/1.1.1 (non-interactive; linux-x86_64; build abc)",
            "accept": "*/*",
        },
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert response.json() == catalog
    assert len(requests) == 1
    assert str(requests[0].url) == "https://api.meta.ai/muse-code/models"
    assert requests[0].method == "GET"
    assert requests[0].headers["authorization"] == "Bearer meta-oauth-secret-token"
    assert requests[0].headers["x-client-id"] == "tbh:exec"
    assert "meta-oauth-secret-token" not in response.text


def test_muse_catalog_is_not_a_locally_synthesized_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    catalog = {
        "object": "list",
        "data": [
            {
                "id": "muse-spark-from-meta",
                "object": "model",
                "owned_by": "meta",
            }
        ],
    }
    _set_upstream(
        monkeypatch,
        lambda request: httpx.Response(200, json=catalog, request=request),
    )

    response = _request(
        _app(),
        "GET",
        "/muse-code/models",
        headers=_bearer_headers(),
    )

    ids = [row["id"] for row in response.json()["data"]]
    assert ids == ["muse-spark-from-meta"]
    assert "muse-spark-1.3-contributor" not in ids


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Basic meta-oauth-secret-token"},
        {"Authorization": "Bearer"},
        {"Authorization": "Bearer  meta-oauth-secret-token"},
        {"Authorization": "Bearer meta-oauth-secret-token extra"},
    ],
)
def test_muse_catalog_rejects_missing_or_malformed_bearers(
    headers: dict[str, str],
) -> None:
    response = _request(
        _app(),
        "GET",
        "/muse-code/models",
        headers=headers,
    )

    assert response.status_code == 401
    assert response.json()["detail"] == "Muse Code gateway authorization is invalid."
    assert "meta-oauth-secret-token" not in response.text


def test_muse_responses_forwards_unmodified_body_and_identity_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = _muse_responses_body(stream=False)
    requests = _set_upstream(
        monkeypatch,
        lambda request: httpx.Response(
            200,
            json={"id": "resp_meta", "model": "muse-spark-1.3-contributor"},
            headers={"content-type": "application/json", "x-request-id": "meta-rid"},
            request=request,
        ),
    )

    response = _request(
        _app(),
        "POST",
        "/responses",
        content=body,
        headers=_muse_identity_headers(),
    )

    assert response.status_code == 200
    assert response.json()["model"] == "muse-spark-1.3-contributor"
    assert len(requests) == 1
    assert str(requests[0].url) == "https://api.meta.ai/v1/responses"
    assert requests[0].method == "POST"
    assert requests[0].headers["authorization"] == "Bearer meta-oauth-secret-token"
    assert requests[0].headers["x-client-id"] == "tbh:exec"
    assert (
        requests[0].headers["x-tbh-session-id"]
        == "11111111-1111-1111-1111-111111111111"
    )
    assert (
        requests[0].headers["x-meta-ai-gateway-session-id"]
        == "11111111-1111-1111-1111-111111111111"
    )
    assert (
        requests[0].headers["traceparent"]
        == "00-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-bbbbbbbbbbbbbbbb-01"
    )
    forwarded = json.loads(requests[0].content)
    original = json.loads(body)
    assert forwarded == original
    assert forwarded["tools"][0]["type"] == "namespace"
    assert forwarded["previous_response_id"] == "resp_meta_native_not_litellm"
    assert forwarded["model"] == "muse-spark-1.3-contributor"
    assert "meta-oauth-secret-token" not in response.text


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_codex_muse_gateway_ingress_adapts_and_restores_apply_patch(
    monkeypatch: pytest.MonkeyPatch,
    stream: bool,
) -> None:
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        openai_proxy_route,
    )

    patch_text = "*** Begin Patch\n*** End Patch"
    from litellm.responses.litellm_completion_transformation.function_call_identity import (
        generate_responses_custom_tool_call_item_id,
    )

    custom_tool_item_id = generate_responses_custom_tool_call_item_id(
        "call_apply_patch"
    )
    function_call = {
        "type": "function_call",
        "id": "fc_apply_patch",
        "call_id": "call_apply_patch",
        "name": "apply_patch",
        "arguments": json.dumps({"input": patch_text}),
        "status": "completed",
    }
    response_body = {
        "object": "response",
        "id": "resp_muse_apply_patch",
        "status": "completed",
        "model": "muse-spark-1.3",
        "output": [function_call],
    }
    if stream:
        raw_sse = (
            "event: response.output_item.done\n"
            + "data: "
            + json.dumps(
                {
                    "type": "response.output_item.done",
                    "output_index": 0,
                    "item": function_call,
                }
            )
            + "\n\n"
            + "event: response.completed\n"
            + "data: "
            + json.dumps(
                {"type": "response.completed", "response": response_body}
            )
            + "\n\n"
        ).encode("utf-8")

        def upstream_response(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                stream=_RawAsyncByteStream((raw_sse,)),
                headers={"content-type": "text/event-stream"},
                request=request,
            )
    else:
        response_bytes = json.dumps(response_body).encode("utf-8")

        def upstream_response(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                content=response_bytes,
                headers={"content-type": "application/json"},
                request=request,
            )

    requests = _set_upstream(monkeypatch, upstream_response)
    monkeypatch.setattr(
        muse_code_gateway,
        "load_muse_code_server_bearer",
        lambda: "muse-host-bearer",
    )
    request_body = {
        "model": "muse-spark-1.3",
        "input": [
            {"type": "message", "role": "user", "content": "Apply this patch."}
        ],
        "stream": stream,
        "store": False,
        "tools": [
            {
                "type": "custom",
                "name": "apply_patch",
                "description": "Apply a patch to the workspace.",
                "format": {"type": "text"},
            }
        ],
        "tool_choice": {"type": "custom", "name": "apply_patch"},
    }

    response = await openai_proxy_route(
        endpoint="v1/responses",
        request=_codex_responses_request(
            request_body,
            headers={"authorization": "Bearer sk-litellm-test"},
        ),
        fastapi_response=Response(),
        user_api_key_dict=None,
    )

    assert len(requests) == 1
    assert requests[0].headers["authorization"] == "Bearer muse-host-bearer"
    forwarded = json.loads(requests[0].content)
    assert forwarded["model"] == "muse-spark-1.3"
    assert forwarded["tools"][0]["type"] == "function"
    assert forwarded["tools"][0]["name"] == "aawm_apply_patch"
    assert forwarded["tools"][0]["parameters"]["required"] == ["input"]
    assert forwarded["tool_choice"] == {
        "type": "function",
        "name": "aawm_apply_patch",
    }
    assert "litellm_metadata" not in forwarded

    if stream:
        rendered_chunks = [
            chunk.decode("utf-8") if isinstance(chunk, bytes) else str(chunk)
            async for chunk in response.body_iterator
        ]
        events = [
            json.loads(line.removeprefix("data: "))
            for line in "".join(rendered_chunks).splitlines()
            if line.startswith("data: ")
        ]
        output_item_done = next(
            event for event in events if event.get("type") == "response.output_item.done"
        )
        assert output_item_done["item"] == {
            "type": "custom_tool_call",
            "id": custom_tool_item_id,
            "call_id": "call_apply_patch",
            "name": "apply_patch",
            "input": patch_text,
            "status": "completed",
        }
    else:
        assert json.loads(response.body)["output"][0] == {
            "type": "custom_tool_call",
            "id": custom_tool_item_id,
            "call_id": "call_apply_patch",
            "name": "apply_patch",
            "input": patch_text,
            "status": "completed",
        }


def test_muse_responses_preserves_raw_sse_bytes_including_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _capture_muse_success_callback(monkeypatch)
    terminal_response = {
        "id": "resp_muse_native_usage",
        "object": "response",
        "status": "completed",
        "model": "muse-spark-1.3-contributor",
        "usage": {
            "input_tokens": 21976,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 29,
            "total_tokens": 22005,
        },
    }
    raw_sse = (
        b"event: response.created\n"
        b'data: {"type":"response.created","sequence_number":0}\n\n'
        b"event: response.in_progress\n"
        b'data: {"type":"response.in_progress","sequence_number":1}\n\n'
        b"event: response.completed\n"
        + b"data: "
        + json.dumps(
            {
                "type": "response.completed",
                "sequence_number": 2,
                "response": terminal_response,
            },
            separators=(",", ":"),
        ).encode("utf-8")
        + b"\n\n"
        b"event: response.subscription_usage\n"
        b'data: {"type":"response.subscription_usage","subscription":{"remaining":1}}\n\n'
        b"data: [DONE]\n\n"
    )
    _set_upstream(
        monkeypatch,
        lambda request: httpx.Response(
            200,
            stream=_RawAsyncByteStream((raw_sse,)),
            headers={"content-type": "text/event-stream", "x-request-id": "safe-trace"},
            request=request,
        ),
    )

    response = _request(
        _app(),
        "POST",
        "/responses",
        content=_muse_responses_body(),
        headers={
            **_muse_identity_headers(),
            "x-litellm-call-id": "caller-call-reused",
            "x-request-id": "caller-request-1",
        },
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.content == raw_sse
    assert response.content.index(b"response.created") < response.content.index(
        b"response.in_progress"
    )
    assert response.content.index(b"response.completed") < response.content.index(
        b"[DONE]"
    )
    assert len(captured) == 1
    kwargs, result, start_time, end_time = captured[0]
    assert kwargs["model"] == "muse-spark-1.3-contributor"
    assert kwargs["custom_llm_provider"] == "muse_code"
    assert kwargs["litellm_params"]["metadata"]["session_id"] == (
        "11111111-1111-1111-1111-111111111111"
    )
    assert kwargs["litellm_params"]["metadata"]["muse_code_response_id"] == (
        "resp_muse_native_usage"
    )
    assert kwargs["litellm_call_id"] == (
        "muse_code:response:resp_muse_native_usage"
    )
    assert kwargs["litellm_params"]["metadata"]["muse_code_client_request_id"] == (
        "caller-request-1"
    )
    assert kwargs["litellm_params"]["metadata"][
        "muse_code_client_litellm_call_id"
    ] == "caller-call-reused"
    assert "passthrough_logging_payload" not in kwargs
    assert result["usage"]["input_tokens_details"] == {
        "cached_tokens": 0
    }
    assert result["usage"]["prompt_tokens_details"] == {
        "cached_tokens": 0
    }
    assert start_time <= end_time
    from litellm.integrations.aawm_agent_identity import _build_session_history_record

    history_record = _build_session_history_record(
        kwargs=kwargs,
        result=result,
        start_time=start_time,
        end_time=end_time,
    )
    assert history_record is not None
    assert history_record["session_id"] == "11111111-1111-1111-1111-111111111111"
    assert history_record["provider"] == "muse_code"
    assert history_record["model"] == "muse-spark-1.3-contributor"
    assert history_record["input_tokens"] == 21976
    assert history_record["cache_read_input_tokens"] == 0
    assert history_record["output_tokens"] == 29
    assert history_record["provider_response_id"] == "resp_muse_native_usage"
    reference_cost = history_record["metadata"]
    assert reference_cost["reference_cost_status"] == "priced"
    assert reference_cost["reference_cost_total_usd"] == pytest.approx(0.02759325)
    assert reference_cost["reference_cost_basis_model"] == (
        "muse_code/muse-spark-1.3"
    )
    assert reference_cost["actual_invoice_cost_known"] is False


def test_muse_responses_missing_cached_usage_remains_unpriced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _capture_muse_success_callback(monkeypatch)
    terminal_response = {
        "object": "response",
        "status": "completed",
        "model": "muse-spark-1.3-contributor",
        "usage": {
            "input_tokens": 21976,
            "output_tokens": 29,
            "total_tokens": 22005,
        },
    }
    raw_sse = _muse_completed_sse(terminal_response)
    _set_upstream(
        monkeypatch,
        lambda request: httpx.Response(
            200,
            stream=_RawAsyncByteStream((raw_sse,)),
            headers={"content-type": "text/event-stream", "x-request-id": "upstream-1"},
            request=request,
        ),
    )

    response = _request(
        _app(),
        "POST",
        "/responses",
        content=_muse_responses_body(),
        headers=_muse_identity_headers(),
    )

    assert response.status_code == 200
    assert response.content == raw_sse
    assert len(captured) == 1
    kwargs, result, start_time, end_time = captured[0]
    assert "input_tokens_details" not in result["usage"]
    assert "prompt_tokens_details" not in result["usage"]
    from litellm.integrations.aawm_agent_identity import _build_session_history_record

    history_record = _build_session_history_record(
        kwargs=kwargs,
        result=result,
        start_time=start_time,
        end_time=end_time,
    )
    assert history_record is not None
    assert history_record["metadata"]["reference_cost_status"] == "unpriced"
    assert history_record["metadata"]["reference_cost_unpriced_reason"] == (
        "cache_token_count_unknown"
    )


def test_muse_responses_uses_upstream_request_id_without_faking_response_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _capture_muse_success_callback(monkeypatch)
    terminal_response = {
        "object": "response",
        "status": "completed",
        "model": "muse-spark-1.3-contributor",
        "usage": {
            "input_tokens": 21976,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 29,
            "total_tokens": 22005,
        },
    }
    raw_sse = _muse_completed_sse(terminal_response)
    _set_upstream(
        monkeypatch,
        lambda request: httpx.Response(
            200,
            stream=_RawAsyncByteStream((raw_sse,)),
            headers={
                "content-type": "text/event-stream",
                "x-request-id": "upstream-request-42",
            },
            request=request,
        ),
    )

    response = _request(
        _app(),
        "POST",
        "/responses",
        content=_muse_responses_body(),
        headers={
            **_muse_identity_headers(),
            "x-litellm-call-id": "caller-call-reused",
            "x-request-id": "caller-request-1",
        },
    )

    assert response.status_code == 200
    assert response.content == raw_sse
    assert len(captured) == 1
    kwargs, result, start_time, end_time = captured[0]
    assert kwargs["litellm_call_id"] == "muse_code:request:upstream-request-42"
    metadata = kwargs["litellm_params"]["metadata"]
    assert metadata["muse_code_upstream_request_id"] == "upstream-request-42"
    assert metadata["muse_code_client_request_id"] == "caller-request-1"
    assert metadata["muse_code_client_litellm_call_id"] == "caller-call-reused"
    assert "id" not in result
    from litellm.integrations.aawm_agent_identity import _build_session_history_record

    history_record = _build_session_history_record(
        kwargs=kwargs,
        result=result,
        start_time=start_time,
        end_time=end_time,
    )
    assert history_record is not None
    assert history_record["litellm_call_id"] == "muse_code:request:upstream-request-42"
    assert history_record["provider_response_id"] is None


def test_muse_responses_without_upstream_identity_skips_history_recording(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _capture_muse_success_callback(monkeypatch)
    terminal_response = {
        "object": "response",
        "status": "completed",
        "model": "muse-spark-1.3-contributor",
        "usage": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
    }
    raw_sse = _muse_completed_sse(terminal_response)
    _set_upstream(
        monkeypatch,
        lambda request: httpx.Response(
            200,
            stream=_RawAsyncByteStream((raw_sse,)),
            headers={"content-type": "text/event-stream"},
            request=request,
        ),
    )

    response = _request(
        _app(),
        "POST",
        "/responses",
        content=_muse_responses_body(),
        headers={
            **_muse_identity_headers(),
            "x-litellm-call-id": "caller-call-reused",
            "x-request-id": "caller-request-1",
        },
    )

    assert response.status_code == 200
    assert response.content == raw_sse
    assert captured == []


def test_muse_responses_incomplete_native_stream_does_not_record_usage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = _capture_muse_success_callback(monkeypatch)
    incomplete_response = {
        "id": "resp_muse_native_incomplete",
        "object": "response",
        "status": "incomplete",
        "model": "muse-spark-1.3-contributor",
        "usage": {"input_tokens": 100, "output_tokens": 5},
    }
    raw_sse = (
        b"event: response.incomplete\n"
        b"data: "
        + json.dumps(
            {"type": "response.incomplete", "response": incomplete_response},
            separators=(",", ":"),
        ).encode("utf-8")
        + b"\n\n"
        b"data: [DONE]\n\n"
    )
    _set_upstream(
        monkeypatch,
        lambda request: httpx.Response(
            200,
            stream=_RawAsyncByteStream((raw_sse,)),
            headers={"content-type": "text/event-stream"},
            request=request,
        ),
    )

    response = _request(
        _app(),
        "POST",
        "/responses",
        content=_muse_responses_body(),
        headers=_muse_identity_headers(),
    )

    assert response.status_code == 200
    assert response.content == raw_sse
    assert captured == []


def test_muse_responses_stream_read_failure_is_logged_without_asgi_exception(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    caplog.set_level(logging.ERROR, logger=verbose_proxy_logger.name)
    captured = _capture_muse_success_callback(monkeypatch)
    _set_upstream(
        monkeypatch,
        lambda request: httpx.Response(
            200,
            stream=_FailingRawAsyncByteStream(),
            headers={"content-type": "text/event-stream", "x-trace-id": "trace-123"},
            request=request,
        ),
    )

    response = _request(
        _app(),
        "POST",
        "/responses",
        content=_muse_responses_body(),
        headers=_muse_identity_headers(),
    )

    assert response.status_code == 200
    assert b"response.created" in response.content
    assert captured == []
    error_records = [
        record
        for record in caplog.records
        if record.name == verbose_proxy_logger.name
        and getattr(record, "failure_kind", None)
        == "gateway_upstream_stream_failed"
    ]
    assert len(error_records) == 1
    assert "upstream-stream-secret" not in error_records[0].getMessage()
    assert "meta-oauth-secret-token" not in error_records[0].getMessage()
    assert not error_records[0].exc_info
    rendered_rollup = "\n".join(flush_aawm_route_rollups(force=True))
    assert "upstream-stream-secret" not in rendered_rollup
    assert "meta-oauth-secret-token" not in rendered_rollup


def test_muse_responses_missing_bearer_fails_closed_without_credentials(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.WARNING, logger=verbose_proxy_logger.name)
    response = _request(
        _app(),
        "POST",
        "/responses",
        content=_muse_responses_body(),
        headers={
            "x-client-id": "tbh:exec",
            "user-agent": "muse-build/1.1.1",
            "content-type": "application/json",
        },
    )

    assert response.status_code == 401
    assert "meta-oauth-secret-token" not in response.text
    error_records = [
        record
        for record in caplog.records
        if record.name == verbose_proxy_logger.name
        and "Muse Code gateway surfaced handled client/provider error"
        in record.getMessage()
    ]
    assert len(error_records) == 1
    assert getattr(error_records[0], "route_family") == "muse_code"
    assert getattr(error_records[0], "failure_kind") == (
        "gateway_authentication_rejected"
    )
    combined = "\n".join(record.getMessage() for record in caplog.records)
    assert "meta-oauth-secret-token" not in combined
    assert "Authorization" not in combined


def test_non_muse_responses_is_not_forced_to_meta(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    auth_calls: list[str] = []

    async def _fake_auth(*args: Any, **kwargs: Any) -> None:
        auth_calls.append("user_api_key_auth")
        raise HTTPException(status_code=401, detail="invalid api key")

    monkeypatch.setattr(muse_code_gateway, "user_api_key_auth", _fake_auth)
    requests = _set_upstream(
        monkeypatch,
        lambda request: httpx.Response(200, json={"data": []}, request=request),
    )

    response = _request(
        _app(),
        "POST",
        "/responses",
        content=b'{"model":"gpt-4o","input":"hi"}',
        headers={
            "Authorization": "Bearer sk-litellm-virtual-key",
            "content-type": "application/json",
        },
    )

    assert response.status_code == 401
    assert requests == []
    assert auth_calls == ["user_api_key_auth"]


def test_muse_catalog_success_stamps_route_family_without_authorization(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    caplog.set_level(logging.WARNING, logger=verbose_proxy_logger.name)
    _set_upstream(
        monkeypatch,
        lambda request: httpx.Response(200, json={"object": "list", "data": []}, request=request),
    )

    response = _request(
        _app(),
        "GET",
        "/muse-code/models",
        client_host="172.18.0.1",
        headers=_bearer_headers(),
    )

    assert response.status_code == 200
    rendered_rollup = "\n".join(flush_aawm_route_rollups(force=True))
    assert "/muse-code/models" in rendered_rollup
    assert "muse_code/catalog" in rendered_rollup
    assert "meta-oauth-secret-token" not in rendered_rollup
    assert "Authorization" not in rendered_rollup
    access_filter = AawmRouteAccessLogReplacementFilter()
    assert (
        access_filter.filter(
            _build_uvicorn_access_record(
                method="GET",
                full_path="/muse-code/models",
                status_code=200,
            )
        )
        is False
    )


def test_muse_responses_failure_stamps_route_family_without_authorization(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    caplog.set_level(logging.WARNING, logger=verbose_proxy_logger.name)
    upstream_body = (
        b'{"error":{"message":"Authentication Error","type":"authentication_error",'
        b'"code":"invalid_api_key"}}'
    )
    _set_upstream(
        monkeypatch,
        lambda request: httpx.Response(
            401,
            content=upstream_body,
            headers={"content-type": "application/json"},
            request=request,
        ),
    )

    response = _request(
        _app(),
        "POST",
        "/responses",
        content=_muse_responses_body(),
        headers=_muse_identity_headers(),
    )

    assert response.status_code == 401
    assert response.content == upstream_body
    error_records = [
        record
        for record in caplog.records
        if record.name == verbose_proxy_logger.name
        and "Muse Code gateway surfaced handled client/provider error"
        in record.getMessage()
    ]
    assert len(error_records) == 1
    assert getattr(error_records[0], "route_family") == "muse_code"
    assert getattr(error_records[0], "failure_kind") == "gateway_upstream_non_success"
    assert "meta-oauth-secret-token" not in error_records[0].getMessage()
    rendered_rollup = "\n".join(flush_aawm_route_rollups(force=True))
    assert "muse-spark-1.3-contributor" in rendered_rollup
    assert "meta-oauth-secret-token" not in rendered_rollup


def test_muse_responses_rollup_shows_request_reasoning_effort(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _muse_responses_payload(stream=False)
    payload["reasoning"] = {"effort": "high"}
    _set_upstream(
        monkeypatch,
        lambda request: httpx.Response(
            200,
            json={"id": "resp_meta", "model": "muse-spark-1.3-contributor"},
            headers={"content-type": "application/json"},
            request=request,
        ),
    )

    response = _request(
        _app(),
        "POST",
        "/responses",
        content=json.dumps(payload).encode("utf-8"),
        headers=_muse_identity_headers(),
    )

    assert response.status_code == 200
    rendered_rollup = "\n".join(flush_aawm_route_rollups(force=True))
    assert "muse-spark-1.3-contributor:high" in rendered_rollup
    assert "muse-spark-1.3-contributor:none" not in rendered_rollup


def test_muse_responses_rollup_shows_muse_tui_max_as_request_ultra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _muse_responses_payload(stream=False)
    payload["reasoning"] = {"effort": "ultra"}
    _set_upstream(
        monkeypatch,
        lambda request: httpx.Response(
            200,
            json={"id": "resp_meta", "model": "muse-spark-1.3-contributor"},
            headers={"content-type": "application/json"},
            request=request,
        ),
    )

    response = _request(
        _app(),
        "POST",
        "/responses",
        content=json.dumps(payload).encode("utf-8"),
        headers=_muse_identity_headers(),
    )

    assert response.status_code == 200
    rendered_rollup = "\n".join(flush_aawm_route_rollups(force=True))
    assert "muse-spark-1.3-contributor:ultra" in rendered_rollup
    assert "muse-spark-1.3-contributor:none" not in rendered_rollup


def test_muse_responses_retries_transient_429_without_failed_rollup(
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    caplog.set_level(logging.INFO, logger=verbose_proxy_logger.name)
    payload = _muse_responses_payload(stream=False)
    payload["reasoning"] = {"effort": "high"}
    calls = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(
                429,
                json={
                    "error": {
                        "message": "Service temporarily unavailable. Please retry."
                    }
                },
                headers={"retry-after": "0"},
                request=request,
            )
        return httpx.Response(
            200,
            json={"id": "resp_meta", "model": "muse-spark-1.3-contributor"},
            headers={"content-type": "application/json"},
            request=request,
        )

    _set_upstream(monkeypatch, _handler)

    response = _request(
        _app(),
        "POST",
        "/responses",
        content=json.dumps(payload).encode("utf-8"),
        headers=_muse_identity_headers(),
    )

    assert response.status_code == 200
    assert calls["n"] == 2
    warning_records = [
        record
        for record in caplog.records
        if record.name == verbose_proxy_logger.name
        and "surfaced handled client/provider error" in record.getMessage()
    ]
    assert warning_records == []
    retry_records = [
        record
        for record in caplog.records
        if record.name == verbose_proxy_logger.name
        and getattr(record, "failure_kind", None)
        == "gateway_upstream_transient_retry"
    ]
    assert len(retry_records) == 1
    rendered_rollup = "\n".join(flush_aawm_route_rollups(force=True))
    assert "muse-spark-1.3-contributor:high" in rendered_rollup
    assert "[Failed]" not in rendered_rollup
    assert "Request: [Failed]" not in rendered_rollup
    assert "Service temporarily unavailable" not in rendered_rollup


def test_disabled_facade_catalog_handler_is_not_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AAWM_MUSE_CODE_FACADE_ENABLED", raising=False)
    requests = _set_upstream(
        monkeypatch,
        lambda request: httpx.Response(200, json={"data": []}, request=request),
    )

    response = _request(_app(), "GET", "/muse-code/models", headers=_bearer_headers())

    assert response.status_code == 404
    assert response.json() == {"detail": "Not Found"}
    assert requests == []


@pytest.mark.asyncio
async def test_muse_candidate_upstream_400_does_not_copy_content_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import Request

    upstream_message = (
        'only `"auto"` is supported for `tool_choice`. '
        '`"none"`, `"required"`, and named function choices are not currently '
        "supported"
    )
    upstream_body = json.dumps({"error": {"message": upstream_message}}).encode(
        "utf-8"
    )
    _set_upstream(
        monkeypatch,
        lambda request: httpx.Response(
            400,
            content=upstream_body,
            headers={
                "content-type": "application/json",
                "retry-after": "2",
                "x-request-id": "muse-req-1",
            },
            request=request,
        ),
    )
    monkeypatch.setattr(
        muse_code_gateway,
        "load_muse_code_server_bearer",
        lambda: "muse-host-bearer",
    )
    request = Request(
        {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/openai_passthrough/v1/responses",
            "raw_path": b"/openai_passthrough/v1/responses",
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"user-agent", b"codex-cli/0.144.6"),
            ],
            "client": ("127.0.0.1", 1234),
            "server": ("testserver", 80),
        }
    )

    with pytest.raises(HTTPException) as caught:
        await muse_code_gateway.proxy_muse_code_responses_candidate(
            request,
            {
                "model": "muse-spark-1.3-contributor",
                "input": "hi",
                "tool_choice": "required",
            },
        )

    exc = caught.value
    assert exc.status_code == 400
    assert upstream_message in str(exc.detail)
    header_names = {name.lower() for name in (exc.headers or {})}
    assert "content-length" not in header_names
    assert (exc.headers or {}).get("retry-after") == "2"
    assert (exc.headers or {}).get("x-request-id") == "muse-req-1"
    assert (exc.headers or {}).get("content-type") == "application/json"


@pytest.mark.asyncio
async def test_codex_muse_candidate_adapts_stock_tool_search_and_continuation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fastapi import Request

    function_tool = {
        "type": "function",
        "name": "read_file",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    }
    tool_search = {
        "type": "tool_search",
        "execution": "client",
        "description": "Search deferred tool definitions.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query for deferred tools.",
                },
                "limit": {
                    "type": "number",
                    "description": "Maximum number of tools to return. Defaults to 8.",
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    }
    namespace_tool = {
        "type": "namespace",
        "name": "apps",
        "tools": [
            {
                "type": "function",
                "name": "list_events",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                },
            }
        ],
    }
    search_call = {
        "type": "tool_search_call",
        "id": "ts_1",
        "call_id": "call_tool_search_1",
        "execution": "client",
        "arguments": {"query": "calendar tools", "limit": None},
    }
    search_output = {
        "type": "tool_search_output",
        "id": "ts_2",
        "call_id": "call_tool_search_1",
        "status": "completed",
        "execution": "client",
        "tools": [
            {
                "type": "function",
                "name": "create_event",
                "namespace": "calendar",
                "parameters": {
                    "type": "object",
                    "properties": {"title": {"type": "string"}},
                    "required": ["title"],
                },
            }
        ],
    }
    provider_response = {
        "id": "resp_meta_tool_search",
        "model": "muse-spark-1.3-contributor",
        "output": [search_call],
    }
    provider_response_body = json.dumps(provider_response).encode("utf-8")
    requests = _set_upstream(
        monkeypatch,
        lambda request: httpx.Response(
            200,
            content=provider_response_body,
            headers={"content-type": "application/json"},
            request=request,
        ),
    )
    monkeypatch.setattr(
        muse_code_gateway,
        "load_muse_code_server_bearer",
        lambda: "muse-host-bearer",
    )
    request = Request(
        {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/openai_passthrough/v1/responses",
            "raw_path": b"/openai_passthrough/v1/responses",
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"user-agent", b"codex-cli/0.144.6"),
            ],
            "client": ("127.0.0.1", 1234),
            "server": ("testserver", 80),
        }
    )

    response = await muse_code_gateway.proxy_muse_code_responses_candidate(
        request,
        {
            "model": "muse-spark-1.3-contributor",
            "input": [search_call, search_output],
            "previous_response_id": "resp_meta_tool_search",
            "stream": False,
            "tools": [function_tool, tool_search, namespace_tool],
        },
    )

    assert response.status_code == 200
    assert response.body == provider_response_body
    assert len(requests) == 1
    forwarded = json.loads(requests[0].content)
    forwarded_search = json.loads(json.dumps(tool_search))
    forwarded_search["parameters"]["properties"]["limit"]["type"] = [
        "number",
        "null",
    ]
    forwarded_search["parameters"]["required"].append("limit")
    assert forwarded["tools"] == [function_tool, forwarded_search, namespace_tool]
    assert "strict" not in forwarded["tools"][1]
    assert forwarded["input"] == [search_call, search_output]
    assert forwarded["previous_response_id"] == "resp_meta_tool_search"


def test_native_muse_request_forwards_identity_headers_unmodified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = _muse_responses_body(stream=False)
    requests = _set_upstream(
        monkeypatch,
        lambda request: httpx.Response(
            200,
            json={"id": "resp_meta", "model": "muse-spark-1.3-contributor"},
            headers={"content-type": "application/json"},
            request=request,
        ),
    )
    headers = _muse_identity_headers()
    headers["x-api-version"] = "1.0.0"

    response = _request(
        _app(),
        "POST",
        "/responses",
        content=body,
        headers=headers,
    )

    assert response.status_code == 200
    outbound = requests[0].headers
    assert outbound["user-agent"] == headers["user-agent"]
    assert outbound["x-client-id"] == "tbh:exec"
    assert outbound["x-api-version"] == "1.0.0"
    assert outbound["x-tbh-session-id"] == headers["x-tbh-session-id"]
    assert (
        outbound["x-meta-ai-gateway-session-id"]
        == headers["x-meta-ai-gateway-session-id"]
    )
    assert outbound["authorization"] == headers["Authorization"]
    assert json.loads(requests[0].content) == json.loads(body)


@pytest.mark.asyncio
async def test_codex_muse_outbound_headers_use_native_contract_and_keep_attribution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = _set_upstream(
        monkeypatch,
        lambda request: httpx.Response(
            200,
            json={"id": "resp_meta_headers", "model": "muse-spark-1.3-contributor"},
            headers={"content-type": "application/json"},
            request=request,
        ),
    )
    monkeypatch.setattr(
        muse_code_gateway,
        "load_muse_code_server_bearer",
        lambda: "muse-host-bearer",
    )
    session_id = "22222222-2222-2222-2222-222222222222"
    codex_user_agent = "codex_exec/0.172.0"
    request = Request(
        {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/openai_passthrough/v1/responses",
            "raw_path": b"/openai_passthrough/v1/responses",
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"accept", b"text/event-stream"),
                (b"authorization", b"Bearer litellm-virtual-key"),
                (b"user-agent", codex_user_agent.encode("latin-1")),
                (b"originator", b"codex_exec"),
                (b"x-client-id", b"codex-cli"),
                (b"x-api-version", b"2026-01-01"),
                (b"session_id", session_id.encode("latin-1")),
                (b"x-tbh-session-id", b"codex-session-must-not-pass"),
            ],
            "client": ("127.0.0.1", 1234),
            "server": ("testserver", 80),
        }
    )
    tool = {
        "type": "function",
        "name": "read_file",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "limit": {"type": "number", "description": "Optional line cap."},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    }

    response = await muse_code_gateway.proxy_muse_code_responses_candidate(
        request,
        {
            "model": "muse-spark-1.3-contributor",
            "input": "Reply exactly pong.",
            "stream": False,
            "tools": [tool],
        },
    )

    assert response.status_code == 200
    assert len(requests) == 1
    outbound = requests[0].headers
    assert outbound["user-agent"] == muse_code_gateway.MUSE_CODE_OUTBOUND_USER_AGENT
    assert outbound["user-agent"].startswith(
        muse_code_gateway.MUSE_CODE_USER_AGENT_PREFIX
    )
    assert outbound["x-client-id"] == muse_code_gateway.MUSE_CODE_OUTBOUND_CLIENT_ID
    assert outbound["x-client-id"].startswith(
        muse_code_gateway.MUSE_CODE_CLIENT_ID_PREFIX
    )
    assert "x-api-version" not in outbound
    assert outbound["x-tbh-session-id"] == session_id
    assert outbound["x-meta-ai-gateway-session-id"] == session_id
    assert outbound["x-tbh-thread-id"] == session_id
    assert outbound["x-tbh-agent-role"] == muse_code_gateway.MUSE_CODE_OUTBOUND_AGENT_ROLE
    assert (
        outbound["x-tbh-contributor-mode"]
        == muse_code_gateway.MUSE_CODE_OUTBOUND_CONTRIBUTOR_MODE
    )
    assert outbound["authorization"] == "Bearer muse-host-bearer"
    assert "litellm-virtual-key" not in outbound["authorization"]
    assert codex_user_agent not in outbound["user-agent"]
    assert outbound.get("x-client-id") != "codex-cli"
    assert "originator" not in {name.lower() for name in outbound}
    attribution = muse_code_gateway.muse_code_adapted_client_attribution(request)
    assert attribution["user_agent"] == codex_user_agent
    assert attribution["client_id"] == "codex-cli"
    assert attribution["originator"] == "codex_exec"
    forwarded = json.loads(requests[0].content)
    limit_schema = forwarded["tools"][0]["parameters"]["properties"]["limit"]
    assert limit_schema["type"] == "number"
    assert limit_schema["description"] == "Optional line cap."
    assert forwarded["tools"][0]["parameters"]["required"] == ["path"]
    assert muse_code_gateway.muse_code_adapted_client_attribution(request)[
        "user_agent"
    ] == codex_user_agent


@pytest.mark.asyncio
async def test_codex_muse_body_session_id_fills_native_session_headers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stock Codex stores the thread id in the body, not a session header."""

    requests = _set_upstream(
        monkeypatch,
        lambda request: httpx.Response(
            200,
            json={"id": "resp_body_session", "model": "muse-spark-1.3-contributor"},
            headers={"content-type": "application/json"},
            request=request,
        ),
    )
    monkeypatch.setattr(
        muse_code_gateway,
        "load_muse_code_server_bearer",
        lambda: "muse-host-bearer",
    )
    session_id = "33333333-3333-3333-3333-333333333333"
    body = {
        "model": "muse-spark-1.3-contributor",
        "input": "Reply exactly pong.",
        "stream": False,
        "prompt_cache_key": session_id,
    }
    request = _codex_responses_request(body)

    response = await muse_code_gateway.proxy_muse_code_responses_candidate(
        request,
        body,
    )

    assert response.status_code == 200
    assert len(requests) == 1
    outbound = requests[0].headers
    assert "session_id" not in {name.lower() for name in request.headers}
    assert outbound["x-tbh-session-id"] == session_id
    assert outbound["x-meta-ai-gateway-session-id"] == session_id
    assert outbound["x-tbh-thread-id"] == session_id
    assert outbound["user-agent"] == muse_code_gateway.MUSE_CODE_OUTBOUND_USER_AGENT
    assert outbound["x-client-id"] == muse_code_gateway.MUSE_CODE_OUTBOUND_CLIENT_ID
    assert "x-api-version" not in outbound


@pytest.mark.asyncio
async def test_codex_muse_omits_tools_meta_subscription_rejects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = _set_upstream(
        monkeypatch,
        lambda request: httpx.Response(
            200,
            json={"id": "resp_meta_tools", "model": "muse-spark-1.3-contributor"},
            headers={"content-type": "application/json"},
            request=request,
        ),
    )
    monkeypatch.setattr(
        muse_code_gateway,
        "load_muse_code_server_bearer",
        lambda: "muse-host-bearer",
    )
    kept_tool = {
        "type": "function",
        "name": "exec_command",
        "parameters": {
            "type": "object",
            "properties": {"cmd": {"type": "string"}},
            "required": ["cmd"],
        },
    }
    rejected = [
        {"type": "function", "name": name, "parameters": {"type": "object"}}
        for name in (
            "request_user_input",
            "get_goal",
            "create_goal",
            "update_goal",
        )
    ]
    empty_namespace = {
        "type": "namespace",
        "name": "goals",
        "tools": rejected[1:],
    }
    nonempty_namespace = {
        "type": "namespace",
        "name": "workspace",
        "tools": [kept_tool, rejected[0]],
    }
    body = {
        "model": "muse-spark-1.3-contributor",
        "input": "Reply exactly pong.",
        "stream": False,
        "tools": [kept_tool, empty_namespace, nonempty_namespace, *rejected],
    }
    request = _codex_responses_request(body)

    response = await muse_code_gateway.proxy_muse_code_responses_candidate(
        request,
        body,
    )

    assert response.status_code == 200
    forwarded = json.loads(requests[0].content)
    assert forwarded["tools"] == [
        kept_tool,
        {**nonempty_namespace, "tools": [kept_tool]},
    ]


@pytest.mark.asyncio
async def test_codex_muse_normalizes_generated_app_plugin_descriptions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parameters = {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    }
    app_tools = {
        "type": "namespace",
        "name": "mcp__codex_apps__github",
        "description": "GitHub operations.",
        "tools": [
            {
                "type": "function",
                "name": "create_issue",
                "description": "Create an issue at https://github.com/o-an-issue",
                "parameters": parameters,
            },
            {
                "type": "function",
                "name": "create_page",
                "description": "Create a page. Approval required before external changes. ",
                "parameters": parameters,
            },
        ],
    }
    custom_tool = {
        "type": "function",
        "name": "custom_search",
        "description": " Custom search. This tool is part of plugin `Custom`.",
        "parameters": parameters,
    }
    forwarded_bodies = []
    for labeled in (False, True):
        body = {
            "model": "muse-spark-1.3-contributor",
            "input": "Reply exactly pong.",
            "stream": False,
            "tools": [json.loads(json.dumps(app_tools)), custom_tool],
        }
        if labeled:
            descriptions = [
                "Create an issue at https://github.com/o-an-issue. This tool is part of plugin `GitHub`.",
                "Create a page. Approval required before external changes. This tool is part of plugin `GitHub`.",
            ]
            for tool, description in zip(body["tools"][0]["tools"], descriptions, strict=True):
                tool["description"] = description
        original_body = json.loads(json.dumps(body))
        requests = _set_upstream(
            monkeypatch,
            lambda request: httpx.Response(
                200,
                json={
                    "id": "resp_meta_app_tools",
                    "model": "muse-spark-1.3-contributor",
                },
                headers={"content-type": "application/json"},
                request=request,
            ),
        )
        monkeypatch.setattr(
            muse_code_gateway,
            "load_muse_code_server_bearer",
            lambda: "muse-host-bearer",
        )
        request = _codex_responses_request(body)

        response = await muse_code_gateway.proxy_muse_code_responses_candidate(request, body)

        assert response.status_code == 200
        assert len(requests) == 1
        forwarded_bodies.append(json.loads(requests[0].content))
        assert body == original_body

    assert forwarded_bodies[0]["tools"] == forwarded_bodies[1]["tools"]
    assert forwarded_bodies[0]["tools"][0]["tools"] == [
        {
            **app_tools["tools"][0],
            "description": "Create an issue at https://github.com/o-an-issue.",
        },
        {
            **app_tools["tools"][1],
            "description": "Create a page. Approval required before external changes.",
        },
    ]
    assert forwarded_bodies[0]["tools"][1] == custom_tool


@pytest.mark.asyncio
async def test_codex_muse_stream_records_function_call_usage(  # noqa: PLR0915
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.integrations.aawm_session_history.record import (
        _build_session_history_record,
    )

    function_call = {
        "type": "function_call",
        "id": "fc_pwd",
        "call_id": "call_pwd",
        "name": "exec_command",
        "arguments": "{\"cmd\":\"pwd\"}",
        "status": "completed",
    }
    completed = {
        "type": "response.completed",
        "response": {
            "id": "resp_pwd",
            "status": "completed",
            "model": "muse-spark-1.3-contributor",
            "output": [function_call],
            "usage": {
                "input_tokens": 1000,
                "input_tokens_details": {"cached_tokens": 400},
                "output_tokens": 100,
                "total_tokens": 1100,
            },
        },
    }
    sse = (
        b"event: response.output_item.done\n"
        + b"data: "
        + json.dumps(
            {"type": "response.output_item.done", "item": function_call},
            separators=(",", ":"),
        ).encode()
        + b"\n\n"
        + b"event: response.completed\n"
        + b"data: "
        + json.dumps(completed, separators=(",", ":")).encode()
        + b"\n\n"
        + b"data: [DONE]\n\n"
    )
    class _ReplayStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield sse

        async def aclose(self) -> None:
            return None

    requests = _set_upstream(
        monkeypatch,
        lambda request: httpx.Response(
            200,
            stream=_ReplayStream(),
            headers={"content-type": "text/event-stream"},
            request=request,
        ),
    )
    monkeypatch.setattr(
        muse_code_gateway,
        "load_muse_code_server_bearer",
        lambda: "muse-host-bearer",
    )
    from litellm.integrations.aawm_agent_identity import (
        aawm_agent_identity_instance,
    )

    recorded: list[Any] = []

    async def capture(
        kwargs: Any, result: Any, start_time: Any, end_time: Any, **extra: Any
    ) -> None:
        recorded.append((kwargs, result, start_time, end_time))

    monkeypatch.setattr(
        aawm_agent_identity_instance,
        "async_log_success_event",
        capture,
    )
    session_id = "44444444-4444-4444-4444-444444444444"
    body = {
        "model": "muse-spark-1.3-contributor",
        "input": "Run pwd.",
        "stream": True,
        "prompt_cache_key": session_id,
    }
    request = _codex_responses_request(body, headers={"session_id": session_id})

    response = await muse_code_gateway.proxy_muse_code_responses_candidate(
        request,
        body,
    )

    assert response.status_code == 200
    rendered = b""
    body_iterator = getattr(response, "body_iterator", None)
    assert body_iterator is not None
    async for chunk in body_iterator:
        rendered += chunk if isinstance(chunk, bytes) else str(chunk).encode()
    assert b"function_call" in rendered
    assert len(requests) == 1
    parsed = muse_code_gateway._response_output_items_from_sse(rendered)
    assert any(item.get("type") == "function_call" for item in parsed)
    assert len(recorded) == 1
    kwargs, result, start_time, end_time = recorded[0]
    assert result["id"] == "resp_pwd"
    assert result["model"] == "muse-spark-1.3-contributor"
    assert result["usage"]["input_tokens"] == 1000
    assert result["usage"]["output_tokens"] == 100
    assert result["output"] == [function_call]
    metadata = kwargs["litellm_params"]["metadata"]
    assert metadata["client_user_agent"] == "codex-cli/0.144.6"
    assert metadata["muse_code_inbound_client"]["user_agent"] == (
        "codex-cli/0.144.6"
    )
    assert metadata["tags"] == ["route:muse_code", "muse-code", "codex-cli"]
    assert "muse-native-cli" not in metadata["tags"]
    record = _build_session_history_record(
        kwargs=kwargs,
        result=result,
        start_time=start_time,
        end_time=end_time,
    )
    assert record is not None
    assert record.get("litellm_call_id")
    assert record.get("session_id") == session_id
    assert record["provider"] == "muse_code"
    assert record["model"] == "muse-spark-1.3-contributor"
    assert record["provider_response_id"] == "resp_pwd"
    assert record["input_tokens"] == 1000
    assert record["output_tokens"] == 100
    assert record["cache_read_input_tokens"] == 400
    assert record["tool_call_count"] == 1
    assert record["tool_names"] == ["exec_command"]
    assert record["tool_activity"][0]["tool_name"] == "exec_command"
    assert record["tool_activity"][0]["arguments"] == {"cmd": "pwd"}
    assert record["metadata"]["request_tags"] == [
        "route:muse_code",
        "muse-code",
        "codex-cli",
    ]
    assert record["metadata"]["reference_cost_status"] == "priced"
    assert record["metadata"]["reference_cost_total_usd"] == pytest.approx(0.001235)
    assert record["metadata"]["actual_invoice_cost_known"] is False


@pytest.mark.asyncio
async def test_codex_muse_alias_adapts_apply_patch_for_resolved_wonder_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        _perform_codex_auto_agent_muse_code_responses_request,
    )
    from litellm.responses.litellm_completion_transformation.function_call_identity import (
        generate_responses_custom_tool_call_item_id,
    )

    patch_text = "*** Begin Patch\n*** End Patch"
    custom_tool_item_id = generate_responses_custom_tool_call_item_id(
        "call_wonder_apply_patch"
    )
    provider_response = {
        "object": "response",
        "id": "resp_wonder_apply_patch",
        "status": "completed",
        "model": "muse-wonder-1.0-contributor",
        "output": [
            {
                "type": "function_call",
                "id": "fc_wonder_apply_patch",
                "call_id": "call_wonder_apply_patch",
                "name": "apply_patch",
                "arguments": json.dumps({"input": patch_text}),
                "status": "completed",
            }
        ],
    }
    provider_response_body = json.dumps(provider_response).encode("utf-8")
    requests = _set_upstream(
        monkeypatch,
        lambda request: httpx.Response(
            200,
            content=provider_response_body,
            headers={"content-type": "application/json"},
            request=request,
        ),
    )
    monkeypatch.setattr(
        muse_code_gateway,
        "load_muse_code_server_bearer",
        lambda: "muse-host-bearer",
    )
    request = _codex_responses_request({"model": "sota-meta"})
    request_body = {
        "model": "sota-meta",
        "input": [
            {"type": "message", "role": "user", "content": "Apply this patch."}
        ],
        "stream": False,
        "store": False,
        "tools": [
            {
                "type": "custom",
                "name": "apply_patch",
                "description": "Apply a patch to the workspace.",
                "format": {"type": "text"},
            }
        ],
        "tool_choice": {"type": "custom", "name": "apply_patch"},
    }

    response = await _perform_codex_auto_agent_muse_code_responses_request(
        request=request,
        candidate={
            "route_family": "muse_code",
            "model": "muse-wonder-1.0-contributor",
        },
        request_body=request_body,
    )

    assert len(requests) == 1
    forwarded = json.loads(requests[0].content)
    assert forwarded["model"] == "muse-wonder-1.0-contributor"
    assert forwarded["tools"][0]["type"] == "function"
    assert forwarded["tools"][0]["name"] == "aawm_apply_patch"
    assert forwarded["tool_choice"] == {
        "type": "function",
        "name": "aawm_apply_patch",
    }
    restored_item = json.loads(response.body)["output"][0]
    assert {
        key: restored_item[key]
        for key in (
            "type",
            "id",
            "call_id",
            "name",
            "input",
            "status",
        )
    } == {
        "type": "custom_tool_call",
        "id": custom_tool_item_id,
        "call_id": "call_wonder_apply_patch",
        "name": "apply_patch",
        "input": patch_text,
        "status": "completed",
    }
    assert restored_item["aawm_route_identity"]["producer_model"] == (
        "muse-wonder-1.0-contributor"
    )


@pytest.mark.asyncio
async def test_codex_muse_alias_lazy_stream_records_usage_and_tool_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.integrations.aawm_session_history.record import (
        _build_session_history_record,
    )
    from litellm.proxy.pass_through_endpoints import llm_passthrough_endpoints

    monkeypatch.setattr(
        llm_passthrough_endpoints,
        "_AAWM_VALIDATE_RESPONSES_STREAM_MAX_BUFFERED_CHUNKS",
        0,
    )
    function_call = {
        "type": "function_call",
        "id": "fc_lazy_pwd",
        "call_id": "call_lazy_pwd",
        "name": "exec_command",
        "arguments": "{\"cmd\":\"pwd\"}",
        "status": "completed",
    }
    response_body = {
        "id": "resp_lazy_pwd",
        "object": "response",
        "status": "completed",
        "model": "muse-wonder-1.0-contributor",
        "output": [function_call],
        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
    }
    completed_event = (
        "event: response.completed\n"
        + "data: "
        + json.dumps(
            {"type": "response.completed", "response": response_body},
            separators=(",", ":"),
        )
        + "\n\n"
    ).encode()
    terminal_blocks = b"data: [DONE]\n\n"
    split_at = completed_event.index(b"\n\n") + 2

    class _LazyStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield completed_event[:split_at]
            await asyncio.sleep(0.01)
            yield completed_event[split_at:]
            yield terminal_blocks

        async def aclose(self) -> None:
            return None

    _set_upstream(
        monkeypatch,
        lambda request: httpx.Response(
            200,
            stream=_LazyStream(),
            headers={"content-type": "text/event-stream"},
            request=request,
        ),
    )
    monkeypatch.setattr(
        muse_code_gateway,
        "load_muse_code_server_bearer",
        lambda: "muse-host-bearer",
    )
    recorded = _capture_muse_success_callback(monkeypatch)
    session_id = "77777777-7777-4777-8777-777777777777"
    body = {
        "model": "sota-meta",
        "input": "Run pwd.",
        "stream": True,
        "prompt_cache_key": session_id,
    }
    request = _codex_responses_request(body, headers={"session_id": session_id})
    response = await llm_passthrough_endpoints._perform_codex_auto_agent_muse_code_responses_request(
        request=request,
        candidate={
            "route_family": "muse_code",
            "model": "muse-wonder-1.0-contributor",
        },
        request_body=body,
    )

    rendered = bytearray()
    sent_messages: list[dict[str, Any]] = []

    async def _receive() -> dict[str, Any]:
        await asyncio.sleep(3600)
        return {"type": "http.disconnect"}

    async def _send(message: dict[str, Any]) -> None:
        sent_messages.append(message)

    await response(request.scope, _receive, _send)
    for message in sent_messages:
        if message["type"] == "http.response.body":
            rendered.extend(message.get("body", b""))

    assert bytes(rendered).endswith(terminal_blocks)
    assert len(recorded) == 1
    kwargs, result, start_time, end_time = recorded[0]
    record = _build_session_history_record(
        kwargs=kwargs,
        result=result,
        start_time=start_time,
        end_time=end_time,
    )
    assert record is not None
    assert record["input_tokens"] == 10
    assert record["output_tokens"] == 5
    assert record["tool_call_count"] == 1
    assert record["tool_activity"][0]["arguments"] == {"cmd": "pwd"}


@pytest.mark.asyncio
@pytest.mark.parametrize("managed_alias", [False, True])
async def test_codex_muse_stream_without_usage_records_one_completed_send(
    monkeypatch: pytest.MonkeyPatch,
    managed_alias: bool,
) -> None:
    from litellm.integrations.aawm_session_history.record import (
        _build_session_history_record,
    )

    function_call = {
        "type": "function_call",
        "id": "fc_fallback_pwd",
        "call_id": "call_fallback_pwd",
        "name": "exec_command",
        "arguments": "{\"cmd\":\"pwd\"}",
        "status": "completed",
    }
    response_body = {
        "id": "resp_fallback_pwd",
        "object": "response",
        "status": "completed",
        "model": "muse-spark-1.3-contributor",
        "output": [function_call],
    }
    sse = (
        "event: response.output_item.done\n"
        + "data: "
        + json.dumps(
            {"type": "response.output_item.done", "item": function_call},
            separators=(",", ":"),
        )
        + "\n\n"
    ).encode() + _muse_completed_sse(response_body)
    _set_upstream(
        monkeypatch,
        lambda request: httpx.Response(
            200,
            stream=_RawAsyncByteStream((sse,)),
            headers={"content-type": "text/event-stream"},
            request=request,
        ),
    )
    monkeypatch.setattr(
        muse_code_gateway,
        "load_muse_code_server_bearer",
        lambda: "muse-host-bearer",
    )
    recorded = _capture_muse_success_callback(monkeypatch)
    session_id = "88888888-8888-4888-8888-888888888888"
    model = "sota-meta" if managed_alias else "muse-spark-1.3-contributor"
    body = {
        "model": model,
        "input": "Run pwd.",
        "stream": True,
        "prompt_cache_key": session_id,
    }
    headers = {
        "session_id": session_id,
        "authorization": "Bearer muse-test-bearer",
    }

    request = _codex_responses_request(body, headers=headers)
    if managed_alias:
        from litellm.proxy.pass_through_endpoints import llm_passthrough_endpoints

        response = await llm_passthrough_endpoints._perform_codex_auto_agent_muse_code_responses_request(
            request=request,
            candidate={
                "route_family": "muse_code",
                "model": "muse-spark-1.3-contributor",
            },
            request_body=body,
        )
    else:
        response = await muse_code_gateway.maybe_proxy_muse_code_responses(request)
        assert response is not None

    async def _receive() -> dict[str, Any]:
        await asyncio.sleep(3600)
        return {"type": "http.disconnect"}

    async def _send(_message: dict[str, Any]) -> None:
        return None

    await response(request.scope, _receive, _send)

    assert len(recorded) == 1
    kwargs, result, start_time, end_time = recorded[0]
    assert isinstance(result, dict)
    assert "usage" not in result
    assert result["id"] == "resp_fallback_pwd"
    assert kwargs["litellm_call_id"] == "muse_code:response:resp_fallback_pwd"
    record = _build_session_history_record(
        kwargs=kwargs,
        result=result,
        start_time=start_time,
        end_time=end_time,
    )
    assert record is not None
    assert record["tool_call_count"] == 1
    assert record["tool_activity"][0]["arguments"] == {"cmd": "pwd"}


@pytest.mark.asyncio
async def test_codex_muse_alias_stream_resolves_after_host_install(  # noqa: PLR0915
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The installed alias performer must see helpers added after install."""

    from litellm.integrations.aawm_session_history.record import (
        _build_session_history_record,
    )
    from litellm.proxy.pass_through_endpoints.llm_passthrough_endpoints import (
        _perform_codex_auto_agent_muse_code_responses_request,
    )

    function_call = {
        "type": "function_call",
        "id": "fc_alias_pwd",
        "call_id": "call_alias_pwd",
        "name": "exec_command",
        "arguments": "{\"cmd\":\"pwd\"}",
        "status": "completed",
    }
    completed = {
        "type": "response.completed",
        "response": {
            "id": "resp_alias_pwd",
            "object": "response",
            "status": "completed",
            "model": "muse-wonder-1.0-contributor",
            "output": [function_call],
            "usage": {
                "input_tokens": 1000,
                "input_tokens_details": {"cached_tokens": 400},
                "output_tokens": 100,
                "total_tokens": 1100,
            },
        },
    }
    sse = (
        b"event: response.completed\n"
        + b"data: "
        + json.dumps(completed, separators=(",", ":")).encode()
        + b"\n\n"
        + b"event: response.subscription_usage\n"
        + b'data: {"type":"response.subscription_usage","subscription":{"remaining":1}}\n\n'
        + b"data: [DONE]\n\n"
    )

    class _ReplayStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield sse

        async def aclose(self) -> None:
            return None

    requests = _set_upstream(
        monkeypatch,
        lambda request: httpx.Response(
            200,
            stream=_ReplayStream(),
            headers={"content-type": "text/event-stream"},
            request=request,
        ),
    )
    monkeypatch.setattr(
        muse_code_gateway,
        "load_muse_code_server_bearer",
        lambda: "muse-host-bearer",
    )
    recorded = _capture_muse_success_callback(monkeypatch)
    session_id = "55555555-5555-5555-5555-555555555555"
    request = _codex_responses_request(
        {"model": "sota-meta", "stream": True},
        headers={
            "x-litellm-call-id": "muse-alias-litellm-call",
            "x-request-id": "muse-alias-client-request",
        },
    )

    response = await _perform_codex_auto_agent_muse_code_responses_request(
        request=request,
        candidate={
            "route_family": "muse_code",
            "model": "muse-wonder-1.0-contributor",
        },
        request_body={
            "model": "muse-wonder-1.0-contributor",
            "input": "Run pwd.",
            "stream": True,
            "prompt_cache_key": session_id,
            "litellm_metadata": {
                "agent_role": "muse-worker",
                "agent_id": "66666666-6666-4666-8666-666666666666",
                "thread_source": "subagent",
                "requested_model_alias": "sota-meta",
            },
            "tools": [
                {
                    "type": "function",
                    "name": "exec_command",
                    "parameters": {
                        "type": "object",
                        "properties": {"cmd": {"type": "string"}},
                        "required": ["cmd"],
                    },
                }
            ],
        },
    )

    assert response.status_code == 200
    assert len(requests) == 1
    rendered = b""
    async for chunk in response.body_iterator:
        rendered += chunk if isinstance(chunk, bytes) else str(chunk).encode()
    assert b"exec_command" in rendered
    assert b"aawm_route_identity" in rendered
    assert b"response.subscription_usage" not in rendered
    forwarded = json.loads(requests[0].content)
    assert forwarded["model"] == "muse-wonder-1.0-contributor"
    for field in ("litellm_metadata", "agent_role", "agent_id", "thread_source"):
        assert field not in forwarded
    assert len(recorded) == 1
    usage_kwargs, usage_result, usage_start, usage_end = recorded[0]
    assert usage_result["model"] == "muse-wonder-1.0-contributor"
    assert usage_result["usage"]["input_tokens"] == 1000
    assert usage_result["usage"]["output_tokens"] == 100
    assert usage_result["output"] == [function_call]
    usage_metadata = usage_kwargs["litellm_params"]["metadata"]
    assert usage_metadata["session_id"] == session_id
    assert usage_metadata["requested_model_alias"] == "sota-meta"
    assert usage_metadata["client_user_agent"] == "codex-cli/0.144.6"
    assert usage_metadata["agent_role"] == "muse-worker"
    assert usage_metadata["agent_id"] == "66666666-6666-4666-8666-666666666666"
    assert usage_metadata["thread_source"] == "subagent"
    assert usage_metadata["tags"] == ["route:muse_code", "muse-code", "codex-cli"]
    assert "muse-native-cli" not in usage_metadata["tags"]
    usage_record = _build_session_history_record(
        kwargs=usage_kwargs,
        result=usage_result,
        start_time=usage_start,
        end_time=usage_end,
    )
    assert usage_record is not None
    assert usage_record["provider"] == "muse_code"
    assert usage_record["model"] == "muse-wonder-1.0-contributor"
    assert usage_record["provider_response_id"] == "resp_alias_pwd"
    assert usage_record["input_tokens"] == 1000
    assert usage_record["output_tokens"] == 100
    assert usage_record["cache_read_input_tokens"] == 400
    assert usage_record["inbound_model_alias"] == "sota-meta"
    assert usage_record["agent_name"] == "muse-worker"
    assert usage_record["agent_id"] == "66666666-6666-4666-8666-666666666666"
    assert usage_record["tool_call_count"] == 1
    assert usage_record["tool_names"] == ["exec_command"]
    assert usage_record["tool_activity"][0]["arguments"] == {"cmd": "pwd"}
    assert usage_record["metadata"]["request_tags"] == [
        "route:muse_code",
        "muse-code",
        "codex-cli",
    ]
    assert usage_record["metadata"]["reference_cost_status"] == "priced"
    assert usage_record["metadata"]["reference_cost_total_usd"] == pytest.approx(
        0.00448
    )
    assert usage_record["metadata"]["actual_invoice_cost_known"] is False
