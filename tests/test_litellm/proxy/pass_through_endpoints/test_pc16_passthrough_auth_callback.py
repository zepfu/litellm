"""Pass-through callbacks keep the verified key hash, not the auth object."""

import asyncio
import json
import sys
import types
from datetime import datetime
from typing import Any, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import litellm
from litellm.integrations.aawm_session_history.pc16_cache_accounting import (
    _authenticated_principal,
)
from litellm.integrations.aawm_agent_identity import (
    _build_session_history_record,
)
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.proxy._types import UserAPIKeyAuth, hash_token
from litellm.proxy.pass_through_endpoints.pass_through_endpoints import (
    HttpPassThroughEndpointHelpers,
    pass_through_request,
)
from litellm.proxy.pass_through_endpoints.streaming_handler import (
    PassThroughStreamingHandler,
)
from litellm.types.passthrough_endpoints.pass_through_endpoints import (
    PassthroughStandardLoggingPayload,
)
from litellm.types.utils import StandardPassThroughResponseObject

_FAKE_KEY = "sk-fake"
_FORGED_HASH = "ab" * 32


class _Headers(dict):
    def get(self, key, default=None):
        return super().get(key, default)


class _Query:
    def __iter__(self):
        return iter(())

    def items(self):
        return ()


class _State:
    pass


class _Request:
    def __init__(self, body: dict, *, unverified: bool = False):
        self.headers = _Headers()
        self.query_params = _Query()
        self.method = "POST"
        self.url = "http://localhost:4000/custom/endpoint"
        self.state = _State()
        self.state.aawm_prompt_cache_auth_unverified = unverified
        self._body = body

    async def body(self) -> bytes:
        return json.dumps(self._body).encode("utf-8")


class _Callback(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.kwargs: Optional[dict] = None
        self.response_obj: Any = None
        self.start_time: Any = None
        self.end_time: Any = None

    async def async_log_success_event(
        self,
        kwargs,
        response_obj,
        start_time,
        end_time,
    ) -> None:
        self.kwargs = kwargs
        self.response_obj = response_obj
        self.start_time = start_time
        self.end_time = end_time


def _authorized_user() -> UserAPIKeyAuth:
    user = UserAPIKeyAuth(
        api_key=_FAKE_KEY,
        user_id="pc16-user",
        team_id="pc16-team",
    )
    user.user = {"id": "raw-user", "api_key": _FAKE_KEY, "token": _FAKE_KEY}
    return user


def _contains_secret(value: Any, seen: Optional[set[int]] = None) -> bool:
    if seen is None:
        seen = set()
    marker = id(value)
    if marker in seen:
        return False
    if isinstance(value, (str, bytes)):
        text = value.decode("utf-8", "ignore") if isinstance(value, bytes) else value
        return _FAKE_KEY in text or "raw-user" in text
    if isinstance(value, UserAPIKeyAuth):
        return True
    if not isinstance(value, (dict, list, tuple)):
        return False
    seen.add(marker)
    items = value.values() if isinstance(value, dict) else value
    return any(_contains_secret(item, seen) for item in items)


def _install_proxy_logging_stub() -> None:
    """The ingress imports proxy_logging_obj. This venv cannot load proxy_server.

    The stub only returns the request body from the pre-call hook. Auth kwargs
    are still built by the real pass-through request.
    """

    module = sys.modules.get("litellm.proxy.proxy_server")
    if module is None or not hasattr(module, "proxy_logging_obj"):
        module = types.ModuleType("litellm.proxy.proxy_server")
        sys.modules["litellm.proxy.proxy_server"] = module

    class _Logging:
        async def pre_call_hook(self, user_api_key_dict, data, call_type):
            del user_api_key_dict, call_type
            return data

        async def post_call_failure_hook(self, **kwargs):
            del kwargs
            return None

    module.general_settings = {}
    module.proxy_logging_obj = _Logging()


def _metadata(kwargs: dict, verified_hash: str) -> dict:
    litellm_params = kwargs["litellm_params"]
    principal = kwargs["user_api_key_dict"]
    assert not isinstance(principal, UserAPIKeyAuth)
    assert principal.get("token") == verified_hash
    assert "api_key" not in principal
    assert "api_key_hash" not in principal
    assert "user_api_key_hash" not in principal
    assert "user_id" not in principal
    assert "team_id" not in principal
    assert "user_api_key_dict" not in litellm_params
    metadata = litellm_params["metadata"]
    assert isinstance(metadata, dict)
    assert _authenticated_principal(kwargs, metadata) == verified_hash
    assert _authenticated_principal(kwargs, metadata) != _FORGED_HASH
    return metadata


@pytest.mark.asyncio
async def test_passthrough_callback_keeps_principal_hash_without_auth_object():
    """An authorized pass-through still reaches history with only the hash."""

    user = _authorized_user()
    verified_hash = hash_token(_FAKE_KEY)
    assert user.api_key == verified_hash
    assert user.token == verified_hash
    _install_proxy_logging_stub()
    callback = _Callback()
    previous_callbacks = list(litellm._async_success_callback)
    litellm._async_success_callback.append(callback)
    response_payload = b'{"id":"resp-pc16","object":"chat.completion"}'
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.headers = {"content-type": "application/json"}
    mock_response.content = response_payload
    mock_response.text = response_payload.decode("utf-8")
    mock_response.json.return_value = json.loads(response_payload)
    mock_response.raise_for_status.return_value = None
    mock_response.aread = AsyncMock(return_value=response_payload)
    mock_response.aclose = AsyncMock()
    request_body = {
        "model": "gpt-4",
        "messages": [{"role": "user", "content": "hi"}],
        "litellm_metadata": {
            "user_api_key_hash": _FORGED_HASH,
            "user_api_key": _FORGED_HASH,
            "user_api_key_dict": {"token": _FORGED_HASH},
            "token": _FORGED_HASH,
            "api_key": _FORGED_HASH,
            "user": {"id": "forged-user"},
        },
    }
    scheduled: list[asyncio.Task] = []
    real_create_task = asyncio.create_task

    def _track_task(coro, *args, **kwargs):
        task = real_create_task(coro, *args, **kwargs)
        scheduled.append(task)
        return task

    try:
        with patch("httpx.AsyncClient.send", return_value=mock_response), patch(
            "httpx.AsyncClient.request",
            return_value=mock_response,
        ), patch("asyncio.create_task", _track_task):
            response = await pass_through_request(
                request=_Request(request_body),
                target="https://example.invalid/custom/endpoint",
                custom_headers={},
                user_api_key_dict=user,
            )
            done = await asyncio.gather(*scheduled, return_exceptions=True)
    finally:
        litellm._async_success_callback = previous_callbacks

    failures = [item for item in done if isinstance(item, Exception)]
    assert failures == []

    assert response.status_code == 200
    assert callback.kwargs is not None
    metadata = _metadata(callback.kwargs, verified_hash)
    assert metadata["user_api_key_hash"] == verified_hash
    assert metadata["user_api_key_hash"] != _FORGED_HASH
    assert not _contains_secret(callback.kwargs)
    record = _build_session_history_record(
        kwargs=callback.kwargs,
        result=callback.response_obj,
        start_time=callback.start_time,
        end_time=callback.end_time,
    )
    assert record is not None
    durable = record["metadata"]
    assert isinstance(durable, dict)
    assert "user_api_key_dict" not in durable
    assert not _contains_secret(durable)
    assert not _contains_secret(record)


_XAI_STREAM_RESULT = StandardPassThroughResponseObject(
    response=(
        'data: {"id":"chatcmpl-xai","object":"chat.completion.chunk",'
        '"model":"grok-2","choices":[{"index":0,"delta":{"content":"ok"}}]}\n\n'
        "data: [DONE]\n"
    )
)


def _streaming_logging_obj() -> LiteLLMLoggingObj:
    return LiteLLMLoggingObj(
        model="grok-2",
        messages=[],
        stream=True,
        call_type="pass_through_endpoint",
        start_time=datetime.now(),
        litellm_call_id="pc16-stream-callback",
        function_id="pc16-stream-callback",
    )


def _streaming_kwargs(
    user: UserAPIKeyAuth,
    *,
    unverified: bool = False,
) -> tuple[LiteLLMLoggingObj, dict]:
    _install_proxy_logging_stub()
    logging_obj = _streaming_logging_obj()
    kwargs = HttpPassThroughEndpointHelpers._init_kwargs_for_pass_through_endpoint(
        request=_Request({}, unverified=unverified),
        user_api_key_dict=user,
        passthrough_logging_payload=PassthroughStandardLoggingPayload(
            url="https://api.x.ai/v1/chat/completions",
            request_body={},
        ),
        logging_obj=logging_obj,
        _parsed_body={
            "litellm_metadata": {
                "user_api_key_hash": _FORGED_HASH,
                "user_api_key": _FORGED_HASH,
                "user_api_key_dict": {"token": _FORGED_HASH},
                "token": _FORGED_HASH,
                "api_key": _FORGED_HASH,
            }
        },
        litellm_call_id="pc16-stream-callback",
    )
    kwargs["custom_llm_provider"] = "xai"
    return logging_obj, kwargs


async def _dispatch_stream_callback(
    logging_obj: LiteLLMLoggingObj,
    kwargs: dict,
) -> _Callback:
    callback = _Callback()
    previous_callbacks = list(litellm._async_success_callback)
    litellm._async_success_callback.append(callback)
    started = datetime.now()
    try:
        await PassThroughStreamingHandler._dispatch_streaming_success_callbacks(
            litellm_logging_obj=logging_obj,
            standard_logging_response_object=_XAI_STREAM_RESULT,
            start_time=started,
            end_time=datetime.now(),
            kwargs=kwargs,
            handler_branch_state=["initial"],
        )
    finally:
        litellm._async_success_callback = previous_callbacks
    return callback


@pytest.mark.asyncio
async def test_streaming_callback_keeps_verified_principal_hash():
    """Streaming sync carries the reduced token onto the success callback."""

    user = _authorized_user()
    verified_hash = hash_token(_FAKE_KEY)
    logging_obj, kwargs = _streaming_kwargs(user)
    metadata = kwargs["litellm_params"]["metadata"]
    assert _authenticated_principal(kwargs, metadata) == verified_hash
    assert _authenticated_principal(kwargs, metadata) != _FORGED_HASH
    PassThroughStreamingHandler._sync_logging_obj_model_call_details_from_kwargs(
        logging_obj,
        kwargs,
    )
    assert (
        _authenticated_principal(logging_obj.model_call_details, metadata)
        == verified_hash
    )
    callback = await _dispatch_stream_callback(logging_obj, kwargs)
    assert callback.kwargs is not None
    assert _authenticated_principal(callback.kwargs, metadata) == verified_hash
    assert callback.kwargs["user_api_key_dict"] == {"token": verified_hash}
    assert "user_api_key_dict" not in callback.kwargs["litellm_params"]
    assert not _contains_secret(callback.kwargs)

    unverified_logging, unverified_kwargs = _streaming_kwargs(user, unverified=True)
    unverified_metadata = unverified_kwargs["litellm_params"]["metadata"]
    assert _authenticated_principal(unverified_kwargs, unverified_metadata) is None
    PassThroughStreamingHandler._sync_logging_obj_model_call_details_from_kwargs(
        unverified_logging,
        unverified_kwargs,
    )
    assert (
        _authenticated_principal(unverified_logging.model_call_details, unverified_metadata)
        is None
    )
    unverified_callback = await _dispatch_stream_callback(
        unverified_logging,
        unverified_kwargs,
    )
    assert unverified_callback.kwargs is not None
    assert (
        _authenticated_principal(unverified_callback.kwargs, unverified_metadata)
        is None
    )
    assert "user_api_key_dict" not in unverified_callback.kwargs
    assert not _contains_secret(unverified_callback.kwargs)
