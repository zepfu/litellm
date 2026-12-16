"""The Nous adapter route has no prepared-request receipt hook."""

from __future__ import annotations

import inspect
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest
from fastapi import Response


@pytest.mark.asyncio
async def test_nous_adapter_route_has_no_prepared_request_receipt(monkeypatch: pytest.MonkeyPatch) -> None:
    import litellm
    from litellm.integrations.aawm_session_history import pc16_cache_accounting
    from litellm.proxy.pass_through_endpoints.aawm_adapter_runtime import codex_candidate_calls
    from litellm.secret_managers import hermes_nous_auth

    handler = codex_candidate_calls._handle_codex_nous_chat_completions_adapter_route
    source = inspect.getsource(handler)
    assert "note_pc16_provider_send" not in source
    assert "https://inference-api.nousresearch.com/v1/chat/completions" in source

    seen: list[dict[str, Any]] = []

    async def _fake_acompletion(**kwargs: Any) -> dict[str, Any]:
        seen.append(kwargs)
        raise RuntimeError("stop after the adapter hands kwargs to acompletion")

    def _forbid_stamp(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("Nous route stamped a provider send without a prepared request")

    monkeypatch.setattr(hermes_nous_auth, "load_nous_invoke_jwt", lambda: "fixture-nous-jwt")
    monkeypatch.setattr(litellm, "acompletion", _fake_acompletion)
    monkeypatch.setattr(pc16_cache_accounting, "note_pc16_provider_send", _forbid_stamp)
    host: dict[str, Any] = {
        "__builtins__": __builtins__,
        "litellm": litellm,
        "httpx": httpx,
        "Response": Response,
        "HttpPassThroughEndpointHelpers": MagicMock(),
        "BaseOpenAIPassThroughHandler": MagicMock(_assemble_headers=MagicMock(return_value={})),
        "_annotate_request_scope_for_adapted_access_log": MagicMock(),
        "_build_adapted_route_rollup_kwargs": MagicMock(return_value={}),
        "_emit_adapted_route_access_log": MagicMock(),
        "apply_request_watermark_egress": lambda **kwargs: SimpleNamespace(body=kwargs.get("body")),
        "_watermark_endpoint_from_path": lambda *_args, **_kwargs: "chat_completions",
    }
    codex_candidate_calls.install(host)
    bound = host["_handle_codex_nous_chat_completions_adapter_route"]
    with pytest.raises(RuntimeError, match="stop after the adapter"):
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

    assert len(seen) == 1
    assert seen[0]["api_base"] == "https://inference-api.nousresearch.com/v1"
    assert not hasattr(seen[0], "content")
    assert "pc16_provider_send" not in seen[0]
