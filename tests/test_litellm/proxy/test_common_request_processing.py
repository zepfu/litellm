import asyncio
import copy
import datetime
import json
import logging
import re
from typing import AsyncGenerator, Optional
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException, Request, status
from fastapi.responses import JSONResponse, StreamingResponse

import litellm
import litellm.proxy.aawm_route_logging as aawm_route_logging
from litellm._logging import (
    AawmErrorLogFileHandler,
    AawmHealthAccessLogFilter,
    AawmRouteAccessLogReplacementFilter,
    clear_aawm_route_access_log_replacements,
    escalate_aawm_route_access_log_replacement_all_statuses,
    register_aawm_route_access_log_replacement,
    verbose_proxy_logger,
)
from litellm._uuid import uuid
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.opentelemetry import UserAPIKeyAuth
from litellm.proxy._types import ProxyException
from litellm.proxy.common_request_processing import (
    ProxyBaseLLMRequestProcessing,
    ProxyConfig,
    _extract_error_from_sse_chunk,
    _get_cost_breakdown_from_logging_obj,
    _has_attribute_error_in_chain,
    _is_azure_model_router_request,
    _is_expected_provider_auth_configuration_exception,
    _is_expected_provider_not_found_exception,
    _override_openai_response_model,
    _parse_event_data_for_error,
    create_response,
)
from litellm.proxy.dd_span_tagger import DDSpanTagger
from litellm.proxy.aawm_route_logging import (
    _AAWM_PARSED_CODEX_REVIEW_DECISIONS_KWARGS_KEY,
    clear_aawm_route_rollups,
    clear_aawm_route_log_dedup_state,
    emit_aawm_route_access_log,
    flush_aawm_route_rollups,
    record_aawm_route_rollup_turn,
)
from litellm.proxy.utils import ProxyLogging
from litellm.types.rerank import RerankResponse


def _build_aawm_route_log_request(
    *,
    method: str = "POST",
    url: str = "http://127.0.0.1:4001/v1/embeddings",
    client: tuple[str, int] = ("172.19.0.1", 52834),
    http_version: str = "1.1",
    headers: Optional[dict[str, str]] = None,
) -> MagicMock:
    request = MagicMock(spec=Request)
    request.method = method
    request.url = url
    request.headers = headers or {}
    query = ""
    if "?" in url:
        query = url.split("?", 1)[1]
    request.scope = {
        "type": "http",
        "method": method,
        "path": "/" + url.split("://", 1)[-1].split("/", 1)[1].split("?", 1)[0],
        "query_string": query.encode("utf-8"),
        "client": client,
        "http_version": http_version,
    }
    return request


def _build_uvicorn_access_record(
    *,
    client_addr: str = "172.19.0.1:52834",
    method: str = "POST",
    full_path: str = "/v1/embeddings",
    http_version: str = "1.1",
    status_code: int = 200,
) -> logging.LogRecord:
    return logging.LogRecord(
        name="uvicorn.access",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg='%s - "%s %s HTTP/%s" %d',
        args=(client_addr, method, full_path, http_version, status_code),
        exc_info=None,
    )


def _assert_rerank_diagnostic_artifact(
    artifact: dict,
    *,
    rendered: str,
) -> None:
    manifest = artifact["manifest"]
    assert artifact["capture_kind"] == "aawm_diagnostic_payload_capture"
    assert manifest["environment"] == "aawm-dev"
    assert manifest["route_family"] == "rerank"
    assert manifest["endpoint_template"] == "/rerank"
    assert manifest["litellm_call_id"] == "test-call-id"
    assert manifest["mode"] == "nonstream"
    assert manifest["redaction_mode"] == "shape_hash_manifest"
    assert manifest["byte_counts"]["request_body_bytes"] > 0
    assert manifest["byte_counts"]["response_body_bytes"] > 0
    assert manifest["hashes"]["request_body_sha256"]
    assert manifest["hashes"]["response_body_sha256"]
    assert "request.body.raw" in manifest["omitted_fields"]
    assert artifact["metadata"]["custom_llm_provider"] == "cohere"
    assert artifact["request"]["body_shape"]["query"].startswith("<str len=")
    assert artifact["request"]["body_shape"]["documents"][0].startswith("<str len=")
    assert (
        artifact["response"]["body"]["shape"]["results"][0]["document"]["text"]
        == "<str len=33>"
    )
    assert "customer secret query" not in rendered
    assert "customer secret document" not in rendered
    assert "customer secret returned document" not in rendered


def _assert_rerank_route_record(caplog) -> None:
    route_records = [
        record.getMessage()
        for record in caplog.records
        if " [RERANK] " in record.getMessage()
    ]
    assert len(route_records) == 1
    assert re.fullmatch(
        r"\d{8} \d{2}:\d{2}:\d{2} \[RERANK\] Codex/0\.119\.0-alpha\.29 - "
        r"rerank worker@litellm\.tei-reranker "
        r"POST 172\.19\.0\.1:52834 /rerank -> "
        r"rerank\.example\.com/rerank",
        route_records[0],
    )
    assert "api_key" not in route_records[0]
    assert "customer secret query" not in route_records[0]
    assert "customer secret document" not in route_records[0]


def _build_rerank_user_api_key_auth() -> MagicMock:
    mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)
    mock_user_api_key_dict.tpm_limit = None
    mock_user_api_key_dict.rpm_limit = None
    mock_user_api_key_dict.max_budget = None
    mock_user_api_key_dict.spend = 0
    mock_user_api_key_dict.allowed_model_region = None
    return mock_user_api_key_dict


def _enable_rerank_diagnostic_capture(monkeypatch, diagnostic_dir) -> None:
    monkeypatch.delenv("AAWM_CAPTURE_PASSTHROUGH_SHAPES", raising=False)
    monkeypatch.delenv("AAWM_CAPTURE_PASSTHROUGH_FULL_PAYLOADS", raising=False)
    monkeypatch.setenv("AAWM_DIAGNOSTIC_PAYLOAD_CAPTURE", "1")
    monkeypatch.setenv("AAWM_DIAGNOSTIC_PAYLOAD_CAPTURE_ROUTE_FAMILIES", "rerank")
    monkeypatch.setenv("AAWM_DIAGNOSTIC_PAYLOAD_CAPTURE_DIR", str(diagnostic_dir))
    monkeypatch.setenv("AAWM_DIAGNOSTIC_PAYLOAD_CAPTURE_ENVIRONMENT", "aawm-dev")


class TestProxyBaseLLMRequestProcessing:

    @staticmethod
    def _build_user_api_key_auth_for_exception_tests() -> MagicMock:
        mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key_dict.tpm_limit = None
        mock_user_api_key_dict.rpm_limit = None
        mock_user_api_key_dict.max_budget = None
        mock_user_api_key_dict.spend = 0.0
        mock_user_api_key_dict.allowed_model_region = None
        return mock_user_api_key_dict

    @staticmethod
    def _install_verbose_proxy_aawm_error_log_handler(tmp_path, monkeypatch):
        monkeypatch.setenv("LITELLM_AAWM_ERROR_LOG_ENABLED", "1")
        monkeypatch.setenv("LITELLM_AAWM_ERROR_LOG_ENV", "dev")
        monkeypatch.setenv("LITELLM_AAWM_ERROR_LOG_DIR", str(tmp_path))

        handler = AawmErrorLogFileHandler()
        saved_handlers = verbose_proxy_logger.handlers[:]
        saved_level = verbose_proxy_logger.level
        saved_propagate = verbose_proxy_logger.propagate
        verbose_proxy_logger.handlers.clear()
        verbose_proxy_logger.addHandler(handler)
        verbose_proxy_logger.setLevel(logging.DEBUG)
        verbose_proxy_logger.propagate = False
        return saved_handlers, saved_level, saved_propagate

    @staticmethod
    def _restore_verbose_proxy_logger(saved_handlers, saved_level, saved_propagate):
        for handler in verbose_proxy_logger.handlers[:]:
            if isinstance(handler, AawmErrorLogFileHandler):
                handler.flush()
                handler.close()
        verbose_proxy_logger.handlers.clear()
        for saved_handler in saved_handlers:
            verbose_proxy_logger.addHandler(saved_handler)
        verbose_proxy_logger.setLevel(saved_level)
        verbose_proxy_logger.propagate = saved_propagate

    @pytest.mark.asyncio
    async def test_handle_llm_api_exception_rate_limit_skips_error_intake_jsonl(
        self, monkeypatch, tmp_path
    ):
        saved_handlers, saved_level, saved_propagate = (
            self._install_verbose_proxy_aawm_error_log_handler(tmp_path, monkeypatch)
        )
        error_log_path = tmp_path / "dev-error.jsonl"

        processing_obj = ProxyBaseLLMRequestProcessing(data={"model": "gpt-4"})
        mock_user_api_key_dict = self._build_user_api_key_auth_for_exception_tests()
        mock_proxy_logging_obj = MagicMock(spec=ProxyLogging)
        mock_proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
        mock_proxy_logging_obj.post_call_response_headers_hook = AsyncMock(
            return_value=None
        )

        rate_limit_exc = litellm.RateLimitError(
            message="provider rate limited",
            llm_provider="openai",
            model="gpt-4",
        )

        try:
            with pytest.raises(ProxyException) as raised:
                await processing_obj._handle_llm_api_exception(
                    e=rate_limit_exc,
                    user_api_key_dict=mock_user_api_key_dict,
                    proxy_logging_obj=mock_proxy_logging_obj,
                )
        finally:
            self._restore_verbose_proxy_logger(
                saved_handlers, saved_level, saved_propagate
            )

        assert raised.value.code == "429"
        mock_proxy_logging_obj.post_call_failure_hook.assert_awaited_once_with(
            user_api_key_dict=mock_user_api_key_dict,
            original_exception=rate_limit_exc,
            request_data=processing_obj.data,
        )
        assert not error_log_path.exists()

    @pytest.mark.asyncio
    async def test_handle_llm_api_exception_anthropic_missing_key_skips_error_intake_jsonl(
        self, monkeypatch, tmp_path
    ):
        saved_handlers, saved_level, saved_propagate = (
            self._install_verbose_proxy_aawm_error_log_handler(tmp_path, monkeypatch)
        )
        error_log_path = tmp_path / "dev-error.jsonl"

        processing_obj = ProxyBaseLLMRequestProcessing(
            data={"model": "anthropic/claude-sonnet-4-6"}
        )
        mock_user_api_key_dict = self._build_user_api_key_auth_for_exception_tests()
        mock_proxy_logging_obj = MagicMock(spec=ProxyLogging)
        mock_proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
        mock_proxy_logging_obj.post_call_response_headers_hook = AsyncMock(
            return_value=None
        )

        anthropic_missing_key_exc = litellm.AuthenticationError(
            message=(
                "Missing Anthropic API Key - A direct Anthropic route requires "
                "a server-side credential: configure deployment `api_key`, "
                "`litellm.anthropic_key`, or the `ANTHROPIC_API_KEY` "
                "environment variable."
            ),
            llm_provider="anthropic",
            model="anthropic/claude-sonnet-4-6",
        )

        try:
            with pytest.raises(ProxyException) as raised:
                await processing_obj._handle_llm_api_exception(
                    e=anthropic_missing_key_exc,
                    user_api_key_dict=mock_user_api_key_dict,
                    proxy_logging_obj=mock_proxy_logging_obj,
                )
        finally:
            self._restore_verbose_proxy_logger(
                saved_handlers, saved_level, saved_propagate
            )

        assert raised.value.code == "401"
        assert "server-side credential" in raised.value.message
        assert not error_log_path.exists()

    @pytest.mark.asyncio
    async def test_handle_llm_api_exception_anthropic_missing_key_without_llm_provider_skips_error_intake_jsonl(
        self, monkeypatch, tmp_path
    ):
        saved_handlers, saved_level, saved_propagate = (
            self._install_verbose_proxy_aawm_error_log_handler(tmp_path, monkeypatch)
        )
        error_log_path = tmp_path / "dev-error.jsonl"

        processing_obj = ProxyBaseLLMRequestProcessing(
            data={"model": "anthropic/claude-sonnet-4-6"}
        )
        mock_user_api_key_dict = self._build_user_api_key_auth_for_exception_tests()
        mock_proxy_logging_obj = MagicMock(spec=ProxyLogging)
        mock_proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
        mock_proxy_logging_obj.post_call_response_headers_hook = AsyncMock(
            return_value=None
        )

        anthropic_missing_key_exc = litellm.AuthenticationError(
            message=(
                "Missing Anthropic API Key - A direct Anthropic route requires "
                "a server-side credential: configure deployment `api_key`, "
                "`litellm.anthropic_key`, or the `ANTHROPIC_API_KEY` "
                "environment variable."
            ),
            llm_provider="",
            model="anthropic/claude-sonnet-4-6",
        )

        try:
            with pytest.raises(ProxyException) as raised:
                await processing_obj._handle_llm_api_exception(
                    e=anthropic_missing_key_exc,
                    user_api_key_dict=mock_user_api_key_dict,
                    proxy_logging_obj=mock_proxy_logging_obj,
                )
        finally:
            self._restore_verbose_proxy_logger(
                saved_handlers, saved_level, saved_propagate
            )

        assert raised.value.code == "401"
        assert not error_log_path.exists()

    @pytest.mark.asyncio
    async def test_handle_llm_api_exception_wrapped_anthropic_missing_key_skips_error_intake_jsonl(
        self, monkeypatch, tmp_path
    ):
        saved_handlers, saved_level, saved_propagate = (
            self._install_verbose_proxy_aawm_error_log_handler(tmp_path, monkeypatch)
        )
        error_log_path = tmp_path / "dev-error.jsonl"

        processing_obj = ProxyBaseLLMRequestProcessing(
            data={"model": "anthropic/claude-sonnet-4-6"}
        )
        mock_user_api_key_dict = self._build_user_api_key_auth_for_exception_tests()
        mock_proxy_logging_obj = MagicMock(spec=ProxyLogging)
        mock_proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
        mock_proxy_logging_obj.post_call_response_headers_hook = AsyncMock(
            return_value=None
        )

        anthropic_missing_key_exc = litellm.AuthenticationError(
            message=(
                "Missing Anthropic API Key - A direct Anthropic route requires "
                "a server-side credential: configure deployment `api_key`, "
                "`litellm.anthropic_key`, or the `ANTHROPIC_API_KEY` "
                "environment variable."
            ),
            llm_provider=None,
            model="anthropic/claude-sonnet-4-6",
        )
        wrapped_exc = RuntimeError("upstream wrapper")
        wrapped_exc.__cause__ = anthropic_missing_key_exc

        try:
            with pytest.raises(ProxyException) as raised:
                await processing_obj._handle_llm_api_exception(
                    e=wrapped_exc,
                    user_api_key_dict=mock_user_api_key_dict,
                    proxy_logging_obj=mock_proxy_logging_obj,
                )
        finally:
            self._restore_verbose_proxy_logger(
                saved_handlers, saved_level, saved_propagate
            )

        assert raised.value.code == "500"
        assert not error_log_path.exists()

    @pytest.mark.asyncio
    async def test_handle_llm_api_exception_generic_authentication_error_writes_error_intake_jsonl(
        self, monkeypatch, tmp_path
    ):
        saved_handlers, saved_level, saved_propagate = (
            self._install_verbose_proxy_aawm_error_log_handler(tmp_path, monkeypatch)
        )
        error_log_path = tmp_path / "dev-error.jsonl"

        processing_obj = ProxyBaseLLMRequestProcessing(data={"model": "gpt-4"})
        mock_user_api_key_dict = self._build_user_api_key_auth_for_exception_tests()
        mock_proxy_logging_obj = MagicMock(spec=ProxyLogging)
        mock_proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
        mock_proxy_logging_obj.post_call_response_headers_hook = AsyncMock(
            return_value=None
        )

        generic_auth_exc = litellm.AuthenticationError(
            message="Invalid API key provided",
            llm_provider="openai",
            model="gpt-4",
        )

        try:
            with pytest.raises(ProxyException):
                await processing_obj._handle_llm_api_exception(
                    e=generic_auth_exc,
                    user_api_key_dict=mock_user_api_key_dict,
                    proxy_logging_obj=mock_proxy_logging_obj,
                )
        finally:
            self._restore_verbose_proxy_logger(
                saved_handlers, saved_level, saved_propagate
            )

        assert error_log_path.exists()
        payloads = [
            json.loads(line)
            for line in error_log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(payloads) == 1
        assert "Invalid API key provided" in payloads[0]["message"]
        assert payloads[0]["traceback"]
        assert "AuthenticationError" in payloads[0]["traceback"]

    @pytest.mark.asyncio
    async def test_handle_llm_api_exception_generic_error_writes_error_intake_jsonl(
        self, monkeypatch, tmp_path
    ):
        saved_handlers, saved_level, saved_propagate = (
            self._install_verbose_proxy_aawm_error_log_handler(tmp_path, monkeypatch)
        )
        error_log_path = tmp_path / "dev-error.jsonl"

        processing_obj = ProxyBaseLLMRequestProcessing(data={"model": "gpt-4"})
        mock_user_api_key_dict = self._build_user_api_key_auth_for_exception_tests()
        mock_proxy_logging_obj = MagicMock(spec=ProxyLogging)
        mock_proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
        mock_proxy_logging_obj.post_call_response_headers_hook = AsyncMock(
            return_value=None
        )

        generic_exc = RuntimeError("unexpected upstream failure")

        try:
            with pytest.raises(ProxyException):
                await processing_obj._handle_llm_api_exception(
                    e=generic_exc,
                    user_api_key_dict=mock_user_api_key_dict,
                    proxy_logging_obj=mock_proxy_logging_obj,
                )
        finally:
            self._restore_verbose_proxy_logger(
                saved_handlers, saved_level, saved_propagate
            )

        assert error_log_path.exists()
        payloads = [
            json.loads(line)
            for line in error_log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(payloads) == 1
        assert "unexpected upstream failure" in payloads[0]["message"]
        assert payloads[0]["traceback"]
        assert "RuntimeError" in payloads[0]["traceback"]

    @pytest.mark.asyncio
    async def test_handle_llm_api_exception_openrouter_not_found_skips_error_intake_jsonl(
        self, monkeypatch, tmp_path
    ):
        saved_handlers, saved_level, saved_propagate = (
            self._install_verbose_proxy_aawm_error_log_handler(tmp_path, monkeypatch)
        )
        error_log_path = tmp_path / "dev-error.jsonl"

        processing_obj = ProxyBaseLLMRequestProcessing(
            data={"model": "openrouter/owl-alpha"}
        )
        mock_user_api_key_dict = self._build_user_api_key_auth_for_exception_tests()
        mock_proxy_logging_obj = MagicMock(spec=ProxyLogging)
        mock_proxy_logging_obj.post_call_failure_hook = AsyncMock(return_value=None)
        mock_proxy_logging_obj.post_call_response_headers_hook = AsyncMock(
            return_value=None
        )

        not_found_exc = litellm.NotFoundError(
            message=(
                'NotFoundError: OpenrouterException - {"error":{"message":'
                '"No endpoints found for owl-alpha.","code":404}}'
            ),
            model="openrouter/owl-alpha",
            llm_provider="openrouter",
        )

        try:
            with pytest.raises(ProxyException) as raised:
                await processing_obj._handle_llm_api_exception(
                    e=not_found_exc,
                    user_api_key_dict=mock_user_api_key_dict,
                    proxy_logging_obj=mock_proxy_logging_obj,
                )
        finally:
            self._restore_verbose_proxy_logger(
                saved_handlers, saved_level, saved_propagate
            )

        assert raised.value.code == "404"
        assert "No endpoints found for owl-alpha" in raised.value.message
        assert not error_log_path.exists()

    @pytest.mark.asyncio
    async def test_post_call_failure_hook_routes_original_exception_to_failure_callbacks(
        self, monkeypatch
    ):
        class FailureHookRecorder(CustomLogger):
            def __init__(self):
                self.calls = []

            async def async_post_call_failure_hook(
                self,
                request_data,
                original_exception,
                user_api_key_dict,
                traceback_str=None,
            ):
                self.calls.append(
                    {
                        "request_data": request_data,
                        "original_exception": original_exception,
                        "user_api_key_dict": user_api_key_dict,
                        "traceback_str": traceback_str,
                    }
                )
                return HTTPException(status_code=418, detail="ignored")

        recorder = FailureHookRecorder()
        original_callbacks = litellm.callbacks[:]
        original_failure_callbacks = litellm.failure_callback[:]
        monkeypatch.setattr(litellm, "callbacks", [])
        monkeypatch.setattr(litellm, "failure_callback", [recorder])

        proxy_logging_obj = ProxyLogging(user_api_key_cache=MagicMock())
        request_data = {"model": "openrouter/inclusionai/ling-2.6-flash"}
        user_api_key_dict = MagicMock()
        user_api_key_dict.request_route = None
        original_exception = litellm.RateLimitError(
            message="provider rate limited",
            llm_provider="openrouter",
            model="openrouter/inclusionai/ling-2.6-flash",
        )

        try:
            transformed = await proxy_logging_obj.post_call_failure_hook(
                request_data=request_data,
                original_exception=original_exception,
                user_api_key_dict=user_api_key_dict,
                traceback_str="traceback text",
            )
        finally:
            monkeypatch.setattr(litellm, "callbacks", original_callbacks)
            monkeypatch.setattr(
                litellm,
                "failure_callback",
                original_failure_callbacks,
            )

        assert transformed is None
        assert len(recorder.calls) == 1
        assert recorder.calls[0]["request_data"] is request_data
        assert recorder.calls[0]["original_exception"] is original_exception
        assert recorder.calls[0]["user_api_key_dict"] is user_api_key_dict
        assert recorder.calls[0]["traceback_str"] == "traceback text"

    @pytest.mark.asyncio
    async def test_common_processing_pre_call_logic_pre_call_hook_receives_litellm_call_id(
        self, monkeypatch
    ):
        processing_obj = ProxyBaseLLMRequestProcessing(data={})
        mock_request = MagicMock(spec=Request)
        mock_request.headers = {}

        async def mock_add_litellm_data_to_request(*args, **kwargs):
            return {}

        async def mock_common_processing_pre_call_logic(
            user_api_key_dict, data, call_type
        ):
            data_copy = copy.deepcopy(data)
            return data_copy

        mock_proxy_logging_obj = MagicMock(spec=ProxyLogging)
        mock_proxy_logging_obj.pre_call_hook = AsyncMock(
            side_effect=mock_common_processing_pre_call_logic
        )
        monkeypatch.setattr(
            litellm.proxy.common_request_processing,
            "add_litellm_data_to_request",
            mock_add_litellm_data_to_request,
        )
        mock_general_settings = {}
        mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)
        mock_proxy_config = MagicMock(spec=ProxyConfig)
        route_type = "acompletion"

        # Call the actual method.
        (
            returned_data,
            logging_obj,
        ) = await processing_obj.common_processing_pre_call_logic(
            request=mock_request,
            general_settings=mock_general_settings,
            user_api_key_dict=mock_user_api_key_dict,
            proxy_logging_obj=mock_proxy_logging_obj,
            proxy_config=mock_proxy_config,
            route_type=route_type,
        )

        mock_proxy_logging_obj.pre_call_hook.assert_called_once()

        _, call_kwargs = mock_proxy_logging_obj.pre_call_hook.call_args
        data_passed = call_kwargs.get("data", {})

        assert "litellm_call_id" in data_passed
        try:
            uuid.UUID(data_passed["litellm_call_id"])
        except ValueError:
            pytest.fail("litellm_call_id is not a valid UUID")
        assert data_passed["litellm_call_id"] == returned_data["litellm_call_id"]

    def test_add_dd_apm_tags_for_litellm_call_id_uses_dd_tracing_helper(self, monkeypatch):
        mock_set_active_span_tag = MagicMock(return_value=True)
        import litellm.proxy.dd_span_tagger

        monkeypatch.setattr(
            litellm.proxy.dd_span_tagger,
            "set_active_span_tag",
            mock_set_active_span_tag,
        )

        DDSpanTagger.tag_call_id("test-call-id")

        mock_set_active_span_tag.assert_called_once_with(
            "litellm.call_id", "test-call-id"
        )

    @pytest.mark.asyncio
    async def test_should_apply_hierarchical_router_settings_as_override(
        self, monkeypatch
    ):
        """
        Test that hierarchical router settings are stored as router_settings_override
        instead of creating a full user_config with model_list.

        This approach avoids expensive per-request Router instantiation by passing
        settings as kwargs overrides to the main router.
        """
        processing_obj = ProxyBaseLLMRequestProcessing(data={})
        mock_request = MagicMock(spec=Request)
        mock_request.headers = {}

        async def mock_add_litellm_data_to_request(*args, **kwargs):
            return {}

        async def mock_common_processing_pre_call_logic(
            user_api_key_dict, data, call_type
        ):
            data_copy = copy.deepcopy(data)
            return data_copy

        mock_proxy_logging_obj = MagicMock(spec=ProxyLogging)
        mock_proxy_logging_obj.pre_call_hook = AsyncMock(
            side_effect=mock_common_processing_pre_call_logic
        )
        monkeypatch.setattr(
            litellm.proxy.common_request_processing,
            "add_litellm_data_to_request",
            mock_add_litellm_data_to_request,
        )

        mock_general_settings = {}
        mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)
        mock_proxy_config = MagicMock(spec=ProxyConfig)

        mock_router_settings = {
            "routing_strategy": "least-busy",
            "timeout": 30.0,
            "num_retries": 3,
        }
        mock_proxy_config._get_hierarchical_router_settings = AsyncMock(
            return_value=mock_router_settings
        )

        mock_llm_router = MagicMock()

        mock_prisma_client = MagicMock()
        monkeypatch.setattr(
            "litellm.proxy.proxy_server.prisma_client",
            mock_prisma_client,
        )

        route_type = "acompletion"

        (
            returned_data,
            logging_obj,
        ) = await processing_obj.common_processing_pre_call_logic(
            request=mock_request,
            general_settings=mock_general_settings,
            user_api_key_dict=mock_user_api_key_dict,
            proxy_logging_obj=mock_proxy_logging_obj,
            proxy_config=mock_proxy_config,
            route_type=route_type,
            llm_router=mock_llm_router,
        )

        mock_proxy_config._get_hierarchical_router_settings.assert_called_once_with(
            user_api_key_dict=mock_user_api_key_dict,
            prisma_client=mock_prisma_client,
            proxy_logging_obj=mock_proxy_logging_obj,
        )
        # get_model_list should NOT be called - we no longer copy model list for per-request routers
        mock_llm_router.get_model_list.assert_not_called()

        # Settings should be stored as router_settings_override (not user_config)
        # This allows passing them as kwargs to the main router instead of creating a new one
        assert "router_settings_override" in returned_data
        assert "user_config" not in returned_data

        router_settings_override = returned_data["router_settings_override"]
        assert router_settings_override["routing_strategy"] == "least-busy"
        assert router_settings_override["timeout"] == 30.0
        assert router_settings_override["num_retries"] == 3
        # model_list should NOT be in the override settings
        assert "model_list" not in router_settings_override

    @pytest.mark.asyncio
    async def test_base_process_llm_request_emits_aawm_route_log_for_embeddings(
        self,
        caplog,
        monkeypatch,
    ):
        clear_aawm_route_access_log_replacements()
        clear_aawm_route_rollups()
        monkeypatch.setenv("AAWM_ROUTE_ROLLUP_INTERVAL_SECONDS", "0")
        data = {
            "model": "text-embedding-3-small",
            "input": ["hello"],
            "api_base": "https://api.openai.com/v1/embeddings?api_key=secret",
            "metadata": {
                "agent_name": "embed worker",
                "repository": "litellm",
                "requested_model_alias": "aawm-mini",
            },
        }
        processing_obj = ProxyBaseLLMRequestProcessing(data=data)
        mock_request = _build_aawm_route_log_request(
            headers={"user-agent": "codex-cli/0.119.0-alpha.29"},
        )
        mock_fastapi_response = MagicMock()
        mock_fastapi_response.headers = {}
        mock_user_api_key_dict = _build_rerank_user_api_key_auth()
        mock_proxy_config = MagicMock(spec=ProxyConfig)
        logging_obj = MagicMock()
        logging_obj.litellm_call_id = "test-call-id"

        processing_obj.common_processing_pre_call_logic = AsyncMock(
            return_value=(data, logging_obj)
        )

        async def mock_provider_response():
            return {
                "object": "list",
                "model": "text-embedding-3-small",
                "data": [],
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            }

        async def mock_route_request(*args, **kwargs):
            return asyncio.create_task(mock_provider_response())

        monkeypatch.setattr(
            litellm.proxy.common_request_processing,
            "route_request",
            mock_route_request,
        )

        mock_proxy_logging_obj = MagicMock(spec=ProxyLogging)
        mock_proxy_logging_obj.during_call_hook = AsyncMock(return_value=None)
        mock_proxy_logging_obj.update_request_status = AsyncMock(return_value=None)
        mock_proxy_logging_obj.post_call_success_hook = AsyncMock(
            side_effect=lambda *, response, **kwargs: response
        )
        mock_proxy_logging_obj.post_call_response_headers_hook = AsyncMock(
            return_value={}
        )

        route_logger = logging.getLogger("LiteLLM AAWM Route")
        route_logger.addHandler(caplog.handler)
        try:
            with caplog.at_level(logging.INFO, logger=route_logger.name):
                response = await processing_obj.base_process_llm_request(
                    request=mock_request,
                    fastapi_response=mock_fastapi_response,
                    user_api_key_dict=mock_user_api_key_dict,
                    route_type="aembedding",
                    proxy_logging_obj=mock_proxy_logging_obj,
                    general_settings={},
                    proxy_config=mock_proxy_config,
                )
        finally:
            route_logger.removeHandler(caplog.handler)
            clear_aawm_route_rollups()

        assert response["model"] == "text-embedding-3-small"
        route_records = [
            record.getMessage()
            for record in caplog.records
            if " [EMBED] " in record.getMessage()
        ]
        assert len(route_records) == 1
        assert re.fullmatch(
            r"\d{8} \d{2}:\d{2}:\d{2} \[EMBED\] Codex/0\.119\.0-alpha\.29 - "
            r"embed worker@litellm\.text-embedding-3-small\(aawm-mini\) "
            r"POST 172\.19\.0\.1:52834 /v1/embeddings -> "
            r"api\.openai\.com/v1/embeddings",
            route_records[0],
        )
        assert "api_key" not in route_records[0]

        access_filter = AawmRouteAccessLogReplacementFilter()
        assert access_filter.filter(_build_uvicorn_access_record()) is False
        assert access_filter.filter(_build_uvicorn_access_record()) is True

    @pytest.mark.asyncio
    async def test_base_process_llm_request_emits_aawm_route_log_for_rerank(
        self,
        caplog,
        monkeypatch,
        tmp_path,
    ):
        clear_aawm_route_access_log_replacements()
        clear_aawm_route_rollups()
        monkeypatch.setenv("AAWM_ROUTE_ROLLUP_INTERVAL_SECONDS", "0")
        diagnostic_dir = tmp_path / "diagnostic"
        _enable_rerank_diagnostic_capture(monkeypatch, diagnostic_dir)
        data = {
            "model": "tei-reranker",
            "query": "customer secret query",
            "documents": ["customer secret document"],
            "api_base": "https://rerank.example.com/rerank?api_key=secret",
            "metadata": {
                "agent_name": "rerank worker",
                "repository": "litellm",
                "requested_model_alias": "tei-reranker",
            },
        }
        processing_obj = ProxyBaseLLMRequestProcessing(data=data)
        mock_request = _build_aawm_route_log_request(
            url="http://127.0.0.1:4001/rerank",
            headers={"user-agent": "codex-cli/0.119.0-alpha.29"},
        )
        mock_fastapi_response = MagicMock()
        mock_fastapi_response.headers = {}
        mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key_dict.tpm_limit = None
        mock_user_api_key_dict.rpm_limit = None
        mock_user_api_key_dict.max_budget = None
        mock_user_api_key_dict.spend = 0
        mock_user_api_key_dict.allowed_model_region = None
        mock_proxy_config = MagicMock(spec=ProxyConfig)
        logging_obj = MagicMock()
        logging_obj.litellm_call_id = "test-call-id"

        processing_obj.common_processing_pre_call_logic = AsyncMock(
            return_value=(data, logging_obj)
        )

        async def mock_provider_response():
            response = RerankResponse(
                results=[
                    {
                        "index": 0,
                        "relevance_score": 0.91,
                        "document": {"text": "customer secret returned document"},
                    }
                ],
                meta={"billed_units": {"search_units": 1}},
            )
            response._hidden_params = {
                "api_base": "https://rerank.example.com/rerank?api_key=secret",
                "custom_llm_provider": "cohere",
            }
            return response

        async def mock_route_request(*args, **kwargs):
            return asyncio.create_task(mock_provider_response())

        monkeypatch.setattr(
            litellm.proxy.common_request_processing,
            "route_request",
            mock_route_request,
        )

        mock_proxy_logging_obj = MagicMock(spec=ProxyLogging)
        mock_proxy_logging_obj.during_call_hook = AsyncMock(return_value=None)
        mock_proxy_logging_obj.update_request_status = AsyncMock(return_value=None)
        mock_proxy_logging_obj.post_call_success_hook = AsyncMock(
            side_effect=lambda *, response, **kwargs: response
        )
        mock_proxy_logging_obj.post_call_response_headers_hook = AsyncMock(
            return_value={}
        )

        route_logger = logging.getLogger("LiteLLM AAWM Route")
        route_logger.addHandler(caplog.handler)
        try:
            with caplog.at_level(logging.INFO, logger=route_logger.name):
                response = await processing_obj.base_process_llm_request(
                    request=mock_request,
                    fastapi_response=mock_fastapi_response,
                    user_api_key_dict=mock_user_api_key_dict,
                    route_type="arerank",
                    proxy_logging_obj=mock_proxy_logging_obj,
                    general_settings={},
                    proxy_config=mock_proxy_config,
                )
        finally:
            route_logger.removeHandler(caplog.handler)
            clear_aawm_route_rollups()

        assert response._hidden_params["api_base"].startswith(
            "https://rerank.example.com/rerank"
        )
        _assert_rerank_route_record(caplog)

        artifacts = sorted(diagnostic_dir.glob("*.json"))
        assert len(artifacts) == 1
        artifact = json.loads(artifacts[0].read_text(encoding="utf-8"))
        rendered = json.dumps(artifact)
        _assert_rerank_diagnostic_artifact(artifact, rendered=rendered)

        access_filter = AawmRouteAccessLogReplacementFilter()
        assert access_filter.filter(
            _build_uvicorn_access_record(full_path="/rerank")
        ) is False
        assert access_filter.filter(
            _build_uvicorn_access_record(full_path="/rerank")
        ) is True

    def test_health_access_log_filter_suppresses_successful_health_checks(self):
        access_filter = AawmHealthAccessLogFilter()

        assert (
            access_filter.filter(
                _build_uvicorn_access_record(
                    method="GET",
                    full_path="/health/readiness",
                    status_code=200,
                )
            )
            is False
        )
        assert (
            access_filter.filter(
                _build_uvicorn_access_record(
                    method="GET",
                    full_path="/health/liveliness",
                    status_code=204,
                )
            )
            is False
        )
        assert (
            access_filter.filter(
                _build_uvicorn_access_record(
                    method="GET",
                    full_path="/health/readiness",
                    status_code=503,
                )
            )
            is True
        )
        assert access_filter.filter(_build_uvicorn_access_record()) is True

    def test_health_access_log_filter_suppresses_successful_model_group_info_probe(
        self,
    ):
        access_filter = AawmHealthAccessLogFilter()

        assert (
            access_filter.filter(
                _build_uvicorn_access_record(
                    method="GET",
                    full_path="/model_group/info",
                    status_code=200,
                )
            )
            is False
        )

    def test_health_access_log_filter_suppresses_native_model_info_probes_for_all_statuses(
        self,
    ):
        access_filter = AawmHealthAccessLogFilter()
        native_model_info_paths = (
            "/v2/model/info",
            "/model_group/info",
            "/model/info",
            "/v1/model/info",
        )
        visible_catalog_paths = (
            "/v1/models",
            "/models",
        )

        for path in native_model_info_paths:
            for status_code in (500, 404, 200):
                assert (
                    access_filter.filter(
                        _build_uvicorn_access_record(
                            method="GET",
                            full_path=path,
                            status_code=status_code,
                        )
                    )
                    is False
                ), f"expected leftover uvicorn suppression for GET {path} {status_code}"

        for path in visible_catalog_paths:
            for status_code in (500, 404, 200):
                assert (
                    access_filter.filter(
                        _build_uvicorn_access_record(
                            method="GET",
                            full_path=path,
                            status_code=status_code,
                        )
                    )
                    is True
                ), f"expected leftover uvicorn visibility for GET {path} {status_code}"

        assert (
            access_filter.filter(
                _build_uvicorn_access_record(
                    method="GET",
                    full_path="/health/readiness",
                    status_code=503,
                )
            )
            is True
        )
        assert access_filter.filter(_build_uvicorn_access_record()) is True

    def test_health_access_log_filter_suppresses_platform_http_suite_probes(
        self,
        monkeypatch,
    ):
        monkeypatch.setenv("AAWM_LITELLM_ENVIRONMENT", "litellm-dev")
        access_filter = AawmHealthAccessLogFilter()
        probes = (
            ("GET", "/internal/aawm/session-transfer-status", 403),
            ("GET", "/grok/v1", 403),
            ("GET", "/grok/v1/models", 401),
        )
        for method, path, status_code in probes:
            assert (
                access_filter.filter(
                    _build_uvicorn_access_record(
                        method=method,
                        full_path=path,
                        status_code=status_code,
                    )
                )
                is False
            ), f"expected leftover uvicorn suppression for {method} {path} {status_code}"

        assert (
            access_filter.filter(
                _build_uvicorn_access_record(
                    method="POST",
                    full_path="/openai_passthrough/v1/responses",
                    status_code=200,
                )
            )
            is True
        )

    def test_health_access_log_filter_suppresses_chat_completions_probes_in_alpha_only(
        self,
        monkeypatch,
    ):
        access_filter = AawmHealthAccessLogFilter()
        chat_probe_records = (
            _build_uvicorn_access_record(
                method="POST",
                full_path="/v1/chat/completions",
                status_code=400,
            ),
            _build_uvicorn_access_record(
                method="POST",
                full_path="/chat/completions",
                status_code=400,
            ),
            _build_uvicorn_access_record(
                method="GET",
                full_path="/v1/chat/completions",
                status_code=200,
            ),
        )

        monkeypatch.setenv("AAWM_LITELLM_ENVIRONMENT", "litellm-alpha")
        for record in chat_probe_records:
            assert access_filter.filter(record) is False

        for environment in ("litellm-dev", "production"):
            monkeypatch.setenv("AAWM_LITELLM_ENVIRONMENT", environment)
            for record in chat_probe_records:
                assert access_filter.filter(record) is True, (
                    f"expected preserved access log for {record.args[1]} "
                    f"{record.args[2]} in {environment}"
                )

        monkeypatch.delenv("AAWM_LITELLM_ENVIRONMENT", raising=False)
        for record in chat_probe_records:
            assert access_filter.filter(record) is True

    def test_health_access_log_filter_suppresses_successful_anthropic_base_head_probe(
        self,
    ):
        access_filter = AawmHealthAccessLogFilter()

        for path in ("/anthropic", "/anthropic/"):
            assert (
                access_filter.filter(
                    _build_uvicorn_access_record(
                        method="HEAD",
                        full_path=path,
                        status_code=200,
                    )
                )
                is False
            )

        assert (
            access_filter.filter(
                _build_uvicorn_access_record(
                    method="HEAD",
                    full_path="/anthropic/",
                    status_code=405,
                )
            )
            is True
        )

    def test_aawm_route_access_log_filter_suppresses_successful_arrow_passthrough_without_registration(
        self,
    ):
        clear_aawm_route_access_log_replacements()
        access_filter = AawmRouteAccessLogReplacementFilter()
        arrow_path = (
            "/anthropic/v1/messages?beta=true -> "
            "chatgpt.com/backend-api/codex/responses"
        )

        assert (
            access_filter.filter(
                _build_uvicorn_access_record(
                    full_path=arrow_path,
                    status_code=200,
                )
            )
            is False
        )

    def test_aawm_route_access_log_filter_preserves_arrow_passthrough_non_success(
        self,
    ):
        clear_aawm_route_access_log_replacements()
        access_filter = AawmRouteAccessLogReplacementFilter()
        arrow_path = (
            "/anthropic/v1/messages?beta=true -> "
            "chatgpt.com/backend-api/codex/responses"
        )

        assert (
            access_filter.filter(
                _build_uvicorn_access_record(
                    full_path=arrow_path,
                    status_code=429,
                )
            )
            is True
        )
        assert (
            access_filter.filter(
                _build_uvicorn_access_record(
                    full_path=arrow_path,
                    status_code=500,
                )
            )
            is True
        )

    def test_aawm_route_access_log_filter_preserves_non_arrow_or_non_passthrough_success(
        self,
    ):
        clear_aawm_route_access_log_replacements()
        access_filter = AawmRouteAccessLogReplacementFilter()

        assert (
            access_filter.filter(
                _build_uvicorn_access_record(
                    full_path="/v1/embeddings",
                    status_code=200,
                )
            )
            is True
        )
        assert (
            access_filter.filter(
                _build_uvicorn_access_record(
                    full_path="/anthropic/v1/messages?beta=true",
                    status_code=200,
                )
            )
            is True
        )
        assert (
            access_filter.filter(
                _build_uvicorn_access_record(
                    full_path="/openai_passthrough/responses",
                    status_code=200,
                )
            )
            is True
        )

    def test_aawm_route_access_log_filter_consumes_duplicate_registration_count(
        self,
    ):
        clear_aawm_route_access_log_replacements()
        access_filter = AawmRouteAccessLogReplacementFilter()
        replacement = {
            "client_addr": "172.19.0.1:52834",
            "method": "POST",
            "full_path": "/openai_passthrough/responses",
            "http_version": "1.1",
        }

        register_aawm_route_access_log_replacement(**replacement)
        assert (
            access_filter.filter(
                _build_uvicorn_access_record(
                    client_addr=replacement["client_addr"],
                    method=replacement["method"],
                    full_path=replacement["full_path"],
                    http_version=replacement["http_version"],
                    status_code=500,
                )
            )
            is True
        )

        register_aawm_route_access_log_replacement(**replacement)
        register_aawm_route_access_log_replacement(**replacement)

        matching_record = _build_uvicorn_access_record(
            client_addr=replacement["client_addr"],
            method=replacement["method"],
            full_path=replacement["full_path"],
            http_version=replacement["http_version"],
        )
        assert access_filter.filter(matching_record) is False
        assert access_filter.filter(matching_record) is False
        assert access_filter.filter(matching_record) is True

        register_aawm_route_access_log_replacement(**replacement)
        matching_record.name = "gunicorn.access"
        assert access_filter.filter(matching_record) is False

    def test_aawm_route_access_log_same_key_escalate_does_not_increment_pending_count(
        self,
    ):
        clear_aawm_route_access_log_replacements()
        access_filter = AawmRouteAccessLogReplacementFilter()
        replacement = {
            "client_addr": "172.19.0.1:52834",
            "method": "POST",
            "full_path": "/openai_passthrough/responses",
            "http_version": "1.1",
        }

        register_aawm_route_access_log_replacement(**replacement)
        escalate_aawm_route_access_log_replacement_all_statuses(**replacement)

        matching_record = _build_uvicorn_access_record(
            client_addr=replacement["client_addr"],
            method=replacement["method"],
            full_path=replacement["full_path"],
            http_version=replacement["http_version"],
            status_code=429,
        )
        assert access_filter.filter(matching_record) is False
        assert access_filter.filter(matching_record) is True

        register_aawm_route_access_log_replacement(**replacement)
        register_aawm_route_access_log_replacement(**replacement)
        matching_record = _build_uvicorn_access_record(
            client_addr=replacement["client_addr"],
            method=replacement["method"],
            full_path=replacement["full_path"],
            http_version=replacement["http_version"],
            status_code=409,
        )
        assert access_filter.filter(matching_record) is True
        assert access_filter.filter(matching_record) is True
        assert access_filter.filter(matching_record) is True

    def test_aawm_route_access_log_filter_bounds_pending_registrations(self):
        clear_aawm_route_access_log_replacements()
        access_filter = AawmRouteAccessLogReplacementFilter()
        replacement = {
            "client_addr": "172.19.0.1:52834",
            "method": "POST",
            "full_path": "/openai_passthrough/responses",
            "http_version": "1.1",
        }
        matching_record = _build_uvicorn_access_record(**replacement)

        for _ in range(1025):
            register_aawm_route_access_log_replacement(**replacement)

        suppressed = sum(
            not access_filter.filter(matching_record) for _ in range(1025)
        )
        assert suppressed == 1024

    def test_aawm_route_log_deduplicates_repeated_route_context(
        self,
        caplog,
        monkeypatch,
    ):
        clear_aawm_route_access_log_replacements()
        clear_aawm_route_rollups()
        clear_aawm_route_log_dedup_state()
        monkeypatch.setenv("AAWM_ROUTE_ROLLUP_INTERVAL_SECONDS", "0")
        monkeypatch.setenv("AAWM_ROUTE_LOG_DEDUP_WINDOW_SECONDS", "60")
        request_body = {
            "model": "text-embedding-3-small",
            "metadata": {
                "agent_name": "embed worker",
                "repository": "litellm",
                "requested_model_alias": "aawm-mini",
            },
        }
        first_request = _build_aawm_route_log_request(
            headers={"user-agent": "codex-cli/0.119.0-alpha.29"},
        )
        second_request = _build_aawm_route_log_request(
            client=("172.19.0.1", 52835),
            headers={"user-agent": "codex-cli/0.119.0-alpha.29"},
        )

        route_logger = logging.getLogger("LiteLLM AAWM Route")
        route_logger.addHandler(caplog.handler)
        try:
            with caplog.at_level(logging.INFO, logger=route_logger.name):
                emit_aawm_route_access_log(
                    request=first_request,
                    target="https://api.openai.com/v1/embeddings",
                    request_body=request_body,
                    route_type="aembedding",
                )
                emit_aawm_route_access_log(
                    request=second_request,
                    target="https://api.openai.com/v1/embeddings",
                    request_body=request_body,
                    route_type="aembedding",
                )
        finally:
            route_logger.removeHandler(caplog.handler)
            clear_aawm_route_rollups()
            clear_aawm_route_log_dedup_state()

        route_records = [
            record.getMessage()
            for record in caplog.records
            if " [EMBED] " in record.getMessage()
        ]
        assert len(route_records) == 1

        access_filter = AawmRouteAccessLogReplacementFilter()
        assert access_filter.filter(_build_uvicorn_access_record()) is False
        assert (
            access_filter.filter(
                _build_uvicorn_access_record(client_addr="172.19.0.1:52835")
            )
            is False
        )

    def test_aawm_route_log_rollup_records_completed_turns(
        self,
        caplog,
        monkeypatch,
    ):
        clear_aawm_route_access_log_replacements()
        clear_aawm_route_rollups()
        monkeypatch.setenv("AAWM_ROUTE_ROLLUP_INTERVAL_SECONDS", "60")
        request_body = {
            "model": "gpt-5.5",
            "metadata": {
                "agent_name": "litellm",
                "repository": "litellm",
            },
        }
        kwargs = {"litellm_params": {"metadata": {}}}
        request = _build_aawm_route_log_request(
            url="http://127.0.0.1:4001/openai_passthrough/responses",
            headers={"user-agent": "codex-cli/0.141.0"},
        )

        route_logger = logging.getLogger("LiteLLM AAWM Route")
        route_logger.addHandler(caplog.handler)
        try:
            with caplog.at_level(logging.INFO, logger=route_logger.name):
                emit_aawm_route_access_log(
                    request=request,
                    target="https://chatgpt.com/backend-api/codex/responses",
                    request_body=request_body,
                    kwargs=kwargs,
                )
                record_aawm_route_rollup_turn(kwargs)
                flushed = flush_aawm_route_rollups(force=True)
        finally:
            route_logger.removeHandler(caplog.handler)
            clear_aawm_route_rollups()

        rendered = "\n".join(flushed)
        assert len(flushed) == 2
        assert (
            "litellm#Codex[0.141.0] /openai_passthrough/responses"
        ) in rendered
        assert " - gpt-5.5:none - Turns: 1" in rendered
        assert "chatgpt.com/backend-api/codex/responses" not in rendered
        assert " [ROUTE] " not in rendered

    def test_route_rollup_account_attribution_uses_bound_openai_state(
        self,
        monkeypatch,
    ):
        from litellm.proxy.aawm_route_logging import (
            build_aawm_route_rollup_context,
            record_aawm_route_rollup_failure,
        )

        clear_aawm_route_rollups()
        monkeypatch.setenv("AAWM_ROUTE_ROLLUP_INTERVAL_SECONDS", "60")
        target = "https://chatgpt.com/backend-api/codex/responses"
        request_body = {"model": "gpt-5.5"}
        spoofed_metadata = {
            "repository": "litellm",
            "canonical_session_identity": "session-trusted",
            "agent_id": "agent-trusted",
            "thread_id": "thread-trusted",
            "codex_auto_agent_selected_provider": "openrouter",
            "codex_oauth_account_hash": "spoofed-hash",
            "codex_oauth_account_display": "unmasked@example.com",
        }

        try:
            untrusted_request = _build_aawm_route_log_request(
                url="http://127.0.0.1:4001/openai_passthrough/responses",
                headers={"user-agent": "codex-cli/0.141.0"},
            )
            untrusted_request.state.aawm_codex_oauth_selected_account = None
            untrusted_kwargs = {
                "litellm_call_id": "call-untrusted",
                "litellm_params": {"metadata": dict(spoofed_metadata)},
            }
            untrusted_context = build_aawm_route_rollup_context(
                request=untrusted_request,
                target=target,
                request_body=request_body,
                kwargs=untrusted_kwargs,
            )
            assert untrusted_context is not None
            assert "codex_oauth_account_hash" not in untrusted_context
            assert "codex_oauth_account_display" not in untrusted_context
            emit_aawm_route_access_log(
                request=untrusted_request,
                target=target,
                request_body=request_body,
                kwargs=untrusted_kwargs,
                completed=True,
            )
            untrusted_rendered = "\n".join(
                flush_aawm_route_rollups(force=True)
            )
            assert " - gpt-5.5:none - Turns: 1" in untrusted_rendered
            assert "unmasked@example.com" not in untrusted_rendered

            clear_aawm_route_rollups()
            trusted_request = _build_aawm_route_log_request(
                url="http://127.0.0.1:4001/openai_passthrough/responses",
                headers={"user-agent": "codex-cli/0.141.0"},
            )
            trusted_request.state.aawm_codex_oauth_selected_account = {
                "provider": "openai",
                "account_hash": "trusted-hash",
                "account_display": "a*@example.com",
            }
            trusted_kwargs = {
                "litellm_call_id": "call-trusted",
                "litellm_params": {"metadata": dict(spoofed_metadata)},
            }
            trusted_context = build_aawm_route_rollup_context(
                request=trusted_request,
                target=target,
                request_body=request_body,
                kwargs=trusted_kwargs,
            )
            assert trusted_context is not None
            assert trusted_context["codex_auto_agent_selected_provider"] == (
                "openai"
            )
            assert trusted_context["codex_oauth_account_hash"] == "trusted-hash"
            assert trusted_context["codex_oauth_account_display"] == (
                "a*@example.com"
            )
            assert trusted_context["litellm_call_id"] == "call-trusted"
            assert trusted_context["canonical_session_identity"] == (
                "session-trusted"
            )
            assert trusted_context["origin_actor_id"] == "agent-trusted"
            assert trusted_context["origin_thread_id"] == "thread-trusted"
            emit_aawm_route_access_log(
                request=trusted_request,
                target=target,
                request_body=request_body,
                kwargs=trusted_kwargs,
                completed=True,
            )
            trusted_rendered = "\n".join(
                flush_aawm_route_rollups(force=True)
            )
            assert " - gpt-5.5 (a*@example.com):none - Turns: 1" in (
                trusted_rendered
            )
            assert "unmasked@example.com" not in trusted_rendered

            clear_aawm_route_rollups()
            failed_request = _build_aawm_route_log_request(
                url="http://127.0.0.1:4001/openai_passthrough/responses",
                headers={"user-agent": "codex-cli/0.141.0"},
            )
            failed_request.state.aawm_codex_oauth_selected_account = {
                "provider": "openai",
                "account_hash": "trusted-hash",
                "account_display": "a*@example.com",
            }
            failed_kwargs = {
                "litellm_call_id": "call-failed",
                "litellm_params": {"metadata": dict(spoofed_metadata)},
            }
            emit_aawm_route_access_log(
                request=failed_request,
                target=target,
                request_body=request_body,
                kwargs=failed_kwargs,
                completed=False,
            )
            assert record_aawm_route_rollup_failure(
                failed_kwargs,
                message="provider returned failure",
            )
            failed_rendered = "\n".join(
                flush_aawm_route_rollups(force=True)
            )
            assert " - gpt-5.5:none - Turns: 0" in failed_rendered
            assert "a*@example.com" not in failed_rendered
            assert "unmasked@example.com" not in failed_rendered
        finally:
            clear_aawm_route_rollups()

    def test_aawm_route_log_rollup_prefers_codex_turn_repository_over_placeholder_metadata(
        self,
        caplog,
        monkeypatch,
    ):
        clear_aawm_route_access_log_replacements()
        clear_aawm_route_rollups()
        monkeypatch.setenv("AAWM_ROUTE_ROLLUP_INTERVAL_SECONDS", "60")
        request_body = {
            "model": "gpt-5.5",
            "metadata": {
                "repository": "wt-ops-xyz",
                "client_name": "codex-tui",
            },
        }
        kwargs = {"litellm_params": {"metadata": {}}}
        request = _build_aawm_route_log_request(
            url="http://127.0.0.1:4001/openai_passthrough/responses",
            headers={
                "user-agent": "codex-tui/0.142.4",
                "x-codex-turn-metadata": json.dumps(
                    {"project_path": "/home/zepfu/projects/litellm"}
                ),
            },
        )

        route_logger = logging.getLogger("LiteLLM AAWM Route")
        route_logger.addHandler(caplog.handler)
        try:
            with caplog.at_level(logging.INFO, logger=route_logger.name):
                emit_aawm_route_access_log(
                    request=request,
                    target="https://chatgpt.com/backend-api/codex/responses",
                    request_body=request_body,
                    kwargs=kwargs,
                )
                record_aawm_route_rollup_turn(kwargs)
                flushed = flush_aawm_route_rollups(force=True)
        finally:
            route_logger.removeHandler(caplog.handler)
            clear_aawm_route_rollups()

        rendered = "\n".join(flushed)
        assert "litellm#Codex[0.142.4] /openai_passthrough/responses" in rendered
        assert "wt-ops-xyz#Codex" not in rendered

    def test_aawm_route_log_rollup_drops_codex_placeholder_repository_without_turn_metadata(
        self,
        caplog,
        monkeypatch,
    ):
        clear_aawm_route_access_log_replacements()
        clear_aawm_route_rollups()
        monkeypatch.setenv("AAWM_ROUTE_ROLLUP_INTERVAL_SECONDS", "60")
        request_body = {
            "model": "gpt-5.4-mini",
            "metadata": {
                "repository": "x",
                "client_name": "codex-tui",
            },
        }
        kwargs = {"litellm_params": {"metadata": {}}}
        request = _build_aawm_route_log_request(
            url="http://127.0.0.1:4001/openai_passthrough/responses",
            headers={"user-agent": "codex-tui/0.142.4"},
        )

        route_logger = logging.getLogger("LiteLLM AAWM Route")
        route_logger.addHandler(caplog.handler)
        try:
            with caplog.at_level(logging.INFO, logger=route_logger.name):
                emit_aawm_route_access_log(
                    request=request,
                    target="https://chatgpt.com/backend-api/codex/responses",
                    request_body=request_body,
                    kwargs=kwargs,
                )
                record_aawm_route_rollup_turn(kwargs)
                flushed = flush_aawm_route_rollups(force=True)
        finally:
            route_logger.removeHandler(caplog.handler)
            clear_aawm_route_rollups()

        rendered = "\n".join(flushed)
        assert "Codex[0.142.4] /openai_passthrough/responses" in rendered
        assert "x#Codex" not in rendered

    def test_aawm_route_rollup_groups_by_model_alias_without_agent_breakouts(
        self,
        caplog,
        monkeypatch,
    ):
        clear_aawm_route_access_log_replacements()
        clear_aawm_route_rollups()
        monkeypatch.setenv("AAWM_ROUTE_ROLLUP_INTERVAL_SECONDS", "60")
        base_metadata = {
            "repository": "aegis",
            "client_name": "claude-code",
            "client_version": "2.1.178",
        }
        request = _build_aawm_route_log_request(
            url="http://127.0.0.1:4001/anthropic/v1/messages?beta=true",
            headers={"user-agent": "claude-code/2.1.178"},
        )

        route_logger = logging.getLogger("LiteLLM AAWM Route")
        route_logger.addHandler(caplog.handler)
        try:
            with caplog.at_level(logging.INFO, logger=route_logger.name):
                first_kwargs = {"litellm_params": {"metadata": {}}}
                emit_aawm_route_access_log(
                    request=request,
                    target="https://api.anthropic.com/v1/messages",
                    request_body={
                        "model": "claude-opus-4-8",
                        "metadata": base_metadata,
                    },
                    kwargs=first_kwargs,
                )
                record_aawm_route_rollup_turn(first_kwargs)

                second_kwargs = {"litellm_params": {"metadata": {}}}
                emit_aawm_route_access_log(
                    request=_build_aawm_route_log_request(
                        url="http://127.0.0.1:4001/anthropic/v1/messages?beta=true",
                        headers={"user-agent": "claude-code/2.1.178"},
                    ),
                    target="https://api.anthropic.com/v1/messages",
                    request_body={
                        "model": "claude-opus-4-8",
                        "metadata": {
                            **base_metadata,
                            "agent_name": "orchestrator",
                        },
                    },
                    kwargs=second_kwargs,
                )
                record_aawm_route_rollup_turn(second_kwargs)
                flushed = flush_aawm_route_rollups(force=True)
        finally:
            route_logger.removeHandler(caplog.handler)
            clear_aawm_route_rollups()

        rendered = "\n".join(flushed)
        assert len(flushed) == 2
        assert (
            "aegis#Claude[2.1.178] /anthropic/v1/messages?beta=true"
        ) in rendered
        assert " - claude-opus-4-8:none - Turns: 2" in rendered
        assert "api.anthropic.com/v1/messages" not in rendered
        assert "orchestrator.claude-opus-4-8" not in rendered

    def test_aawm_route_rollup_disabled_restores_immediate_route_log(
        self,
        caplog,
        monkeypatch,
    ):
        clear_aawm_route_access_log_replacements()
        clear_aawm_route_rollups()
        monkeypatch.setenv("AAWM_ROUTE_ROLLUP_INTERVAL_SECONDS", "0")
        request = _build_aawm_route_log_request(
            url="http://127.0.0.1:4001/openai_passthrough/responses",
            headers={"user-agent": "codex-cli/0.141.0"},
        )

        route_logger = logging.getLogger("LiteLLM AAWM Route")
        route_logger.addHandler(caplog.handler)
        try:
            with caplog.at_level(logging.INFO, logger=route_logger.name):
                emit_aawm_route_access_log(
                    request=request,
                    target="https://chatgpt.com/backend-api/codex/responses",
                    request_body={"model": "gpt-5.5"},
                    completed=True,
                )
        finally:
            route_logger.removeHandler(caplog.handler)
            clear_aawm_route_rollups()

        rendered = "\n".join(record.getMessage() for record in caplog.records)
        assert " [ROUTE] Codex/0.141.0" in rendered
        assert "gpt-5.5" in rendered

    @pytest.mark.asyncio
    async def test_stream_timeout_header_processing(self):
        """
        Test that x-litellm-stream-timeout header gets processed and added to request data as stream_timeout.
        """
        from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup

        # Test with stream timeout header
        headers_with_timeout = {"x-litellm-stream-timeout": "30.5"}
        result = LiteLLMProxyRequestSetup._get_stream_timeout_from_request(
            headers_with_timeout
        )
        assert result == 30.5

        # Test without stream timeout header
        headers_without_timeout = {}
        result = LiteLLMProxyRequestSetup._get_stream_timeout_from_request(
            headers_without_timeout
        )
        assert result is None

        # Test with invalid header value (should raise ValueError when converting to float)
        headers_with_invalid = {"x-litellm-stream-timeout": "invalid"}
        with pytest.raises(ValueError):
            LiteLLMProxyRequestSetup._get_stream_timeout_from_request(
                headers_with_invalid
            )

    @pytest.mark.asyncio
    async def test_add_litellm_data_to_request_with_stream_timeout_header(self):
        """
        Test that x-litellm-stream-timeout header gets processed and added to request data
        when calling add_litellm_data_to_request.
        """
        from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

        # Create test data with a basic completion request
        test_data = {
            "model": "gpt-3.5-turbo",
            "messages": [{"role": "user", "content": "Hello"}],
        }

        # Mock request with stream timeout header
        mock_request = MagicMock(spec=Request)
        mock_request.headers = {"x-litellm-stream-timeout": "45.0"}
        mock_request.url.path = "/v1/chat/completions"
        mock_request.method = "POST"
        mock_request.query_params = {}
        mock_request.client = None

        # Create a minimal mock with just the required attributes
        mock_user_api_key_dict = MagicMock()
        mock_user_api_key_dict.api_key = "test_api_key_hash"
        mock_user_api_key_dict.tpm_limit = None
        mock_user_api_key_dict.rpm_limit = None
        mock_user_api_key_dict.max_budget = None
        mock_user_api_key_dict.spend = 0
        mock_user_api_key_dict.allowed_model_region = None
        mock_user_api_key_dict.key_alias = None
        mock_user_api_key_dict.user_id = None
        mock_user_api_key_dict.team_id = None
        mock_user_api_key_dict.metadata = {}  # Prevent enterprise feature check
        mock_user_api_key_dict.team_metadata = None
        mock_user_api_key_dict.org_id = None
        mock_user_api_key_dict.team_alias = None
        mock_user_api_key_dict.end_user_id = None
        mock_user_api_key_dict.user_email = None
        mock_user_api_key_dict.request_route = None
        mock_user_api_key_dict.team_max_budget = None
        mock_user_api_key_dict.team_spend = None
        mock_user_api_key_dict.model_max_budget = None
        mock_user_api_key_dict.parent_otel_span = None
        mock_user_api_key_dict.team_model_aliases = None

        general_settings = {}
        mock_proxy_config = MagicMock()

        # Call the actual function that processes headers and adds data
        result_data = await add_litellm_data_to_request(
            data=test_data,
            request=mock_request,
            general_settings=general_settings,
            user_api_key_dict=mock_user_api_key_dict,
            version=None,
            proxy_config=mock_proxy_config,
        )

        # Verify that stream_timeout was extracted from header and added to request data
        assert "stream_timeout" in result_data
        assert result_data["stream_timeout"] == 45.0

        # Verify that the original test data is preserved
        assert result_data["model"] == "gpt-3.5-turbo"
        assert result_data["messages"] == [{"role": "user", "content": "Hello"}]

    def test_get_custom_headers_with_discount_info(self):
        """
        Test that discount information is correctly extracted from logging object
        and included in response headers.
        """
        from litellm.litellm_core_utils.litellm_logging import (
            Logging as LiteLLMLoggingObj,
        )

        # Create mock user API key dict
        mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key_dict.tpm_limit = None
        mock_user_api_key_dict.rpm_limit = None
        mock_user_api_key_dict.max_budget = None
        mock_user_api_key_dict.spend = 0

        # Create logging object with cost breakdown including discount
        logging_obj = LiteLLMLoggingObj(
            model="vertex_ai/gemini-pro",
            messages=[{"role": "user", "content": "test"}],
            stream=False,
            call_type="completion",
            start_time=None,
            litellm_call_id="test-call-id",
            function_id="test-function-id",
        )

        # Set cost breakdown with discount information
        logging_obj.set_cost_breakdown(
            input_cost=0.00005,
            output_cost=0.00005,
            total_cost=0.000095,  # After 5% discount
            cost_for_built_in_tools_cost_usd_dollar=0.0,
            original_cost=0.0001,
            discount_percent=0.05,
            discount_amount=0.000005,
        )

        # Call get_custom_headers with discount info
        headers = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            call_id="test-call-id",
            response_cost=0.000095,
            litellm_logging_obj=logging_obj,
        )

        # Verify discount headers are present
        assert "x-litellm-response-cost" in headers
        assert float(headers["x-litellm-response-cost"]) == 0.000095

        assert "x-litellm-response-cost-original" in headers
        assert float(headers["x-litellm-response-cost-original"]) == 0.0001

        assert "x-litellm-response-cost-discount-amount" in headers
        assert float(headers["x-litellm-response-cost-discount-amount"]) == 0.000005

    def test_get_custom_headers_without_discount_info(self):
        """
        Test that when no discount is applied, discount headers are not included.
        """
        from litellm.litellm_core_utils.litellm_logging import (
            Logging as LiteLLMLoggingObj,
        )

        # Create mock user API key dict
        mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key_dict.tpm_limit = None
        mock_user_api_key_dict.rpm_limit = None
        mock_user_api_key_dict.max_budget = None
        mock_user_api_key_dict.spend = 0

        # Create logging object without discount
        logging_obj = LiteLLMLoggingObj(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "test"}],
            stream=False,
            call_type="completion",
            start_time=None,
            litellm_call_id="test-call-id",
            function_id="test-function-id",
        )

        # Set cost breakdown without discount information
        logging_obj.set_cost_breakdown(
            input_cost=0.00005,
            output_cost=0.00005,
            total_cost=0.0001,
            cost_for_built_in_tools_cost_usd_dollar=0.0,
        )

        # Call get_custom_headers
        headers = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            call_id="test-call-id",
            response_cost=0.0001,
            litellm_logging_obj=logging_obj,
        )

        # Verify discount headers are NOT present
        assert "x-litellm-response-cost" in headers
        assert float(headers["x-litellm-response-cost"]) == 0.0001

        # Discount headers should not be in the final dict
        assert "x-litellm-response-cost-original" not in headers
        assert "x-litellm-response-cost-discount-amount" not in headers

    def test_get_custom_headers_with_margin_info(self):
        """
        Test that margin headers are included when margin is applied.
        """
        from litellm.litellm_core_utils.litellm_logging import (
            Logging as LiteLLMLoggingObj,
        )

        # Create mock user API key dict
        mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key_dict.tpm_limit = None
        mock_user_api_key_dict.rpm_limit = None
        mock_user_api_key_dict.max_budget = None
        mock_user_api_key_dict.spend = 0

        # Create logging object with margin
        logging_obj = LiteLLMLoggingObj(
            model="gpt-4",
            messages=[],
            stream=False,
            call_type="completion",
            start_time=None,
            litellm_call_id="test-call-id-margin",
            function_id="test-function",
        )
        logging_obj.set_cost_breakdown(
            input_cost=0.00005,
            output_cost=0.00005,
            total_cost=0.00011,
            cost_for_built_in_tools_cost_usd_dollar=0.0,
            original_cost=0.0001,
            margin_percent=0.10,
            margin_total_amount=0.00001,
        )

        headers = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            response_cost=0.00011,
            litellm_logging_obj=logging_obj,
        )

        # Verify margin headers are present
        assert "x-litellm-response-cost" in headers
        assert float(headers["x-litellm-response-cost"]) == 0.00011

        assert "x-litellm-response-cost-margin-amount" in headers
        assert float(headers["x-litellm-response-cost-margin-amount"]) == 0.00001

        assert "x-litellm-response-cost-margin-percent" in headers
        assert float(headers["x-litellm-response-cost-margin-percent"]) == 0.10

    def test_get_custom_headers_without_margin_info(self):
        """
        Test that when no margin is applied, margin headers are not included.
        """
        from litellm.litellm_core_utils.litellm_logging import (
            Logging as LiteLLMLoggingObj,
        )

        # Create mock user API key dict
        mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key_dict.tpm_limit = None
        mock_user_api_key_dict.rpm_limit = None
        mock_user_api_key_dict.max_budget = None
        mock_user_api_key_dict.spend = 0

        # Create logging object without margin
        logging_obj = LiteLLMLoggingObj(
            model="gpt-4",
            messages=[],
            stream=False,
            call_type="completion",
            start_time=None,
            litellm_call_id="test-call-id-no-margin",
            function_id="test-function",
        )
        logging_obj.set_cost_breakdown(
            input_cost=0.00005,
            output_cost=0.00005,
            total_cost=0.0001,
            cost_for_built_in_tools_cost_usd_dollar=0.0,
        )

        headers = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            response_cost=0.0001,
            litellm_logging_obj=logging_obj,
        )

        # Verify margin headers are not present
        assert "x-litellm-response-cost-margin-amount" not in headers
        assert "x-litellm-response-cost-margin-percent" not in headers

    def test_get_cost_breakdown_from_logging_obj_helper(self):
        """
        Test the helper function that extracts cost breakdown information.
        """
        from litellm.litellm_core_utils.litellm_logging import (
            Logging as LiteLLMLoggingObj,
        )

        # Test with discount info
        logging_obj = LiteLLMLoggingObj(
            model="vertex_ai/gemini-pro",
            messages=[{"role": "user", "content": "test"}],
            stream=False,
            call_type="completion",
            start_time=None,
            litellm_call_id="test-call-id",
            function_id="test-function-id",
        )
        logging_obj.set_cost_breakdown(
            input_cost=0.00005,
            output_cost=0.00005,
            total_cost=0.000095,
            cost_for_built_in_tools_cost_usd_dollar=0.0,
            original_cost=0.0001,
            discount_percent=0.05,
            discount_amount=0.000005,
        )

        (
            original_cost,
            discount_amount,
            margin_total_amount,
            margin_percent,
        ) = _get_cost_breakdown_from_logging_obj(logging_obj)
        assert original_cost == 0.0001
        assert discount_amount == 0.000005
        assert margin_total_amount is None
        assert margin_percent is None

        # Test with margin info
        logging_obj_with_margin = LiteLLMLoggingObj(
            model="gpt-4",
            messages=[{"role": "user", "content": "test"}],
            stream=False,
            call_type="completion",
            start_time=None,
            litellm_call_id="test-call-id-margin",
            function_id="test-function-id-margin",
        )
        logging_obj_with_margin.set_cost_breakdown(
            input_cost=0.00005,
            output_cost=0.00005,
            total_cost=0.00011,
            cost_for_built_in_tools_cost_usd_dollar=0.0,
            original_cost=0.0001,
            margin_percent=0.10,
            margin_total_amount=0.00001,
        )

        (
            original_cost,
            discount_amount,
            margin_total_amount,
            margin_percent,
        ) = _get_cost_breakdown_from_logging_obj(logging_obj_with_margin)
        assert original_cost == 0.0001
        assert discount_amount is None
        assert margin_total_amount == 0.00001
        assert margin_percent == 0.10

        # Test with no discount or margin info
        logging_obj_no_discount = LiteLLMLoggingObj(
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "test"}],
            stream=False,
            call_type="completion",
            start_time=None,
            litellm_call_id="test-call-id-2",
            function_id="test-function-id-2",
        )
        logging_obj_no_discount.set_cost_breakdown(
            input_cost=0.00005,
            output_cost=0.00005,
            total_cost=0.0001,
            cost_for_built_in_tools_cost_usd_dollar=0.0,
        )

        (
            original_cost,
            discount_amount,
            margin_total_amount,
            margin_percent,
        ) = _get_cost_breakdown_from_logging_obj(logging_obj_no_discount)
        assert original_cost is None
        assert discount_amount is None
        assert margin_total_amount is None
        assert margin_percent is None

        # Test with None logging object
        (
            original_cost,
            discount_amount,
            margin_total_amount,
            margin_percent,
        ) = _get_cost_breakdown_from_logging_obj(None)
        assert original_cost is None
        assert discount_amount is None
        assert margin_total_amount is None
        assert margin_percent is None

    def test_get_custom_headers_key_spend_includes_response_cost(self):
        """
        Test that x-litellm-key-spend header includes the current request's response_cost.

        This ensures that the spend header reflects the updated spend including the current
        request, even though spend tracking updates happen asynchronously after the response.
        """
        # Create mock user API key dict with initial spend
        mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key_dict.tpm_limit = None
        mock_user_api_key_dict.rpm_limit = None
        mock_user_api_key_dict.max_budget = None
        mock_user_api_key_dict.spend = 0.001  # Initial spend: $0.001

        # Test case 1: response_cost is provided as float
        response_cost_1 = 0.0005  # Current request cost: $0.0005
        headers_1 = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            call_id="test-call-id-1",
            response_cost=response_cost_1,
        )

        assert "x-litellm-key-spend" in headers_1
        expected_spend_1 = 0.001 + 0.0005  # Initial spend + current request cost
        assert float(headers_1["x-litellm-key-spend"]) == pytest.approx(
            expected_spend_1, abs=1e-10
        )
        assert float(headers_1["x-litellm-response-cost"]) == response_cost_1

        # Test case 2: response_cost is provided as string
        response_cost_2 = "0.0003"  # Current request cost as string
        headers_2 = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            call_id="test-call-id-2",
            response_cost=response_cost_2,
        )

        assert "x-litellm-key-spend" in headers_2
        expected_spend_2 = 0.001 + 0.0003  # Initial spend + current request cost
        assert float(headers_2["x-litellm-key-spend"]) == pytest.approx(
            expected_spend_2, abs=1e-10
        )

        # Test case 3: response_cost is None (should use original spend)
        headers_3 = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            call_id="test-call-id-3",
            response_cost=None,
        )

        assert "x-litellm-key-spend" in headers_3
        assert (
            float(headers_3["x-litellm-key-spend"]) == 0.001
        )  # Should use original spend

        # Test case 4: response_cost is 0 (should not change spend)
        headers_4 = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            call_id="test-call-id-4",
            response_cost=0.0,
        )

        assert "x-litellm-key-spend" in headers_4
        assert (
            float(headers_4["x-litellm-key-spend"]) == 0.001
        )  # Should remain unchanged for 0 cost

        # Test case 5: user_api_key_dict.spend is None (should default to 0.0)
        mock_user_api_key_dict.spend = None
        headers_5 = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            call_id="test-call-id-5",
            response_cost=0.0002,
        )

        assert "x-litellm-key-spend" in headers_5
        assert float(headers_5["x-litellm-key-spend"]) == 0.0002  # 0.0 + 0.0002

        # Test case 6: response_cost is negative (should not be added, use original spend)
        mock_user_api_key_dict.spend = 0.001
        headers_6 = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            call_id="test-call-id-6",
            response_cost=-0.0001,  # Negative cost (should not be added)
        )

        assert "x-litellm-key-spend" in headers_6
        assert (
            float(headers_6["x-litellm-key-spend"]) == 0.001
        )  # Should use original spend

        # Test case 7: response_cost is invalid string (should fallback to original spend)
        headers_7 = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            call_id="test-call-id-7",
            response_cost="invalid",  # Invalid string
        )

        assert "x-litellm-key-spend" in headers_7
        assert (
            float(headers_7["x-litellm-key-spend"]) == 0.001
        )  # Should use original spend on error

    @pytest.mark.asyncio
    async def test_queue_time_seconds_is_set_in_metadata(self, monkeypatch):
        """
        Test that queue_time_seconds is correctly calculated and stored in metadata
        after add_litellm_data_to_request populates arrival_time.

        This verifies the fix for the bug where queue_time_seconds was always None
        because arrival_time was read BEFORE add_litellm_data_to_request set it.
        """
        processing_obj = ProxyBaseLLMRequestProcessing(data={})
        mock_request = MagicMock(spec=Request)
        mock_request.headers = {}
        mock_request.url = MagicMock()
        mock_request.url.path = "/v1/chat/completions"

        async def mock_add_litellm_data_to_request(*args, **kwargs):
            data = kwargs.get("data", args[0] if args else {})
            # Simulate what add_litellm_data_to_request does: set arrival_time
            import time

            data["proxy_server_request"] = {
                "url": "/v1/chat/completions",
                "method": "POST",
                "headers": {},
                "body": {},
                "arrival_time": time.time() - 0.5,  # Simulate request arrived 0.5s ago
            }
            data["metadata"] = data.get("metadata", {})
            return data

        async def mock_pre_call_hook(user_api_key_dict, data, call_type):
            return copy.deepcopy(data)

        mock_proxy_logging_obj = MagicMock(spec=ProxyLogging)
        mock_proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=mock_pre_call_hook)
        monkeypatch.setattr(
            litellm.proxy.common_request_processing,
            "add_litellm_data_to_request",
            mock_add_litellm_data_to_request,
        )
        mock_general_settings = {}
        mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)
        mock_proxy_config = MagicMock(spec=ProxyConfig)
        route_type = "acompletion"

        (
            returned_data,
            logging_obj,
        ) = await processing_obj.common_processing_pre_call_logic(
            request=mock_request,
            general_settings=mock_general_settings,
            user_api_key_dict=mock_user_api_key_dict,
            proxy_logging_obj=mock_proxy_logging_obj,
            proxy_config=mock_proxy_config,
            route_type=route_type,
        )

        # Verify queue_time_seconds is set and non-negative
        metadata = returned_data.get("metadata", {})
        assert (
            "queue_time_seconds" in metadata
        ), "queue_time_seconds should be set in metadata"
        assert (
            metadata["queue_time_seconds"] >= 0.5
        ), f"queue_time_seconds should be at least 0.5, got {metadata['queue_time_seconds']}"


@pytest.mark.asyncio
class TestCommonRequestProcessingHelpers:
    async def consume_stream(self, streaming_response: StreamingResponse) -> list:
        content = []
        async for chunk_bytes in streaming_response.body_iterator:
            content.append(chunk_bytes)
        return content

    @pytest.mark.parametrize(
        "event_line, expected_code",
        [
            (
                'data: {"error": {"code": 400, "message": "bad request"}}',
                400,
            ),  # Valid integer code
            (
                'data: {"error": {"code": "401", "message": "unauthorized"}}',
                401,
            ),  # Valid string-integer code
            (
                'data: {"error": {"code": "invalid_code", "message": "error"}}',
                None,
            ),  # Invalid string code
            (
                'data: {"error": {"code": 99, "message": "too low"}}',
                None,
            ),  # Integer code too low
            (
                'data: {"error": {"code": 600, "message": "too high"}}',
                None,
            ),  # Integer code too high
            (
                'data: {"id": "123", "content": "hello"}',
                None,
            ),  # Non-error SSE event
            ("data: [DONE]", None),  # SSE [DONE] event
            ("data: ", None),  # SSE empty data event
            (
                'data: {"error": {"code": 400',
                None,
            ),  # Malformed JSON
            ("id: 123", None),  # Non-SSE event line
            (
                'data: {"error": {"message": "some error"}}',
                None,
            ),  # Error event without 'code' field
            (
                'data: {"error": {"code": null, "message": "code is null"}}',
                None,
            ),  # Error with null code
        ],
    )
    async def test_parse_event_data_for_error(self, event_line, expected_code):
        assert await _parse_event_data_for_error(event_line) == expected_code

    async def test_create_streaming_response_first_chunk_is_error(self):
        """
        Test that when the first chunk is an error, a JSON error response is returned
        instead of an SSE streaming response
        """

        async def mock_generator():
            yield 'data: {"error": {"code": 403, "message": "forbidden"}}\n\n'
            yield 'data: {"content": "more data"}\n\n'
            yield "data: [DONE]\n\n"

        response = await create_response(mock_generator(), "text/event-stream", {})
        # Should return JSONResponse instead of StreamingResponse
        assert isinstance(response, JSONResponse)
        assert response.status_code == status.HTTP_403_FORBIDDEN
        # Verify the response is in standard JSON error format
        import json

        body = json.loads(response.body.decode())
        assert "error" in body
        assert body["error"]["code"] == 403
        assert body["error"]["message"] == "forbidden"

    async def test_create_streaming_response_first_chunk_not_error(self):
        async def mock_generator():
            yield 'data: {"content": "first part"}\n\n'
            yield 'data: {"content": "second part"}\n\n'
            yield "data: [DONE]\n\n"

        response = await create_response(mock_generator(), "text/event-stream", {})
        assert response.status_code == status.HTTP_200_OK
        content = await self.consume_stream(response)
        assert content == [
            'data: {"content": "first part"}\n\n',
            'data: {"content": "second part"}\n\n',
            "data: [DONE]\n\n",
        ]

    async def test_create_streaming_response_empty_generator(self):
        async def mock_generator():
            if False:  # Never yields
                yield
            # Implicitly raises StopAsyncIteration

        response = await create_response(mock_generator(), "text/event-stream", {})
        assert response.status_code == status.HTTP_200_OK
        content = await self.consume_stream(response)
        assert content == []

    async def test_create_streaming_response_generator_raises_stop_async_iteration_immediately(
        self,
    ):
        mock_gen = AsyncMock()
        mock_gen.__anext__.side_effect = StopAsyncIteration

        response = await create_response(mock_gen, "text/event-stream", {})
        assert response.status_code == status.HTTP_200_OK
        content = await self.consume_stream(response)
        assert content == []

    async def test_create_streaming_response_generator_raises_unexpected_exception(
        self,
    ):
        mock_gen = AsyncMock()
        mock_gen.__anext__.side_effect = ValueError("Test error from generator")

        response = await create_response(mock_gen, "text/event-stream", {})
        assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR
        content = await self.consume_stream(response)
        expected_error_data = {
            "error": {
                "message": "Error processing stream start",
                "code": status.HTTP_500_INTERNAL_SERVER_ERROR,
            }
        }
        assert len(content) == 2
        # Use json.dumps to match the formatting in create_streaming_response's exception handler
        import json

        assert content[0] == f"data: {json.dumps(expected_error_data)}\n\n"
        assert content[1] == "data: [DONE]\n\n"

    async def test_create_streaming_response_first_chunk_error_string_code(self):
        """
        Test that when the first chunk contains a string error code, a JSON error response is returned
        """

        async def mock_generator():
            yield 'data: {"error": {"code": "429", "message": "too many requests"}}\n\n'
            yield "data: [DONE]\n\n"

        response = await create_response(mock_generator(), "text/event-stream", {})
        assert isinstance(response, JSONResponse)
        assert response.status_code == status.HTTP_429_TOO_MANY_REQUESTS
        # Verify the response is in standard JSON error format
        import json

        body = json.loads(response.body.decode())
        assert "error" in body
        assert body["error"]["code"] == "429"
        assert body["error"]["message"] == "too many requests"

    async def test_create_streaming_response_custom_headers(self):
        async def mock_generator():
            yield 'data: {"content": "data"}\n\n'
            yield "data: [DONE]\n\n"

        custom_headers = {"X-Custom-Header": "TestValue"}
        response = await create_response(
            mock_generator(), "text/event-stream", custom_headers
        )
        assert response.headers["x-custom-header"] == "TestValue"

    async def test_create_streaming_response_non_default_status_code(self):
        async def mock_generator():
            yield 'data: {"content": "data"}\n\n'
            yield "data: [DONE]\n\n"

        response = await create_response(
            mock_generator(),
            "text/event-stream",
            {},
            default_status_code=status.HTTP_201_CREATED,
        )
        assert response.status_code == status.HTTP_201_CREATED
        content = await self.consume_stream(response)
        assert content == [
            'data: {"content": "data"}\n\n',
            "data: [DONE]\n\n",
        ]

    async def test_create_streaming_response_first_chunk_is_done(self):
        async def mock_generator():
            yield "data: [DONE]\n\n"

        response = await create_response(mock_generator(), "text/event-stream", {})
        assert response.status_code == status.HTTP_200_OK  # Default status
        content = await self.consume_stream(response)
        assert content == ["data: [DONE]\n\n"]

    async def test_create_streaming_response_first_chunk_is_empty_data(self):
        async def mock_generator():
            yield "data: \n\n"
            yield 'data: {"content": "actual data"}\n\n'
            yield "data: [DONE]\n\n"

        response = await create_response(mock_generator(), "text/event-stream", {})
        assert response.status_code == status.HTTP_200_OK  # Default status
        content = await self.consume_stream(response)
        assert content == [
            "data: \n\n",
            'data: {"content": "actual data"}\n\n',
            "data: [DONE]\n\n",
        ]

    async def test_create_streaming_response_all_chunks_have_dd_trace(self):
        """Test that all stream chunks are wrapped with dd trace at the streaming generator level"""
        from unittest.mock import patch

        # Create a mock tracer
        mock_tracer = MagicMock()
        mock_span = MagicMock()
        mock_tracer.trace.return_value.__enter__.return_value = mock_span
        mock_tracer.trace.return_value.__exit__.return_value = None

        # Mock generator with multiple chunks
        async def mock_generator():
            yield 'data: {"content": "chunk 1"}\n\n'
            yield 'data: {"content": "chunk 2"}\n\n'
            yield 'data: {"content": "chunk 3"}\n\n'
            yield "data: [DONE]\n\n"

        # Patch the tracer in the common_request_processing module
        with patch("litellm.proxy.common_request_processing.tracer", mock_tracer):
            response = await create_response(mock_generator(), "text/event-stream", {})

            assert response.status_code == 200

            # Consume the stream to trigger the tracer calls
            content = await self.consume_stream(response)

            # Verify all chunks are present
            assert len(content) == 4
            assert content[0] == 'data: {"content": "chunk 1"}\n\n'
            assert content[1] == 'data: {"content": "chunk 2"}\n\n'
            assert content[2] == 'data: {"content": "chunk 3"}\n\n'
            assert content[3] == "data: [DONE]\n\n"

            # Verify that tracer.trace was called for each chunk (4 chunks total)
            assert mock_tracer.trace.call_count == 4

            actual_calls = mock_tracer.trace.call_args_list
            assert len(actual_calls) == 4

            for i, call in enumerate(actual_calls):
                args, kwargs = call
                assert (
                    args[0] == "streaming.chunk.yield"
                ), f"Call {i} should have operation name 'streaming.chunk.yield', got {args[0]}"

    async def test_create_streaming_response_dd_trace_with_error_chunk(self):
        """
        Test that when the first chunk contains an error, JSONResponse is returned
        and tracing is not triggered (since it's not a streaming response)
        """
        from unittest.mock import patch

        # Create a mock tracer
        mock_tracer = MagicMock()
        mock_span = MagicMock()
        mock_tracer.trace.return_value.__enter__.return_value = mock_span
        mock_tracer.trace.return_value.__exit__.return_value = None

        # Mock generator with error in first chunk
        async def mock_generator():
            yield 'data: {"error": {"code": 400, "message": "bad request"}}\n\n'
            yield 'data: {"content": "chunk after error"}\n\n'
            yield "data: [DONE]\n\n"

        # Patch the tracer in the common_request_processing module
        with patch("litellm.proxy.common_request_processing.tracer", mock_tracer):
            response = await create_response(mock_generator(), "text/event-stream", {})

            # Should return JSONResponse instead of StreamingResponse
            assert isinstance(response, JSONResponse)
            assert response.status_code == 400

            # Verify the response is in standard JSON error format
            import json

            body = json.loads(response.body.decode())
            assert "error" in body
            assert body["error"]["code"] == 400
            assert body["error"]["message"] == "bad request"

            # Since JSONResponse is returned instead of StreamingResponse, streaming tracing should not be triggered
            # tracer.trace should not be called
            assert mock_tracer.trace.call_count == 0


class TestExtractErrorFromSSEChunk:
    """Tests for _extract_error_from_sse_chunk function"""

    def test_extract_error_from_sse_chunk_with_valid_error(self):
        """Test extracting error information from a standard SSE chunk"""
        chunk = 'data: {"error": {"code": 403, "message": "forbidden", "type": "auth_error", "param": "api_key"}}\n\n'
        error = _extract_error_from_sse_chunk(chunk)

        assert error["code"] == 403
        assert error["message"] == "forbidden"
        assert error["type"] == "auth_error"
        assert error["param"] == "api_key"

    def test_extract_error_from_sse_chunk_with_string_code(self):
        """Test error code as string type"""
        chunk = 'data: {"error": {"code": "429", "message": "too many requests"}}\n\n'
        error = _extract_error_from_sse_chunk(chunk)

        assert error["code"] == "429"
        assert error["message"] == "too many requests"

    def test_extract_error_from_sse_chunk_with_bytes(self):
        """Test input as bytes type"""
        chunk = b'data: {"error": {"code": 500, "message": "internal error"}}\n\n'
        error = _extract_error_from_sse_chunk(chunk)

        assert error["code"] == 500
        assert error["message"] == "internal error"

    def test_extract_error_from_sse_chunk_with_done(self):
        """Test [DONE] marker should return default error"""
        chunk = "data: [DONE]\n\n"
        error = _extract_error_from_sse_chunk(chunk)

        assert error["message"] == "Unknown error"
        assert error["type"] == "internal_server_error"
        assert error["code"] == "500"
        assert error["param"] is None

    def test_extract_error_from_sse_chunk_without_error_field(self):
        """Test missing error field should return default error"""
        chunk = 'data: {"content": "some content"}\n\n'
        error = _extract_error_from_sse_chunk(chunk)

        assert error["message"] == "Unknown error"
        assert error["type"] == "internal_server_error"
        assert error["code"] == "500"

    def test_extract_error_from_sse_chunk_with_invalid_json(self):
        """Test invalid JSON should return default error"""
        chunk = "data: {invalid json}\n\n"
        error = _extract_error_from_sse_chunk(chunk)

        assert error["message"] == "Unknown error"
        assert error["type"] == "internal_server_error"
        assert error["code"] == "500"

    def test_extract_error_from_sse_chunk_without_data_prefix(self):
        """Test missing 'data:' prefix should return default error"""
        chunk = '{"error": {"code": 400, "message": "bad request"}}\n\n'
        error = _extract_error_from_sse_chunk(chunk)

        assert error["message"] == "Unknown error"
        assert error["type"] == "internal_server_error"
        assert error["code"] == "500"

    def test_extract_error_from_sse_chunk_with_empty_string(self):
        """Test empty string should return default error"""
        chunk = ""
        error = _extract_error_from_sse_chunk(chunk)

        assert error["message"] == "Unknown error"
        assert error["type"] == "internal_server_error"
        assert error["code"] == "500"

    def test_extract_error_from_sse_chunk_with_minimal_error(self):
        """Test minimal error object"""
        chunk = 'data: {"error": {"message": "error occurred"}}\n\n'
        error = _extract_error_from_sse_chunk(chunk)

        assert error["message"] == "error occurred"
        # Other fields should be obtained from the original error object (if exists)


class TestOverrideOpenAIResponseModel:
    """Tests for _override_openai_response_model function"""

    def test_override_model_preserves_fallback_model_when_fallback_occurred_object(
        self,
    ):
        """
        Test that when a fallback occurred (x-litellm-attempted-fallbacks > 0),
        the actual model used (fallback model) is preserved instead of being
        overridden with the requested model.

        This is the regression test to ensure the model being called is properly
        displayed when a fallback happens.
        """
        requested_model = "gpt-4"
        fallback_model = "gpt-3.5-turbo"

        # Create a mock object response with fallback model
        # _hidden_params is an attribute (not a dict key) accessed via getattr
        response_obj = MagicMock()
        response_obj.model = fallback_model
        response_obj._hidden_params = {
            "additional_headers": {"x-litellm-attempted-fallbacks": 1}
        }

        # Call the function - should preserve fallback model
        _override_openai_response_model(
            response_obj=response_obj,
            requested_model=requested_model,
            log_context="test_context",
        )

        # Verify the model was NOT overridden - should still be the fallback model
        assert response_obj.model == fallback_model
        assert response_obj.model != requested_model

    def test_override_model_preserves_fallback_model_multiple_fallbacks(self):
        """
        Test that when multiple fallbacks occurred, the actual model used
        (fallback model) is preserved.
        """
        requested_model = "gpt-4"
        fallback_model = "claude-haiku-4-5-20251001"

        # Create a mock object response with fallback model
        response_obj = MagicMock()
        response_obj.model = fallback_model
        response_obj._hidden_params = {
            "additional_headers": {
                "x-litellm-attempted-fallbacks": 2  # Multiple fallbacks
            }
        }

        # Call the function - should preserve fallback model
        _override_openai_response_model(
            response_obj=response_obj,
            requested_model=requested_model,
            log_context="test_context",
        )

        # Verify the model was NOT overridden - should still be the fallback model
        assert response_obj.model == fallback_model
        assert response_obj.model != requested_model

    def test_override_model_overrides_when_no_fallback_dict(self):
        """
        Test that when no fallback occurred, the model is overridden
        to match the requested model (dict response).
        """
        requested_model = "gpt-4"
        downstream_model = "gpt-3.5-turbo"

        # Create a dict response without fallback
        # For dict responses, _hidden_params won't be found via getattr,
        # so the fallback check won't trigger and model will be overridden
        response_obj = {"model": downstream_model}

        # Call the function - should override to requested model
        _override_openai_response_model(
            response_obj=response_obj,
            requested_model=requested_model,
            log_context="test_context",
        )

        # Verify the model WAS overridden to requested model
        assert response_obj["model"] == requested_model

    def test_override_model_overrides_when_no_fallback_object(self):
        """
        Test that when no fallback occurred (object response), the model is overridden
        to match the requested model.
        """
        requested_model = "gpt-4"
        downstream_model = "gpt-3.5-turbo"

        # Create a mock object response without fallback
        response_obj = MagicMock()
        response_obj.model = downstream_model
        response_obj._hidden_params = {
            "additional_headers": {}  # No attempted_fallbacks header
        }

        # Call the function - should override to requested model
        _override_openai_response_model(
            response_obj=response_obj,
            requested_model=requested_model,
            log_context="test_context",
        )

        # Verify the model WAS overridden to requested model
        assert response_obj.model == requested_model

    def test_override_model_overrides_when_attempted_fallbacks_is_zero(self):
        """
        Test that when attempted_fallbacks is 0 (no fallback occurred),
        the model is overridden to match the requested model.
        """
        requested_model = "gpt-4"
        downstream_model = "gpt-3.5-turbo"

        # Create a mock object response
        response_obj = MagicMock()
        response_obj.model = downstream_model
        response_obj._hidden_params = {
            "additional_headers": {
                "x-litellm-attempted-fallbacks": 0  # Zero means no fallback occurred
            }
        }

        # Call the function - should override to requested model
        _override_openai_response_model(
            response_obj=response_obj,
            requested_model=requested_model,
            log_context="test_context",
        )

        # Verify the model WAS overridden to requested model
        assert response_obj.model == requested_model

    def test_override_model_overrides_when_attempted_fallbacks_is_none(self):
        """
        Test that when attempted_fallbacks is None (not set),
        the model is overridden to match the requested model.
        """
        requested_model = "gpt-4"
        downstream_model = "gpt-3.5-turbo"

        # Create a mock object response
        response_obj = MagicMock()
        response_obj.model = downstream_model
        response_obj._hidden_params = {
            "additional_headers": {"x-litellm-attempted-fallbacks": None}
        }

        # Call the function - should override to requested model
        _override_openai_response_model(
            response_obj=response_obj,
            requested_model=requested_model,
            log_context="test_context",
        )

        # Verify the model WAS overridden to requested model
        assert response_obj.model == requested_model

    def test_override_model_no_hidden_params(self):
        """
        Test that when _hidden_params is not present, the model is overridden
        to match the requested model.
        """
        requested_model = "gpt-4"
        downstream_model = "gpt-3.5-turbo"

        # Create a mock object response without _hidden_params
        response_obj = MagicMock()
        response_obj.model = downstream_model
        # Don't set _hidden_params - getattr will return {}

        # Call the function - should override to requested model
        _override_openai_response_model(
            response_obj=response_obj,
            requested_model=requested_model,
            log_context="test_context",
        )

        # Verify the model WAS overridden to requested model
        assert response_obj.model == requested_model

    def test_override_model_skips_response_without_model_field(self, caplog):
        """
        Test that response types without OpenAI-compatible model fields are skipped
        without emitting an error.
        """
        response_obj = object()

        with caplog.at_level(logging.ERROR):
            _override_openai_response_model(
                response_obj=response_obj,
                requested_model="tei-reranker",
                log_context="test_context",
            )

        assert not caplog.records

    def test_override_model_no_requested_model(self):
        """
        Test that when requested_model is None or empty, the function returns early
        without modifying the response.
        """
        fallback_model = "gpt-3.5-turbo"

        # Create a mock object response
        response_obj = MagicMock()
        response_obj.model = fallback_model
        response_obj._hidden_params = {
            "additional_headers": {"x-litellm-attempted-fallbacks": 1}
        }

        # Call the function with None requested_model
        _override_openai_response_model(
            response_obj=response_obj,
            requested_model=None,
            log_context="test_context",
        )

        # Verify the model was not changed
        assert response_obj.model == fallback_model

        # Call with empty string
        _override_openai_response_model(
            response_obj=response_obj,
            requested_model="",
            log_context="test_context",
        )

        # Verify the model was not changed
        assert response_obj.model == fallback_model

    def test_override_model_preserves_azure_model_router_actual_model(self):
        """
        Test that when the requested model is an Azure Model Router, the actual
        model used (returned in the response) is preserved instead of being
        overridden.
        """
        requested_model = "azure_ai/model_router"
        actual_model_used = "azure_ai/gpt-5-nano-2025-08-07"

        response_obj = MagicMock()
        response_obj.model = actual_model_used
        response_obj._hidden_params = {"additional_headers": {}}

        _override_openai_response_model(
            response_obj=response_obj,
            requested_model=requested_model,
            log_context="test_context",
        )
        assert response_obj.model == actual_model_used
        assert response_obj.model != requested_model

    def test_override_model_preserves_azure_model_router_with_deployment_name(self):
        """
        Test that Azure Model Router with deployment name pattern also preserves
        the actual model used.
        """
        requested_model = "azure_ai/model_router/my-deployment"
        actual_model_used = "azure_ai/gpt-4.1-nano-2025-04-14"

        response_obj = MagicMock()
        response_obj.model = actual_model_used
        response_obj._hidden_params = {"additional_headers": {}}

        _override_openai_response_model(
            response_obj=response_obj,
            requested_model=requested_model,
            log_context="test_context",
        )
        assert response_obj.model == actual_model_used
        assert response_obj.model != requested_model

    def test_override_model_preserves_azure_model_router_with_hyphen(self):
        """
        Test that Azure Model Router with hyphen pattern (model-router) also preserves
        the actual model used.
        """
        requested_model = "azure_ai/model-router"
        actual_model_used = "azure_ai/gpt-5-nano-2025-08-07"

        response_obj = MagicMock()
        response_obj.model = actual_model_used
        response_obj._hidden_params = {"additional_headers": {}}

        _override_openai_response_model(
            response_obj=response_obj,
            requested_model=requested_model,
            log_context="test_context",
        )
        assert response_obj.model == actual_model_used
        assert response_obj.model != requested_model


class TestIsAzureModelRouterRequest:
    """Tests for _is_azure_model_router_request helper"""

    def test_detects_model_router_with_underscore(self):
        assert _is_azure_model_router_request("azure_ai/model_router") is True
        assert _is_azure_model_router_request("azure_ai/model_router/my-deployment") is True

    def test_detects_model_router_with_hyphen(self):
        assert _is_azure_model_router_request("azure_ai/model-router") is True
        assert _is_azure_model_router_request("model-router") is True

    def test_rejects_regular_models(self):
        assert _is_azure_model_router_request("azure_ai/gpt-4") is False
        assert _is_azure_model_router_request("gpt-4") is False
        assert _is_azure_model_router_request("openai/gpt-3.5-turbo") is False


class TestStreamingOverheadHeader:
    """
    Tests that x-litellm-overhead-duration-ms is emitted in streaming responses.

    Regression tests for: streaming requests not including overhead header.
    """

    def test_get_custom_headers_includes_overhead_when_set(self):
        """
        get_custom_headers() returns x-litellm-overhead-duration-ms
        when litellm_overhead_time_ms is in hidden_params.
        """
        mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key_dict.tpm_limit = None
        mock_user_api_key_dict.rpm_limit = None
        mock_user_api_key_dict.max_budget = None
        mock_user_api_key_dict.spend = 0.0
        mock_user_api_key_dict.allowed_model_region = None

        hidden_params = {
            "litellm_overhead_time_ms": 42.5,
            "_response_ms": 500.0,
            "model_id": "test-model-id",
            "api_base": "https://api.openai.com",
        }

        headers = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            call_id="test-call-id",
            model_id="test-model-id",
            cache_key="",
            api_base="https://api.openai.com",
            version="1.0.0",
            response_cost=0.001,
            model_region="",
            hidden_params=hidden_params,
        )

        assert "x-litellm-overhead-duration-ms" in headers
        assert headers["x-litellm-overhead-duration-ms"] == "42.5"

    def test_get_custom_headers_omits_overhead_when_none(self):
        """
        get_custom_headers() omits x-litellm-overhead-duration-ms
        when litellm_overhead_time_ms is not in hidden_params.
        """
        mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key_dict.tpm_limit = None
        mock_user_api_key_dict.rpm_limit = None
        mock_user_api_key_dict.max_budget = None
        mock_user_api_key_dict.spend = 0.0
        mock_user_api_key_dict.allowed_model_region = None

        hidden_params = {
            "_response_ms": 500.0,
            "model_id": "test-model-id",
        }

        headers = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            call_id="test-call-id",
            model_id="test-model-id",
            cache_key="",
            api_base="https://api.openai.com",
            version="1.0.0",
            response_cost=0.001,
            model_region="",
            hidden_params=hidden_params,
        )

        # Should be absent (None gets filtered by exclude_values)
        assert "x-litellm-overhead-duration-ms" not in headers

    def test_update_response_metadata_sets_overhead_on_stream_wrapper(self):
        """
        update_response_metadata() sets litellm_overhead_time_ms on
        a streaming response's _hidden_params when llm_api_duration_ms is available.
        """
        from litellm.litellm_core_utils.llm_response_utils.response_metadata import (
            update_response_metadata,
        )

        # Mock the logging object with llm_api_duration_ms set
        mock_logging_obj = MagicMock()
        mock_logging_obj.model_call_details = {
            "llm_api_duration_ms": 200.0,
            "litellm_params": {},
        }
        mock_logging_obj.caching_details = None
        mock_logging_obj.callback_duration_ms = None
        mock_logging_obj.litellm_call_id = "test-call-id"
        mock_logging_obj._response_cost_calculator = MagicMock(return_value=0.001)

        # Simulate a streaming result object with _hidden_params (like CustomStreamWrapper)
        stream_result = MagicMock()
        stream_result._hidden_params = {
            "model_id": "test-model-id",
            "api_base": "https://api.openai.com",
            "additional_headers": {},
        }

        start_time = datetime.datetime.now() - datetime.timedelta(milliseconds=300)
        end_time = datetime.datetime.now()

        update_response_metadata(
            result=stream_result,
            logging_obj=mock_logging_obj,
            model="gpt-4o",
            kwargs={},
            start_time=start_time,
            end_time=end_time,
        )

        assert "litellm_overhead_time_ms" in stream_result._hidden_params
        overhead = stream_result._hidden_params["litellm_overhead_time_ms"]
        assert overhead is not None
        assert isinstance(overhead, float)
        # overhead = total_response_ms (~300ms) - llm_api_duration_ms (200ms) = ~100ms
        assert overhead > 0

    @pytest.mark.asyncio
    async def test_streaming_response_includes_overhead_header(self):
        """
        StreamingResponse returned by create_response() includes
        x-litellm-overhead-duration-ms in its headers.
        """

        async def mock_generator() -> AsyncGenerator[str, None]:
            yield 'data: {"id":"chatcmpl-test","choices":[{"delta":{"content":"hi"}}]}\n\n'
            yield "data: [DONE]\n\n"

        headers = {
            "x-litellm-overhead-duration-ms": "42.5",
            "x-litellm-call-id": "test-call-id",
            "x-litellm-model-id": "test-model-id",
        }

        response = await create_response(
            generator=mock_generator(),
            media_type="text/event-stream",
            headers=headers,
        )

        assert isinstance(response, StreamingResponse)
        assert response.headers.get("x-litellm-overhead-duration-ms") == "42.5"

    def test_streaming_overhead_header_in_custom_headers_from_stream_hidden_params(
        self,
    ):
        """
        Verifies that when get_custom_headers() is called with a streaming
        response's hidden_params (containing litellm_overhead_time_ms),
        the x-litellm-overhead-duration-ms header is correctly populated.

        This tests the critical path: update_response_metadata sets the value
        → get_custom_headers reads it → StreamingResponse header is set.
        """
        mock_user_api_key_dict = MagicMock(spec=UserAPIKeyAuth)
        mock_user_api_key_dict.tpm_limit = None
        mock_user_api_key_dict.rpm_limit = None
        mock_user_api_key_dict.max_budget = None
        mock_user_api_key_dict.spend = 0.0
        mock_user_api_key_dict.allowed_model_region = None

        # This is what CustomStreamWrapper._hidden_params looks like after
        # update_response_metadata() has been called on it
        hidden_params = {
            "model_id": "openai-gpt4o-deployment",
            "api_base": "https://api.openai.com",
            "additional_headers": {},
            "litellm_overhead_time_ms": 55.3,  # set by update_response_metadata
            "_response_ms": 280.0,
            "litellm_call_id": "test-call-id",
            "response_cost": 0.002,
            "cache_key": None,
            "fastest_response_batch_completion": None,
            "callback_duration_ms": None,
        }

        custom_headers = ProxyBaseLLMRequestProcessing.get_custom_headers(
            user_api_key_dict=mock_user_api_key_dict,
            call_id="test-call-id",
            model_id=hidden_params.get("model_id"),
            cache_key=hidden_params.get("cache_key") or "",
            api_base=hidden_params.get("api_base") or "",
            version="1.0.0",
            response_cost=hidden_params.get("response_cost"),
            model_region="",
            hidden_params=hidden_params,
        )

        # The overhead header must be present and correct
        assert "x-litellm-overhead-duration-ms" in custom_headers, (
            "x-litellm-overhead-duration-ms header must be emitted during streaming. "
            "It was missing — this is the streaming overhead header regression."
        )
        assert custom_headers["x-litellm-overhead-duration-ms"] == "55.3"


class TestDDSpanTaggerTagRequest:
    """Tests for DDSpanTagger.tag_request - key/model DD span tagging."""

    def _make_user_api_key_dict(self, key_alias=None, token=None):
        from litellm.proxy._types import UserAPIKeyAuth

        d = UserAPIKeyAuth()
        d.key_alias = key_alias
        d.token = token
        return d

    def test_tags_key_alias_and_model(self):
        """key_alias and requested_model are set on the span when present."""
        user_key = self._make_user_api_key_dict(key_alias="my-prod-key", token="hashed123")

        with patch(
            "litellm.proxy.dd_span_tagger.set_active_span_tag"
        ) as mock_set_tag:
            DDSpanTagger.tag_request(
                user_api_key_dict=user_key,
                requested_model="gpt-4o",
            )

        mock_set_tag.assert_any_call("litellm.key_alias", "my-prod-key")
        mock_set_tag.assert_any_call("litellm.key_hash", "hashed123")
        mock_set_tag.assert_any_call("litellm.requested_model", "gpt-4o")

    def test_no_tags_when_key_absent(self):
        """No key tags are set when key_alias and token are None (e.g. 401 path)."""
        user_key = self._make_user_api_key_dict(key_alias=None, token=None)

        with patch(
            "litellm.proxy.dd_span_tagger.set_active_span_tag"
        ) as mock_set_tag:
            DDSpanTagger.tag_request(
                user_api_key_dict=user_key,
                requested_model=None,
            )

        mock_set_tag.assert_not_called()

    def test_only_model_tagged_when_no_key_info(self):
        """requested_model is tagged even when there's no key info."""
        user_key = self._make_user_api_key_dict(key_alias=None, token=None)

        with patch(
            "litellm.proxy.dd_span_tagger.set_active_span_tag"
        ) as mock_set_tag:
            DDSpanTagger.tag_request(
                user_api_key_dict=user_key,
                requested_model="claude-3-5-sonnet",
            )

        mock_set_tag.assert_called_once_with("litellm.requested_model", "claude-3-5-sonnet")


class TestExpectedProviderNotFoundException:
    def test_matches_openrouter_not_found_error(self):
        exc = litellm.NotFoundError(
            message=(
                'NotFoundError: OpenrouterException - {"error":{"message":'
                '"No endpoints found for owl-alpha.","code":404}}'
            ),
            model="openrouter/owl-alpha",
            llm_provider="openrouter",
        )
        assert _is_expected_provider_not_found_exception(exc) is True

    def test_matches_wrapped_openrouter_not_found_error(self):
        inner = litellm.NotFoundError(
            message='{"error":{"message":"No endpoints found for owl-alpha.","code":404}}',
            model="openrouter/owl-alpha",
            llm_provider="openrouter",
        )
        outer = RuntimeError("wrapper")
        outer.__cause__ = inner
        assert _is_expected_provider_not_found_exception(outer) is True

    def test_matches_http_404_status_code(self):
        class _Http404(Exception):
            status_code = 404

        assert _is_expected_provider_not_found_exception(_Http404()) is True

    def test_rejects_generic_runtime_error(self):
        assert (
            _is_expected_provider_not_found_exception(
                RuntimeError("unexpected upstream failure")
            )
            is False
        )

    def test_matches_no_healthy_deployments_bad_request(self):
        exc = litellm.BadRequestError(
            message=(
                "You passed in model=work. There are no healthy deployments "
                "for this model. Received Model Group=work"
            ),
            model="work",
            llm_provider="openai",
        )
        assert _is_expected_provider_not_found_exception(exc) is True


class TestExpectedProviderAuthConfigurationException:
    def test_matches_direct_anthropic_missing_key_with_anthropic_provider(self):
        exc = litellm.AuthenticationError(
            message=(
                "Missing Anthropic API Key - A direct Anthropic route requires "
                "a server-side credential: configure deployment `api_key`."
            ),
            llm_provider="anthropic",
            model="anthropic/claude-sonnet-4-6",
        )
        assert _is_expected_provider_auth_configuration_exception(exc) is True

    def test_matches_direct_anthropic_missing_key_without_llm_provider(self):
        exc = litellm.AuthenticationError(
            message=(
                "Missing Anthropic API Key - A direct Anthropic route requires "
                "a server-side credential: configure deployment `api_key`."
            ),
            llm_provider="",
            model="anthropic/claude-sonnet-4-6",
        )
        assert _is_expected_provider_auth_configuration_exception(exc) is True

    def test_matches_wrapped_anthropic_missing_key(self):
        inner = litellm.AuthenticationError(
            message=(
                "Missing Anthropic API Key - A direct Anthropic route requires "
                "a server-side credential: configure deployment `api_key`."
            ),
            llm_provider=None,
            model="anthropic/claude-sonnet-4-6",
        )
        outer = RuntimeError("wrapper")
        outer.__cause__ = inner
        assert _is_expected_provider_auth_configuration_exception(outer) is True

    def test_rejects_generic_authentication_error(self):
        exc = litellm.AuthenticationError(
            message="Invalid API key provided",
            llm_provider="openai",
            model="gpt-4",
        )
        assert _is_expected_provider_auth_configuration_exception(exc) is False

    def test_rejects_matching_message_from_non_anthropic_provider(self):
        exc = litellm.AuthenticationError(
            message=(
                "Missing Anthropic API Key - A direct Anthropic route requires "
                "a server-side credential: configure deployment `api_key`."
            ),
            llm_provider="openai",
            model="gpt-4",
        )
        assert _is_expected_provider_auth_configuration_exception(exc) is False

    def test_rejects_wrapped_matching_message_from_non_anthropic_provider(self):
        inner = litellm.AuthenticationError(
            message=(
                "Missing Anthropic API Key - A direct Anthropic route requires "
                "a server-side credential: configure deployment `api_key`."
            ),
            llm_provider="azure",
            model="gpt-4",
        )
        outer = RuntimeError("wrapper")
        outer.__cause__ = inner
        assert _is_expected_provider_auth_configuration_exception(outer) is False

    def test_rejects_non_anthropic_missing_credential_message(self):
        exc = litellm.AuthenticationError(
            message="Missing OpenAI API Key",
            llm_provider="anthropic",
            model="anthropic/claude-sonnet-4-6",
        )
        assert _is_expected_provider_auth_configuration_exception(exc) is False


class TestHasAttributeErrorInChain:
    """Tests for _has_attribute_error_in_chain helper."""

    def test_direct_attribute_error(self):
        exc = AttributeError("'str' object has no attribute 'get'")
        assert _has_attribute_error_in_chain(exc) is True

    def test_no_attribute_error(self):
        exc = ValueError("some other error")
        assert _has_attribute_error_in_chain(exc) is False

    def test_attribute_error_in_cause(self):
        inner = AttributeError("bad attribute")
        outer = RuntimeError("wrapper")
        outer.__cause__ = inner
        assert _has_attribute_error_in_chain(outer) is True

    def test_attribute_error_in_context(self):
        inner = AttributeError("bad attribute")
        outer = RuntimeError("wrapper")
        outer.__context__ = inner
        assert _has_attribute_error_in_chain(outer) is True

    def test_attribute_error_in_original_exception(self):
        inner = AttributeError("bad attribute")
        outer = RuntimeError("wrapper")
        outer.original_exception = inner  # type: ignore
        assert _has_attribute_error_in_chain(outer) is True

    def test_attribute_error_nested_two_levels(self):
        """Simulates the real failure: AttributeError -> OpenAIException -> APIConnectionError."""
        attr_err = AttributeError("'str' object has no attribute 'get'")
        mid = Exception("OpenAIException wrapper")
        mid.__context__ = attr_err
        outer = Exception("APIConnectionError wrapper")
        outer.__context__ = mid
        assert _has_attribute_error_in_chain(outer) is True

    def test_depth_limit_prevents_infinite_loop(self):
        """Ensure circular references don't cause infinite recursion."""
        exc_a = RuntimeError("a")
        exc_b = RuntimeError("b")
        exc_a.__context__ = exc_b
        exc_b.__context__ = exc_a  # circular
        assert _has_attribute_error_in_chain(exc_a) is False


class TestAawmRouteRollup:
    @staticmethod
    def _review_response(
        outcome: str,
        rationale: Optional[str] = None,
    ) -> dict:
        decision = {"outcome": outcome}
        if rationale is not None:
            decision["rationale"] = rationale
        return {
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": json.dumps(decision),
                        }
                    ],
                }
            ],
        }

    def test_route_rollup_context_extracts_real_codex_review_metadata(self):
        from litellm.proxy.aawm_route_logging import (
            build_aawm_route_rollup_context,
        )

        request = _build_aawm_route_log_request(
            url="http://127.0.0.1:4001/openai_passthrough/responses",
            headers={
                "user-agent": "codex-cli/0.147.0",
                "x-codex-parent-thread-id": "thread-parent-header",
            },
        )
        request.state.aawm_alias_request_context = {
            "session_id": "session-audit",
            "litellm_call_id": "call-review-audit",
            "agent_dispatch": {"agent_id": "agent-review-audit"},
        }

        context = build_aawm_route_rollup_context(
            request=request,
            target="https://chatgpt.com/backend-api/codex/responses",
            request_body={
                "model": "codex-auto-review",
                "litellm_metadata": {"repository": "litellm"},
                "x-codex-turn-metadata": json.dumps(
                    {
                        "project_path": "/home/zepfu/projects/litellm",
                        "session_id": "session-body",
                        "thread_id": "thread-review",
                        "parent_agent_id": "agent-parent",
                        "ignored_prompt": "must not be retained",
                    }
                ),
            },
        )

        assert context is not None
        assert context["canonical_session_identity"] == "session-body"
        assert context["litellm_call_id"] == "call-review-audit"
        assert context["origin_thread_id"] == "thread-review"
        assert context["origin_actor_id"] == "agent-review-audit"
        assert context["review_parent_thread_id"] == "thread-parent-header"
        assert context["review_parent_actor_id"] == "agent-parent"
        assert context["review_originating_litellm_call_id"] is None
        assert "ignored_prompt" not in context

    def test_route_rollup_uses_canonical_child_thread_identity(self):
        from litellm.proxy.aawm_route_logging import (
            build_aawm_route_rollup_context,
        )

        parent = "01a012a1-2a97-7622-837c-3066ec78f02f"
        child = "01a012a6-c49a-7a42-899d-de19e2af2e9e"
        request = _build_aawm_route_log_request(
            url="http://127.0.0.1:4001/openai_passthrough/responses",
            headers={"user-agent": "codex-cli/0.147.0"},
        )
        request.state.aawm_alias_request_context = {
            "session_id": child,
            "canonical_thread_id": child,
            "parent_thread_id": parent,
            "litellm_call_id": "call-child-audit",
        }

        context = build_aawm_route_rollup_context(
            request=request,
            target="https://chatgpt.com/backend-api/codex/responses",
            request_body={
                "model": "gpt-5.5",
                "litellm_metadata": {
                    "repository": "litellm",
                    "session_id": parent,
                    "canonical_session_identity": parent,
                    "thread_id": parent,
                },
            },
        )

        assert context is not None
        assert context["canonical_session_identity"] == child
        assert context["origin_thread_id"] == child
        assert context["review_parent_thread_id"] == parent

    def test_route_rollup_three_children_remain_independently_queryable(self):
        from litellm.proxy.aawm_route_logging import (
            build_aawm_route_rollup_context,
        )

        parent = "01a012a1-2a97-7622-837c-3066ec78f02f"
        children = [
            "01a012a6-c49a-7a42-899d-de19e2af2e9e",
            "01a012b0-e33f-7153-9e20-6af4560b4cec",
            "01a012b0-e58e-7372-b7d9-38bc36db15e7",
        ]
        identities = []
        for child in children:
            request = _build_aawm_route_log_request(
                url="http://127.0.0.1:4001/openai_passthrough/responses",
                headers={"user-agent": "codex-cli/0.147.0"},
            )
            request.state.aawm_alias_request_context = {
                "session_id": child,
                "canonical_thread_id": child,
                "parent_thread_id": parent,
            }
            context = build_aawm_route_rollup_context(
                request=request,
                target="https://chatgpt.com/backend-api/codex/responses",
                request_body={
                    "model": "gpt-5.5",
                    "litellm_metadata": {
                        "repository": "litellm",
                        "session_id": parent,
                    },
                },
            )
            assert context is not None
            identities.append(
                (
                    context["canonical_session_identity"],
                    context["origin_thread_id"],
                    context["review_parent_thread_id"],
                )
            )
        assert [item[0] for item in identities] == children
        assert [item[1] for item in identities] == children
        assert {item[2] for item in identities} == {parent}

    def test_route_rollup_parent_only_clients_keep_existing_identity(self):
        from litellm.proxy.aawm_route_logging import (
            build_aawm_route_rollup_context,
        )

        request = _build_aawm_route_log_request(
            url="http://127.0.0.1:4001/openai_passthrough/responses",
            headers={
                "user-agent": "codex-cli/0.147.0",
                "x-codex-parent-thread-id": "thread-parent-header",
            },
        )
        request.state.aawm_alias_request_context = {
            "session_id": "session-audit",
            "litellm_call_id": "call-review-audit",
            "agent_dispatch": {"agent_id": "agent-review-audit"},
        }

        context = build_aawm_route_rollup_context(
            request=request,
            target="https://chatgpt.com/backend-api/codex/responses",
            request_body={
                "model": "codex-auto-review",
                "litellm_metadata": {"repository": "litellm"},
                "x-codex-turn-metadata": json.dumps(
                    {
                        "project_path": "/home/zepfu/projects/litellm",
                        "session_id": "session-body",
                        "thread_id": "thread-review",
                        "parent_agent_id": "agent-parent",
                    }
                ),
            },
        )

        assert context is not None
        assert context["canonical_session_identity"] == "session-body"
        assert context["origin_thread_id"] == "thread-review"
        assert context["review_parent_thread_id"] == "thread-parent-header"

    def test_route_rollup_header_and_subline_formatting(self):
        from datetime import datetime

        from litellm.proxy.aawm_route_logging import (
            AawmRouteRollupAccumulator,
            build_aawm_route_rollup_group_header_label,
        )

        now = datetime(2026, 6, 23, 1, 6, 52)
        accumulator = AawmRouteRollupAccumulator(interval_seconds=60)
        header = build_aawm_route_rollup_group_header_label(
            repository="litellm",
            client_product_label="codex-cli/0.141.0",
        )
        lines = accumulator.record(
            group_header_label=header,
            incoming_endpoint="/openai_passthrough/responses",
            outgoing_target="chatgpt.com/backend-api/codex/responses",
            model_label="grok-4-fast(basic)",
            turns=3,
            now=now,
        )
        flushed = accumulator.flush(force=True, now=now)
        assert lines == []
        assert len(flushed) == 2
        assert (
            flushed[0]
            == "20260623 01:06:52 litellm#Codex[0.141.0] /openai_passthrough/responses"
        )
        assert flushed[1] == " - grok-4-fast(basic):none - Turns: 3"

    @pytest.mark.parametrize(
        ("provider_bound_body", "metadata", "expected"),
        [
            (
                {
                    "reasoning": {"effort": "high"},
                    "reasoning_effort": "max",
                    "output_config": {"effort": "low"},
                },
                {"reasoning_effort_native_value": "low"},
                "high",
            ),
            (
                {"model": "gpt-5.5"},
                {"reasoning_effort_native_value": "medium"},
                "medium",
            ),
            (None, {}, "none"),
            ({"reasoning_effort": "none"}, {}, "none"),
            ({"reasoning_effort": "invalid"}, {}, "invalid"),
            ({"reasoning": {"effort": "invalid"}}, {}, "invalid"),
            ({"reasoning": {"effort": "ultra"}}, {}, "ultra"),
            ({"reasoning": {"effort": "max"}}, {}, "max"),
        ],
    )
    def test_route_rollup_reasoning_effort_precedence_and_fallback(
        self,
        provider_bound_body,
        metadata,
        expected,
    ):
        from litellm.proxy.aawm_route_logging import (
            _resolve_aawm_route_rollup_reasoning_effort,
        )

        assert (
            _resolve_aawm_route_rollup_reasoning_effort(
                metadata=metadata,
                provider_bound_body=provider_bound_body,
            )
            == expected
        )

    def test_route_rollup_mixed_effort_separates_sublines(self):
        from datetime import datetime

        from litellm.proxy.aawm_route_logging import AawmRouteRollupAccumulator

        now = datetime(2026, 6, 23, 1, 7, 17)
        accumulator = AawmRouteRollupAccumulator(interval_seconds=60)
        for effort, turns in (("low", 1), ("high", 2)):
            accumulator.record(
                group_header_label="litellm#Codex[0.144.6]",
                incoming_endpoint="/openai_passthrough/responses",
                outgoing_target="chatgpt.com/backend-api/codex/responses",
                model_label="gpt-5.5",
                effort=effort,
                turns=turns,
                now=now,
            )

        assert accumulator.flush(force=True, now=now) == [
            "20260623 01:07:17 litellm#Codex[0.144.6] /openai_passthrough/responses",
            " - gpt-5.5:low - Turns: 1",
            " - gpt-5.5:high - Turns: 2",
        ]

    def test_alpha_openai_pro_and_daybreak_rollups_and_history(self, monkeypatch):
        from litellm.integrations.aawm_agent_identity import _build_session_history_record

        monkeypatch.setenv("AAWM_LITELLM_ENVIRONMENT", "litellm-alpha")
        monkeypatch.setenv("AAWM_ROUTE_ROLLUP_INTERVAL_SECONDS", "60")
        clear_aawm_route_rollups()
        try:
            for selected, cyber, level, daybreak in (
                ("xhigh", "standard", "xhigh", False),
                ("ultra", None, "pro", False),
                ("ultra", "daybreak_blue", "pro", True),
                ("ultra", "daybreak_red", "pro", True),
                ("xhigh", "daybreak_blue", "xhigh", True),
            ):
                turn = json.dumps({"reasoning_effort": selected})
                body = {"model": "gpt-6.1-sol", "reasoning": {"effort": "xhigh"}}
                headers = {"user-agent": "codex-cli/0.179.0"}
                if cyber:
                    body["access_programs"] = {"cyber": cyber}
                    body["client_metadata"] = {"x-codex-turn-metadata": turn}
                else:
                    headers["x-codex-turn-metadata"] = turn
                kwargs = {
                    "model": body["model"],
                    "custom_llm_provider": "openai",
                    "call_type": "pass_through_endpoint",
                    "litellm_call_id": f"call-{selected}-{cyber}",
                    "litellm_params": {
                        "metadata": {"session_id": "session-pro", "codex_reasoning_effort": "xhigh"}
                    },
                }
                emit_aawm_route_access_log(
                    request=_build_aawm_route_log_request(
                        url="http://localhost/openai_passthrough/responses",
                        headers=headers,
                    ),
                    target="https://chatgpt.com/backend-api/codex/responses",
                    request_body=body,
                    provider_bound_body=body,
                    kwargs=kwargs,
                    completed=True,
                )
                record = _build_session_history_record(
                    kwargs=kwargs,
                    result={"id": "resp-pro", "usage": {"input_tokens": 5, "output_tokens": 2}},
                    start_time="2026-12-22T15:00:00Z",
                    end_time="2026-12-22T15:00:01Z",
                )
                assert record is not None
                metadata = record["metadata"]
                assert metadata["codex_reasoning_level"] == level
                assert metadata["codex_daybreak_enabled"] is daybreak
                assert metadata["codex_reasoning_effort"] == "xhigh"
            assert flush_aawm_route_rollups(force=True)[1:] == [
                " - gpt-6.1-sol:xhigh - Turns: 1",
                " - gpt-6.1-sol:pro - Turns: 1",
                " - gpt-6.1-sol:pro [Daybreak] - Turns: 2",
                " - gpt-6.1-sol:xhigh [Daybreak] - Turns: 1",
            ]
        finally:
            clear_aawm_route_rollups()

    @pytest.mark.parametrize(
        ("environment", "target", "effort", "expected"),
        [
            ("litellm-alpha", "https://api.openai.com/v1/responses", "xhigh", "pro [Daybreak]"),
            ("litellm-dev", "https://chatgpt.com/backend-api/codex/responses", "xhigh", "xhigh"),
            ("litellm-alpha", "https://example.org/v1/responses", "ultra", "ultra"),
        ],
    )
    def test_pro_and_daybreak_failure_labels_follow_openai_egress_on_alpha(
        self, monkeypatch, environment, target, effort, expected
    ):
        monkeypatch.setenv("AAWM_LITELLM_ENVIRONMENT", environment)
        monkeypatch.setenv("AAWM_ROUTE_ROLLUP_INTERVAL_SECONDS", "60")
        clear_aawm_route_rollups()
        try:
            kwargs = {"litellm_params": {"metadata": {}}}
            emit_aawm_route_access_log(
                request=_build_aawm_route_log_request(
                    url="http://localhost/openai_passthrough/responses",
                    headers={
                        "user-agent": "codex-cli/0.179.0",
                        "x-codex-turn-metadata": '{"reasoning_effort":"ultra"}',
                    },
                ),
                target=target,
                request_body={"model": "gpt-6.1-sol"},
                provider_bound_body={
                    "reasoning": {"effort": effort},
                    "access_programs": {"cyber": "daybreak_blue"},
                },
                kwargs=kwargs,
            )
            aawm_route_logging.record_aawm_route_rollup_failure(kwargs, message="stream interrupted")
            lines = flush_aawm_route_rollups(force=True)
            assert any(f"gpt-6.1-sol:{expected} - Turns: 0" in line for line in lines)
        finally:
            clear_aawm_route_rollups()

    def test_route_rollup_astra_disabled_effort_renders_persistent(self):
        from datetime import datetime

        from litellm.proxy import aawm_route_logging

        now = datetime(2026, 6, 23, 1, 7, 17)
        accumulator = aawm_route_logging.AawmRouteRollupAccumulator(
            interval_seconds=60
        )
        common = {
            "group_header_label": "litellm#Codex[0.144.6]",
            "incoming_endpoint": "/openai_passthrough/responses",
            "outgoing_target": "chatgpt.com/backend-api/codex/responses",
        }
        for model_label, effort, turns in (
            ("gpt-6.3-astra(expert)", "disabled", 6),
            ("gpt-6.3-astra(expert)", "high", 2),
            ("gpt-5.6-sol", "disabled", 1),
        ):
            accumulator.record(
                **common,
                model_label=model_label,
                effort=effort,
                turns=turns,
                origin_identity=(
                    aawm_route_logging._AawmRouteRollupOriginIdentity(
                        litellm_call_id=f"call-{effort}-{turns}",
                        account_identity="0123456789ab",
                        account_display="user@example.com",
                    )
                ),
                now=now,
            )

        assert accumulator.flush(force=True, now=now) == [
            "20260623 01:07:17 litellm#Codex[0.144.6] /openai_passthrough/responses",
            " - gpt-6.3-astra(expert) (user@example.com):persistent - Turns: 6",
            " - gpt-6.3-astra(expert) (user@example.com):high - Turns: 2",
            " - gpt-5.6-sol (user@example.com):disabled - Turns: 1",
        ]

    def test_route_rollup_omits_untagged_zero_turn_sibling_keeps_tagged_409(
        self,
    ):
        from datetime import datetime

        from litellm.proxy.aawm_route_logging import AawmRouteRollupAccumulator

        now = datetime(2026, 9, 19, 23, 22, 51)
        accumulator = AawmRouteRollupAccumulator(interval_seconds=60)
        header = "litellm#Ohmypi[17.4.2]@thoth"
        endpoint = "/openai_passthrough/v1/responses"
        cursor_label = "cursor_agent/cursor-grok-4.6-high(sota-xai)"
        run_target = "agentn.global.api5.cursor.sh/agent.v1.AgentService/Run"

        accumulator.record(
            group_header_label=header,
            incoming_endpoint=endpoint,
            outgoing_target=run_target,
            model_label=cursor_label,
            effort="none",
            turns=13,
            now=now,
        )
        accumulator.record(
            group_header_label=header,
            incoming_endpoint=endpoint,
            outgoing_target=run_target,
            model_label=cursor_label,
            effort="xhigh",
            turns=0,
            now=now,
        )
        accumulator.record(
            group_header_label=header,
            incoming_endpoint=endpoint,
            outgoing_target="api.z.ai/api/coding/paas/v4/chat/completions",
            model_label="zai_coding_plan/glm-5.3-flash(work)",
            effort="max",
            turns=2,
            now=now,
        )
        accumulator.record(
            group_header_label=header,
            incoming_endpoint=endpoint,
            outgoing_target="api.z.ai/api/coding/paas/v4/chat/completions",
            model_label="zai_coding_plan/glm-5.3-flash(work)",
            effort="xhigh",
            turns=0,
            now=now,
        )
        accumulator.record(
            group_header_label=header,
            incoming_endpoint=endpoint,
            outgoing_target="no-provider-egress",
            model_label="xai/grok-4.6",
            effort="none",
            turns=0,
            status="Failed",
            message=(
                "LiteLLM Proxy: HTTP 409 session-owner mismatch requires "
                "redispatch; redispatch_required=true; "
                "attempted_provider_call=true; reason=skipped"
            ),
            now=now,
        )

        flushed = accumulator.flush(force=True, now=now)
        rendered = "\n".join(flushed)
        assert flushed[0] == (
            "20260919 23:22:51 litellm#Ohmypi[17.4.2]@thoth "
            "/openai_passthrough/v1/responses"
        )
        assert (
            f" - {cursor_label}:none - Turns: 13 -> {run_target}"
        ) in flushed
        assert (
            " - zai_coding_plan/glm-5.3-flash(work):max - Turns: 2 -> "
            "api.z.ai/api/coding/paas/v4/chat/completions"
        ) in flushed
        assert ":xhigh - Turns: 0" not in rendered
        assert not any(
            line.startswith(" - ")
            and "Turns: 0" in line
            and "[Failed]" not in line
            for line in flushed
        )
        assert (
            " - xai/grok-4.6:none - Turns: 0 "
            "[LiteLLM Proxy: HTTP 409 session-owner mismatch requires "
            "redispatch; redispatch_required=true; "
            "attempted_provider_call=true; reason=skipped] [Failed] -> "
            "no-provider-egress"
        ) in flushed

    def test_request_only_exhaustion_survives_later_untagged_inventory(self):
        from datetime import datetime

        from litellm.proxy.aawm_route_logging import (
            AawmRouteRollupAccumulator,
            _AawmRouteRollupOriginIdentity,
        )

        now = datetime(2026, 9, 19, 23, 46, 57)
        accumulator = AawmRouteRollupAccumulator(interval_seconds=60)
        header = "litellm#Ohmypi[17.4.2]@thoth"
        endpoint = "/openai_passthrough/v1/responses"
        emitted = accumulator.record(
            group_header_label=header,
            incoming_endpoint=endpoint,
            outgoing_target="candidate_selection",
            model_label="cursor_agent/cursor-grok-4.6-high(sota-xai)",
            effort="none",
            turns=0,
            request_status="Exhausted",
            origin_identity=_AawmRouteRollupOriginIdentity(
                litellm_call_id="exhausted-call"
            ),
            now=now,
        )
        emitted.extend(
            accumulator.record(
                group_header_label=header,
                incoming_endpoint=endpoint,
                outgoing_target="candidate_selection",
                model_label="cursor_agent/cursor-grok-4.6-high(sota-xai)",
                effort="none",
                turns=0,
                origin_identity=_AawmRouteRollupOriginIdentity(
                    litellm_call_id="inventory-call"
                ),
                now=now,
            )
        )
        emitted.extend(accumulator.flush(force=True, now=now))
        assert " - Request: [Exhausted]" in emitted
        assert not any("Turns: 0" in line for line in emitted)

    def test_route_rollup_completed_and_failure_paths_preserve_effort(
        self,
        monkeypatch,
    ):
        from datetime import datetime

        from litellm.proxy.aawm_route_logging import record_aawm_route_rollup_failure

        clear_aawm_route_rollups()
        monkeypatch.setenv("AAWM_ROUTE_ROLLUP_INTERVAL_SECONDS", "60")
        target = "https://chatgpt.com/backend-api/codex/responses"
        body = {"model": "gpt-5.5"}
        provider = {"reasoning": {"effort": "xhigh"}}
        now = datetime(2026, 6, 23, 1, 7, 18)

        def _request():
            return _build_aawm_route_log_request(
                url="http://127.0.0.1:4001/openai_passthrough/responses",
                headers={"user-agent": "codex-cli/0.141.0"},
            )

        try:
            completed_kwargs = {"litellm_params": {"metadata": {}}}
            emit_aawm_route_access_log(
                request=_request(),
                target=target,
                request_body=body,
                kwargs=completed_kwargs,
                provider_bound_body=provider,
                completed=True,
            )
            completed = "\n".join(flush_aawm_route_rollups(force=True, now=now))
            assert " - gpt-5.5:xhigh - Turns: 1" in completed

            clear_aawm_route_rollups()
            failed_kwargs = {"litellm_params": {"metadata": {}}}
            emit_aawm_route_access_log(
                request=_request(),
                target=target,
                request_body=body,
                kwargs=failed_kwargs,
                provider_bound_body=provider,
                completed=False,
            )
            record_aawm_route_rollup_failure(
                failed_kwargs,
                message="provider returned failure",
                status="Failed",
            )
            failed = "\n".join(flush_aawm_route_rollups(force=True, now=now))
            assert " - gpt-5.5:xhigh - Turns: 0" in failed
            assert "provider returned failure" in failed
        finally:
            clear_aawm_route_rollups()

    def test_route_rollup_groups_destinations_under_local_endpoint(self):
        from datetime import datetime

        from litellm.proxy.aawm_route_logging import AawmRouteRollupAccumulator

        now = datetime(2026, 6, 23, 2, 51, 23)
        accumulator = AawmRouteRollupAccumulator(interval_seconds=60)
        header = "aawm#Codex[0.141.0]"
        endpoint = "/openai_passthrough/responses"

        accumulator.record(
            group_header_label=header,
            incoming_endpoint=endpoint,
            outgoing_target="api.x.ai/v1/responses",
            model_label="grok-4-fast(basic)",
            turns=7,
            now=now,
        )
        accumulator.record(
            group_header_label=header,
            incoming_endpoint=endpoint,
            outgoing_target="chatgpt.com/backend-api/codex/responses",
            model_label="gpt-5.5",
            turns=4,
            now=now,
        )

        flushed = accumulator.flush(force=True, now=now)
        assert flushed == [
            "20260623 02:51:23 aawm#Codex[0.141.0] /openai_passthrough/responses",
            (
                " - grok-4-fast(basic):none - Turns: 7 -> "
                "api.x.ai/v1/responses"
            ),
            " - gpt-5.5:none - Turns: 4",
        ]

    def test_route_rollup_suppresses_common_destination_on_all_same_bucket(self):
        from datetime import datetime

        from litellm.proxy.aawm_route_logging import AawmRouteRollupAccumulator

        now = datetime(2026, 6, 23, 22, 1, 9)
        accumulator = AawmRouteRollupAccumulator(interval_seconds=60)
        header = "litellm@Codex[0.142.0]"
        endpoint = "/openai_passthrough/responses"
        target = "chatgpt.com/backend-api/codex/responses"

        accumulator.record(
            group_header_label=header,
            incoming_endpoint=endpoint,
            outgoing_target=target,
            model_label="gpt-5.5",
            turns=4,
            now=now,
        )
        accumulator.record(
            group_header_label=header,
            incoming_endpoint=endpoint,
            outgoing_target=target,
            model_label="codex-auto-review",
            turns=1,
            now=now,
        )

        flushed = accumulator.flush(force=True, now=now)
        assert flushed == [
            "20260623 22:01:09 litellm@Codex[0.142.0] /openai_passthrough/responses",
            " - gpt-5.5:none - Turns: 4",
            " - codex-auto-review:none - Turns: 1",
        ]

    def test_route_rollup_retains_only_divergent_destination_in_mixed_bucket(self):
        from datetime import datetime

        from litellm.proxy.aawm_route_logging import AawmRouteRollupAccumulator

        now = datetime(2026, 6, 23, 22, 5, 55)
        accumulator = AawmRouteRollupAccumulator(interval_seconds=60)
        header = "aegis@Claude[2.1.186]"
        endpoint = "/anthropic/v1/messages?beta=true"
        anthropic = "api.anthropic.com/v1/messages"
        grok = "cli-chat-proxy.grok.com/v1/responses"

        accumulator.record(
            group_header_label=header,
            incoming_endpoint=endpoint,
            outgoing_target=anthropic,
            model_label="claude-haiku-4-5-20251001",
            turns=3,
            now=now,
        )
        accumulator.record(
            group_header_label=header,
            incoming_endpoint=endpoint,
            outgoing_target=grok,
            model_label="grok-composer-2.5-fast(work)",
            turns=1,
            now=now,
        )
        accumulator.record(
            group_header_label=header,
            incoming_endpoint=endpoint,
            outgoing_target=anthropic,
            model_label="claude-opus-4-8",
            turns=4,
            now=now,
        )

        flushed = accumulator.flush(force=True, now=now)
        assert flushed == [
            "20260623 22:05:55 aegis@Claude[2.1.186] /anthropic/v1/messages?beta=true",
            " - claude-haiku-4-5-20251001:none - Turns: 3",
            (
                " - grok-composer-2.5-fast(work):none - Turns: 1 -> "
                "cli-chat-proxy.grok.com/v1/responses"
            ),
            " - claude-opus-4-8:none - Turns: 4",
        ]

    def test_route_rollup_status_latest_material_state_wins(self):
        from datetime import datetime

        from litellm.proxy.aawm_route_logging import AawmRouteRollupAccumulator

        now = datetime(2026, 6, 23, 1, 7, 0)
        accumulator = AawmRouteRollupAccumulator(interval_seconds=60)
        header = "litellm@Codex[0.141.0]"
        endpoint = "/openai_passthrough/responses"
        target = "chatgpt.com/backend-api/codex/responses"
        model = "gpt-5.5(basic)"

        accumulator.record(
            group_header_label=header,
            incoming_endpoint=endpoint,
            outgoing_target=target,
            model_label=model,
            turns=1,
            status="Cooling Down",
            now=now,
        )
        accumulator.record(
            group_header_label=header,
            incoming_endpoint=endpoint,
            outgoing_target=target,
            model_label=model,
            turns=2,
            status="Exhausted",
            now=now,
        )
        flushed = accumulator.flush(force=True, now=now)
        assert " - gpt-5.5(basic):none - Turns: 3 [Exhausted]" in flushed

    def test_route_rollup_call_id_narrows_session_parent_match_and_deduplicates_rationales(
        self,
        monkeypatch,
    ):
        clear_aawm_route_rollups()
        monkeypatch.setenv("AAWM_ROUTE_ROLLUP_INTERVAL_SECONDS", "60")
        target = "https://chatgpt.com/backend-api/codex/responses"

        def record_turn(
            *,
            model: str,
            call_id: str,
            metadata: Optional[dict] = None,
            client_metadata: Optional[dict] = None,
            audit_context: Optional[dict] = None,
            response_body: Optional[dict] = None,
        ) -> None:
            kwargs = {
                "litellm_call_id": call_id,
                "litellm_params": {"metadata": {}},
            }
            request_body = {
                "model": model,
                "litellm_metadata": {
                    "repository": "litellm",
                    **(metadata or {}),
                },
            }
            if client_metadata is not None:
                request_body["client_metadata"] = client_metadata
            request = _build_aawm_route_log_request(
                url="http://127.0.0.1:4001/openai_passthrough/responses",
                headers={"user-agent": "codex-cli/0.141.0"},
            )
            if audit_context is not None:
                request.state.aawm_alias_request_context = audit_context
            emit_aawm_route_access_log(
                request=request,
                target=target,
                request_body=request_body,
                kwargs=kwargs,
            )
            record_aawm_route_rollup_turn(
                kwargs,
                response_body=response_body,
            )

        try:
            parent_metadata = {
                "canonical_session_identity": "session-parent",
            }
            parent_client_metadata = {
                "thread_id": "thread-parent",
            }
            record_turn(
                model="gpt-5.5",
                call_id="call-origin",
                metadata=parent_metadata,
                client_metadata=parent_client_metadata,
                audit_context={
                    "agent_dispatch": {"agent_id": "agent-parent"},
                    "session_id": "session-parent",
                    "litellm_call_id": "call-origin",
                },
            )
            record_turn(
                model="grok-4.5",
                call_id="call-other",
                metadata=parent_metadata,
                client_metadata=parent_client_metadata,
                audit_context={
                    "agent_dispatch": {"agent_id": "agent-parent"},
                    "session_id": "session-parent",
                    "litellm_call_id": "call-other",
                },
            )
            for index, response_body in enumerate(
                (
                    self._review_response("allow", "Checks passed"),
                    self._review_response("allow", " checks   PASSED "),
                    self._review_response("deny"),
                    self._review_response("deny", "Unsafe mutation"),
                )
            ):
                record_turn(
                    model="codex-auto-review",
                    call_id=f"call-review-{index}",
                    metadata={
                        "canonical_session_identity": "session-parent",
                    },
                    client_metadata={
                        "thread_id": f"thread-review-{index}",
                        "agent_id": f"agent-review-{index}",
                        "parent_thread_id": "thread-parent",
                        "parent_agent_id": "agent-parent",
                        "originating_litellm_call_id": "call-origin",
                    },
                    response_body=response_body,
                )

            rendered = "\n".join(flush_aawm_route_rollups(force=True))
        finally:
            clear_aawm_route_rollups()

        assert " - gpt-5.5:none - Turns: 1" in rendered
        assert "   - Approved: 2" in rendered
        assert rendered.count("     - Checks passed") == 1
        assert "   - Denied: 2" in rendered
        assert "     - Unsafe mutation" in rendered
        assert " - grok-4.5:none - Turns: 1" in rendered
        assert "codex-auto-review:none" not in rendered

    def test_route_rollup_correlates_unique_session_parent_thread(
        self,
        monkeypatch,
    ):
        clear_aawm_route_rollups()
        monkeypatch.setenv("AAWM_ROUTE_ROLLUP_INTERVAL_SECONDS", "60")
        target = "https://chatgpt.com/backend-api/codex/responses"

        def record_turn(
            model: str,
            call_id: str,
            turn_metadata: dict,
            headers: Optional[dict] = None,
            response_body: Optional[dict] = None,
        ) -> None:
            kwargs = {
                "litellm_call_id": call_id,
                "litellm_params": {"metadata": {}},
            }
            request_body = {
                "model": model,
                "litellm_metadata": {"repository": "litellm"},
            }
            emit_aawm_route_access_log(
                request=_build_aawm_route_log_request(
                    url="http://127.0.0.1:4001/openai_passthrough/responses",
                    headers={
                        "user-agent": "codex-cli/0.141.0",
                        "x-codex-turn-metadata": json.dumps(turn_metadata),
                        **(headers or {}),
                    },
                ),
                target=target,
                request_body=request_body,
                kwargs=kwargs,
            )
            record_aawm_route_rollup_turn(
                kwargs,
                response_body=response_body,
            )

        try:
            record_turn(
                "gpt-5.5",
                "call-parent-a",
                {
                    "project_path": "/home/zepfu/projects/litellm",
                    "session_id": "session-parent",
                    "thread_id": "thread-a",
                },
            )
            record_turn(
                "grok-4.5",
                "call-parent-b",
                {
                    "project_path": "/home/zepfu/projects/litellm",
                    "session_id": "session-parent",
                    "thread_id": "thread-b",
                },
            )
            record_turn(
                "codex-auto-review",
                "call-review-parent",
                {
                    "project_path": "/home/zepfu/projects/litellm",
                    "session_id": "session-parent",
                    "thread_id": "thread-review",
                },
                headers={"x-codex-parent-thread-id": "thread-a"},
                response_body=self._review_response("allow", "Matched parent"),
            )
            rendered = "\n".join(flush_aawm_route_rollups(force=True))
        finally:
            clear_aawm_route_rollups()

        assert (
            " - gpt-5.5:none - Turns: 1\n"
            "   - Approved: 1\n"
            "     - Matched parent"
        ) in rendered
        assert " - grok-4.5:none - Turns: 1" in rendered
        assert "codex-auto-review:none" not in rendered

    @pytest.mark.parametrize(
        "review_turn_metadata",
        (
            '{"session_id":"session-parent"',
            "x" * 4097,
        ),
    )
    def test_route_rollup_keeps_invalid_codex_turn_metadata_review_standalone(
        self,
        monkeypatch,
        review_turn_metadata,
    ):
        clear_aawm_route_rollups()
        monkeypatch.setenv("AAWM_ROUTE_ROLLUP_INTERVAL_SECONDS", "60")
        target = "https://chatgpt.com/backend-api/codex/responses"

        def record_turn(
            *,
            model: str,
            call_id: str,
            turn_metadata: str,
            headers: Optional[dict] = None,
            response_body: Optional[dict] = None,
        ) -> None:
            kwargs = {
                "litellm_call_id": call_id,
                "litellm_params": {"metadata": {}},
            }
            emit_aawm_route_access_log(
                request=_build_aawm_route_log_request(
                    url="http://127.0.0.1:4001/openai_passthrough/responses",
                    headers={
                        "user-agent": "codex-cli/0.141.0",
                        "x-codex-turn-metadata": turn_metadata,
                        **(headers or {}),
                    },
                ),
                target=target,
                request_body={
                    "model": model,
                    "litellm_metadata": {"repository": "litellm"},
                },
                kwargs=kwargs,
            )
            record_aawm_route_rollup_turn(kwargs, response_body=response_body)

        try:
            record_turn(
                model="gpt-5.5",
                call_id="call-parent",
                turn_metadata=json.dumps(
                    {
                        "session_id": "session-parent",
                        "thread_id": "thread-parent",
                    }
                ),
            )
            record_turn(
                model="codex-auto-review",
                call_id="call-review",
                turn_metadata=review_turn_metadata,
                headers={"x-codex-parent-thread-id": "thread-parent"},
                response_body=self._review_response("allow"),
            )
            rendered = "\n".join(flush_aawm_route_rollups(force=True))
        finally:
            clear_aawm_route_rollups()

        assert " - gpt-5.5:none - Turns: 1" in rendered
        assert " - codex-auto-review:none - Turns: 1" in rendered
        assert "   - Approved:" not in rendered

    def test_route_rollup_attaches_codex_review_decision_event_to_private_kwargs(
        self,
        monkeypatch,
    ):
        clear_aawm_route_rollups()
        monkeypatch.setenv("AAWM_ROUTE_ROLLUP_INTERVAL_SECONDS", "60")
        target = "https://chatgpt.com/backend-api/codex/responses"

        kwargs = {
            "litellm_call_id": "call-review-1",
            "litellm_params": {"metadata": {}},
        }
        request = _build_aawm_route_log_request(
            url="http://127.0.0.1:4001/openai_passthrough/responses",
            headers={
                "user-agent": "codex-cli/0.141.0",
                "x-codex-parent-thread-id": "thread-parent",
            },
        )
        request.state.aawm_alias_request_context = {
            "session_id": "session-parent",
            "litellm_call_id": "call-review-1",
            "agent_dispatch": {"agent_id": "agent-parent"},
        }
        emit_aawm_route_access_log(
            request=request,
            target=target,
            request_body={
                "model": "codex-auto-review",
                "litellm_metadata": {"repository": "litellm"},
                "client_metadata": {"parent_agent_id": "agent-parent"},
            },
            kwargs=kwargs,
        )
        record_aawm_route_rollup_turn(
            kwargs,
            response_body=self._review_response("allow", "Looks safe"),
        )
        try:
            metadata = kwargs["litellm_params"]["metadata"]
            events = kwargs.get(_AAWM_PARSED_CODEX_REVIEW_DECISIONS_KWARGS_KEY)
            assert isinstance(events, list) and len(events) == 1
            assert "codex_review_decisions" not in metadata
            event = events[0]
            assert event["outcome"] == "allow"
            assert event["rationale"] == "Looks safe"
            assert event["reviewer_litellm_call_id"] == "call-review-1"
            # Explicit stable attempt identity; never keyed on rationale.
            assert event["review_attempt_key"] == "call-review-1:codex-review:1"
            assert event["review_attempt_number"] == 1
            assert event["session_id"] == "session-parent"
            assert event["parent_thread_id"] == "thread-parent"
            assert event["parent_agent_id"] == "agent-parent"
            # Governed tool/action IDs are never invented by the producer.
            assert "governed_tool_call_id" not in event
            assert "governed_tool_activity_key" not in event
        finally:
            clear_aawm_route_rollups()

    def test_route_rollup_attaches_codex_review_decision_when_disabled(
        self,
        monkeypatch,
    ):
        clear_aawm_route_rollups()
        monkeypatch.setenv("AAWM_ROUTE_ROLLUP_INTERVAL_SECONDS", "0")
        target = "https://chatgpt.com/backend-api/codex/responses"

        kwargs = {
            "litellm_call_id": "call-review-disabled",
            "litellm_params": {"metadata": {}},
        }
        request = _build_aawm_route_log_request(
            url="http://127.0.0.1:4001/openai_passthrough/responses",
            headers={
                "user-agent": "codex-cli/0.141.0",
                "x-codex-parent-thread-id": "thread-parent-disabled",
            },
        )
        request.state.aawm_alias_request_context = {
            "session_id": "session-parent-disabled",
            "litellm_call_id": "call-review-disabled",
            "agent_dispatch": {"agent_id": "agent-parent-disabled"},
        }
        emit_aawm_route_access_log(
            request=request,
            target=target,
            request_body={
                "model": "codex-auto-review",
                "litellm_metadata": {"repository": "litellm"},
                "client_metadata": {"parent_agent_id": "agent-parent-disabled"},
            },
            kwargs=kwargs,
        )
        try:
            record_aawm_route_rollup_turn(
                kwargs,
                response_body=self._review_response("allow", "Rollup disabled"),
            )
            metadata = kwargs["litellm_params"]["metadata"]
            events = kwargs.get(_AAWM_PARSED_CODEX_REVIEW_DECISIONS_KWARGS_KEY)
            assert isinstance(events, list) and len(events) == 1
            assert "codex_review_decisions" not in metadata
            assert events[0]["outcome"] == "allow"
            assert events[0]["session_id"] == "session-parent-disabled"
            assert events[0]["parent_thread_id"] == "thread-parent-disabled"
            assert metadata["aawm_route_rollup_turn_recorded"] is True
            assert flush_aawm_route_rollups(force=True) == []
        finally:
            clear_aawm_route_rollups()

    def test_route_rollup_review_decision_attachment_is_idempotent(
        self,
        monkeypatch,
    ):
        clear_aawm_route_rollups()
        monkeypatch.setenv("AAWM_ROUTE_ROLLUP_INTERVAL_SECONDS", "60")
        target = "https://chatgpt.com/backend-api/codex/responses"

        kwargs = {
            "litellm_call_id": "call-review-dup",
            "litellm_params": {"metadata": {}},
        }
        request = _build_aawm_route_log_request(
            url="http://127.0.0.1:4001/openai_passthrough/responses",
            headers={"user-agent": "codex-cli/0.141.0"},
        )
        request.state.aawm_alias_request_context = {
            "session_id": "session-parent",
            "litellm_call_id": "call-review-dup",
        }
        emit_aawm_route_access_log(
            request=request,
            target=target,
            request_body={
                "model": "codex-auto-review",
                "litellm_metadata": {"repository": "litellm"},
            },
            kwargs=kwargs,
        )
        response_body = self._review_response("deny", "Unsafe")
        record_aawm_route_rollup_turn(kwargs, response_body=response_body)
        record_aawm_route_rollup_turn(kwargs, response_body=response_body)
        try:
            events = kwargs[_AAWM_PARSED_CODEX_REVIEW_DECISIONS_KWARGS_KEY]
            assert len(events) == 1
        finally:
            clear_aawm_route_rollups()

    def test_route_rollup_skips_decision_attachment_for_invalid_review(
        self,
        monkeypatch,
    ):
        clear_aawm_route_rollups()
        monkeypatch.setenv("AAWM_ROUTE_ROLLUP_INTERVAL_SECONDS", "60")
        target = "https://chatgpt.com/backend-api/codex/responses"

        kwargs = {
            "litellm_call_id": "call-review-invalid",
            "litellm_params": {"metadata": {}},
        }
        emit_aawm_route_access_log(
            request=_build_aawm_route_log_request(
                url="http://127.0.0.1:4001/openai_passthrough/responses",
                headers={"user-agent": "codex-cli/0.141.0"},
            ),
            target=target,
            request_body={
                "model": "codex-auto-review",
                "litellm_metadata": {"repository": "litellm"},
            },
            kwargs=kwargs,
        )
        # Non-completed / unparseable response: never attach an event.
        record_aawm_route_rollup_turn(
            kwargs,
            response_body={"status": "in_progress", "output": []},
        )
        try:
            assert _AAWM_PARSED_CODEX_REVIEW_DECISIONS_KWARGS_KEY not in kwargs
        finally:
            clear_aawm_route_rollups()

    def test_route_rollup_keeps_unattributed_reviews_standalone(
        self,
        monkeypatch,
    ):
        clear_aawm_route_rollups()
        monkeypatch.setenv("AAWM_ROUTE_ROLLUP_INTERVAL_SECONDS", "60")
        target = "https://chatgpt.com/backend-api/codex/responses"

        def record_turn(
            model: str,
            call_id: str,
            metadata: Optional[dict] = None,
            headers: Optional[dict] = None,
            client_metadata: Optional[dict] = None,
            response_body: Optional[dict] = None,
        ) -> None:
            kwargs = {
                "litellm_call_id": call_id,
                "litellm_params": {"metadata": {}},
            }
            request_body = {
                "model": model,
                "litellm_metadata": {
                    "repository": "litellm",
                    **(metadata or {}),
                },
            }
            if client_metadata is not None:
                request_body["client_metadata"] = client_metadata
            emit_aawm_route_access_log(
                request=_build_aawm_route_log_request(
                    url="http://127.0.0.1:4001/openai_passthrough/responses",
                    headers={
                        "user-agent": "codex-cli/0.141.0",
                        **(headers or {}),
                    },
                ),
                target=target,
                request_body=request_body,
                kwargs=kwargs,
            )
            record_aawm_route_rollup_turn(
                kwargs,
                response_body=response_body,
            )

        try:
            for model, call_id in (
                ("gpt-5.5", "call-parent-a"),
                ("grok-4.5", "call-parent-b"),
            ):
                record_turn(
                    model,
                    call_id,
                    {
                        "canonical_session_identity": "session-ambiguous",
                    },
                    client_metadata={"thread_id": "thread-shared"},
                )
            record_turn(
                "codex-auto-review",
                "call-review-missing",
                response_body=self._review_response("allow"),
            )
            record_turn(
                "codex-auto-review",
                "call-review-call-id-only",
                client_metadata={
                    "originating_litellm_call_id": "call-parent-a",
                },
                response_body=self._review_response("allow"),
            )
            record_turn(
                "codex-auto-review",
                "call-review-malformed",
                {"canonical_session_identity": "session-ambiguous"},
                headers={"x-codex-parent-thread-id": "thread-shared"},
                response_body={
                    "status": "completed",
                    "output": [
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": '{"outcome":"allow"',
                                }
                            ],
                        }
                    ],
                },
            )
            record_turn(
                "codex-auto-review",
                "call-review-ambiguous",
                {
                    "canonical_session_identity": "session-ambiguous",
                },
                client_metadata={
                    "parent_thread_id": "thread-shared",
                    "thread_id": "thread-review-ambiguous",
                },
                response_body=self._review_response("deny", "Ambiguous parent"),
            )
            rendered = "\n".join(flush_aawm_route_rollups(force=True))
        finally:
            clear_aawm_route_rollups()

        assert " - gpt-5.5:none - Turns: 1" in rendered
        assert " - grok-4.5:none - Turns: 1" in rendered
        assert " - codex-auto-review:none - Turns: 4" in rendered
        assert "   - Approved:" not in rendered
        assert "   - Denied:" not in rendered

    def test_route_rollup_keeps_review_standalone_after_parent_early_flush(
        self,
        monkeypatch,
    ):
        clear_aawm_route_rollups()
        monkeypatch.setenv("AAWM_ROUTE_ROLLUP_INTERVAL_SECONDS", "60")
        target = "https://chatgpt.com/backend-api/codex/responses"

        def record_turn(
            *,
            model: str,
            call_id: str,
            headers: Optional[dict] = None,
            client_metadata: Optional[dict] = None,
            response_body: Optional[dict] = None,
        ) -> None:
            kwargs = {
                "litellm_call_id": call_id,
                "litellm_params": {"metadata": {}},
            }
            request_body = {
                "model": model,
                "litellm_metadata": {
                    "repository": "litellm",
                    "canonical_session_identity": "session-flushed",
                },
            }
            if client_metadata is not None:
                request_body["client_metadata"] = client_metadata
            emit_aawm_route_access_log(
                request=_build_aawm_route_log_request(
                    url="http://127.0.0.1:4001/openai_passthrough/responses",
                    headers={
                        "user-agent": "codex-cli/0.141.0",
                        **(headers or {}),
                    },
                ),
                target=target,
                request_body=request_body,
                kwargs=kwargs,
            )
            record_aawm_route_rollup_turn(
                kwargs,
                response_body=response_body,
            )

        try:
            record_turn(
                model="gpt-5.5",
                call_id="call-parent-flushed",
                client_metadata={"thread_id": "thread-parent-flushed"},
            )
            early = "\n".join(
                flush_aawm_route_rollups(force=True, early=True)
            )
            record_turn(
                model="codex-auto-review",
                call_id="call-review-after-flush",
                headers={
                    "x-codex-parent-thread-id": "thread-parent-flushed",
                },
                client_metadata={"thread_id": "thread-review-after-flush"},
                response_body=self._review_response(
                    "deny",
                    "Parent bucket gone",
                ),
            )
            rendered = "\n".join(flush_aawm_route_rollups(force=True))
        finally:
            clear_aawm_route_rollups()

        assert "[EARLY]" in early
        assert " - gpt-5.5:none - Turns: 1" in early
        assert " - codex-auto-review:none - Turns: 1" in rendered
        assert "   - Denied:" not in rendered

    def test_route_rollup_retains_sanitized_source_error(self):
        from datetime import datetime

        from litellm.proxy.aawm_route_logging import AawmRouteRollupAccumulator

        now = datetime(2026, 7, 20, 14, 5, 17)
        accumulator = AawmRouteRollupAccumulator(interval_seconds=60)
        accumulator.record(
            group_header_label="litellm#Codex[0.144.6]",
            incoming_endpoint="/openai_passthrough/responses",
            outgoing_target="codex_xai_oauth_responses_adapter",
            model_label="oa_xai/grok-4.5(sota-xai)",
            turns=0,
            status="Cooling Down",
            message="Grok Build usage balance exhausted",
            now=now,
        )

        flushed = accumulator.flush(force=True, now=now)

        assert flushed == [
            "20260720 14:05:17 litellm#Codex[0.144.6] /openai_passthrough/responses",
            (
                " - oa_xai/grok-4.5(sota-xai):none - Turns: 0 "
                "[Grok Build usage balance exhausted] [Cooling Down] -> "
                "codex_xai_oauth_responses_adapter"
            ),
        ]
        assert "\x1b" not in "\n".join(flushed)

    def test_route_rollup_console_emission_colors_entire_failed_and_cooldown_rows(
        self,
        monkeypatch,
    ):
        mock_logger = MagicMock()
        monkeypatch.setattr(aawm_route_logging, "json_logs", False)

        with patch.object(
            aawm_route_logging.logging,
            "getLogger",
            return_value=mock_logger,
        ):
            aawm_route_logging._emit_aawm_route_rollup_lines(
                [
                    (
                        "20260720 14:05:17 litellm#Codex[0.144.6] "
                        "/openai_passthrough/responses"
                    ),
                    (
                        " - oa_xai/grok-4.5(sota-xai):none - Turns: 0 "
                        "[Grok Build usage balance exhausted] [Cooling Down]"
                    ),
                    (
                        " - grok-4.5(sota-xai):none - Turns: 0 "
                        "[The requested model 'grok-4.5' does not exist.] [Failed]"
                    ),
                    (
                        " - nous/meituan/longcat-2.0:free(basic):low - Turns: 0 "
                        "[Nous auto-agent candidate is incompatible with the "
                        "requested Codex contract for the selected model.] "
                        "[Ineligible]"
                    ),
                    "   - Denied: 2",
                    "     - Unsafe mutation",
                ]
            )

        rendered = mock_logger.info.call_args.args[1]
        assert rendered.startswith(
            "20260720 14:05:17 litellm#Codex[0.144.6] "
            "/openai_passthrough/responses\n"
        )
        assert (
            "\x1b[94m - oa_xai/grok-4.5(sota-xai):none - Turns: 0 "
            "[Grok Build usage balance exhausted] [Cooling Down]\x1b[0m"
        ) in rendered
        assert (
            "\x1b[91m - grok-4.5(sota-xai):none - Turns: 0 "
            "[The requested model 'grok-4.5' does not exist.] [Failed]\x1b[0m"
        ) in rendered
        assert (
            "\x1b[91m - nous/meituan/longcat-2.0:free(basic):low - Turns: 0 "
            "[Nous auto-agent candidate is incompatible with the "
            "requested Codex contract for the selected model.] "
            "[Ineligible]\x1b[0m"
        ) in rendered
        assert "\x1b[93m   - Denied: 2\x1b[0m" in rendered
        assert "\x1b[93m     - Unsafe mutation\x1b[0m" in rendered

    def test_route_rollup_json_emission_remains_ansi_free(self, monkeypatch):
        mock_logger = MagicMock()
        monkeypatch.setattr(aawm_route_logging, "json_logs", True)

        with patch.object(
            aawm_route_logging.logging,
            "getLogger",
            return_value=mock_logger,
        ):
            aawm_route_logging._emit_aawm_route_rollup_lines(
                [
                    (
                        "20260720 14:05:17 litellm#Codex[0.144.6] "
                        "/openai_passthrough/responses"
                    ),
                    (
                        " - grok-4.5(sota-xai):none - Turns: 0 "
                        "[The requested model 'grok-4.5' does not exist.] [Failed]"
                    ),
                    "   - Denied: 1",
                    "     - Unsafe mutation",
                ]
            )

        rendered = mock_logger.info.call_args.args[1]
        assert "[Failed]" in rendered
        assert "   - Denied: 1" in rendered
        assert "\x1b" not in rendered

    def test_route_rollup_status_event_keeps_immediate_error_shape(self, caplog):
        from datetime import datetime

        route_logger = logging.getLogger("LiteLLM AAWM Route")
        route_logger.addHandler(caplog.handler)
        try:
            with caplog.at_level(logging.WARNING, logger=route_logger.name):
                aawm_route_logging.emit_aawm_route_status_event(
                    alias_model="basic",
                    model_label="gpt-5.5",
                    status="Cooling Down",
                    message="provider capacity",
                    now=datetime(2026, 6, 23, 22, 7, 5),
                )
        finally:
            route_logger.removeHandler(caplog.handler)

        rendered = "\n".join(record.getMessage() for record in caplog.records)
        assert (
            "20260623 22:07:05 - basic: gpt-5.5 Status: Cooling Down "
            "- Message: provider capacity"
        ) in rendered
        assert "Turns:" not in rendered
        assert "->" not in rendered

    def test_route_rollup_interval_zero_disables_accumulation(self, monkeypatch):
        from litellm.proxy.aawm_route_logging import (
            AawmRouteRollupAccumulator,
            aawm_route_rollups_enabled,
            get_aawm_route_rollup_interval_seconds,
        )

        monkeypatch.setenv("AAWM_ROUTE_ROLLUP_INTERVAL_SECONDS", "0")
        assert get_aawm_route_rollup_interval_seconds() == 0
        assert aawm_route_rollups_enabled() is False

        accumulator = AawmRouteRollupAccumulator(interval_seconds=0)
        assert accumulator.record(
            group_header_label="litellm@Codex[0.141.0]",
            incoming_endpoint="/openai_passthrough/responses",
            outgoing_target="chatgpt.com/backend-api/codex/responses",
            model_label="gpt-5.5",
            turns=1,
        ) == []

    def test_route_rollup_early_flush_prefixes_header(self):
        from datetime import datetime

        from litellm.proxy.aawm_route_logging import AawmRouteRollupAccumulator

        now = datetime(2026, 6, 23, 1, 8, 12)
        accumulator = AawmRouteRollupAccumulator(
            interval_seconds=60,
            max_sublines=2,
        )
        header = "litellm@Codex[0.141.0]"
        endpoint = "/openai_passthrough/responses"
        target = "chatgpt.com/backend-api/codex/responses"

        accumulator.record(
            group_header_label=header,
            incoming_endpoint=endpoint,
            outgoing_target=target,
            model_label="grok-4-fast(basic)",
            turns=1,
            now=now,
        )
        accumulator.record(
            group_header_label=header,
            incoming_endpoint=endpoint,
            outgoing_target=target,
            model_label="gpt-5.5(basic)",
            turns=1,
            now=now,
        )
        early_lines = accumulator.record(
            group_header_label=header,
            incoming_endpoint=endpoint,
            outgoing_target=target,
            model_label="deepseek-v4-flash(basic)",
            turns=1,
            now=now,
        )
        assert any(line.startswith("20260623 01:08:12 [EARLY]") for line in early_lines)
        assert "\x1b" not in "\n".join(early_lines)

    def test_route_rollup_output_has_no_ansi_by_default(self):
        from datetime import datetime

        from litellm.proxy.aawm_route_logging import AawmRouteRollupAccumulator

        now = datetime(2026, 6, 23, 1, 6, 43)
        accumulator = AawmRouteRollupAccumulator(interval_seconds=60)
        accumulator.record(
            group_header_label="litellm@Codex[0.141.0]",
            incoming_endpoint="/openai_passthrough/responses",
            outgoing_target="chatgpt.com/backend-api/codex/responses",
            model_label="grok-4-fast(basic)",
            turns=0,
            status="Degraded",
            now=now,
        )
        flushed = accumulator.flush(force=True, now=now)
        rendered = "\n".join(flushed)
        assert "[Degraded]" in rendered
        assert "\x1b" not in rendered

    def test_clear_and_flush_aawm_route_rollups_helpers(self):
        from datetime import datetime

        from litellm.proxy.aawm_route_logging import (
            clear_aawm_route_rollups,
            flush_aawm_route_rollups,
            get_aawm_route_rollup_accumulator,
        )

        now = datetime(2026, 6, 23, 2, 0, 0)
        accumulator = get_aawm_route_rollup_accumulator()
        clear_aawm_route_rollups()
        accumulator.record(
            group_header_label="aegis@Claude[2.1.178]",
            incoming_endpoint="/anthropic/v1/messages?beta=true",
            outgoing_target="api.anthropic.com/v1/messages",
            model_label="orchestrator.claude-opus-4-8",
            turns=2,
            now=now,
        )
        flushed = flush_aawm_route_rollups(force=True, now=now)
        assert any("aegis@Claude[2.1.178]" in line for line in flushed)
        clear_aawm_route_rollups()
        assert flush_aawm_route_rollups(force=True, now=now) == []

    def test_route_rollup_flush_due_without_subsequent_record(self):
        from datetime import datetime

        from litellm.proxy.aawm_route_logging import AawmRouteRollupAccumulator

        now = datetime(2026, 6, 23, 2, 30, 0)
        accumulator = AawmRouteRollupAccumulator(interval_seconds=60)
        accumulator.record(
            group_header_label="litellm@Codex[0.141.0]",
            incoming_endpoint="/openai_passthrough/responses",
            outgoing_target="chatgpt.com/backend-api/codex/responses",
            model_label="gpt-5.5",
            turns=2,
            now=now,
        )
        accumulator._last_flush_monotonic = 0.0
        flushed = accumulator.flush_due(now=now, monotonic_now=61.0)
        assert len(flushed) == 2
        assert "Turns: 2" in flushed[1]
        assert accumulator.flush(force=True, now=now) == []

    def test_route_rollup_interval_tick_flushes_idle_bucket(self, monkeypatch):
        from datetime import datetime

        from litellm.proxy.aawm_route_logging import (
            _set_aawm_route_rollup_monotonic_now_for_tests,
            _stop_aawm_route_rollup_flush_worker,
            _tick_aawm_route_rollup_interval_flush,
            clear_aawm_route_rollups,
            get_aawm_route_rollup_accumulator,
        )

        monkeypatch.setenv("AAWM_ROUTE_ROLLUP_INTERVAL_SECONDS", "60")
        clear_aawm_route_rollups()
        now = datetime(2026, 6, 23, 2, 31, 0)

        def fake_monotonic() -> float:
            return 61.0

        _set_aawm_route_rollup_monotonic_now_for_tests(fake_monotonic)
        try:
            accumulator = get_aawm_route_rollup_accumulator()
            accumulator.record(
                group_header_label="litellm@Codex[0.141.0]",
                incoming_endpoint="/openai_passthrough/responses",
                outgoing_target="chatgpt.com/backend-api/codex/responses",
                model_label="gpt-5.5",
                turns=1,
                now=now,
            )
            accumulator._last_flush_monotonic = 0.0
            _tick_aawm_route_rollup_interval_flush()
            assert flush_aawm_route_rollups(force=True, now=now) == []
        finally:
            _set_aawm_route_rollup_monotonic_now_for_tests(None)
            _stop_aawm_route_rollup_flush_worker()
            clear_aawm_route_rollups()

    def test_route_rollup_interval_zero_skips_background_flush_worker(
        self,
        monkeypatch,
    ):
        from litellm.proxy.aawm_route_logging import (
            _stop_aawm_route_rollup_flush_worker,
            clear_aawm_route_rollups,
            get_aawm_route_rollup_accumulator,
        )

        monkeypatch.setenv("AAWM_ROUTE_ROLLUP_INTERVAL_SECONDS", "0")
        _stop_aawm_route_rollup_flush_worker()
        clear_aawm_route_rollups()
        get_aawm_route_rollup_accumulator()
        assert aawm_route_logging._aawm_route_rollup_flush_thread is None

    def test_route_rollup_record_replace_shares_one_critical_section(
        self,
        monkeypatch,
    ):
        """RR-043 #4: get-or-replace + record stay under one rollup lock.

        Freezes inside record while holding the lock; concurrent get cannot
        replace the singleton until the continuous critical section ends, and
        recorded turns remain on the live singleton when interval is unchanged.
        """
        import threading
        import time
        from datetime import datetime

        from litellm.proxy.aawm_route_logging import (
            _stop_aawm_route_rollup_flush_worker,
            clear_aawm_route_rollups,
            flush_aawm_route_rollups,
            get_aawm_route_rollup_accumulator,
            record_aawm_route_rollup,
        )

        monkeypatch.setenv("AAWM_ROUTE_ROLLUP_INTERVAL_SECONDS", "60")
        _stop_aawm_route_rollup_flush_worker()
        clear_aawm_route_rollups()
        now = datetime(2026, 6, 23, 3, 0, 0)
        in_record = threading.Event()
        release_record = threading.Event()
        original_record = aawm_route_logging.AawmRouteRollupAccumulator.record
        seen: dict[str, object] = {"record_id": None, "errors": []}

        def slow_record(self, *args, **kwargs):
            seen["record_id"] = id(self)
            assert aawm_route_logging._aawm_route_rollup_lock.locked()
            in_record.set()
            assert release_record.wait(timeout=5.0)
            assert aawm_route_logging._aawm_route_rollup_accumulator is self
            return original_record(self, *args, **kwargs)

        monkeypatch.setattr(
            aawm_route_logging.AawmRouteRollupAccumulator, "record", slow_record
        )

        def recorder() -> None:
            try:
                record_aawm_route_rollup(
                    group_header_label="litellm@Codex[0.141.0]",
                    incoming_endpoint="/openai_passthrough/responses",
                    outgoing_target="chatgpt.com/backend-api/codex/responses",
                    model_label="gpt-5.5",
                    turns=4,
                    now=now,
                )
            except BaseException as exc:  # pragma: no cover
                seen["errors"].append(exc)

        recorder_thread = threading.Thread(target=recorder)
        getter_done = threading.Event()
        getter_thread = threading.Thread(
            target=lambda: (get_aawm_route_rollup_accumulator(), getter_done.set())
        )
        recorder_thread.start()
        assert in_record.wait(timeout=2.0)

        # Old split-lock let a concurrent interval get replace and orphan record.
        monkeypatch.setenv("AAWM_ROUTE_ROLLUP_INTERVAL_SECONDS", "90")
        getter_thread.start()
        time.sleep(0.1)
        assert recorder_thread.is_alive() and getter_thread.is_alive()
        assert not getter_done.is_set()

        monkeypatch.setenv("AAWM_ROUTE_ROLLUP_INTERVAL_SECONDS", "60")
        release_record.set()
        recorder_thread.join(timeout=2.0)
        getter_thread.join(timeout=2.0)
        assert not recorder_thread.is_alive() and not getter_thread.is_alive()
        assert seen["errors"] == [] and seen["record_id"] is not None

        live = get_aawm_route_rollup_accumulator()
        assert id(live) == seen["record_id"] and live.interval_seconds() == 60
        flushed = flush_aawm_route_rollups(force=True, now=now)
        assert any("Turns: 4" in line for line in flushed), flushed
        _stop_aawm_route_rollup_flush_worker()
        clear_aawm_route_rollups()
