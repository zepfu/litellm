"""Translate OpenAI chat completions to Nous Portal `/v1/chat/completions`."""

import copy
from typing import List, Optional, Tuple

from litellm.exceptions import UnsupportedParamsError
from litellm.types.llms.openai import AllMessageValues
from litellm.utils import (
    _get_model_info_helper,
    supports_function_calling,
    supports_native_streaming,
    supports_tool_choice,
)

from ...openai_like.chat.transformation import OpenAILikeChatConfig

_NOUS_API_BASE = "https://inference-api.nousresearch.com/v1"
_CAPABILITY_GATED_PARAMS = ("stream", "tools", "tool_choice")


class NousChatConfig(OpenAILikeChatConfig):
    """OpenAI-compatible Nous Portal chat config."""

    @property
    def custom_llm_provider(self) -> Optional[str]:
        return "nous"

    def _get_openai_compatible_provider_info(
        self, api_base: Optional[str], api_key: Optional[str]
    ) -> Tuple[Optional[str], Optional[str]]:
        api_base = api_base or _NOUS_API_BASE
        if not api_key:
            try:
                from litellm.secret_managers.hermes_nous_auth import (
                    load_nous_invoke_jwt,
                )

                api_key = load_nous_invoke_jwt()
            except Exception:
                api_key = api_key or None
        return api_base, api_key

    def get_supported_openai_params(self, model: str) -> list:
        supported_params = [
            "messages",
            "model",
            "temperature",
            "top_p",
            "max_tokens",
            "frequency_penalty",
            "presence_penalty",
            "stop",
            "n",
            "response_format",
            "seed",
            "user",
        ]

        if self._supports_explicit_native_streaming(model):
            supported_params.append("stream")
        if supports_function_calling(model=model, custom_llm_provider="nous"):
            supported_params.append("tools")
        if supports_tool_choice(model=model, custom_llm_provider="nous"):
            supported_params.append("tool_choice")

        return supported_params

    @staticmethod
    def _supports_explicit_native_streaming(model: str) -> bool:
        if not supports_native_streaming(model=model, custom_llm_provider="nous"):
            return False
        try:
            model_info = _get_model_info_helper(model=model, custom_llm_provider="nous")
        except Exception:
            return False
        return model_info.get("supports_native_streaming") is True

    @staticmethod
    def _capability_value_requests_feature(param: str, value: object) -> bool:
        """True when the value asks for streaming, tools, or a real tool choice."""
        if param == "stream":
            return value is True
        if param == "tools":
            if isinstance(value, (str, list, tuple, set, dict)):
                return len(value) > 0
            return bool(value)
        if param == "tool_choice":
            return value is not None and not (isinstance(value, str) and value == "auto")
        return False

    @staticmethod
    def effective_capability_params(outbound_params: dict) -> dict:
        """Return capability fields after the final ``extra_body`` overlay."""
        effective: dict = {}
        for param in _CAPABILITY_GATED_PARAMS:
            if param in outbound_params:
                effective[param] = outbound_params[param]
        extra_body = outbound_params.get("extra_body")
        if isinstance(extra_body, dict):
            for param in _CAPABILITY_GATED_PARAMS:
                if param in extra_body:
                    effective[param] = extra_body[param]
        return effective

    def reject_unsupported_capability_params(
        self,
        *,
        non_default_params: dict,
        model: str,
    ) -> None:
        """Reject unsupported streaming, nonempty tools, and substantive tool_choice.

        ``stream=False``, an empty tool list, and ``tool_choice='auto'`` stay
        eligible when the model does not advertise those capabilities. This
        holds whether or not ``drop_params`` is set.
        """
        supported_openai_params = self.get_supported_openai_params(model=model)
        for param in _CAPABILITY_GATED_PARAMS:
            if param not in non_default_params or param in supported_openai_params:
                continue
            if not self._capability_value_requests_feature(param, non_default_params[param]):
                continue
            raise UnsupportedParamsError(
                message=f"{param} is not supported for this Nous Portal model.",
                llm_provider="nous",
                model=model,
            )

    def reject_unsupported_outbound_request(
        self,
        *,
        outbound_params: dict,
        model: str,
    ) -> None:
        """Reject capability fields on the merged outbound request."""
        self.reject_unsupported_capability_params(
            non_default_params=self.effective_capability_params(outbound_params),
            model=model,
        )

    def map_openai_params(
        self,
        non_default_params: dict,
        optional_params: dict,
        model: str,
        drop_params: bool,
        **kwargs,
    ) -> dict:
        self.reject_unsupported_outbound_request(
            outbound_params={**non_default_params, **optional_params},
            model=model,
        )
        return super().map_openai_params(non_default_params, optional_params, model, drop_params)

    @staticmethod
    def _pair_codex_tool_results_with_commentary(
        messages: list[AllMessageValues],
    ) -> list[AllMessageValues]:
        """Fold Codex commentary into the preceding assistant tool-call message."""
        normalized_messages: list[AllMessageValues] = []
        index = 0
        while index < len(messages):
            message = messages[index]
            normalized_messages.append(message)
            tool_calls = message.get("tool_calls")
            if message.get("role") != "assistant" or not tool_calls:
                index += 1
                continue

            call_ids = [tool_call.get("id") for tool_call in tool_calls]
            commentary_end = index + 1
            while (
                commentary_end < len(messages)
                and messages[commentary_end].get("role") == "assistant"
                and not messages[commentary_end].get("tool_calls")
            ):
                commentary_end += 1
            tool_end = commentary_end
            while (
                tool_end < len(messages)
                and messages[tool_end].get("role") == "tool"
            ):
                tool_end += 1
            result_ids = [
                tool_message.get("tool_call_id")
                for tool_message in messages[commentary_end:tool_end]
            ]
            commentary_messages = messages[index + 1 : commentary_end]
            if (
                commentary_end == index + 1
                or result_ids != call_ids
                or any(
                    set(commentary_message) != {"role", "content"}
                    or not isinstance(
                        commentary_message.get("content"), (str, list)
                    )
                    or any(
                        not isinstance(part, dict)
                        or part.get("type") != "text"
                        or not isinstance(part.get("text"), str)
                        for commentary_message in commentary_messages
                        if isinstance(commentary_message.get("content"), list)
                        for part in commentary_message["content"]
                    )
                    for commentary_message in commentary_messages
                )
            ):
                index += 1
                continue

            commentary = [
                commentary_message.get("content")
                for commentary_message in commentary_messages
            ]
            existing_content = message.get("content")
            if all(isinstance(content, str) for content in commentary) and (
                existing_content is None or isinstance(existing_content, str)
            ):
                message["content"] = (existing_content or "") + "".join(commentary)
            else:
                existing_parts = (
                    existing_content
                    if isinstance(existing_content, list)
                    else (
                        [{"type": "text", "text": existing_content}]
                        if isinstance(existing_content, str)
                        else []
                    )
                )
                commentary_parts = [
                    part
                    for content in commentary
                    for part in (
                        content
                        if isinstance(content, list)
                        else [{"type": "text", "text": content}]
                    )
                ]
                message["content"] = existing_parts + commentary_parts
            index = commentary_end
        return normalized_messages

    def transform_request(
        self,
        model: str,
        messages: List[AllMessageValues],
        optional_params: dict,
        litellm_params: dict,
        headers: dict,
    ) -> dict:
        self.reject_unsupported_outbound_request(
            outbound_params=optional_params,
            model=model,
        )
        messages = self._pair_codex_tool_results_with_commentary(
            copy.deepcopy(messages)
        )
        return super().transform_request(
            model=model,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            headers=headers,
        )
