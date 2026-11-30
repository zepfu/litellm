"""Read Thoth dev's enrolled provider credentials in-container without provider I/O."""

import asyncio
import os
import sys
from collections.abc import Callable
from inspect import isawaitable

from litellm.llms.alibaba_token_plan.chat.transformation import AlibabaTokenPlanChatConfig
from litellm.llms.cursor_agent.connect import resolve_cursor_access_token_sync
from litellm.llms.kimi_code.chat.transformation import KimiCodeChatConfig
from litellm.llms.xai.oauth import get_grok_native_oauth_access_token, get_xai_oauth_access_token
from litellm.proxy.pass_through_endpoints import llm_passthrough_endpoints as passthrough
from litellm.proxy.pass_through_endpoints.muse_code_gateway import (
    is_muse_code_facade_enabled,
    load_muse_code_server_bearer,
)
from litellm.secret_managers.codex_oauth_inventory import load_codex_oauth_credential, load_codex_oauth_inventory
from litellm.secret_managers.hermes_nous_auth import load_nous_invoke_jwt
from litellm.secret_managers.kimi_native_contract import resolve_contract


def check_codex_accounts() -> bool:
    records = load_codex_oauth_inventory().records
    if {record.label for record in records} != {"account1", "account2"}:
        return False
    for record in records:
        if record.enabled:
            load_codex_oauth_credential(record)  # validates the configured identity pin
        else:
            sys.stdout.write(f"Codex {record.label} is disabled\n")
    return any(record.enabled for record in records)


async def main() -> int:
    checks: dict[str, Callable[[], object]] = {
        "Codex inventory": check_codex_accounts,
        "Alibaba Token Plan": AlibabaTokenPlanChatConfig._get_canonical_api_key,
        "Cursor": resolve_cursor_access_token_sync,
        "Kimi Code": KimiCodeChatConfig._get_access_token,
        "Kimi descriptor": lambda: resolve_contract(required=True),
        "Nous": load_nous_invoke_jwt,
        "OpenCode Zen": passthrough._load_local_opencode_zen_api_key,
        "OpenCode Go": passthrough._load_opencode_go_api_key,
        "xAI OAuth": get_xai_oauth_access_token,
        "Grok CLI": get_grok_native_oauth_access_token,
        "Muse": lambda: is_muse_code_facade_enabled() and load_muse_code_server_bearer(),
    }
    failures = []
    for key in (
        "AAWM_OPENROUTER_API_KEY",
        "OPENROUTER_API_KEY",
        "NVIDIA_NIM_API_KEY",
        "COHERE_API_KEY",
        "OPENAI_API_KEY",
        "ZAI_KEY",
    ):
        if not os.environ.get(key, "").strip():
            failures.append(key)
    for name, read in checks.items():
        try:
            value = read()
            if isawaitable(value):
                value = await value
            if not value:
                failures.append(name)
        except Exception as exc:  # noqa: BLE001 - provider errors may contain credential details
            failures.append(f"{name} ({type(exc).__name__})")
    if failures:
        sys.stderr.write("Unavailable inputs: " + ", ".join(failures) + "\n")
        return 1
    sys.stdout.write("Dev provider keys, enrolled credential files and Kimi descriptor loaded.\n")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
