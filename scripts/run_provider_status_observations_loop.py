#!/usr/bin/env python3
"""Run provider status observations on a fixed container-friendly cadence."""

from __future__ import annotations

import argparse
import errno
import gzip
import hashlib
import hmac
import http.client
import importlib
import inspect
import json
import math
import os
import re
import select
import signal
import shutil
import socket
import ssl
import stat
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request
import uuid
from contextlib import contextmanager
from types import SimpleNamespace
from contextvars import ContextVar, copy_context
from concurrent.futures import Future, ThreadPoolExecutor, wait as futures_wait
from dataclasses import dataclass, field as dataclass_field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import (
    Any,
    Callable,
    Collection,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Union,
)
from urllib import error as urllib_error
from urllib import request as urllib_request
from urllib.parse import parse_qsl, urlencode, urlsplit

try:
    from scripts import record_provider_status_observations as probes
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    probes = importlib.import_module("record_provider_status_observations")

try:
    from scripts import grok_oidc_refresh
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    grok_oidc_refresh = importlib.import_module("grok_oidc_refresh")

try:
    from scripts import codex_oauth_refresh
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    codex_oauth_refresh = importlib.import_module("codex_oauth_refresh")

try:
    from scripts import xai_oauth_refresh
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    xai_oauth_refresh = importlib.import_module("xai_oauth_refresh")

try:
    from scripts import kimi_oauth_refresh
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    kimi_oauth_refresh = importlib.import_module("kimi_oauth_refresh")

try:
    from scripts import nous_oauth_refresh
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    nous_oauth_refresh = importlib.import_module("nous_oauth_refresh")

try:
    from scripts import cursor_agent_auth_refresh
except ModuleNotFoundError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    cursor_agent_auth_refresh = importlib.import_module("cursor_agent_auth_refresh")

# The canonical module is a required image dependency. Missing it must fail at
# import time instead of silently creating a divergent local contract.
from litellm.llms.kimi_code.credential_path import (
    resolve_kimi_credential_path,
)
from litellm.secret_managers.kimi_native_contract import (
    KimiNativeContractError as _KimiNativeContractError,
    build_outbound_headers as _kimi_build_outbound_headers,
    resolve_contract as _kimi_resolve_contract,
    resolve_endpoint_url as _kimi_resolve_endpoint_url,
)
from litellm.secret_managers import grok_native_version_contract
from litellm.proxy.pass_through_endpoints.aawm_alias_routing.codex_quota_balance import (
    paid_credit_fields,
)
from litellm.secret_managers.grok_oidc_auth_path import (
    DEFAULT_GROK_OIDC_AUTH_FILE,
    GROK_OIDC_AUTH_FILE_ENV_VARS,
    resolve_grok_oidc_auth_path,
)
from litellm.secret_managers.codex_oauth_inventory import (
    CODEX_OAUTH_REJECTION_CODES,
    codex_oauth_access_token_fingerprint,
    codex_oauth_access_token_rejected,
    codex_oauth_refresh_socket_path,
    notify_codex_oauth_rejection,
    record_codex_oauth_rejection,
    CODEX_OAUTH_ACCOUNT_HASH_LENGTH,
    CODEX_OAUTH_INVENTORY_ENV,
    CodexOAuthCredentialRecord,
    CodexOAuthCredentialSnapshot,
    CodexOAuthCredentialError,
    CodexOAuthInventory,
    CodexOAuthInventoryError,
    codex_oauth_inventory_generation_digest,
    is_codex_oauth_inventory_generation,
    load_codex_oauth_credential,
    load_codex_oauth_inventory,
    read_codex_oauth_snapshot_sync,
)
from litellm.secret_managers.credential_error_sanitizer import (
    sanitize_credential_error_message,
)
from litellm.secret_managers.xai_oauth_credentials import (
    DEFAULT_XAI_OAUTH_LOCK_FILE as FOUNDATION_DEFAULT_XAI_OAUTH_LOCK_FILE,
    XAI_OAUTH_AUTH_FILE_ENV_VARS,
    XAI_OAUTH_SCOPE_ENV_VARS,
    default_xai_oauth_lock_path,
    resolve_xai_oauth_auth_path,
    resolve_xai_oauth_credentials,
    resolve_xai_oauth_lock_path,
    resolve_xai_oauth_scope,
)
from litellm.secret_managers.alibaba_token_plan_subscription import (
    ALIBABA_TOKEN_PLAN_SUBSCRIPTION_IDENTITY_SOURCE,
    alibaba_token_plan_subscription_identity,
)
from litellm.llms.cursor_agent.constants import CURSOR_AGENT_DASHBOARD_HOST
from litellm.llms.cursor_agent.dashboard import (
    build_dashboard_headers,
    current_period_usage_url,
    resolve_access_token,
)
from litellm.llms.cursor_agent.usage import (
    CURSOR_AGENT_MONTHLY_QUOTA_KEY,
    CURSOR_AGENT_USAGE_CLIENT,
    CURSOR_AGENT_USAGE_MODEL,
    CURSOR_AGENT_USAGE_PARSER_VERSION,
    CURSOR_AGENT_USAGE_QUOTA_PERIOD,
    CURSOR_AGENT_USAGE_QUOTA_TYPE,
    CURSOR_AGENT_USAGE_SOURCE,
    grok_bot_reevaluation_checkpoint,
    hash_cursor_agent_auth_jwt_identity,
    parse_current_period_usage,
)
from litellm.llms.chatgpt.conversation_init import (
    CHATGPT_CONVERSATION_INIT_DEFAULT_URL,
    CHATGPT_NATIVE_HISTORY_CLOSER_FAILURE_SUBREASONS,
    CHATGPT_NATIVE_HISTORY_ROLE_ENV,
    _NATIVE_HISTORY_CLEANUP_RESERVE_SECONDS,
    _NATIVE_HISTORY_TARGET_BROWSER_TERMINATED,
    _NATIVE_HISTORY_TARGET_NO_CREATE,
    ChatGPTConversationInitError,
    NativeHistoryCloseRegistration,
    NativeHistoryLifecycleCapability,
    NativeHistoryLifecycleRegistration,
    NativeHistoryReleaseProof,
    OracleBrowserCleanupError,
    collect_conversation_init_observations,
    collect_conversation_init_snapshot_from_oracle_browser,
    observe_native_chatgpt_history_from_oracle_browser,
)


TRUE_VALUES = {"1", "true", "yes", "on"}
FALSE_VALUES = {"0", "false", "no", "off"}
PROVIDER_FAILURE_SUMMARY_LIMIT = 8
PROVIDER_FAILURE_FIELD_LIMIT = 160
PROVIDER_FAILURE_MESSAGE_LIMIT = 240
_CHATGPT_COLLECTION_STATE_VALUES = frozenset({"absent_unknown", "empty_unknown", "present", "partial", "malformed"})
_SIDECAR_STATE_ADMISSION_TOKEN = object()
_ACTIVE_SIDECAR_TASK_STATE: Optional["SidecarTaskState"] = None
_SIDECAR_STATE_ADMISSION_LOCK = threading.Lock()
_CHATGPT_COLLECTION_DIAGNOSTIC_COUNT_LIMIT = 800
DEFAULT_GROK_OIDC_LOCK_FILE = "/home/zepfu/.grok/auth.json.lock"
GROK_SIDECAR_NATIVE_AUTH_FILE_ENV_VARS = GROK_OIDC_AUTH_FILE_ENV_VARS
DEFAULT_GROK_OIDC_REFRESH_INTERVAL_SECONDS = 300.0
DEFAULT_GROK_OIDC_HTTP_TIMEOUT_SECONDS = 30.0
DEFAULT_CODEX_AUTH_FILE = codex_oauth_refresh.DEFAULT_CODEX_AUTH_FILE
DEFAULT_CODEX_LOCK_FILE = codex_oauth_refresh.DEFAULT_CODEX_LOCK_FILE
CODEX_SIDECAR_AUTH_FILE_ENV_VARS = (
    "LITELLM_CODEX_AUTH_FILE",
    "CHATGPT_AUTH_FILE",
)
CODEX_SIDECAR_TOKEN_DIR_ENV_VARS = (
    "LITELLM_CODEX_TOKEN_DIR",
    "CHATGPT_TOKEN_DIR",
)
CODEX_SIDECAR_DEFAULT_AUTH_PATHS = (
    "/home/zepfu/.codex/auth.json",
    "~/.codex/auth.json",
    "~/.config/litellm/chatgpt/auth.json",
)
DEFAULT_CODEX_OAUTH_REFRESH_INTERVAL_SECONDS = 300.0
DEFAULT_CODEX_OAUTH_HTTP_TIMEOUT_SECONDS = 30.0
CODEX_OAUTH_INVENTORY_OBSERVATION_EVENT = "codex_oauth_inventory_observation"
CODEX_OAUTH_INVENTORY_OBSERVATION_AUTH_FAMILY = "codex_oauth_inventory"
CODEX_OAUTH_INVENTORY_OBSERVATION_SCOPE = "inventory"
CODEX_OAUTH_INVENTORY_OBSERVATION_SOURCE_TASK = "codex_oauth_inventory_observation"
DEFAULT_XAI_OAUTH_AUTH_FILE = xai_oauth_refresh.DEFAULT_XAI_OAUTH_AUTH_FILE
DEFAULT_XAI_OAUTH_LOCK_FILE = FOUNDATION_DEFAULT_XAI_OAUTH_LOCK_FILE
XAI_OAUTH_SIDECAR_AUTH_FILE_ENV_VARS = XAI_OAUTH_AUTH_FILE_ENV_VARS
DEFAULT_XAI_OAUTH_REFRESH_INTERVAL_SECONDS = 300.0
DEFAULT_XAI_OAUTH_HTTP_TIMEOUT_SECONDS = 30.0
# Kimi Code uses the host CLI's existing credential and its native lock
# sentinel. The Kimi CLI's proper-lockfile implementation creates the
# sibling `kimi-code.lock` directory beneath the mounted oauth parent.
DEFAULT_KIMI_OAUTH_AUTH_FILE = "~/.kimi-code/credentials/kimi-code.json"
DEFAULT_KIMI_OAUTH_LOCK_FILE = "~/.kimi-code/oauth/kimi-code"
DEFAULT_KIMI_OAUTH_REFRESH_INTERVAL_SECONDS = 300.0
DEFAULT_KIMI_OAUTH_HTTP_TIMEOUT_SECONDS = kimi_oauth_refresh.DEFAULT_KIMI_OAUTH_HTTP_TIMEOUT_SECONDS
DEFAULT_NOUS_OAUTH_AUTH_FILE = nous_oauth_refresh.DEFAULT_NOUS_OAUTH_AUTH_FILE
DEFAULT_NOUS_OAUTH_LOCK_FILE = nous_oauth_refresh.DEFAULT_NOUS_OAUTH_LOCK_FILE
DEFAULT_NOUS_OAUTH_REFRESH_INTERVAL_SECONDS = 300.0
DEFAULT_NOUS_OAUTH_HTTP_TIMEOUT_SECONDS = nous_oauth_refresh.DEFAULT_NOUS_OAUTH_HTTP_TIMEOUT_SECONDS
DEFAULT_CURSOR_AGENT_AUTH_REFRESH_INTERVAL_SECONDS = (
    cursor_agent_auth_refresh.DEFAULT_CURSOR_AGENT_AUTH_REFRESH_INTERVAL_SECONDS
)
DEFAULT_CURSOR_AGENT_AUTH_REFRESH_BUFFER_SECONDS = (
    cursor_agent_auth_refresh.DEFAULT_CURSOR_AGENT_AUTH_REFRESH_BUFFER_SECONDS
)
DEFAULT_CURSOR_AGENT_AUTH_HTTP_TIMEOUT_SECONDS = (
    cursor_agent_auth_refresh.DEFAULT_CURSOR_AGENT_AUTH_HTTP_TIMEOUT_SECONDS
)
DEFAULT_PROVIDER_AUTH_HEALTH_POLL_ENABLED = False
DEFAULT_PROVIDER_AUTH_HEALTH_POLL_INTERVAL_SECONDS = 3600.0
DEFAULT_KIMI_USAGE_POLL_ENABLED = False
DEFAULT_KIMI_USAGE_POLL_INTERVAL_SECONDS = 600.0
DEFAULT_KIMI_USAGE_POLL_HTTP_TIMEOUT_SECONDS = 30.0
DEFAULT_KIMI_USAGE_URL = _kimi_resolve_endpoint_url(None, "usages")
DEFAULT_ZAI_CODING_PLAN_QUOTA_POLL_ENABLED = False
DEFAULT_ZAI_CODING_PLAN_QUOTA_POLL_INTERVAL_SECONDS = 600.0
DEFAULT_ZAI_CODING_PLAN_QUOTA_POLL_HTTP_TIMEOUT_SECONDS = 30.0
DEFAULT_ZAI_CODING_PLAN_QUOTA_URL = "https://api.z.ai/api/monitor/usage/quota/limit"
DEFAULT_ZAI_CODING_PLAN_SUBSCRIPTION_URL = "https://api.z.ai/api/biz/subscription/list"
ZAI_CODING_PLAN_PROVIDER = "zai_coding_plan"
ZAI_CODING_PLAN_SOURCE = "zai_coding_plan_quota_poll"
ZAI_CODING_PLAN_CLIENT = "zai-coding-plan"
ZAI_CODING_PLAN_MODEL = "zai-coding-plan"
ZAI_CODING_PLAN_5H_QUOTA_KEY = "zai_coding_plan_5h:credits"
ZAI_CODING_PLAN_7D_QUOTA_KEY = "zai_coding_plan_7d:credits"
ZAI_CODING_PLAN_5H_PERCENT_KEY = "zai_coding_plan_5h:percent"
ZAI_CODING_PLAN_7D_PERCENT_KEY = "zai_coding_plan_7d:percent"
KIMI_CODE_USAGE_SOURCE = "kimi_code_usage"
KIMI_CODE_USAGE_PARSER_VERSION = "kimi_code_usage_v2"
KIMI_CODE_USAGE_SOURCE_VERSION_FALLBACK = "kimi_code_0.29.1_managed_usage_v1"


def _resolve_kimi_usage_source_version() -> str:
    """Derive source-version metadata from the descriptor when present.

    Falls back to the current native client version (0.29.1) when no
    descriptor is mounted.  Never restarts containers or contacts providers.
    """
    try:
        contract = _kimi_resolve_contract()
    except _KimiNativeContractError:
        return KIMI_CODE_USAGE_SOURCE_VERSION_FALLBACK
    if contract is not None:
        return f"kimi_code_{contract.client_version}_managed_usage_v1"
    return KIMI_CODE_USAGE_SOURCE_VERSION_FALLBACK


KIMI_CODE_USAGE_CLIENT = "kimi-code"
KIMI_CODE_NATIVE_FALLBACK_USER_AGENT = "kimi-code-cli/0.29.1"
KIMI_CODE_USAGE_MODEL = "kimi-code"
KIMI_CODE_USAGE_QUOTA_TYPE = "quota_units"
KIMI_CODE_5H_QUOTA_KEY = "kimi_code_5h:quota_units"
KIMI_CODE_7D_QUOTA_KEY = "kimi_code_7d:quota_units"
KIMI_CODE_MONTHLY_QUOTA_KEY = "kimi_code_monthly:quota_units"
KIMI_USAGE_WINDOW_DEFINITIONS = {
    "5h": {
        "aliases": frozenset(
            {
                "5h",
                "fivehour",
                "fivehours",
                "quota5h",
                "usage5h",
                "usage5hour",
                "usage5hours",
            }
        ),
        "quota_key": KIMI_CODE_5H_QUOTA_KEY,
    },
    "7d": {
        "aliases": frozenset(
            {
                "7d",
                "sevenday",
                "sevendays",
                "quota7d",
                "usage7d",
                "usage7day",
                "usage7days",
            }
        ),
        "quota_key": KIMI_CODE_7D_QUOTA_KEY,
    },
    "monthly": {
        "aliases": frozenset(
            {
                "month",
                "monthly",
                "monthlyquota",
                "monthlyusage",
                "quotamonthly",
                "usagemonthly",
            }
        ),
        "quota_key": KIMI_CODE_MONTHLY_QUOTA_KEY,
    },
}
KIMI_USAGE_QUOTA_LIMIT_FIELDS = (
    "limit",
    "quota",
    "total",
    "capacity",
    "max",
)
KIMI_USAGE_QUOTA_USED_FIELDS = (
    "used",
    "usage",
    "consumed",
    "current",
)
KIMI_USAGE_QUOTA_REMAINING_FIELDS = (
    "remaining",
    "available",
    "left",
)
KIMI_USAGE_RESET_FIELDS = (
    "reset_at",
    "resetat",
    "reset_time",
    "resettime",
    "next_reset",
    "nextreset",
    "end_at",
    "endat",
    "ends_at",
    "endsat",
)
KIMI_USAGE_START_FIELDS = (
    "start_at",
    "startat",
    "starts_at",
    "startsat",
    "period_start",
    "periodstart",
)
DEFAULT_ALIBABA_QUOTA_POLL_ENABLED = False
DEFAULT_ALIBABA_QUOTA_POLL_INTERVAL_SECONDS = 600.0
DEFAULT_ALIBABA_SUBSCRIPTION_POLL_INTERVAL_SECONDS = 21_600.0
DEFAULT_ALIBABA_QUOTA_POLL_HTTP_TIMEOUT_SECONDS = 30.0
DEFAULT_ALIBABA_QUOTA_GATEWAY_URL = "https://bailian-singapore-cs.alibabacloud.com/cli/api.json"
DEFAULT_ALIBABA_QUOTA_POLL_MAX_ATTEMPTS = 2
DEFAULT_ALIBABA_QUOTA_POLL_RETRY_BACKOFF_SECONDS = 0.5
# Opens the start early only. The end stays closed: now >= end_at is not usable.
ALIBABA_SUBSCRIPTION_CLOCK_SKEW_SECONDS = 120.0
ALIBABA_SUBSCRIPTION_REFRESH_LEAD_FLOOR_SECONDS = 60.0
ALIBABA_TOKEN_PLAN_USAGE_API = "zeldaHttp.apikeyMgr./tokenplan/personal/api/v2/usage"
ALIBABA_TOKEN_PLAN_SUBSCRIPTION_API = "zeldaHttp.apikeyMgr./tokenplan/personal/api/v2/subscription"
ALIBABA_TOKEN_PLAN_RESET_CARD_LIST_API = "zeldaHttp.apikeyMgr./tokenplan/personal/api/v2/reset-card/list"
ALIBABA_TOKEN_PLAN_COMMODITY_CODE = "sfm_tokenplansolo_public_intl"
ALIBABA_TOKEN_PLAN_CONSOLE_URL = (
    "https://modelstudio.console.alibabacloud.com/ap-southeast-1" "?tab=plan#/efm/subscription/token-plan/personal"
)
ALIBABA_TOKEN_PLAN_MINT_HOST = "modelstudio.ap-southeast-1.aliyuncs.com"
ALIBABA_TOKEN_PLAN_MINT_PATH = "/modelstudio/cli/generateAccessToken"
ALIBABA_TOKEN_PLAN_MINT_ACTION = "GenerateCLIAccessToken"
ALIBABA_TOKEN_PLAN_MINT_VERSION = "2026-02-10"
ALIBABA_TOKEN_PLAN_CLIENT = "qwen-cloud-console"
ALIBABA_TOKEN_PLAN_PROVIDER = "alibaba_token_plan"
ALIBABA_TOKEN_PLAN_MODEL = "qwen-token-plan"
# Active alias Alibaba Token Plan candidates.  The plan quota is account-wide
# (single consumed-percentage, no per-model dimension); all models share the
# same reported Credit windows. Rows are emitted for each exact model identity so
# the availability query can match alias candidates.
ALIBABA_TOKEN_PLAN_ACTIVE_MODELS = (
    "alibaba_token_plan/deepseek-v4-pro",
    "alibaba_token_plan/deepseek-v4.1-flash",
    "alibaba_token_plan/glm-5.3",
    "alibaba_token_plan/qwen3.7-max",
    "alibaba_token_plan/qwen3.8-flash",
    "alibaba_token_plan/qwen3.8-max",
)
ALIBABA_TOKEN_PLAN_SOURCE = "alibaba_token_plan_usage"
ALIBABA_TOKEN_PLAN_PARSER_VERSION = "alibaba_token_plan_usage_v3"
ALIBABA_TOKEN_PLAN_5H_QUOTA_KEY = "alibaba_token_plan_5h:credits"
ALIBABA_TOKEN_PLAN_7D_QUOTA_KEY = "alibaba_token_plan_7d:credits"
ALIBABA_TOKEN_PLAN_MONTHLY_QUOTA_KEY = "alibaba_token_plan_monthly:credits"
ALIBABA_TOKEN_PLAN_RESET_CARD_CREDIT_FAMILY = "alibaba_token_plan_manual_quota_reset"
ALIBABA_TOKEN_PLAN_RESET_CARD_CREDIT_TYPE = "manual_reset_card"
ALIBABA_TOKEN_PLAN_RESET_CARD_SOURCE = "alibaba_token_plan_reset_card_list"
ALIBABA_TOKEN_PLAN_RESET_CARD_PARSER_VERSION = "alibaba_token_plan_reset_card_v1"
ALIBABA_RESET_CARD_INVENTORY_EVENT = "alibaba_reset_card_inventory"
ALIBABA_QUOTA_RETRYABLE_HTTP_STATUS_CODES = {408, 425, 429, 500, 502, 503, 504}
ALIBABA_QUOTA_HTTP_ERROR_BODY_MAX_BYTES = 65536
ALIBABA_QUOTA_POLL_SLEEP_FN: Callable[[float], None] = time.sleep
DEFAULT_CURSOR_AGENT_USAGE_POLL_ENABLED = False
DEFAULT_CURSOR_AGENT_USAGE_POLL_INTERVAL_SECONDS = 600.0
DEFAULT_CURSOR_AGENT_USAGE_POLL_HTTP_TIMEOUT_SECONDS = 30.0
DEFAULT_CURSOR_AGENT_USAGE_DASHBOARD_URL = CURSOR_AGENT_DASHBOARD_HOST

_CHATGPT_NATIVE_HISTORY_PROBE_OBSERVATION_STATES = frozenset(
    {
        "history_observed",
        "history_observation_failed",
        "no_history_observed",
    }
)
_CHATGPT_NATIVE_HISTORY_PROBE_OBSERVATION_KEYS = frozenset(
    {
        "observer",
        "observation_state",
        "route_class",
        "http_status",
        "account_identity_verified",
        "account_identity_source",
        "identity_match",
        "request_response_correlated",
        "request_method",
        "request_body_omitted",
        "page_target_id_matched",
        "request_count",
        "request_count_truncated",
        "request_count_is_lower_bound",
        "history_request_count",
        "history_request_count_truncated",
        "history_request_count_is_lower_bound",
        "response_bytes",
        "response_content_type",
        "retry_after_seconds",
        "browser_challenge",
        "structural_metadata",
        "model_field_presence",
        "field_presence_type_counts",
        "traversal",
        "failure_reason",
        "warnings",
        "blocked_request",
        "history_pages",
        "account_hash",
    }
)
_CHATGPT_NATIVE_HISTORY_PROBE_CLEANUP_SUBREASONS = {
    **CHATGPT_NATIVE_HISTORY_CLOSER_FAILURE_SUBREASONS,
    "Native ChatGPT history lifecycle registration failed.": "native_registration_failed",
    "Native ChatGPT history abort control failed.": "native_abort_control_failed",
    "Native ChatGPT history finalization control failed.": "native_finalization_control_failed",
    "Native ChatGPT history release control failed.": "native_release_control_failed",
    "Native ChatGPT history worker start is still in progress.": "native_worker_start_pending",
    "Native ChatGPT history target ownership could not be closed.": "native_target_close_unproven",
    "Native ChatGPT history closer was not reaped.": "native_closer_not_reaped",
    "Native ChatGPT history interception worker was not reaped.": "native_worker_not_reaped",
    "Native ChatGPT history cleanup could not be proven.": "native_cleanup_unproven",
    "Native ChatGPT history cleanup failed.": "native_cleanup_failed",
    "Oracle browser owned-target closer is already registered.": "target_closer_already_registered",
    "Oracle browser owned-target closer could not start.": "target_closer_start_failed",
    "Oracle browser target was closed but its closer remains active.": "target_closer_still_active",
    "Oracle browser owned-target closer was not reaped.": "target_closer_not_reaped",
    "Oracle browser owned-target cleanup was not confirmed.": "target_cleanup_unproven",
    "Oracle browser owner process inventory remains unknown.": "browser_inventory_unknown",
    "Oracle browser owner process cleanup remains unproven.": "browser_cleanup_unproven",
    "Oracle browser scratch remover could not start.": "scratch_remover_start_failed",
    "Oracle browser scratch cleanup deadline expired.": "scratch_cleanup_deadline_expired",
    "Oracle browser scratch cleanup remains pending.": "scratch_cleanup_pending",
    "Oracle browser scratch cleanup failed.": "scratch_cleanup_failed",
    "Oracle browser lifecycle cleanup remains pending.": "browser_lifecycle_cleanup_pending",
}

DEFAULT_CHATGPT_CONVERSATION_INIT_POLL_ENABLED = False
DEFAULT_CHATGPT_CONVERSATION_INIT_POLL_INTERVAL_SECONDS = 600.0
DEFAULT_CHATGPT_CONVERSATION_INIT_THROTTLE_BACKOFF_SECONDS = 600.0
DEFAULT_CHATGPT_CONVERSATION_INIT_SOURCE_PATH = "/run/aawm/chatgpt/conversation-init.json"
DEFAULT_CHATGPT_CONVERSATION_INIT_URL = CHATGPT_CONVERSATION_INIT_DEFAULT_URL
DEFAULT_CHATGPT_CONVERSATION_INIT_BROWSER_TIMEOUT_SECONDS = 90.0
DEFAULT_CHATGPT_NATIVE_HISTORY_PROBE_TIMEOUT_SECONDS = 150.0
CHATGPT_CONVERSATION_INIT_ACCOUNT_BINDINGS_ENV = "AAWM_CHATGPT_CONVERSATION_INIT_ACCOUNT_BINDINGS"
CHATGPT_NATIVE_HISTORY_PROBE_ACCOUNT_LABEL_ENV = "AAWM_CHATGPT_NATIVE_HISTORY_PROBE_ACCOUNT_LABEL"
CHATGPT_NATIVE_HISTORY_PROBE_COOLDOWN_CLEARED_ENV = "AAWM_CHATGPT_NATIVE_HISTORY_PROBE_COOLDOWN_CLEARED"
CHATGPT_ORACLE_NODE_EXECUTABLE_ENV = "AAWM_CHATGPT_ORACLE_NODE_EXECUTABLE"
CHATGPT_ORACLE_PACKAGE_DIR_ENV = "AAWM_CHATGPT_ORACLE_PACKAGE_DIR"
CHATGPT_ORACLE_CHROME_EXECUTABLE_ENV = "AAWM_CHATGPT_ORACLE_CHROME_EXECUTABLE"
CHATGPT_ORACLE_OWNER_ENV = "AAWM_CHATGPT_ORACLE_OWNER"
CHATGPT_ORACLE_BROWSER_SESSION_SCRIPT = Path(__file__).resolve().with_name("chatgpt_oracle_browser_session.mjs")
DEFAULT_CHATGPT_ORACLE_STARTUP_TIMEOUT_SECONDS = 45.0
# 30 seconds for the Node helper's bounded launcher settlement plus 5 seconds
# for the helper and its owned process group to exit normally.
DEFAULT_CHATGPT_ORACLE_CLEANUP_TIMEOUT_SECONDS = 35.0
DEFAULT_CHATGPT_ORACLE_FORCE_TERMINATION_TIMEOUT_SECONDS = 5.0
CHATGPT_ORACLE_MAX_PROCESS_INVENTORY_ENTRIES = 4096
CHATGPT_ORACLE_MAX_PROCESS_INVENTORY_ROUNDS = 64
CHATGPT_ORACLE_STARTUP_WAKE_INTERVAL_SECONDS = 0.25
MAX_CHATGPT_ORACLE_STARTUP_LINE_BYTES = 1024
DEFAULT_GROK_BILLING_POLL_ENABLED = False
DEFAULT_GROK_BILLING_POLL_INTERVAL_SECONDS = 600.0
DEFAULT_GROK_BILLING_POLL_HTTP_TIMEOUT_SECONDS = 30.0
DEFAULT_GROK_BILLING_URL = "https://cli-chat-proxy.grok.com/v1/billing?format=credits"
DEFAULT_GROK_BILLING_CLIENT_IDENTIFIER = "grok-cli"
DEFAULT_GROK_BILLING_XAI_TOKEN_AUTH = "xai-grok-cli"
DEFAULT_GROK_BILLING_MODEL = "grok-build"
DEFAULT_GROK_BILLING_HTTP_METHOD = "GET"
DEFAULT_GROK_BILLING_POLL_MAX_ATTEMPTS = 3
DEFAULT_GROK_BILLING_POLL_RETRY_BACKOFF_SECONDS = 0.5
GROK_BILLING_POLL_ATTEMPTS = DEFAULT_GROK_BILLING_POLL_MAX_ATTEMPTS
GROK_BILLING_POLL_BACKOFF_SECONDS = DEFAULT_GROK_BILLING_POLL_RETRY_BACKOFF_SECONDS
_GROK_BILLING_POLL_ATTEMPTS = GROK_BILLING_POLL_ATTEMPTS
_GROK_BILLING_POLL_BACKOFF_SECONDS = GROK_BILLING_POLL_BACKOFF_SECONDS
DEFAULT_XAI_RESET_POLL_ENABLED = False
DEFAULT_XAI_RESET_POLL_INTERVAL_SECONDS = 600.0
DEFAULT_XAI_RESET_POLL_HTTP_TIMEOUT_SECONDS = 30.0
DEFAULT_XAI_RESET_POLL_URL = "https://grok.com/prod_mc_billing.ConsumerUiSvc/GetRemainingResets"
XAI_RESET_POLL_ATTEMPTS = GROK_BILLING_POLL_ATTEMPTS
XAI_RESET_POLL_BACKOFF_SECONDS = GROK_BILLING_POLL_BACKOFF_SECONDS
XAI_RESET_POLL_EMPTY_FRAME = b"\x00\x00\x00\x00\x00"
XAI_RESET_POLL_USER_AGENT = "aawm-provider-status-observations"
XAI_RESET_CREDIT_PROVIDER = "xai"
XAI_RESET_CREDIT_FAMILY = "xai_usage_limit_reset"
XAI_RESET_CREDIT_TYPE = "usage_reset_token"
XAI_RESET_CREDIT_SOURCE = "xai_grok_web_remaining_resets"
XAI_RESET_CREDIT_PARSER_VERSION = "xai_grok_web_remaining_resets_v1"
GROK_BILLING_CLIENT_VERSION_ENV_VARS = (
    "AAWM_GROK_BILLING_CLIENT_VERSION",
    "LITELLM_XAI_GROK_CLIENT_VERSION",
    "GROK_CLIENT_VERSION",
)
USAGE_PERIOD_TYPE_WEEKLY = "USAGE_PERIOD_TYPE_WEEKLY"
GROK_BILLING_WEEKLY_CREDITS_QUOTA_KEY = "xai_grok_build_weekly_credits:credits"
GROK_BILLING_MONTHLY_REQUESTS_QUOTA_KEY = "xai_grok_build_monthly_requests:requests"
GROK_BILLING_MONTHLY_CREDITS_QUOTA_KEY = "xai_grok_build_monthly_credits:credits"
DEFAULT_CODEX_RESET_CREDIT_POLL_ENABLED = False
DEFAULT_CODEX_RESET_CREDIT_POLL_INTERVAL_SECONDS = 600.0
DEFAULT_CODEX_RESET_CREDIT_POLL_HTTP_TIMEOUT_SECONDS = 30.0
DEFAULT_CODEX_USAGE_URL = "https://chatgpt.com/backend-api/wham/usage"
DEFAULT_CODEX_RESET_CREDIT_DETAIL_URL = "https://chatgpt.com/backend-api/wham/rate-limit-reset-credits"
DEFAULT_CODEX_RESET_CREDIT_POLL_MAX_ATTEMPTS = 3
DEFAULT_CODEX_RESET_CREDIT_POLL_RETRY_BACKOFF_SECONDS = 0.5
DEFAULT_CODEX_RESET_CREDIT_CREDIT_FAMILY = "codex_rate_limit_reset"
DEFAULT_CODEX_RESET_CREDIT_CREDIT_TYPE = "reset_credit"
DEFAULT_CODEX_RESET_CREDIT_SOURCE = "codex_reset_credit_poll"
DEFAULT_CODEX_QUOTA_SOURCE = "codex_quota_poll"
DEFAULT_CODEX_QUOTA_CLIENT = "codex"
DEFAULT_CODEX_RESET_CREDIT_LATEST_VISIBLE_SOURCE_URL = "https://x.com/thsottiaux/status/2070653282440405046"
CODEX_RESET_CREDIT_SANITIZED_RAW_FIELD_KEYS = frozenset(
    {
        "id",
        "credit_id",
        "status",
        "reset_type",
        "resetType",
        "granted_at",
        "grantedAt",
        "expires_at",
        "expiresAt",
        "redeem_started_at",
        "redeemStartedAt",
        "redeemed_at",
        "redeemedAt",
    }
)

DEFAULT_OBSERVABILITY_ANOMALY_SCAN_ENABLED = False
DEFAULT_OBSERVABILITY_ANOMALY_SCAN_INTERVAL_SECONDS = 3600.0
DEFAULT_OBSERVABILITY_ANOMALY_SCAN_LOOKBACK_HOURS = 4.0
DEFAULT_OBSERVABILITY_ANOMALY_SCAN_STATEMENT_TIMEOUT_MS = 15_000
DEFAULT_OBSERVABILITY_ANOMALY_SCAN_ERROR_LOG_DIR = "/app/.analysis"
DEFAULT_OBSERVABILITY_ANOMALY_ERROR_LOG_MAX_BYTES = 10 * 1024 * 1024
OBSERVABILITY_ANOMALY_SAMPLE_LIMIT = 5
OBSERVABILITY_NULL_REPOSITORY_CLUSTER_MIN_ROWS = 10
GROK_BILLING_IDENTITY_HEADER_FIELDS = (
    ("x-userid", "user_id"),
    ("x-grok-user-id", "user_id"),
    ("x-teamid", "team_id"),
    ("x-email", "email"),
)
GROK_BILLING_RETRYABLE_HTTP_STATUS_CODES = {408, 425, 500, 502, 503, 504}
GROK_BILLING_NON_RETRYABLE_HTTP_STATUS_CODES = {
    400,
    401,
    403,
    404,
    405,
    409,
    422,
    429,
}
GROK_BILLING_RETRYABLE_ERROR_HINTS = (
    "operation was cancelled",
    "timeout expired",
)
GROK_BILLING_POLL_SLEEP_FN: Callable[[float], None] = time.sleep
CODEX_RESET_CREDIT_POLL_SLEEP_FN: Callable[[float], None] = time.sleep
OBSERVABILITY_ANOMALY_ALIAS_METADATA_KEYS = (
    "requested_model_alias",
    "model_alias_label",
    "codex_auto_agent_alias",
    "anthropic_auto_agent_alias",
    "aawm_auto_agent_alias",
)
PROVIDER_FAILURE_SECRET_RE = re.compile(
    "|".join(
        (
            r"Bearer\s+[A-Za-z0-9\-._~+/]{10,}=*",
            r"Basic\s+[A-Za-z0-9+/]{10,}={0,2}",
            r"sk-[A-Za-z0-9\-_]{20,}",
            r"(?:api[_-]?key|x-api-key|api-key|agent[_-]?key|token|password|passwd|mfa|secret|"
            r"login[_-]?aliyunid[_-]?ticket|"
            r"x[_-]?xai[_-]?token[_-]?auth|x[_-]?userid|x[_-]?grok[_-]?user[_-]?id|"
            r"x[_-]?teamid|x[_-]?email)"
            r"['\"]?\s*[:=]\s*['\"]?[^\s,'\"})\]{}>]+",
            r"(?<=://)[^\s'\"]*:[^\s'\"@]+(?=@)",
            r"\b(?:\d{1,3}\.){3}\d{1,3}\b",
            r"\b(?:[0-9A-Fa-f]{1,4}:){2,}[0-9A-Fa-f:.]{1,}\b",
        )
    ),
    re.IGNORECASE,
)


@dataclass(frozen=True)
class GrokBillingClientVersionResolution:
    """Validated version and sanitized provenance for one request attempt."""

    version: str
    source: str
    cache_source: Optional[str] = None
    cache_path_class: Optional[str] = None

    def sanitized_metadata(self) -> Dict[str, str]:
        metadata = {"client_version_source": self.source}
        if self.cache_source is not None:
            metadata["client_version_cache_source"] = self.cache_source
        if self.cache_path_class is not None:
            metadata["client_version_cache_path_class"] = self.cache_path_class
        return metadata


class GrokBillingRequestHeaders(dict[str, str]):
    """Actual outbound headers plus non-secret version provenance."""

    def __init__(
        self,
        headers: Mapping[str, str],
        *,
        version_resolution: GrokBillingClientVersionResolution,
    ) -> None:
        super().__init__(headers)
        self.version_resolution = version_resolution


class GrokBillingClientVersionError(ValueError):
    """Sanitized client-version resolution failure for one billing attempt."""

    def __init__(
        self,
        message: str,
        *,
        source_metadata: Mapping[str, str],
    ) -> None:
        super().__init__(message)
        self.source_metadata = dict(source_metadata)


class GrokBillingPollError(ValueError):
    """Sanitized billing poll failure with retry metadata for sidecar events."""

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int],
        attempt_count: int,
        retry_count: int,
        request_headers: Optional[GrokBillingRequestHeaders] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.attempt_count = max(1, attempt_count)
        self.retry_count = max(0, retry_count)
        self.request_headers = request_headers


class CodexResetCreditPollError(ValueError):
    """Sanitized Codex reset-credit poll failure with retry metadata."""

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int],
        attempt_count: int,
        retry_count: int,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.attempt_count = max(1, attempt_count)
        self.retry_count = max(0, retry_count)


class CursorAgentUsagePollError(ValueError):
    """Sanitized Cursor Agent usage-poll failure with a non-secret classification."""

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int],
        telemetry_class: str,
        attempt_count: int,
        retry_count: int,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.telemetry_class = telemetry_class
        self.attempt_count = max(1, attempt_count)
        self.retry_count = max(0, retry_count)


class ZaiCodingPlanQuotaPollError(Exception):
    """Sanitized Z.AI Coding Plan quota-poll failure."""

    def __init__(self, message: str, *, telemetry_class: str = "auth") -> None:
        super().__init__(message)
        self.telemetry_class = telemetry_class


class KimiUsagePollError(ValueError):
    """Sanitized Kimi Code usage-poll failure with a non-secret classification."""

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int],
        telemetry_class: str,
        attempt_count: int,
        retry_count: int,
        refresh_attempted: bool = False,
        refresh_succeeded: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.telemetry_class = telemetry_class
        self.attempt_count = max(1, attempt_count)
        self.retry_count = max(0, retry_count)
        self.refresh_attempted = refresh_attempted
        self.refresh_succeeded = refresh_succeeded


class AlibabaQuotaPollError(ValueError):
    """Sanitized Alibaba console quota-poll failure."""

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int],
        telemetry_class: str,
        attempt_count: int,
        retry_count: int,
        endpoint: str,
        mint_attempted: bool = False,
        mint_succeeded: bool = False,
        refresh_attempted: bool = False,
        refresh_succeeded: bool = False,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.telemetry_class = telemetry_class
        self.attempt_count = max(1, attempt_count)
        self.retry_count = max(0, retry_count)
        self.endpoint = endpoint
        self.mint_attempted = mint_attempted
        self.mint_succeeded = mint_succeeded
        self.refresh_attempted = refresh_attempted
        self.refresh_succeeded = refresh_succeeded


class AlibabaAuthError(ValueError):
    """Invalid or unavailable Alibaba RAM / console-token configuration."""


class SidecarAuthPathError(ValueError):
    """Sanitized sidecar auth-path configuration failure."""

    def __init__(self, message: str, *, telemetry_class: str = "auth") -> None:
        super().__init__(message)
        self.telemetry_class = telemetry_class


AlibabaWebAuthError = AlibabaAuthError


@dataclass
class AlibabaConsoleSession:
    """Process-lifetime in-memory RAM-minted console Bearer session."""

    credential_fingerprint: str
    access_token: Optional[str] = None


@dataclass
class AlibabaQuotaFetchState:
    """Mutable metadata for one bounded Alibaba endpoint fetch."""

    session: AlibabaConsoleSession
    attempt_count: int = 0
    retry_count: int = 0
    mint_attempted: bool = False
    mint_succeeded: bool = False
    refresh_attempted: bool = False
    refresh_succeeded: bool = False

    def error_metadata(self) -> Dict[str, Any]:
        return {
            "attempt_count": self.attempt_count,
            "retry_count": self.retry_count,
            "mint_attempted": self.mint_attempted,
            "mint_succeeded": self.mint_succeeded,
            "refresh_attempted": self.refresh_attempted,
            "refresh_succeeded": self.refresh_succeeded,
        }

    def result_metadata(self) -> Dict[str, Any]:
        return self.error_metadata()


GROK_BILLING_RATE_LIMIT_INSERT_SQL = """
WITH candidate AS (
    SELECT
        %s::timestamptz AS observed_at,
        %s::text AS client,
        %s::text AS client_version,
        %s::text AS account_hash,
        %s::text AS provider,
        %s::text AS model,
        %s::text AS quota_key,
        %s::text AS quota_period,
        %s::text AS quota_type,
        %s::timestamptz AS expected_reset_at,
        %s::double precision AS remaining_pct,
        %s::double precision AS quota_limit,
        %s::double precision AS quota_used,
        %s::double precision AS quota_remaining,
        %s::timestamptz AS billing_period_start_at,
        %s::timestamptz AS billing_period_end_at,
        %s::jsonb AS raw_provider_fields,
        %s::jsonb AS evidence,
        %s::text AS source,
        %s::text AS session_id,
        %s::text AS trace_id,
        %s::text AS litellm_call_id
),
locked AS (
    SELECT pg_advisory_xact_lock(
        hashtext(
            CONCAT_WS(
                '|',
                candidate.provider,
                COALESCE(candidate.client, '<null>'),
                COALESCE(candidate.account_hash, '<null>'),
                candidate.quota_key,
                COALESCE(candidate.source, '<null>')
            )
        )::bigint
    ) AS lock_acquired
    FROM candidate
)
INSERT INTO public.rate_limit_observations (
    observed_at,
    client,
    client_version,
    account_hash,
    provider,
    model,
    quota_key,
    quota_period,
    quota_type,
    expected_reset_at,
    remaining_pct,
    quota_limit,
    quota_used,
    quota_remaining,
    billing_period_start_at,
    billing_period_end_at,
    raw_provider_fields,
    evidence,
    source,
    session_id,
    trace_id,
    litellm_call_id
)
SELECT
    candidate.observed_at,
    candidate.client,
    candidate.client_version,
    candidate.account_hash,
    candidate.provider,
    candidate.model,
    candidate.quota_key,
    candidate.quota_period,
    candidate.quota_type,
    candidate.expected_reset_at,
    candidate.remaining_pct,
    candidate.quota_limit,
    candidate.quota_used,
    candidate.quota_remaining,
    candidate.billing_period_start_at,
    candidate.billing_period_end_at,
    COALESCE(candidate.raw_provider_fields, '{}'::jsonb),
    COALESCE(candidate.evidence, '{}'::jsonb),
    candidate.source,
    candidate.session_id,
    candidate.trace_id,
    candidate.litellm_call_id
FROM candidate
CROSS JOIN locked
WHERE NOT EXISTS (
    SELECT 1
    FROM (
        SELECT
            latest.model,
            latest.quota_period,
            latest.quota_type,
            latest.expected_reset_at,
            latest.remaining_pct,
            latest.quota_limit,
            latest.quota_used,
            latest.quota_remaining,
            latest.billing_period_start_at,
            latest.billing_period_end_at,
            latest.raw_provider_fields,
            latest.evidence
        FROM public.rate_limit_observations AS latest
        WHERE latest.provider = candidate.provider
          AND latest.quota_key = candidate.quota_key
          AND latest.client IS NOT DISTINCT FROM candidate.client
          AND latest.account_hash IS NOT DISTINCT FROM candidate.account_hash
          AND latest.source IS NOT DISTINCT FROM candidate.source
        ORDER BY latest.observed_at DESC, latest.id DESC
        LIMIT 1
    ) AS latest
    WHERE latest.model IS NOT DISTINCT FROM candidate.model
      AND latest.quota_period IS NOT DISTINCT FROM candidate.quota_period
      AND latest.quota_type IS NOT DISTINCT FROM candidate.quota_type
      AND (
          latest.expected_reset_at IS NOT DISTINCT FROM candidate.expected_reset_at
          OR (
              latest.expected_reset_at IS NOT NULL
              AND candidate.expected_reset_at IS NOT NULL
              AND ABS(EXTRACT(EPOCH FROM (candidate.expected_reset_at - latest.expected_reset_at))) < 900
          )
      )
      AND latest.remaining_pct IS NOT DISTINCT FROM candidate.remaining_pct
      AND latest.quota_limit IS NOT DISTINCT FROM candidate.quota_limit
      AND latest.quota_used IS NOT DISTINCT FROM candidate.quota_used
      AND latest.quota_remaining IS NOT DISTINCT FROM candidate.quota_remaining
      AND latest.billing_period_start_at IS NOT DISTINCT FROM candidate.billing_period_start_at
      AND latest.billing_period_end_at IS NOT DISTINCT FROM candidate.billing_period_end_at
      AND latest.raw_provider_fields IS NOT DISTINCT FROM COALESCE(candidate.raw_provider_fields, '{}'::jsonb)
      AND latest.evidence IS NOT DISTINCT FROM COALESCE(candidate.evidence, '{}'::jsonb)
)
"""

OBSERVABILITY_SESSION_HISTORY_ANOMALY_SQL = """
WITH recent_session_history AS (
    SELECT
        id,
        created_at,
        end_time,
        COALESCE(end_time, start_time, created_at) AS observed_at,
        litellm_call_id,
        session_id,
        trace_id,
        provider,
        model,
        inbound_model_alias,
        model_group,
        agent_name,
        agent_id,
        repository,
        client_name,
        client_version,
        call_type,
        input_tokens,
        output_tokens,
        total_tokens,
        cache_read_input_tokens,
        cache_creation_input_tokens,
        response_cost_usd,
        tool_call_count,
        git_commit_count,
        git_push_count,
        metadata
    FROM public.session_history
    WHERE COALESCE(end_time, start_time, created_at) >= (
        NOW() - (%s::double precision * INTERVAL '1 hour')
    )
),
tool_activity AS (
    SELECT
        litellm_call_id,
        COUNT(*)::int AS tool_activity_count,
        COALESCE(SUM(git_commit_count), 0)::int AS activity_git_commit_count,
        COALESCE(SUM(git_push_count), 0)::int AS activity_git_push_count,
        BOOL_OR(
            COALESCE(command_text, '') ~* '(^|[[:space:];|&])git[[:space:]]+commit([[:space:]]|$)'
        ) AS activity_git_commit_command,
        BOOL_OR(
            COALESCE(command_text, '') ~* '(^|[[:space:];|&])git[[:space:]]+push([[:space:]]|$)'
        ) AS activity_git_push_command
    FROM public.session_history_tool_activity
    WHERE created_at >= (NOW() - (%s::double precision * INTERVAL '1 hour'))
      AND litellm_call_id IS NOT NULL
    GROUP BY litellm_call_id
),
base AS (
    SELECT
        sh.*,
        COALESCE(ta.tool_activity_count, 0) AS tool_activity_count,
        COALESCE(ta.activity_git_commit_count, 0) AS activity_git_commit_count,
        COALESCE(ta.activity_git_push_count, 0) AS activity_git_push_count,
        COALESCE(ta.activity_git_commit_command, FALSE) AS activity_git_commit_command,
        COALESCE(ta.activity_git_push_command, FALSE) AS activity_git_push_command,
        COALESCE(
            sh.call_type IS NULL
            AND sh.end_time IS NULL
            AND COALESCE(sh.metadata ? 'wait_accounting', FALSE)
            AND COALESCE(sh.input_tokens, 0) = 0
            AND COALESCE(sh.output_tokens, 0) = 0
            AND COALESCE(sh.total_tokens, 0) = 0
            AND COALESCE(sh.cache_read_input_tokens, 0) = 0
            AND COALESCE(sh.cache_creation_input_tokens, 0) = 0
            AND COALESCE(sh.response_cost_usd, 0) = 0
            AND COALESCE(sh.tool_call_count, 0) = 0
            AND COALESCE(sh.git_commit_count, 0) = 0
            AND COALESCE(sh.git_push_count, 0) = 0
            AND COALESCE(ta.tool_activity_count, 0) = 0
            AND COALESCE(ta.activity_git_commit_count, 0) = 0
            AND COALESCE(ta.activity_git_push_count, 0) = 0,
            FALSE
        ) AS checkpoint_only,
        jsonb_strip_nulls(
            jsonb_build_object(
                'row_id', sh.id,
                'created_at', sh.created_at,
                'observed_at', sh.observed_at,
                'litellm_call_id', sh.litellm_call_id,
                'session_id', sh.session_id,
                'trace_id', sh.trace_id,
                'provider', sh.provider,
                'model', sh.model,
                'inbound_model_alias', sh.inbound_model_alias,
                'model_group', sh.model_group,
                'agent_name', sh.agent_name,
                'agent_id', sh.agent_id,
                'repository', sh.repository,
                'client_name', sh.client_name,
                'client_version', sh.client_version,
                'call_type', sh.call_type
            )
        ) AS sample_base,
        jsonb_strip_nulls(
            jsonb_build_object(
                'requested_model_alias', sh.metadata->>'requested_model_alias',
                'model_alias_label', sh.metadata->>'model_alias_label',
                'codex_auto_agent_alias', sh.metadata->>'codex_auto_agent_alias',
                'anthropic_auto_agent_alias', sh.metadata->>'anthropic_auto_agent_alias',
                'aawm_auto_agent_alias', sh.metadata->>'aawm_auto_agent_alias'
            )
        ) AS metadata_aliases
    FROM recent_session_history AS sh
    LEFT JOIN tool_activity AS ta
      ON ta.litellm_call_id = sh.litellm_call_id
),
null_repository_clusters AS (
    SELECT
        MAX(id) AS id,
        MAX(observed_at) AS observed_at,
        provider,
        model,
        inbound_model_alias,
        client_name,
        agent_name,
        COALESCE(metadata->>'repository_source', '') AS repository_source,
        COALESCE(metadata->>'tenant_id_source', '') AS tenant_id_source,
        COALESCE(
            metadata->>'repository_tenant_fallback_skipped',
            'false'
        ) AS repository_tenant_fallback_skipped,
        COUNT(*)::int AS cluster_row_count,
        MIN(observed_at) AS cluster_first_observed_at,
        MAX(observed_at) AS cluster_last_observed_at
    FROM base
    WHERE NULLIF(BTRIM(COALESCE(repository, '')), '') IS NULL
      AND COALESCE(metadata->>'session_history_reporting_excluded', 'false') <> 'true'
      AND COALESCE(metadata->>'session_history_repository_status', '') <> 'unresolved'
      AND COALESCE(metadata->>'session_history_repository_unresolved', 'false') <> 'true'
      AND NOT checkpoint_only
    GROUP BY
        provider,
        model,
        inbound_model_alias,
        client_name,
        agent_name,
        COALESCE(metadata->>'repository_source', ''),
        COALESCE(metadata->>'tenant_id_source', ''),
        COALESCE(metadata->>'repository_tenant_fallback_skipped', 'false')
    HAVING COUNT(*) >= %s::int
),
anomalies AS (
    SELECT
        id,
        observed_at,
        'missing_provider' AS anomaly_class,
        'session_history.provider should be populated for non-excluded usage rows' AS expected,
        sample_base || jsonb_build_object(
            'observed',
            jsonb_build_object('provider', provider)
        ) AS sample,
        1 AS row_weight
    FROM base
    WHERE NULLIF(BTRIM(COALESCE(provider, '')), '') IS NULL
      AND COALESCE(metadata->>'session_history_reporting_excluded', 'false') <> 'true'
      AND NOT checkpoint_only

    UNION ALL

    SELECT
        id,
        observed_at,
        'missing_model' AS anomaly_class,
        'session_history.model should be populated for persisted rows' AS expected,
        sample_base || jsonb_build_object(
            'observed',
            jsonb_build_object('model', model)
        ) AS sample,
        1 AS row_weight
    FROM base
    WHERE NULLIF(BTRIM(COALESCE(model, '')), '') IS NULL

    UNION ALL

    SELECT
        id,
        observed_at,
        'missing_repository_for_agent_context' AS anomaly_class,
        'TUI agent traffic with agent or AAWM alias context should include repository when derivable' AS expected,
        sample_base || jsonb_build_object(
            'observed',
            jsonb_build_object(
                'repository', repository,
                'client_name', client_name,
                'agent_name', agent_name,
                'agent_id', agent_id,
                'inbound_model_alias', inbound_model_alias
            )
        ) AS sample,
        1 AS row_weight
    FROM base
    WHERE NULLIF(BTRIM(COALESCE(repository, '')), '') IS NULL
      AND LOWER(COALESCE(client_name, '')) ~ '^(claude|codex|grok)'
      AND (
          NULLIF(BTRIM(COALESCE(agent_name, '')), '') IS NOT NULL
          OR NULLIF(BTRIM(COALESCE(agent_id, '')), '') IS NOT NULL
          OR LEFT(COALESCE(inbound_model_alias, ''), 5) = 'aawm-'
      )
      AND COALESCE(metadata->>'session_history_reporting_excluded', 'false') <> 'true'
      AND COALESCE(metadata->>'session_history_repository_status', '') <> 'unresolved'
      AND COALESCE(metadata->>'session_history_repository_unresolved', 'false') <> 'true'
      AND NOT checkpoint_only
      AND NOT (
          COALESCE(metadata->>'tenant_id_source', '') = 'repository_untrusted'
          AND COALESCE(
              metadata->>'repository_tenant_fallback_skipped',
              'false'
          ) = 'true'
      )
      AND NOT (
          LOWER(COALESCE(provider, '')) = 'xai'
          AND LOWER(COALESCE(client_name, '')) = 'grok-build'
          AND LOWER(COALESCE(metadata->>'passthrough_route_family', '')) = 'grok_cli_chat_proxy'
          AND LEFT(COALESCE(inbound_model_alias, ''), 5) <> 'aawm-'
          AND NULLIF(BTRIM(COALESCE(agent_name, '')), '') IS NULL
          AND (
              LOWER(COALESCE(metadata->>'client_user_agent', '')) LIKE 'grok-pager/%%'
              OR LOWER(COALESCE(metadata->>'client_user_agent', '')) LIKE 'grok-shell/%%'
              OR LOWER(COALESCE(metadata->>'client_user_agent', '')) LIKE '%% grok-shell/%%'
          )
      )

    UNION ALL

    SELECT
        clusters.id,
        clusters.observed_at,
        'large_null_repository_cluster' AS anomaly_class,
        'large groups of non-excluded session_history rows rendered as unknown repository should be surfaced and classified' AS expected,
        jsonb_strip_nulls(
            jsonb_build_object(
                'row_id', clusters.id,
                'observed_at', clusters.observed_at,
                'provider', clusters.provider,
                'model', clusters.model,
                'inbound_model_alias', clusters.inbound_model_alias,
                'client_name', clusters.client_name,
                'agent_name', clusters.agent_name,
                'repository', NULL,
                'observed',
                jsonb_build_object(
                    'repository', NULL,
                    'rendered_repository', 'unknown',
                    'cluster_row_count', clusters.cluster_row_count,
                    'cluster_first_observed_at', clusters.cluster_first_observed_at,
                    'cluster_last_observed_at', clusters.cluster_last_observed_at,
                    'repository_source', NULLIF(clusters.repository_source, ''),
                    'tenant_id_source', NULLIF(clusters.tenant_id_source, ''),
                    'repository_tenant_fallback_skipped',
                    clusters.repository_tenant_fallback_skipped
                )
            )
        ) AS sample,
        clusters.cluster_row_count AS row_weight
    FROM null_repository_clusters AS clusters

    UNION ALL

    SELECT
        id,
        observed_at,
        'alias_metadata_not_promoted' AS anomaly_class,
        'inbound_model_alias should be populated when alias metadata is present' AS expected,
        sample_base || jsonb_build_object(
            'observed',
            jsonb_build_object(
                'inbound_model_alias', inbound_model_alias,
                'metadata_aliases', metadata_aliases
            )
        ) AS sample,
        1 AS row_weight
    FROM base
    WHERE NULLIF(BTRIM(COALESCE(inbound_model_alias, '')), '') IS NULL
      AND metadata ?| ARRAY[
          'requested_model_alias',
          'model_alias_label',
          'codex_auto_agent_alias',
          'anthropic_auto_agent_alias',
          'aawm_auto_agent_alias'
      ]

    UNION ALL

    SELECT
        id,
        observed_at,
        'negative_token_or_cost_value' AS anomaly_class,
        'token and cost values should not be negative' AS expected,
        sample_base || jsonb_build_object(
            'observed',
            jsonb_build_object(
                'input_tokens', input_tokens,
                'output_tokens', output_tokens,
                'total_tokens', total_tokens,
                'cache_read_input_tokens', cache_read_input_tokens,
                'cache_creation_input_tokens', cache_creation_input_tokens,
                'response_cost_usd', response_cost_usd
            )
        ) AS sample,
        1 AS row_weight
    FROM base
    WHERE input_tokens < 0
       OR output_tokens < 0
       OR total_tokens < 0
       OR cache_read_input_tokens < 0
       OR cache_creation_input_tokens < 0
       OR response_cost_usd < 0

    UNION ALL

    SELECT
        id,
        observed_at,
        'token_total_less_than_parts' AS anomaly_class,
        'total_tokens should be at least input_tokens + output_tokens when all are reported' AS expected,
        sample_base || jsonb_build_object(
            'observed',
            jsonb_build_object(
                'input_tokens', input_tokens,
                'output_tokens', output_tokens,
                'total_tokens', total_tokens
            )
        ) AS sample,
        1 AS row_weight
    FROM base
    WHERE total_tokens > 0
      AND input_tokens >= 0
      AND output_tokens >= 0
      AND (input_tokens + output_tokens) > total_tokens

    UNION ALL

    SELECT
        id,
        observed_at,
        'tool_activity_not_reflected_on_session_history' AS anomaly_class,
        'session_history.tool_call_count should reflect persisted tool activity for the same LiteLLM call' AS expected,
        sample_base || jsonb_build_object(
            'observed',
            jsonb_build_object(
                'tool_call_count', tool_call_count,
                'tool_activity_count', tool_activity_count
            )
        ) AS sample,
        1 AS row_weight
    FROM base
    WHERE tool_activity_count > 0
      AND tool_call_count < tool_activity_count

    UNION ALL

    SELECT
        id,
        observed_at,
        'git_commit_activity_not_reflected' AS anomaly_class,
        'session_history.git_commit_count should reflect git commit tool activity' AS expected,
        sample_base || jsonb_build_object(
            'observed',
            jsonb_build_object(
                'git_commit_count', git_commit_count,
                'activity_git_commit_count', activity_git_commit_count,
                'activity_git_commit_command', activity_git_commit_command
            )
        ) AS sample,
        1 AS row_weight
    FROM base
    WHERE git_commit_count = 0
      AND activity_git_commit_count > 0

    UNION ALL

    SELECT
        id,
        observed_at,
        'git_push_activity_not_reflected' AS anomaly_class,
        'session_history.git_push_count should reflect git push tool activity' AS expected,
        sample_base || jsonb_build_object(
            'observed',
            jsonb_build_object(
                'git_push_count', git_push_count,
                'activity_git_push_count', activity_git_push_count,
                'activity_git_push_command', activity_git_push_command
            )
        ) AS sample,
        1 AS row_weight
    FROM base
    WHERE git_push_count = 0
      AND activity_git_push_count > 0
),
ranked AS (
    SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY anomaly_class
            ORDER BY observed_at DESC, id DESC
        ) AS sample_rank
    FROM anomalies
)
SELECT
    anomaly_class,
    expected,
    SUM(row_weight)::int AS row_count,
    COALESCE(
        jsonb_agg(sample ORDER BY observed_at DESC, id DESC)
        FILTER (WHERE sample_rank <= %s::int),
        '[]'::jsonb
    ) AS examples
FROM ranked
GROUP BY anomaly_class, expected
ORDER BY row_count DESC, anomaly_class
"""

OBSERVABILITY_RATE_LIMIT_ANOMALY_SQL = """
WITH latest_observations AS (
    SELECT DISTINCT ON (
        provider,
        COALESCE(model, ''),
        quota_key,
        COALESCE(account_hash, ''),
        COALESCE(client, '')
    )
        id,
        observed_at,
        client,
        client_version,
        account_hash,
        provider,
        model,
        quota_key,
        quota_period,
        quota_type,
        expected_reset_at,
        source,
        session_id,
        trace_id,
        litellm_call_id
    FROM public.rate_limit_observations
    WHERE expected_reset_at IS NOT NULL
      AND observed_at >= (
          NOW() - (%s::double precision * INTERVAL '1 hour')
      )
      AND account_hash IS NULL
    ORDER BY
        provider,
        COALESCE(model, ''),
        quota_key,
        COALESCE(account_hash, ''),
        COALESCE(client, ''),
        observed_at DESC,
        id DESC
),
recent_traffic AS (
    SELECT
        provider,
        model,
        model_group,
        inbound_model_alias,
        MAX(COALESCE(end_time, start_time, created_at)) AS last_traffic_at,
        COUNT(*)::int AS traffic_count
    FROM public.session_history
    WHERE COALESCE(end_time, start_time, created_at) >= (
        NOW() - (%s::double precision * INTERVAL '1 hour')
    )
      AND NULLIF(BTRIM(COALESCE(provider, '')), '') IS NOT NULL
    GROUP BY provider, model, model_group, inbound_model_alias
),
matched AS (
    SELECT
        latest.id,
        latest.observed_at,
        latest.client,
        latest.client_version,
        latest.account_hash,
        latest.provider,
        latest.model,
        latest.quota_key,
        latest.quota_period,
        latest.quota_type,
        latest.expected_reset_at,
        latest.source,
        latest.session_id,
        latest.trace_id,
        latest.litellm_call_id,
        SUM(traffic.traffic_count)::int AS recent_traffic_count,
        MAX(traffic.last_traffic_at) AS last_traffic_at
    FROM latest_observations AS latest
    JOIN recent_traffic AS traffic
      ON LOWER(traffic.provider) = LOWER(latest.provider)
     AND (
          latest.model IS NULL
          OR LOWER(latest.model) = LOWER(traffic.model)
          OR LOWER(latest.model) = LOWER(traffic.model_group)
          OR LOWER(latest.model) = LOWER(traffic.inbound_model_alias)
      )
    WHERE latest.expected_reset_at < NOW()
      AND traffic.last_traffic_at > latest.expected_reset_at
    GROUP BY
        latest.id,
        latest.observed_at,
        latest.client,
        latest.client_version,
        latest.account_hash,
        latest.provider,
        latest.model,
        latest.quota_key,
        latest.quota_period,
        latest.quota_type,
        latest.expected_reset_at,
        latest.source,
        latest.session_id,
        latest.trace_id,
        latest.litellm_call_id
),
ranked AS (
    SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY provider, COALESCE(model, ''), quota_key
            ORDER BY last_traffic_at DESC, id DESC
        ) AS sample_rank
    FROM matched
)
SELECT
    'stale_rate_limit_reset_with_recent_traffic' AS anomaly_class,
    'active rate-limit reset timestamps should be in the future when matching provider/model traffic continues' AS expected,
    COUNT(*)::int AS row_count,
    COALESCE(
        jsonb_agg(
            jsonb_strip_nulls(
                jsonb_build_object(
                    'rate_limit_observation_id', id,
                    'observed_at', observed_at,
                    'client', client,
                    'client_version', client_version,
                    'account_hash', account_hash,
                    'provider', provider,
                    'model', model,
                    'quota_key', quota_key,
                    'quota_period', quota_period,
                    'quota_type', quota_type,
                    'expected_reset_at', expected_reset_at,
                    'last_traffic_at', last_traffic_at,
                    'recent_traffic_count', recent_traffic_count,
                    'source', source,
                    'session_id', session_id,
                    'trace_id', trace_id,
                    'litellm_call_id', litellm_call_id
                )
            )
            ORDER BY last_traffic_at DESC, id DESC
        ) FILTER (WHERE sample_rank <= %s::int),
        '[]'::jsonb
    ) AS examples
FROM ranked
"""


@dataclass(frozen=True)
class ChatGPTConversationInitAccountBinding:
    """Browser and credential binding for one Codex OAuth inventory label."""

    cdp_endpoint: Optional[str] = None
    page_target_id: Optional[str] = None
    oracle_profile_path: Optional[str] = None
    oracle_profile_directory: Optional[str] = None
    auth_file_path: Optional[str] = None


@dataclass(frozen=True)
class ChatGPTConversationInitResolvedBinding:
    """Runtime CDP target binding used by the existing collector."""

    cdp_endpoint: str
    page_target_id: str
    lifecycle_capability: Optional[NativeHistoryLifecycleCapability] = dataclass_field(
        default=None,
        repr=False,
        compare=False,
    )


@dataclass(frozen=True)
class ProviderStatusLoopConfig:
    apply: bool
    dsn: Optional[str]
    environment: str
    interval_seconds: float
    timeout: float
    ping_count: int
    ping_timeout: int
    skip_icmp: bool
    once: bool
    setup_schema: bool
    db_lock_timeout_ms: int
    db_statement_timeout_ms: int
    schema_dsn: Optional[str] = None
    codex_quota_dsn: Optional[str] = None
    require_pgbouncer: bool = False
    grok_oidc_refresh_enabled: bool = False
    grok_oidc_auth_file: str = DEFAULT_GROK_OIDC_AUTH_FILE
    grok_oidc_auth_file_source: str = "default"
    grok_oidc_lock_file: str = DEFAULT_GROK_OIDC_LOCK_FILE
    grok_oidc_refresh_interval_seconds: float = DEFAULT_GROK_OIDC_REFRESH_INTERVAL_SECONDS
    grok_oidc_refresh_buffer_seconds: int = grok_oidc_refresh.DEFAULT_GROK_OIDC_REFRESH_BUFFER_SECONDS
    grok_oidc_force_refresh: bool = False
    grok_oidc_http_timeout_seconds: float = DEFAULT_GROK_OIDC_HTTP_TIMEOUT_SECONDS
    codex_oauth_refresh_enabled: bool = False
    codex_oauth_inventory: Optional[CodexOAuthInventory] = None
    codex_auth_file: str = DEFAULT_CODEX_AUTH_FILE
    codex_auth_file_source: str = "default"
    codex_lock_file: str = DEFAULT_CODEX_LOCK_FILE
    codex_refresh_interval_seconds: float = DEFAULT_CODEX_OAUTH_REFRESH_INTERVAL_SECONDS
    codex_refresh_buffer_seconds: int = codex_oauth_refresh.DEFAULT_CODEX_REFRESH_BUFFER_SECONDS
    codex_force_refresh: bool = False
    codex_http_timeout_seconds: float = DEFAULT_CODEX_OAUTH_HTTP_TIMEOUT_SECONDS
    xai_oauth_refresh_enabled: bool = False
    xai_oauth_auth_file: str = DEFAULT_XAI_OAUTH_AUTH_FILE
    xai_oauth_auth_file_source: str = "default"
    xai_oauth_lock_file: str = DEFAULT_XAI_OAUTH_LOCK_FILE
    xai_oauth_scope: str = xai_oauth_refresh.DEFAULT_XAI_OAUTH_SCOPE
    xai_oauth_scope_source: str = "default"
    xai_oauth_refresh_interval_seconds: float = DEFAULT_XAI_OAUTH_REFRESH_INTERVAL_SECONDS
    xai_oauth_refresh_buffer_seconds: int = xai_oauth_refresh.DEFAULT_XAI_OAUTH_REFRESH_BUFFER_SECONDS
    xai_oauth_force_refresh: bool = False
    xai_oauth_http_timeout_seconds: float = DEFAULT_XAI_OAUTH_HTTP_TIMEOUT_SECONDS
    kimi_oauth_refresh_enabled: bool = False
    kimi_oauth_auth_file: str = DEFAULT_KIMI_OAUTH_AUTH_FILE
    kimi_oauth_auth_file_source: str = "default"
    kimi_oauth_lock_file: str = DEFAULT_KIMI_OAUTH_LOCK_FILE
    kimi_oauth_refresh_interval_seconds: float = DEFAULT_KIMI_OAUTH_REFRESH_INTERVAL_SECONDS
    kimi_oauth_force_refresh: bool = False
    kimi_oauth_http_timeout_seconds: float = DEFAULT_KIMI_OAUTH_HTTP_TIMEOUT_SECONDS
    nous_oauth_refresh_enabled: bool = False
    nous_oauth_auth_file: str = DEFAULT_NOUS_OAUTH_AUTH_FILE
    nous_oauth_auth_file_source: str = "default"
    nous_oauth_lock_file: str = DEFAULT_NOUS_OAUTH_LOCK_FILE
    nous_oauth_refresh_interval_seconds: float = DEFAULT_NOUS_OAUTH_REFRESH_INTERVAL_SECONDS
    nous_oauth_refresh_buffer_seconds: int = nous_oauth_refresh.DEFAULT_NOUS_OAUTH_REFRESH_BUFFER_SECONDS
    nous_oauth_force_refresh: bool = False
    nous_oauth_http_timeout_seconds: float = DEFAULT_NOUS_OAUTH_HTTP_TIMEOUT_SECONDS
    cursor_agent_auth_refresh_enabled: bool = False
    cursor_agent_auth_file: str = cursor_agent_auth_refresh.DEFAULT_CURSOR_AGENT_AUTH_FILE
    cursor_agent_auth_file_source: str = "default"
    cursor_agent_auth_lock_file: str = cursor_agent_auth_refresh.DEFAULT_CURSOR_AGENT_AUTH_LOCK_FILE
    cursor_agent_auth_refresh_interval_seconds: float = DEFAULT_CURSOR_AGENT_AUTH_REFRESH_INTERVAL_SECONDS
    cursor_agent_auth_refresh_buffer_seconds: int = DEFAULT_CURSOR_AGENT_AUTH_REFRESH_BUFFER_SECONDS
    cursor_agent_auth_force_refresh: bool = False
    cursor_agent_auth_http_timeout_seconds: float = DEFAULT_CURSOR_AGENT_AUTH_HTTP_TIMEOUT_SECONDS
    provider_auth_health_poll_enabled: bool = DEFAULT_PROVIDER_AUTH_HEALTH_POLL_ENABLED
    provider_auth_health_poll_interval_seconds: float = DEFAULT_PROVIDER_AUTH_HEALTH_POLL_INTERVAL_SECONDS
    kimi_usage_poll_enabled: bool = DEFAULT_KIMI_USAGE_POLL_ENABLED
    kimi_usage_poll_interval_seconds: float = DEFAULT_KIMI_USAGE_POLL_INTERVAL_SECONDS
    kimi_usage_poll_http_timeout_seconds: float = DEFAULT_KIMI_USAGE_POLL_HTTP_TIMEOUT_SECONDS
    zai_coding_plan_quota_poll_enabled: bool = False
    zai_coding_plan_quota_poll_interval_seconds: float = DEFAULT_ZAI_CODING_PLAN_QUOTA_POLL_INTERVAL_SECONDS
    zai_coding_plan_quota_poll_http_timeout_seconds: float = DEFAULT_ZAI_CODING_PLAN_QUOTA_POLL_HTTP_TIMEOUT_SECONDS
    zai_coding_plan_quota_url: str = DEFAULT_ZAI_CODING_PLAN_QUOTA_URL
    zai_coding_plan_subscription_url: str = DEFAULT_ZAI_CODING_PLAN_SUBSCRIPTION_URL
    alibaba_quota_poll_enabled: bool = DEFAULT_ALIBABA_QUOTA_POLL_ENABLED
    alibaba_quota_poll_interval_seconds: float = DEFAULT_ALIBABA_QUOTA_POLL_INTERVAL_SECONDS
    alibaba_subscription_poll_interval_seconds: float = DEFAULT_ALIBABA_SUBSCRIPTION_POLL_INTERVAL_SECONDS
    alibaba_quota_poll_http_timeout_seconds: float = DEFAULT_ALIBABA_QUOTA_POLL_HTTP_TIMEOUT_SECONDS
    alibaba_quota_gateway_url: str = DEFAULT_ALIBABA_QUOTA_GATEWAY_URL
    alibaba_quota_poll_max_attempts: int = DEFAULT_ALIBABA_QUOTA_POLL_MAX_ATTEMPTS
    alibaba_quota_poll_retry_backoff_seconds: float = DEFAULT_ALIBABA_QUOTA_POLL_RETRY_BACKOFF_SECONDS
    grok_billing_poll_enabled: bool = DEFAULT_GROK_BILLING_POLL_ENABLED
    grok_billing_poll_interval_seconds: float = DEFAULT_GROK_BILLING_POLL_INTERVAL_SECONDS
    grok_billing_poll_http_timeout_seconds: float = DEFAULT_GROK_BILLING_POLL_HTTP_TIMEOUT_SECONDS
    cursor_agent_usage_poll_enabled: bool = DEFAULT_CURSOR_AGENT_USAGE_POLL_ENABLED
    cursor_agent_usage_poll_interval_seconds: float = DEFAULT_CURSOR_AGENT_USAGE_POLL_INTERVAL_SECONDS
    cursor_agent_usage_poll_http_timeout_seconds: float = DEFAULT_CURSOR_AGENT_USAGE_POLL_HTTP_TIMEOUT_SECONDS
    cursor_agent_usage_dashboard_url: str = DEFAULT_CURSOR_AGENT_USAGE_DASHBOARD_URL
    chatgpt_conversation_init_poll_enabled: bool = DEFAULT_CHATGPT_CONVERSATION_INIT_POLL_ENABLED
    chatgpt_conversation_init_poll_interval_seconds: float = DEFAULT_CHATGPT_CONVERSATION_INIT_POLL_INTERVAL_SECONDS
    chatgpt_conversation_init_source_path: str = DEFAULT_CHATGPT_CONVERSATION_INIT_SOURCE_PATH
    chatgpt_conversation_init_url: str = DEFAULT_CHATGPT_CONVERSATION_INIT_URL
    chatgpt_conversation_init_account_bindings: Optional[Dict[str, "ChatGPTConversationInitAccountBinding"]] = None
    chatgpt_native_history_probe_account_label: Optional[str] = None
    chatgpt_native_history_probe_cooldown_cleared: bool = False
    grok_billing_url: str = DEFAULT_GROK_BILLING_URL
    grok_billing_client_version: Optional[str] = None
    grok_billing_client_version_source: Optional[str] = None
    grok_billing_client_identifier: str = DEFAULT_GROK_BILLING_CLIENT_IDENTIFIER
    grok_billing_xai_token_auth: str = DEFAULT_GROK_BILLING_XAI_TOKEN_AUTH
    grok_billing_model: str = DEFAULT_GROK_BILLING_MODEL
    grok_billing_http_method: str = DEFAULT_GROK_BILLING_HTTP_METHOD
    grok_billing_include_model_override: bool = True
    grok_billing_poll_max_attempts: int = DEFAULT_GROK_BILLING_POLL_MAX_ATTEMPTS
    grok_billing_poll_retry_backoff_seconds: float = DEFAULT_GROK_BILLING_POLL_RETRY_BACKOFF_SECONDS
    xai_reset_poll_enabled: bool = DEFAULT_XAI_RESET_POLL_ENABLED
    xai_reset_poll_interval_seconds: float = DEFAULT_XAI_RESET_POLL_INTERVAL_SECONDS
    xai_reset_poll_http_timeout_seconds: float = DEFAULT_XAI_RESET_POLL_HTTP_TIMEOUT_SECONDS
    xai_reset_poll_url: str = DEFAULT_XAI_RESET_POLL_URL
    xai_reset_poll_max_attempts: int = XAI_RESET_POLL_ATTEMPTS
    xai_reset_poll_retry_backoff_seconds: float = XAI_RESET_POLL_BACKOFF_SECONDS
    codex_reset_credit_poll_enabled: bool = DEFAULT_CODEX_RESET_CREDIT_POLL_ENABLED
    codex_reset_credit_poll_interval_seconds: float = DEFAULT_CODEX_RESET_CREDIT_POLL_INTERVAL_SECONDS
    codex_reset_credit_poll_http_timeout_seconds: float = DEFAULT_CODEX_RESET_CREDIT_POLL_HTTP_TIMEOUT_SECONDS
    codex_usage_url: str = DEFAULT_CODEX_USAGE_URL
    codex_reset_credit_poll_max_attempts: int = DEFAULT_CODEX_RESET_CREDIT_POLL_MAX_ATTEMPTS
    codex_reset_credit_poll_retry_backoff_seconds: float = DEFAULT_CODEX_RESET_CREDIT_POLL_RETRY_BACKOFF_SECONDS
    observability_anomaly_scan_enabled: bool = DEFAULT_OBSERVABILITY_ANOMALY_SCAN_ENABLED
    observability_anomaly_scan_interval_seconds: float = DEFAULT_OBSERVABILITY_ANOMALY_SCAN_INTERVAL_SECONDS
    observability_anomaly_scan_lookback_hours: float = DEFAULT_OBSERVABILITY_ANOMALY_SCAN_LOOKBACK_HOURS
    observability_anomaly_scan_statement_timeout_ms: int = DEFAULT_OBSERVABILITY_ANOMALY_SCAN_STATEMENT_TIMEOUT_MS
    observability_anomaly_scan_error_log_dir: str = DEFAULT_OBSERVABILITY_ANOMALY_SCAN_ERROR_LOG_DIR

    @classmethod
    def from_env(cls, argv: Optional[Sequence[str]] = None) -> "ProviderStatusLoopConfig":
        return parse_config([] if argv is None else list(argv))


@dataclass
class SidecarTaskState:
    next_generic_cycle_due_monotonic: Optional[float] = None
    codex_rejection_listeners: Dict[socket.socket, tuple[CodexOAuthCredentialRecord, int]] = dataclass_field(
        default_factory=dict, repr=False
    )
    codex_oauth_inventory_last_observation_monotonic: Optional[float] = None
    grok_oidc_refresh_schedule: "OAuthRefreshScheduleState" = dataclass_field(
        default_factory=lambda: OAuthRefreshScheduleState()
    )
    codex_oauth_refresh_schedule_by_label: Dict[str, "OAuthRefreshScheduleState"] = dataclass_field(
        default_factory=dict
    )
    xai_oauth_refresh_schedule: "OAuthRefreshScheduleState" = dataclass_field(
        default_factory=lambda: OAuthRefreshScheduleState()
    )
    kimi_oauth_refresh_schedule: "OAuthRefreshScheduleState" = dataclass_field(
        default_factory=lambda: OAuthRefreshScheduleState()
    )
    nous_oauth_refresh_schedule: "OAuthRefreshScheduleState" = dataclass_field(
        default_factory=lambda: OAuthRefreshScheduleState()
    )
    cursor_agent_auth_refresh_schedule: "OAuthRefreshScheduleState" = dataclass_field(
        default_factory=lambda: OAuthRefreshScheduleState()
    )
    grok_oidc_last_attempt_monotonic: Optional[float] = None
    codex_oauth_last_attempt_monotonic_by_label: Dict[str, float] = dataclass_field(default_factory=dict)
    codex_oauth_usable_by_label: Dict[str, bool] = dataclass_field(default_factory=dict)
    codex_oauth_status_by_label: Dict[str, str] = dataclass_field(default_factory=dict)
    xai_oauth_last_attempt_monotonic: Optional[float] = None
    kimi_oauth_last_attempt_monotonic: Optional[float] = None
    nous_oauth_last_attempt_monotonic: Optional[float] = None
    cursor_agent_auth_last_attempt_monotonic: Optional[float] = None
    provider_auth_health_poll_last_attempt_monotonic: Optional[float] = None
    kimi_usage_last_attempt_monotonic: Optional[float] = None
    kimi_usage_refresh_pending: bool = False
    zai_coding_plan_quota_last_attempt_monotonic: Optional[float] = None
    alibaba_quota_last_attempt_monotonic: Optional[float] = None
    alibaba_subscription_last_attempt_monotonic: Optional[float] = None
    alibaba_subscription_payload: Optional[Dict[str, Any]] = None
    alibaba_reset_card_last_success_at: Optional[datetime] = None
    alibaba_auth_fingerprint: Optional[str] = None
    alibaba_access_token: Optional[str] = None
    alibaba_console_session: Optional[AlibabaConsoleSession] = None
    grok_billing_last_attempt_monotonic: Optional[float] = None
    xai_reset_poll_last_attempt_monotonic: Optional[float] = None
    cursor_agent_usage_last_attempt_monotonic: Optional[float] = None
    chatgpt_conversation_init_last_attempt_monotonic: Optional[float] = None
    chatgpt_conversation_init_cooldown_until_monotonic_by_session: Dict[str, float] = dataclass_field(
        default_factory=dict
    )
    codex_reset_credit_last_attempt_monotonic_by_label: Dict[str, float] = dataclass_field(default_factory=dict)
    codex_quota_usable_by_label: Dict[str, bool] = dataclass_field(default_factory=dict)
    codex_quota_status_by_label: Dict[str, str] = dataclass_field(default_factory=dict)
    codex_auth_health_last_attempt_monotonic_by_label: Dict[str, float] = dataclass_field(default_factory=dict)
    codex_auth_health_usable_by_label: Dict[str, bool] = dataclass_field(default_factory=dict)
    codex_auth_health_status_by_label: Dict[str, str] = dataclass_field(default_factory=dict)
    observability_anomaly_scan_last_attempt_monotonic: Optional[float] = None
    optional_poll_futures: Dict[str, Future[Any]] = dataclass_field(default_factory=dict)
    pending_chatgpt_oracle_browser_owners: Dict[str, Any] = dataclass_field(default_factory=dict)
    pending_chatgpt_oracle_browser_owners_lock: Any = dataclass_field(
        default_factory=threading.RLock,
        repr=False,
    )
    chatgpt_oracle_browser_owners_stopping: bool = False
    chatgpt_native_history_probe_operation_deadline: Optional[float] = None
    chatgpt_oracle_browser_shutdown_deadline: Optional[float] = None
    chatgpt_oracle_browser_owners_admission: Any = dataclass_field(
        default=None,
        repr=False,
        compare=False,
    )


def _admit_sidecar_task_state(state: SidecarTaskState) -> None:
    """Admit only the state owned by the foreground sidecar lifecycle."""
    global _ACTIVE_SIDECAR_TASK_STATE
    with _SIDECAR_STATE_ADMISSION_LOCK:
        if _ACTIVE_SIDECAR_TASK_STATE is not None and _ACTIVE_SIDECAR_TASK_STATE is not state:
            raise RuntimeError("Another sidecar task state is already active.")
        state.chatgpt_oracle_browser_owners_admission = _SIDECAR_STATE_ADMISSION_TOKEN
        _ACTIVE_SIDECAR_TASK_STATE = state


def _sidecar_task_state_is_admitted(state: Any) -> bool:
    with _SIDECAR_STATE_ADMISSION_LOCK:
        return bool(
            isinstance(state, SidecarTaskState)
            and state is _ACTIVE_SIDECAR_TASK_STATE
            and state.chatgpt_oracle_browser_owners_admission is _SIDECAR_STATE_ADMISSION_TOKEN
        )


def _release_sidecar_task_state(state: SidecarTaskState) -> None:
    global _ACTIVE_SIDECAR_TASK_STATE
    for listener, (record, inode) in state.codex_rejection_listeners.items():
        path = codex_oauth_refresh_socket_path(record)
        try:
            if path.lstat().st_ino == inode:
                path.unlink()
        except OSError:
            pass
        listener.close()
    state.codex_rejection_listeners.clear()
    with _SIDECAR_STATE_ADMISSION_LOCK:
        if _ACTIVE_SIDECAR_TASK_STATE is state:
            _ACTIVE_SIDECAR_TASK_STATE = None
        state.chatgpt_oracle_browser_owners_admission = None


@dataclass
class _CodexOAuthSnapshotCycle:
    snapshots: Dict[
        CodexOAuthCredentialRecord,
        Union[CodexOAuthCredentialSnapshot, CodexOAuthCredentialError],
    ] = dataclass_field(default_factory=dict, repr=False)
    lock: Any = dataclass_field(default_factory=threading.Lock, repr=False)


_CODEX_OAUTH_SNAPSHOT_CYCLE: ContextVar[Optional[_CodexOAuthSnapshotCycle]] = ContextVar(
    "codex_oauth_snapshot_cycle", default=None
)


@contextmanager
def _codex_oauth_snapshot_cycle() -> Iterator[None]:
    token = _CODEX_OAUTH_SNAPSHOT_CYCLE.set(_CodexOAuthSnapshotCycle())
    try:
        yield
    finally:
        _CODEX_OAUTH_SNAPSHOT_CYCLE.reset(token)


def _get_sidecar_cycle_codex_snapshot(
    record: CodexOAuthCredentialRecord,
    *,
    recheck_generation: bool = False,
) -> CodexOAuthCredentialSnapshot:
    """Pin cycle facts; verify the descriptor again at refresh boundaries."""
    cycle = _CODEX_OAUTH_SNAPSHOT_CYCLE.get()
    if cycle is None:
        return load_codex_oauth_credential(record)
    with cycle.lock:
        snapshot = cycle.snapshots.get(record)
        if isinstance(snapshot, CodexOAuthCredentialError):
            raise snapshot
        if snapshot is not None and not recheck_generation:
            return snapshot
        try:
            snapshot = (
                read_codex_oauth_snapshot_sync(record, previous_snapshot=snapshot)
                if snapshot is not None
                else load_codex_oauth_credential(record)
            )
        except CodexOAuthCredentialError as exc:
            cycle.snapshots[record] = exc
            raise
        cycle.snapshots[record] = snapshot
        return snapshot


def _recheck_sidecar_cycle_codex_snapshot(
    record: CodexOAuthCredentialRecord,
) -> CodexOAuthCredentialSnapshot:
    return _get_sidecar_cycle_codex_snapshot(record, recheck_generation=True)


_OAUTH_TERMINAL_REFRESH_ERROR_CLASSES = frozenset({"invalid_grant", "refresh_token_reused"})


@dataclass
class OAuthRefreshScheduleState:
    """Sanitized scheduler evidence for one refreshable credential."""

    eligibility_checked_at: Optional[str] = None
    refresh_due_at: Optional[str] = None
    next_refresh_check_at: Optional[str] = None
    expires_at: Optional[str] = None
    last_actual_attempt_at: Optional[str] = None
    last_result_class: Optional[str] = None
    last_error_class: Optional[str] = None
    last_error_message: Optional[str] = None
    credential_health: Optional[str] = None
    usable: Optional[bool] = None
    credential_identity: Optional[str] = None
    credential_generation: Optional[str] = None
    actual_attempt_count: int = 0
    terminal_refresh_error_class: Optional[str] = None
    terminal_refresh_identity: Optional[str] = None


def _env_bool(name: str, default: bool) -> bool:
    raw_value = os.getenv(name)
    if raw_value is None or raw_value == "":
        return default

    value = raw_value.strip().lower()
    if value in TRUE_VALUES:
        return True
    if value in FALSE_VALUES:
        return False
    raise ValueError(f"{name} must be one of {sorted(TRUE_VALUES | FALSE_VALUES)}")


def _first_non_empty_env(*names: str) -> Optional[str]:
    for name in names:
        raw_value = os.getenv(name)
        if isinstance(raw_value, str) and raw_value.strip():
            return raw_value.strip()
    return None


def _maybe_reject_default_auth_source(source: str) -> None:
    """Refuse HOME/default sidecar paths when explicit auth paths are required.

    The raised message is path-sanitized: it must not include HOME or the
    default ``~/.grok`` / ``~/.kimi-code`` / ``~/.codex`` / ``~/.litellm/xai``
    fragments.
    """
    if source != "default":
        return
    if not _env_bool("AAWM_REQUIRE_EXPLICIT_AUTH_PATHS", False):
        return
    raise SidecarAuthPathError("Explicit sidecar auth path required (telemetry_class=auth)")


def _resolve_grok_sidecar_auth_file(
    explicit_auth_file: Optional[str],
) -> tuple[str, str]:
    resolution = resolve_grok_oidc_auth_path(
        explicit_auth_file,
        value_getter=os.getenv,
    )
    _maybe_reject_default_auth_source(resolution.source)
    return str(resolution.path), resolution.source


def _resolve_codex_sidecar_auth_file(
    explicit_auth_file: Optional[str],
) -> tuple[str, str]:
    explicit_value = (
        explicit_auth_file.strip() if isinstance(explicit_auth_file, str) and explicit_auth_file.strip() else None
    )

    aawm_auth_file = os.getenv("AAWM_CODEX_AUTH_FILE", "").strip()
    if aawm_auth_file:
        return str(Path(aawm_auth_file).expanduser()), "AAWM_CODEX_AUTH_FILE"

    if explicit_value and explicit_value != DEFAULT_CODEX_AUTH_FILE:
        return str(Path(explicit_value).expanduser()), "explicit"

    for env_name in CODEX_SIDECAR_AUTH_FILE_ENV_VARS:
        env_value = os.getenv(env_name, "").strip()
        if env_value:
            return str(Path(env_value).expanduser()), env_name

    for env_name in CODEX_SIDECAR_TOKEN_DIR_ENV_VARS:
        token_dir = os.getenv(env_name, "").strip()
        if token_dir:
            return str(Path(token_dir).expanduser() / "auth.json"), env_name

    _maybe_reject_default_auth_source("default")
    return DEFAULT_CODEX_AUTH_FILE, "default"


def _load_codex_inventory_for_config(
    *,
    refresh_enabled: bool,
    quota_poll_enabled: bool,
    health_poll_enabled: bool,
) -> Optional[CodexOAuthInventory]:
    if not refresh_enabled and not quota_poll_enabled and not health_poll_enabled:
        return None
    try:
        return load_codex_oauth_inventory()
    except CodexOAuthInventoryError:
        # Keep the sidecar alive long enough to publish an explicit
        # invalid/unconfigured inventory marker. Tasks that require the
        # inventory still fail closed when they run.
        return None


def _codex_oauth_inventory_is_configured() -> bool:
    return bool(os.getenv(CODEX_OAUTH_INVENTORY_ENV, "").strip())


def _resolve_codex_oauth_inventory(
    config: ProviderStatusLoopConfig,
) -> Optional[CodexOAuthInventory]:
    if config.codex_oauth_inventory is not None:
        return config.codex_oauth_inventory
    if _codex_oauth_inventory_is_configured():
        return load_codex_oauth_inventory()
    return None


def _require_codex_oauth_inventory(
    config: ProviderStatusLoopConfig,
) -> CodexOAuthInventory:
    inventory = _resolve_codex_oauth_inventory(config)
    if inventory is not None:
        return inventory
    return load_codex_oauth_inventory()


def _resolve_xai_oauth_sidecar_auth_file(
    explicit_auth_file: Optional[str],
) -> tuple[str, str]:
    resolution = resolve_xai_oauth_auth_path(
        explicit_auth_file,
        value_getter=os.getenv,
    )
    _maybe_reject_default_auth_source(resolution.source)
    return str(resolution.path), resolution.source


def _resolve_xai_oauth_sidecar_scope(
    explicit_scope: Optional[str],
) -> tuple[str, str]:
    resolution = resolve_xai_oauth_scope(
        explicit_scope,
        value_getter=os.getenv,
        env_names=XAI_OAUTH_SCOPE_ENV_VARS,
        default_scope=xai_oauth_refresh.DEFAULT_XAI_OAUTH_SCOPE,
    )
    return resolution.scope, resolution.source


def _resolve_xai_oauth_sidecar_lock_file(
    explicit_lock_file: Optional[str],
    auth_file: str,
) -> str:
    """Derive one default lock identity for each canonical auth file."""

    explicit_value = (
        explicit_lock_file.strip() if isinstance(explicit_lock_file, str) and explicit_lock_file.strip() else None
    )
    if explicit_value is None:
        configured_lock_file = os.getenv("AAWM_XAI_OAUTH_LOCK_FILE")
        if isinstance(configured_lock_file, str) and configured_lock_file.strip():
            explicit_value = configured_lock_file.strip()
    if explicit_value is not None:
        explicit_path = Path(explicit_value).expanduser()
        resolved_explicit_path = resolve_xai_oauth_lock_path(
            auth_file,
            explicit_path,
        )
        canonical_path = default_xai_oauth_lock_path(auth_file)
        default_lock_path = Path(DEFAULT_XAI_OAUTH_LOCK_FILE).expanduser().resolve(strict=False)
        if resolved_explicit_path == default_lock_path and canonical_path != default_lock_path:
            return str(canonical_path)
        return str(resolved_explicit_path)
    return str(resolve_xai_oauth_lock_path(auth_file))


def _resolve_kimi_oauth_sidecar_auth_file(
    explicit_auth_file: Optional[str],
) -> tuple[str, str]:
    explicit_value = (
        explicit_auth_file.strip() if isinstance(explicit_auth_file, str) and explicit_auth_file.strip() else None
    )
    if explicit_value == DEFAULT_KIMI_OAUTH_AUTH_FILE:
        explicit_value = None
    resolution = resolve_kimi_credential_path(explicit_value)
    _maybe_reject_default_auth_source(resolution.source)
    if resolution.source == "default":
        return DEFAULT_KIMI_OAUTH_AUTH_FILE, resolution.source
    return resolution.path, resolution.source


def _resolve_nous_oauth_sidecar_auth_file(
    explicit_auth_file: Optional[str],
) -> tuple[str, str]:
    """Resolve sidecar refresh and passive-health auth from one precedence."""

    path, source = nous_oauth_refresh.resolve_nous_oauth_auth_path(explicit_auth_file)
    _maybe_reject_default_auth_source(source)
    # Keep the portable default string in sidecar config. Refresh and passive
    # health expand it at use, which is the same file the request loader opens.
    if source == "default":
        return DEFAULT_NOUS_OAUTH_AUTH_FILE, source
    return path, source


def _resolve_cursor_agent_auth_file(
    explicit_auth_file: Optional[str],
) -> tuple[str, str]:
    explicit_value = (
        explicit_auth_file.strip() if isinstance(explicit_auth_file, str) and explicit_auth_file.strip() else None
    )

    aawm_auth_file = os.getenv(
        "AAWM_CURSOR_AGENT_AUTH_FILE",
        "",
    ).strip()
    if aawm_auth_file:
        return str(Path(aawm_auth_file).expanduser()), "AAWM_CURSOR_AGENT_AUTH_FILE"

    if explicit_value and explicit_value != (cursor_agent_auth_refresh.DEFAULT_CURSOR_AGENT_AUTH_FILE):
        return str(Path(explicit_value).expanduser()), "explicit"

    _maybe_reject_default_auth_source("default")
    return cursor_agent_auth_refresh.DEFAULT_CURSOR_AGENT_AUTH_FILE, "default"


def _grok_billing_cache_path_class() -> str:
    if grok_native_version_contract.GROK_VERSION_CACHE_PATH_ENV in os.environ:
        return "configured"
    return "default"


def _validate_grok_billing_client_version(
    value: str,
    *,
    source: str,
    source_metadata: Mapping[str, str],
) -> GrokBillingClientVersionResolution:
    try:
        grok_native_version_contract._validate_version_string(value)
    except grok_native_version_contract.GrokNativeVersionError as exc:
        raise GrokBillingClientVersionError(
            f"Grok billing client version from {source} is invalid: {exc}",
            source_metadata=source_metadata,
        ) from exc
    return GrokBillingClientVersionResolution(
        version=value,
        source=source_metadata["client_version_source"],
    )


def _resolve_grok_billing_client_version(
    config: ProviderStatusLoopConfig,
) -> GrokBillingClientVersionResolution:
    explicit_value = config.grok_billing_client_version
    if explicit_value is not None:
        explicit_source = "cli" if config.grok_billing_client_version_source == "cli" else "config"
        return _validate_grok_billing_client_version(
            explicit_value,
            source=explicit_source,
            source_metadata={"client_version_source": explicit_source},
        )

    for env_name in GROK_BILLING_CLIENT_VERSION_ENV_VARS:
        if env_name not in os.environ:
            continue
        return _validate_grok_billing_client_version(
            os.environ[env_name],
            source=env_name,
            source_metadata={"client_version_source": env_name},
        )

    cache_path_class = _grok_billing_cache_path_class()
    cache_source_metadata = {
        "client_version_source": "cache",
        "client_version_cache_path_class": cache_path_class,
    }
    try:
        record, metadata = grok_native_version_contract.resolve_grok_native_version()
    except grok_native_version_contract.GrokNativeVersionError as exc:
        raise GrokBillingClientVersionError(
            f"Grok billing client version cache resolution failed: {exc}",
            source_metadata=cache_source_metadata,
        ) from exc
    return GrokBillingClientVersionResolution(
        version=record.version,
        source="cache",
        cache_source=metadata.source,
        cache_path_class=cache_path_class,
    )


def _env_float(name: str, default: float) -> float:
    raw_value = os.getenv(name)
    if raw_value is None or raw_value == "":
        return default
    return float(raw_value)


def _env_int(name: str, default: int) -> int:
    raw_value = os.getenv(name)
    if raw_value is None or raw_value == "":
        return default
    return int(raw_value)


def _parse_chatgpt_conversation_init_account_bindings(
    raw_value: Optional[str],
) -> Optional[Dict[str, ChatGPTConversationInitAccountBinding]]:
    if raw_value is None:
        return None
    try:
        parsed = json.loads(str(raw_value))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"{CHATGPT_CONVERSATION_INIT_ACCOUNT_BINDINGS_ENV} must be valid JSON.") from exc
    if not isinstance(parsed, dict):
        raise SystemExit(
            f"{CHATGPT_CONVERSATION_INIT_ACCOUNT_BINDINGS_ENV} must be a JSON object "
            "keyed by Codex OAuth inventory label."
        )

    bindings: Dict[str, ChatGPTConversationInitAccountBinding] = {}
    allowed_fields = {
        "cdp_endpoint",
        "page_target_id",
        "oracle_profile_path",
        "oracle_profile_directory",
        "auth_file_path",
    }
    for raw_label, raw_binding in parsed.items():
        if not isinstance(raw_label, str) or not raw_label.strip():
            raise SystemExit(f"{CHATGPT_CONVERSATION_INIT_ACCOUNT_BINDINGS_ENV} labels must be " "non-empty strings.")
        label = raw_label.strip()
        if not isinstance(raw_binding, dict):
            raise SystemExit(f"{CHATGPT_CONVERSATION_INIT_ACCOUNT_BINDINGS_ENV} entry " f"'{label}' must be an object.")
        unknown_fields = set(raw_binding) - allowed_fields
        if unknown_fields:
            raise SystemExit(
                f"{CHATGPT_CONVERSATION_INIT_ACCOUNT_BINDINGS_ENV} entry " f"'{label}' has unsupported fields."
            )
        cdp_endpoint = raw_binding.get("cdp_endpoint")
        page_target_id = raw_binding.get("page_target_id")
        oracle_profile_path = raw_binding.get("oracle_profile_path")
        oracle_profile_directory = raw_binding.get("oracle_profile_directory")
        auth_file_path = raw_binding.get("auth_file_path")
        if auth_file_path is not None and (
            not isinstance(auth_file_path, str)
            or not auth_file_path.strip()
            or not Path(auth_file_path.strip()).is_absolute()
        ):
            raise SystemExit(
                f"{CHATGPT_CONVERSATION_INIT_ACCOUNT_BINDINGS_ENV} entry "
                f"'{label}' auth_file_path must be an absolute path."
            )
        has_cdp_binding = cdp_endpoint is not None or page_target_id is not None
        has_oracle_binding = oracle_profile_path is not None or oracle_profile_directory is not None
        if has_cdp_binding and has_oracle_binding:
            raise SystemExit(
                f"{CHATGPT_CONVERSATION_INIT_ACCOUNT_BINDINGS_ENV} entry "
                f"'{label}' must use either CDP fields or Oracle profile fields, "
                "not both."
            )
        if has_cdp_binding:
            if (
                not isinstance(cdp_endpoint, str)
                or not cdp_endpoint.strip()
                or not isinstance(page_target_id, str)
                or not page_target_id.strip()
            ):
                raise SystemExit(
                    f"{CHATGPT_CONVERSATION_INIT_ACCOUNT_BINDINGS_ENV} entry "
                    f"'{label}' requires non-empty cdp_endpoint and page_target_id."
                )
            bindings[label] = ChatGPTConversationInitAccountBinding(
                cdp_endpoint=cdp_endpoint.strip(),
                page_target_id=page_target_id.strip(),
                auth_file_path=(auth_file_path.strip() if auth_file_path is not None else None),
            )
            continue
        if (
            not isinstance(oracle_profile_path, str)
            or not oracle_profile_path.strip()
            or (
                oracle_profile_directory is not None
                and (not isinstance(oracle_profile_directory, str) or not oracle_profile_directory.strip())
            )
        ):
            raise SystemExit(
                f"{CHATGPT_CONVERSATION_INIT_ACCOUNT_BINDINGS_ENV} entry "
                f"'{label}' requires non-empty oracle_profile_path and an optional "
                "non-empty oracle_profile_directory."
            )
        bindings[label] = ChatGPTConversationInitAccountBinding(
            oracle_profile_path=oracle_profile_path.strip(),
            oracle_profile_directory=(
                oracle_profile_directory.strip() if oracle_profile_directory is not None else None
            ),
            auth_file_path=(auth_file_path.strip() if auth_file_path is not None else None),
        )
    return bindings


def _chatgpt_oracle_required_env_path(name: str) -> str:
    value = os.getenv(name)
    if value is None or not value.strip():
        raise RuntimeError(f"{name} is required for an Oracle profile binding.")
    return value.strip()


def _chatgpt_oracle_startup_argv(
    binding: ChatGPTConversationInitAccountBinding,
) -> List[str]:
    if binding.oracle_profile_path is None:
        raise RuntimeError("Oracle profile binding is missing its profile path.")
    argv = [
        _chatgpt_oracle_required_env_path(CHATGPT_ORACLE_NODE_EXECUTABLE_ENV),
        str(CHATGPT_ORACLE_BROWSER_SESSION_SCRIPT),
        "--oracle-package-dir",
        _chatgpt_oracle_required_env_path(CHATGPT_ORACLE_PACKAGE_DIR_ENV),
        "--chrome-executable",
        _chatgpt_oracle_required_env_path(CHATGPT_ORACLE_CHROME_EXECUTABLE_ENV),
        "--base-profile",
        binding.oracle_profile_path,
    ]
    if binding.oracle_profile_directory is not None:
        argv.extend(["--profile-directory", binding.oracle_profile_directory])
    if not os.getenv("DISPLAY"):
        xvfb_run = shutil.which("xvfb-run")
        if xvfb_run is None:
            raise RuntimeError("xvfb-run is required for Oracle profile bindings when DISPLAY " "is absent.")
        argv = [xvfb_run, "-a", *argv]
    return argv


def _record_chatgpt_oracle_owned_pid(
    pid: int,
    handle: int,
    handles: Dict[int, int],
    known_process_roles: Optional[Dict[int, str]],
    *,
    role: str,
    known_process_start_times: Optional[Dict[int, int]] = None,
    process_start_time: Optional[int] = None,
) -> None:
    handles[pid] = handle
    if known_process_roles is not None:
        known_process_roles[pid] = role
    if known_process_start_times is not None and process_start_time is not None:
        known_process_start_times[pid] = process_start_time


@dataclass(frozen=True)
class _ChatGPTOracleProcessCandidate:
    """A markerless process observed under an identity-bound predecessor."""

    parent_pid: int
    parent_start_time: Optional[int]
    process_start_time: Optional[int]
    handle: int


def _chatgpt_oracle_process_stat(
    pid: int,
) -> Optional[tuple[int, int]]:
    try:
        fields = (
            Path(f"/proc/{pid}/stat")
            .read_text()
            .rsplit(
                ")",
                1,
            )[1]
            .split()
        )
        return int(fields[1]), int(fields[19])
    except (OSError, ValueError, IndexError):
        return None


def _close_chatgpt_oracle_pidfd(handle: int) -> None:
    try:
        os.close(handle)
    except (OSError, ValueError):
        pass


def _chatgpt_oracle_registration_driver_role(role: Optional[str]) -> bool:
    return isinstance(role, str) and role.startswith(
        (
            "history_observer_driver",
            "history_closer_driver",
        )
    )


def _chatgpt_oracle_process_role(
    environment: Sequence[bytes],
    process_markers: Mapping[bytes, str],
) -> Optional[str]:
    for marker, candidate_role in process_markers.items():
        if marker in environment and candidate_role != "oracle_owner":
            return candidate_role
    return next(
        (candidate_role for marker, candidate_role in process_markers.items() if marker in environment),
        None,
    )


def _add_chatgpt_oracle_owner_handle(
    process: subprocess.Popen,
    handles: Dict[int, int],
    known_process_roles: Optional[Dict[int, str]],
    known_process_start_times: Optional[Dict[int, int]],
) -> None:
    try:
        if process.poll() is not None or process.pid in handles:
            return
    except (OSError, ValueError):
        return
    try:
        handle = os.pidfd_open(process.pid)
    except ProcessLookupError:
        return
    process_stat = _chatgpt_oracle_process_stat(process.pid)
    _record_chatgpt_oracle_owned_pid(
        process.pid,
        handle,
        handles,
        known_process_roles,
        role="oracle_helper",
        known_process_start_times=known_process_start_times,
        process_start_time=(process_stat[1] if process_stat is not None else None),
    )


def _adopt_chatgpt_oracle_descendants(  # noqa: PLR0915 - bounded inventory adoption
    candidates: Dict[int, _ChatGPTOracleProcessCandidate],
    handles: Dict[int, int],
    known_process_roles: Optional[Dict[int, str]],
    known_process_start_times: Optional[Dict[int, int]],
    unresolved_inventory: Optional[Dict[str, str]] = None,
    deadline: Optional[float] = None,
) -> tuple[bool, Dict[str, str]]:
    # Sandbox children may hide environ, but only an identity-valid parent
    # relationship observed at discovery can establish ownership. Historical
    # numeric ancestry is not enough because the PID may already be reused.
    inventory_complete = True
    unresolved: Dict[str, str] = {}
    rounds = 0
    while candidates:
        if deadline is not None and time.monotonic() >= deadline:
            inventory_complete = False
            unresolved["__deadline__"] = "process_adoption_deadline_expired"
            break
        rounds += 1
        if rounds > CHATGPT_ORACLE_MAX_PROCESS_INVENTORY_ROUNDS:
            inventory_complete = False
            unresolved["__round_limit__"] = "process_adoption_round_limit"
            break
        children: list[tuple[int, str]] = []
        for pid, candidate in candidates.items():
            parent = candidate.parent_pid
            if parent not in handles:
                continue
            try:
                ready, _, _ = select.select([handles[parent]], [], [], 0)
            except (OSError, ValueError):
                inventory_complete = False
                unresolved[str(pid)] = "predecessor_pidfd_unreadable"
                continue
            parent_stat = _chatgpt_oracle_process_stat(parent)
            child_stat = _chatgpt_oracle_process_stat(pid)
            if candidate.parent_start_time is None:
                inventory_complete = False
                unresolved[str(pid)] = "predecessor_identity_unavailable"
                continue
            if (
                known_process_start_times is None
                or known_process_start_times.get(parent) != candidate.parent_start_time
            ):
                inventory_complete = False
                unresolved[str(pid)] = "predecessor_identity_mismatch"
                continue
            if child_stat is not None and (child_stat[1] != candidate.process_start_time):
                inventory_complete = False
                unresolved[str(pid)] = "candidate_identity_mismatch"
                continue
            if ready:
                # The pidfd proves that the observed predecessor, rather than
                # a reused numeric PID, owned the candidate at discovery.
                children.append(
                    (
                        pid,
                        known_process_roles.get(parent) if known_process_roles is not None else None,
                    )
                )
                continue
            if (
                parent_stat is None
                or parent_stat[1] != candidate.parent_start_time
                or child_stat is None
                or child_stat[0] != parent
            ):
                inventory_complete = False
                unresolved[str(pid)] = "predecessor_identity_mismatch"
                continue
            parent_role = known_process_roles.get(parent) if known_process_roles is not None else None
            children.append(
                (
                    pid,
                    parent_role if _chatgpt_oracle_registration_driver_role(parent_role) else "descendant",
                )
            )
        if not children:
            break
        for pid, parent_role in children:
            candidate = candidates.pop(pid)
            if unresolved_inventory is not None:
                unresolved_inventory.pop(str(pid), None)
            _record_chatgpt_oracle_owned_pid(
                pid,
                candidate.handle,
                handles,
                known_process_roles,
                role=(parent_role if _chatgpt_oracle_registration_driver_role(parent_role) else "descendant"),
                known_process_start_times=known_process_start_times,
                process_start_time=candidate.process_start_time,
            )
    # Resolve the remaining candidate graph independently of /proc ordering.
    # An unrelated child may be enumerated before its unrelated parent; that
    # chain must remain unrelated rather than poisoning the owned inventory.
    resolutions: Dict[int, tuple[str, Optional[str]]] = {}
    identity_failures = {
        "candidate_identity_mismatch",
        "predecessor_identity_mismatch",
        "predecessor_pidfd_unreadable",
        "predecessor_identity_unavailable",
    }

    def resolve_candidate(  # noqa: PLR0915 - bounded graph resolver
        pid: int,
    ) -> tuple[str, Optional[str]]:
        existing = resolutions.get(pid)
        if existing is not None:
            return existing
        path: list[int] = []
        path_index: Dict[int, int] = {}
        current = pid
        while True:
            if current in resolutions:
                break
            cycle_index = path_index.get(current)
            if cycle_index is not None:
                for cycle_pid in path[cycle_index:]:
                    resolutions[cycle_pid] = ("unresolved", "candidate_cycle")
                path = path[:cycle_index]
                break
            candidate = candidates.get(current)
            if candidate is None:
                break
            path_index[current] = len(path)
            path.append(current)
            if unresolved.get(str(current)) in identity_failures:
                break
            parent = candidate.parent_pid
            if parent not in candidates or parent in resolutions:
                break
            current = parent

        for candidate_pid in reversed(path):
            if candidate_pid in resolutions:
                continue
            candidate = candidates[candidate_pid]
            prior_reason = unresolved.get(str(candidate_pid))
            if prior_reason in identity_failures:
                result = "unresolved", prior_reason
            else:
                parent = candidate.parent_pid
                if parent in handles:
                    parent_start_time = (
                        known_process_start_times.get(parent) if known_process_start_times is not None else None
                    )
                    if candidate.parent_start_time is None or parent_start_time != candidate.parent_start_time:
                        result = "unresolved", "predecessor_identity_mismatch"
                    else:
                        parent_role = known_process_roles.get(parent) if known_process_roles is not None else None
                        result = (
                            "owned",
                            parent_role if _chatgpt_oracle_registration_driver_role(parent_role) else "descendant",
                        )
                elif parent in candidates:
                    parent_status, parent_role = resolutions.get(
                        parent,
                        ("unresolved", "predecessor_candidate_unresolved"),
                    )
                    if parent_status == "unrelated":
                        result = "unrelated", None
                    elif parent_status != "owned":
                        result = "unresolved", parent_role or ("predecessor_candidate_unresolved")
                    else:
                        predecessor = candidates[parent]
                        if (
                            candidate.parent_start_time is None
                            or predecessor.process_start_time is None
                            or candidate.parent_start_time != predecessor.process_start_time
                        ):
                            result = "unresolved", "predecessor_identity_mismatch"
                        else:
                            result = "owned", parent_role
                else:
                    result = "unrelated", None
            resolutions[candidate_pid] = result
        return resolutions.get(pid, ("unresolved", "candidate_cycle"))

    def retain_owned_candidate(pid: int) -> None:
        chain: list[int] = []
        current = pid
        while current in candidates:
            chain.append(current)
            parent = candidates[current].parent_pid
            if parent not in candidates or resolutions.get(parent, ("", None))[0] != "owned":
                break
            current = parent
        for candidate_pid in reversed(chain):
            candidate = candidates.pop(candidate_pid)
            reason = (
                unresolved.get(
                    str(candidate_pid),
                )
                or "owned_descendant_inventory_unresolved"
            )
            unresolved[str(candidate_pid)] = reason
            _record_chatgpt_oracle_owned_pid(
                candidate_pid,
                candidate.handle,
                handles,
                known_process_roles,
                role=resolutions[candidate_pid][1] or "descendant",
                known_process_start_times=known_process_start_times,
                process_start_time=candidate.process_start_time,
            )

    for pid in list(candidates):
        status, _ = resolve_candidate(pid)
        if status == "owned":
            inventory_complete = False
            retain_owned_candidate(pid)

    for pid, candidate in list(candidates.items()):
        status, reason = resolutions.get(
            pid,
            ("unresolved", "owned_descendant_identity_unresolved"),
        )
        candidates.pop(pid, None)
        if status == "unrelated":
            # No marker or identity-bound predecessor links this candidate to
            # the private owner. Preserve only the unrelated diagnostic.
            if unresolved_inventory is not None:
                unresolved_inventory.pop(str(pid), None)
            unresolved.pop(str(pid), None)
            unresolved[f"unrelated:{pid}"] = "unattributed_candidate"
        else:
            inventory_complete = False
            unresolved[str(pid)] = reason or ("owned_descendant_identity_unresolved")
        _close_chatgpt_oracle_pidfd(candidate.handle)
    return inventory_complete, unresolved


def _scan_chatgpt_oracle_process_candidates(  # noqa: PLR0915 - bounded inventory
    process_markers: Mapping[bytes, str],
    handles: Dict[int, int],
    candidates: Dict[int, _ChatGPTOracleProcessCandidate],
    known_process_roles: Optional[Dict[int, str]],
    known_process_start_times: Optional[Dict[int, int]],
    deadline: Optional[float],
) -> tuple[bool, Dict[str, str]]:
    inventory_complete = True
    unresolved: Dict[str, str] = {}
    try:
        entries = Path("/proc").iterdir()
    except OSError as exc:
        return False, {"procfs": exc.__class__.__name__}
    inspected = 0
    for entry in entries:
        if deadline is not None and time.monotonic() >= deadline:
            inventory_complete = False
            unresolved["__deadline__"] = "process_discovery_deadline_expired"
            break
        if not entry.name.isdigit() or int(entry.name) in handles:
            continue
        inspected += 1
        if inspected > CHATGPT_ORACLE_MAX_PROCESS_INVENTORY_ENTRIES:
            inventory_complete = False
            unresolved["__entry_limit__"] = "process_discovery_entry_limit"
            break
        pid = int(entry.name)
        handle: Optional[int] = None
        process_start_time: Optional[int] = None
        try:
            handle = os.pidfd_open(pid)
            fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            parent_pid = int(fields[1])
            process_start_time = int(fields[19])
            parent_stat = _chatgpt_oracle_process_stat(parent_pid)
            parent_start_time = parent_stat[1] if parent_stat is not None else None
            try:
                with (entry / "environ").open("rb") as environ:
                    environment = environ.read(1_048_576).split(b"\0")
            except OSError:
                # Keep the observed parent identity with the candidate. A
                # numeric parent PID by itself is never enough for adoption.
                candidates[pid] = _ChatGPTOracleProcessCandidate(
                    parent_pid=parent_pid,
                    parent_start_time=parent_start_time,
                    process_start_time=process_start_time,
                    handle=handle,
                )
                handle = None
                continue
            role = _chatgpt_oracle_process_role(
                environment,
                process_markers,
            )
            if role is not None:
                if parent_start_time is None:
                    inventory_complete = False
                    unresolved[str(pid)] = "predecessor_identity_unavailable"
                _record_chatgpt_oracle_owned_pid(
                    pid,
                    handle,
                    handles,
                    known_process_roles,
                    role=role,
                    known_process_start_times=known_process_start_times,
                    process_start_time=process_start_time,
                )
            else:
                candidates[pid] = _ChatGPTOracleProcessCandidate(
                    parent_pid=parent_pid,
                    parent_start_time=parent_start_time,
                    process_start_time=process_start_time,
                    handle=handle,
                )
            handle = None
        except ProcessLookupError:
            # The process exited between /proc enumeration and pidfd_open.
            pass
        except (OSError, ValueError, IndexError) as exc:
            role = None
            try:
                with (entry / "environ").open("rb") as environ:
                    role = _chatgpt_oracle_process_role(
                        environ.read(1_048_576).split(b"\0"),
                        process_markers,
                    )
            except OSError:
                pass
            if role is not None:
                inventory_complete = False
                unresolved[str(pid)] = f"{role}:metadata_{exc.__class__.__name__}"
                if handle is not None:
                    _record_chatgpt_oracle_owned_pid(
                        pid,
                        handle,
                        handles,
                        known_process_roles,
                        role=role,
                    )
                    handle = None
            else:
                # Without a readable owner marker or parent relationship this
                # entry is not attributable to the private owner. Preserve the
                # diagnostic without turning unrelated /proc restrictions into
                # an owned-scope retirement failure.
                unresolved[f"unrelated:{pid}"] = exc.__class__.__name__
        finally:
            if handle is not None:
                os.close(handle)
    return inventory_complete, unresolved


def _chatgpt_oracle_owned_handles_with_markers(
    process: subprocess.Popen,
    temp_root: str,
    handles: Dict[int, int],
    deadline: Optional[float] = None,
    known_process_roles: Optional[Dict[int, str]] = None,
    known_process_start_times: Optional[Dict[int, int]] = None,
    process_markers: Optional[Mapping[bytes, str]] = None,
    unresolved_inventory: Optional[Dict[str, str]] = None,
) -> tuple[bool, Dict[str, str]]:
    markers = dict(process_markers or {})
    owner_marker = f"{CHATGPT_ORACLE_OWNER_ENV}={temp_root}".encode()
    markers.setdefault(owner_marker, "oracle_owner")
    candidates: Dict[int, _ChatGPTOracleProcessCandidate] = {}
    inventory_complete = True
    unresolved: Dict[str, str] = {}
    _add_chatgpt_oracle_owner_handle(
        process,
        handles,
        known_process_roles,
        known_process_start_times,
    )
    scan_complete, scan_unresolved = _scan_chatgpt_oracle_process_candidates(
        markers,
        handles,
        candidates,
        known_process_roles,
        known_process_start_times,
        deadline,
    )
    inventory_complete = inventory_complete and scan_complete
    unresolved.update(scan_unresolved)
    adopt_complete, adopt_unresolved = _adopt_chatgpt_oracle_descendants(
        candidates,
        handles,
        known_process_roles,
        known_process_start_times,
        unresolved,
        deadline,
    )
    inventory_complete = inventory_complete and adopt_complete
    unresolved.update(adopt_unresolved)
    if candidates:
        for candidate in candidates.values():
            _close_chatgpt_oracle_pidfd(candidate.handle)
        candidates.clear()
    if unresolved_inventory is not None:
        unresolved_inventory.update(unresolved)
    return inventory_complete, unresolved


def _chatgpt_oracle_owned_handles(
    process: subprocess.Popen,
    temp_root: str,
    handles: Dict[int, int],
    deadline: Optional[float] = None,
    known_process_roles: Optional[Dict[int, str]] = None,
    known_process_start_times: Optional[Dict[int, int]] = None,
) -> bool:
    return _chatgpt_oracle_owned_handles_with_markers(
        process,
        temp_root,
        handles,
        deadline=deadline,
        known_process_roles=known_process_roles,
        known_process_start_times=known_process_start_times,
    )[0]


def _remove_chatgpt_oracle_scratch_bounded(
    temp_root: str,
    deadline: float,
) -> bool:
    if not Path(temp_root).exists():
        return True
    remover: Optional[subprocess.Popen] = None
    try:
        remover = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import shutil,sys; shutil.rmtree(sys.argv[1])",
                temp_root,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        remover.wait(timeout=max(0.0, deadline - time.monotonic()))
    except (OSError, subprocess.TimeoutExpired):
        if remover is not None:
            try:
                remover.kill()
                remover.wait(timeout=0)
            except (OSError, subprocess.TimeoutExpired, ValueError):
                return False
        return False
    return remover.returncode == 0 and not Path(temp_root).exists()


class _ChatGPTOracleBrowserOwner:
    """Own one private Oracle helper and any history children it spawned."""

    def __init__(
        self,
        process: subprocess.Popen,
        temp_root: str,
        pending_registry: Dict[str, Any],
        pending_registry_lock: Any,
        supervisor_state: Optional[SidecarTaskState] = None,
        operation_deadline: Optional[float] = None,
    ) -> None:
        self.process = process
        self.temp_root = temp_root
        self.pending_registry = pending_registry
        self.pending_registry_lock = pending_registry_lock
        self.supervisor_state = supervisor_state
        self.original_helper_pid = process.pid
        self.owner_id = "oracle-owner-" + uuid.uuid4().hex
        self.cdp_endpoint = ""
        self.anchor_target_id = ""
        self.registrations: Dict[str, NativeHistoryLifecycleRegistration] = {}
        self.handles: Dict[int, int] = {}
        self.known_process_roles: Dict[int, str] = {}
        self.known_process_start_times: Dict[int, int] = {}
        if isinstance(process.pid, int):
            self.known_process_roles[process.pid] = "oracle_helper"
            process_stat = _chatgpt_oracle_process_stat(process.pid)
            if process_stat is not None:
                self.known_process_start_times[process.pid] = process_stat[1]
        self.browser_discovery_complete = False
        self.browser_inventory_cutoff_reached = False
        self.browser_inventory_sealed = False
        self.browser_terminal_inventory: Dict[int, int] = {}
        self.inventory_unresolved: Dict[str, str] = {}
        self.native_scope_inventory: Dict[str, Dict[int, int]] = {}
        self.browser_termination_proven = False
        self.helper_termination_requested = False
        self.cleanup_error: Optional[str] = None
        self.history_cleanup_failure: Optional[str] = None
        self.transferred = False
        self.closing = False
        self.published = False
        self.bound = False
        self.operation_deadline: Optional[float] = float(operation_deadline) if operation_deadline is not None else None
        self.history_deadline: Optional[float] = None
        self.shutdown_deadline: Optional[float] = None
        self.scratch_remover: Optional[subprocess.Popen] = None
        self.scratch_remover_handle: Optional[int] = None
        self.scratch_removal_attempted = False
        self.scratch_deleted = False
        self.scratch_cleanup_error: Optional[str] = None
        self.cleanup_plan: Optional[Dict[str, float]] = None
        self.cleanup_gate = threading.Lock()

    def publish(self) -> None:
        """Publish this concrete owner before any history worker can start."""

        with self.pending_registry_lock:
            if self.published:
                return
            if self.pending_registry.get(self.owner_id) not in (None, self):
                raise RuntimeError("Oracle browser owner registration collision.")
            self.pending_registry[self.owner_id] = self
            self.published = True

    def bind(self, *, cdp_endpoint: str, anchor_target_id: str) -> None:
        with self.pending_registry_lock:
            if self.closing or self.transferred:
                raise RuntimeError("Oracle browser lifecycle authority is closing.")
            if not cdp_endpoint or not anchor_target_id:
                raise RuntimeError("Oracle browser lifecycle binding is incomplete.")
            if self.bound and (self.cdp_endpoint != cdp_endpoint or self.anchor_target_id != anchor_target_id):
                raise RuntimeError("Oracle browser lifecycle binding changed.")
            self.cdp_endpoint = cdp_endpoint
            self.anchor_target_id = anchor_target_id
            self.bound = True

    def _original_helper_usable(self) -> bool:
        if not isinstance(self.original_helper_pid, int):
            return False
        try:
            return self.process.poll() is None
        except (OSError, ValueError):
            return False

    @staticmethod
    def _process_reaped(process: Any) -> bool:
        if getattr(process, "pid", None) is None:
            return True
        try:
            return not process.is_alive() and process.exitcode is not None
        except (AssertionError, OSError):
            return False

    def register(
        self,
        registration: NativeHistoryLifecycleRegistration,
    ) -> None:
        with self.pending_registry_lock:
            if (
                self.transferred
                or self.closing
                or registration.finalizing
                or not self.published
                or self.supervisor_state is None
                or self.supervisor_state.chatgpt_oracle_browser_owners_stopping
            ):
                raise RuntimeError("Native history lifecycle owner is not accepting work.")
            if self.pending_registry.get(self.owner_id) is not self:
                raise RuntimeError("Native history lifecycle owner is not supervised.")
            if not self.bound:
                raise RuntimeError("Native history lifecycle owner has no validated binding.")
            if not self._original_helper_usable():
                raise RuntimeError("Native history lifecycle helper is no longer usable.")
            if registration.registration_id in self.registrations:
                raise RuntimeError("Native history lifecycle was registered twice.")
            if registration.cdp_endpoint != self.cdp_endpoint:
                raise RuntimeError("Native history CDP endpoint does not match lifecycle owner.")
            if registration.anchor_target_id != self.anchor_target_id:
                raise RuntimeError("Native history anchor target does not match lifecycle owner.")
            self.registrations[registration.registration_id] = registration
            if self.operation_deadline is None:
                self.operation_deadline = registration.deadline
            else:
                self.operation_deadline = min(
                    self.operation_deadline,
                    registration.deadline,
                )
            if self.history_deadline is None:
                self.history_deadline = registration.deadline
            else:
                self.history_deadline = min(
                    self.history_deadline,
                    registration.deadline,
                )
            if registration.cleanup_callback is None:
                registration.cleanup_callback = lambda _deadline, poll_only=False: False

    def register_closer(
        self,
        registration: NativeHistoryLifecycleRegistration,
        closer: NativeHistoryCloseRegistration,
    ) -> None:
        with self.pending_registry_lock:
            if self.registrations.get(registration.registration_id) is not registration:
                raise RuntimeError("Native history closer has no lifecycle owner.")
            existing = registration.close_registration
            if existing is closer:
                return
            if existing is not None:
                raise RuntimeError("Native history closer is already active.")
            registration.close_registration = closer

    def retain(
        self,
        registration: NativeHistoryLifecycleRegistration,
        reason: str,
    ) -> None:
        with self.pending_registry_lock:
            if self.registrations.get(registration.registration_id) is not registration:
                raise RuntimeError("Native history retention has no registered owner.")
            registration.cleanup_failure = reason

    def release(
        self,
        registration: NativeHistoryLifecycleRegistration,
        *,
        proof: NativeHistoryReleaseProof,
    ) -> None:
        with self.pending_registry_lock:
            registered = self.registrations.get(registration.registration_id)
            if registered is not registration:
                if registration.release_authorized and registration.release_proof == proof:
                    return
                raise RuntimeError("Native history release has no registered owner.")
            if not isinstance(proof, NativeHistoryReleaseProof):
                raise RuntimeError("Native history release proof is invalid.")
            if proof.registration_id != registration.registration_id:
                raise RuntimeError("Native history release proof owner mismatch.")
            if (
                proof.anchor_target_id != registration.anchor_target_id
                or proof.creation_url != registration.creation_url
            ):
                raise RuntimeError("Native history release proof binding mismatch.")
            if proof.kind == "target_close_and_absence_proven":
                resolution = registration.target_resolution
                if resolution is None or (
                    resolution.target_id != proof.target_id
                    or resolution.anchor_target_id != proof.anchor_target_id
                    or resolution.creation_url != proof.creation_url
                ):
                    raise RuntimeError("Native history target proof is not valid.")
            elif proof.kind == "no_create_acknowledged":
                if int(registration.creation_state.value) != _NATIVE_HISTORY_TARGET_NO_CREATE:
                    raise RuntimeError("Native history no-create proof is not valid.")
            elif proof.kind == "owned_browser_termination_proven":
                if int(registration.creation_state.value) != _NATIVE_HISTORY_TARGET_BROWSER_TERMINATED:
                    raise RuntimeError("Native history browser-termination proof is not valid.")
            else:
                raise RuntimeError("Native history release proof kind is invalid.")
            if registration.release_authorized:
                if registration.release_proof == proof:
                    return
                raise RuntimeError("Native history release proof changed.")
            registration.released = True
            registration.release_proof = proof
            registration.release_authorized = True
            try:
                registration.release_event.set()
            except (OSError, ValueError):
                registration.release_control_failed = True
                release_control_state = registration.release_control_state
                if release_control_state is not None:
                    release_control_state.value = True
                registration.cleanup_failure = "Native ChatGPT history release control failed."

    def retire(
        self,
        registration: NativeHistoryLifecycleRegistration,
    ) -> None:
        with self.pending_registry_lock:
            if self.registrations.get(registration.registration_id) is not registration:
                if registration.retired:
                    return
                raise RuntimeError("Native history retirement has no owner.")
            if not registration.release_authorized:
                raise RuntimeError("Native history release was not authorized.")
            closer = registration.close_registration
            if not registration.worker_retirement_proven or (closer is not None and not closer.reaped):
                raise RuntimeError("Native history retirement is incomplete.")
            if registration.cleanup_failure is not None:
                self.history_cleanup_failure = registration.cleanup_failure
            registration.retired = True
            self.registrations.pop(registration.registration_id, None)

    def _cleanup_registration(
        self,
        registration: NativeHistoryLifecycleRegistration,
        deadline: float,
    ) -> bool:
        callback = registration.cleanup_callback
        if callback is None or callback is self._cleanup_registration:
            return False
        return bool(callback(deadline))

    def _reconcile_owned_browser_handles(
        self,
        deadline: float,
        *,
        final_inventory_deadline: Optional[float] = None,
    ) -> bool:
        if self.browser_inventory_sealed:
            return True
        if self.browser_inventory_cutoff_reached:
            return False
        now = time.monotonic()
        if final_inventory_deadline is not None and now >= final_inventory_deadline:
            # A completed scan cannot prove that a known process did not spawn
            # an unseen child after the scan. Retained pidfds remain useful for
            # identity-bound polling, but they do not convert expired
            # discovery uncertainty into a retirement proof.
            self.browser_discovery_complete = False
            self.browser_inventory_cutoff_reached = True
            self.inventory_unresolved["__deadline__"] = "process_discovery_final_deadline_expired"
            return False
        # A phase deadline only prevents a blocking scan in that phase. Do not
        # latch the final inventory cutoff or erase a valid terminal result;
        # later phases may still perform their own bounded reconciliation.
        if deadline is not None and now >= deadline:
            return False
        self._retain_registered_history_process_handles()
        admission_closed = (
            self.closing
            or self.transferred
            or (self.supervisor_state is not None and self.supervisor_state.chatgpt_oracle_browser_owners_stopping)
        )
        # A final scan is only a sealing scan when every known producer was
        # already observed exited before enumeration began. If the scan finds
        # a newly live browser, a later pass must retire it and rescan.
        producers_exited_before_scan = (
            final_inventory_deadline is not None and admission_closed and self._browser_producers_exited()
        )
        browser_pids_before_scan = set(self._browser_process_handles())
        unresolved: Dict[str, str] = {}
        try:
            inventory_complete, discovered_unresolved = _chatgpt_oracle_owned_handles_with_markers(
                self.process,
                self.temp_root,
                self.handles,
                deadline=deadline,
                known_process_roles=self.known_process_roles,
                known_process_start_times=self.known_process_start_times,
                process_markers=self._owned_process_markers(),
                unresolved_inventory=unresolved,
            )
            unresolved.update(discovered_unresolved)
        except (OSError, ValueError, TimeoutError) as exc:
            self.browser_discovery_complete = False
            self.inventory_unresolved = {
                "__scan__": exc.__class__.__name__,
                **unresolved,
            }
            return False
        if not inventory_complete:
            self.browser_discovery_complete = False
        else:
            self.browser_discovery_complete = True
        self.inventory_unresolved = unresolved
        browser_pids_after_scan = set(self._browser_process_handles())
        newly_live_browser = False
        newly_discovered_browser = bool(browser_pids_after_scan - browser_pids_before_scan)
        for pid in browser_pids_after_scan - browser_pids_before_scan:
            handle = self.handles.get(pid)
            if handle is None:
                continue
            try:
                if not select.select([handle], [], [], 0)[0]:
                    newly_live_browser = True
                    break
            except (OSError, ValueError):
                newly_live_browser = True
                break
        if (
            final_inventory_deadline is not None
            and self.browser_discovery_complete
            and not self._owned_inventory_is_unresolved()
            and admission_closed
            and producers_exited_before_scan
            and not newly_discovered_browser
            and not newly_live_browser
        ):
            # Drivers are intentionally excluded from this scope and remain
            # owned by their native-history registration until target safety
            # is proven. Producer exit was established before this scan.
            self.browser_terminal_inventory = {
                pid: self.known_process_start_times[pid]
                for pid in self._browser_process_handles()
                if pid in self.known_process_start_times
            }
            if self.original_helper_pid in self.browser_terminal_inventory:
                self.browser_inventory_sealed = True
        return self.browser_discovery_complete

    def _retain_registered_history_process_handles(self) -> None:
        for registration in self.registrations.values():
            process_specs = [
                (
                    registration.process,
                    f"history_observer_driver:{registration.registration_id}",
                )
            ]
            closer = registration.close_registration
            if closer is not None:
                process_specs.append(
                    (
                        closer.process,
                        f"history_closer_driver:{registration.registration_id}",
                    )
                )
            for process, role in process_specs:
                pid = getattr(process, "pid", None)
                if not isinstance(pid, int) or pid <= 0 or pid in self.handles:
                    continue
                try:
                    handle = os.pidfd_open(pid)
                except (OSError, ValueError):
                    continue
                process_stat = _chatgpt_oracle_process_stat(pid)
                _record_chatgpt_oracle_owned_pid(
                    pid,
                    handle,
                    self.handles,
                    self.known_process_roles,
                    role=role,
                    known_process_start_times=self.known_process_start_times,
                    process_start_time=(process_stat[1] if process_stat is not None else None),
                )

    def _owned_process_markers(self) -> Dict[bytes, str]:
        """Return exact role markers inherited by native-history drivers."""
        markers: Dict[bytes, str] = {}
        for registration in self.registrations.values():
            registration_id = registration.registration_id
            markers[
                (f"{CHATGPT_NATIVE_HISTORY_ROLE_ENV}=" f"history-observer:{registration_id}").encode()
            ] = f"history_observer_driver:{registration_id}"
            closer = registration.close_registration
            if closer is not None:
                markers[
                    (f"{CHATGPT_NATIVE_HISTORY_ROLE_ENV}=" f"history-closer:{registration_id}").encode()
                ] = f"history_closer_driver:{registration_id}"
        markers[f"{CHATGPT_ORACLE_OWNER_ENV}={self.temp_root}".encode()] = "oracle_owner"
        return markers

    def _browser_process_handles(self) -> Dict[int, int]:
        """Return only helper/browser scope; history drivers have their owner."""

        return {
            pid: handle
            for pid, handle in self.handles.items()
            if not _chatgpt_oracle_registration_driver_role(self.known_process_roles.get(pid))
        }

    def _history_process_handles(self) -> Dict[int, int]:
        return {
            pid: handle
            for pid, handle in self.handles.items()
            if _chatgpt_oracle_registration_driver_role(self.known_process_roles.get(pid))
        }

    def _registration_process_handles(
        self,
        registration_id: str,
    ) -> Dict[int, int]:
        prefixes = (
            f"history_observer_driver:{registration_id}",
            f"history_closer_driver:{registration_id}",
        )
        return {
            pid: handle
            for pid, handle in self._history_process_handles().items()
            if isinstance(self.known_process_roles.get(pid), str) and self.known_process_roles[pid].startswith(prefixes)
        }

    def _owned_inventory_is_unresolved(self) -> bool:
        return any(not key.startswith("unrelated:") for key in self.inventory_unresolved)

    def _browser_producers_exited(self) -> bool:
        """Return whether every known browser producer has exited."""

        browser_handles = self._browser_process_handles()
        if self.original_helper_pid not in browser_handles:
            return False
        try:
            if self.process.poll() is None:
                return False
            return all(bool(select.select([handle], [], [], 0)[0]) for handle in browser_handles.values())
        except (OSError, ValueError):
            return False

    def _wait_for_owned_handles(
        self,
        deadline: float,
        *,
        poll_only: bool = False,
        handles: Optional[Mapping[int, int]] = None,
    ) -> bool:
        pending = set((handles if handles is not None else self._browser_process_handles()).values())
        while pending:
            if poll_only:
                try:
                    ready, _, _ = select.select(list(pending), [], [], 0)
                except (OSError, ValueError):
                    return False
                pending.difference_update(ready)
                return not pending
            remaining = max(0.0, deadline - time.monotonic())
            if remaining <= 0:
                return False
            try:
                ready, _, _ = select.select(list(pending), [], [], remaining)
            except (OSError, ValueError):
                return False
            pending.difference_update(ready)
        return True

    def _owned_handles_reaped(self) -> bool:
        if self.browser_inventory_cutoff_reached:
            return False
        if not self.browser_inventory_sealed:
            return False
        if self._owned_inventory_is_unresolved():
            return False
        try:
            if self.process.poll() is None:
                return False
        except (OSError, ValueError):
            return False
        try:
            browser_handles = self._browser_process_handles()
            if set(browser_handles) != set(self.browser_terminal_inventory):
                return False
            if any(
                self.known_process_start_times.get(pid) != start_time
                for pid, start_time in self.browser_terminal_inventory.items()
            ):
                return False
            return all(bool(select.select([handle], [], [], 0)[0]) for handle in browser_handles.values())
        except (OSError, ValueError):
            return False

    def _owner_cleanup_plan(
        self,
        deadline: float,
        *,
        target_close_budget: float = _NATIVE_HISTORY_CLEANUP_RESERVE_SECONDS,
    ) -> Dict[str, float]:
        ceiling = float(deadline)
        for candidate in (self.operation_deadline, self.history_deadline):
            if candidate is not None:
                ceiling = min(ceiling, candidate)
        if self.shutdown_deadline is not None:
            ceiling = min(ceiling, self.shutdown_deadline)
        now = time.monotonic()
        if self.cleanup_plan is None:
            start = min(now, ceiling)
            reserve = min(
                DEFAULT_CHATGPT_ORACLE_CLEANUP_TIMEOUT_SECONDS,
                max(
                    _NATIVE_HISTORY_CLEANUP_RESERVE_SECONDS,
                    max(0.0, target_close_budget),
                ),
                max(0.0, ceiling - start),
            )
            self.cleanup_plan = {
                "target_close_deadline": start + reserve / 3,
                "term_deadline": start + reserve / 2,
                "kill_deadline": start + reserve * 2 / 3,
                "reap_deadline": start + reserve * 5 / 6,
                "final_deadline": start + reserve,
            }
        else:
            for phase_name, phase_deadline in list(self.cleanup_plan.items()):
                self.cleanup_plan[phase_name] = min(phase_deadline, ceiling)
        return self.cleanup_plan

    def prepare_native_history_cleanup_plan(
        self,
        registration: NativeHistoryLifecycleRegistration,
        *,
        cleanup_deadline: float,
        operation_deadline: float,
    ) -> Mapping[str, float]:
        with self.pending_registry_lock:
            if self.registrations.get(registration.registration_id) is not registration:
                raise RuntimeError("Native history cleanup plan has no registered owner.")
            if self.shutdown_deadline is not None:
                registration.shutdown_deadline = min(
                    float(registration.shutdown_deadline)
                    if registration.shutdown_deadline is not None
                    else float(self.shutdown_deadline),
                    float(self.shutdown_deadline),
                )
        plan = self._owner_cleanup_plan(
            min(float(cleanup_deadline), float(operation_deadline)),
            target_close_budget=registration.target_close_budget,
        )
        registration.cleanup_plan = plan
        return plan

    def terminate_native_history_process_scope(
        self,
        *,
        registration_id: str,
        term_deadline: float,
        kill_deadline: float,
        reap_deadline: float,
        poll_only: bool = False,
    ) -> bool:
        if not self.cleanup_gate.acquire(False):
            return False
        try:
            if not poll_only:
                # Registration publishes the direct worker objects before
                # their pidfds are necessarily in the owner map. Discover
                # those handles on the first admitted cleanup pass.
                self._retain_registered_history_process_handles()
                self._reconcile_owned_browser_handles(term_deadline)
            handles = self._registration_process_handles(registration_id)
            if self.browser_discovery_complete and not (self._owned_inventory_is_unresolved()):
                self.native_scope_inventory[registration_id] = {
                    pid: self.known_process_start_times[pid] for pid in handles if pid in self.known_process_start_times
                }
            else:
                self.native_scope_inventory.pop(registration_id, None)
            if not handles:
                # A missing handle set is not retirement proof. Discovery is
                # deliberately skipped in poll-only servicing, so the owner
                # must retain the obligation for a later admitted pass.
                return False
            if poll_only:
                _signal_chatgpt_oracle_handles(handles, signal.SIGTERM)
                if time.monotonic() < term_deadline:
                    return False
                # Poll-only servicing never restarts TERM grace or waits for a
                # later phase deadline. Escalate at its absolute cutoff and
                # leave only nonblocking retirement observation to callers.
                _signal_chatgpt_oracle_handles(handles, signal.SIGKILL)
                scope_inventory = self.native_scope_inventory.get(
                    registration_id,
                    {},
                )
                if not scope_inventory or set(handles) != set(scope_inventory):
                    return False
                if any(
                    self.known_process_start_times.get(pid) != start_time for pid, start_time in scope_inventory.items()
                ):
                    return False
                return all(bool(select.select([handle], [], [], 0)[0]) for handle in handles.values())
            _signal_chatgpt_oracle_handles(handles, signal.SIGTERM)
            if time.monotonic() < term_deadline:
                self._wait_for_owned_handles(
                    term_deadline,
                    handles=handles,
                )
            handles = self._registration_process_handles(registration_id)
            _signal_chatgpt_oracle_handles(handles, signal.SIGKILL)
            if time.monotonic() < kill_deadline:
                self._wait_for_owned_handles(
                    kill_deadline,
                    handles=handles,
                )
            handles = self._registration_process_handles(registration_id)
            if time.monotonic() < reap_deadline:
                self._wait_for_owned_handles(
                    reap_deadline,
                    handles=handles,
                )
            scope_inventory = self.native_scope_inventory.get(
                registration_id,
                {},
            )
            if not scope_inventory or set(handles) != set(scope_inventory):
                return False
            if any(
                self.known_process_start_times.get(pid) != start_time for pid, start_time in scope_inventory.items()
            ):
                return False
            return all(bool(select.select([handle], [], [], 0)[0]) for handle in handles.values())
        except (OSError, ValueError):
            return False
        finally:
            self.cleanup_gate.release()

    def _terminate_owned_browser(  # noqa: PLR0915 - bounded browser cleanup
        self,
        *,
        term_deadline: float,
        kill_deadline: float,
        reap_deadline: float,
        final_deadline: float,
        poll_only: bool = False,
    ) -> bool:
        """Terminate the helper tree and prove all owned descendants exited."""

        if self.browser_termination_proven:
            return True
        if not self.helper_termination_requested:
            try:
                if self.process.stdin is not None:
                    self.process.stdin.close()
            except (BrokenPipeError, OSError, ValueError) as exc:
                self.cleanup_error = _redacted_failure_message(str(exc))
            self.helper_termination_requested = True

        # Reconcile both before and after each signal. A driver can spawn a
        # descendant between scans; no positive retirement proof is allowed
        # until the final bounded inventory has been reconciled.
        browser_handles = self._browser_process_handles()
        if not poll_only:
            self._reconcile_owned_browser_handles(
                term_deadline,
                final_inventory_deadline=final_deadline,
            )
        if self._owned_handles_reaped():
            self.browser_termination_proven = True
            return True
        _signal_chatgpt_oracle_handles(browser_handles, signal.SIGTERM)
        if poll_only:
            if time.monotonic() < term_deadline:
                return False
            # KILL is due at the end of the TERM grace period. The later
            # deadlines are observation cutoffs, not a renewed grace window.
            _signal_chatgpt_oracle_handles(
                self._browser_process_handles(),
                signal.SIGKILL,
            )
            if self._owned_handles_reaped():
                self.browser_termination_proven = True
                return True
            return False
        if not poll_only and time.monotonic() < term_deadline:
            self._wait_for_owned_handles(
                term_deadline,
                poll_only=False,
                handles=browser_handles,
            )
        if self._reconcile_owned_browser_handles(
            kill_deadline,
            final_inventory_deadline=final_deadline,
        ):
            _signal_chatgpt_oracle_handles(
                self._browser_process_handles(),
                signal.SIGTERM,
            )
        self._reconcile_owned_browser_handles(
            final_deadline,
            final_inventory_deadline=final_deadline,
        )
        if self._owned_handles_reaped():
            if self._owned_handles_reaped():
                self.browser_termination_proven = True
                return True

        self._reconcile_owned_browser_handles(
            kill_deadline,
            final_inventory_deadline=final_deadline,
        )
        _signal_chatgpt_oracle_handles(
            self._browser_process_handles(),
            signal.SIGKILL,
        )
        if not poll_only and time.monotonic() < kill_deadline:
            self._wait_for_owned_handles(
                kill_deadline,
                poll_only=False,
                handles=self._browser_process_handles(),
            )
        self._reconcile_owned_browser_handles(
            reap_deadline,
            final_inventory_deadline=final_deadline,
        )
        _signal_chatgpt_oracle_handles(
            self._browser_process_handles(),
            signal.SIGKILL,
        )
        if not poll_only and time.monotonic() < reap_deadline:
            self._wait_for_owned_handles(
                reap_deadline,
                poll_only=False,
                handles=self._browser_process_handles(),
            )

        # Leave a bounded reconciliation slice after the final wait. This
        # catches descendants created by a driver that exited during KILL.
        if not self._reconcile_owned_browser_handles(
            final_deadline,
            final_inventory_deadline=final_deadline,
        ):
            self.cleanup_error = "Oracle browser owner process inventory remains unknown."
            return False
        _signal_chatgpt_oracle_handles(
            self._browser_process_handles(),
            signal.SIGKILL,
        )
        if poll_only:
            if self._owned_handles_reaped():
                self.browser_termination_proven = True
                return True
            return False
        final_wait_deadline = max(
            time.monotonic(),
            final_deadline - min(0.25, max(0.0, final_deadline - time.monotonic()) / 3),
        )
        if time.monotonic() < final_wait_deadline:
            self._wait_for_owned_handles(
                final_wait_deadline,
                poll_only=False,
                handles=self._browser_process_handles(),
            )
        if not self._reconcile_owned_browser_handles(
            final_deadline,
            final_inventory_deadline=final_deadline,
        ):
            self.cleanup_error = "Oracle browser owner process inventory remains unknown."
            return False
        _signal_chatgpt_oracle_handles(
            self._browser_process_handles(),
            signal.SIGKILL,
        )
        if time.monotonic() < final_deadline:
            self._wait_for_owned_handles(
                final_deadline,
                poll_only=False,
                handles=self._browser_process_handles(),
            )
        if (
            self._reconcile_owned_browser_handles(
                final_deadline,
                final_inventory_deadline=final_deadline,
            )
            and self._owned_handles_reaped()
        ):
            self.browser_termination_proven = True
            return True
        self.cleanup_error = "Oracle browser owner process cleanup remains unproven."
        return False

    def terminate_owned_browser(
        self,
        *,
        term_deadline: float,
        kill_deadline: float,
        reap_deadline: float,
        final_deadline: float,
        poll_only: bool = False,
    ) -> bool:
        if not self.cleanup_gate.acquire(False):
            return False
        try:
            return self._terminate_owned_browser(
                term_deadline=term_deadline,
                kill_deadline=kill_deadline,
                reap_deadline=reap_deadline,
                final_deadline=final_deadline,
                poll_only=poll_only,
            )
        finally:
            self.cleanup_gate.release()

    def _cleanup_owner(self, deadline: float, *, poll_only: bool = False) -> bool:
        if not self.cleanup_gate.acquire(False):
            return False
        try:
            with self.pending_registry_lock:
                self.closing = True
            plan = self._owner_cleanup_plan(deadline)
            if not self.browser_termination_proven:
                self._terminate_owned_browser(
                    term_deadline=plan["term_deadline"],
                    kill_deadline=plan["kill_deadline"],
                    reap_deadline=plan["reap_deadline"],
                    final_deadline=plan["final_deadline"],
                    poll_only=poll_only,
                )
            if not self.browser_termination_proven:
                return False
            try:
                if any(
                    not select.select([handle], [], [], 0)[0] for handle in self._history_process_handles().values()
                ):
                    return False
            except (OSError, ValueError):
                return False
            for handle in self.handles.values():
                try:
                    os.close(handle)
                except OSError:
                    pass
            self.handles.clear()
            if not self._start_scratch_remover(plan["final_deadline"]):
                self.cleanup_error = self.cleanup_error or "Oracle browser scratch remover could not start."
                return False
            if not self._wait_for_scratch_remover(
                plan["final_deadline"],
                poll_only=poll_only,
            ):
                self.cleanup_error = self.scratch_cleanup_error or "Oracle browser scratch cleanup remains pending."
                return False
            for stream in (self.process.stdout, self.process.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
            return True
        finally:
            self.cleanup_gate.release()

    def _start_scratch_remover(self, deadline: float) -> bool:
        """Start one remover only after private-browser termination is proven."""

        if self.scratch_deleted:
            return True
        if self.scratch_remover is not None:
            return True
        if self.scratch_removal_attempted:
            return False
        self.scratch_removal_attempted = True
        if not Path(self.temp_root).exists():
            self.scratch_deleted = True
            return True
        if time.monotonic() >= deadline:
            self.scratch_cleanup_error = "Oracle browser scratch cleanup deadline expired."
            return False
        try:
            remover = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    "import shutil,sys; shutil.rmtree(sys.argv[1])",
                    self.temp_root,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError as exc:
            self.scratch_cleanup_error = _redacted_failure_message(str(exc))
            return False
        self.scratch_remover = remover
        self.scratch_remover_handle = None
        try:
            self.scratch_remover_handle = os.pidfd_open(remover.pid)
        except OSError as exc:
            self.scratch_cleanup_error = _redacted_failure_message(str(exc))
        return True

    def _wait_for_scratch_remover(
        self,
        deadline: float,
        *,
        poll_only: bool = False,
    ) -> bool:
        remover = self.scratch_remover
        if remover is None:
            return self.scratch_deleted
        if remover.poll() is None:
            if poll_only or time.monotonic() >= deadline:
                return False
            try:
                remover.wait(timeout=max(0.0, deadline - time.monotonic()))
            except (OSError, subprocess.TimeoutExpired):
                return False
        if remover.poll() is None:
            return False
        handle = self.scratch_remover_handle
        if handle is not None:
            try:
                os.close(handle)
            except OSError:
                pass
        self.scratch_remover = None
        self.scratch_remover_handle = None
        self.scratch_deleted = remover.returncode == 0 and not Path(self.temp_root).exists()
        if not self.scratch_deleted:
            self.scratch_cleanup_error = "Oracle browser scratch cleanup failed."
        return self.scratch_deleted

    def finalize(self, deadline: float) -> bool:
        with self.pending_registry_lock:
            self.closing = True
            registrations = list(self.registrations.values())
            for registration in registrations:
                registration.finalizing = True
                try:
                    registration.abort_event.set()
                except (OSError, ValueError):
                    registration.cleanup_failure = "Native ChatGPT history abort control failed."
        for registration in registrations:
            callback = registration.cleanup_callback
            if callback is None:
                continue
            try:
                callback(deadline, poll_only=False)
            except Exception as exc:
                registration.cleanup_failure = str(exc)
        with self.pending_registry_lock:
            has_registrations = bool(self.registrations)
            if has_registrations:
                self.transferred = True
                self.published = True
                return False
        if self.shutdown_deadline is not None:
            deadline = min(float(deadline), self.shutdown_deadline)
        completed = self._cleanup_owner(deadline, poll_only=False)
        if completed:
            with self.pending_registry_lock:
                self.pending_registry.pop(self.owner_id, None)
                self.published = False
        return completed

    def request_shutdown(self, *, deadline: Optional[float] = None) -> None:
        with self.pending_registry_lock:
            self.closing = True
            if deadline is not None:
                self.shutdown_deadline = (
                    float(deadline) if self.shutdown_deadline is None else min(self.shutdown_deadline, float(deadline))
                )
            for registration in self.registrations.values():
                registration.finalizing = True
                if self.shutdown_deadline is not None:
                    registration.shutdown_deadline = (
                        self.shutdown_deadline
                        if registration.shutdown_deadline is None
                        else min(
                            registration.shutdown_deadline,
                            self.shutdown_deadline,
                        )
                    )
                try:
                    registration.abort_event.set()
                except (OSError, ValueError):
                    registration.cleanup_failure = "Native ChatGPT history abort control failed."

    def service_pending(
        self,
        *,
        deadline: Optional[float] = None,
    ) -> bool:
        now = time.monotonic()
        with self.pending_registry_lock:
            registrations = list(self.registrations.values())
            operation_deadline = self.operation_deadline
            if operation_deadline is None:
                operation_deadline = self.history_deadline

            def release_control_failed(
                registration: NativeHistoryLifecycleRegistration,
            ) -> bool:
                state = registration.release_control_state
                return bool(registration.release_control_failed or (state is not None and bool(state.value)))

            needs_cleanup = any(
                registration.cleanup_failure is not None
                or registration.abort_event.is_set()
                or registration.released
                or release_control_failed(registration)
                or (operation_deadline is not None and now >= operation_deadline)
                for registration in registrations
            )
            needs_cleanup = needs_cleanup or self.closing or self.transferred
            needs_cleanup = needs_cleanup or bool(
                self.cleanup_error or self.scratch_remover or self.scratch_cleanup_error or self.handles
            )
            if not needs_cleanup:
                return False
            cleanup_deadline = (
                float(deadline) if deadline is not None else (operation_deadline or self.history_deadline or now)
            )
            if self.shutdown_deadline is not None:
                cleanup_deadline = min(
                    cleanup_deadline,
                    self.shutdown_deadline,
                )
            for registration in registrations:
                registration.finalizing = True
        for registration in registrations:
            callback = registration.cleanup_callback
            if callback is None:
                continue
            try:
                callback(cleanup_deadline, poll_only=True)
            except Exception as exc:
                registration.cleanup_failure = str(exc)
        with self.pending_registry_lock:
            if self.registrations:
                return False
        completed = self._cleanup_owner(cleanup_deadline, poll_only=True)
        if completed:
            with self.pending_registry_lock:
                self.pending_registry.pop(self.owner_id, None)
                self.published = False
        return completed


class _ChatGPTOracleBrowserLifecycleCapability:
    """Nonserialized lifecycle authority tied to one private profile owner."""

    def __init__(self, owner: _ChatGPTOracleBrowserOwner) -> None:
        self.owner = owner

    def register_native_history(
        self,
        registration: NativeHistoryLifecycleRegistration,
    ) -> None:
        self.owner.register(registration)

    def register_native_history_closer(
        self,
        registration: NativeHistoryLifecycleRegistration,
        closer: NativeHistoryCloseRegistration,
    ) -> None:
        self.owner.register_closer(registration, closer)

    def retain_native_history(
        self,
        registration: NativeHistoryLifecycleRegistration,
        reason: str,
    ) -> None:
        self.owner.retain(registration, reason)

    def release_native_history(
        self,
        registration: NativeHistoryLifecycleRegistration,
        *,
        proof: NativeHistoryReleaseProof,
    ) -> None:
        self.owner.release(registration, proof=proof)

    def retire_native_history(
        self,
        registration: NativeHistoryLifecycleRegistration,
    ) -> None:
        self.owner.retire(registration)

    def prepare_native_history_cleanup_plan(
        self,
        registration: NativeHistoryLifecycleRegistration,
        *,
        cleanup_deadline: float,
        operation_deadline: float,
    ) -> Mapping[str, float]:
        return self.owner.prepare_native_history_cleanup_plan(
            registration,
            cleanup_deadline=cleanup_deadline,
            operation_deadline=operation_deadline,
        )

    def terminate_native_history_process_scope(
        self,
        *,
        registration_id: str,
        term_deadline: float,
        kill_deadline: float,
        reap_deadline: float,
        poll_only: bool = False,
    ) -> bool:
        return self.owner.terminate_native_history_process_scope(
            registration_id=registration_id,
            term_deadline=term_deadline,
            kill_deadline=kill_deadline,
            reap_deadline=reap_deadline,
            poll_only=poll_only,
        )

    def terminate_owned_browser(
        self,
        *,
        term_deadline: float,
        kill_deadline: float,
        reap_deadline: float,
        final_deadline: float,
        poll_only: bool = False,
    ) -> bool:
        return self.owner.terminate_owned_browser(
            term_deadline=term_deadline,
            kill_deadline=kill_deadline,
            reap_deadline=reap_deadline,
            final_deadline=final_deadline,
            poll_only=poll_only,
        )

    def bind_native_history_endpoint(
        self,
        *,
        cdp_endpoint: str,
        anchor_target_id: str,
    ) -> None:
        self.owner.bind(
            cdp_endpoint=cdp_endpoint,
            anchor_target_id=anchor_target_id,
        )


def _service_pending_chatgpt_oracle_browser_owners(
    state: SidecarTaskState,
    *,
    deadline: Optional[float] = None,
) -> None:
    with state.pending_chatgpt_oracle_browser_owners_lock:
        owners = list(state.pending_chatgpt_oracle_browser_owners.items())
    for owner_id, owner in owners:
        try:
            completed = owner.service_pending(deadline=deadline)
        except Exception as exc:
            owner.cleanup_error = _redacted_failure_message(str(exc))
            completed = False
        if completed:
            with state.pending_chatgpt_oracle_browser_owners_lock:
                state.pending_chatgpt_oracle_browser_owners.pop(owner_id, None)


def _drain_pending_chatgpt_oracle_browser_owners(
    state: SidecarTaskState,
    *,
    deadline: Optional[float] = None,
) -> bool:
    """Give retained browser owners one bounded shutdown cleanup window."""

    operation_limit = (
        time.monotonic() + DEFAULT_CHATGPT_ORACLE_CLEANUP_TIMEOUT_SECONDS if deadline is None else float(deadline)
    )
    state.chatgpt_oracle_browser_owners_stopping = True
    state.chatgpt_oracle_browser_shutdown_deadline = (
        operation_limit
        if state.chatgpt_oracle_browser_shutdown_deadline is None
        else min(
            state.chatgpt_oracle_browser_shutdown_deadline,
            operation_limit,
        )
    )

    def effective_shutdown_deadline() -> float:
        current_cutoff = state.chatgpt_oracle_browser_shutdown_deadline
        return min(
            operation_limit,
            float(current_cutoff) if current_cutoff is not None else operation_limit,
        )

    shutdown_deadline = effective_shutdown_deadline()
    with state.pending_chatgpt_oracle_browser_owners_lock:
        owners = list(state.pending_chatgpt_oracle_browser_owners.values())
    for owner in owners:
        owner.request_shutdown(deadline=shutdown_deadline)
    while True:
        # The shared cancellation cutoff can be tightened by the outer
        # supervisor while this drain is servicing owners. Never let an inner
        # pass extend that original operation limit.
        shutdown_deadline = effective_shutdown_deadline()
        with state.pending_chatgpt_oracle_browser_owners_lock:
            owners = list(state.pending_chatgpt_oracle_browser_owners.values())
        for owner in owners:
            owner.request_shutdown(deadline=shutdown_deadline)
        _service_pending_chatgpt_oracle_browser_owners(
            state,
            deadline=shutdown_deadline,
        )
        with state.pending_chatgpt_oracle_browser_owners_lock:
            pending = bool(state.pending_chatgpt_oracle_browser_owners)
        if not pending:
            return True
        shutdown_deadline = effective_shutdown_deadline()
        remaining = shutdown_deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(0.1, remaining))


def _read_chatgpt_oracle_startup_binding(  # noqa: PLR0915 - bounded startup parser
    process: subprocess.Popen,
    *,
    shutdown_deadline_getter: Optional[Callable[[], Optional[float]]] = None,
) -> ChatGPTConversationInitResolvedBinding:
    stdout = process.stdout
    if stdout is None:
        raise RuntimeError("Oracle browser helper did not provide a startup stream.")
    deadline = time.monotonic() + DEFAULT_CHATGPT_ORACLE_STARTUP_TIMEOUT_SECONDS
    buffer = bytearray()
    while True:
        effective_deadline = deadline
        if shutdown_deadline_getter is not None:
            try:
                shutdown_deadline = shutdown_deadline_getter()
            except Exception:
                shutdown_deadline = None
            if shutdown_deadline is not None:
                effective_deadline = min(
                    effective_deadline,
                    float(shutdown_deadline),
                )
        remaining = effective_deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError("Oracle browser helper startup timed out.")
        try:
            readable, _, _ = select.select(
                [stdout],
                [],
                [],
                min(remaining, CHATGPT_ORACLE_STARTUP_WAKE_INTERVAL_SECONDS),
            )
        except InterruptedError:
            continue
        except (OSError, ValueError) as exc:
            raise RuntimeError("Oracle browser helper startup stream failed.") from exc
        if not readable:
            continue
        try:
            chunk = os.read(
                stdout.fileno(),
                min(256, MAX_CHATGPT_ORACLE_STARTUP_LINE_BYTES + 1 - len(buffer)),
            )
        except (OSError, ValueError) as exc:
            raise RuntimeError("Oracle browser helper startup stream failed.") from exc
        if not chunk:
            raise RuntimeError("Oracle browser helper closed its startup stream before readiness.")
        buffer.extend(chunk)
        newline_index = buffer.find(b"\n")
        if newline_index < 0:
            if len(buffer) > MAX_CHATGPT_ORACLE_STARTUP_LINE_BYTES:
                raise RuntimeError("Oracle browser helper startup protocol line is too large.")
            continue
        if newline_index > MAX_CHATGPT_ORACLE_STARTUP_LINE_BYTES:
            raise RuntimeError("Oracle browser helper startup protocol line is too large.")
        try:
            line = bytes(buffer[:newline_index]).decode("utf-8")
            payload = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError("Oracle browser helper returned invalid startup protocol.") from exc
        if not isinstance(payload, dict):
            raise RuntimeError("Oracle browser helper returned invalid startup protocol.")
        cdp_endpoint = payload.get("cdp_endpoint")
        page_target_id = payload.get("page_target_id")
        if (
            not isinstance(cdp_endpoint, str)
            or not cdp_endpoint.strip()
            or not isinstance(page_target_id, str)
            or not page_target_id.strip()
        ):
            raise RuntimeError("Oracle browser helper returned an incomplete startup binding.")
        return ChatGPTConversationInitResolvedBinding(
            cdp_endpoint=cdp_endpoint.strip(),
            page_target_id=page_target_id.strip(),
        )


def _signal_chatgpt_oracle_process_group(
    process: subprocess.Popen,
    signal_number: int,
) -> None:
    if os.name == "posix":
        try:
            os.killpg(process.pid, signal_number)
            return
        except ProcessLookupError:
            return
        except OSError:
            pass
    try:
        process.send_signal(signal_number)
    except OSError:
        pass


def _signal_chatgpt_oracle_handles(handles: Dict[int, int], sig: int) -> None:
    for handle in handles.values():
        try:
            signal.pidfd_send_signal(handle, sig)
        except ProcessLookupError:
            pass


def _remove_chatgpt_oracle_scratch(temp_root: str) -> None:
    remover = subprocess.Popen(
        [sys.executable, "-c", "import shutil,sys; shutil.rmtree(sys.argv[1])", temp_root],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        result = remover.wait(timeout=DEFAULT_CHATGPT_ORACLE_FORCE_TERMINATION_TIMEOUT_SECONDS)
    except subprocess.TimeoutExpired as exc:
        remover.kill()
        try:
            remover.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass
        raise RuntimeError("Oracle browser scratch cleanup timed out.") from exc
    if result != 0 or Path(temp_root).exists():
        raise RuntimeError("Oracle browser scratch cleanup failed.")


def _cleanup_chatgpt_oracle_process(
    process: subprocess.Popen,
    temp_root: str,
) -> None:
    handles: Dict[int, int] = {}
    try:
        _chatgpt_oracle_owned_handles(process, temp_root, handles)
        if process.stdin is not None:
            process.stdin.close()
    except (BrokenPipeError, OSError):
        pass
    try:
        process.wait(timeout=DEFAULT_CHATGPT_ORACLE_CLEANUP_TIMEOUT_SECONDS)
    except (OSError, subprocess.TimeoutExpired):
        pass
    finally:
        try:
            # Run even after the helper exits: copied-profile workers and Chrome
            # may outlive it. Retain handles across TERM/KILL and PID reuse.
            _chatgpt_oracle_owned_handles(process, temp_root, handles)
            _signal_chatgpt_oracle_handles(handles, signal.SIGTERM)
            if handles:
                ready, _, _ = select.select(list(handles.values()), [], [], 1)
                _chatgpt_oracle_owned_handles(process, temp_root, handles)
                _signal_chatgpt_oracle_handles(handles, signal.SIGKILL)
                deadline = time.monotonic() + (DEFAULT_CHATGPT_ORACLE_FORCE_TERMINATION_TIMEOUT_SECONDS)
                pending = set(handles.values()) - set(ready)
                while pending and time.monotonic() < deadline:
                    ready, _, _ = select.select(list(pending), [], [], max(0, deadline - time.monotonic()))
                    pending.difference_update(ready)
                if pending:
                    raise RuntimeError("Oracle browser process cleanup timed out.")
            process.wait(timeout=1)
            _remove_chatgpt_oracle_scratch(temp_root)
        finally:
            for handle in handles.values():
                os.close(handle)
            for stream in (process.stdout, process.stderr):
                if stream is not None:
                    stream.close()


@contextmanager
def _chatgpt_oracle_browser_binding(  # noqa: PLR0915 - bounded owner lifecycle binding
    binding: ChatGPTConversationInitAccountBinding,
    *,
    history_task_state: Optional[SidecarTaskState] = None,
    pending_lifecycle_registry: Optional[Dict[str, Any]] = None,
    pending_lifecycle_registry_lock: Optional[Any] = None,
    operation_deadline: Optional[float] = None,
) -> Iterator[ChatGPTConversationInitResolvedBinding]:
    if binding.oracle_profile_path is None:
        if binding.cdp_endpoint is None or binding.page_target_id is None:
            raise RuntimeError("ChatGPT browser binding is incomplete.")
        yield ChatGPTConversationInitResolvedBinding(
            cdp_endpoint=binding.cdp_endpoint,
            page_target_id=binding.page_target_id,
        )
        return

    if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        raise RuntimeError("Oracle profile bindings require Linux process handles.")
    try:
        capability_handle = os.pidfd_open(os.getpid())
        try:
            signal.pidfd_send_signal(capability_handle, 0)
        finally:
            os.close(capability_handle)
    except OSError as exc:
        raise RuntimeError("Oracle process-handle supervision is unavailable.") from exc
    process: Optional[subprocess.Popen] = None
    temp_root = tempfile.mkdtemp(prefix="aawm-oracle-owner-")
    owner: Optional[_ChatGPTOracleBrowserOwner] = None
    supervised_history = _sidecar_task_state_is_admitted(history_task_state)
    if history_task_state is not None and not supervised_history:
        raise RuntimeError("Native history requires the admitted foreground sidecar state.")
    registry = history_task_state.pending_chatgpt_oracle_browser_owners if supervised_history else {}
    registry_lock = (
        history_task_state.pending_chatgpt_oracle_browser_owners_lock if supervised_history else threading.RLock()
    )
    try:
        private_home = Path(temp_root)
        # Keep Chrome's desktop/config state separate from the sidecar user's home.
        for directory_name in ("config", "cache"):
            (private_home / directory_name).mkdir(mode=0o700)
        child_env = {
            **os.environ,
            "HOME": temp_root,
            "XDG_CONFIG_HOME": str(private_home / "config"),
            "XDG_CACHE_HOME": str(private_home / "cache"),
            "TMPDIR": temp_root,
            CHATGPT_ORACLE_OWNER_ENV: temp_root,
        }
        try:
            process = subprocess.Popen(
                _chatgpt_oracle_startup_argv(binding),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                shell=False,
                close_fds=True,
                start_new_session=(os.name == "posix"),
                env=child_env,
            )
        except OSError as exc:
            raise RuntimeError("Oracle browser helper could not be started.") from exc
        owner = _ChatGPTOracleBrowserOwner(
            process,
            temp_root,
            registry,
            registry_lock,
            history_task_state if supervised_history else None,
            operation_deadline=operation_deadline,
        )
        # Publish the concrete owner before consuming startup output. Any
        # later history registration must resolve through this exact owner.
        if supervised_history:
            owner.publish()

        def startup_deadline() -> Optional[float]:
            deadlines = [
                candidate
                for candidate in (
                    owner.operation_deadline if owner is not None else None,
                    owner.shutdown_deadline if owner is not None else None,
                )
                if candidate is not None
            ]
            return min(deadlines) if deadlines else None

        resolved = _read_chatgpt_oracle_startup_binding(
            process,
            shutdown_deadline_getter=startup_deadline,
        )
        owner.bind(
            cdp_endpoint=resolved.cdp_endpoint,
            anchor_target_id=resolved.page_target_id,
        )
        capability = _ChatGPTOracleBrowserLifecycleCapability(owner)
        yield ChatGPTConversationInitResolvedBinding(
            cdp_endpoint=resolved.cdp_endpoint,
            page_target_id=resolved.page_target_id,
            lifecycle_capability=(capability if supervised_history else None),
        )
    finally:
        if owner is not None and owner.transferred:
            pass
        elif owner is not None:
            # Capture budgets are for observation, not Chrome teardown. After
            # history/init returns, give the owner a dedicated cleanup window
            # instead of leftover observation time.
            cleanup_deadline = time.monotonic() + DEFAULT_CHATGPT_ORACLE_CLEANUP_TIMEOUT_SECONDS
            if operation_deadline is not None:
                cleanup_deadline = min(
                    cleanup_deadline,
                    float(operation_deadline),
                )
            if owner.shutdown_deadline is not None:
                cleanup_deadline = min(
                    cleanup_deadline,
                    owner.shutdown_deadline,
                )
            completed = owner.finalize(cleanup_deadline)
            if not completed and supervised_history:
                with owner.pending_registry_lock:
                    transferred_already = owner.pending_registry.get(owner.owner_id) is owner
                if not transferred_already:
                    owner.transferred = True
                    owner.published = True
                    with owner.pending_registry_lock:
                        owner.pending_registry[owner.owner_id] = owner
            if not completed:
                raise OracleBrowserCleanupError(
                    owner.cleanup_error or "Oracle browser lifecycle cleanup remains pending."
                )
        elif process is not None:
            # An owner is created immediately after Popen. This branch only
            # covers a failure before that publication point.
            _cleanup_chatgpt_oracle_process(process, temp_root)
        else:
            _remove_chatgpt_oracle_scratch(temp_root)


class _ChatGPTNativeHistoryProbeArgumentParser(argparse.ArgumentParser):
    """Parse probe requests without exposing argparse diagnostics."""

    def _print_message(self, message: str, file: Any = None) -> None:
        del message, file

    def error(self, message: str) -> None:
        del message
        raise SystemExit(2)


def _build_parser(  # noqa: PLR0915
    *,
    suppress_errors: bool = False,
) -> argparse.ArgumentParser:
    parser_type = _ChatGPTNativeHistoryProbeArgumentParser if suppress_errors else argparse.ArgumentParser
    parser = parser_type(
        description=__doc__,
        allow_abbrev=not suppress_errors,
    )
    parser.add_argument(
        "--apply",
        dest="apply",
        action="store_true",
        default=_env_bool("AAWM_PROVIDER_STATUS_APPLY", True),
        help="Insert observations into Postgres. Defaults to AAWM_PROVIDER_STATUS_APPLY or true.",
    )
    parser.add_argument(
        "--dry-run",
        dest="apply",
        action="store_false",
        help="Collect and log a summary without inserting observations.",
    )
    parser.add_argument("--dsn", default=os.getenv("AAWM_PROVIDER_STATUS_DSN"))
    parser.add_argument(
        "--codex-quota-dsn",
        default=os.getenv("AAWM_CODEX_QUOTA_DSN"),
        help=(
            "Postgres DSN used only for direct Codex quota persistence. "
            "Defaults to AAWM_CODEX_QUOTA_DSN, then falls back to the general "
            "provider-status DSN."
        ),
    )
    parser.add_argument(
        "--schema-dsn",
        default=(os.getenv("AAWM_PROVIDER_STATUS_SCHEMA_DSN") or os.getenv("AAWM_DIRECT_DATABASE_URL")),
        help=(
            "Direct Postgres DSN for explicit provider-status schema setup. "
            "Defaults to AAWM_PROVIDER_STATUS_SCHEMA_DSN or AAWM_DIRECT_DATABASE_URL."
        ),
    )
    parser.add_argument(
        "--environment",
        default=os.getenv("AAWM_LITELLM_ENVIRONMENT", "dev"),
    )
    parser.add_argument(
        "--interval-seconds",
        type=float,
        default=_env_float("AAWM_PROVIDER_STATUS_INTERVAL_SECONDS", 300.0),
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=_env_float("AAWM_PROVIDER_STATUS_TIMEOUT", 2.0),
    )
    parser.add_argument(
        "--ping-count",
        type=int,
        default=_env_int("AAWM_PROVIDER_STATUS_PING_COUNT", 1),
    )
    parser.add_argument(
        "--ping-timeout",
        type=int,
        default=_env_int("AAWM_PROVIDER_STATUS_PING_TIMEOUT", 2),
    )
    parser.add_argument(
        "--skip-icmp",
        action="store_true",
        default=_env_bool("AAWM_PROVIDER_STATUS_SKIP_ICMP", False),
    )
    parser.add_argument(
        "--once",
        action="store_true",
        default=_env_bool("AAWM_PROVIDER_STATUS_ONCE", False),
        help="Run exactly one cycle, then exit.",
    )
    schema_group = parser.add_mutually_exclusive_group()
    schema_group.add_argument(
        "--setup-schema",
        dest="setup_schema",
        action="store_true",
        default=_env_bool("AAWM_PROVIDER_STATUS_SETUP_SCHEMA_ON_START", False),
        help=(
            "Run provider-status schema setup once before the loop starts. "
            "Defaults to AAWM_PROVIDER_STATUS_SETUP_SCHEMA_ON_START or false."
        ),
    )
    schema_group.add_argument(
        "--no-setup-schema",
        dest="setup_schema",
        action="store_false",
        help="Skip startup schema setup; steady-state cycles never run DDL.",
    )
    parser.add_argument(
        "--db-lock-timeout-ms",
        type=int,
        default=_env_int(
            "AAWM_PROVIDER_STATUS_DB_LOCK_TIMEOUT_MS",
            probes.DEFAULT_DB_LOCK_TIMEOUT_MS,
        ),
    )
    parser.add_argument(
        "--db-statement-timeout-ms",
        type=int,
        default=_env_int(
            "AAWM_PROVIDER_STATUS_DB_STATEMENT_TIMEOUT_MS",
            probes.DEFAULT_DB_STATEMENT_TIMEOUT_MS,
        ),
    )
    parser.add_argument(
        "--require-pgbouncer",
        action="store_true",
        default=_env_bool("AAWM_PROVIDER_STATUS_REQUIRE_PGBOUNCER", False),
        help=("Fail startup if steady-state writes do not resolve to the " "PgBouncer transaction pool."),
    )
    grok_group = parser.add_mutually_exclusive_group()
    grok_group.add_argument(
        "--grok-oidc-refresh-enabled",
        dest="grok_oidc_refresh_enabled",
        action="store_true",
        default=_env_bool("AAWM_GROK_OIDC_REFRESH_ENABLED", False),
        help=(
            "Run the Grok OIDC auth-file refresh task from this sidecar loop. "
            "Defaults to AAWM_GROK_OIDC_REFRESH_ENABLED or false."
        ),
    )
    grok_group.add_argument(
        "--no-grok-oidc-refresh",
        dest="grok_oidc_refresh_enabled",
        action="store_false",
        help="Disable the Grok OIDC auth-file refresh task.",
    )
    parser.add_argument(
        "--grok-oidc-auth-file",
        default=os.getenv("AAWM_GROK_OIDC_AUTH_FILE", DEFAULT_GROK_OIDC_AUTH_FILE),
        help=(
            "Grok CLI auth JSON file maintained by this sidecar. Defaults to "
            "AAWM_GROK_OIDC_AUTH_FILE, then native Grok auth-file env vars, "
            "GROK_HOME/auth.json, or ~/.grok/auth.json."
        ),
    )
    parser.add_argument(
        "--grok-oidc-lock-file",
        default=os.getenv("AAWM_GROK_OIDC_LOCK_FILE", DEFAULT_GROK_OIDC_LOCK_FILE),
        help=(
            "Lock file for sidecar Grok OIDC refresh writes. Defaults to "
            "AAWM_GROK_OIDC_LOCK_FILE or /home/zepfu/.grok/auth.json.lock."
        ),
    )
    parser.add_argument(
        "--grok-oidc-refresh-interval-seconds",
        type=float,
        default=_env_float(
            "AAWM_GROK_OIDC_REFRESH_INTERVAL_SECONDS",
            DEFAULT_GROK_OIDC_REFRESH_INTERVAL_SECONDS,
        ),
        help=(
            "Minimum seconds between Grok OIDC refresh attempts. Defaults to "
            "AAWM_GROK_OIDC_REFRESH_INTERVAL_SECONDS or 300."
        ),
    )
    parser.add_argument(
        "--grok-oidc-refresh-buffer-seconds",
        type=int,
        default=_env_int(
            "AAWM_GROK_OIDC_REFRESH_BUFFER_SECONDS",
            grok_oidc_refresh.DEFAULT_GROK_OIDC_REFRESH_BUFFER_SECONDS,
        ),
        help=(
            "Refresh buffer for non-forced Grok OIDC refreshes. Defaults to "
            "AAWM_GROK_OIDC_REFRESH_BUFFER_SECONDS or 300."
        ),
    )
    parser.add_argument(
        "--grok-oidc-force-refresh",
        action="store_true",
        default=_env_bool("AAWM_GROK_OIDC_FORCE_REFRESH", False),
        help=(
            "Refresh the Grok OIDC credential on every scheduled attempt even "
            "when the current access token is still valid."
        ),
    )
    parser.add_argument(
        "--grok-oidc-http-timeout-seconds",
        type=float,
        default=_env_float(
            "AAWM_GROK_OIDC_HTTP_TIMEOUT_SECONDS",
            DEFAULT_GROK_OIDC_HTTP_TIMEOUT_SECONDS,
        ),
        help=(
            "HTTP timeout for Grok OIDC token endpoint calls. Defaults to " "AAWM_GROK_OIDC_HTTP_TIMEOUT_SECONDS or 30."
        ),
    )
    codex_group = parser.add_mutually_exclusive_group()
    codex_group.add_argument(
        "--codex-oauth-refresh-enabled",
        dest="codex_oauth_refresh_enabled",
        action="store_true",
        default=_env_bool("AAWM_CODEX_OAUTH_REFRESH_ENABLED", False),
        help=(
            "Run the Codex OAuth auth-file refresh task from this sidecar "
            "loop. Defaults to AAWM_CODEX_OAUTH_REFRESH_ENABLED or false."
        ),
    )
    codex_group.add_argument(
        "--no-codex-oauth-refresh",
        dest="codex_oauth_refresh_enabled",
        action="store_false",
        help="Disable the Codex OAuth auth-file refresh task.",
    )
    parser.add_argument(
        "--codex-auth-file",
        default=os.getenv("AAWM_CODEX_AUTH_FILE", DEFAULT_CODEX_AUTH_FILE),
        help=(
            "Codex OAuth auth JSON file maintained by this sidecar. Defaults "
            "to AAWM_CODEX_AUTH_FILE, then LiteLLM/Codex auth-file env vars, "
            "token-dir env vars, or /home/zepfu/.codex/auth.json."
        ),
    )
    parser.add_argument(
        "--codex-lock-file",
        default=os.getenv("AAWM_CODEX_LOCK_FILE", DEFAULT_CODEX_LOCK_FILE),
        help=(
            "Lock file for sidecar Codex OAuth refresh writes. Defaults to "
            "AAWM_CODEX_LOCK_FILE or /home/zepfu/.codex/auth.json.lock."
        ),
    )
    parser.add_argument(
        "--codex-refresh-interval-seconds",
        type=float,
        default=_env_float(
            "AAWM_CODEX_OAUTH_REFRESH_INTERVAL_SECONDS",
            DEFAULT_CODEX_OAUTH_REFRESH_INTERVAL_SECONDS,
        ),
        help=(
            "Minimum seconds between Codex OAuth refresh attempts. Defaults "
            "to AAWM_CODEX_OAUTH_REFRESH_INTERVAL_SECONDS or 300."
        ),
    )
    parser.add_argument(
        "--codex-refresh-buffer-seconds",
        type=int,
        default=_env_int(
            "AAWM_CODEX_OAUTH_REFRESH_BUFFER_SECONDS",
            codex_oauth_refresh.DEFAULT_CODEX_REFRESH_BUFFER_SECONDS,
        ),
        help=(
            "Refresh buffer for non-forced Codex OAuth refreshes. Defaults to "
            "AAWM_CODEX_OAUTH_REFRESH_BUFFER_SECONDS or 300."
        ),
    )
    parser.add_argument(
        "--codex-force-refresh",
        action="store_true",
        default=_env_bool("AAWM_CODEX_OAUTH_FORCE_REFRESH", False),
        help=(
            "Refresh the Codex OAuth credential on every scheduled attempt "
            "even when the current access token is still valid."
        ),
    )
    parser.add_argument(
        "--codex-http-timeout-seconds",
        type=float,
        default=_env_float(
            "AAWM_CODEX_OAUTH_HTTP_TIMEOUT_SECONDS",
            DEFAULT_CODEX_OAUTH_HTTP_TIMEOUT_SECONDS,
        ),
        help=(
            "HTTP timeout for Codex OAuth token endpoint calls. Defaults to "
            "AAWM_CODEX_OAUTH_HTTP_TIMEOUT_SECONDS or 30."
        ),
    )
    xai_oauth_group = parser.add_mutually_exclusive_group()
    xai_oauth_group.add_argument(
        "--xai-oauth-refresh-enabled",
        dest="xai_oauth_refresh_enabled",
        action="store_true",
        default=_env_bool("AAWM_XAI_OAUTH_REFRESH_ENABLED", False),
        help=(
            "Run the managed xAI OAuth auth-file refresh task from this sidecar "
            "loop. Defaults to AAWM_XAI_OAUTH_REFRESH_ENABLED or false."
        ),
    )
    xai_oauth_group.add_argument(
        "--no-xai-oauth-refresh",
        dest="xai_oauth_refresh_enabled",
        action="store_false",
        help="Disable the managed xAI OAuth auth-file refresh task.",
    )
    parser.add_argument(
        "--xai-oauth-auth-file",
        default=None,
        help=(
            "Managed xAI OAuth auth JSON file maintained by this sidecar. "
            "When omitted, the shared resolver applies AAWM_XAI_OAUTH_AUTH_FILE, "
            "LiteLLM managed xAI auth-file env vars, then the portable default."
        ),
    )
    parser.add_argument(
        "--xai-oauth-lock-file",
        default=None,
        help=(
            "Lock file for sidecar managed xAI OAuth refresh writes. When "
            "omitted, the shared resolver derives a canonical sibling of the "
            "resolved auth file; AAWM_XAI_OAUTH_LOCK_FILE must resolve to that "
            "same sibling when supplied."
        ),
    )
    parser.add_argument(
        "--xai-oauth-scope",
        default=None,
        help=(
            "Managed xAI OAuth credential scope. When omitted, the shared "
            "resolver applies AAWM_XAI_OAUTH_SCOPE, LITELLM_XAI_OAUTH_SCOPE, "
            "then the Grok subscription scope."
        ),
    )
    parser.add_argument(
        "--xai-oauth-refresh-interval-seconds",
        type=float,
        default=_env_float(
            "AAWM_XAI_OAUTH_REFRESH_INTERVAL_SECONDS",
            DEFAULT_XAI_OAUTH_REFRESH_INTERVAL_SECONDS,
        ),
        help=(
            "Minimum seconds between managed xAI OAuth refresh attempts. "
            "Defaults to AAWM_XAI_OAUTH_REFRESH_INTERVAL_SECONDS or 300."
        ),
    )
    parser.add_argument(
        "--xai-oauth-refresh-buffer-seconds",
        type=int,
        default=_env_int(
            "AAWM_XAI_OAUTH_REFRESH_BUFFER_SECONDS",
            xai_oauth_refresh.DEFAULT_XAI_OAUTH_REFRESH_BUFFER_SECONDS,
        ),
        help=(
            "Refresh buffer for non-forced managed xAI OAuth refreshes. "
            "Defaults to AAWM_XAI_OAUTH_REFRESH_BUFFER_SECONDS or 300."
        ),
    )
    parser.add_argument(
        "--xai-oauth-force-refresh",
        action="store_true",
        default=_env_bool("AAWM_XAI_OAUTH_FORCE_REFRESH", False),
        help=(
            "Refresh the managed xAI OAuth credential on every scheduled "
            "attempt even when the current access token is still valid."
        ),
    )
    parser.add_argument(
        "--xai-oauth-http-timeout-seconds",
        type=float,
        default=_env_float(
            "AAWM_XAI_OAUTH_HTTP_TIMEOUT_SECONDS",
            DEFAULT_XAI_OAUTH_HTTP_TIMEOUT_SECONDS,
        ),
        help=(
            "HTTP timeout for managed xAI OAuth token endpoint calls. Defaults "
            "to AAWM_XAI_OAUTH_HTTP_TIMEOUT_SECONDS or 30."
        ),
    )
    kimi_oauth_group = parser.add_mutually_exclusive_group()
    kimi_oauth_group.add_argument(
        "--kimi-oauth-refresh-enabled",
        dest="kimi_oauth_refresh_enabled",
        action="store_true",
        default=_env_bool("AAWM_KIMI_OAUTH_REFRESH_ENABLED", False),
        help=(
            "Run the Kimi OAuth auth-file refresh task from this sidecar loop. "
            "Defaults to AAWM_KIMI_OAUTH_REFRESH_ENABLED or false."
        ),
    )
    kimi_oauth_group.add_argument(
        "--no-kimi-oauth-refresh",
        dest="kimi_oauth_refresh_enabled",
        action="store_false",
        help="Disable the Kimi OAuth auth-file refresh task.",
    )
    nous_oauth_group = parser.add_mutually_exclusive_group()
    nous_oauth_group.add_argument(
        "--nous-oauth-refresh-enabled",
        dest="nous_oauth_refresh_enabled",
        action="store_true",
        default=_env_bool("AAWM_NOUS_OAUTH_REFRESH_ENABLED", False),
        help=(
            "Run the Hermes Nous Portal OAuth auth-file refresh task from this "
            "sidecar loop. Defaults to AAWM_NOUS_OAUTH_REFRESH_ENABLED or false."
        ),
    )
    nous_oauth_group.add_argument(
        "--no-nous-oauth-refresh",
        dest="nous_oauth_refresh_enabled",
        action="store_false",
        help="Disable the Hermes Nous Portal OAuth auth-file refresh task.",
    )
    parser.add_argument(
        "--nous-oauth-auth-file",
        dest="nous_oauth_auth_file",
        default=DEFAULT_NOUS_OAUTH_AUTH_FILE,
        help=(
            "Hermes Nous Portal OAuth auth JSON file maintained by this sidecar. "
            "Explicit path, then AAWM_NOUS_OAUTH_AUTH_FILE, "
            "LITELLM_NOUS_OAUTH_AUTH_FILE, LITELLM_HERMES_AUTH_FILE, "
            "AAWM_HERMES_AUTH_FILE, or ~/.hermes/auth.json."
        ),
    )
    parser.add_argument(
        "--nous-oauth-lock-file",
        dest="nous_oauth_lock_file",
        default=os.getenv("AAWM_NOUS_OAUTH_LOCK_FILE", DEFAULT_NOUS_OAUTH_LOCK_FILE),
        help=(
            "Lock file for sidecar Hermes Nous Portal OAuth refresh writes. "
            "Defaults to AAWM_NOUS_OAUTH_LOCK_FILE or ~/.hermes/auth.lock."
        ),
    )
    parser.add_argument(
        "--nous-oauth-refresh-interval-seconds",
        type=float,
        default=_env_float(
            "AAWM_NOUS_OAUTH_REFRESH_INTERVAL_SECONDS",
            DEFAULT_NOUS_OAUTH_REFRESH_INTERVAL_SECONDS,
        ),
        help=(
            "Minimum seconds between Hermes Nous Portal OAuth refresh attempts. "
            "Defaults to AAWM_NOUS_OAUTH_REFRESH_INTERVAL_SECONDS or 300."
        ),
    )
    parser.add_argument(
        "--nous-oauth-refresh-buffer-seconds",
        type=int,
        default=_env_int(
            "AAWM_NOUS_OAUTH_REFRESH_BUFFER_SECONDS",
            nous_oauth_refresh.DEFAULT_NOUS_OAUTH_REFRESH_BUFFER_SECONDS,
        ),
        help=(
            "Refresh buffer for non-forced Hermes Nous Portal OAuth refreshes. "
            "Defaults to AAWM_NOUS_OAUTH_REFRESH_BUFFER_SECONDS or 300."
        ),
    )
    parser.add_argument(
        "--nous-oauth-force-refresh",
        action="store_true",
        default=_env_bool("AAWM_NOUS_OAUTH_FORCE_REFRESH", False),
        help=(
            "Refresh the Hermes Nous Portal OAuth credential on every scheduled "
            "attempt even when the current access token is still valid."
        ),
    )
    parser.add_argument(
        "--nous-oauth-http-timeout-seconds",
        type=float,
        default=_env_float(
            "AAWM_NOUS_OAUTH_HTTP_TIMEOUT_SECONDS",
            DEFAULT_NOUS_OAUTH_HTTP_TIMEOUT_SECONDS,
        ),
        help=(
            "HTTP timeout for Hermes Nous Portal OAuth token endpoint calls. "
            "Defaults to AAWM_NOUS_OAUTH_HTTP_TIMEOUT_SECONDS or 30."
        ),
    )
    cursor_auth_group = parser.add_mutually_exclusive_group()
    cursor_auth_group.add_argument(
        "--cursor-agent-auth-refresh-enabled",
        dest="cursor_agent_auth_refresh_enabled",
        action="store_true",
        default=_env_bool("AAWM_CURSOR_AGENT_AUTH_REFRESH_ENABLED", False),
        help=(
            "Run the Cursor Agent auth refresh task from this sidecar loop. "
            "Defaults to AAWM_CURSOR_AGENT_AUTH_REFRESH_ENABLED or false."
        ),
    )
    cursor_auth_group.add_argument(
        "--no-cursor-agent-auth-refresh",
        dest="cursor_agent_auth_refresh_enabled",
        action="store_false",
        help="Disable the Cursor Agent auth refresh task.",
    )
    parser.add_argument(
        "--cursor-agent-auth-file",
        dest="cursor_agent_auth_file",
        default=os.getenv(
            "AAWM_CURSOR_AGENT_AUTH_FILE",
            cursor_agent_auth_refresh.DEFAULT_CURSOR_AGENT_AUTH_FILE,
        ),
        help=(
            "Cursor Agent auth JSON file maintained by this sidecar. Defaults "
            "to AAWM_CURSOR_AGENT_AUTH_FILE or the reviewed sidecar path."
        ),
    )
    parser.add_argument(
        "--cursor-agent-auth-lock-file",
        dest="cursor_agent_auth_lock_file",
        default=os.getenv(
            "AAWM_CURSOR_AGENT_AUTH_LOCK_FILE",
            cursor_agent_auth_refresh.DEFAULT_CURSOR_AGENT_AUTH_LOCK_FILE,
        ),
        help=(
            "Lock file for sidecar Cursor Agent auth refresh writes. Defaults "
            "to AAWM_CURSOR_AGENT_AUTH_LOCK_FILE or the reviewed sidecar lock."
        ),
    )
    parser.add_argument(
        "--cursor-agent-auth-refresh-interval-seconds",
        type=float,
        default=_env_float(
            "AAWM_CURSOR_AGENT_AUTH_REFRESH_INTERVAL_SECONDS",
            DEFAULT_CURSOR_AGENT_AUTH_REFRESH_INTERVAL_SECONDS,
        ),
        help=(
            "Minimum seconds between Cursor Agent auth refresh attempts. This "
            "cadence is independent of the generic provider poll interval and "
            "defaults to AAWM_CURSOR_AGENT_AUTH_REFRESH_INTERVAL_SECONDS or 300."
        ),
    )
    parser.add_argument(
        "--cursor-agent-auth-refresh-buffer-seconds",
        type=int,
        default=_env_int(
            "AAWM_CURSOR_AGENT_AUTH_REFRESH_BUFFER_SECONDS",
            DEFAULT_CURSOR_AGENT_AUTH_REFRESH_BUFFER_SECONDS,
        ),
        help=(
            "Refresh buffer for non-forced Cursor Agent auth refreshes. "
            "Defaults to AAWM_CURSOR_AGENT_AUTH_REFRESH_BUFFER_SECONDS or 300."
        ),
    )
    parser.add_argument(
        "--cursor-agent-auth-force-refresh",
        action="store_true",
        default=_env_bool("AAWM_CURSOR_AGENT_AUTH_FORCE_REFRESH", False),
        help=(
            "Refresh the Cursor Agent credential on every scheduled attempt "
            "even when its access token is still valid."
        ),
    )
    parser.add_argument(
        "--cursor-agent-auth-http-timeout-seconds",
        type=float,
        default=_env_float(
            "AAWM_CURSOR_AGENT_AUTH_HTTP_TIMEOUT_SECONDS",
            DEFAULT_CURSOR_AGENT_AUTH_HTTP_TIMEOUT_SECONDS,
        ),
        help=(
            "HTTP timeout for Cursor Agent auth exchanges. Defaults to "
            "AAWM_CURSOR_AGENT_AUTH_HTTP_TIMEOUT_SECONDS or 30."
        ),
    )
    provider_auth_health_group = parser.add_mutually_exclusive_group()
    provider_auth_health_group.add_argument(
        "--provider-auth-health-poll-enabled",
        dest="provider_auth_health_poll_enabled",
        action="store_true",
        default=_env_bool("AAWM_PROVIDER_AUTH_HEALTH_POLL_ENABLED", False),
        help=(
            "Read configured OAuth credential files and persist sanitized health "
            "observations without refreshing, locks, metadata repair, or HTTP."
        ),
    )
    provider_auth_health_group.add_argument(
        "--no-provider-auth-health-poll",
        dest="provider_auth_health_poll_enabled",
        action="store_false",
        help="Disable passive provider OAuth credential health observations.",
    )
    parser.add_argument(
        "--provider-auth-health-poll-interval-seconds",
        type=float,
        default=_env_float(
            "AAWM_PROVIDER_AUTH_HEALTH_POLL_INTERVAL_SECONDS",
            DEFAULT_PROVIDER_AUTH_HEALTH_POLL_INTERVAL_SECONDS,
        ),
        help=(
            "Minimum seconds between passive OAuth credential health polls. "
            "Defaults to AAWM_PROVIDER_AUTH_HEALTH_POLL_INTERVAL_SECONDS or 3600."
        ),
    )
    parser.add_argument(
        "--kimi-oauth-auth-file",
        default=None,
        help=(
            "Kimi OAuth auth JSON file maintained by this sidecar. Defaults to "
            "AAWM_KIMI_OAUTH_AUTH_FILE or "
            "~/.kimi-code/credentials/kimi-code.json."
        ),
    )
    parser.add_argument(
        "--kimi-oauth-lock-file",
        default=os.getenv("AAWM_KIMI_OAUTH_LOCK_FILE", DEFAULT_KIMI_OAUTH_LOCK_FILE),
        help=(
            "Native Kimi OAuth lock sentinel for sidecar refresh writes. "
            "Defaults to AAWM_KIMI_OAUTH_LOCK_FILE or "
            "~/.kimi-code/oauth/kimi-code."
        ),
    )
    parser.add_argument(
        "--kimi-oauth-refresh-interval-seconds",
        type=float,
        default=_env_float(
            "AAWM_KIMI_OAUTH_REFRESH_INTERVAL_SECONDS",
            DEFAULT_KIMI_OAUTH_REFRESH_INTERVAL_SECONDS,
        ),
        help=(
            "Minimum seconds between Kimi OAuth refresh attempts. Defaults to "
            "AAWM_KIMI_OAUTH_REFRESH_INTERVAL_SECONDS or 300."
        ),
    )
    parser.add_argument(
        "--kimi-oauth-force-refresh",
        action="store_true",
        default=_env_bool("AAWM_KIMI_OAUTH_FORCE_REFRESH", False),
        help=(
            "Refresh the Kimi OAuth credential on every scheduled attempt even "
            "when the current credential is still valid."
        ),
    )
    parser.add_argument(
        "--kimi-oauth-http-timeout-seconds",
        type=float,
        default=_env_float(
            "AAWM_KIMI_OAUTH_HTTP_TIMEOUT_SECONDS",
            DEFAULT_KIMI_OAUTH_HTTP_TIMEOUT_SECONDS,
        ),
        help=(
            "HTTP timeout for Kimi OAuth token endpoint calls. Defaults to "
            "AAWM_KIMI_OAUTH_HTTP_TIMEOUT_SECONDS or 30."
        ),
    )
    kimi_usage_group = parser.add_mutually_exclusive_group()
    kimi_usage_group.add_argument(
        "--kimi-usage-poll-enabled",
        dest="kimi_usage_poll_enabled",
        action="store_true",
        default=_env_bool(
            "AAWM_KIMI_USAGE_POLL_ENABLED",
            DEFAULT_KIMI_USAGE_POLL_ENABLED,
        ),
        help=(
            "Read native Kimi Code usage quotas using the existing Kimi OAuth "
            "credential. Defaults to AAWM_KIMI_USAGE_POLL_ENABLED or false."
        ),
    )
    kimi_usage_group.add_argument(
        "--no-kimi-usage-poll",
        dest="kimi_usage_poll_enabled",
        action="store_false",
        help="Disable native Kimi Code usage polling.",
    )
    parser.add_argument(
        "--kimi-usage-poll-interval-seconds",
        type=float,
        default=_env_float(
            "AAWM_KIMI_USAGE_POLL_INTERVAL_SECONDS",
            DEFAULT_KIMI_USAGE_POLL_INTERVAL_SECONDS,
        ),
        help=(
            "Minimum seconds between Kimi Code usage poll attempts. Defaults to "
            "AAWM_KIMI_USAGE_POLL_INTERVAL_SECONDS or 600."
        ),
    )
    parser.add_argument(
        "--kimi-usage-poll-http-timeout-seconds",
        type=float,
        default=_env_float(
            "AAWM_KIMI_USAGE_POLL_HTTP_TIMEOUT_SECONDS",
            DEFAULT_KIMI_USAGE_POLL_HTTP_TIMEOUT_SECONDS,
        ),
        help=(
            "HTTP timeout for Kimi Code usage polling. Defaults to " "AAWM_KIMI_USAGE_POLL_HTTP_TIMEOUT_SECONDS or 30."
        ),
    )
    zai_coding_plan_quota_group = parser.add_mutually_exclusive_group()
    zai_coding_plan_quota_group.add_argument(
        "--zai-coding-plan-quota-poll-enabled",
        dest="zai_coding_plan_quota_poll_enabled",
        action="store_true",
        default=_env_bool(
            "AAWM_ZAI_CODING_PLAN_QUOTA_POLL_ENABLED",
            DEFAULT_ZAI_CODING_PLAN_QUOTA_POLL_ENABLED,
        ),
        help=(
            "Poll Z.AI Coding Plan quota telemetry with the coding-plan API "
            "key. Defaults to AAWM_ZAI_CODING_PLAN_QUOTA_POLL_ENABLED or false."
        ),
    )
    zai_coding_plan_quota_group.add_argument(
        "--no-zai-coding-plan-quota-poll",
        dest="zai_coding_plan_quota_poll_enabled",
        action="store_false",
        help="Disable Z.AI Coding Plan quota polling.",
    )
    parser.add_argument(
        "--zai-coding-plan-quota-poll-interval-seconds",
        type=float,
        default=_env_float(
            "AAWM_ZAI_CODING_PLAN_QUOTA_POLL_INTERVAL_SECONDS",
            DEFAULT_ZAI_CODING_PLAN_QUOTA_POLL_INTERVAL_SECONDS,
        ),
        help=(
            "Minimum seconds between Z.AI Coding Plan quota poll attempts. "
            "Defaults to AAWM_ZAI_CODING_PLAN_QUOTA_POLL_INTERVAL_SECONDS or 600."
        ),
    )
    parser.add_argument(
        "--zai-coding-plan-quota-poll-http-timeout-seconds",
        type=float,
        default=_env_float(
            "AAWM_ZAI_CODING_PLAN_QUOTA_POLL_HTTP_TIMEOUT_SECONDS",
            DEFAULT_ZAI_CODING_PLAN_QUOTA_POLL_HTTP_TIMEOUT_SECONDS,
        ),
        help=(
            "HTTP timeout for Z.AI Coding Plan quota polling. Defaults to "
            "AAWM_ZAI_CODING_PLAN_QUOTA_POLL_HTTP_TIMEOUT_SECONDS or 30."
        ),
    )
    parser.add_argument(
        "--zai-coding-plan-quota-url",
        default=(os.getenv("AAWM_ZAI_CODING_PLAN_QUOTA_URL") or DEFAULT_ZAI_CODING_PLAN_QUOTA_URL),
        help=(
            "Z.AI Coding Plan quota endpoint. Defaults to "
            "AAWM_ZAI_CODING_PLAN_QUOTA_URL or the OpenQuota quota/limit path."
        ),
    )
    parser.add_argument(
        "--zai-coding-plan-subscription-url",
        default=(os.getenv("AAWM_ZAI_CODING_PLAN_SUBSCRIPTION_URL") or DEFAULT_ZAI_CODING_PLAN_SUBSCRIPTION_URL),
        help=(
            "Z.AI Coding Plan subscription endpoint. Defaults to "
            "AAWM_ZAI_CODING_PLAN_SUBSCRIPTION_URL or the subscription list path."
        ),
    )
    alibaba_quota_group = parser.add_mutually_exclusive_group()
    alibaba_quota_group.add_argument(
        "--alibaba-quota-poll-enabled",
        dest="alibaba_quota_poll_enabled",
        action="store_true",
        default=_env_bool(
            "AAWM_ALIBABA_QUOTA_POLL_ENABLED",
            DEFAULT_ALIBABA_QUOTA_POLL_ENABLED,
        ),
        help=("Poll Alibaba Token Plan console quota telemetry with a RAM-minted " "console Bearer token."),
    )
    alibaba_quota_group.add_argument(
        "--no-alibaba-quota-poll",
        dest="alibaba_quota_poll_enabled",
        action="store_false",
        help="Disable Alibaba Token Plan quota polling.",
    )
    parser.add_argument(
        "--alibaba-quota-poll-interval-seconds",
        type=float,
        default=_env_float(
            "AAWM_ALIBABA_QUOTA_POLL_INTERVAL_SECONDS",
            DEFAULT_ALIBABA_QUOTA_POLL_INTERVAL_SECONDS,
        ),
        help=(
            "Minimum seconds between Alibaba usage and reset-card inventory "
            "polls. Defaults to "
            "AAWM_ALIBABA_QUOTA_POLL_INTERVAL_SECONDS or 600."
        ),
    )
    parser.add_argument(
        "--alibaba-subscription-poll-interval-seconds",
        type=float,
        default=_env_float(
            "AAWM_ALIBABA_SUBSCRIPTION_POLL_INTERVAL_SECONDS",
            DEFAULT_ALIBABA_SUBSCRIPTION_POLL_INTERVAL_SECONDS,
        ),
        help=(
            "Minimum seconds between Alibaba subscription metadata refreshes. "
            "Defaults to AAWM_ALIBABA_SUBSCRIPTION_POLL_INTERVAL_SECONDS or 21600."
        ),
    )
    parser.add_argument(
        "--alibaba-quota-poll-http-timeout-seconds",
        type=float,
        default=_env_float(
            "AAWM_ALIBABA_QUOTA_POLL_HTTP_TIMEOUT_SECONDS",
            DEFAULT_ALIBABA_QUOTA_POLL_HTTP_TIMEOUT_SECONDS,
        ),
        help=(
            "HTTP timeout for Alibaba console quota calls. Defaults to "
            "AAWM_ALIBABA_QUOTA_POLL_HTTP_TIMEOUT_SECONDS or 30."
        ),
    )
    parser.add_argument(
        "--alibaba-quota-gateway-url",
        default=os.getenv(
            "AAWM_ALIBABA_QUOTA_GATEWAY_URL",
            DEFAULT_ALIBABA_QUOTA_GATEWAY_URL,
        ),
        help=(
            "Alibaba ModelStudio CLI gateway URL. Defaults to "
            "AAWM_ALIBABA_QUOTA_GATEWAY_URL or the Singapore /cli/api.json "
            "gateway."
        ),
    )
    parser.add_argument(
        "--alibaba-quota-poll-max-attempts",
        type=int,
        default=_env_int(
            "AAWM_ALIBABA_QUOTA_POLL_MAX_ATTEMPTS",
            DEFAULT_ALIBABA_QUOTA_POLL_MAX_ATTEMPTS,
        ),
        help=("Maximum attempts for one Alibaba endpoint call, including " "transient retries."),
    )
    parser.add_argument(
        "--alibaba-quota-poll-retry-backoff-seconds",
        type=float,
        default=_env_float(
            "AAWM_ALIBABA_QUOTA_POLL_RETRY_BACKOFF_SECONDS",
            DEFAULT_ALIBABA_QUOTA_POLL_RETRY_BACKOFF_SECONDS,
        ),
        help="Base backoff seconds between retryable Alibaba quota failures.",
    )
    billing_group = parser.add_mutually_exclusive_group()
    billing_group.add_argument(
        "--grok-billing-poll-enabled",
        dest="grok_billing_poll_enabled",
        action="store_true",
        default=_env_bool(
            "AAWM_GROK_BILLING_POLL_ENABLED",
            DEFAULT_GROK_BILLING_POLL_ENABLED,
        ),
        help=(
            "Run the ten-minute (600-second) Grok billing poll from this sidecar loop. "
            "Defaults to AAWM_GROK_BILLING_POLL_ENABLED or false."
        ),
    )
    billing_group.add_argument(
        "--no-grok-billing-poll",
        dest="grok_billing_poll_enabled",
        action="store_false",
        help="Disable the ten-minute Grok billing poll task.",
    )
    parser.add_argument(
        "--grok-billing-poll-interval-seconds",
        type=float,
        default=_env_float(
            "AAWM_GROK_BILLING_POLL_INTERVAL_SECONDS",
            DEFAULT_GROK_BILLING_POLL_INTERVAL_SECONDS,
        ),
        help=(
            "Minimum seconds between Grok billing poll attempts. Defaults to "
            "AAWM_GROK_BILLING_POLL_INTERVAL_SECONDS or 600."
        ),
    )
    parser.add_argument(
        "--grok-billing-poll-http-timeout-seconds",
        type=float,
        default=_env_float(
            "AAWM_GROK_BILLING_POLL_HTTP_TIMEOUT_SECONDS",
            DEFAULT_GROK_BILLING_POLL_HTTP_TIMEOUT_SECONDS,
        ),
        help=(
            "HTTP timeout for Grok billing poll calls. Defaults to "
            "AAWM_GROK_BILLING_POLL_HTTP_TIMEOUT_SECONDS or 30."
        ),
    )
    parser.add_argument(
        "--grok-billing-url",
        default=os.getenv("AAWM_GROK_BILLING_URL", DEFAULT_GROK_BILLING_URL),
        help=(
            "Grok billing endpoint polled by the sidecar. Defaults to "
            "AAWM_GROK_BILLING_URL or the Grok CLI credits billing URL."
        ),
    )
    parser.add_argument(
        "--grok-billing-client-version",
        default=None,
        help=(
            "Explicit Grok CLI client-version override for billing polls. "
            "Without this option, each request resolves "
            "AAWM_GROK_BILLING_CLIENT_VERSION, "
            "LITELLM_XAI_GROK_CLIENT_VERSION, GROK_CLIENT_VERSION, then the "
            "validated native-version cache."
        ),
    )
    parser.add_argument(
        "--grok-billing-client-identifier",
        default=os.getenv(
            "AAWM_GROK_BILLING_CLIENT_IDENTIFIER",
            os.getenv(
                "LITELLM_XAI_GROK_CLIENT_IDENTIFIER",
                DEFAULT_GROK_BILLING_CLIENT_IDENTIFIER,
            ),
        ),
        help=(
            "Grok CLI client identifier header for billing polls. Defaults to "
            "AAWM_GROK_BILLING_CLIENT_IDENTIFIER, LITELLM_XAI_GROK_CLIENT_IDENTIFIER, "
            "or grok-cli."
        ),
    )
    parser.add_argument(
        "--grok-billing-xai-token-auth",
        default=os.getenv(
            "AAWM_GROK_BILLING_XAI_TOKEN_AUTH",
            os.getenv(
                "LITELLM_XAI_GROK_XAI_TOKEN_AUTH",
                DEFAULT_GROK_BILLING_XAI_TOKEN_AUTH,
            ),
        ),
        help=(
            "x-xai-token-auth header value for billing polls. Defaults to "
            "AAWM_GROK_BILLING_XAI_TOKEN_AUTH, LITELLM_XAI_GROK_XAI_TOKEN_AUTH, "
            "or xai-grok-cli."
        ),
    )
    parser.add_argument(
        "--grok-billing-model",
        default=os.getenv("AAWM_GROK_BILLING_MODEL", DEFAULT_GROK_BILLING_MODEL),
        help=("Model label stored with Grok billing snapshots. Defaults to " "AAWM_GROK_BILLING_MODEL or grok-build."),
    )
    parser.add_argument(
        "--grok-billing-http-method",
        default=os.getenv(
            "AAWM_GROK_BILLING_HTTP_METHOD",
            DEFAULT_GROK_BILLING_HTTP_METHOD,
        ),
        help=("HTTP method used for Grok billing poll requests. Defaults to " "AAWM_GROK_BILLING_HTTP_METHOD or GET."),
    )
    billing_override_group = parser.add_mutually_exclusive_group()
    billing_override_group.add_argument(
        "--grok-billing-include-model-override",
        dest="grok_billing_include_model_override",
        action="store_true",
        default=_env_bool(
            "AAWM_GROK_BILLING_INCLUDE_MODEL_OVERRIDE",
            True,
        ),
        help=(
            "Include native Grok billing request-shape headers on billing poll "
            "requests. Defaults to AAWM_GROK_BILLING_INCLUDE_MODEL_OVERRIDE or "
            "true."
        ),
    )
    billing_override_group.add_argument(
        "--no-grok-billing-include-model-override",
        dest="grok_billing_include_model_override",
        action="store_false",
        help="Omit x-grok-model-override from Grok billing poll requests.",
    )
    parser.add_argument(
        "--grok-billing-poll-max-attempts",
        type=int,
        default=_env_int(
            "AAWM_GROK_BILLING_POLL_MAX_ATTEMPTS",
            DEFAULT_GROK_BILLING_POLL_MAX_ATTEMPTS,
        ),
        help=(
            "Maximum Grok billing poll attempts per scheduled run, including "
            "retries. Defaults to AAWM_GROK_BILLING_POLL_MAX_ATTEMPTS or 3."
        ),
    )
    parser.add_argument(
        "--grok-billing-poll-retry-backoff-seconds",
        type=float,
        default=_env_float(
            "AAWM_GROK_BILLING_POLL_RETRY_BACKOFF_SECONDS",
            DEFAULT_GROK_BILLING_POLL_RETRY_BACKOFF_SECONDS,
        ),
        help=(
            "Base backoff seconds between retryable Grok billing poll failures. "
            "Defaults to AAWM_GROK_BILLING_POLL_RETRY_BACKOFF_SECONDS or 0.5."
        ),
    )
    xai_reset_group = parser.add_mutually_exclusive_group()
    xai_reset_group.add_argument(
        "--xai-reset-poll-enabled",
        dest="xai_reset_poll_enabled",
        action="store_true",
        default=_env_bool(
            "AAWM_XAI_RESET_POLL_ENABLED",
            DEFAULT_XAI_RESET_POLL_ENABLED,
        ),
        help=(
            "Poll grok.com GetRemainingResets for banked usage-limit reset "
            "tokens. Reuses AAWM_GROK_OIDC_AUTH_FILE. Defaults to "
            "AAWM_XAI_RESET_POLL_ENABLED or false."
        ),
    )
    xai_reset_group.add_argument(
        "--no-xai-reset-poll",
        dest="xai_reset_poll_enabled",
        action="store_false",
        help="Disable the Grok GetRemainingResets poll task.",
    )
    parser.add_argument(
        "--xai-reset-poll-interval-seconds",
        type=float,
        default=_env_float(
            "AAWM_XAI_RESET_POLL_INTERVAL_SECONDS",
            DEFAULT_XAI_RESET_POLL_INTERVAL_SECONDS,
        ),
        help=(
            "Minimum seconds between Grok GetRemainingResets poll attempts. "
            "Defaults to AAWM_XAI_RESET_POLL_INTERVAL_SECONDS or 600."
        ),
    )
    parser.add_argument(
        "--xai-reset-poll-http-timeout-seconds",
        type=float,
        default=_env_float(
            "AAWM_XAI_RESET_POLL_HTTP_TIMEOUT_SECONDS",
            DEFAULT_XAI_RESET_POLL_HTTP_TIMEOUT_SECONDS,
        ),
        help=(
            "HTTP timeout for Grok GetRemainingResets poll calls. Defaults to "
            "AAWM_XAI_RESET_POLL_HTTP_TIMEOUT_SECONDS or 30."
        ),
    )
    parser.add_argument(
        "--xai-reset-poll-url",
        default=os.getenv("AAWM_XAI_RESET_POLL_URL", DEFAULT_XAI_RESET_POLL_URL),
        help=(
            "Grok GetRemainingResets gRPC-Web endpoint. Defaults to "
            "AAWM_XAI_RESET_POLL_URL or the grok.com ConsumerUiSvc URL."
        ),
    )
    parser.add_argument(
        "--xai-reset-poll-max-attempts",
        type=int,
        default=_env_int(
            "AAWM_XAI_RESET_POLL_MAX_ATTEMPTS",
            XAI_RESET_POLL_ATTEMPTS,
        ),
        help=(
            "Maximum Grok GetRemainingResets poll attempts per scheduled run, "
            "including retries. Defaults to AAWM_XAI_RESET_POLL_MAX_ATTEMPTS "
            "or 3."
        ),
    )
    cursor_usage_group = parser.add_mutually_exclusive_group()
    cursor_usage_group.add_argument(
        "--cursor-agent-usage-poll-enabled",
        dest="cursor_agent_usage_poll_enabled",
        action="store_true",
        default=_env_bool(
            "AAWM_CURSOR_AGENT_USAGE_POLL_ENABLED",
            DEFAULT_CURSOR_AGENT_USAGE_POLL_ENABLED,
        ),
        help=(
            "Poll Cursor Dashboard GetCurrentPeriodUsage into "
            "rate_limit_observations. Disabled by default so the sidecar "
            "does not send live dashboard traffic. Defaults to "
            "AAWM_CURSOR_AGENT_USAGE_POLL_ENABLED or false."
        ),
    )
    cursor_usage_group.add_argument(
        "--no-cursor-agent-usage-poll",
        dest="cursor_agent_usage_poll_enabled",
        action="store_false",
        help="Disable Cursor Agent monthly usage polling.",
    )
    parser.add_argument(
        "--cursor-agent-usage-poll-interval-seconds",
        type=float,
        default=_env_float(
            "AAWM_CURSOR_AGENT_USAGE_POLL_INTERVAL_SECONDS",
            DEFAULT_CURSOR_AGENT_USAGE_POLL_INTERVAL_SECONDS,
        ),
        help=(
            "Minimum seconds between Cursor Agent usage poll attempts. "
            "Defaults to AAWM_CURSOR_AGENT_USAGE_POLL_INTERVAL_SECONDS or 600."
        ),
    )
    parser.add_argument(
        "--cursor-agent-usage-poll-http-timeout-seconds",
        type=float,
        default=_env_float(
            "AAWM_CURSOR_AGENT_USAGE_POLL_HTTP_TIMEOUT_SECONDS",
            DEFAULT_CURSOR_AGENT_USAGE_POLL_HTTP_TIMEOUT_SECONDS,
        ),
        help=(
            "HTTP timeout for Cursor Dashboard usage polling. Defaults to "
            "AAWM_CURSOR_AGENT_USAGE_POLL_HTTP_TIMEOUT_SECONDS or 30."
        ),
    )
    parser.add_argument(
        "--cursor-agent-usage-dashboard-url",
        default=os.getenv(
            "AAWM_CURSOR_AGENT_USAGE_DASHBOARD_URL",
            DEFAULT_CURSOR_AGENT_USAGE_DASHBOARD_URL,
        ),
        help=(
            "Cursor Dashboard host for GetCurrentPeriodUsage. Defaults to "
            "AAWM_CURSOR_AGENT_USAGE_DASHBOARD_URL or https://api2.cursor.sh. "
            "This is not the agentn turn host and not Cloud Agents /v0/me."
        ),
    )
    chatgpt_init_group = parser.add_mutually_exclusive_group()
    chatgpt_init_group.add_argument(
        "--chatgpt-conversation-init-poll-enabled",
        dest="chatgpt_conversation_init_poll_enabled",
        action="store_true",
        default=_env_bool(
            "AAWM_CHATGPT_CONVERSATION_INIT_POLL_ENABLED",
            DEFAULT_CHATGPT_CONVERSATION_INIT_POLL_ENABLED,
        ),
        help=(
            "Read a credential-safe ChatGPT conversation-init fixture into "
            "rate_limit_observations. Disabled by default. The sidecar never "
            "HTTP-calls chatgpt.com or reads Oracle cookies. Defaults to "
            "AAWM_CHATGPT_CONVERSATION_INIT_POLL_ENABLED or false."
        ),
    )
    chatgpt_init_group.add_argument(
        "--no-chatgpt-conversation-init-poll",
        dest="chatgpt_conversation_init_poll_enabled",
        action="store_false",
        help="Disable ChatGPT conversation-init fixture polling.",
    )
    parser.add_argument(
        "--chatgpt-conversation-init-poll-interval-seconds",
        type=float,
        default=_env_float(
            "AAWM_CHATGPT_CONVERSATION_INIT_POLL_INTERVAL_SECONDS",
            DEFAULT_CHATGPT_CONVERSATION_INIT_POLL_INTERVAL_SECONDS,
        ),
        help=(
            "Minimum seconds between ChatGPT conversation-init poll attempts. "
            "Defaults to AAWM_CHATGPT_CONVERSATION_INIT_POLL_INTERVAL_SECONDS "
            "or 600."
        ),
    )
    parser.add_argument(
        "--chatgpt-conversation-init-source-path",
        default=os.getenv(
            "AAWM_CHATGPT_CONVERSATION_INIT_SOURCE_PATH",
            DEFAULT_CHATGPT_CONVERSATION_INIT_SOURCE_PATH,
        ),
        help=(
            "Regular-file JSON snapshot from the browser-boundary collector. "
            "Defaults to AAWM_CHATGPT_CONVERSATION_INIT_SOURCE_PATH or "
            "/run/aawm/chatgpt/conversation-init.json. Must not be empty."
        ),
    )
    parser.add_argument(
        "--chatgpt-conversation-init-url",
        default=os.getenv(
            "AAWM_CHATGPT_CONVERSATION_INIT_URL",
            DEFAULT_CHATGPT_CONVERSATION_INIT_URL,
        ),
        help=(
            "Documented ChatGPT conversation-init URL for native exchange "
            "evidence. The sidecar does not fetch this URL. Defaults "
            "to AAWM_CHATGPT_CONVERSATION_INIT_URL or "
            "https://chatgpt.com/backend-api/conversation/init."
        ),
    )
    parser.add_argument(
        "--chatgpt-conversation-init-account-bindings",
        default=os.getenv(CHATGPT_CONVERSATION_INIT_ACCOUNT_BINDINGS_ENV),
        help=(
            "Optional nonsecret JSON object mapping Codex OAuth inventory labels "
            "to either {cdp_endpoint,page_target_id} or "
            "{oracle_profile_path,oracle_profile_directory}. Profile bindings "
            "launch a private owned Oracle browser session. When absent, retain "
            "legacy file-only conversation-init polling."
        ),
    )
    parser.add_argument(
        "--chatgpt-native-history-probe-account-label",
        default=os.getenv("AAWM_CHATGPT_NATIVE_HISTORY_PROBE_ACCOUNT_LABEL"),
        help=(
            "Run one supervised native-history observation for the exact Codex "
            "OAuth inventory label and skip all other sidecar work. Requires a "
            "profile binding for the selected enabled inventory account."
        ),
    )
    parser.add_argument(
        "--chatgpt-native-history-probe-cooldown-cleared",
        dest="chatgpt_native_history_probe_cooldown_cleared",
        action="store_true",
        default=_env_bool(
            CHATGPT_NATIVE_HISTORY_PROBE_COOLDOWN_CLEARED_ENV,
            False,
        ),
        help=(
            "Require the parent/operator to verify that the bound browser "
            "session has no active conversation-history cooldown before the "
            "one-shot probe starts. Defaults to "
            f"{CHATGPT_NATIVE_HISTORY_PROBE_COOLDOWN_CLEARED_ENV} or false."
        ),
    )

    codex_credit_group = parser.add_mutually_exclusive_group()
    codex_credit_group.add_argument(
        "--codex-reset-credit-poll-enabled",
        dest="codex_reset_credit_poll_enabled",
        action="store_true",
        default=_env_bool(
            "AAWM_CODEX_RESET_CREDIT_POLL_ENABLED",
            DEFAULT_CODEX_RESET_CREDIT_POLL_ENABLED,
        ),
        help=(
            "Run the ten-minute (600-second) Codex reset-credit poll from this "
            "sidecar loop. "
            "Defaults to AAWM_CODEX_RESET_CREDIT_POLL_ENABLED or false."
        ),
    )
    codex_credit_group.add_argument(
        "--no-codex-reset-credit-poll",
        dest="codex_reset_credit_poll_enabled",
        action="store_false",
        help="Disable the ten-minute Codex reset-credit poll task.",
    )
    parser.add_argument(
        "--codex-reset-credit-poll-interval-seconds",
        type=float,
        default=_env_float(
            "AAWM_CODEX_RESET_CREDIT_POLL_INTERVAL_SECONDS",
            DEFAULT_CODEX_RESET_CREDIT_POLL_INTERVAL_SECONDS,
        ),
        help=(
            "Minimum seconds between Codex reset-credit poll attempts. Defaults "
            "to AAWM_CODEX_RESET_CREDIT_POLL_INTERVAL_SECONDS or 600."
        ),
    )
    parser.add_argument(
        "--codex-reset-credit-poll-http-timeout-seconds",
        type=float,
        default=_env_float(
            "AAWM_CODEX_RESET_CREDIT_POLL_HTTP_TIMEOUT_SECONDS",
            DEFAULT_CODEX_RESET_CREDIT_POLL_HTTP_TIMEOUT_SECONDS,
        ),
        help=(
            "HTTP timeout for Codex reset-credit poll calls. Defaults to "
            "AAWM_CODEX_RESET_CREDIT_POLL_HTTP_TIMEOUT_SECONDS or 30."
        ),
    )
    parser.add_argument(
        "--codex-usage-url",
        default=os.getenv("AAWM_CODEX_USAGE_URL", DEFAULT_CODEX_USAGE_URL),
        help=(
            "Codex usage endpoint polled by the sidecar. Defaults to "
            "AAWM_CODEX_USAGE_URL or the native ChatGPT wham usage URL."
        ),
    )
    parser.add_argument(
        "--codex-reset-credit-poll-max-attempts",
        type=int,
        default=_env_int(
            "AAWM_CODEX_RESET_CREDIT_POLL_MAX_ATTEMPTS",
            DEFAULT_CODEX_RESET_CREDIT_POLL_MAX_ATTEMPTS,
        ),
        help=(
            "Maximum Codex reset-credit poll attempts per scheduled run, including "
            "retries. Defaults to AAWM_CODEX_RESET_CREDIT_POLL_MAX_ATTEMPTS or 3."
        ),
    )
    parser.add_argument(
        "--codex-reset-credit-poll-retry-backoff-seconds",
        type=float,
        default=_env_float(
            "AAWM_CODEX_RESET_CREDIT_POLL_RETRY_BACKOFF_SECONDS",
            DEFAULT_CODEX_RESET_CREDIT_POLL_RETRY_BACKOFF_SECONDS,
        ),
        help=(
            "Base backoff seconds between retryable Codex reset-credit poll "
            "failures. Defaults to "
            "AAWM_CODEX_RESET_CREDIT_POLL_RETRY_BACKOFF_SECONDS or 0.5."
        ),
    )
    anomaly_group = parser.add_mutually_exclusive_group()
    anomaly_group.add_argument(
        "--observability-anomaly-scan-enabled",
        dest="observability_anomaly_scan_enabled",
        action="store_true",
        default=_env_bool(
            "AAWM_OBSERVABILITY_ANOMALY_SCAN_ENABLED",
            DEFAULT_OBSERVABILITY_ANOMALY_SCAN_ENABLED,
        ),
        help=(
            "Run the hourly session-history/rate-limit anomaly scan from this "
            "sidecar loop. Defaults to AAWM_OBSERVABILITY_ANOMALY_SCAN_ENABLED "
            "or false."
        ),
    )
    anomaly_group.add_argument(
        "--no-observability-anomaly-scan",
        dest="observability_anomaly_scan_enabled",
        action="store_false",
        help="Disable the observability anomaly scan task.",
    )
    parser.add_argument(
        "--observability-anomaly-scan-interval-seconds",
        type=float,
        default=_env_float(
            "AAWM_OBSERVABILITY_ANOMALY_SCAN_INTERVAL_SECONDS",
            DEFAULT_OBSERVABILITY_ANOMALY_SCAN_INTERVAL_SECONDS,
        ),
        help=(
            "Minimum seconds between observability anomaly scans. Defaults to "
            "AAWM_OBSERVABILITY_ANOMALY_SCAN_INTERVAL_SECONDS or 3600."
        ),
    )
    parser.add_argument(
        "--observability-anomaly-scan-lookback-hours",
        type=float,
        default=_env_float(
            "AAWM_OBSERVABILITY_ANOMALY_SCAN_LOOKBACK_HOURS",
            DEFAULT_OBSERVABILITY_ANOMALY_SCAN_LOOKBACK_HOURS,
        ),
        help=(
            "Recent database window scanned for telemetry anomalies. Defaults "
            "to AAWM_OBSERVABILITY_ANOMALY_SCAN_LOOKBACK_HOURS or 4."
        ),
    )
    parser.add_argument(
        "--observability-anomaly-scan-statement-timeout-ms",
        type=int,
        default=_env_int(
            "AAWM_OBSERVABILITY_ANOMALY_SCAN_STATEMENT_TIMEOUT_MS",
            DEFAULT_OBSERVABILITY_ANOMALY_SCAN_STATEMENT_TIMEOUT_MS,
        ),
        help=(
            "Statement timeout for each bounded anomaly-scan database query. "
            "Defaults to AAWM_OBSERVABILITY_ANOMALY_SCAN_STATEMENT_TIMEOUT_MS "
            "or 15000."
        ),
    )
    parser.add_argument(
        "--observability-anomaly-scan-error-log-dir",
        default=os.getenv(
            "AAWM_OBSERVABILITY_ANOMALY_SCAN_ERROR_LOG_DIR",
            os.getenv(
                "LITELLM_AAWM_ERROR_LOG_DIR",
                DEFAULT_OBSERVABILITY_ANOMALY_SCAN_ERROR_LOG_DIR,
            ),
        ),
        help=(
            "Directory for <environment>-error.jsonl anomaly intake. Standing "
            "anomaly classes are deduped via append-safe checks (no rewrite of "
            "the shared JSONL) and growth is bounded by projected-size refusal. "
            "Defaults to AAWM_OBSERVABILITY_ANOMALY_SCAN_ERROR_LOG_DIR, "
            "LITELLM_AAWM_ERROR_LOG_DIR, or /app/.analysis."
        ),
    )
    return parser


build_arg_parser = _build_parser


def xai_reset_poll_enabled() -> bool:
    return _env_bool("AAWM_XAI_RESET_POLL_ENABLED", DEFAULT_XAI_RESET_POLL_ENABLED)


def _validate_config_args(args: argparse.Namespace) -> None:
    _validate_core_config_args(args)
    _validate_grok_oidc_config_args(args)
    _validate_codex_config_args(args)
    _validate_xai_oauth_config_args(args)
    _validate_kimi_oauth_config_args(args)
    _validate_nous_oauth_config_args(args)
    _validate_cursor_agent_auth_config_args(args)
    _validate_provider_auth_health_poll_config_args(args)
    _validate_kimi_usage_config_args(args)
    _validate_zai_coding_plan_quota_config_args(args)
    _validate_alibaba_quota_config_args(args)
    _validate_grok_billing_config_args(args)
    _validate_xai_reset_poll_config_args(args)
    _validate_cursor_agent_usage_config_args(args)
    _validate_chatgpt_conversation_init_config_args(args)
    _validate_observability_anomaly_scan_config_args(args)
    _validate_codex_reset_credit_poll_config_args(args)


def _validate_core_config_args(args: argparse.Namespace) -> None:
    _require_positive_finite(args.interval_seconds, "--interval-seconds")
    _require_positive_finite(args.timeout, "--timeout")
    if args.ping_count <= 0:
        raise SystemExit("--ping-count must be greater than 0")
    _require_positive_finite(args.ping_timeout, "--ping-timeout")
    if args.db_lock_timeout_ms <= 0:
        raise SystemExit("--db-lock-timeout-ms must be greater than 0")
    if args.db_statement_timeout_ms <= 0:
        raise SystemExit("--db-statement-timeout-ms must be greater than 0")


def _validate_grok_oidc_config_args(args: argparse.Namespace) -> None:
    _require_positive_finite(
        args.grok_oidc_refresh_interval_seconds,
        "--grok-oidc-refresh-interval-seconds",
    )
    _require_nonnegative_finite(
        args.grok_oidc_refresh_buffer_seconds,
        "--grok-oidc-refresh-buffer-seconds",
    )
    _require_positive_finite(
        args.grok_oidc_http_timeout_seconds,
        "--grok-oidc-http-timeout-seconds",
    )
    _validate_minimum_refresh_threshold_cadence(
        enabled=args.grok_oidc_refresh_enabled,
        force=args.grok_oidc_force_refresh,
        buffer_seconds=args.grok_oidc_refresh_buffer_seconds,
        buffer_option="--grok-oidc-refresh-buffer-seconds",
        provider_name="Grok OIDC",
        outer_cadence=args.interval_seconds,
    )


def _validate_codex_config_args(args: argparse.Namespace) -> None:
    _require_positive_finite(
        args.codex_refresh_interval_seconds,
        "--codex-refresh-interval-seconds",
    )
    _require_nonnegative_finite(
        args.codex_refresh_buffer_seconds,
        "--codex-refresh-buffer-seconds",
    )
    _require_positive_finite(
        args.codex_http_timeout_seconds,
        "--codex-http-timeout-seconds",
    )
    _validate_minimum_refresh_threshold_cadence(
        enabled=args.codex_oauth_refresh_enabled,
        force=args.codex_force_refresh,
        buffer_seconds=args.codex_refresh_buffer_seconds,
        buffer_option="--codex-refresh-buffer-seconds",
        provider_name="Codex OAuth",
        outer_cadence=args.interval_seconds,
    )


def _validate_xai_oauth_config_args(args: argparse.Namespace) -> None:
    if not str(args.xai_oauth_scope).strip():
        raise SystemExit("--xai-oauth-scope must not be empty")
    _require_positive_finite(
        args.xai_oauth_refresh_interval_seconds,
        "--xai-oauth-refresh-interval-seconds",
    )
    _require_nonnegative_finite(
        args.xai_oauth_refresh_buffer_seconds,
        "--xai-oauth-refresh-buffer-seconds",
    )
    _require_positive_finite(
        args.xai_oauth_http_timeout_seconds,
        "--xai-oauth-http-timeout-seconds",
    )
    _validate_minimum_refresh_threshold_cadence(
        enabled=args.xai_oauth_refresh_enabled,
        force=args.xai_oauth_force_refresh,
        buffer_seconds=args.xai_oauth_refresh_buffer_seconds,
        buffer_option="--xai-oauth-refresh-buffer-seconds",
        provider_name="xAI OAuth",
        outer_cadence=args.interval_seconds,
    )


def _validate_nous_oauth_config_args(args: argparse.Namespace) -> None:
    _require_positive_finite(
        args.nous_oauth_refresh_interval_seconds,
        "--nous-oauth-refresh-interval-seconds",
    )
    _require_nonnegative_finite(
        args.nous_oauth_refresh_buffer_seconds,
        "--nous-oauth-refresh-buffer-seconds",
    )
    _require_positive_finite(
        args.nous_oauth_http_timeout_seconds,
        "--nous-oauth-http-timeout-seconds",
    )
    _validate_minimum_refresh_threshold_cadence(
        enabled=args.nous_oauth_refresh_enabled,
        force=args.nous_oauth_force_refresh,
        buffer_seconds=args.nous_oauth_refresh_buffer_seconds,
        buffer_option="--nous-oauth-refresh-buffer-seconds",
        provider_name="Nous OAuth",
        outer_cadence=args.interval_seconds,
    )


def _validate_kimi_oauth_config_args(args: argparse.Namespace) -> None:
    _require_positive_finite(
        args.kimi_oauth_refresh_interval_seconds,
        "--kimi-oauth-refresh-interval-seconds",
    )
    _require_positive_finite(
        args.kimi_oauth_http_timeout_seconds,
        "--kimi-oauth-http-timeout-seconds",
    )
    _validate_minimum_refresh_threshold_cadence(
        enabled=args.kimi_oauth_refresh_enabled,
        force=args.kimi_oauth_force_refresh,
        buffer_seconds=float(kimi_oauth_refresh.DEFAULT_KIMI_OAUTH_REFRESH_MIN_SECONDS),
        buffer_option="Kimi OAuth minimum refresh threshold",
        provider_name="Kimi OAuth",
        outer_cadence=args.interval_seconds,
    )


def _validate_cursor_agent_auth_config_args(args: argparse.Namespace) -> None:
    _require_positive_finite(
        args.cursor_agent_auth_refresh_interval_seconds,
        "--cursor-agent-auth-refresh-interval-seconds",
    )
    _require_nonnegative_finite(
        args.cursor_agent_auth_refresh_buffer_seconds,
        "--cursor-agent-auth-refresh-buffer-seconds",
    )
    _require_positive_finite(
        args.cursor_agent_auth_http_timeout_seconds,
        "--cursor-agent-auth-http-timeout-seconds",
    )
    _validate_minimum_refresh_threshold_cadence(
        enabled=args.cursor_agent_auth_refresh_enabled,
        force=args.cursor_agent_auth_force_refresh,
        buffer_seconds=args.cursor_agent_auth_refresh_buffer_seconds,
        buffer_option="--cursor-agent-auth-refresh-buffer-seconds",
        provider_name="Cursor Agent auth",
        outer_cadence=args.cursor_agent_auth_refresh_interval_seconds,
        outer_cadence_option="--cursor-agent-auth-refresh-interval-seconds",
    )


def _require_positive_finite(value: float, option: str) -> None:
    if not math.isfinite(float(value)):
        raise SystemExit(f"{option} must be finite")
    if value <= 0:
        raise SystemExit(f"{option} must be greater than 0")


def _require_nonnegative_finite(value: float, option: str) -> None:
    if not math.isfinite(float(value)):
        raise SystemExit(f"{option} must be finite")
    if value < 0:
        raise SystemExit(f"{option} must be non-negative")


def _validate_minimum_refresh_threshold_cadence(
    *,
    enabled: bool,
    force: bool,
    buffer_seconds: float,
    buffer_option: str,
    provider_name: str,
    outer_cadence: float,
    outer_cadence_option: str = "--interval-seconds",
) -> None:
    if not enabled or force or outer_cadence <= buffer_seconds:
        return
    raise SystemExit(
        f"{provider_name} OAuth eligibility cadence is unsafe: "
        f"{outer_cadence_option}={outer_cadence:g} exceeds "
        f"{buffer_option}={buffer_seconds:g}; "
        "outer eligibility cadence must not exceed the minimum refresh threshold"
    )


def _validate_provider_auth_health_poll_config_args(args: argparse.Namespace) -> None:
    if args.provider_auth_health_poll_interval_seconds <= 0:
        raise SystemExit("--provider-auth-health-poll-interval-seconds must be greater than 0")


def _validate_kimi_usage_config_args(args: argparse.Namespace) -> None:
    if args.kimi_usage_poll_interval_seconds <= 0:
        raise SystemExit("--kimi-usage-poll-interval-seconds must be greater than 0")
    if args.kimi_usage_poll_http_timeout_seconds <= 0:
        raise SystemExit("--kimi-usage-poll-http-timeout-seconds must be greater than 0")


def _validate_zai_coding_plan_quota_config_args(args: argparse.Namespace) -> None:
    if args.zai_coding_plan_quota_poll_interval_seconds <= 0:
        raise SystemExit("--zai-coding-plan-quota-poll-interval-seconds must be greater than 0")
    if args.zai_coding_plan_quota_poll_http_timeout_seconds <= 0:
        raise SystemExit("--zai-coding-plan-quota-poll-http-timeout-seconds must be greater than 0")
    if not str(args.zai_coding_plan_quota_url).strip():
        raise SystemExit("--zai-coding-plan-quota-url must not be empty")
    if not str(args.zai_coding_plan_subscription_url).strip():
        raise SystemExit("--zai-coding-plan-subscription-url must not be empty")


def _validate_alibaba_quota_config_args(args: argparse.Namespace) -> None:
    if args.alibaba_quota_poll_interval_seconds <= 0:
        raise SystemExit("--alibaba-quota-poll-interval-seconds must be greater than 0")
    if args.alibaba_subscription_poll_interval_seconds <= 0:
        raise SystemExit("--alibaba-subscription-poll-interval-seconds must be greater than 0")
    if args.alibaba_quota_poll_http_timeout_seconds <= 0:
        raise SystemExit("--alibaba-quota-poll-http-timeout-seconds must be greater than 0")
    if not str(args.alibaba_quota_gateway_url).strip():
        raise SystemExit("--alibaba-quota-gateway-url must not be empty")
    if args.alibaba_quota_poll_max_attempts <= 0:
        raise SystemExit("--alibaba-quota-poll-max-attempts must be greater than 0")
    if args.alibaba_quota_poll_retry_backoff_seconds < 0:
        raise SystemExit("--alibaba-quota-poll-retry-backoff-seconds must be non-negative")


def _validate_cursor_agent_usage_config_args(args: argparse.Namespace) -> None:
    if args.cursor_agent_usage_poll_interval_seconds <= 0:
        raise SystemExit("--cursor-agent-usage-poll-interval-seconds must be greater than 0")
    if args.cursor_agent_usage_poll_http_timeout_seconds <= 0:
        raise SystemExit("--cursor-agent-usage-poll-http-timeout-seconds must be greater than 0")
    if not str(args.cursor_agent_usage_dashboard_url).strip():
        raise SystemExit("--cursor-agent-usage-dashboard-url must not be empty")


def _validate_chatgpt_conversation_init_config_args(
    args: argparse.Namespace,
) -> None:
    if args.chatgpt_conversation_init_poll_interval_seconds <= 0:
        raise SystemExit("--chatgpt-conversation-init-poll-interval-seconds must be " "greater than 0")
    if not str(args.chatgpt_conversation_init_source_path).strip():
        raise SystemExit("--chatgpt-conversation-init-source-path must not be empty")
    if not str(args.chatgpt_conversation_init_url).strip():
        raise SystemExit("--chatgpt-conversation-init-url must not be empty")


def _validate_grok_billing_config_args(args: argparse.Namespace) -> None:
    if args.grok_billing_poll_interval_seconds <= 0:
        raise SystemExit("--grok-billing-poll-interval-seconds must be greater than 0")
    if args.grok_billing_poll_http_timeout_seconds <= 0:
        raise SystemExit("--grok-billing-poll-http-timeout-seconds must be greater than 0")
    if not str(args.grok_billing_url).strip():
        raise SystemExit("--grok-billing-url must not be empty")
    if not str(args.grok_billing_client_identifier).strip():
        raise SystemExit("--grok-billing-client-identifier must not be empty")
    if not str(args.grok_billing_xai_token_auth).strip():
        raise SystemExit("--grok-billing-xai-token-auth must not be empty")
    if not str(args.grok_billing_model).strip():
        raise SystemExit("--grok-billing-model must not be empty")
    grok_billing_http_method = str(args.grok_billing_http_method).strip().upper()
    if not grok_billing_http_method:
        raise SystemExit("--grok-billing-http-method must not be empty")
    if args.grok_billing_poll_max_attempts <= 0:
        raise SystemExit("--grok-billing-poll-max-attempts must be greater than 0")
    if args.grok_billing_poll_retry_backoff_seconds < 0:
        raise SystemExit("--grok-billing-poll-retry-backoff-seconds must be non-negative")


def _validate_xai_reset_poll_config_args(args: argparse.Namespace) -> None:
    if args.xai_reset_poll_interval_seconds <= 0:
        raise SystemExit("--xai-reset-poll-interval-seconds must be greater than 0")
    if args.xai_reset_poll_http_timeout_seconds <= 0:
        raise SystemExit("--xai-reset-poll-http-timeout-seconds must be greater than 0")
    if not str(args.xai_reset_poll_url).strip():
        raise SystemExit("--xai-reset-poll-url must not be empty")
    if args.xai_reset_poll_max_attempts <= 0:
        raise SystemExit("--xai-reset-poll-max-attempts must be greater than 0")


def _validate_observability_anomaly_scan_config_args(args: argparse.Namespace) -> None:
    if args.observability_anomaly_scan_interval_seconds <= 0:
        raise SystemExit("--observability-anomaly-scan-interval-seconds must be greater than 0")
    if args.observability_anomaly_scan_lookback_hours <= 0:
        raise SystemExit("--observability-anomaly-scan-lookback-hours must be greater than 0")
    if args.observability_anomaly_scan_statement_timeout_ms <= 0:
        raise SystemExit("--observability-anomaly-scan-statement-timeout-ms must be greater than 0")
    if not str(args.observability_anomaly_scan_error_log_dir).strip():
        raise SystemExit("--observability-anomaly-scan-error-log-dir must not be empty")


def _validate_codex_reset_credit_poll_config_args(args: argparse.Namespace) -> None:
    if args.codex_reset_credit_poll_interval_seconds <= 0:
        raise SystemExit("--codex-reset-credit-poll-interval-seconds must be greater than 0")
    if args.codex_reset_credit_poll_http_timeout_seconds <= 0:
        raise SystemExit("--codex-reset-credit-poll-http-timeout-seconds must be greater than 0")
    if not str(args.codex_usage_url).strip():
        raise SystemExit("--codex-usage-url must not be empty")
    if args.codex_reset_credit_poll_max_attempts <= 0:
        raise SystemExit("--codex-reset-credit-poll-max-attempts must be greater than 0")
    if args.codex_reset_credit_poll_retry_backoff_seconds < 0:
        raise SystemExit("--codex-reset-credit-poll-retry-backoff-seconds must be non-negative")


def parse_config(
    argv: Optional[Sequence[str]] = None,
    *,
    suppress_parser_errors: bool = False,
) -> ProviderStatusLoopConfig:
    args = _build_parser(
        suppress_errors=suppress_parser_errors,
    ).parse_args(argv)
    _validate_config_args(args)
    chatgpt_conversation_init_account_bindings = _parse_chatgpt_conversation_init_account_bindings(
        args.chatgpt_conversation_init_account_bindings
    )
    grok_billing_http_method = str(args.grok_billing_http_method).strip().upper()
    codex_oauth_inventory = _load_codex_inventory_for_config(
        refresh_enabled=args.codex_oauth_refresh_enabled,
        quota_poll_enabled=args.codex_reset_credit_poll_enabled,
        health_poll_enabled=args.provider_auth_health_poll_enabled,
    )

    (
        resolved_grok_auth_file,
        resolved_grok_auth_file_source,
    ) = _resolve_grok_sidecar_auth_file(args.grok_oidc_auth_file)
    (
        resolved_codex_auth_file,
        resolved_codex_auth_file_source,
    ) = _resolve_codex_sidecar_auth_file(args.codex_auth_file)
    xai_oauth_resolution = resolve_xai_oauth_credentials(
        args.xai_oauth_auth_file,
        args.xai_oauth_scope,
        value_getter=os.getenv,
    )
    _maybe_reject_default_auth_source(xai_oauth_resolution.auth_file_source)
    resolved_xai_oauth_auth_file = str(xai_oauth_resolution.auth_file)
    resolved_xai_oauth_auth_file_source = xai_oauth_resolution.auth_file_source
    resolved_xai_oauth_lock_file = _resolve_xai_oauth_sidecar_lock_file(
        args.xai_oauth_lock_file,
        resolved_xai_oauth_auth_file,
    )
    resolved_xai_oauth_scope = xai_oauth_resolution.scope
    resolved_xai_oauth_scope_source = xai_oauth_resolution.scope_source
    (
        resolved_kimi_oauth_auth_file,
        resolved_kimi_oauth_auth_file_source,
    ) = _resolve_kimi_oauth_sidecar_auth_file(args.kimi_oauth_auth_file)
    (
        resolved_nous_oauth_auth_file,
        resolved_nous_oauth_auth_file_source,
    ) = _resolve_nous_oauth_sidecar_auth_file(args.nous_oauth_auth_file)
    (
        resolved_cursor_agent_auth_file,
        resolved_cursor_agent_auth_file_source,
    ) = _resolve_cursor_agent_auth_file(args.cursor_agent_auth_file)

    return ProviderStatusLoopConfig(
        apply=args.apply,
        dsn=args.dsn,
        environment=args.environment,
        interval_seconds=args.interval_seconds,
        timeout=args.timeout,
        ping_count=args.ping_count,
        ping_timeout=args.ping_timeout,
        skip_icmp=args.skip_icmp,
        once=args.once,
        setup_schema=args.setup_schema,
        db_lock_timeout_ms=args.db_lock_timeout_ms,
        db_statement_timeout_ms=args.db_statement_timeout_ms,
        schema_dsn=args.schema_dsn,
        codex_quota_dsn=args.codex_quota_dsn,
        require_pgbouncer=args.require_pgbouncer,
        grok_oidc_refresh_enabled=args.grok_oidc_refresh_enabled,
        grok_oidc_auth_file=resolved_grok_auth_file,
        grok_oidc_auth_file_source=resolved_grok_auth_file_source,
        grok_oidc_lock_file=args.grok_oidc_lock_file,
        grok_oidc_refresh_interval_seconds=args.grok_oidc_refresh_interval_seconds,
        grok_oidc_refresh_buffer_seconds=args.grok_oidc_refresh_buffer_seconds,
        grok_oidc_force_refresh=args.grok_oidc_force_refresh,
        grok_oidc_http_timeout_seconds=args.grok_oidc_http_timeout_seconds,
        codex_oauth_refresh_enabled=args.codex_oauth_refresh_enabled,
        codex_oauth_inventory=codex_oauth_inventory,
        codex_auth_file=resolved_codex_auth_file,
        codex_auth_file_source=resolved_codex_auth_file_source,
        codex_lock_file=args.codex_lock_file,
        codex_refresh_interval_seconds=args.codex_refresh_interval_seconds,
        codex_refresh_buffer_seconds=args.codex_refresh_buffer_seconds,
        codex_force_refresh=args.codex_force_refresh,
        codex_http_timeout_seconds=args.codex_http_timeout_seconds,
        xai_oauth_refresh_enabled=args.xai_oauth_refresh_enabled,
        xai_oauth_auth_file=resolved_xai_oauth_auth_file,
        xai_oauth_auth_file_source=resolved_xai_oauth_auth_file_source,
        xai_oauth_lock_file=resolved_xai_oauth_lock_file,
        xai_oauth_scope=resolved_xai_oauth_scope,
        xai_oauth_scope_source=resolved_xai_oauth_scope_source,
        xai_oauth_refresh_interval_seconds=args.xai_oauth_refresh_interval_seconds,
        xai_oauth_refresh_buffer_seconds=args.xai_oauth_refresh_buffer_seconds,
        xai_oauth_force_refresh=args.xai_oauth_force_refresh,
        xai_oauth_http_timeout_seconds=args.xai_oauth_http_timeout_seconds,
        kimi_oauth_refresh_enabled=args.kimi_oauth_refresh_enabled,
        kimi_oauth_auth_file=resolved_kimi_oauth_auth_file,
        kimi_oauth_auth_file_source=resolved_kimi_oauth_auth_file_source,
        kimi_oauth_lock_file=args.kimi_oauth_lock_file,
        kimi_oauth_refresh_interval_seconds=args.kimi_oauth_refresh_interval_seconds,
        kimi_oauth_force_refresh=args.kimi_oauth_force_refresh,
        kimi_oauth_http_timeout_seconds=args.kimi_oauth_http_timeout_seconds,
        nous_oauth_refresh_enabled=args.nous_oauth_refresh_enabled,
        nous_oauth_auth_file=resolved_nous_oauth_auth_file,
        nous_oauth_auth_file_source=resolved_nous_oauth_auth_file_source,
        nous_oauth_lock_file=args.nous_oauth_lock_file,
        nous_oauth_refresh_interval_seconds=args.nous_oauth_refresh_interval_seconds,
        nous_oauth_refresh_buffer_seconds=args.nous_oauth_refresh_buffer_seconds,
        nous_oauth_force_refresh=args.nous_oauth_force_refresh,
        nous_oauth_http_timeout_seconds=args.nous_oauth_http_timeout_seconds,
        cursor_agent_auth_refresh_enabled=args.cursor_agent_auth_refresh_enabled,
        cursor_agent_auth_file=resolved_cursor_agent_auth_file,
        cursor_agent_auth_file_source=resolved_cursor_agent_auth_file_source,
        cursor_agent_auth_lock_file=args.cursor_agent_auth_lock_file,
        cursor_agent_auth_refresh_interval_seconds=(args.cursor_agent_auth_refresh_interval_seconds),
        cursor_agent_auth_refresh_buffer_seconds=(args.cursor_agent_auth_refresh_buffer_seconds),
        cursor_agent_auth_force_refresh=args.cursor_agent_auth_force_refresh,
        cursor_agent_auth_http_timeout_seconds=(args.cursor_agent_auth_http_timeout_seconds),
        provider_auth_health_poll_enabled=args.provider_auth_health_poll_enabled,
        provider_auth_health_poll_interval_seconds=(args.provider_auth_health_poll_interval_seconds),
        kimi_usage_poll_enabled=args.kimi_usage_poll_enabled,
        kimi_usage_poll_interval_seconds=args.kimi_usage_poll_interval_seconds,
        kimi_usage_poll_http_timeout_seconds=args.kimi_usage_poll_http_timeout_seconds,
        zai_coding_plan_quota_poll_enabled=args.zai_coding_plan_quota_poll_enabled,
        zai_coding_plan_quota_poll_interval_seconds=(args.zai_coding_plan_quota_poll_interval_seconds),
        zai_coding_plan_quota_poll_http_timeout_seconds=(args.zai_coding_plan_quota_poll_http_timeout_seconds),
        zai_coding_plan_quota_url=str(args.zai_coding_plan_quota_url).strip(),
        zai_coding_plan_subscription_url=str(args.zai_coding_plan_subscription_url).strip(),
        alibaba_quota_poll_enabled=args.alibaba_quota_poll_enabled,
        alibaba_quota_poll_interval_seconds=(args.alibaba_quota_poll_interval_seconds),
        alibaba_subscription_poll_interval_seconds=(args.alibaba_subscription_poll_interval_seconds),
        alibaba_quota_poll_http_timeout_seconds=(args.alibaba_quota_poll_http_timeout_seconds),
        alibaba_quota_gateway_url=str(args.alibaba_quota_gateway_url).strip(),
        alibaba_quota_poll_max_attempts=args.alibaba_quota_poll_max_attempts,
        alibaba_quota_poll_retry_backoff_seconds=(args.alibaba_quota_poll_retry_backoff_seconds),
        grok_billing_poll_enabled=args.grok_billing_poll_enabled,
        grok_billing_poll_interval_seconds=args.grok_billing_poll_interval_seconds,
        grok_billing_poll_http_timeout_seconds=args.grok_billing_poll_http_timeout_seconds,
        cursor_agent_usage_poll_enabled=args.cursor_agent_usage_poll_enabled,
        cursor_agent_usage_poll_interval_seconds=(args.cursor_agent_usage_poll_interval_seconds),
        cursor_agent_usage_poll_http_timeout_seconds=(args.cursor_agent_usage_poll_http_timeout_seconds),
        cursor_agent_usage_dashboard_url=str(args.cursor_agent_usage_dashboard_url).strip(),
        chatgpt_conversation_init_poll_enabled=(args.chatgpt_conversation_init_poll_enabled),
        chatgpt_conversation_init_poll_interval_seconds=(args.chatgpt_conversation_init_poll_interval_seconds),
        chatgpt_conversation_init_source_path=str(args.chatgpt_conversation_init_source_path).strip(),
        chatgpt_conversation_init_url=str(args.chatgpt_conversation_init_url).strip(),
        chatgpt_conversation_init_account_bindings=(chatgpt_conversation_init_account_bindings),
        chatgpt_native_history_probe_account_label=(
            str(args.chatgpt_native_history_probe_account_label).strip()
            if args.chatgpt_native_history_probe_account_label is not None
            else None
        ),
        chatgpt_native_history_probe_cooldown_cleared=(args.chatgpt_native_history_probe_cooldown_cleared),
        grok_billing_url=args.grok_billing_url,
        grok_billing_client_version=args.grok_billing_client_version,
        grok_billing_client_version_source=("cli" if args.grok_billing_client_version is not None else None),
        grok_billing_client_identifier=args.grok_billing_client_identifier,
        grok_billing_xai_token_auth=args.grok_billing_xai_token_auth,
        grok_billing_model=args.grok_billing_model,
        grok_billing_http_method=grok_billing_http_method,
        grok_billing_include_model_override=args.grok_billing_include_model_override,
        grok_billing_poll_max_attempts=args.grok_billing_poll_max_attempts,
        grok_billing_poll_retry_backoff_seconds=(args.grok_billing_poll_retry_backoff_seconds),
        xai_reset_poll_enabled=args.xai_reset_poll_enabled,
        xai_reset_poll_interval_seconds=args.xai_reset_poll_interval_seconds,
        xai_reset_poll_http_timeout_seconds=args.xai_reset_poll_http_timeout_seconds,
        xai_reset_poll_url=str(args.xai_reset_poll_url).strip(),
        xai_reset_poll_max_attempts=args.xai_reset_poll_max_attempts,
        xai_reset_poll_retry_backoff_seconds=XAI_RESET_POLL_BACKOFF_SECONDS,
        codex_reset_credit_poll_enabled=args.codex_reset_credit_poll_enabled,
        codex_reset_credit_poll_interval_seconds=(args.codex_reset_credit_poll_interval_seconds),
        codex_reset_credit_poll_http_timeout_seconds=(args.codex_reset_credit_poll_http_timeout_seconds),
        codex_usage_url=args.codex_usage_url,
        codex_reset_credit_poll_max_attempts=args.codex_reset_credit_poll_max_attempts,
        codex_reset_credit_poll_retry_backoff_seconds=(args.codex_reset_credit_poll_retry_backoff_seconds),
        observability_anomaly_scan_enabled=(args.observability_anomaly_scan_enabled),
        observability_anomaly_scan_interval_seconds=(args.observability_anomaly_scan_interval_seconds),
        observability_anomaly_scan_lookback_hours=(args.observability_anomaly_scan_lookback_hours),
        observability_anomaly_scan_statement_timeout_ms=(args.observability_anomaly_scan_statement_timeout_ms),
        observability_anomaly_scan_error_log_dir=(args.observability_anomaly_scan_error_log_dir),
    )


def _dsn_args(config: ProviderStatusLoopConfig) -> argparse.Namespace:
    return argparse.Namespace(
        dsn=config.dsn,
        pg_host=None,
        pg_port=None,
        pg_database=None,
        pg_user=None,
        pg_password=None,
        pg_sslmode=None,
    )


def _resolve_dsn(config: ProviderStatusLoopConfig) -> str:
    dsn = probes._build_dsn(_dsn_args(config))
    if not dsn:
        raise RuntimeError("No database DSN found. Set AAWM_DB_* or AAWM_PROVIDER_STATUS_DSN.")
    return dsn


def _resolve_codex_quota_dsn(config: ProviderStatusLoopConfig) -> str:
    if config.codex_quota_dsn:
        return probes._append_dsn_query_params(
            config.codex_quota_dsn,
            {"application_name": probes._provider_status_db_application_name()},
        )
    return _resolve_dsn(config)


def _resolve_schema_dsn(config: ProviderStatusLoopConfig) -> str:
    if config.schema_dsn:
        return probes._append_dsn_query_params(
            config.schema_dsn,
            {"application_name": probes._provider_status_db_application_name()},
        )
    if config.dsn:
        return probes._append_dsn_query_params(
            config.dsn,
            {"application_name": probes._provider_status_db_application_name()},
        )
    raise RuntimeError(
        "Provider-status schema setup requires AAWM_PROVIDER_STATUS_SCHEMA_DSN, "
        "AAWM_DIRECT_DATABASE_URL, or explicit --dsn. Steady-state PgBouncer "
        "DSNs are not used for schema setup by default."
    )


def _dsn_targets_pgbouncer(dsn: str) -> bool:
    try:
        parsed = urlsplit(dsn)
    except ValueError:
        return False
    return parsed.hostname == "pgbouncer" and parsed.port == 6432


def validate_runtime_guardrails(config: ProviderStatusLoopConfig) -> None:
    if config.setup_schema:
        _resolve_schema_dsn(config)
    if not config.apply or not config.require_pgbouncer:
        return
    dsn = _resolve_dsn(config)
    if not _dsn_targets_pgbouncer(dsn):
        raise RuntimeError(
            "Provider-status steady-state writes require "
            "pgbouncer:6432 when AAWM_PROVIDER_STATUS_REQUIRE_PGBOUNCER=1"
        )


def setup_schema_once(config: ProviderStatusLoopConfig) -> Dict[str, Any]:
    started = time.perf_counter()
    dsn = _resolve_schema_dsn(config)
    try:
        probes.setup_schema(
            dsn,
            lock_timeout_ms=config.db_lock_timeout_ms,
            statement_timeout_ms=config.db_statement_timeout_ms,
        )
    except probes.ProviderStatusDatabaseWriteSkipped as exc:
        return {
            "event": "provider_status_observations_schema_skipped",
            "observed_at": _utc_timestamp(),
            "environment": config.environment,
            "error_class": exc.error_class,
            "error_message": str(exc),
            "duration_ms": round((time.perf_counter() - started) * 1000, 3),
        }
    from scripts.chatgpt_chat_usage_capture.pg_ledger import PgLedger

    ledger = PgLedger(
        dsn,
        application_name=(f"{probes._provider_status_db_application_name()}-chatgpt-usage-ledger"),
        lock_timeout_ms=config.db_lock_timeout_ms,
        statement_timeout_ms=config.db_statement_timeout_ms,
    )
    ledger.ensure_schema()
    return {
        "event": "provider_status_observations_schema_ready",
        "observed_at": _utc_timestamp(),
        "environment": config.environment,
        "usage_ledger_schema": "ready",
        "duration_ms": round((time.perf_counter() - started) * 1000, 3),
    }


def _bounded_summary_field(value: Any, *, limit: int = PROVIDER_FAILURE_FIELD_LIMIT) -> Optional[str]:
    if value is None:
        return None
    text = re.sub(r"\s+", " ", str(value)).strip()
    if not text:
        return None
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def _redacted_failure_message(value: Any) -> Optional[str]:
    text = _bounded_summary_field(value, limit=4096)
    if text is None:
        return None
    text = sanitize_credential_error_message(text, limit=4096)
    text = PROVIDER_FAILURE_SECRET_RE.sub("REDACTED", text)
    return _bounded_summary_field(text, limit=PROVIDER_FAILURE_MESSAGE_LIMIT)


def _redacted_summary_field(value: Any, *, limit: int = PROVIDER_FAILURE_FIELD_LIMIT) -> Optional[str]:
    text = _bounded_summary_field(value, limit=limit)
    if text is None:
        return None
    text = sanitize_credential_error_message(text, limit=limit)
    return PROVIDER_FAILURE_SECRET_RE.sub("REDACTED", text)


def _parse_sidecar_timestamp(value: Any) -> Optional[datetime]:
    if isinstance(value, datetime):
        return value
    if not isinstance(value, str) or not value.strip():
        return None
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(normalized)
    except ValueError:
        return None


def _provider_auth_status_from_event(event: Mapping[str, Any]) -> str:
    health_status = event.get("health_status")
    if health_status in {"fresh", "expired", "degraded", "malformed"}:
        return str(health_status)
    refresh_result_class = event.get("refresh_result_class")
    credential_health = event.get("credential_health")
    if refresh_result_class is not None:
        if refresh_result_class == "expired" or credential_health == "expired":
            return "expired"
        if event.get("error_class"):
            return "failed"
        if refresh_result_class in {"refresh_due", "refresh_failed"} or credential_health == "degraded":
            return "degraded"
        if credential_health == "malformed":
            return "malformed"
    if event.get("error_class"):
        return "failed"
    if event.get("refreshed"):
        return "refreshed"
    if event.get("skipped"):
        return "skipped"
    if event.get("attempted"):
        return "attempted"
    return "not_applicable"


def _oauth_refresh_observation_metadata(event: Mapping[str, Any]) -> Dict[str, Any]:
    """Copy only sanitized scheduler evidence into auth observations."""
    keys = (
        "pre_refresh_result_class",
        "refresh_result_class",
        "eligibility_checked_at",
        "pre_eligibility_checked_at",
        "pre_expires_at",
        "expires_at",
        "refresh_due_at",
        "pre_refresh_due_at",
        "next_refresh_check_at",
        "last_actual_attempt_at",
        "actual_attempted",
        "actual_attempt_count",
        "actual_attempt_count_total",
        "eligibility_cadence_seconds",
        "refresh_attempt_interval_seconds",
        "refresh_buffer_seconds",
        "refresh_threshold_seconds",
        "credential_identity",
        "credential_generation",
        "structurally_valid",
        "access_available",
        "refresh_possible",
        "route_usable",
        "route_unusable",
        "refresh_due",
        "expiry_available",
        "terminal_unrefreshable",
        "lifecycle_state",
        "route_unusable_reason",
        "route_unusable_at",
        "route_safety_buffer_seconds",
        "credential_health",
        "usable",
        "scheduler_error_class",
        "scheduler_error_message",
        "last_result_class",
        "terminal_refresh_blocked",
        "terminal_refresh_error_class",
    )
    metadata: Dict[str, Any] = {}
    for key in keys:
        value = event.get(key)
        if key == "scheduler_error_class":
            value = _redacted_summary_field(value)
        elif key == "scheduler_error_message":
            value = _redacted_failure_message(value)
        metadata[key] = value
    return metadata


def _oauth_refresh_successful_validation(
    event: Mapping[str, Any],
    status: str,
) -> bool:
    """Use scheduler health when present, retaining legacy event behavior."""
    if event.get("refresh_result_class") is not None:
        return event.get("credential_health") == "fresh" and not event.get("error_class")
    return status in {"refreshed", "skipped"} and not event.get("error_class")


def _build_passive_provider_auth_observation(
    config: ProviderStatusLoopConfig,
    event: Mapping[str, Any],
    *,
    provider: str,
    auth_family: str,
    auth_file: str,
    auth_file_source: str,
    credential_scope: Optional[str],
) -> Dict[str, Any]:
    observed_at = _parse_sidecar_timestamp(event.get("observed_at")) or datetime.now(timezone.utc)
    status = _provider_auth_status_from_event(event)
    metadata = {
        "auth_file_hash_algorithm": "sha256",
        "auth_file_source": auth_file_source,
        "passive_read_only": True,
        "network_calls": False,
        "credential_file_mutated": False,
        "health_poll_interval_seconds": (config.provider_auth_health_poll_interval_seconds),
    }
    if auth_family == "codex_oauth":
        metadata["codex_oauth_inventory_generation"] = event.get("codex_oauth_inventory_generation")
    if auth_family == "xai_oauth":
        metadata.update(
            {
                "credential_identity": event.get("credential_identity"),
                "scope_source": event.get("scope_source") or config.xai_oauth_scope_source,
                "structurally_valid": event.get("structurally_valid"),
                "access_available": event.get("access_available"),
                "refresh_possible": event.get("refresh_possible"),
                "route_usable": event.get("route_usable"),
                "route_unusable": event.get("route_unusable"),
                "refresh_due": event.get("refresh_due"),
                "expiry_available": event.get("expiry_available"),
                "terminal_unrefreshable": event.get("terminal_unrefreshable"),
                "lifecycle_state": event.get("lifecycle_state"),
                "route_unusable_reason": event.get("route_unusable_reason"),
                "route_unusable_at": event.get("route_unusable_at"),
                "route_safety_buffer_seconds": event.get("route_safety_buffer_seconds"),
            }
        )
    return {
        "observed_at": observed_at,
        "environment": event.get("environment") or config.environment,
        "provider": provider,
        "auth_family": auth_family,
        "credential_scope": _redacted_summary_field(credential_scope, limit=512),
        "auth_file_hash": probes.auth_file_identity_hash(auth_file),
        "status": status,
        "attempted": bool(event.get("attempted")),
        "refreshed": False,
        "skipped": False,
        "expires_at": _parse_sidecar_timestamp(event.get("expires_at")),
        "last_success_at": observed_at if status == "fresh" else None,
        "source_task": "provider_auth_health_poll",
        "error_class": _redacted_summary_field(event.get("error_class")),
        "error_message": _redacted_failure_message(event.get("error_message")),
        "metadata": metadata,
    }


def _xai_refresh_failure_remains_authoritative(
    schedule: OAuthRefreshScheduleState,
) -> bool:
    return bool(
        schedule.last_result_class == "refresh_failed"
        or schedule.last_error_class
        or schedule.terminal_refresh_error_class
    )


def _xai_passive_health_status(summary: Mapping[str, Any]) -> Optional[str]:
    value = _redacted_summary_field(summary.get("health_status") or summary.get("credential_health"))
    if value in {"fresh", "degraded", "malformed", "expired"}:
        return value
    return None


def _project_xai_oauth_passive_health_event(
    schedule: OAuthRefreshScheduleState,
    summary: Mapping[str, Any],
    *,
    reinspect: Callable[[], Mapping[str, Any]],
) -> Dict[str, Any]:
    """Keep passive xAI usability separate from refresh-outcome authority."""
    passive_summary = dict(summary)
    scheduled_identity = schedule.credential_identity
    scheduled_generation = schedule.credential_generation
    initial_generation = _oauth_refresh_generation(passive_summary)
    reinspection_performed = False
    stale_snapshot_rejected = False

    if (
        scheduled_generation is not None
        and initial_generation is not None
        and initial_generation != scheduled_generation
    ):
        reinspection_performed = True
        try:
            passive_summary = dict(reinspect())
        except Exception:
            passive_summary = {
                "attempted": True,
                "health_status": "malformed",
                "usable": False,
                "error_class": "passive_reinspection_error",
                "error_message": "xAI OAuth passive health reinspection failed.",
            }
        stale_snapshot_rejected = _oauth_refresh_generation(passive_summary) != initial_generation

    passive_identity = _oauth_refresh_identity(passive_summary)
    passive_generation = _oauth_refresh_generation(passive_summary)
    passive_health = _xai_passive_health_status(passive_summary)
    passive_usable = bool(passive_summary.get("usable"))
    had_authoritative_failure = _xai_refresh_failure_remains_authoritative(schedule)
    confirmed_new_usable_generation = bool(
        reinspection_performed
        and scheduled_generation is not None
        and passive_generation is not None
        and passive_generation != scheduled_generation
        and passive_usable
        and (scheduled_identity is not None and passive_identity is not None and passive_identity == scheduled_identity)
    )

    event = dict(passive_summary)
    event.update(
        {
            "passive_credential_health": passive_health,
            "passive_usable": passive_usable,
            "passive_credential_identity": passive_identity,
            "passive_credential_generation": passive_generation,
            "passive_error_class": _redacted_summary_field(passive_summary.get("error_class")),
            "passive_error_message": _redacted_failure_message(passive_summary.get("error_message")),
            "passive_reinspection_performed": reinspection_performed,
            "passive_snapshot_stale": stale_snapshot_rejected,
            "scheduler_generation_replaced": False,
        }
    )

    if had_authoritative_failure and confirmed_new_usable_generation:
        schedule.last_result_class = None
        schedule.last_error_class = None
        schedule.last_error_message = None
        schedule.terminal_refresh_error_class = None
        schedule.terminal_refresh_identity = None
        schedule.credential_identity = passive_identity or schedule.credential_identity
        schedule.credential_generation = passive_generation
        schedule.credential_health = passive_health
        schedule.usable = passive_usable
        event["scheduler_generation_replaced"] = True
        event["refresh_result_class"] = "generation_replaced"
        event["scheduler_error_class"] = None
        event["scheduler_error_message"] = None
        event["last_result_class"] = None
        event["terminal_refresh_blocked"] = False
        event["terminal_refresh_error_class"] = None
        return event

    if had_authoritative_failure:
        scheduler_health = schedule.credential_health
        if scheduler_health not in {"degraded", "malformed", "expired"}:
            scheduler_health = "degraded"
        event.update(
            {
                "health_status": scheduler_health,
                "credential_health": scheduler_health,
                "usable": schedule.usable,
                "error_class": schedule.last_error_class,
                "error_message": schedule.last_error_message,
                "credential_identity": schedule.credential_identity or passive_identity,
                "credential_generation": schedule.credential_generation,
                "refresh_result_class": schedule.last_result_class or "refresh_failed",
                "scheduler_error_class": schedule.last_error_class,
                "scheduler_error_message": schedule.last_error_message,
                "last_result_class": schedule.last_result_class,
                "terminal_refresh_blocked": bool(
                    schedule.terminal_refresh_error_class
                    and schedule.terminal_refresh_identity
                    and schedule.terminal_refresh_identity
                    == (schedule.credential_generation or schedule.credential_identity)
                ),
                "terminal_refresh_error_class": (schedule.terminal_refresh_error_class),
            }
        )
        return event

    event.update(
        {
            "scheduler_error_class": schedule.last_error_class,
            "scheduler_error_message": schedule.last_error_message,
            "last_result_class": schedule.last_result_class,
            "terminal_refresh_blocked": False,
            "terminal_refresh_error_class": schedule.terminal_refresh_error_class,
        }
    )
    return event


def _build_xai_oauth_passive_auth_observation(
    config: ProviderStatusLoopConfig,
    event: Mapping[str, Any],
) -> Dict[str, Any]:
    observation = _build_passive_provider_auth_observation(
        config,
        event,
        provider="xai",
        auth_family="xai_oauth",
        auth_file=config.xai_oauth_auth_file,
        auth_file_source=config.xai_oauth_auth_file_source,
        credential_scope=event.get("scope") or config.xai_oauth_scope,
    )
    observation["last_success_at"] = None
    observation["metadata"].update(_oauth_refresh_observation_metadata(event))
    observation["metadata"].update(
        {
            "passive_credential_health": _redacted_summary_field(event.get("passive_credential_health")),
            "passive_usable": event.get("passive_usable"),
            "passive_credential_identity": _redacted_summary_field(event.get("passive_credential_identity")),
            "passive_credential_generation": _redacted_summary_field(event.get("passive_credential_generation")),
            "passive_error_class": _redacted_summary_field(event.get("passive_error_class")),
            "passive_error_message": _redacted_failure_message(event.get("passive_error_message")),
            "passive_reinspection_performed": bool(event.get("passive_reinspection_performed")),
            "passive_snapshot_stale": bool(event.get("passive_snapshot_stale")),
            "scheduler_generation_replaced": bool(event.get("scheduler_generation_replaced")),
            "passive_never_advances_success_time": True,
        }
    )
    return observation


def _persist_passive_provider_auth_observation(
    config: ProviderStatusLoopConfig,
    observation: Mapping[str, Any],
) -> tuple[bool, int, Optional[str], Optional[str]]:
    if not config.apply:
        return False, 0, None, "apply_disabled"
    try:
        inserted_count = probes.insert_provider_auth_observations(
            _resolve_dsn(config),
            [dict(observation)],
            lock_timeout_ms=config.db_lock_timeout_ms,
            statement_timeout_ms=config.db_statement_timeout_ms,
        )
    except probes.ProviderStatusDatabaseWriteSkipped as exc:
        return False, 0, exc.error_class, _redacted_failure_message(str(exc))
    except Exception as exc:
        return False, 0, exc.__class__.__name__, _redacted_failure_message(str(exc))
    return True, inserted_count, None, None


def _build_codex_oauth_inventory_observation(
    config: ProviderStatusLoopConfig,
    *,
    observed_at: datetime,
) -> Dict[str, Any]:
    """Build one stable whole-inventory observation without credential reads."""
    inventory_state = "valid"
    inventory_generation: Optional[str] = None
    account_count: Optional[int] = None
    enabled_account_count: Optional[int] = None
    error_class: Optional[str] = None
    error_message: Optional[str] = None

    try:
        inventory = _resolve_codex_oauth_inventory(config)
        if inventory is None:
            inventory = load_codex_oauth_inventory()
        inventory_generation = codex_oauth_inventory_generation_digest(inventory)
        if not is_codex_oauth_inventory_generation(inventory_generation):
            raise ValueError("Codex OAuth inventory generation is invalid.")
        account_count = len(inventory.records)
        enabled_account_count = sum(1 for record in inventory.records if record.enabled)
    except Exception as exc:
        inventory_state = "unconfigured" if not _codex_oauth_inventory_is_configured() else "invalid"
        error_class = exc.__class__.__name__
        error_message = (
            "Codex OAuth inventory is not configured."
            if inventory_state == "unconfigured"
            else "Codex OAuth inventory is invalid."
        )

    metadata = {
        "codex_oauth_inventory_generation": inventory_generation,
        "inventory_state": inventory_state,
        "account_count": account_count,
        "enabled_account_count": enabled_account_count,
        "observation_cadence_seconds": config.interval_seconds,
    }
    return {
        "event": CODEX_OAUTH_INVENTORY_OBSERVATION_EVENT,
        "observed_at": _scheduler_timestamp(observed_at),
        "environment": config.environment,
        "provider": "openai",
        "auth_family": CODEX_OAUTH_INVENTORY_OBSERVATION_AUTH_FAMILY,
        "credential_scope": CODEX_OAUTH_INVENTORY_OBSERVATION_SCOPE,
        "auth_file_hash": None,
        "status": "observed" if inventory_state == "valid" else "failed",
        "attempted": True,
        "refreshed": False,
        "skipped": False,
        "expires_at": None,
        "last_success_at": None,
        "source_task": CODEX_OAUTH_INVENTORY_OBSERVATION_SOURCE_TASK,
        "error_class": _redacted_summary_field(error_class),
        "error_message": error_message,
        "codex_oauth_inventory_generation": inventory_generation,
        "codex_oauth_inventory_generation_status": (
            "valid" if inventory_generation is not None else "invalid" if inventory_state == "invalid" else "missing"
        ),
        "inventory_state": inventory_state,
        "account_count": account_count,
        "enabled_account_count": enabled_account_count,
        "observation_cadence_seconds": config.interval_seconds,
        "metadata": metadata,
    }


def _persist_codex_oauth_inventory_observation(
    config: ProviderStatusLoopConfig,
    observation: Mapping[str, Any],
) -> tuple[bool, int, Optional[str], Optional[str]]:
    if not config.apply:
        return False, 0, None, "apply_disabled"
    try:
        inserted_count = probes.insert_provider_auth_observations(
            _resolve_dsn(config),
            [dict(observation)],
            lock_timeout_ms=config.db_lock_timeout_ms,
            statement_timeout_ms=config.db_statement_timeout_ms,
        )
    except probes.ProviderStatusDatabaseWriteSkipped as exc:
        return False, 0, exc.error_class, _redacted_failure_message(str(exc))
    except Exception as exc:
        return False, 0, exc.__class__.__name__, _redacted_failure_message(str(exc))
    return True, inserted_count, None, None


def _run_codex_oauth_inventory_observation_task(
    config: ProviderStatusLoopConfig,
    *,
    now_wall: Optional[datetime] = None,
) -> Dict[str, Any]:
    observed_at = _normalize_scheduler_wall_now(now_wall)
    event = _build_codex_oauth_inventory_observation(
        config,
        observed_at=observed_at,
    )
    (
        persisted,
        inserted_count,
        skip_error_class,
        skip_reason,
    ) = _persist_codex_oauth_inventory_observation(config, event)
    event["auth_observation_persisted"] = persisted
    event["auth_observation_inserted_count"] = inserted_count
    event["auth_observation_skip_error_class"] = skip_error_class
    event["auth_observation_skip_reason"] = skip_reason
    return event


def _build_grok_oidc_auth_observation(
    config: ProviderStatusLoopConfig,
    event: Mapping[str, Any],
) -> Dict[str, Any]:
    observed_at = _parse_sidecar_timestamp(event.get("observed_at")) or datetime.now(timezone.utc)
    expires_at = _parse_sidecar_timestamp(event.get("expires_at"))
    status = _provider_auth_status_from_event(event)
    successful_validation = _oauth_refresh_successful_validation(event, status)
    auth_file = event.get("auth_file") or config.grok_oidc_auth_file
    metadata = {
        "auth_file_hash_algorithm": "sha256",
        "auth_file_source": config.grok_oidc_auth_file_source,
        "refresh_buffer_seconds": config.grok_oidc_refresh_buffer_seconds,
        "refresh_interval_seconds": config.grok_oidc_refresh_interval_seconds,
        "force_refresh": config.grok_oidc_force_refresh,
        "raw_status_flags": {
            "attempted": bool(event.get("attempted")),
            "refreshed": bool(event.get("refreshed")),
            "skipped": bool(event.get("skipped")),
        },
    }
    metadata.update(_oauth_refresh_observation_metadata(event))
    return {
        "observed_at": observed_at,
        "environment": event.get("environment") or config.environment,
        "provider": "xai",
        "auth_family": "grok_oidc",
        "credential_scope": _redacted_summary_field(
            event.get("scope"),
            limit=512,
        ),
        "auth_file_hash": probes.auth_file_identity_hash(auth_file),
        "status": status,
        "attempted": bool(event.get("attempted")),
        "refreshed": bool(event.get("refreshed")),
        "skipped": bool(event.get("skipped")),
        "expires_at": expires_at,
        "last_success_at": observed_at if successful_validation else None,
        "source_task": "grok_oidc_refresh",
        "error_class": _redacted_summary_field(event.get("error_class")),
        "error_message": _redacted_failure_message(event.get("error_message")),
        "metadata": metadata,
    }


def _persist_grok_oidc_auth_observation(
    config: ProviderStatusLoopConfig,
    event: Mapping[str, Any],
) -> tuple[bool, int, Optional[str], Optional[str]]:
    if not config.apply:
        return False, 0, None, "apply_disabled"

    observation = _build_grok_oidc_auth_observation(config, event)
    dsn = _resolve_dsn(config)
    try:
        inserted_count = probes.insert_provider_auth_observations(
            dsn,
            [observation],
            lock_timeout_ms=config.db_lock_timeout_ms,
            statement_timeout_ms=config.db_statement_timeout_ms,
        )
    except probes.ProviderStatusDatabaseWriteSkipped as exc:
        return False, 0, exc.error_class, _redacted_failure_message(str(exc))
    except Exception as exc:
        return False, 0, exc.__class__.__name__, _redacted_failure_message(str(exc))
    return True, inserted_count, None, None


def _build_codex_auth_observation(
    config: ProviderStatusLoopConfig,
    event: Mapping[str, Any],
    *,
    record: Optional[CodexOAuthCredentialRecord] = None,
) -> Dict[str, Any]:
    observed_at = _parse_sidecar_timestamp(event.get("observed_at")) or datetime.now(timezone.utc)
    expires_at = _parse_sidecar_timestamp(event.get("expires_at"))
    status = _provider_auth_status_from_event(event)
    successful_validation = _oauth_refresh_successful_validation(event, status)
    account_label = event.get("account_label")
    account_hash = event.get("account_hash")
    if record is not None:
        account_label = record.label
        account_hash = record.expected_account_hash
        auth_file = str(record.auth_path)
        auth_file_source = "codex_oauth_inventory"
    else:
        auth_file = event.get("auth_file") or config.codex_auth_file
        auth_file_source = config.codex_auth_file_source
    metadata = {
        "auth_file_hash_algorithm": "sha256",
        "auth_file_source": auth_file_source,
        "codex_oauth_inventory_generation": event.get("codex_oauth_inventory_generation"),
        "account_label": _redacted_summary_field(account_label),
        "account_hash": _redacted_summary_field(account_hash),
        "refresh_buffer_seconds": config.codex_refresh_buffer_seconds,
        "refresh_interval_seconds": config.codex_refresh_interval_seconds,
        "force_refresh": config.codex_force_refresh,
        "issued_lifetime_seconds": event.get("issued_lifetime_seconds"),
        "refresh_threshold_source": event.get("refresh_threshold_source"),
        "refresh_threshold_degraded": event.get("refresh_threshold_degraded"),
        "raw_status_flags": {
            "attempted": bool(event.get("attempted")),
            "refreshed": bool(event.get("refreshed")),
            "skipped": bool(event.get("skipped")),
        },
    }
    metadata.update(_oauth_refresh_observation_metadata(event))
    return {
        "observed_at": observed_at,
        "environment": event.get("environment") or config.environment,
        "provider": "openai",
        "auth_family": "codex_oauth",
        "credential_scope": _redacted_summary_field(
            account_label,
            limit=512,
        ),
        "auth_file_hash": probes.auth_file_identity_hash(auth_file),
        "status": status,
        "attempted": bool(event.get("attempted")),
        "refreshed": bool(event.get("refreshed")),
        "skipped": bool(event.get("skipped")),
        "expires_at": expires_at,
        "last_success_at": observed_at if successful_validation else None,
        "source_task": "codex_oauth_refresh",
        "error_class": _redacted_summary_field(event.get("error_class")),
        "error_message": _redacted_failure_message(event.get("error_message")),
        "metadata": metadata,
    }


def _persist_codex_auth_observation(
    config: ProviderStatusLoopConfig,
    event: Mapping[str, Any],
    *,
    record: Optional[CodexOAuthCredentialRecord] = None,
) -> tuple[bool, int, Optional[str], Optional[str]]:
    if not config.apply:
        return False, 0, None, "apply_disabled"

    observation = _build_codex_auth_observation(
        config,
        event,
        record=record,
    )
    dsn = _resolve_dsn(config)
    try:
        inserted_count = probes.insert_provider_auth_observations(
            dsn,
            [observation],
            lock_timeout_ms=config.db_lock_timeout_ms,
            statement_timeout_ms=config.db_statement_timeout_ms,
        )
    except probes.ProviderStatusDatabaseWriteSkipped as exc:
        return False, 0, exc.error_class, _redacted_failure_message(str(exc))
    except Exception as exc:
        return False, 0, exc.__class__.__name__, _redacted_failure_message(str(exc))
    return True, inserted_count, None, None


def _build_xai_oauth_auth_observation(
    config: ProviderStatusLoopConfig,
    event: Mapping[str, Any],
) -> Dict[str, Any]:
    observed_at = _parse_sidecar_timestamp(event.get("observed_at")) or datetime.now(timezone.utc)
    expires_at = _parse_sidecar_timestamp(event.get("expires_at"))
    status = _provider_auth_status_from_event(event)
    successful_validation = _oauth_refresh_successful_validation(event, status)
    auth_file = event.get("auth_file") or config.xai_oauth_auth_file
    metadata = {
        "auth_file_hash_algorithm": "sha256",
        "auth_file_source": config.xai_oauth_auth_file_source,
        "scope_source": event.get("scope_source") or config.xai_oauth_scope_source,
        "credential_identity": event.get("credential_identity"),
        "refresh_buffer_seconds": config.xai_oauth_refresh_buffer_seconds,
        "refresh_interval_seconds": config.xai_oauth_refresh_interval_seconds,
        "force_refresh": config.xai_oauth_force_refresh,
        "raw_status_flags": {
            "attempted": bool(event.get("attempted")),
            "refreshed": bool(event.get("refreshed")),
            "skipped": bool(event.get("skipped")),
        },
    }
    metadata.update(_oauth_refresh_observation_metadata(event))
    return {
        "observed_at": observed_at,
        "environment": event.get("environment") or config.environment,
        "provider": "xai",
        "auth_family": "xai_oauth",
        "credential_scope": _redacted_summary_field(
            event.get("scope") or config.xai_oauth_scope,
            limit=512,
        ),
        "auth_file_hash": probes.auth_file_identity_hash(auth_file),
        "status": status,
        "attempted": bool(event.get("attempted")),
        "refreshed": bool(event.get("refreshed")),
        "skipped": bool(event.get("skipped")),
        "expires_at": expires_at,
        "last_success_at": observed_at if successful_validation else None,
        "source_task": "xai_oauth_refresh",
        "error_class": _redacted_summary_field(event.get("error_class")),
        "error_message": _redacted_failure_message(event.get("error_message")),
        "metadata": metadata,
    }


def _persist_xai_oauth_auth_observation(
    config: ProviderStatusLoopConfig,
    event: Mapping[str, Any],
) -> tuple[bool, int, Optional[str], Optional[str]]:
    if not config.apply:
        return False, 0, None, "apply_disabled"

    observation = _build_xai_oauth_auth_observation(config, event)
    dsn = _resolve_dsn(config)
    try:
        inserted_count = probes.insert_provider_auth_observations(
            dsn,
            [observation],
            lock_timeout_ms=config.db_lock_timeout_ms,
            statement_timeout_ms=config.db_statement_timeout_ms,
        )
    except probes.ProviderStatusDatabaseWriteSkipped as exc:
        return False, 0, exc.error_class, _redacted_failure_message(str(exc))
    except Exception as exc:
        return False, 0, exc.__class__.__name__, _redacted_failure_message(str(exc))
    return True, inserted_count, None, None


def _build_nous_oauth_auth_observation(
    config: ProviderStatusLoopConfig,
    event: Mapping[str, Any],
) -> Dict[str, Any]:
    observed_at = _parse_sidecar_timestamp(event.get("observed_at")) or datetime.now(timezone.utc)
    expires_at = _parse_sidecar_timestamp(event.get("expires_at"))
    status = _provider_auth_status_from_event(event)
    successful_validation = _oauth_refresh_successful_validation(event, status)
    auth_file = event.get("auth_file") or config.nous_oauth_auth_file
    metadata = {
        "auth_file_hash_algorithm": "sha256",
        "auth_file_source": config.nous_oauth_auth_file_source,
        "refresh_buffer_seconds": config.nous_oauth_refresh_buffer_seconds,
        "refresh_interval_seconds": config.nous_oauth_refresh_interval_seconds,
        "force_refresh": config.nous_oauth_force_refresh,
        "raw_status_flags": {
            "attempted": bool(event.get("attempted")),
            "refreshed": bool(event.get("refreshed")),
            "skipped": bool(event.get("skipped")),
        },
    }
    metadata.update(_oauth_refresh_observation_metadata(event))
    return {
        "observed_at": observed_at,
        "environment": event.get("environment") or config.environment,
        "provider": "nous",
        "auth_family": "nous_oauth",
        "credential_scope": _redacted_summary_field(
            event.get("scope") or nous_oauth_refresh.DEFAULT_NOUS_OAUTH_SCOPE,
            limit=512,
        ),
        "auth_file_hash": probes.auth_file_identity_hash(auth_file),
        "status": status,
        "attempted": bool(event.get("attempted")),
        "refreshed": bool(event.get("refreshed")),
        "skipped": bool(event.get("skipped")),
        "expires_at": expires_at,
        "last_success_at": observed_at if successful_validation else None,
        "source_task": "nous_oauth_refresh",
        "error_class": _redacted_summary_field(event.get("error_class")),
        "error_message": _redacted_failure_message(event.get("error_message")),
        "metadata": metadata,
    }


def _persist_nous_oauth_auth_observation(
    config: ProviderStatusLoopConfig,
    event: Mapping[str, Any],
) -> tuple[bool, int, Optional[str], Optional[str]]:
    if not config.apply:
        return False, 0, None, "apply_disabled"

    observation = _build_nous_oauth_auth_observation(config, event)
    dsn = _resolve_dsn(config)
    try:
        inserted_count = probes.insert_provider_auth_observations(
            dsn,
            [observation],
            lock_timeout_ms=config.db_lock_timeout_ms,
            statement_timeout_ms=config.db_statement_timeout_ms,
        )
    except probes.ProviderStatusDatabaseWriteSkipped as exc:
        return False, 0, exc.error_class, _redacted_failure_message(str(exc))
    except Exception as exc:
        return False, 0, exc.__class__.__name__, _redacted_failure_message(str(exc))
    return True, inserted_count, None, None


def _build_cursor_agent_auth_observation(
    config: ProviderStatusLoopConfig,
    event: Mapping[str, Any],
) -> Dict[str, Any]:
    observed_at = _parse_sidecar_timestamp(event.get("observed_at")) or datetime.now(timezone.utc)
    expires_at = _parse_sidecar_timestamp(event.get("expires_at"))
    status = _provider_auth_status_from_event(event)
    successful_validation = _oauth_refresh_successful_validation(event, status)
    auth_file = event.get("auth_file") or config.cursor_agent_auth_file
    metadata = {
        "auth_file_hash_algorithm": "sha256",
        "auth_file_source": config.cursor_agent_auth_file_source,
        "refresh_buffer_seconds": config.cursor_agent_auth_refresh_buffer_seconds,
        "refresh_interval_seconds": config.cursor_agent_auth_refresh_interval_seconds,
        "force_refresh": config.cursor_agent_auth_force_refresh,
        "raw_status_flags": {
            "attempted": bool(event.get("attempted")),
            "refreshed": bool(event.get("refreshed")),
            "skipped": bool(event.get("skipped")),
        },
    }
    metadata.update(_oauth_refresh_observation_metadata(event))
    metadata.update(
        {
            "credential_fingerprint": _redacted_summary_field(event.get("credential_fingerprint")),
            "previous_credential_fingerprint": _redacted_summary_field(event.get("previous_credential_fingerprint")),
        }
    )
    return {
        "observed_at": observed_at,
        "environment": event.get("environment") or config.environment,
        "provider": "cursor_agent",
        "auth_family": "cursor_agent_auth",
        "credential_scope": _redacted_summary_field(
            event.get("refresh_method") or "apiKey_exchange",
            limit=512,
        ),
        "auth_file_hash": probes.auth_file_identity_hash(auth_file),
        "status": status,
        "attempted": bool(event.get("attempted")),
        "refreshed": bool(event.get("refreshed")),
        "skipped": bool(event.get("skipped")),
        "expires_at": expires_at,
        "last_success_at": observed_at if successful_validation else None,
        "source_task": "cursor_agent_auth_refresh",
        "error_class": _redacted_summary_field(event.get("error_class")),
        "error_message": _redacted_failure_message(event.get("error_message")),
        "metadata": metadata,
    }


def _persist_cursor_agent_auth_observation(
    config: ProviderStatusLoopConfig,
    event: Mapping[str, Any],
) -> tuple[bool, int, Optional[str], Optional[str]]:
    if not config.apply:
        return False, 0, None, "apply_disabled"

    observation = _build_cursor_agent_auth_observation(config, event)
    dsn = _resolve_dsn(config)
    try:
        inserted_count = probes.insert_provider_auth_observations(
            dsn,
            [observation],
            lock_timeout_ms=config.db_lock_timeout_ms,
            statement_timeout_ms=config.db_statement_timeout_ms,
        )
    except probes.ProviderStatusDatabaseWriteSkipped as exc:
        return False, 0, exc.error_class, _redacted_failure_message(str(exc))
    except Exception as exc:
        return False, 0, exc.__class__.__name__, _redacted_failure_message(str(exc))
    return True, inserted_count, None, None


def _build_kimi_oauth_auth_observation(
    config: ProviderStatusLoopConfig,
    event: Mapping[str, Any],
) -> Dict[str, Any]:
    observed_at = _parse_sidecar_timestamp(event.get("observed_at")) or datetime.now(timezone.utc)
    expires_at = _parse_sidecar_timestamp(event.get("expires_at"))
    status = _provider_auth_status_from_event(event)
    successful_validation = _oauth_refresh_successful_validation(event, status)
    auth_file = event.get("auth_file") or config.kimi_oauth_auth_file
    metadata = {
        "auth_file_hash_algorithm": "sha256",
        "auth_file_source": config.kimi_oauth_auth_file_source,
        "refresh_interval_seconds": config.kimi_oauth_refresh_interval_seconds,
        "force_refresh": config.kimi_oauth_force_refresh,
        "raw_status_flags": {
            "attempted": bool(event.get("attempted")),
            "refreshed": bool(event.get("refreshed")),
            "skipped": bool(event.get("skipped")),
            "auth_degraded": bool(event.get("auth_degraded")),
        },
    }
    metadata.update(_oauth_refresh_observation_metadata(event))
    return {
        "observed_at": observed_at,
        "environment": event.get("environment") or config.environment,
        "provider": "kimi_code",
        "auth_family": "kimi_oauth",
        "credential_scope": _redacted_summary_field(
            event.get("scope") or kimi_oauth_refresh.DEFAULT_KIMI_OAUTH_SCOPE,
            limit=512,
        ),
        "auth_file_hash": probes.auth_file_identity_hash(auth_file),
        "status": status,
        "attempted": bool(event.get("attempted")),
        "refreshed": bool(event.get("refreshed")),
        "skipped": bool(event.get("skipped")),
        "expires_at": expires_at,
        "last_success_at": observed_at if successful_validation else None,
        "source_task": "kimi_oauth_refresh",
        "error_class": _redacted_summary_field(event.get("error_class")),
        "error_message": _redacted_failure_message(event.get("error_message")),
        "metadata": metadata,
    }


def _persist_kimi_oauth_auth_observation(
    config: ProviderStatusLoopConfig,
    event: Mapping[str, Any],
) -> tuple[bool, int, Optional[str], Optional[str]]:
    if not config.apply:
        return False, 0, None, "apply_disabled"

    observation = _build_kimi_oauth_auth_observation(config, event)
    dsn = _resolve_dsn(config)
    try:
        inserted_count = probes.insert_provider_auth_observations(
            dsn,
            [observation],
            lock_timeout_ms=config.db_lock_timeout_ms,
            statement_timeout_ms=config.db_statement_timeout_ms,
        )
    except probes.ProviderStatusDatabaseWriteSkipped as exc:
        return False, 0, exc.error_class, _redacted_failure_message(str(exc))
    except Exception as exc:
        return False, 0, exc.__class__.__name__, _redacted_failure_message(str(exc))
    return True, inserted_count, None, None


def _provider_failure_summaries(rows: Sequence[Dict[str, Any]]) -> tuple[list[Dict[str, Any]], int]:
    failed_rows = [row for row in rows if not row.get("success")]
    summaries: list[Dict[str, Any]] = []
    for row in failed_rows[:PROVIDER_FAILURE_SUMMARY_LIMIT]:
        summaries.append(
            {
                "provider": _redacted_summary_field(row.get("provider")),
                "endpoint_key": _redacted_summary_field(row.get("endpoint_key")),
                "probe_type": _redacted_summary_field(row.get("probe_type")),
                "error_class": _redacted_summary_field(row.get("error_class")),
                "error_message": _redacted_failure_message(row.get("error_message")),
            }
        )
    return summaries, max(0, len(failed_rows) - len(summaries))


def run_cycle(config: ProviderStatusLoopConfig) -> Dict[str, Any]:
    started = time.perf_counter()
    rows = probes.collect_observations(
        probes.DEFAULT_ENDPOINTS,
        environment=config.environment,
        timeout=config.timeout,
        ping_count=config.ping_count,
        ping_timeout=config.ping_timeout,
        skip_icmp=config.skip_icmp,
    )
    inserted = False
    skipped = False
    skip_reason: Optional[str] = None
    skip_error_class: Optional[str] = None
    if config.apply:
        dsn = _resolve_dsn(config)
        try:
            probes.insert_observations(
                dsn,
                rows,
                lock_timeout_ms=config.db_lock_timeout_ms,
                statement_timeout_ms=config.db_statement_timeout_ms,
            )
        except probes.ProviderStatusDatabaseWriteSkipped as exc:
            skipped = True
            skip_reason = str(exc)
            skip_error_class = exc.error_class
        else:
            inserted = True

    elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
    successes = sum(1 for row in rows if row.get("success"))
    failures = len(rows) - successes
    summary = {
        "event": "provider_status_observations_cycle",
        "observed_at": _utc_timestamp(),
        "apply": config.apply,
        "inserted": inserted,
        "skipped": skipped,
        "skip_error_class": skip_error_class,
        "skip_reason": skip_reason,
        "environment": config.environment,
        "row_count": len(rows),
        "success_count": successes,
        "failure_count": failures,
        "duration_ms": elapsed_ms,
    }
    if failures:
        failure_summaries, omitted_count = _provider_failure_summaries(rows)
        summary["failure_summaries"] = failure_summaries
        summary["failure_summaries_omitted_count"] = omitted_count
    return summary


CODEX_RESET_CREDIT_RETRYABLE_HTTP_STATUS_CODES = {408, 425, 500, 502, 503, 504}
CODEX_RESET_CREDIT_NON_RETRYABLE_HTTP_STATUS_CODES = {
    400,
    401,
    403,
    404,
    405,
    409,
    422,
    429,
}
CODEX_RESET_CREDIT_RETRYABLE_ERROR_HINTS = (
    "operation was cancelled",
    "timeout expired",
)


def _codex_reset_credit_poll_sleep(seconds: float) -> None:
    if seconds <= 0:
        return
    CODEX_RESET_CREDIT_POLL_SLEEP_FN(seconds)


def _codex_reset_credit_poll_backoff_seconds(
    config: ProviderStatusLoopConfig,
    *,
    retry_count: int,
) -> float:
    if config.codex_reset_credit_poll_retry_backoff_seconds <= 0:
        return 0.0
    return config.codex_reset_credit_poll_retry_backoff_seconds * retry_count


def _codex_reset_credit_poll_failure_message(
    *,
    status_code: Optional[int],
    error_hint: Optional[str],
    fallback_message: str,
) -> str:
    message = "Codex reset-credit poll failed"
    if status_code is not None:
        message += f" with HTTP {status_code}"
    if error_hint:
        message += f" ({error_hint})"
    elif fallback_message:
        message += f" ({fallback_message})"
    return message + "."


def _load_codex_reset_credit_auth_context(
    record: CodexOAuthCredentialRecord,
) -> Dict[str, Any]:
    snapshot = _get_sidecar_cycle_codex_snapshot(record)
    return {
        "access_token": snapshot.access_token,
        "account_id": snapshot.account_id,
        "account_label": record.label,
        "account_hash": snapshot.account_hash,
    }


def _build_codex_reset_credit_request_headers(
    auth_context: Mapping[str, Any],
) -> Dict[str, str]:
    headers = {
        "accept": "application/json",
        "authorization": f"Bearer {auth_context['access_token']}",
    }
    account_id = auth_context.get("account_id")
    if isinstance(account_id, str) and account_id.strip():
        headers["ChatGPT-Account-Id"] = account_id.strip()
    return headers


def _json_safe_codex_reset_credit_value(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _resolve_codex_reset_credit_poll_url(
    _config: ProviderStatusLoopConfig,
) -> str:
    return DEFAULT_CODEX_RESET_CREDIT_DETAIL_URL


def _resolve_codex_usage_poll_url(config: ProviderStatusLoopConfig) -> str:
    configured = str(config.codex_usage_url).strip()
    if not configured or configured.rstrip("/") == DEFAULT_CODEX_RESET_CREDIT_DETAIL_URL.rstrip("/"):
        return DEFAULT_CODEX_USAGE_URL
    return configured


def _parse_codex_reset_credit_available_count(response_body: Mapping[str, Any]) -> int:
    """Aggregate available count for poll events; prefers per-credit detail payloads."""
    try:
        credits = _parse_codex_reset_credit_detail_credits(response_body)
    except ValueError:
        credits = []
    if credits:
        return sum(1 for credit in credits if credit.get("status") == "available")
    legacy = response_body.get("rate_limit_reset_credits")
    if isinstance(legacy, dict):
        available = legacy.get("available_count")
        if isinstance(available, bool):
            raise ValueError("Codex reset-credit payload available_count was not an integer.")
        if isinstance(available, int):
            return available
        if isinstance(available, float) and available.is_integer():
            return int(available)
        if isinstance(available, str) and available.strip().isdigit():
            return int(available.strip())
    camel_credits = response_body.get("rateLimitResetCredits")
    if isinstance(camel_credits, dict):
        available = camel_credits.get("availableCount")
        if isinstance(available, bool):
            raise ValueError("Codex reset-credit payload availableCount was not an integer.")
        if isinstance(available, int):
            return available
        if isinstance(available, float) and available.is_integer():
            return int(available)
        if isinstance(available, str) and available.strip().isdigit():
            return int(available.strip())
    if isinstance(response_body.get("credits"), list):
        return 0
    raise ValueError(
        "Codex reset-credit payload did not include credits[] or rate_limit_reset_credits.available_count."
    )


def _parse_codex_reset_credit_field(
    entry: Mapping[str, Any],
    *keys: str,
) -> Any:
    for key in keys:
        if key in entry:
            return entry.get(key)
    return None


def _parse_codex_reset_credit_credit_entry(
    entry: Mapping[str, Any],
) -> Dict[str, Any]:
    provider_credit_id = _parse_codex_reset_credit_field(entry, "id", "credit_id", "creditId")
    if provider_credit_id is not None:
        provider_credit_id = str(provider_credit_id).strip() or None
    granted_at = probes._normalize_provider_credit_timestamp(
        _parse_codex_reset_credit_field(entry, "granted_at", "grantedAt")
    )
    expires_at = probes._normalize_provider_credit_timestamp(
        _parse_codex_reset_credit_field(entry, "expires_at", "expiresAt")
    )
    redeem_started_at = probes._normalize_provider_credit_timestamp(
        _parse_codex_reset_credit_field(entry, "redeem_started_at", "redeemStartedAt")
    )
    redeemed_at = probes._normalize_provider_credit_timestamp(
        _parse_codex_reset_credit_field(entry, "redeemed_at", "redeemedAt")
    )
    reset_type = _parse_codex_reset_credit_field(entry, "reset_type", "resetType")
    if reset_type is not None:
        reset_type = str(reset_type).strip() or None
    provider_status = _parse_codex_reset_credit_field(entry, "status")
    if provider_status is not None:
        provider_status = str(provider_status).strip().lower() or None
    status = _normalize_codex_reset_credit_status(
        provider_status,
        redeemed_at=redeemed_at,
        redeem_started_at=redeem_started_at,
        expires_at=expires_at,
        observed_at=None,
    )
    return {
        "provider_credit_id": provider_credit_id,
        "granted_at": granted_at,
        "expires_at": expires_at,
        "redeem_started_at": redeem_started_at,
        "redeemed_at": redeemed_at,
        "reset_type": reset_type,
        "status": status,
        "provider_status": provider_status,
    }


def _parse_codex_reset_credit_detail_credits(
    response_body: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    credits_value = response_body.get("credits")
    if credits_value is None:
        raise ValueError("Codex reset-credit detail payload did not include credits[].")
    if not isinstance(credits_value, list):
        raise ValueError("Codex reset-credit detail payload credits was not a list.")
    parsed: List[Dict[str, Any]] = []
    for item in credits_value:
        if not isinstance(item, dict):
            continue
        parsed.append(_parse_codex_reset_credit_credit_entry(item))
    return parsed


def _normalize_codex_reset_credit_status(
    provider_status: Optional[str],
    *,
    redeemed_at: Optional[datetime],
    redeem_started_at: Optional[datetime],
    expires_at: Optional[datetime],
    observed_at: Optional[datetime],
) -> str:
    if redeemed_at is not None:
        return "used"
    if redeem_started_at is not None:
        return "used"
    if provider_status in {"used", "redeemed", "consumed", "expired"}:
        return "used" if provider_status != "expired" else "expired"
    if observed_at is not None and expires_at is not None and observed_at > expires_at:
        return "expired"
    if provider_status in {"available", "active", "unused"}:
        return "available"
    if provider_status:
        return provider_status
    return "available"


def _sanitize_codex_reset_credit_raw_fields(entry: Mapping[str, Any]) -> Dict[str, Any]:
    sanitized: Dict[str, Any] = {}
    for key, value in entry.items():
        if key not in CODEX_RESET_CREDIT_SANITIZED_RAW_FIELD_KEYS:
            continue
        sanitized[key] = _json_safe_codex_reset_credit_value(value)
    return sanitized


def _parse_codex_reset_credit_expires_at(
    response_body: Mapping[str, Any],
) -> Optional[datetime]:
    try:
        credits = _parse_codex_reset_credit_detail_credits(response_body)
    except ValueError:
        credits = []
    if credits:
        expiries = [credit["expires_at"] for credit in credits if credit.get("expires_at")]
        return max(expiries) if expiries else None
    for credits_key, expires_key in (
        ("rate_limit_reset_credits", "expires_at"),
        ("rateLimitResetCredits", "expiresAt"),
    ):
        credits_summary = response_body.get(credits_key)
        if not isinstance(credits_summary, dict):
            continue
        if expires_key not in credits_summary:
            continue
        value = credits_summary.get(expires_key)
        return probes._normalize_provider_credit_timestamp(value)
    return None


def _build_codex_reset_credit_raw_provider_fields(
    response_body: Mapping[str, Any],
    *,
    credit_entry: Optional[Mapping[str, Any]] = None,
    available_count: Optional[int] = None,
) -> Dict[str, Any]:
    if credit_entry is not None:
        return {"credit": _sanitize_codex_reset_credit_raw_fields(credit_entry)}
    for credits_key, count_key, expires_key in (
        ("rate_limit_reset_credits", "available_count", "expires_at"),
        ("rateLimitResetCredits", "availableCount", "expiresAt"),
    ):
        credits = response_body.get(credits_key)
        if not isinstance(credits, dict) or count_key not in credits:
            continue
        fields: Dict[str, Any] = {
            credits_key: {
                count_key: available_count if available_count is not None else credits.get(count_key),
            }
        }
        if expires_key in credits:
            fields[credits_key][expires_key] = _json_safe_codex_reset_credit_value(credits.get(expires_key))
        return fields
    if available_count is not None:
        return {
            "rate_limit_reset_credits": {
                "available_count": available_count,
            }
        }
    return {}


def _codex_reset_credit_poll_evidence(
    config: ProviderStatusLoopConfig,
    *,
    poll_url: str,
    status_code: int,
    attempt_count: int,
    retry_count: int,
    auth_context: Optional[Mapping[str, Any]],
    detail_endpoint: bool,
    visible_credit_count: int,
) -> Dict[str, Any]:
    auth_context = auth_context or {}
    account_id = auth_context.get("account_id")
    return {
        "signals": ["codex_reset_credit_poll"],
        "provider_fields": [
            "credits[].status",
            "credits[].reset_type",
            "credits[].granted_at",
            "credits[].expires_at",
            "credits[].redeem_started_at",
            "credits[].redeemed_at",
        ],
        "detail_endpoint": detail_endpoint,
        "poll_url": poll_url,
        "usage_url": poll_url,
        "status_code": status_code,
        "attempt_count": attempt_count,
        "retry_count": retry_count,
        "account_id_present": bool(account_id),
        "chatgpt_account_id_header_present": bool(account_id),
        "account_label": auth_context.get("account_label"),
        "account_hash": auth_context.get("account_hash"),
        "visible_credit_count": visible_credit_count,
    }


def _apply_codex_reset_credit_visible_source_url(
    observations: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    if not observations:
        return observations
    available_rows = [row for row in observations if row.get("status") == "available"]
    if not available_rows:
        return observations
    newest = max(
        available_rows,
        key=lambda row: row.get("granted_at") or datetime.min.replace(tzinfo=timezone.utc),
    )
    updated: List[Dict[str, Any]] = []
    for row in observations:
        if row is newest and not row.get("source_url"):
            merged = dict(row)
            merged["source_url"] = DEFAULT_CODEX_RESET_CREDIT_LATEST_VISIBLE_SOURCE_URL
            updated.append(merged)
        else:
            updated.append(row)
    return updated


def _codex_auth_context_account_hash(
    auth_context: Mapping[str, Any],
) -> Optional[str]:
    configured_hash = auth_context.get("account_hash")
    if isinstance(configured_hash, str) and configured_hash.strip():
        return configured_hash.strip()
    return probes.account_identity_hash(auth_context.get("account_id"))


def _build_codex_reset_credit_observations(
    config: ProviderStatusLoopConfig,
    *,
    observed_at: datetime,
    response_body: Mapping[str, Any],
    auth_context: Mapping[str, Any],
    status_code: int,
    attempt_count: int,
    retry_count: int,
    poll_url: str,
) -> List[Dict[str, Any]]:
    account_hash = _codex_auth_context_account_hash(auth_context)
    if account_hash is None:
        raise ValueError("Codex reset-credit poll could not derive a stable hashed account identity.")
    detail_endpoint = True
    try:
        parsed_credits = _parse_codex_reset_credit_detail_credits(response_body)
    except ValueError:
        detail_endpoint = False
        parsed_credits = []

    observations: List[Dict[str, Any]] = []
    if parsed_credits:
        for parsed in parsed_credits:
            credit_identity = probes.derive_provider_credit_identity(
                account_hash=account_hash,
                credit_family=DEFAULT_CODEX_RESET_CREDIT_CREDIT_FAMILY,
                granted_at=parsed.get("granted_at"),
                expires_at=parsed.get("expires_at"),
                reset_type=parsed.get("reset_type"),
                provider_credit_id=parsed.get("provider_credit_id"),
            )
            status = _normalize_codex_reset_credit_status(
                parsed.get("provider_status"),
                redeemed_at=parsed.get("redeemed_at"),
                redeem_started_at=parsed.get("redeem_started_at"),
                expires_at=parsed.get("expires_at"),
                observed_at=observed_at,
            )
            available_count = 1 if status == "available" else 0
            raw_provider_fields = _build_codex_reset_credit_raw_provider_fields(
                response_body,
                credit_entry={
                    "id": parsed.get("provider_credit_id"),
                    "status": parsed.get("provider_status"),
                    "reset_type": parsed.get("reset_type"),
                    "granted_at": parsed.get("granted_at"),
                    "expires_at": parsed.get("expires_at"),
                    "redeem_started_at": parsed.get("redeem_started_at"),
                    "redeemed_at": parsed.get("redeemed_at"),
                },
            )
            evidence = _codex_reset_credit_poll_evidence(
                config,
                poll_url=poll_url,
                status_code=status_code,
                attempt_count=attempt_count,
                retry_count=retry_count,
                auth_context=auth_context,
                detail_endpoint=True,
                visible_credit_count=len(parsed_credits),
            )
            observations.append(
                {
                    "observed_at": observed_at,
                    "environment": config.environment,
                    "provider": "openai",
                    "account_hash": account_hash,
                    "credit_family": DEFAULT_CODEX_RESET_CREDIT_CREDIT_FAMILY,
                    "credit_type": DEFAULT_CODEX_RESET_CREDIT_CREDIT_TYPE,
                    "credit_identity": credit_identity,
                    "available_count": available_count,
                    "granted_at": parsed.get("granted_at"),
                    "expires_at": parsed.get("expires_at"),
                    "status": status,
                    "redeem_started_at": parsed.get("redeem_started_at"),
                    "redeemed_at": parsed.get("redeemed_at"),
                    "operator_annotation": None,
                    "source_url": None,
                    "raw_provider_fields": raw_provider_fields,
                    "evidence": evidence,
                    "source": DEFAULT_CODEX_RESET_CREDIT_SOURCE,
                }
            )
        observations = [probes.apply_provider_credit_seed_metadata(row) for row in observations]
        return _apply_codex_reset_credit_visible_source_url(observations)
    if detail_endpoint:
        return []

    legacy = _build_codex_reset_credit_observation_legacy(
        config,
        observed_at=observed_at,
        response_body=response_body,
        auth_context=auth_context,
        status_code=status_code,
        attempt_count=attempt_count,
        retry_count=retry_count,
        poll_url=poll_url,
        detail_endpoint=False,
    )
    return [probes.apply_provider_credit_seed_metadata(legacy)]


def _build_codex_reset_credit_observation_legacy(
    config: ProviderStatusLoopConfig,
    *,
    observed_at: datetime,
    response_body: Mapping[str, Any],
    auth_context: Mapping[str, Any],
    status_code: int,
    attempt_count: int,
    retry_count: int,
    poll_url: str,
    detail_endpoint: bool,
) -> Dict[str, Any]:
    available_count = _parse_codex_reset_credit_available_count(response_body)
    expires_at = _parse_codex_reset_credit_expires_at(response_body)
    account_hash = _codex_auth_context_account_hash(auth_context)
    if account_hash is None:
        raise ValueError("Codex reset-credit poll could not derive a stable hashed account identity.")
    credit_identity = probes.derive_provider_credit_identity(
        account_hash=account_hash,
        credit_family=DEFAULT_CODEX_RESET_CREDIT_CREDIT_FAMILY,
        granted_at=None,
        expires_at=expires_at,
        reset_type="aggregate",
        provider_credit_id=None,
    )
    raw_provider_fields = _build_codex_reset_credit_raw_provider_fields(
        response_body,
        available_count=available_count,
    )
    evidence = _codex_reset_credit_poll_evidence(
        config,
        poll_url=poll_url,
        status_code=status_code,
        attempt_count=attempt_count,
        retry_count=retry_count,
        auth_context=auth_context,
        detail_endpoint=detail_endpoint,
        visible_credit_count=0,
    )
    return {
        "observed_at": observed_at,
        "environment": config.environment,
        "provider": "openai",
        "account_hash": account_hash,
        "credit_family": DEFAULT_CODEX_RESET_CREDIT_CREDIT_FAMILY,
        "credit_type": DEFAULT_CODEX_RESET_CREDIT_CREDIT_TYPE,
        "credit_identity": credit_identity,
        "available_count": available_count,
        "granted_at": None,
        "expires_at": expires_at,
        "status": "available" if available_count > 0 else "used",
        "redeem_started_at": None,
        "redeemed_at": None,
        "operator_annotation": None,
        "source_url": None,
        "raw_provider_fields": raw_provider_fields,
        "evidence": evidence,
        "source": DEFAULT_CODEX_RESET_CREDIT_SOURCE,
    }


def _build_codex_reset_credit_observation(
    config: ProviderStatusLoopConfig,
    *,
    observed_at: datetime,
    response_body: Mapping[str, Any],
    auth_context: Mapping[str, Any],
    status_code: int,
    attempt_count: int,
    retry_count: int,
) -> Dict[str, Any]:
    poll_url = _resolve_codex_reset_credit_poll_url(config)
    rows = _build_codex_reset_credit_observations(
        config,
        observed_at=observed_at,
        response_body=response_body,
        auth_context=auth_context,
        status_code=status_code,
        attempt_count=attempt_count,
        retry_count=retry_count,
        poll_url=poll_url,
    )
    if not rows:
        raise ValueError("Codex reset-credit poll produced no observations.")
    return rows[0]


def _synthesize_codex_reset_credit_lifecycle_observations(
    config: ProviderStatusLoopConfig,
    *,
    observed_at: datetime,
    account_hash: str,
    visible_identities: set[str],
    status_code: int,
    attempt_count: int,
    retry_count: int,
    poll_url: str,
) -> List[Dict[str, Any]]:
    dsn = _resolve_dsn(config)
    if not dsn:
        return []
    current_rows = probes.load_provider_credit_current_rows(
        dsn,
        environment=config.environment,
        provider="openai",
        account_hash=account_hash,
        credit_family=DEFAULT_CODEX_RESET_CREDIT_CREDIT_FAMILY,
        source=DEFAULT_CODEX_RESET_CREDIT_SOURCE,
        lock_timeout_ms=config.db_lock_timeout_ms,
        statement_timeout_ms=config.db_statement_timeout_ms,
    )
    synthesized: List[Dict[str, Any]] = []
    for current in current_rows:
        identity = str(current.get("credit_identity") or "").strip()
        if not identity or identity in visible_identities:
            continue
        if str(current.get("status") or "").lower() != "available":
            continue
        expires_at = current.get("expires_at")
        if isinstance(expires_at, str):
            expires_at = probes._normalize_provider_credit_timestamp(expires_at)
        if expires_at is not None and observed_at > expires_at:
            next_status = "expired"
        else:
            next_status = "used"
        evidence = dict(current.get("evidence") or {})
        evidence.update(
            {
                "lifecycle_inference": next_status,
                "lifecycle_reason": ("credit_missing_before_expiry" if next_status == "used" else "credit_past_expiry"),
                "detail_endpoint": True,
                "poll_url": poll_url,
                "status_code": status_code,
                "attempt_count": attempt_count,
                "retry_count": retry_count,
            }
        )
        synthesized.append(
            {
                "observed_at": observed_at,
                "environment": config.environment,
                "provider": "openai",
                "account_hash": account_hash,
                "credit_family": DEFAULT_CODEX_RESET_CREDIT_CREDIT_FAMILY,
                "credit_type": current.get("credit_type") or DEFAULT_CODEX_RESET_CREDIT_CREDIT_TYPE,
                "credit_identity": identity,
                "available_count": 0,
                "granted_at": current.get("granted_at"),
                "expires_at": expires_at,
                "status": next_status,
                "redeem_started_at": current.get("redeem_started_at"),
                "redeemed_at": current.get("redeemed_at"),
                "operator_annotation": current.get("operator_annotation"),
                "source_url": current.get("source_url"),
                "raw_provider_fields": current.get("raw_provider_fields") or {},
                "evidence": evidence,
                "source": DEFAULT_CODEX_RESET_CREDIT_SOURCE,
            }
        )
    return synthesized


def _build_codex_reset_credit_seed_observations(
    config: ProviderStatusLoopConfig,
    *,
    observed_at: datetime,
    account_hash: str,
    auth_context: Optional[Mapping[str, Any]] = None,
    visible_identities: set[str],
    visible_credit_windows: Optional[set[tuple[Optional[datetime], Optional[datetime]]]] = None,
    status_code: int,
    attempt_count: int,
    retry_count: int,
    poll_url: str,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for seed in probes.CODEX_RESET_CREDIT_SEED_METADATA:
        granted_at = probes._normalize_provider_credit_timestamp(seed.get("granted_at"))
        expires_at = probes._normalize_provider_credit_timestamp(seed.get("expires_at"))
        if granted_at is None:
            continue
        reset_type = str(seed.get("reset_type") or "codex_rate_limits").strip()
        credit_identity = probes.derive_provider_credit_identity(
            account_hash=account_hash,
            credit_family=DEFAULT_CODEX_RESET_CREDIT_CREDIT_FAMILY,
            granted_at=granted_at,
            expires_at=expires_at,
            reset_type=reset_type,
            provider_credit_id=None,
        )
        if credit_identity in visible_identities:
            continue
        if visible_credit_windows:
            if any(
                _codex_reset_credit_seed_matches_visible_window(
                    granted_at=granted_at,
                    expires_at=expires_at,
                    visible_granted_at=visible_granted_at,
                    visible_expires_at=visible_expires_at,
                )
                for visible_granted_at, visible_expires_at in visible_credit_windows
            ):
                continue
        status = "expired" if expires_at is not None and observed_at > expires_at else "used"
        raw_provider_fields = {
            "seed": {
                "granted_at": granted_at.isoformat().replace("+00:00", "Z"),
                "expires_at": (expires_at.isoformat().replace("+00:00", "Z") if expires_at is not None else None),
                "reset_type": reset_type,
                "operator_annotation": seed.get("operator_annotation"),
                "source_url": seed.get("source_url"),
            }
        }
        evidence = _codex_reset_credit_poll_evidence(
            config,
            poll_url=poll_url,
            status_code=status_code,
            attempt_count=attempt_count,
            retry_count=retry_count,
            auth_context=auth_context,
            detail_endpoint=True,
            visible_credit_count=len(visible_identities),
        )
        evidence.update(
            {
                "seed_backfill": True,
                "lifecycle_inference": status,
                "lifecycle_reason": (
                    "seed_credit_absent_before_expiry" if status == "used" else "seed_credit_past_expiry"
                ),
            }
        )
        rows.append(
            probes.apply_provider_credit_seed_metadata(
                {
                    "observed_at": observed_at,
                    "environment": config.environment,
                    "provider": "openai",
                    "account_hash": account_hash,
                    "credit_family": DEFAULT_CODEX_RESET_CREDIT_CREDIT_FAMILY,
                    "credit_type": DEFAULT_CODEX_RESET_CREDIT_CREDIT_TYPE,
                    "credit_identity": credit_identity,
                    "available_count": 0,
                    "granted_at": granted_at,
                    "expires_at": expires_at,
                    "status": status,
                    "redeem_started_at": None,
                    "redeemed_at": None,
                    "operator_annotation": seed.get("operator_annotation"),
                    "source_url": seed.get("source_url"),
                    "raw_provider_fields": raw_provider_fields,
                    "evidence": evidence,
                    "source": DEFAULT_CODEX_RESET_CREDIT_SOURCE,
                }
            )
        )
    return rows


def _codex_reset_credit_seed_matches_visible_window(
    *,
    granted_at: Optional[datetime],
    expires_at: Optional[datetime],
    visible_granted_at: Optional[datetime],
    visible_expires_at: Optional[datetime],
) -> bool:
    if granted_at is None or visible_granted_at is None:
        return False
    if abs((granted_at - visible_granted_at).total_seconds()) > 120:
        return False
    if expires_at is None or visible_expires_at is None:
        return True
    return abs((expires_at - visible_expires_at).total_seconds()) <= 120


def _codex_reset_credit_retryable_http_error(
    exc: urllib_error.HTTPError,
    *,
    error_hint: Optional[str],
) -> bool:
    status_code = exc.code
    if status_code in {401, 403, 429}:
        return False
    normalized_hint = (error_hint or "").strip().lower()
    if (
        status_code == 400
        and normalized_hint
        and any(hint in normalized_hint for hint in CODEX_RESET_CREDIT_RETRYABLE_ERROR_HINTS)
    ):
        return True
    if status_code in CODEX_RESET_CREDIT_NON_RETRYABLE_HTTP_STATUS_CODES:
        return False
    if status_code in CODEX_RESET_CREDIT_RETRYABLE_HTTP_STATUS_CODES:
        return True
    return False


def _codex_reset_credit_retryable_url_error(exc: urllib_error.URLError) -> bool:
    reason = getattr(exc, "reason", None)
    if isinstance(reason, TimeoutError):
        return True
    if isinstance(reason, OSError) and getattr(reason, "errno", None) in {
        110,
        111,
        113,
    }:
        return True
    message = str(reason or exc).strip().lower()
    return any(hint in message for hint in CODEX_RESET_CREDIT_RETRYABLE_ERROR_HINTS)


def _report_codex_poll_rejection(
    config: ProviderStatusLoopConfig,
    record: CodexOAuthCredentialRecord,
    access_token: str,
    error_body: str,
) -> None:
    try:
        payload = json.loads(error_body)
    except ValueError:
        return
    error = payload.get("error") if isinstance(payload, dict) else None
    if isinstance(error, dict) and error.get("code") in CODEX_OAUTH_REJECTION_CODES:
        fingerprint = codex_oauth_access_token_fingerprint(access_token)
        record_codex_oauth_rejection(fingerprint)
        if config.codex_oauth_refresh_enabled and not config.once:
            notify_codex_oauth_rejection(record, fingerprint, wait=False)


def _fetch_codex_endpoint_payload(
    config: ProviderStatusLoopConfig,
    record: CodexOAuthCredentialRecord,
    *,
    poll_url: str,
    endpoint_name: str,
) -> Dict[str, Any]:
    max_attempts = max(1, config.codex_reset_credit_poll_max_attempts)
    attempt_count = 0
    retry_count = 0
    last_status_code: Optional[int] = None
    last_error_hint: Optional[str] = None
    last_error_message = "Codex reset-credit poll failed."
    while attempt_count < max_attempts:
        attempt_count += 1
        try:
            auth_context = _load_codex_reset_credit_auth_context(record)
            request = urllib_request.Request(
                poll_url,
                headers=_build_codex_reset_credit_request_headers(auth_context),
                method="GET",
            )
            with urllib_request.urlopen(
                request,
                timeout=config.codex_reset_credit_poll_http_timeout_seconds,
            ) as response:
                status_code = getattr(response, "status", None) or response.getcode()
                response_body = response.read().decode("utf-8")
        except urllib_error.HTTPError as exc:
            last_status_code = exc.code
            error_body = exc.read().decode("utf-8", errors="replace")
            if exc.code == 401:
                _report_codex_poll_rejection(config, record, auth_context["access_token"], error_body)
            last_error_hint = codex_oauth_refresh._extract_oauth_error_hint(
                error_body
            )
            last_error_message = _codex_reset_credit_poll_failure_message(
                status_code=last_status_code,
                error_hint=last_error_hint,
                fallback_message="",
            )
            if attempt_count < max_attempts and _codex_reset_credit_retryable_http_error(
                exc,
                error_hint=last_error_hint,
            ):
                retry_count += 1
                _codex_reset_credit_poll_sleep(
                    _codex_reset_credit_poll_backoff_seconds(
                        config,
                        retry_count=retry_count,
                    )
                )
                continue
            raise CodexResetCreditPollError(
                last_error_message,
                status_code=last_status_code,
                attempt_count=attempt_count,
                retry_count=retry_count,
            ) from exc
        except urllib_error.URLError as exc:
            last_status_code = None
            last_error_hint = None
            last_error_message = f"Codex {endpoint_name} poll failed while contacting the " f"{endpoint_name} endpoint."
            if attempt_count < max_attempts and _codex_reset_credit_retryable_url_error(exc):
                retry_count += 1
                _codex_reset_credit_poll_sleep(
                    _codex_reset_credit_poll_backoff_seconds(
                        config,
                        retry_count=retry_count,
                    )
                )
                continue
            raise CodexResetCreditPollError(
                last_error_message,
                status_code=last_status_code,
                attempt_count=attempt_count,
                retry_count=retry_count,
            ) from exc

        try:
            payload = json.loads(response_body)
        except json.JSONDecodeError as exc:
            raise CodexResetCreditPollError(
                f"Codex {endpoint_name} endpoint returned invalid JSON.",
                status_code=int(status_code),
                attempt_count=attempt_count,
                retry_count=retry_count,
            ) from exc
        if not isinstance(payload, dict):
            raise CodexResetCreditPollError(
                f"Codex {endpoint_name} endpoint returned a non-object payload.",
                status_code=int(status_code),
                attempt_count=attempt_count,
                retry_count=retry_count,
            )
        return {
            "status_code": int(status_code),
            "payload": payload,
            "auth_context": auth_context,
            "attempt_count": attempt_count,
            "retry_count": retry_count,
            "poll_url": poll_url,
        }

    raise CodexResetCreditPollError(
        last_error_message,
        status_code=last_status_code,
        attempt_count=attempt_count,
        retry_count=retry_count,
    )


def _fetch_codex_reset_credit_payload(
    config: ProviderStatusLoopConfig,
    record: CodexOAuthCredentialRecord,
) -> Dict[str, Any]:
    """Fetch reset-credit detail and usage independently for one account."""
    components: Dict[str, Any] = {}
    errors: Dict[str, Exception] = {}
    for component, poll_url, endpoint_name in (
        (
            "reset_credit",
            _resolve_codex_reset_credit_poll_url(config),
            "reset-credit",
        ),
        ("usage", _resolve_codex_usage_poll_url(config), "usage"),
    ):
        try:
            components[component] = _fetch_codex_endpoint_payload(
                config,
                record,
                poll_url=poll_url,
                endpoint_name=endpoint_name,
            )
        except Exception as exc:
            errors[component] = exc

    return {
        "components": components,
        "component_errors": errors,
        # Preserve the legacy single-payload shape for test seams and callers
        # that only provide a reset-credit response.
        **(components.get("reset_credit") or components.get("usage") or {}),
    }


def _codex_quota_number(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        parsed = float(value)
    elif isinstance(value, str) and value.strip():
        try:
            parsed = float(value.strip())
        except ValueError:
            return None
    else:
        return None
    if not math.isfinite(parsed):
        return None
    return parsed


def _codex_quota_int(value: Any) -> Optional[int]:
    parsed = _codex_quota_number(value)
    if parsed is None:
        return None
    integer = int(parsed)
    if integer != parsed:
        return None
    return integer


def _codex_quota_clean_string(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    cleaned = value.strip()
    return cleaned or None


def _codex_quota_utc_timestamp(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _codex_quota_parse_timestamp(value: Any) -> Optional[datetime]:
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            return None
        if numeric_value <= 0:
            return None
        if numeric_value > 1_000_000_000_000:
            numeric_value = numeric_value / 1000.0
        try:
            return datetime.fromtimestamp(numeric_value, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    parsed = _parse_sidecar_timestamp(value)
    if parsed is not None:
        return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)
    if isinstance(value, str):
        numeric_string_value = _codex_quota_number(value.strip())
        if numeric_string_value is not None:
            return _codex_quota_parse_timestamp(numeric_string_value)
    return None


def _codex_quota_period_from_window_minutes(
    window_minutes: Optional[int],
) -> Optional[str]:
    if window_minutes is None:
        return None
    if window_minutes == 60:
        return "hourly"
    if window_minutes == 300:
        return "five_hour"
    if window_minutes == 10080:
        return "seven_day"
    if window_minutes == 1440:
        return "daily"
    return f"{window_minutes}_minutes"


def _codex_quota_window_minutes(window: Mapping[str, Any]) -> Optional[int]:
    window_minutes = _codex_quota_int(window.get("window_minutes"))
    if window_minutes is not None:
        return window_minutes if window_minutes > 0 else None
    window_seconds = _codex_quota_int(window.get("limit_window_seconds"))
    if window_seconds is None or window_seconds <= 0 or window_seconds % 60:
        return None
    return window_seconds // 60


def _codex_quota_normalized_window(
    window: Mapping[str, Any],
) -> Dict[str, Any]:
    normalized = dict(window)
    normalized["window_minutes"] = _codex_quota_window_minutes(window)
    normalized["resets_at"] = window.get("resets_at") if "resets_at" in window else window.get("reset_at")
    return normalized


def _coerce_codex_quota_payload(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, bytes):
        try:
            return _coerce_codex_quota_payload(value.decode("utf-8", errors="replace"))
        except Exception:
            return None
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    # Fail closed on unbounded provider-influenced text before JSON parsing.
    if not stripped or len(stripped) > 8192:
        return None
    try:
        parsed = json.loads(stripped)
    except ValueError:
        return None
    if isinstance(parsed, (dict, list)):
        return parsed
    return None


def _iter_codex_quota_dicts(root: Any) -> List[Dict[str, Any]]:
    pending: List[tuple[Any, int]] = [(root, 0)] if root is not None else []
    seen: set = set()
    dicts: List[Dict[str, Any]] = []
    while pending and len(seen) < 512:
        value, depth = pending.pop(0)
        coerced = _coerce_codex_quota_payload(value)
        if coerced is not None:
            value = coerced
        value_id = id(value)
        if value_id in seen:
            continue
        seen.add(value_id)
        if isinstance(value, dict):
            dicts.append(value)
            if depth >= 6:
                continue
            for nested_value in list(value.values()):
                if isinstance(nested_value, (dict, list, str, bytes)):
                    pending.append((nested_value, depth + 1))
        elif isinstance(value, list):
            if depth >= 6:
                continue
            for item in value[:200]:
                if isinstance(item, (dict, list, str, bytes)):
                    pending.append((item, depth + 1))
    return dicts


def _json_safe_codex_quota_value(
    value: Any,
    *,
    _seen: Optional[set] = None,
    _depth: int = 0,
) -> Any:
    if _seen is None:
        _seen = set()
    if _depth > 12:
        return "<max_depth>"
    if isinstance(value, datetime):
        return _codex_quota_utc_timestamp(value)
    if isinstance(value, dict):
        value_id = id(value)
        if value_id in _seen:
            return "<recursive>"
        _seen.add(value_id)
        try:
            return {
                str(key): _json_safe_codex_quota_value(
                    nested_value,
                    _seen=_seen,
                    _depth=_depth + 1,
                )
                for key, nested_value in list(value.items())
            }
        finally:
            _seen.discard(value_id)
    if isinstance(value, list):
        value_id = id(value)
        if value_id in _seen:
            return ["<recursive>"]
        _seen.add(value_id)
        try:
            return [
                _json_safe_codex_quota_value(
                    item,
                    _seen=_seen,
                    _depth=_depth + 1,
                )
                for item in value[:100]
            ]
        finally:
            _seen.discard(value_id)
    if isinstance(value, tuple):
        value_id = id(value)
        if value_id in _seen:
            return ["<recursive>"]
        _seen.add(value_id)
        try:
            return [
                _json_safe_codex_quota_value(
                    item,
                    _seen=_seen,
                    _depth=_depth + 1,
                )
                for item in value[:100]
            ]
        finally:
            _seen.discard(value_id)
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8", errors="replace")[:500]
        except Exception:
            return "<bytes>"
    if isinstance(value, (str, int, float, bool)) or value is None:
        if isinstance(value, str):
            return value[:1000]
        return value
    return str(value)[:500]


def _infer_codex_quota_model_family_and_tier(
    *values: Any,
) -> tuple[Optional[str], Optional[str]]:
    text = " ".join(str(value) for value in values if value is not None).lower()

    def _has_token(token: str) -> bool:
        return re.search(rf"(?<![a-z0-9_]){re.escape(token)}(?![a-z0-9_])", text) is not None

    model_tier = None
    if _has_token("sonnet"):
        model_tier = "sonnet"
    elif _has_token("opus"):
        model_tier = "opus"
    elif _has_token("haiku"):
        model_tier = "haiku"
    elif "flash-lite" in text or "flash_lite" in text or _has_token("flash-lite"):
        model_tier = "flash_lite"
    elif _has_token("flash"):
        model_tier = "flash"
    elif _has_token("pro"):
        model_tier = "pro"

    if "claude" in text or model_tier in {"sonnet", "opus", "haiku"}:
        return "claude", model_tier
    # Prefer explicit OpenAI/Codex markers over tier-based gemini inference so
    # names like gpt-5-pro / o1-pro are not misclassified as gemini solely
    # because of a "pro" token.
    if "gpt" in text or "openai" in text or _has_token("o1") or _has_token("o3") or _has_token("o4"):
        return "openai", model_tier
    if "codex" in text:
        return "codex", model_tier
    if "gemini" in text or "gemma" in text or model_tier in {"pro", "flash", "flash_lite"}:
        return "gemini", model_tier
    return None, model_tier


def _build_codex_quota_limit_key(
    *,
    provider: Optional[str],
    client_family: Optional[str],
    account_hash: Optional[str],
    limit_id: Optional[str],
    limit_name: Optional[str],
    limit_scope: Optional[str],
    quota_period: Optional[str],
    window_minutes: Optional[int],
    model: Optional[str],
    model_family: Optional[str],
    quota_family: Optional[str] = None,
) -> str:
    identity = (
        _codex_quota_clean_string(limit_id)
        or _codex_quota_clean_string(limit_name)
        or (_codex_quota_clean_string(model) if str(limit_scope or "").startswith("model") else None)
        or _codex_quota_clean_string(model_family)
        or "default"
    )
    parts = (
        provider or "unknown_provider",
        client_family or "unknown_client",
        account_hash or "unknown_account",
        identity,
        limit_scope or quota_period or "unknown_scope",
        str(window_minutes or "unknown_window"),
    )
    if quota_family and quota_family != "overall":
        parts = (*parts, quota_family)
    normalized_parts = [
        re.sub(r"[^a-z0-9_.-]+", "_", str(part).strip().lower()).strip("_") or "unknown" for part in parts
    ]
    return ":".join(normalized_parts)


def _codex_quota_upstream_model(
    *sources: Mapping[str, Any],
) -> Optional[str]:
    for source in sources:
        for key in ("model", "model_id", "model_slug"):
            value = source.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return None


def _find_codex_quota_rate_limits(
    response_body: Mapping[str, Any],
) -> tuple[Optional[Mapping[str, Any]], Optional[Mapping[str, Any]]]:
    for candidate in _iter_codex_quota_dicts(response_body):
        candidate_rate_limits = candidate.get("rate_limits")
        if not isinstance(candidate_rate_limits, dict):
            continue
        if not (
            isinstance(candidate_rate_limits.get("primary"), dict)
            or isinstance(candidate_rate_limits.get("secondary"), dict)
        ):
            continue
        return candidate_rate_limits, candidate
    return None, None


def _find_codex_quota_rate_limit_sources(
    response_body: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    """Return overall and provider-present additional Codex quota families."""
    sources: List[Dict[str, Any]] = []

    def _append_source(
        rate_limits: Any,
        parent: Mapping[str, Any],
        *,
        quota_family: str,
        source_path: str,
        identity_source: Mapping[str, Any],
    ) -> None:
        if not isinstance(rate_limits, Mapping):
            return
        has_live_window = any(
            isinstance(rate_limits.get(key), Mapping) for key in ("primary_window", "secondary_window")
        )
        has_legacy_window = any(isinstance(rate_limits.get(key), Mapping) for key in ("primary", "secondary"))
        if not has_live_window and not has_legacy_window:
            return
        sources.append(
            {
                "rate_limits": rate_limits,
                "parent": parent,
                "quota_family": quota_family,
                "source_path": source_path,
                "identity_source": identity_source,
            }
        )

    root_rate_limits = response_body.get("rate_limit")
    root_source_count = len(sources)
    if isinstance(root_rate_limits, Mapping):
        _append_source(
            root_rate_limits,
            response_body,
            quota_family="overall",
            source_path="rate_limit",
            identity_source=response_body,
        )
    if len(sources) == root_source_count:
        legacy_root_rate_limits = response_body.get("rate_limits")
        if isinstance(legacy_root_rate_limits, Mapping):
            _append_source(
                legacy_root_rate_limits,
                response_body,
                quota_family="overall",
                source_path="rate_limits",
                identity_source=response_body,
            )

    additional = response_body.get("additional_rate_limits")
    if isinstance(additional, Mapping):
        additional_items = list(additional.values())
    elif isinstance(additional, list):
        additional_items = additional
    else:
        additional_items = []
    for ordinal, entry in enumerate(additional_items):
        if not isinstance(entry, Mapping):
            continue
        rate_limits = entry.get("rate_limit")
        source_key = "rate_limit"
        if not isinstance(rate_limits, Mapping):
            rate_limits = entry.get("rate_limits")
            source_key = "rate_limits"
        identity_text = " ".join(
            str(source.get(key) or "")
            for source in (entry, rate_limits)
            if isinstance(source, Mapping)
            for key in ("model", "model_id", "limit_id", "limit_name", "name")
        ).lower()
        quota_family = "spark" if "spark" in identity_text else "overall"
        if quota_family != "spark":
            continue
        _append_source(
            rate_limits,
            entry,
            quota_family=quota_family,
            source_path=f"additional_rate_limits[{ordinal}].{source_key}",
            identity_source=entry,
        )

    if sources:
        return sources

    # Preserve the legacy nested rate_limits contract for old fixtures and
    # deployments that wrap the response one level below the root.
    for candidate in _iter_codex_quota_dicts(response_body):
        candidate_rate_limits = candidate.get("rate_limits")
        if not isinstance(candidate_rate_limits, Mapping):
            continue
        _append_source(
            candidate_rate_limits,
            candidate,
            quota_family="overall",
            source_path="rate_limits",
            identity_source=candidate,
        )
    return sources


def _codex_quota_freshness(
    *,
    observed_at: datetime,
    window_minutes: Optional[int],
    used_percentage: Optional[float],
    expected_reset_at: Optional[datetime],
) -> str:
    if expected_reset_at is not None and expected_reset_at <= observed_at:
        return "stale"
    if window_minutes is None or used_percentage is None or used_percentage < 0 or expected_reset_at is None:
        return "unknown"
    return "fresh"


def _extract_codex_quota_rate_limit_observations(
    rate_limits: Mapping[str, Any],
    *,
    record: CodexOAuthCredentialRecord,
    observed_at: datetime,
    environment: str,
    upstream_model: Optional[str],
) -> List[Dict[str, Any]]:
    """Extract per-window Codex quota observations from one rate-limits dict.

    Pure-stdlib extractor local to the sidecar. The emitted rows preserve the
    finalized observation contract consumed by the rate-limit storage payload
    builder (source, provider, client_family, window fields, evidence, model
    family inference).
    """
    limit_id = _codex_quota_clean_string(rate_limits.get("limit_id"))
    limit_name = _codex_quota_clean_string(rate_limits.get("limit_name"))
    quota_family = str(rate_limits.get("_codex_quota_family") or "overall").strip().lower()
    source_path = str(rate_limits.get("_codex_quota_source_path") or "rate_limits").strip()
    live_contract = bool(rate_limits.get("_codex_quota_live"))
    metadata = {
        "client_name": DEFAULT_CODEX_QUOTA_CLIENT,
        "litellm_environment": environment,
        "passthrough_route_family": "codex_quota_poll",
    }
    model = upstream_model
    observations: List[Dict[str, Any]] = []
    for limit_scope in ("primary", "secondary"):
        window = rate_limits.get(limit_scope)
        if not isinstance(window, dict):
            continue
        window_minutes = _codex_quota_window_minutes(window)
        used_percentage = _codex_quota_number(window.get("used_percent"))
        provider_resets_at = _codex_quota_parse_timestamp(window.get("resets_at"))
        provider_window_key = f"{limit_scope}_window" if live_contract else limit_scope
        observations.append(
            {
                "observed_at": observed_at,
                "source": "codex_token_count",
                "provider": "openai",
                "client_family": DEFAULT_CODEX_QUOTA_CLIENT,
                "limit_id": limit_id,
                "limit_name": limit_name,
                "limit_scope": limit_scope,
                "window_minutes": window_minutes,
                "provider_resets_at": provider_resets_at,
                "used_percentage": used_percentage,
                "quota_family": quota_family,
                "model": model,
                "live_contract": live_contract,
                "exhausted": bool(used_percentage is not None and used_percentage >= 100),
                "exhaustion_kind": (
                    rate_limits.get("rate_limit_reached_type") if rate_limits.get("rate_limit_reached_type") else None
                ),
                "raw_provider_fields": {
                    "limit_id": limit_id,
                    "limit_name": limit_name,
                    "limit_scope": limit_scope,
                    "window_minutes": window.get("window_minutes"),
                    "limit_window_seconds": window.get("limit_window_seconds"),
                    "used_percent": window.get("used_percent"),
                    "resets_at": window.get("resets_at"),
                    "reset_at": window.get("reset_at"),
                    "plan_type": rate_limits.get("plan_type"),
                    "rate_limit_reached_type": rate_limits.get("rate_limit_reached_type"),
                    "quota_family": quota_family,
                    "rate_limit_path": source_path,
                },
                "evidence": {
                    "signals": ["provider_rate_limits"],
                    "provider_fields": [
                        f"{source_path}.{provider_window_key}.used_percent",
                        (
                            f"{source_path}.{provider_window_key}." "limit_window_seconds"
                            if live_contract
                            else f"{source_path}.{provider_window_key}.window_minutes"
                        ),
                        (
                            f"{source_path}.{provider_window_key}.reset_at"
                            if live_contract
                            else f"{source_path}.{provider_window_key}.resets_at"
                        ),
                    ],
                },
                "metadata": metadata,
            }
        )

    finalized: List[Dict[str, Any]] = []
    for observation in observations:
        window_minutes = _codex_quota_int(observation.get("window_minutes"))
        observation["window_minutes"] = window_minutes
        observation["quota_period"] = _codex_quota_period_from_window_minutes(window_minutes)
        provider_resets_at = _codex_quota_parse_timestamp(observation.get("provider_resets_at"))
        observation["provider_resets_at"] = provider_resets_at
        observation["inferred_window_start_at"] = (
            provider_resets_at - timedelta(minutes=window_minutes)
            if provider_resets_at is not None and window_minutes is not None and window_minutes > 0
            else None
        )
        model_family, model_tier = _infer_codex_quota_model_family_and_tier(
            model,
            observation.get("limit_name"),
            observation.get("raw_provider_fields"),
        )
        observation["model_family"] = model_family
        observation["model_tier"] = model_tier
        finalized.append(observation)
    return finalized


def _normalize_codex_quota_rate_limit_source(
    source: Mapping[str, Any],
) -> Dict[str, Any]:
    rate_limits = source["rate_limits"]
    parent = source.get("parent")
    identity_source = source.get("identity_source")
    normalized = dict(rate_limits)
    if isinstance(identity_source, Mapping):
        for key in (
            "limit_id",
            "limit_name",
            "model",
            "model_id",
            "model_slug",
            "quota_key",
            "quotaKey",
            "plan_type",
            "rate_limit_reached_type",
        ):
            if normalized.get(key) is None and identity_source.get(key) is not None:
                normalized[key] = identity_source.get(key)
    for limit_scope in ("primary", "secondary"):
        live_window = rate_limits.get(f"{limit_scope}_window")
        legacy_window = rate_limits.get(limit_scope)
        if isinstance(live_window, Mapping):
            normalized[limit_scope] = _codex_quota_normalized_window(live_window)
        elif isinstance(legacy_window, Mapping):
            normalized[limit_scope] = _codex_quota_normalized_window(legacy_window)
    quota_family = str(source.get("quota_family") or "overall").strip().lower()
    source_model = _codex_quota_upstream_model(normalized, parent or {})
    source_quota_key = _codex_quota_clean_string(normalized.get("quota_key") or normalized.get("quotaKey"))
    if quota_family == "spark":
        source_model = source_model or _codex_quota_clean_string(
            (identity_source or {}).get("limit_name") if isinstance(identity_source, Mapping) else None
        )
        source_model = source_model or _codex_quota_clean_string(
            (identity_source or {}).get("model") if isinstance(identity_source, Mapping) else None
        )
        if not source_model or "spark" not in source_model.lower():
            source_model = "gpt-5.3-codex-spark"
    normalized["_codex_quota_family"] = quota_family
    normalized["_codex_quota_source_path"] = str(source.get("source_path") or "rate_limits")
    normalized["_codex_quota_live"] = any(
        isinstance(rate_limits.get(key), Mapping) for key in ("primary_window", "secondary_window")
    )
    normalized["_codex_quota_source_model"] = source_model
    normalized["_codex_quota_source_key"] = source_quota_key
    return normalized


def _build_codex_quota_rate_limit_observations(  # noqa: PLR0915
    config: ProviderStatusLoopConfig,
    *,
    record: CodexOAuthCredentialRecord,
    observed_at: datetime,
    response_body: Mapping[str, Any],
) -> tuple[list[Dict[str, Any]], Dict[str, Any]]:
    sources = _find_codex_quota_rate_limit_sources(response_body)
    if not sources:
        return [], {
            "telemetry_status": "absent",
            "window_states": {
                "primary": "absent",
                "secondary": "absent",
            },
            "period_states": {},
            "fresh_window_count": 0,
            "window_count": 0,
            "present_windows_fresh": False,
        }

    rows: list[Dict[str, Any]] = []
    window_states: Dict[str, str] = {}
    quota_periods: Dict[str, Optional[str]] = {}
    period_states: Dict[str, str] = {}
    upstream_model_present = False
    paid_credits = paid_credit_fields(response_body)
    for source in sources:
        rate_limits = _normalize_codex_quota_rate_limit_source(source)
        quota_family = str(rate_limits.get("_codex_quota_family") or "overall").strip().lower()
        source_model = rate_limits.get("_codex_quota_source_model")
        if source_model is not None:
            upstream_model_present = True
        extracted = _extract_codex_quota_rate_limit_observations(
            rate_limits,
            record=record,
            observed_at=observed_at,
            environment=config.environment,
            upstream_model=source_model,
        )
        extracted_by_scope = {
            str(observation.get("limit_scope")): observation
            for observation in extracted
            if observation.get("limit_scope") in {"primary", "secondary"}
        }
        for limit_scope in ("primary", "secondary"):
            observation = extracted_by_scope.get(limit_scope)
            window = rate_limits.get(limit_scope)
            state_key = limit_scope if quota_family == "overall" else f"{quota_family}_{limit_scope}"
            if observation is None or not isinstance(window, dict):
                window_states.setdefault(state_key, "absent")
                quota_periods.setdefault(state_key, None)
                continue

            row = dict(observation)
            window_minutes = row.get("window_minutes")
            used_percentage = _codex_quota_number(row.get("used_percentage"))
            expected_reset_at = row.get("provider_resets_at")
            freshness = _codex_quota_freshness(
                observed_at=observed_at,
                window_minutes=window_minutes,
                used_percentage=used_percentage,
                expected_reset_at=expected_reset_at,
            )
            quota_period = _codex_quota_period_from_window_minutes(window_minutes)
            window_states[state_key] = freshness
            quota_periods[state_key] = quota_period
            period_key = quota_period if quota_family == "overall" else f"{quota_family}:{quota_period}"
            if period_key is not None:
                period_states[period_key] = freshness

            fresh_used_percentage = used_percentage if freshness == "fresh" else None
            remaining_pct = (
                max(0.0, min(100.0, 100.0 - fresh_used_percentage)) if fresh_used_percentage is not None else None
            )
            limit_id = _redacted_summary_field(row.get("limit_id"))
            limit_name = _redacted_summary_field(row.get("limit_name"))
            upstream_scope = limit_id or limit_name
            raw_provider_fields = dict(row.get("raw_provider_fields") or {})
            raw_provider_fields["freshness_state"] = freshness
            if source_model is not None:
                raw_provider_fields["upstream_model"] = source_model
            evidence = dict(row.get("evidence") or {})
            if quota_family == "overall" and paid_credits:
                evidence["codex_paid_credits"] = paid_credits
            evidence.update(
                {
                    "signals": ["codex_native_quota_poll"],
                    "freshness_state": freshness,
                    "account_label": record.label,
                    "account_hash": record.expected_account_hash,
                    "environment": config.environment,
                    "upstream_limit_scope": limit_scope,
                    "quota_family": quota_family,
                }
            )
            if upstream_scope is not None:
                evidence["upstream_scope"] = upstream_scope
            if source_model is not None:
                evidence["upstream_model"] = source_model
            row.update(
                {
                    "observed_at": observed_at,
                    "provider": "openai",
                    "client_family": DEFAULT_CODEX_QUOTA_CLIENT,
                    "account_hash": record.expected_account_hash,
                    "model": source_model,
                    "source": DEFAULT_CODEX_QUOTA_SOURCE,
                    "limit_id": limit_id,
                    "limit_name": limit_name,
                    "limit_scope": limit_scope,
                    "quota_family": quota_family,
                    "window_minutes": window_minutes,
                    "quota_period": quota_period,
                    "quota_type": "tokens",
                    "provider_resets_at": expected_reset_at,
                    "remaining_pct": remaining_pct,
                    "used_percentage": fresh_used_percentage,
                    "status": freshness,
                    "exhausted": bool(
                        freshness == "fresh" and fresh_used_percentage is not None and fresh_used_percentage >= 100
                    ),
                    "raw_provider_fields": raw_provider_fields,
                    "evidence": evidence,
                    "litellm_call_id": (
                        f"codex-quota-poll-{record.label}-{quota_family}-"
                        f"{limit_scope}-{observed_at.strftime('%Y%m%d%H%M%S')}"
                    ),
                }
            )
            row["limit_key"] = _build_codex_quota_limit_key(
                provider="openai",
                client_family=DEFAULT_CODEX_QUOTA_CLIENT,
                account_hash=record.expected_account_hash,
                limit_id=limit_id,
                limit_name=limit_name,
                limit_scope=limit_scope,
                quota_period=quota_period,
                window_minutes=window_minutes,
                model=source_model,
                model_family=row.get("model_family"),
                quota_family=quota_family,
            )
            source_quota_key = rate_limits.get("_codex_quota_source_key")
            if source_quota_key is not None:
                row["quota_key"] = source_quota_key
            elif row.get("live_contract"):
                row["quota_key"] = row["limit_key"]
            rows.append(row)

    present_window_states = [state for state in window_states.values() if state != "absent"]
    present_window_count = len(present_window_states)
    fresh_window_count = sum(state == "fresh" for state in present_window_states)
    present_windows_fresh = bool(present_window_states) and all(state == "fresh" for state in present_window_states)
    if present_window_count == 0:
        telemetry_status = "absent"
    elif present_windows_fresh:
        telemetry_status = "fresh"
    elif fresh_window_count > 0:
        telemetry_status = "partial"
    elif "stale" in window_states.values():
        telemetry_status = "stale"
    else:
        telemetry_status = "unknown"
    return rows, {
        "telemetry_status": telemetry_status,
        "window_states": window_states,
        "quota_periods": quota_periods,
        "period_states": period_states,
        "fresh_window_count": fresh_window_count,
        "window_count": present_window_count,
        "present_windows_fresh": present_windows_fresh,
        "upstream_scope_present": any(row.get("limit_id") or row.get("limit_name") for row in rows),
        "upstream_model_present": upstream_model_present,
    }


def _build_codex_quota_observation_db_payload(
    observation: Mapping[str, Any],
    *,
    inventory_generation: Optional[str] = None,
) -> tuple[Any, ...]:
    """Map one finalized Codex quota row onto the rate-limit insert contract.

    Mirrors the session-history storage-field mapping so the sidecar writes
    the same public columns (client, quota_key, quota_type, remaining_pct).
    """
    limit_id = _codex_quota_clean_string(observation.get("limit_id"))
    limit_scope = _codex_quota_clean_string(observation.get("limit_scope"))
    quota_key = _codex_quota_clean_string(observation.get("quota_key"))
    if quota_key is None and limit_id and limit_scope:
        quota_key = f"{limit_id}:{limit_scope}"
    if quota_key is None:
        quota_key = (
            _codex_quota_clean_string(observation.get("limit_key"))
            or _codex_quota_clean_string(observation.get("limit_name"))
            or ":".join(
                part
                for part in (
                    _codex_quota_clean_string(observation.get("source")),
                    _codex_quota_clean_string(observation.get("model")),
                )
                if part
            )
            or "unknown_quota"
        )
    client = (
        _codex_quota_clean_string(observation.get("client_family"))
        or _codex_quota_clean_string(observation.get("client_name"))
        or _codex_quota_clean_string(
            (observation.get("metadata") or {}).get("client_name")
            if isinstance(observation.get("metadata"), Mapping)
            else None
        )
    )
    remaining_pct = _codex_quota_number(observation.get("remaining_pct"))
    if remaining_pct is not None:
        remaining_pct = max(0.0, min(100.0, remaining_pct))
    else:
        used_percentage = _codex_quota_number(observation.get("used_percentage"))
        if used_percentage is not None:
            remaining_pct = max(0.0, min(100.0, 100.0 - used_percentage))
        elif bool(observation.get("exhausted")):
            remaining_pct = 0.0
    evidence = dict(observation.get("evidence") or {})
    if inventory_generation is not None:
        evidence["codex_oauth_inventory_generation"] = inventory_generation
    return (
        observation["observed_at"],
        client,
        observation.get("client_version"),
        observation.get("account_hash"),
        observation.get("provider"),
        observation.get("model"),
        quota_key,
        observation.get("quota_period"),
        _codex_quota_clean_string(observation.get("quota_type")) or "unknown",
        observation.get("provider_resets_at"),
        remaining_pct,
        _codex_quota_number(observation.get("quota_limit")),
        _codex_quota_number(observation.get("quota_used")),
        _codex_quota_number(observation.get("quota_remaining")),
        _codex_quota_parse_timestamp(observation.get("billing_period_start_at")),
        _codex_quota_parse_timestamp(observation.get("billing_period_end_at")),
        json.dumps(_json_safe_codex_quota_value(observation.get("raw_provider_fields") or {})),
        json.dumps(_json_safe_codex_quota_value(evidence)),
        observation.get("source"),
        observation.get("session_id"),
        observation.get("trace_id"),
        observation.get("litellm_call_id"),
    )


def _call_codex_observation_writer(
    writer: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    *,
    inventory_generation: Optional[str],
) -> Any:
    """Preserve two-argument writer seams while stamping current generations."""
    generation_kwargs = dict(kwargs)
    generation_kwargs["inventory_generation"] = inventory_generation
    try:
        signature = inspect.signature(writer)
    except (TypeError, ValueError):
        return writer(*args, **generation_kwargs)
    try:
        signature.bind(*args, **generation_kwargs)
    except TypeError:
        return writer(*args, **kwargs)
    return writer(*args, **generation_kwargs)


def _persist_codex_quota_observations(
    config: ProviderStatusLoopConfig,
    observations: Sequence[Dict[str, Any]],
    *,
    inventory_generation: Optional[str] = None,
) -> int:
    if not observations:
        return 0
    dsn = _resolve_codex_quota_dsn(config)
    inserted_count = 0
    try:
        with probes.psycopg.connect(dsn) as conn:
            try:
                with conn.cursor() as cur:
                    _set_codex_quota_database_timeouts(
                        cur,
                        lock_timeout_ms=config.db_lock_timeout_ms,
                        statement_timeout_ms=config.db_statement_timeout_ms,
                    )
                    for observation in observations:
                        cur.execute(
                            GROK_BILLING_RATE_LIMIT_INSERT_SQL,
                            _build_codex_quota_observation_db_payload(
                                observation,
                                inventory_generation=inventory_generation,
                            ),
                        )
                        inserted_count += max(0, cur.rowcount)
            except (
                probes.psycopg.errors.LockNotAvailable,
                probes.psycopg.errors.QueryCanceled,
            ) as exc:
                conn.rollback()
                raise probes.ProviderStatusDatabaseWriteSkipped(
                    error_class=exc.__class__.__name__,
                    message=str(exc),
                ) from exc
    except probes.ProviderStatusDatabaseWriteSkipped:
        raise
    return inserted_count


def _set_codex_quota_database_timeouts(
    cur: Any,
    *,
    lock_timeout_ms: int,
    statement_timeout_ms: int,
) -> None:
    cur.execute(
        "SELECT set_config('application_name', %s, false)",
        (f"{probes._provider_status_db_application_name()}-codex-quota",),
    )
    cur.execute("SELECT set_config('lock_timeout', %s, true)", (f"{lock_timeout_ms}ms",))
    cur.execute(
        "SELECT set_config('statement_timeout', %s, true)",
        (f"{statement_timeout_ms}ms",),
    )


def _persist_codex_reset_credit_observation(
    config: ProviderStatusLoopConfig,
    *,
    observed_at: datetime,
    response_body: Mapping[str, Any],
    auth_context: Mapping[str, Any],
    status_code: int,
    attempt_count: int,
    retry_count: int,
    poll_url: Optional[str] = None,
    inventory_generation: Optional[str] = None,
) -> tuple[int, int]:
    resolved_poll_url = poll_url or _resolve_codex_reset_credit_poll_url(config)
    observations = _build_codex_reset_credit_observations(
        config,
        observed_at=observed_at,
        response_body=response_body,
        auth_context=auth_context,
        status_code=status_code,
        attempt_count=attempt_count,
        retry_count=retry_count,
        poll_url=resolved_poll_url,
    )
    account_hash = observations[0]["account_hash"] if observations else _codex_auth_context_account_hash(auth_context)
    if account_hash is None:
        raise ValueError("Codex reset-credit poll could not derive a stable hashed account identity.")
    visible_identities = {
        str(row.get("credit_identity") or "").strip()
        for row in observations
        if str(row.get("credit_identity") or "").strip()
    }
    visible_credit_windows = {
        (row.get("granted_at"), row.get("expires_at")) for row in observations if row.get("granted_at") is not None
    }
    seed_rows = _build_codex_reset_credit_seed_observations(
        config,
        observed_at=observed_at,
        account_hash=account_hash,
        auth_context=auth_context,
        visible_identities=visible_identities,
        visible_credit_windows=visible_credit_windows,
        status_code=status_code,
        attempt_count=attempt_count,
        retry_count=retry_count,
        poll_url=resolved_poll_url,
    )
    represented_identities = visible_identities | {
        str(row.get("credit_identity") or "").strip()
        for row in seed_rows
        if str(row.get("credit_identity") or "").strip()
    }
    lifecycle_rows = _synthesize_codex_reset_credit_lifecycle_observations(
        config,
        observed_at=observed_at,
        account_hash=account_hash,
        visible_identities=represented_identities,
        status_code=status_code,
        attempt_count=attempt_count,
        retry_count=retry_count,
        poll_url=resolved_poll_url,
    )
    rows = observations + seed_rows + lifecycle_rows
    if inventory_generation is not None:
        rows = [
            {
                **row,
                "evidence": {
                    **(row.get("evidence") or {}),
                    "codex_oauth_inventory_generation": inventory_generation,
                },
            }
            for row in rows
        ]
    dsn = _resolve_dsn(config)
    inserted_count = probes.insert_provider_credit_observations(
        dsn,
        rows,
        lock_timeout_ms=config.db_lock_timeout_ms,
        statement_timeout_ms=config.db_statement_timeout_ms,
    )
    return len(rows), inserted_count


def _run_codex_reset_credit_poll_task(  # noqa: PLR0915
    config: ProviderStatusLoopConfig,
    state: SidecarTaskState,
    *,
    now_monotonic: float,
) -> list[Dict[str, Any]]:
    if not config.codex_reset_credit_poll_enabled:
        return []

    inventory = _require_codex_oauth_inventory(config)
    records = inventory.ordered_records(enabled_only=True)
    inventory_generation = codex_oauth_inventory_generation_digest(inventory)
    events: list[Dict[str, Any]] = []
    attempted_any = False
    for record in records:
        last_attempt = state.codex_reset_credit_last_attempt_monotonic_by_label.get(record.label)
        if last_attempt is not None and now_monotonic - last_attempt < config.codex_reset_credit_poll_interval_seconds:
            continue

        attempted_any = True
        state.codex_reset_credit_last_attempt_monotonic_by_label[record.label] = now_monotonic
        observed_at = datetime.now(timezone.utc)
        summary: Dict[str, Any] = {
            "attempted": True,
            "persisted": False,
            "skipped": False,
            "account_label": record.label,
            "account_hash": record.expected_account_hash,
            "usage_url": _resolve_codex_usage_poll_url(config),
            "poll_url": _resolve_codex_reset_credit_poll_url(config),
            "available_count": None,
            "inserted_count": 0,
            "credit_observation_count": 0,
            "credit_inserted_count": 0,
            "credit_persisted": False,
            "quota_observation_count": 0,
            "quota_inserted_count": 0,
            "quota_storage_status": "not_attempted",
            "quota_health": "unknown",
            "quota_window_states": {
                "primary": "unknown",
                "secondary": "unknown",
            },
            "quota_period_states": {},
            "quota_periods": {},
            "status_code": None,
            "attempt_count": 0,
            "retry_count": 0,
            "poll_max_attempts": max(1, config.codex_reset_credit_poll_max_attempts),
            "reset_credit_error_class": None,
            "reset_credit_error_message": None,
            "quota_error_class": None,
            "quota_error_message": None,
            "error_class": None,
            "error_message": None,
        }
        try:
            fetched = _fetch_codex_reset_credit_payload(config, record)
        except Exception as exc:
            summary["error_class"] = exc.__class__.__name__
            summary["error_message"] = (
                _redacted_failure_message(str(exc))
                if isinstance(exc, CodexResetCreditPollError)
                else f"Codex quota poll for account '{record.label}' failed."
            )
            if isinstance(exc, CodexResetCreditPollError):
                summary["status_code"] = exc.status_code
                summary["attempt_count"] = exc.attempt_count
                summary["retry_count"] = exc.retry_count
            else:
                summary["attempt_count"] = 1
        else:
            components = fetched.get("components")
            component_errors = fetched.get("component_errors") or {}
            if isinstance(components, Mapping):
                detail_fetch = components.get("reset_credit")
                usage_fetch = components.get("usage")
            else:
                # Keep callers that replace the historical fetch seam working;
                # production fetches always use the two component results above.
                detail_fetch = fetched
                usage_fetch = fetched

            primary_fetch = detail_fetch or usage_fetch
            if isinstance(primary_fetch, Mapping):
                summary["status_code"] = primary_fetch.get("status_code")
                summary["attempt_count"] = primary_fetch.get("attempt_count", 1)
                summary["retry_count"] = primary_fetch.get("retry_count", 0)
            usage_fetch_error = component_errors.get("usage")
            if isinstance(usage_fetch, Mapping):
                summary["usage_status_code"] = usage_fetch.get("status_code")
                summary["usage_attempt_count"] = usage_fetch.get("attempt_count", 1)
                summary["usage_retry_count"] = usage_fetch.get("retry_count", 0)
            elif isinstance(usage_fetch_error, CodexResetCreditPollError):
                summary["usage_status_code"] = usage_fetch_error.status_code
                summary["usage_attempt_count"] = usage_fetch_error.attempt_count
                summary["usage_retry_count"] = usage_fetch_error.retry_count

            reset_credit_error = component_errors.get("reset_credit")
            if isinstance(reset_credit_error, Exception):
                summary["reset_credit_error_class"] = reset_credit_error.__class__.__name__
                summary["reset_credit_error_message"] = _redacted_failure_message(str(reset_credit_error))

            try:
                if not isinstance(detail_fetch, Mapping):
                    raise reset_credit_error or ValueError("Codex reset-credit detail poll returned no result.")
                summary["available_count"] = _parse_codex_reset_credit_available_count(detail_fetch["payload"])
                if config.apply:
                    credit_count, credit_inserted = _call_codex_observation_writer(
                        _persist_codex_reset_credit_observation,
                        (config,),
                        {
                            "observed_at": observed_at,
                            "response_body": detail_fetch["payload"],
                            "auth_context": detail_fetch["auth_context"],
                            "status_code": detail_fetch["status_code"],
                            "attempt_count": summary["attempt_count"],
                            "retry_count": summary["retry_count"],
                            "poll_url": detail_fetch.get("poll_url"),
                        },
                        inventory_generation=inventory_generation,
                    )
                    summary["credit_observation_count"] = credit_count
                    summary["credit_inserted_count"] = credit_inserted
                    summary["credit_persisted"] = credit_count > 0
                else:
                    credit_rows = _build_codex_reset_credit_observations(
                        config,
                        observed_at=observed_at,
                        response_body=detail_fetch["payload"],
                        auth_context=detail_fetch["auth_context"],
                        status_code=detail_fetch["status_code"],
                        attempt_count=summary["attempt_count"],
                        retry_count=summary["retry_count"],
                        poll_url=detail_fetch.get("poll_url") or _resolve_codex_reset_credit_poll_url(config),
                    )
                    summary["credit_observation_count"] = len(credit_rows)
            except Exception as exc:
                summary["reset_credit_error_class"] = exc.__class__.__name__
                summary["reset_credit_error_message"] = _redacted_failure_message(str(exc))

            try:
                if not isinstance(usage_fetch, Mapping):
                    if isinstance(usage_fetch_error, Exception):
                        raise usage_fetch_error
                    raise ValueError("Codex usage poll returned no result.")
                quota_observations, quota_summary = _build_codex_quota_rate_limit_observations(
                    config,
                    record=record,
                    observed_at=observed_at,
                    response_body=usage_fetch["payload"],
                )
                summary["quota_observation_count"] = len(quota_observations)
                summary["quota_window_states"] = quota_summary["window_states"]
                summary["quota_periods"] = quota_summary.get("quota_periods", {})
                summary["quota_period_states"] = quota_summary.get(
                    "period_states",
                    {},
                )
                fresh_window_count = int(quota_summary.get("fresh_window_count", 0))
                if quota_summary.get("present_windows_fresh"):
                    summary["quota_health"] = "healthy"
                elif quota_summary.get("telemetry_status") == "absent":
                    summary["quota_health"] = "absent"
                elif fresh_window_count > 0:
                    summary["quota_health"] = "degraded"
                else:
                    summary["quota_health"] = "degraded"
                if config.apply and quota_observations:
                    summary["quota_inserted_count"] = _call_codex_observation_writer(
                        _persist_codex_quota_observations,
                        (config, quota_observations),
                        {},
                        inventory_generation=inventory_generation,
                    )
                    summary["quota_storage_status"] = "persisted"
                elif not config.apply:
                    summary["quota_storage_status"] = "apply_disabled"
                else:
                    summary["quota_storage_status"] = "no_observations"
            except Exception as exc:
                component_error = usage_fetch_error if isinstance(usage_fetch_error, Exception) else None
                summary["quota_error_class"] = (
                    component_error.__class__.__name__ if component_error is not None else exc.__class__.__name__
                )
                summary["quota_error_message"] = _redacted_failure_message(str(component_error or exc))
                summary["quota_storage_status"] = "fetch_failed" if component_error is not None else "db_write_failed"
                summary["quota_health"] = "terminal"

            summary["inserted_count"] = summary["credit_inserted_count"]
            summary["persisted"] = summary["credit_persisted"]

            if summary["reset_credit_error_class"] or summary["quota_error_class"]:
                summary["error_class"] = (
                    "CodexTelemetryComponentsFailed"
                    if summary["reset_credit_error_class"] and summary["quota_error_class"]
                    else "CodexResetCreditComponentFailed"
                    if summary["reset_credit_error_class"]
                    else "CodexUsageComponentFailed"
                )
                summary["error_message"] = (
                    f"Codex reset-credit and/or quota telemetry failed for " f"account '{record.label}'."
                )

        quota_usable = summary["quota_health"] in {"healthy", "degraded", "absent"}
        state.codex_quota_usable_by_label[record.label] = quota_usable
        state.codex_quota_status_by_label[record.label] = summary["quota_health"]
        events.append(
            {
                "event": "codex_reset_credit_poll",
                "observed_at": observed_at.isoformat().replace("+00:00", "Z"),
                "environment": config.environment,
                "codex_oauth_inventory_generation": inventory_generation,
                **summary,
            }
        )

    if attempted_any or not records:
        events.append(
            _codex_account_aggregate_event(
                event_name="codex_quota_poll_aggregate",
                config=config,
                inventory_generation=inventory_generation,
                records=records,
                usable_by_label=state.codex_quota_usable_by_label,
                status_by_label=state.codex_quota_status_by_label,
            )
        )
    return events


def _load_grok_billing_access_token(auth_file: str) -> str:
    return _load_grok_billing_auth_context(auth_file)["access_token"]


def _load_kimi_usage_access_token(auth_file: str) -> str:
    """Read the Kimi CLI credential in place without copying or refreshing it."""
    credential = kimi_oauth_refresh._read_credential_payload(Path(auth_file).expanduser())
    access_token = credential.get("access_token")
    if isinstance(access_token, str) and access_token.strip():
        return access_token.strip()
    raise ValueError("Kimi Code credential does not contain a usable access token.")


def _kimi_usage_http_telemetry_class(status_code: int) -> str:
    if status_code in {401, 403}:
        return "auth"
    if status_code == 404:
        return "not_found"
    if status_code == 429:
        return "rate_limit"
    if status_code >= 500:
        return "upstream"
    return "http_error"


def _kimi_usage_poll_error(
    *,
    status_code: Optional[int],
    telemetry_class: str,
    attempt_count: int,
    retry_count: int,
    refresh_attempted: bool,
    refresh_succeeded: bool,
    message: Optional[str] = None,
) -> KimiUsagePollError:
    if message is None:
        message = "Kimi Code usage poll failed"
        if status_code is not None:
            message += f" with HTTP {status_code}"
        message += "."
    return KimiUsagePollError(
        message,
        status_code=status_code,
        telemetry_class=telemetry_class,
        attempt_count=attempt_count,
        retry_count=retry_count,
        refresh_attempted=refresh_attempted,
        refresh_succeeded=refresh_succeeded,
    )


def _read_kimi_usage_http_error(
    exc: urllib_error.HTTPError,
) -> tuple[int, Optional[BaseException]]:
    """Read one HTTP failure without retaining its response ownership."""
    usage_http_failure: Optional[BaseException] = None
    try:
        kimi_oauth_refresh._read_bounded_sanitized_http_error_payload(exc)
        status_code = exc.code
    except Exception as failure:
        usage_http_failure = kimi_oauth_refresh._detach_owned_http_failure(failure)
        raise usage_http_failure from failure
    finally:
        kimi_oauth_refresh._close_http_error_response(exc)
    return status_code, usage_http_failure


def _fetch_kimi_usage_payload(
    config: ProviderStatusLoopConfig,
) -> Dict[str, Any]:
    attempt_count = 0
    retry_count = 0
    refresh_attempted = False
    refresh_succeeded = False

    while attempt_count < 2:
        attempt_count += 1
        access_token = _load_kimi_usage_access_token(config.kimi_oauth_auth_file)
        try:
            usage_contract = _kimi_resolve_contract()
        except _KimiNativeContractError as exc:
            raise _kimi_usage_poll_error(
                status_code=None,
                telemetry_class="contract_unavailable",
                attempt_count=attempt_count,
                retry_count=retry_count,
                refresh_attempted=refresh_attempted,
                refresh_succeeded=refresh_succeeded,
                message=(
                    "Kimi Code native contract descriptor is unavailable or " "invalid; no upstream call was made."
                ),
            ) from exc
        usage_url = _kimi_resolve_endpoint_url(usage_contract, "usages")
        usage_headers = _kimi_build_outbound_headers(
            usage_contract,
            access_token,
            json_body=False,
            accept_json=True,
            fallback_user_agent=KIMI_CODE_NATIVE_FALLBACK_USER_AGENT,
        )
        request = urllib_request.Request(
            usage_url,
            headers=usage_headers,
            method="GET",
        )
        response_body: Optional[str] = None
        usage_http_failure: Optional[BaseException] = None
        try:
            with urllib_request.urlopen(
                request,
                timeout=config.kimi_usage_poll_http_timeout_seconds,
            ) as response:
                status_code = int(getattr(response, "status", None) or response.getcode())
                if 200 <= status_code < 300:
                    response_body = response.read().decode("utf-8")
        except urllib_error.HTTPError as exc:
            status_code, usage_http_failure = _read_kimi_usage_http_error(exc)
        except (urllib_error.URLError, TimeoutError, OSError) as exc:
            raise _kimi_usage_poll_error(
                status_code=None,
                telemetry_class="transport",
                attempt_count=attempt_count,
                retry_count=retry_count,
                refresh_attempted=refresh_attempted,
                refresh_succeeded=refresh_succeeded,
                message=("Kimi Code usage poll failed while contacting the native " "endpoint."),
            ) from exc
        if usage_http_failure is not None:
            raise usage_http_failure

        if status_code in {401, 403} and attempt_count == 1:
            refresh_attempted = True
            try:
                refresh_summary = kimi_oauth_refresh.refresh_kimi_oauth_auth_file(
                    config.kimi_oauth_auth_file,
                    force=True,
                    lock_file=config.kimi_oauth_lock_file,
                    http_timeout_seconds=config.kimi_oauth_http_timeout_seconds,
                )
            except Exception:
                raise _kimi_usage_poll_error(
                    status_code=status_code,
                    telemetry_class="auth",
                    attempt_count=attempt_count,
                    retry_count=retry_count,
                    refresh_attempted=True,
                    refresh_succeeded=False,
                    message=("Kimi Code usage credential refresh failed after an " "authentication rejection."),
                ) from None

            refresh_succeeded = bool(
                not refresh_summary.get("error_class")
                and not refresh_summary.get("auth_degraded")
                and (refresh_summary.get("refreshed") or refresh_summary.get("skipped"))
            )
            if not refresh_succeeded:
                raise _kimi_usage_poll_error(
                    status_code=status_code,
                    telemetry_class="auth",
                    attempt_count=attempt_count,
                    retry_count=retry_count,
                    refresh_attempted=True,
                    refresh_succeeded=False,
                    message=("Kimi Code usage credential refresh failed after an " "authentication rejection."),
                )
            retry_count = 1
            continue

        if status_code < 200 or status_code >= 300:
            raise _kimi_usage_poll_error(
                status_code=status_code,
                telemetry_class=_kimi_usage_http_telemetry_class(status_code),
                attempt_count=attempt_count,
                retry_count=retry_count,
                refresh_attempted=refresh_attempted,
                refresh_succeeded=refresh_succeeded,
            )

        try:
            payload = json.loads(response_body or "")
        except json.JSONDecodeError as exc:
            raise _kimi_usage_poll_error(
                status_code=status_code,
                telemetry_class="malformed_telemetry",
                attempt_count=attempt_count,
                retry_count=retry_count,
                refresh_attempted=refresh_attempted,
                refresh_succeeded=refresh_succeeded,
                message="Kimi Code usage endpoint returned invalid JSON.",
            ) from exc
        if not isinstance(payload, dict):
            raise _kimi_usage_poll_error(
                status_code=status_code,
                telemetry_class="malformed_telemetry",
                attempt_count=attempt_count,
                retry_count=retry_count,
                refresh_attempted=refresh_attempted,
                refresh_succeeded=refresh_succeeded,
                message="Kimi Code usage endpoint returned a non-object payload.",
            )
        return {
            "status_code": status_code,
            "payload": payload,
            "attempt_count": attempt_count,
            "retry_count": retry_count,
            "refresh_attempted": refresh_attempted,
            "refresh_succeeded": refresh_succeeded,
        }

    raise AssertionError("bounded Kimi Code usage retry loop unexpectedly exhausted")


def _normalize_kimi_usage_key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def _kimi_usage_mapping_nodes(
    payload: Mapping[str, Any],
) -> list[tuple[tuple[str, ...], Mapping[str, Any]]]:
    nodes: list[tuple[tuple[str, ...], Mapping[str, Any]]] = []
    pending: list[tuple[tuple[str, ...], Any]] = [((), payload)]
    while pending:
        path, value = pending.pop(0)
        if len(path) > 5:
            continue
        if isinstance(value, Mapping):
            nodes.append((path, value))
            for key, nested in value.items():
                pending.append((path + (str(key),), nested))
        elif isinstance(value, list):
            for index, nested in enumerate(value[:50]):
                pending.append((path + (str(index),), nested))
    return nodes


def _kimi_usage_named_value(
    mapping: Mapping[str, Any],
    field_names: Sequence[str],
) -> tuple[bool, Any]:
    normalized_names = {_normalize_kimi_usage_key(name) for name in field_names}
    for key, value in mapping.items():
        if _normalize_kimi_usage_key(key) in normalized_names:
            return True, value
    return False, None


def _parse_kimi_usage_number(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or number < 0:
        return None
    return number


def _parse_kimi_usage_timestamp(value: Any) -> Optional[datetime]:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        numeric = float(value)
        if not math.isfinite(numeric):
            return None
        if numeric > 10_000_000_000:
            numeric /= 1000.0
        try:
            return datetime.fromtimestamp(numeric, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    return _parse_grok_billing_timestamp(value)


def _find_kimi_usage_window_value(
    nodes: Sequence[tuple[tuple[str, ...], Mapping[str, Any]]],
    aliases: Collection[str],
) -> tuple[bool, Any, tuple[str, ...]]:
    normalized_aliases = {_normalize_kimi_usage_key(alias) for alias in aliases}
    for path, mapping in nodes:
        for key, value in mapping.items():
            if _normalize_kimi_usage_key(key) in normalized_aliases:
                return True, value, path + (str(key),)
        period_present, period_value = _kimi_usage_named_value(
            mapping,
            ("period", "window", "duration", "type"),
        )
        if period_present and _normalize_kimi_usage_key(period_value) in normalized_aliases:
            return True, mapping, path
    return False, None, ()


def _parse_kimi_usage_window(
    window: str,
    *,
    value_present: bool,
    value: Any,
) -> Dict[str, Any]:
    if not value_present:
        return {"window": window, "state": "absent"}
    if not isinstance(value, Mapping):
        return {"window": window, "state": "malformed"}

    fields = {
        "limit": _kimi_usage_named_value(value, KIMI_USAGE_QUOTA_LIMIT_FIELDS),
        "used": _kimi_usage_named_value(value, KIMI_USAGE_QUOTA_USED_FIELDS),
        "remaining": _kimi_usage_named_value(
            value,
            KIMI_USAGE_QUOTA_REMAINING_FIELDS,
        ),
    }
    parsed: Dict[str, Optional[float]] = {}
    for field_name, (field_present, raw_value) in fields.items():
        if not field_present:
            parsed[field_name] = None
            continue
        numeric = _parse_kimi_usage_number(raw_value)
        if numeric is None:
            return {"window": window, "state": "malformed"}
        parsed[field_name] = numeric

    if all(value is None for value in parsed.values()):
        return {"window": window, "state": "malformed"}

    quota_limit = parsed["limit"]
    quota_used = parsed["used"]
    quota_remaining = parsed["remaining"]
    if quota_remaining is None and quota_limit is not None and quota_used is not None:
        quota_remaining = max(0.0, quota_limit - quota_used)
    if quota_used is None and quota_limit is not None and quota_remaining is not None:
        quota_used = max(0.0, quota_limit - quota_remaining)

    reset_present, reset_value = _kimi_usage_named_value(value, KIMI_USAGE_RESET_FIELDS)
    start_present, start_value = _kimi_usage_named_value(value, KIMI_USAGE_START_FIELDS)
    reset_at = _parse_kimi_usage_timestamp(reset_value) if reset_present else None
    start_at = _parse_kimi_usage_timestamp(start_value) if start_present else None
    reset_state = "absent" if not reset_present else "valid" if reset_at is not None else "malformed"
    start_state = "absent" if not start_present else "valid" if start_at is not None else "malformed"

    remaining_pct: Optional[float] = None
    if quota_limit is not None and quota_limit > 0:
        if quota_remaining is not None:
            remaining_pct = max(0.0, min(100.0, quota_remaining / quota_limit * 100.0))
        elif quota_used is not None:
            remaining_pct = max(0.0, min(100.0, 100.0 - quota_used / quota_limit * 100.0))

    if quota_used is not None:
        state = "valid_zero" if quota_used == 0 else "valid_nonzero"
    else:
        numeric_values = [value for value in (quota_limit, quota_remaining) if value is not None]
        state = "valid_zero" if numeric_values and all(value == 0 for value in numeric_values) else "valid_nonzero"
    return {
        "window": window,
        "state": state,
        "quota_limit": quota_limit,
        "quota_used": quota_used,
        "quota_remaining": quota_remaining,
        "remaining_pct": remaining_pct,
        "billing_period_start_at": start_at,
        "billing_period_end_at": reset_at,
        "expected_reset_at": reset_at,
        "reset_state": reset_state,
        "start_state": start_state,
        "usage_exceeds_limit": bool(quota_limit is not None and quota_used is not None and quota_used > quota_limit),
    }


def _kimi_usage_native_5h_detail(
    raw_limits: Any,
) -> tuple[str, Optional[Mapping[str, Any]]]:
    if not isinstance(raw_limits, list):
        return "malformed", None
    for item in raw_limits[:50]:
        if not isinstance(item, Mapping):
            continue
        window = item.get("window")
        if not isinstance(window, Mapping):
            continue
        duration_present, duration_value = _kimi_usage_named_value(
            window,
            ("duration",),
        )
        unit_present, unit_value = _kimi_usage_named_value(
            window,
            ("timeUnit", "time_unit"),
        )
        duration = _parse_kimi_usage_number(duration_value) if duration_present else None
        unit = _normalize_kimi_usage_key(unit_value) if unit_present else ""
        if duration != 300 or "minute" not in unit:
            continue
        detail = item.get("detail")
        return "present", detail if isinstance(detail, Mapping) else item
    return "absent", None


def _parse_kimi_usage_native_windows(
    payload: Mapping[str, Any],
) -> tuple[Dict[str, Dict[str, Any]], set[str]]:
    snapshots: Dict[str, Dict[str, Any]] = {}
    handled: set[str] = set()

    if "limits" in payload:
        handled.add("5h")
        state, detail = _kimi_usage_native_5h_detail(payload.get("limits"))
        if state == "present":
            snapshot = _parse_kimi_usage_window(
                "5h",
                value_present=True,
                value=detail,
            )
        else:
            snapshot = {"window": "5h", "state": state}
        snapshot["parser_path"] = "native"
        snapshots["5h"] = snapshot

    if "usage" in payload:
        handled.add("7d")
        snapshot = _parse_kimi_usage_window(
            "7d",
            value_present=True,
            value=payload.get("usage"),
        )
        snapshot["parser_path"] = "native"
        snapshots["7d"] = snapshot

    if "totalQuota" in payload:
        handled.add("monthly")
        total_quota = payload.get("totalQuota")
        if isinstance(total_quota, Mapping) and not total_quota:
            snapshot = {"window": "monthly", "state": "absent"}
        else:
            value: Any
            if isinstance(total_quota, Mapping):
                detail = total_quota.get("detail")
                value = detail if isinstance(detail, Mapping) else total_quota
            else:
                value = total_quota
            snapshot = _parse_kimi_usage_window(
                "monthly",
                value_present=True,
                value=value,
            )
        snapshot["parser_path"] = "native"
        snapshots["monthly"] = snapshot

    return snapshots, handled


def _parse_kimi_usage_parallel_limit(
    nodes: Sequence[tuple[tuple[str, ...], Mapping[str, Any]]],
) -> Dict[str, Any]:
    for _path, mapping in nodes:
        parallel_present, parallel_value = _kimi_usage_named_value(mapping, ("parallel",))
        if not parallel_present:
            continue
        if not isinstance(parallel_value, Mapping):
            return {"state": "malformed", "limit": None}
        limit_present, limit_value = _kimi_usage_named_value(
            parallel_value,
            KIMI_USAGE_QUOTA_LIMIT_FIELDS,
        )
        if not limit_present:
            return {"state": "malformed", "limit": None}
        limit = _parse_kimi_usage_number(limit_value)
        if limit is None:
            return {"state": "malformed", "limit": None}
        return {
            "state": "valid_zero" if limit == 0 else "valid_nonzero",
            "limit": limit,
        }
    return {"state": "absent", "limit": None}


def _sanitize_kimi_usage_metadata_value(value: Any) -> Any:
    if isinstance(value, list):
        sanitized = [
            _redacted_summary_field(item, limit=160) for item in value[:20] if isinstance(item, (str, int, float, bool))
        ]
        return [item for item in sanitized if item is not None]
    if isinstance(value, (str, int, float, bool)):
        return _redacted_summary_field(value, limit=160)
    return None


def _kimi_usage_provider_metadata(
    payload: Mapping[str, Any],
    *,
    parallel: Mapping[str, Any],
) -> Dict[str, Any]:
    metadata: Dict[str, Any] = {}
    for source_key, target_key in (
        ("domain", "domain"),
        ("subType", "sub_type"),
    ):
        sanitized = _sanitize_kimi_usage_metadata_value(payload.get(source_key))
        if sanitized not in (None, "", []):
            metadata[target_key] = sanitized

    authentication = payload.get("authentication")
    if isinstance(authentication, Mapping):
        for source_key, target_key in (
            ("method", "authentication_method"),
            ("scope", "authentication_scope"),
        ):
            sanitized = _sanitize_kimi_usage_metadata_value(authentication.get(source_key))
            if sanitized not in (None, "", []):
                metadata[target_key] = sanitized

    user = payload.get("user")
    if isinstance(user, Mapping):
        membership = user.get("membership")
        if isinstance(membership, Mapping):
            level = _sanitize_kimi_usage_metadata_value(membership.get("level"))
            if level not in (None, "", []):
                metadata["membership_level"] = level
        region = _sanitize_kimi_usage_metadata_value(user.get("region"))
        if region not in (None, "", []):
            metadata["region"] = region

    if parallel.get("limit") is not None:
        metadata["parallel_limit"] = parallel["limit"]
    return metadata


def _kimi_usage_account_identity(
    payload: Mapping[str, Any],
) -> tuple[Optional[str], list[str]]:
    """Hash only native account IDs; never derive a durable ID from a token."""
    user = payload.get("user")
    if isinstance(user, Mapping):
        identity_parts = []
        identity_fields = []
        for field_name in ("userId", "businessId"):
            value = user.get(field_name)
            if isinstance(value, (str, int)) and str(value).strip():
                identity_parts.append(f"{field_name}={value}")
                identity_fields.append(field_name)
        if identity_parts:
            material = ("kimi-code-account|" + "|".join(identity_parts)).encode("utf-8")
            return hashlib.sha256(material).hexdigest(), identity_fields

    nodes = _kimi_usage_mapping_nodes(payload)
    for _path, mapping in nodes:
        for field_name in ("account_id", "accountId", "user_id", "userId"):
            value = mapping.get(field_name)
            if isinstance(value, (str, int)) and str(value).strip():
                material = f"kimi-code-account|{field_name}={value}".encode("utf-8")
                return hashlib.sha256(material).hexdigest(), [field_name]
        for container_name in ("account", "user"):
            nested = mapping.get(container_name)
            if isinstance(nested, Mapping):
                value = nested.get("id")
                if isinstance(value, (str, int)) and str(value).strip():
                    material = (f"kimi-code-account|{container_name}.id={value}").encode("utf-8")
                    return hashlib.sha256(material).hexdigest(), [f"{container_name}.id"]
    return None, []


def _build_kimi_usage_rate_limit_payloads(
    config: ProviderStatusLoopConfig,
    *,
    observed_at: datetime,
    response_body: Mapping[str, Any],
) -> tuple[list[tuple[Any, ...]], Dict[str, Any]]:
    nodes = _kimi_usage_mapping_nodes(response_body)
    account_hash, account_identity_fields = _kimi_usage_account_identity(response_body)
    parallel = _parse_kimi_usage_parallel_limit(nodes)
    provider_metadata = _kimi_usage_provider_metadata(
        response_body,
        parallel=parallel,
    )
    native_snapshots, native_handled = _parse_kimi_usage_native_windows(response_body)
    snapshots: list[Dict[str, Any]] = []
    window_states: Dict[str, str] = {}
    window_sources: Dict[str, str] = {}
    for window, definition in KIMI_USAGE_WINDOW_DEFINITIONS.items():
        if window in native_handled:
            snapshot = native_snapshots[window]
        else:
            value_present, value, _path = _find_kimi_usage_window_value(
                nodes,
                definition["aliases"],
            )
            snapshot = _parse_kimi_usage_window(
                window,
                value_present=value_present,
                value=value,
            )
            snapshot["parser_path"] = "drift_fallback"
        snapshots.append(snapshot)
        window_states[window] = snapshot["state"]
        window_sources[window] = snapshot["parser_path"]

    malformed_windows = sorted(window for window, state in window_states.items() if state == "malformed")
    valid_snapshots = [snapshot for snapshot in snapshots if snapshot["state"] in {"valid_zero", "valid_nonzero"}]
    parser_summary: Dict[str, Any] = {
        "source_version": KIMI_CODE_USAGE_PARSER_VERSION,
        "native_contract_version": _resolve_kimi_usage_source_version(),
        "window_states": window_states,
        "window_sources": window_sources,
        "malformed_windows": malformed_windows,
        "parallel_state": parallel["state"],
        "parallel_limit_present": parallel["limit"] is not None,
        "parallel_row_emitted": False,
        "account_identity_hashed": account_hash is not None,
        "account_identity_fields": account_identity_fields,
        "provider_metadata": provider_metadata,
        "valid_window_count": len(valid_snapshots),
    }
    if native_handled:
        parser_summary["parser_path"] = (
            "native_with_drift_fallback" if len(native_handled) < len(KIMI_USAGE_WINDOW_DEFINITIONS) else "native"
        )
    else:
        parser_summary["parser_path"] = "drift_fallback"
    if not account_hash:
        parser_summary["telemetry_status"] = "missing_account_identity"
        return [], parser_summary
    if not valid_snapshots:
        parser_summary["telemetry_status"] = "malformed" if malformed_windows else "absent"
        return [], parser_summary

    parser_summary["telemetry_status"] = "partial" if malformed_windows else "valid"
    payloads: list[tuple[Any, ...]] = []
    for snapshot in valid_snapshots:
        definition = KIMI_USAGE_WINDOW_DEFINITIONS[snapshot["window"]]
        raw_provider_fields = {
            "parser_version": KIMI_CODE_USAGE_PARSER_VERSION,
            "source_version": _resolve_kimi_usage_source_version(),
            "window": snapshot["window"],
            "parser_path": snapshot["parser_path"],
            "window_state": snapshot["state"],
            "quota_unit": KIMI_CODE_USAGE_QUOTA_TYPE,
            "quota_limit": snapshot["quota_limit"],
            "quota_used": snapshot["quota_used"],
            "quota_remaining": snapshot["quota_remaining"],
            "reset_at_state": snapshot["reset_state"],
            "period_start_state": snapshot["start_state"],
            "parallel_limit": parallel["limit"],
            "parallel_state": parallel["state"],
            "provider_metadata": provider_metadata,
        }
        evidence = {
            "signals": [
                "kimi_code_usage_payload",
                "kimi_code_native_quota_window",
            ],
            "parser_version": KIMI_CODE_USAGE_PARSER_VERSION,
            "source_version": _resolve_kimi_usage_source_version(),
            "telemetry_status": parser_summary["telemetry_status"],
            "window_state": snapshot["state"],
            "window_parser_path": snapshot["parser_path"],
            "account_identity_fields": account_identity_fields,
            "provider_metadata_keys": sorted(provider_metadata),
            "parallel_row_emitted": False,
            "unit_note": (
                "Native Kimi Code quota values are preserved as quota units; " "they are not interpreted as tokens."
            ),
        }
        if snapshot["usage_exceeds_limit"]:
            evidence["signals"].append("kimi_code_usage_exceeds_limit")
        payloads.append(
            (
                observed_at,
                KIMI_CODE_USAGE_CLIENT,
                None,
                account_hash,
                "kimi_code",
                KIMI_CODE_USAGE_MODEL,
                definition["quota_key"],
                snapshot["window"],
                KIMI_CODE_USAGE_QUOTA_TYPE,
                snapshot["expected_reset_at"],
                snapshot["remaining_pct"],
                snapshot["quota_limit"],
                snapshot["quota_used"],
                snapshot["quota_remaining"],
                snapshot["billing_period_start_at"],
                snapshot["billing_period_end_at"],
                json.dumps(raw_provider_fields, sort_keys=True),
                json.dumps(evidence, sort_keys=True),
                KIMI_CODE_USAGE_SOURCE,
                None,
                None,
                f"kimi-code-usage-poll-{observed_at.strftime('%Y%m%d%H%M%S')}",
            )
        )
    return payloads, parser_summary


def _set_kimi_usage_database_timeouts(
    cur: Any,
    *,
    lock_timeout_ms: int,
    statement_timeout_ms: int,
) -> None:
    cur.execute(
        "SELECT set_config('application_name', %s, false)",
        (f"{probes._provider_status_db_application_name()}-kimi-usage",),
    )
    cur.execute("SELECT set_config('lock_timeout', %s, true)", (f"{lock_timeout_ms}ms",))
    cur.execute(
        "SELECT set_config('statement_timeout', %s, true)",
        (f"{statement_timeout_ms}ms",),
    )


def _persist_kimi_usage_observations(
    config: ProviderStatusLoopConfig,
    payloads: Sequence[tuple[Any, ...]],
) -> int:
    if not payloads:
        return 0
    dsn = _resolve_dsn(config)
    inserted_count = 0
    try:
        with probes.psycopg.connect(dsn) as conn:
            try:
                with conn.cursor() as cur:
                    _set_kimi_usage_database_timeouts(
                        cur,
                        lock_timeout_ms=config.db_lock_timeout_ms,
                        statement_timeout_ms=config.db_statement_timeout_ms,
                    )
                    for payload in payloads:
                        cur.execute(GROK_BILLING_RATE_LIMIT_INSERT_SQL, payload)
                        inserted_count += max(0, cur.rowcount)
            except (
                probes.psycopg.errors.LockNotAvailable,
                probes.psycopg.errors.QueryCanceled,
            ) as exc:
                conn.rollback()
                raise probes.ProviderStatusDatabaseWriteSkipped(
                    error_class=exc.__class__.__name__,
                    message=str(exc),
                ) from exc
    except probes.ProviderStatusDatabaseWriteSkipped:
        raise
    return inserted_count


def _resolve_zai_coding_plan_quota_api_key() -> str:
    for name in ("ZAI_KEY", "ZAI_CODING_PLAN_API_KEY"):
        value = os.getenv(name)
        if isinstance(value, str) and value.strip():
            return value.strip()
    raise ZaiCodingPlanQuotaPollError(
        "Z.AI Coding Plan quota poll has no usable coding-plan API key.",
        telemetry_class="auth",
    )


def _hash_zai_coding_plan_account_identity(
    subscription_payload: Optional[Mapping[str, Any]] = None,
    api_key: Optional[str] = None,
) -> Optional[str]:
    """Return the canonical Z.AI account identity hash, or ``None``.

    Hashed ``customerId`` is the only canonical account identity. The API key
    is not an acceptable fallback for recovery-bearing observations: a missing
    ``customerId`` yields no account hash and cannot clear cooldown.
    """
    customer_ids: set[str] = set()
    if isinstance(subscription_payload, Mapping):
        data = subscription_payload.get("data")
        if isinstance(data, list):
            for subscription in data:
                if not isinstance(subscription, Mapping):
                    continue
                raw_customer_id = subscription.get("customerId")
                if raw_customer_id is not None and str(raw_customer_id).strip():
                    customer_ids.add(str(raw_customer_id).strip())
    if len(customer_ids) == 1:
        customer_id = next(iter(customer_ids))
        return hashlib.sha256(f"zai_coding_plan|customerId={customer_id}".encode("utf-8")).hexdigest()
    return None


def _zai_coding_plan_quota_period(unit: Any, number: Any) -> Optional[str]:
    try:
        unit_value = int(unit)
        number_value = int(number)
    except (TypeError, ValueError):
        return None
    if unit_value == 3 and number_value == 5:
        return "5h"
    if unit_value == 6 and number_value == 1:
        return "7d"
    if unit_value == 5 and number_value == 1:
        return "1d"
    return f"unit{unit_value}x{number_value}"


def _zai_coding_plan_quota_key(period: str, quota_type: str) -> str:
    if period == "5h" and quota_type == "credits":
        return ZAI_CODING_PLAN_5H_QUOTA_KEY
    if period == "7d" and quota_type == "credits":
        return ZAI_CODING_PLAN_7D_QUOTA_KEY
    if period == "5h" and quota_type == "percent":
        return ZAI_CODING_PLAN_5H_PERCENT_KEY
    if period == "7d" and quota_type == "percent":
        return ZAI_CODING_PLAN_7D_PERCENT_KEY
    return f"zai_coding_plan_{period}:{quota_type}"


def _zai_coding_plan_reset_at(value: Any) -> Optional[datetime]:
    if value in (None, ""):
        return None
    try:
        millis = float(value)
    except (TypeError, ValueError):
        return None
    if millis <= 0:
        return None
    return datetime.fromtimestamp(millis / 1000.0, tz=timezone.utc)


def _zai_coding_plan_optional_float(value: Any) -> Optional[float]:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _zai_coding_plan_remaining_pct(
    *,
    percentage: Optional[float],
    usage: Optional[float],
    remaining: Optional[float],
) -> Optional[float]:
    remaining_pct: Optional[float]
    if percentage is not None:
        remaining_pct = 100.0 - percentage
    elif usage is not None and remaining is not None and usage > 0:
        remaining_pct = remaining / usage * 100.0
    else:
        return None
    if not math.isfinite(remaining_pct):
        return None
    return max(0.0, min(100.0, remaining_pct))


def _zai_coding_plan_credit_remaining_pct(
    *,
    percentage: Optional[float],
    usage: Optional[float],
    remaining: Optional[float],
) -> Optional[float]:
    """Return the credit-window remaining percentage, or None to skip it.

    Zero usage and zero remaining without a percentage is not a usable window.
    A whole-number provider percentage within one point of the absolute
    remainder wins, so a reported 1% draw stays 99 rather than 99.9983....
    Smaller positive fractions stay unrounded.
    """
    if usage is None or remaining is None or usage < 0 or remaining < 0:
        return None
    if remaining == 0.0 and usage == 0 and percentage is None:
        return None
    if remaining == 0.0:
        return 0.0
    absolute_pct = _zai_coding_plan_remaining_pct(
        percentage=None if usage > 0 else percentage,
        usage=usage if usage > 0 else None,
        remaining=remaining if usage > 0 else None,
    )
    provider_pct = _zai_coding_plan_remaining_pct(
        percentage=percentage,
        usage=None,
        remaining=None,
    )
    if (
        absolute_pct is not None
        and provider_pct is not None
        and float(provider_pct).is_integer()
        and abs(absolute_pct - provider_pct) < 1.0
    ):
        return provider_pct
    return absolute_pct


_ZAI_CODING_PLAN_REQUIRED_WINDOWS = frozenset({"5h", "7d"})
_ZAI_CODING_PLAN_AUTHORITATIVE_LIMIT_TYPES = frozenset(
    {"CREDIT_LIMIT", "TOKENS_LIMIT", "TIME_LIMIT"}
)
_ZAI_CODING_PLAN_LEG_OUTCOMES = frozenset(
    {
        "ok",
        "http_error",
        "timeout",
        "transport",
        "auth",
        "malformed_json",
        "non_object",
        "success_false",
    }
)
_ZAI_CODING_PLAN_QUOTA_UNIT_LABELS = {
    "credits": "credits",
    "percent": "percent",
    "count": "count",
}


@dataclass(frozen=True)
class ZaiCodingPlanPollLeg:
    """One HTTP leg of a Z.AI Coding Plan status poll."""

    name: str
    http_status: Optional[int]
    outcome: str
    payload: Optional[Mapping[str, Any]]
    error_class: Optional[str]


@dataclass(frozen=True)
class ZaiCodingPlanPollResult:
    """Classified two-leg Coding Plan poll.

    ``generation_id`` is set only for a semantically complete generation.
    A failed or malformed leg is never a clean zero-observation success.
    """

    quota: ZaiCodingPlanPollLeg
    subscription: ZaiCodingPlanPollLeg
    account_hash: Optional[str]
    identity_count: int
    component_count: int
    windows_present: frozenset[str]
    required_windows_complete: bool
    generation_complete: bool
    generation_id: Optional[str]
    unsupported_only: bool
    recovery_bearing: bool


def _zai_coding_plan_leg(
    name: str,
    *,
    http_status: Optional[int] = None,
    outcome: str,
    payload: Optional[Mapping[str, Any]] = None,
    error_class: Optional[str] = None,
) -> ZaiCodingPlanPollLeg:
    if outcome not in _ZAI_CODING_PLAN_LEG_OUTCOMES:
        raise ValueError(f"unknown Z.AI Coding Plan poll leg outcome: {outcome}")
    stored_payload = payload if isinstance(payload, Mapping) else None
    return ZaiCodingPlanPollLeg(
        name=name,
        http_status=http_status,
        outcome=outcome,
        payload=stored_payload,
        error_class=error_class,
    )


def _classify_zai_coding_plan_supplied_leg(
    name: str,
    payload: Any,
) -> ZaiCodingPlanPollLeg:
    """Classify a payload that arrived without an explicit HTTP leg."""
    if payload is None:
        return _zai_coding_plan_leg(
            name,
            outcome="transport",
            error_class="missing_payload",
        )
    if not isinstance(payload, Mapping):
        return _zai_coding_plan_leg(
            name,
            outcome="non_object",
            payload=None,
            error_class="non_object",
        )
    if payload.get("success") is False:
        return _zai_coding_plan_leg(
            name,
            http_status=_zai_coding_plan_optional_http_status(payload.get("code")),
            outcome="success_false",
            payload=payload,
            error_class="success_false",
        )
    return _zai_coding_plan_leg(name, http_status=200, outcome="ok", payload=payload)


def _zai_coding_plan_optional_http_status(value: Any) -> Optional[int]:
    try:
        status = int(value)
    except (TypeError, ValueError):
        return None
    if status < 100 or status > 599:
        return None
    return status


def _zai_coding_plan_identity_count(
    subscription_payload: Optional[Mapping[str, Any]],
) -> int:
    if not isinstance(subscription_payload, Mapping):
        return 0
    data = subscription_payload.get("data")
    if not isinstance(data, list):
        return 0
    customer_ids: set[str] = set()
    for subscription in data:
        if not isinstance(subscription, Mapping):
            continue
        raw_customer_id = subscription.get("customerId")
        if raw_customer_id is not None and str(raw_customer_id).strip():
            customer_ids.add(str(raw_customer_id).strip())
    return len(customer_ids)


def _zai_coding_plan_limit_is_authoritative(limit: Mapping[str, Any]) -> bool:
    """True when the existing builder would emit a row for this limit."""
    limit_type = str(limit.get("type") or "").strip().upper()
    if limit_type not in _ZAI_CODING_PLAN_AUTHORITATIVE_LIMIT_TYPES:
        return False
    period = _zai_coding_plan_quota_period(limit.get("unit"), limit.get("number"))
    if period not in _ZAI_CODING_PLAN_REQUIRED_WINDOWS:
        return False
    percentage = _zai_coding_plan_optional_float(limit.get("percentage"))
    usage = _zai_coding_plan_optional_float(limit.get("usage"))
    remaining = _zai_coding_plan_optional_float(limit.get("remaining"))
    if limit_type == "CREDIT_LIMIT":
        return (
            _zai_coding_plan_credit_remaining_pct(
                percentage=percentage,
                usage=usage,
                remaining=remaining,
            )
            is not None
        )
    if limit_type == "TOKENS_LIMIT":
        return (
            _zai_coding_plan_remaining_pct(
                percentage=percentage,
                usage=None,
                remaining=None,
            )
            is not None
        )
    if usage is None or remaining is None or usage < 0 or remaining < 0:
        return False
    remaining_pct = _zai_coding_plan_remaining_pct(
        percentage=percentage,
        usage=usage,
        remaining=remaining,
    )
    if remaining_pct is None:
        return False
    current_value = _zai_coding_plan_optional_float(limit.get("currentValue"))
    quota_used = current_value if current_value is not None else usage - remaining
    return quota_used is None or quota_used >= 0


def _zai_coding_plan_usage_component_scan(
    usage_payload: Optional[Mapping[str, Any]],
) -> tuple[int, frozenset[str], bool, bool]:
    """Return component_count, windows, unsupported_only, structurally_ok.

    ``structurally_ok`` is False when limits are missing or not a list, or
    when ``data`` is not a mapping. Unknown is never treated as zero remaining.
    """
    if not isinstance(usage_payload, Mapping):
        return 0, frozenset(), False, False
    data = usage_payload.get("data")
    if not isinstance(data, Mapping):
        return 0, frozenset(), False, False
    limits = data.get("limits")
    if not isinstance(limits, list):
        return 0, frozenset(), False, False
    recognized_limits = [
        limit for limit in limits if isinstance(limit, Mapping) and str(limit.get("type") or "").strip()
    ]
    authoritative = [limit for limit in recognized_limits if _zai_coding_plan_limit_is_authoritative(limit)]
    windows = frozenset(
        period
        for limit in authoritative
        if (period := _zai_coding_plan_quota_period(limit.get("unit"), limit.get("number")))
        in _ZAI_CODING_PLAN_REQUIRED_WINDOWS
    )
    unsupported_only = bool(recognized_limits) and not authoritative
    return len(authoritative), windows, unsupported_only, True


def _zai_coding_plan_component_rows_from_payloads(
    payloads: Sequence[tuple[Any, ...]],
) -> list[dict[str, Any]]:
    components: list[dict[str, Any]] = []
    for payload in payloads:
        components.append(
            {
                "quota_period": payload[7],
                "quota_type": payload[8],
                "remaining_pct": payload[10],
                "quota_limit": payload[11],
                "quota_remaining": payload[13],
            }
        )
    return components


def _incomplete_zai_coding_plan_poll_result(
    *,
    quota: ZaiCodingPlanPollLeg,
    subscription: ZaiCodingPlanPollLeg,
    account_hash: Optional[str] = None,
    identity_count: int = 0,
    component_count: int = 0,
    windows_present: frozenset[str] = frozenset(),
    required_windows_complete: bool = False,
    unsupported_only: bool = False,
) -> ZaiCodingPlanPollResult:
    return ZaiCodingPlanPollResult(
        quota=quota,
        subscription=subscription,
        account_hash=account_hash,
        identity_count=identity_count,
        component_count=component_count,
        windows_present=windows_present,
        required_windows_complete=required_windows_complete,
        generation_complete=False,
        generation_id=None,
        unsupported_only=unsupported_only,
        recovery_bearing=False,
    )


def classify_zai_coding_plan_poll(
    usage_payload: Any,
    subscription_payload: Any,
    *,
    quota_leg: Optional[ZaiCodingPlanPollLeg] = None,
    subscription_leg: Optional[ZaiCodingPlanPollLeg] = None,
    environment: str = "",
) -> ZaiCodingPlanPollResult:
    """Classify one two-leg poll into a single generation verdict.

    ``generation_complete`` requires both legs ``ok``, exactly one customer
    identity, at least one authoritative component in each of 5h and 7d, and
    no unsupported-only limit set. ``generation_id`` is stable and non-empty
    only in that case.
    """
    quota = quota_leg or _classify_zai_coding_plan_supplied_leg("quota", usage_payload)
    subscription = subscription_leg or _classify_zai_coding_plan_supplied_leg(
        "subscription",
        subscription_payload,
    )
    usage_body = quota.payload if quota.outcome == "ok" else None
    subscription_body = subscription.payload if subscription.outcome == "ok" else None
    if quota.outcome == "ok":
        component_count, windows, unsupported_only, structurally_ok = (
            _zai_coding_plan_usage_component_scan(usage_body)
        )
    else:
        component_count, windows, unsupported_only, structurally_ok = (
            0,
            frozenset(),
            False,
            False,
        )
    required_windows_complete = _ZAI_CODING_PLAN_REQUIRED_WINDOWS.issubset(windows)
    identity_count = (
        _zai_coding_plan_identity_count(subscription_body)
        if subscription.outcome == "ok"
        else 0
    )
    if quota.outcome != "ok" or subscription.outcome != "ok":
        return _incomplete_zai_coding_plan_poll_result(
            quota=quota,
            subscription=subscription,
            identity_count=identity_count,
            component_count=component_count,
            windows_present=windows,
            required_windows_complete=required_windows_complete,
            unsupported_only=unsupported_only,
        )

    account_hash = _hash_zai_coding_plan_account_identity(
        subscription_payload=subscription_body,
    )
    if not structurally_ok or identity_count != 1 or account_hash is None or unsupported_only:
        return _incomplete_zai_coding_plan_poll_result(
            quota=quota,
            subscription=subscription,
            account_hash=account_hash if identity_count == 1 else None,
            identity_count=identity_count,
            component_count=0 if not structurally_ok or unsupported_only else component_count,
            windows_present=frozenset() if unsupported_only else windows,
            required_windows_complete=False if unsupported_only else required_windows_complete,
            unsupported_only=unsupported_only,
        )

    payloads = _build_zai_coding_plan_quota_rate_limit_payloads(
        SimpleNamespace(environment=environment or ""),
        observed_at=datetime.fromtimestamp(0, tz=timezone.utc),
        usage_payload=usage_body or {},
        subscription_payload=subscription_body,
    )
    windows = frozenset(
        payload[7]
        for payload in payloads
        if payload[7] in _ZAI_CODING_PLAN_REQUIRED_WINDOWS
    )
    component_count = len(payloads)
    required_windows_complete = _ZAI_CODING_PLAN_REQUIRED_WINDOWS.issubset(windows)
    if component_count <= 0 or not required_windows_complete:
        return _incomplete_zai_coding_plan_poll_result(
            quota=quota,
            subscription=subscription,
            account_hash=account_hash,
            identity_count=identity_count,
            component_count=component_count,
            windows_present=windows,
            required_windows_complete=required_windows_complete,
            unsupported_only=component_count <= 0,
        )
    aggregated = aggregate_zai_coding_plan_generation(
        _zai_coding_plan_component_rows_from_payloads(payloads)
    )
    recovery_bearing = bool(aggregated["healthy_clearance"])
    fingerprint = json.dumps(
        {
            "account_hash": account_hash,
            "environment": environment,
            "quota": usage_body,
            "subscription": subscription_body,
        },
        sort_keys=True,
        default=str,
    )
    generation_id = hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()
    return ZaiCodingPlanPollResult(
        quota=quota,
        subscription=subscription,
        account_hash=account_hash,
        identity_count=identity_count,
        component_count=component_count,
        windows_present=windows,
        required_windows_complete=True,
        generation_complete=True,
        generation_id=generation_id,
        unsupported_only=False,
        recovery_bearing=recovery_bearing,
    )


def _zai_coding_plan_quota_unit_label(quota_type: Any) -> str:
    raw = "" if quota_type is None else str(quota_type)
    return _ZAI_CODING_PLAN_QUOTA_UNIT_LABELS.get(raw, raw)


def _empty_zai_coding_plan_window() -> dict[str, Any]:
    return {
        "component_count": 0,
        "complete": False,
        "exhausted": False,
        "healthy": False,
        "remaining_known": False,
        "remaining_pct": None,
        "units": [],
        "mixed_units": False,
        "same_unit_totals": {},
    }


def aggregate_zai_coding_plan_generation(
    components: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Conservatively aggregate components inside one generation.

    Each required window uses the minimum known remaining percentage. Mixed
    units are never summed into one total. ``None`` remaining is unknown, not
    zero, and leaves the window incomplete.
    """
    buckets: dict[str, list[Mapping[str, Any]]] = {"5h": [], "7d": []}
    unknown_component_count = 0
    for component in components:
        period = component.get("quota_period")
        if period in buckets:
            buckets[str(period)].append(component)
        else:
            unknown_component_count += 1

    windows: dict[str, dict[str, Any]] = {}
    for period in ("5h", "7d"):
        windows[period] = _aggregate_zai_coding_plan_window(buckets[period])
    both_periods_complete = bool(windows["5h"]["complete"] and windows["7d"]["complete"])
    healthy_clearance = bool(
        both_periods_complete and windows["5h"]["healthy"] and windows["7d"]["healthy"]
    )
    return {
        "windows": windows,
        "both_periods_complete": both_periods_complete,
        "healthy_clearance": healthy_clearance,
        "unknown_component_count": unknown_component_count,
    }


def _aggregate_zai_coding_plan_window(
    components: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    window = _empty_zai_coding_plan_window()
    window["component_count"] = len(components)
    if not components:
        return window
    units: set[str] = set()
    same_unit_totals: dict[str, dict[str, float]] = {}
    known_remaining: list[float] = []
    remaining_known = True
    for component in components:
        explicit_unit = component.get("quota_unit")
        unit = (
            str(explicit_unit)
            if explicit_unit not in (None, "")
            else _zai_coding_plan_quota_unit_label(component.get("quota_type"))
        )
        units.add(unit)
        raw_remaining_pct = component.get("remaining_pct")
        if raw_remaining_pct is None:
            remaining_known = False
        else:
            try:
                remaining_pct = float(raw_remaining_pct)
            except (TypeError, ValueError):
                remaining_known = False
            else:
                if math.isfinite(remaining_pct):
                    known_remaining.append(remaining_pct)
                else:
                    remaining_known = False
        _accumulate_zai_coding_plan_same_unit(same_unit_totals, unit, component)
    window["units"] = sorted(units)
    window["mixed_units"] = len(units) > 1
    window["same_unit_totals"] = {
        unit: same_unit_totals[unit] for unit in sorted(same_unit_totals)
    }
    window["remaining_known"] = remaining_known and bool(known_remaining)
    if known_remaining:
        window["remaining_pct"] = min(known_remaining)
    complete = bool(components) and remaining_known and len(known_remaining) == len(components)
    window["complete"] = complete
    if complete:
        window["exhausted"] = any(value <= 0.0 for value in known_remaining)
        window["healthy"] = not window["exhausted"]
    return window


def _accumulate_zai_coding_plan_same_unit(
    totals: dict[str, dict[str, float]],
    unit: str,
    component: Mapping[str, Any],
) -> None:
    bucket = totals.setdefault(unit, {"quota_limit": 0.0, "quota_remaining": 0.0})
    for field_name in ("quota_limit", "quota_remaining"):
        raw_value = component.get(field_name)
        if raw_value is None:
            continue
        try:
            numeric = float(raw_value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(numeric):
            bucket[field_name] += numeric


def _zai_coding_plan_row_evidence(row: Mapping[str, Any]) -> Mapping[str, Any]:
    evidence = row.get("evidence")
    if isinstance(evidence, Mapping):
        return evidence
    if isinstance(evidence, str):
        try:
            parsed = json.loads(evidence)
        except json.JSONDecodeError:
            return {}
        if isinstance(parsed, Mapping):
            return parsed
    return {}


def _zai_coding_plan_row_observed_at(row: Mapping[str, Any]) -> Optional[datetime]:
    observed_at = row.get("observed_at")
    if isinstance(observed_at, datetime):
        if observed_at.tzinfo is None:
            return observed_at.replace(tzinfo=timezone.utc)
        return observed_at
    if isinstance(observed_at, str) and observed_at.strip():
        normalized = observed_at.strip().replace("Z", "+00:00")
        try:
            parsed = datetime.fromisoformat(normalized)
        except ValueError:
            return None
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed
    return None


def select_newest_complete_zai_generation(
    rows: Sequence[Mapping[str, Any]],
    *,
    expected_environment: str,
    account_hash: str,
) -> Optional[dict[str, Any]]:
    """Pick the newest semantically complete generation for one account.

    Legacy rows without ``generation_id`` / ``generation_complete`` cannot
    clear cooldown. A generation is selectable only when every component row
    of that id is complete for the expected environment and account.
    """
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    observed: dict[str, datetime] = {}
    rejected: set[str] = set()
    for row in rows:
        evidence = _zai_coding_plan_row_evidence(row)
        generation_id = evidence.get("generation_id")
        if not isinstance(generation_id, str) or not generation_id:
            continue
        if evidence.get("generation_complete") is not True:
            rejected.add(generation_id)
            continue
        if evidence.get("environment") != expected_environment:
            continue
        if row.get("account_hash") != account_hash:
            continue
        row_observed_at = _zai_coding_plan_row_observed_at(row)
        if row_observed_at is None:
            rejected.add(generation_id)
            continue
        grouped.setdefault(generation_id, []).append(row)
        previous = observed.get(generation_id)
        if previous is None or row_observed_at > previous:
            observed[generation_id] = row_observed_at
    candidates = [
        generation_id
        for generation_id in grouped
        if generation_id not in rejected and grouped[generation_id]
    ]
    if not candidates:
        return None
    selected = max(candidates, key=lambda generation_id: (observed[generation_id], generation_id))
    selected_rows = list(grouped[selected])
    aggregated = aggregate_zai_coding_plan_generation(selected_rows)
    return {
        "generation_id": selected,
        "observed_at": observed[selected],
        "account_hash": account_hash,
        "environment": expected_environment,
        "rows": selected_rows,
        "recovery_bearing": bool(aggregated["healthy_clearance"]),
    }


def zai_coding_plan_generation_select_sql() -> str:
    """SQL that returns every component row of the newest complete generation.

    Hot rows stay bounded by ``public.aawm_archive_rate_limit_observations_daily``
    from ``scripts/apply_rate_limit_observation_retention_2026_09_02.sql``.
    That retention path is supported by
    ``rate_limit_observations_retention_observed_at_id_idx`` on
    ``(observed_at, id)``. Generation lookup can also use
    ``rate_limit_observations_zai_generation_idx`` on
    ``(provider, source, account_hash, (evidence->>'generation_id'), observed_at DESC)``.
    """
    return """
-- Database: aawm_tristore
-- Hot rows of public.rate_limit_observations are bounded by the daily archive
-- public.aawm_archive_rate_limit_observations_daily
-- (scripts/apply_rate_limit_observation_retention_2026_09_02.sql).
-- Retention index: rate_limit_observations_retention_observed_at_id_idx
-- on (observed_at, id).
-- Optional generation index: rate_limit_observations_zai_generation_idx
-- on (provider, source, account_hash, (evidence->>'generation_id'), observed_at DESC).
WITH newest_complete_generation AS (
    SELECT evidence->>'generation_id' AS generation_id
    FROM public.rate_limit_observations
    WHERE provider = %s
      AND client = %s
      AND source = %s
      AND account_hash = %s
      AND evidence->>'environment' = %s
      AND evidence->>'generation_complete' = 'true'
      AND evidence->>'generation_id' IS NOT NULL
    GROUP BY evidence->>'generation_id'
    ORDER BY max(observed_at) DESC, evidence->>'generation_id' DESC
    LIMIT 1
)
SELECT observations.*
FROM public.rate_limit_observations AS observations
JOIN newest_complete_generation
  ON observations.evidence->>'generation_id' = newest_complete_generation.generation_id
WHERE observations.provider = %s
  AND observations.client = %s
  AND observations.source = %s
  AND observations.account_hash = %s
  AND observations.evidence->>'environment' = %s
  AND observations.evidence->>'generation_complete' = 'true'
ORDER BY observations.observed_at DESC, observations.quota_key ASC
""".strip()


def _default_zai_coding_plan_status_fetch(
    url: str,
    api_key: str,
    timeout_seconds: float,
    cancel_event: threading.Event,
) -> dict[str, Any]:
    """Fetch one leg, abandoning the body when the shared deadline fires."""
    if cancel_event.is_set() or timeout_seconds <= 0:
        raise ZaiCodingPlanQuotaPollError(
            "Z.AI Coding Plan quota poll exceeded the shared deadline.",
            telemetry_class="timeout",
        )
    request = urllib_request.Request(
        url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
        },
        method="GET",
    )
    try:
        with urllib_request.urlopen(request, timeout=timeout_seconds) as response:
            if cancel_event.is_set():
                raise ZaiCodingPlanQuotaPollError(
                    "Z.AI Coding Plan quota poll exceeded the shared deadline.",
                    telemetry_class="timeout",
                )
            status_code = int(getattr(response, "status", None) or response.getcode())
            body = response.read().decode("utf-8")
    except ZaiCodingPlanQuotaPollError:
        raise
    except urllib_error.HTTPError as exc:
        raise ZaiCodingPlanQuotaPollError(
            "Z.AI Coding Plan quota poll HTTP error.",
            telemetry_class="auth" if exc.code in {401, 403} else "http_error",
        ) from exc
    except (TimeoutError, socket.timeout) as exc:
        raise ZaiCodingPlanQuotaPollError(
            "Z.AI Coding Plan quota poll timed out.",
            telemetry_class="timeout",
        ) from exc
    except (urllib_error.URLError, OSError) as exc:
        if cancel_event.is_set():
            raise ZaiCodingPlanQuotaPollError(
                "Z.AI Coding Plan quota poll exceeded the shared deadline.",
                telemetry_class="timeout",
            ) from exc
        message = str(exc).lower()
        if "timed out" in message or "timeout" in message:
            raise ZaiCodingPlanQuotaPollError(
                "Z.AI Coding Plan quota poll timed out.",
                telemetry_class="timeout",
            ) from exc
        raise ZaiCodingPlanQuotaPollError(
            "Z.AI Coding Plan quota poll failed while contacting the API.",
            telemetry_class="transport",
        ) from exc
    if cancel_event.is_set():
        raise ZaiCodingPlanQuotaPollError(
            "Z.AI Coding Plan quota poll exceeded the shared deadline.",
            telemetry_class="timeout",
        )
    if status_code < 200 or status_code >= 300:
        raise ZaiCodingPlanQuotaPollError(
            "Z.AI Coding Plan quota poll returned a non-success status.",
            telemetry_class="http_error",
        )
    try:
        payload = json.loads(body) if body else {}
    except json.JSONDecodeError as exc:
        raise ZaiCodingPlanQuotaPollError(
            "Z.AI Coding Plan quota poll returned malformed JSON.",
            telemetry_class="malformed_json",
        ) from exc
    if not isinstance(payload, dict):
        raise ZaiCodingPlanQuotaPollError(
            "Z.AI Coding Plan quota poll returned a non-object payload.",
            telemetry_class="non_object",
        )
    return {"status_code": status_code, "payload": payload}


def _zai_coding_plan_leg_from_fetch_error(
    name: str,
    exc: BaseException,
) -> ZaiCodingPlanPollLeg:
    if isinstance(exc, ZaiCodingPlanQuotaPollError):
        telemetry = exc.telemetry_class
    else:
        telemetry = "transport"
    outcome_by_telemetry = {
        "auth": "auth",
        "http_error": "http_error",
        "timeout": "timeout",
        "transport": "transport",
        "malformed_json": "malformed_json",
        "malformed_telemetry": "malformed_json",
        "non_object": "non_object",
    }
    outcome = outcome_by_telemetry.get(telemetry, "transport")
    http_status = getattr(exc, "status_code", None)
    if not isinstance(http_status, int):
        cause = getattr(exc, "__cause__", None)
        cause_code = getattr(cause, "code", None)
        http_status = cause_code if isinstance(cause_code, int) else None
    return _zai_coding_plan_leg(
        name,
        http_status=http_status,
        outcome=outcome,
        error_class=exc.__class__.__name__,
    )


def _zai_coding_plan_leg_from_fetch_value(
    name: str,
    value: Any,
) -> ZaiCodingPlanPollLeg:
    if not isinstance(value, Mapping):
        return _zai_coding_plan_leg(name, outcome="non_object", error_class="non_object")
    payload = value.get("payload", value)
    status_code = value.get("status_code")
    http_status = status_code if isinstance(status_code, int) else None
    if not isinstance(payload, Mapping):
        return _zai_coding_plan_leg(
            name,
            http_status=http_status,
            outcome="non_object",
            error_class="non_object",
        )
    if isinstance(http_status, int) and not 200 <= http_status < 300:
        outcome = "auth" if http_status in {401, 403} else "http_error"
        return _zai_coding_plan_leg(
            name,
            http_status=http_status,
            outcome=outcome,
            payload=None,
            error_class="HTTPError",
        )
    if payload.get("success") is False:
        return _zai_coding_plan_leg(
            name,
            http_status=http_status or _zai_coding_plan_optional_http_status(payload.get("code")),
            outcome="success_false",
            payload=payload,
            error_class="success_false",
        )
    return _zai_coding_plan_leg(name, http_status=http_status or 200, outcome="ok", payload=payload)


def run_zai_coding_plan_status_fetch(
    urls: Mapping[str, str],
    *,
    api_key: str,
    deadline_seconds: float,
    fetch: Optional[Callable[..., Any]] = None,
) -> tuple[ZaiCodingPlanPollLeg, ZaiCodingPlanPollLeg]:
    """Fetch quota and subscription under one shared deadline.

    Each in-flight call receives the remaining deadline, not a fresh full
    timeout. A result that finishes after the deadline is classified
    ``timeout`` and its payload is dropped.
    """
    fetch_impl = fetch or _default_zai_coding_plan_status_fetch
    deadline = max(0.0, float(deadline_seconds))
    started = time.monotonic()
    deadline_at = started + deadline
    cancel_event = threading.Event()
    leg_names = ("quota", "subscription")
    futures: dict[Future[Any], str] = {}
    finished_on_time: set[Future[Any]] = set()
    executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="zai-coding-plan-poll")
    try:
        for name in leg_names:
            remaining = max(0.0, deadline_at - time.monotonic())
            futures[
                executor.submit(
                    fetch_impl,
                    urls[name],
                    api_key,
                    remaining,
                    cancel_event,
                )
            ] = name
        done, not_done = futures_wait(set(futures), timeout=max(0.0, deadline_at - time.monotonic()))
        # Snapshot before cancel. A future that finishes only while shutdown
        # runs is late and its payload must not be accepted.
        finished_on_time = {future for future in done if future.done()}
    finally:
        cancel_event.set()
        executor.shutdown(wait=False, cancel_futures=True)

    legs: dict[str, ZaiCodingPlanPollLeg] = {}
    for future, name in futures.items():
        if future not in finished_on_time:
            legs[name] = _zai_coding_plan_leg(
                name,
                outcome="timeout",
                error_class="TimeoutError",
            )
            continue
        try:
            value = future.result(timeout=0)
        except Exception as exc:
            legs[name] = _zai_coding_plan_leg_from_fetch_error(name, exc)
            continue
        legs[name] = _zai_coding_plan_leg_from_fetch_value(name, value)
    return legs["quota"], legs["subscription"]


def _build_zai_coding_plan_quota_rate_limit_payloads(  # noqa: PLR0915
    config: ProviderStatusLoopConfig,
    *,
    observed_at: datetime,
    usage_payload: Mapping[str, Any],
    subscription_payload: Optional[Mapping[str, Any]] = None,
    api_key: Optional[str] = None,
    generation_id: Optional[str] = None,
    generation_complete: Optional[bool] = None,
    recovery_bearing: Optional[bool] = None,
    poll_quota_outcome: Optional[str] = None,
    poll_subscription_outcome: Optional[str] = None,
    **_kwargs: Any,
) -> list[tuple[Any, ...]]:
    if not isinstance(usage_payload, Mapping):
        return []
    if usage_payload.get("success") is False:
        return []
    data = usage_payload.get("data")
    if not isinstance(data, Mapping):
        return []
    limits = data.get("limits")
    if not isinstance(limits, list):
        return []

    account_hash = _hash_zai_coding_plan_account_identity(
        subscription_payload=subscription_payload,
        api_key=api_key,
    )
    if not account_hash:
        return []

    payloads: list[tuple[Any, ...]] = []
    for limit in limits:
        if not isinstance(limit, Mapping):
            continue
        limit_type = str(limit.get("type") or "").strip().upper()
        period = _zai_coding_plan_quota_period(limit.get("unit"), limit.get("number"))
        if not period:
            continue
        percentage = _zai_coding_plan_optional_float(limit.get("percentage"))
        usage = _zai_coding_plan_optional_float(limit.get("usage"))
        remaining = _zai_coding_plan_optional_float(limit.get("remaining"))
        current_value = _zai_coding_plan_optional_float(limit.get("currentValue"))
        expected_reset_at = _zai_coding_plan_reset_at(limit.get("nextResetTime"))
        quota_type: Optional[str] = None
        quota_limit: Optional[float] = None
        quota_used: Optional[float] = None
        quota_remaining: Optional[float] = None
        remaining_pct: Optional[float] = None
        if limit_type == "CREDIT_LIMIT":
            remaining_pct = _zai_coding_plan_credit_remaining_pct(
                percentage=percentage,
                usage=usage,
                remaining=remaining,
            )
            if remaining_pct is None:
                continue
            quota_type = "credits"
            quota_limit = usage
            quota_remaining = remaining
            quota_used = max(0.0, usage - remaining)
        elif limit_type == "TOKENS_LIMIT":
            remaining_pct = _zai_coding_plan_remaining_pct(
                percentage=percentage,
                usage=None,
                remaining=None,
            )
            if remaining_pct is None:
                continue
            quota_type = "percent"
        elif limit_type == "TIME_LIMIT":
            if usage is None or remaining is None or usage < 0 or remaining < 0:
                continue
            remaining_pct = _zai_coding_plan_remaining_pct(
                percentage=percentage,
                usage=usage,
                remaining=remaining,
            )
            if remaining_pct is None:
                continue
            quota_type = "count"
            quota_limit = usage
            quota_remaining = remaining
            quota_used = current_value if current_value is not None else usage - remaining
            if quota_used is not None and quota_used < 0:
                continue
        else:
            continue
        if remaining_pct is None:
            continue
        # Preserve provider precision for control decisions; presentation layers
        # may round the persisted value independently.
        remaining_pct = float(remaining_pct)
        raw_provider_fields = {
            "limit_type": limit_type,
            "quota_period": period,
            "quota_type": quota_type,
            "level": data.get("level"),
        }
        evidence = {
            "signals": ["zai_coding_plan_quota_limit"],
            "limit_type": limit_type,
            "quota_period": period,
            "window": period,
            "account_hash": account_hash,
            "customerId_sha256": account_hash,
            "account_identity_source": "customerId_sha256",
            "telemetry_status": "valid",
            "fresh": True,
            "complete": True,
            "health_status": "healthy",
            "environment": config.environment,
        }
        if generation_id:
            evidence["generation_id"] = generation_id
            evidence["generation_complete"] = bool(generation_complete)
            evidence["recovery_bearing"] = bool(recovery_bearing)
            if poll_quota_outcome is not None:
                evidence["poll_quota_outcome"] = poll_quota_outcome
            if poll_subscription_outcome is not None:
                evidence["poll_subscription_outcome"] = poll_subscription_outcome
        payloads.append(
            (
                observed_at,
                ZAI_CODING_PLAN_CLIENT,
                None,
                account_hash,
                ZAI_CODING_PLAN_PROVIDER,
                ZAI_CODING_PLAN_MODEL,
                _zai_coding_plan_quota_key(period, quota_type),
                period,
                quota_type,
                expected_reset_at,
                float(remaining_pct),
                quota_limit,
                quota_used,
                quota_remaining,
                None,
                None,
                json.dumps(raw_provider_fields, sort_keys=True),
                json.dumps(evidence, sort_keys=True),
                ZAI_CODING_PLAN_SOURCE,
                None,
                None,
                f"zai-coding-plan-quota-poll-{observed_at.strftime('%Y%m%d%H%M%S')}",
            )
        )
    return payloads


def _set_zai_coding_plan_quota_database_timeouts(
    cur: Any,
    *,
    lock_timeout_ms: int,
    statement_timeout_ms: int,
) -> None:
    cur.execute(
        "SELECT set_config('application_name', %s, false)",
        (f"{probes._provider_status_db_application_name()}-zai-coding-plan-quota",),
    )
    cur.execute("SELECT set_config('lock_timeout', %s, true)", (f"{lock_timeout_ms}ms",))
    cur.execute(
        "SELECT set_config('statement_timeout', %s, true)",
        (f"{statement_timeout_ms}ms",),
    )


def _persist_zai_coding_plan_quota_observations(
    config: ProviderStatusLoopConfig,
    payloads: Sequence[tuple[Any, ...]],
) -> int:
    if not payloads:
        return 0
    dsn = _resolve_dsn(config)
    inserted_count = 0
    try:
        with probes.psycopg.connect(dsn) as conn:
            try:
                with conn.cursor() as cur:
                    _set_zai_coding_plan_quota_database_timeouts(
                        cur,
                        lock_timeout_ms=config.db_lock_timeout_ms,
                        statement_timeout_ms=config.db_statement_timeout_ms,
                    )
                    for payload in payloads:
                        cur.execute(GROK_BILLING_RATE_LIMIT_INSERT_SQL, payload)
                        inserted_count += max(0, cur.rowcount)
            except (
                probes.psycopg.errors.LockNotAvailable,
                probes.psycopg.errors.QueryCanceled,
            ) as exc:
                conn.rollback()
                raise probes.ProviderStatusDatabaseWriteSkipped(
                    error_class=exc.__class__.__name__,
                    message=str(exc),
                ) from exc
    except probes.ProviderStatusDatabaseWriteSkipped:
        raise
    return inserted_count


def persist_zai_coding_plan_generation(
    config: ProviderStatusLoopConfig,
    result: ZaiCodingPlanPollResult,
    payloads: Sequence[tuple[Any, ...]],
) -> int:
    """Persist a generation only when it is semantically complete.

    Incomplete, malformed, timed-out, or identity-ambiguous polls return 0
    and do not open a database connection. A complete exhausted generation
    may persist, but only a healthy clearance is recovery-bearing.
    """
    if not result.generation_complete or not payloads:
        return 0
    return _persist_zai_coding_plan_quota_observations(config, payloads)


def zai_coding_plan_poll_can_clear_cooldown(result: ZaiCodingPlanPollResult) -> bool:
    """Return whether this poll may clear a Z.AI Coding Plan account cooldown.

    Incomplete or unavailable telemetry is never healthy. A complete exhausted
    generation may be stored, but it does not clear cooldown.
    """
    return bool(
        result.generation_complete
        and result.recovery_bearing
        and result.required_windows_complete
        and result.identity_count == 1
        and isinstance(result.generation_id, str)
        and result.generation_id.strip()
        and result.quota.outcome == "ok"
        and result.subscription.outcome == "ok"
        and not result.unsupported_only
    )


def _fetch_zai_coding_plan_json(
    url: str,
    *,
    api_key: str,
    timeout_seconds: float,
) -> Dict[str, Any]:
    request = urllib_request.Request(
        url,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
        },
        method="GET",
    )
    try:
        with urllib_request.urlopen(request, timeout=timeout_seconds) as response:
            status_code = int(getattr(response, "status", None) or response.getcode())
            body = response.read().decode("utf-8")
    except urllib_error.HTTPError as exc:
        raise ZaiCodingPlanQuotaPollError(
            "Z.AI Coding Plan quota poll HTTP error.",
            telemetry_class="auth" if exc.code in {401, 403} else "http_error",
        ) from exc
    except (urllib_error.URLError, TimeoutError, OSError) as exc:
        raise ZaiCodingPlanQuotaPollError(
            "Z.AI Coding Plan quota poll failed while contacting the API.",
            telemetry_class="transport",
        ) from exc
    if status_code < 200 or status_code >= 300:
        raise ZaiCodingPlanQuotaPollError(
            "Z.AI Coding Plan quota poll returned a non-success status.",
            telemetry_class="http_error",
        )
    try:
        payload = json.loads(body) if body else {}
    except json.JSONDecodeError as exc:
        raise ZaiCodingPlanQuotaPollError(
            "Z.AI Coding Plan quota poll returned malformed JSON.",
            telemetry_class="malformed_telemetry",
        ) from exc
    if not isinstance(payload, dict):
        raise ZaiCodingPlanQuotaPollError(
            "Z.AI Coding Plan quota poll returned a non-object payload.",
            telemetry_class="malformed_telemetry",
        )
    return {"status_code": status_code, "payload": payload}


def _run_zai_coding_plan_quota_poll_task(
    config: ProviderStatusLoopConfig,
    state: SidecarTaskState,
    *,
    now_monotonic: float,
) -> Optional[Dict[str, Any]]:
    if not config.zai_coding_plan_quota_poll_enabled:
        return None
    last_attempt = state.zai_coding_plan_quota_last_attempt_monotonic
    if last_attempt is not None and now_monotonic - last_attempt < config.zai_coding_plan_quota_poll_interval_seconds:
        return None

    state.zai_coding_plan_quota_last_attempt_monotonic = now_monotonic
    observed_at = datetime.now(timezone.utc)
    summary: Dict[str, Any] = {
        "attempted": True,
        "persisted": False,
        "skipped": False,
        "quota_url": config.zai_coding_plan_quota_url,
        "subscription_url": config.zai_coding_plan_subscription_url,
        "observation_count": 0,
        "inserted_count": 0,
        "status_code": None,
        "telemetry_class": None,
        "error_class": None,
        "error_message": None,
        "quota_outcome": None,
        "subscription_outcome": None,
        "identity_count": 0,
        "component_count": 0,
        "required_windows_complete": False,
        "generation_complete": False,
        "generation_id": None,
        "recovery_bearing": False,
        "unsupported_only": False,
    }
    try:
        api_key = _resolve_zai_coding_plan_quota_api_key()
        quota_leg, subscription_leg = run_zai_coding_plan_status_fetch(
            {
                "quota": config.zai_coding_plan_quota_url,
                "subscription": config.zai_coding_plan_subscription_url,
            },
            api_key=api_key,
            deadline_seconds=config.zai_coding_plan_quota_poll_http_timeout_seconds,
        )
        summary["quota_outcome"] = quota_leg.outcome
        summary["subscription_outcome"] = subscription_leg.outcome
        summary["status_code"] = quota_leg.http_status
        result = classify_zai_coding_plan_poll(
            quota_leg.payload,
            subscription_leg.payload,
            quota_leg=quota_leg,
            subscription_leg=subscription_leg,
            environment=config.environment,
        )
        summary["identity_count"] = result.identity_count
        summary["component_count"] = result.component_count
        summary["required_windows_complete"] = result.required_windows_complete
        summary["generation_complete"] = result.generation_complete
        summary["generation_id"] = result.generation_id
        summary["recovery_bearing"] = result.recovery_bearing
        summary["unsupported_only"] = result.unsupported_only
        payloads: list[tuple[Any, ...]] = []
        if result.generation_complete and isinstance(quota_leg.payload, Mapping):
            payloads = _build_zai_coding_plan_quota_rate_limit_payloads(
                config,
                observed_at=observed_at,
                usage_payload=quota_leg.payload,
                subscription_payload=subscription_leg.payload,
                api_key=api_key,
                generation_id=result.generation_id,
                generation_complete=result.generation_complete,
                recovery_bearing=result.recovery_bearing,
                poll_quota_outcome=quota_leg.outcome,
                poll_subscription_outcome=subscription_leg.outcome,
            )
        summary["observation_count"] = len(payloads)
        if config.apply and result.generation_complete and payloads:
            summary["inserted_count"] = persist_zai_coding_plan_generation(
                config,
                result,
                payloads,
            )
            summary["persisted"] = True
        elif quota_leg.outcome != "ok" or subscription_leg.outcome != "ok":
            failed_leg = quota_leg if quota_leg.outcome != "ok" else subscription_leg
            summary["error_class"] = failed_leg.error_class
            summary["telemetry_class"] = failed_leg.outcome
    except Exception as exc:
        summary["error_class"] = exc.__class__.__name__
        summary["error_message"] = _redacted_failure_message(str(exc))
        if isinstance(exc, ZaiCodingPlanQuotaPollError):
            summary["telemetry_class"] = exc.telemetry_class
        else:
            summary["telemetry_class"] = "malformed_telemetry"

    return {
        "event": "zai_coding_plan_quota_poll",
        "observed_at": observed_at.isoformat().replace("+00:00", "Z"),
        "environment": config.environment,
        **summary,
    }


def _cursor_agent_usage_http_telemetry_class(status_code: int) -> str:
    if status_code in {401, 403}:
        return "auth"
    if status_code == 404:
        return "not_found"
    if status_code == 429:
        return "rate_limit"
    if status_code >= 500:
        return "upstream"
    return "http_error"


def _cursor_agent_usage_poll_error(
    *,
    status_code: Optional[int],
    telemetry_class: str,
    attempt_count: int,
    retry_count: int,
    message: Optional[str] = None,
) -> CursorAgentUsagePollError:
    if message is None:
        message = "Cursor Agent usage poll failed"
        if status_code is not None:
            message += f" with HTTP {status_code}"
        message += "."
    return CursorAgentUsagePollError(
        message,
        status_code=status_code,
        telemetry_class=telemetry_class,
        attempt_count=attempt_count,
        retry_count=retry_count,
    )


def _cursor_agent_usage_url(config: ProviderStatusLoopConfig) -> str:
    return current_period_usage_url(config.cursor_agent_usage_dashboard_url)


def _load_cursor_agent_usage_access_token(auth_file: str) -> Optional[str]:
    """Read the Cursor auth file in place without copying or refreshing it.

    Only ``accessToken`` (canonical) and ``access_token`` (compatibility)
    count as bearer tokens; ``apiKey`` and ``refreshToken`` are never used
    here and no request-time exchange is performed.
    """
    payload = cursor_agent_auth_refresh._read_auth_data(Path(auth_file).expanduser())
    for key in ("accessToken", "access_token"):
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _fetch_cursor_agent_usage_payload(
    config: ProviderStatusLoopConfig,
) -> Dict[str, Any]:
    attempt_count = 1
    retry_count = 0
    access_token: Optional[str] = None
    try:
        access_token = _load_cursor_agent_usage_access_token(config.cursor_agent_auth_file)
    except Exception:
        access_token = None
    if access_token is None:
        try:
            access_token = resolve_access_token(allow_exchange=False)
        except Exception as exc:
            raise _cursor_agent_usage_poll_error(
                status_code=None,
                telemetry_class="auth",
                attempt_count=attempt_count,
                retry_count=retry_count,
                message="Cursor Agent usage poll has no usable access token.",
            ) from exc

    usage_url = _cursor_agent_usage_url(config)
    headers = build_dashboard_headers(access_token)
    request = urllib_request.Request(
        usage_url,
        data=b"{}",
        headers=headers,
        method="POST",
    )
    response_body: Optional[str] = None
    try:
        with urllib_request.urlopen(
            request,
            timeout=config.cursor_agent_usage_poll_http_timeout_seconds,
        ) as response:
            status_code = int(getattr(response, "status", None) or response.getcode())
            if 200 <= status_code < 300:
                response_body = response.read().decode("utf-8")
    except urllib_error.HTTPError as exc:
        status_code = exc.code
    except (urllib_error.URLError, TimeoutError, OSError) as exc:
        raise _cursor_agent_usage_poll_error(
            status_code=None,
            telemetry_class="transport",
            attempt_count=attempt_count,
            retry_count=retry_count,
            message="Cursor Agent usage poll failed while contacting the dashboard.",
        ) from exc

    if status_code < 200 or status_code >= 300:
        raise _cursor_agent_usage_poll_error(
            status_code=status_code,
            telemetry_class=_cursor_agent_usage_http_telemetry_class(status_code),
            attempt_count=attempt_count,
            retry_count=retry_count,
        )

    try:
        payload = json.loads(response_body or "")
    except json.JSONDecodeError as exc:
        raise _cursor_agent_usage_poll_error(
            status_code=status_code,
            telemetry_class="malformed_telemetry",
            attempt_count=attempt_count,
            retry_count=retry_count,
            message="Cursor Dashboard usage endpoint returned invalid JSON.",
        ) from exc
    if not isinstance(payload, dict):
        raise _cursor_agent_usage_poll_error(
            status_code=status_code,
            telemetry_class="malformed_telemetry",
            attempt_count=attempt_count,
            retry_count=retry_count,
            message="Cursor Dashboard usage endpoint returned a non-object payload.",
        )
    # Only a successful HTTP 200 authenticates this exact access token; derive
    # a stable non-secret fallback identity from its JWT iss+sub claims.
    auth_identity_hash, auth_identity_fields = hash_cursor_agent_auth_jwt_identity(access_token)
    return {
        "status_code": status_code,
        "payload": payload,
        "attempt_count": attempt_count,
        "retry_count": retry_count,
        "usage_url": usage_url,
        "auth_identity_hash": auth_identity_hash,
        "auth_identity_fields": auth_identity_fields,
    }


def _build_cursor_agent_usage_rate_limit_payloads(
    config: ProviderStatusLoopConfig,
    *,
    observed_at: datetime,
    response_body: Mapping[str, Any],
    fetched: Optional[Mapping[str, Any]] = None,
) -> tuple[list[tuple[Any, ...]], Dict[str, Any]]:
    _ = config
    snapshot = parse_current_period_usage(response_body)
    grok_bot = snapshot.get("grok_bot") or grok_bot_reevaluation_checkpoint()
    account_hash = snapshot.get("account_hash")
    account_identity_fields = list(snapshot.get("account_identity_fields") or [])
    account_identity_source = "provider_payload" if account_hash else None
    if not account_hash and isinstance(fetched, Mapping):
        fallback_hash = fetched.get("auth_identity_hash")
        if isinstance(fallback_hash, str) and fallback_hash:
            account_hash = fallback_hash
            account_identity_fields = list(fetched.get("auth_identity_fields") or [])
            account_identity_source = "auth_jwt"
    parser_summary: Dict[str, Any] = {
        "source_version": CURSOR_AGENT_USAGE_PARSER_VERSION,
        "window_state": snapshot["state"],
        "account_identity_hashed": account_hash is not None,
        "account_identity_fields": account_identity_fields,
        "account_identity_source": account_identity_source,
        "quota_key": CURSOR_AGENT_MONTHLY_QUOTA_KEY,
        "quota_period": CURSOR_AGENT_USAGE_QUOTA_PERIOD,
        "weekly_grok_bot": grok_bot.get("status"),
        "weekly_grok_bot_quota_key": grok_bot.get("quota_key"),
        "weekly_grok_bot_reevaluation_ready": bool(grok_bot.get("reevaluation_ready")),
        "valid_window_count": 0,
    }
    if not account_hash:
        parser_summary["telemetry_status"] = "missing_account_identity"
        return [], parser_summary
    if snapshot["state"] not in {"valid_zero", "valid_nonzero"}:
        parser_summary["telemetry_status"] = snapshot["state"]
        return [], parser_summary

    parser_summary["telemetry_status"] = "valid"
    parser_summary["valid_window_count"] = 1
    evidence = dict(snapshot.get("evidence") or {})
    if account_identity_source == "auth_jwt":
        evidence["account_identity_fields"] = account_identity_fields
    payload = (
        observed_at,
        CURSOR_AGENT_USAGE_CLIENT,
        None,
        account_hash,
        "cursor_agent",
        CURSOR_AGENT_USAGE_MODEL,
        CURSOR_AGENT_MONTHLY_QUOTA_KEY,
        CURSOR_AGENT_USAGE_QUOTA_PERIOD,
        CURSOR_AGENT_USAGE_QUOTA_TYPE,
        snapshot.get("billing_period_end_at"),
        snapshot.get("remaining_pct"),
        snapshot.get("quota_limit"),
        snapshot.get("quota_used"),
        snapshot.get("quota_remaining"),
        snapshot.get("billing_period_start_at"),
        snapshot.get("billing_period_end_at"),
        json.dumps(snapshot.get("raw_provider_fields") or {}, sort_keys=True),
        json.dumps(evidence, sort_keys=True),
        CURSOR_AGENT_USAGE_SOURCE,
        None,
        None,
        f"cursor-agent-usage-poll-{observed_at.strftime('%Y%m%d%H%M%S')}",
    )
    return [payload], parser_summary


def _set_cursor_agent_usage_database_timeouts(
    cur: Any,
    *,
    lock_timeout_ms: int,
    statement_timeout_ms: int,
) -> None:
    cur.execute(
        "SELECT set_config('application_name', %s, false)",
        (f"{probes._provider_status_db_application_name()}-cursor-agent-usage",),
    )
    cur.execute("SELECT set_config('lock_timeout', %s, true)", (f"{lock_timeout_ms}ms",))
    cur.execute(
        "SELECT set_config('statement_timeout', %s, true)",
        (f"{statement_timeout_ms}ms",),
    )


def _persist_cursor_agent_usage_observations(
    config: ProviderStatusLoopConfig,
    payloads: Sequence[tuple[Any, ...]],
) -> int:
    if not payloads:
        return 0
    dsn = _resolve_dsn(config)
    inserted_count = 0
    try:
        with probes.psycopg.connect(dsn) as conn:
            try:
                with conn.cursor() as cur:
                    _set_cursor_agent_usage_database_timeouts(
                        cur,
                        lock_timeout_ms=config.db_lock_timeout_ms,
                        statement_timeout_ms=config.db_statement_timeout_ms,
                    )
                    for payload in payloads:
                        cur.execute(GROK_BILLING_RATE_LIMIT_INSERT_SQL, payload)
                        inserted_count += max(0, cur.rowcount)
            except (
                probes.psycopg.errors.LockNotAvailable,
                probes.psycopg.errors.QueryCanceled,
            ) as exc:
                conn.rollback()
                raise probes.ProviderStatusDatabaseWriteSkipped(
                    error_class=exc.__class__.__name__,
                    message=str(exc),
                ) from exc
    except probes.ProviderStatusDatabaseWriteSkipped:
        raise
    return inserted_count


def _set_chatgpt_conversation_init_database_timeouts(
    cur: Any,
    *,
    lock_timeout_ms: int,
    statement_timeout_ms: int,
) -> None:
    cur.execute(
        "SELECT set_config('application_name', %s, false)",
        (f"{probes._provider_status_db_application_name()}-chatgpt-conversation-init",),
    )
    cur.execute("SELECT set_config('lock_timeout', %s, true)", (f"{lock_timeout_ms}ms",))
    cur.execute(
        "SELECT set_config('statement_timeout', %s, true)",
        (f"{statement_timeout_ms}ms",),
    )


def _persist_chatgpt_conversation_init_observations(
    config: ProviderStatusLoopConfig,
    payloads: Sequence[tuple[Any, ...]],
) -> int:
    if not payloads:
        return 0
    dsn = _resolve_codex_quota_dsn(config)
    inserted_count = 0
    try:
        with probes.psycopg.connect(dsn) as conn:
            try:
                with conn.cursor() as cur:
                    _set_chatgpt_conversation_init_database_timeouts(
                        cur,
                        lock_timeout_ms=config.db_lock_timeout_ms,
                        statement_timeout_ms=config.db_statement_timeout_ms,
                    )
                    for payload in payloads:
                        cur.execute(GROK_BILLING_RATE_LIMIT_INSERT_SQL, payload)
                        inserted_count += max(0, cur.rowcount)
            except (
                probes.psycopg.errors.LockNotAvailable,
                probes.psycopg.errors.QueryCanceled,
            ) as exc:
                conn.rollback()
                raise probes.ProviderStatusDatabaseWriteSkipped(
                    error_class=exc.__class__.__name__,
                    message=str(exc),
                ) from exc
    except probes.ProviderStatusDatabaseWriteSkipped:
        raise
    return inserted_count


def _alibaba_secret_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip()


def _load_alibaba_ram_auth(
    config: ProviderStatusLoopConfig,
) -> Dict[str, Any]:
    del config
    access_key_id = _alibaba_secret_text(os.getenv("ALIBABA_RAM_KEY"))
    access_key_secret = _alibaba_secret_text(os.getenv("ALIBABA_RAM_SECRET"))
    principal = _alibaba_secret_text(os.getenv("ALIBABA_RAM_PRINCIPAL"))
    if not access_key_id or not access_key_secret:
        raise AlibabaAuthError("Alibaba RAM credentials are incomplete.")
    if any(character in access_key_id for character in "\r\n") or any(
        character in access_key_secret for character in "\r\n"
    ):
        raise AlibabaAuthError("Alibaba RAM credentials are invalid.")
    fingerprint_material = access_key_id.encode("utf-8")
    principal_hash = None
    if principal:
        principal_hash = hashlib.sha256(principal.encode("utf-8")).hexdigest()
        fingerprint_material += b"|" + principal_hash.encode("ascii")
    return {
        "access_key_id": access_key_id,
        "access_key_secret": access_key_secret,
        "auth_source": "ALIBABA_RAM_KEY",
        "credential_reloaded": True,
        "credential_fingerprint": hashlib.sha256(fingerprint_material).hexdigest(),
        "principal_hash": principal_hash,
    }


def _alibaba_host_is_china(host: Optional[str]) -> bool:
    if not host:
        return False
    normalized = host.lower().rstrip(".")
    return any(
        marker in normalized
        for marker in (
            "cn-beijing",
            "dashscope.aliyuncs.com",
            "token-plan.cn-beijing.maas.aliyuncs.com",
            "modelstudio.cn-beijing.aliyuncs.com",
        )
    ) or normalized.endswith(".aliyun.com")


def _alibaba_sha256_hex(value: Union[str, bytes]) -> str:
    payload = value.encode("utf-8") if isinstance(value, str) else value
    return hashlib.sha256(payload).hexdigest()


def _alibaba_hmac_sha256_hex(secret: str, value: str) -> str:
    return hmac.new(
        secret.encode("utf-8"),
        value.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def _alibaba_mint_now() -> datetime:
    return datetime.now(timezone.utc)


def _alibaba_mint_nonce() -> str:
    return str(uuid.uuid4())


def _alibaba_acs3_signed_headers(
    *,
    access_key_id: str,
    access_key_secret: str,
    host: str,
    pathname: str,
    action: str,
    version: str,
    method: str = "POST",
    body: str = "",
    query_string: str = "",
    acs_date: Optional[str] = None,
    signature_nonce: Optional[str] = None,
) -> Dict[str, str]:
    hashed_payload = _alibaba_sha256_hex(body.encode("utf-8") if isinstance(body, str) else body)
    headers = {
        "host": host,
        "x-acs-action": action,
        "x-acs-version": version,
        "x-acs-date": acs_date or _alibaba_mint_now().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "x-acs-signature-nonce": signature_nonce or _alibaba_mint_nonce(),
        "x-acs-content-sha256": hashed_payload,
        "content-type": "application/json",
    }
    signed_header_names = sorted(
        name for name in headers if name == "host" or name == "content-type" or name.startswith("x-acs-")
    )
    canonical_headers = "".join(f"{name}:{headers[name]}\n" for name in signed_header_names)
    signed_headers = ";".join(signed_header_names)
    canonical_request = "\n".join(
        (
            method,
            pathname,
            query_string,
            canonical_headers,
            signed_headers,
            hashed_payload,
        )
    )
    string_to_sign = f"ACS3-HMAC-SHA256\n{_alibaba_sha256_hex(canonical_request)}"
    signature = _alibaba_hmac_sha256_hex(access_key_secret, string_to_sign)
    headers["authorization"] = (
        "ACS3-HMAC-SHA256 " f"Credential={access_key_id}," f"SignedHeaders={signed_headers}," f"Signature={signature}"
    )
    return headers


class _AlibabaIPv4HTTPSConnection(http.client.HTTPSConnection):
    """Force the mint TCP connect onto IPv4."""

    def connect(self) -> None:
        if self.timeout is socket._GLOBAL_DEFAULT_TIMEOUT:
            timeout = socket.getdefaulttimeout()
        else:
            timeout = self.timeout
        infos = socket.getaddrinfo(
            self.host,
            self.port,
            socket.AF_INET,
            socket.SOCK_STREAM,
        )
        if not infos:
            raise OSError("Alibaba mint host has no IPv4 address.")
        family, socktype, proto, _canonname, sockaddr = infos[0]
        sock = socket.socket(family, socktype, proto)
        if timeout is not None:
            sock.settimeout(timeout)
        sock.connect(sockaddr)
        context = self._context
        if context is None:
            context = ssl.create_default_context()
        self.sock = context.wrap_socket(sock, server_hostname=self.host)


def _alibaba_ipv4_https_post(
    *,
    host: str,
    path: str,
    headers: Mapping[str, str],
    body: bytes,
    timeout_seconds: float,
) -> tuple[int, str]:
    connection = _AlibabaIPv4HTTPSConnection(host, timeout=timeout_seconds)
    try:
        connection.request("POST", path, body=body, headers=dict(headers))
        response = connection.getresponse()
        payload = response.read().decode("utf-8", errors="replace")
        return int(response.status), payload
    finally:
        connection.close()


ALIBABA_QUOTA_HTTP_OPEN_FN: Callable[..., Any] = urllib_request.urlopen
ALIBABA_MINT_HTTP_POST_FN = _alibaba_ipv4_https_post


def _extract_alibaba_cli_access_token(payload: Mapping[str, Any]) -> Optional[str]:
    token = payload.get("cliAccessToken")
    if isinstance(token, str) and token.strip():
        return token.strip()
    for key in ("data", "Data", "result", "Result"):
        nested = payload.get(key)
        if isinstance(nested, Mapping):
            token = _extract_alibaba_cli_access_token(nested)
            if token is not None:
                return token
    return None


def _alibaba_mint_payload_is_auth_failure(
    *,
    status_code: Optional[int],
    payload: Optional[Mapping[str, Any]],
) -> bool:
    if status_code in {401, 403}:
        return True
    if not isinstance(payload, Mapping):
        return False
    if payload.get("Success") is False or payload.get("success") is False:
        return _alibaba_error_text_matches_auth_allowlist(
            {
                "errorCode": payload.get("Code") or payload.get("code") or payload.get("errorCode"),
                "errorMsg": payload.get("Message") or payload.get("message") or payload.get("errorMsg"),
            }
        )
    return _alibaba_error_text_matches_auth_allowlist(
        {
            "errorCode": payload.get("Code") or payload.get("code") or payload.get("errorCode"),
            "errorMsg": payload.get("Message") or payload.get("message") or payload.get("errorMsg"),
        }
    )


def _mint_alibaba_console_access_token(
    config: ProviderStatusLoopConfig,
    auth: Mapping[str, Any],
    *,
    acs_date: Optional[str] = None,
    signature_nonce: Optional[str] = None,
) -> str:
    host = ALIBABA_TOKEN_PLAN_MINT_HOST
    if _alibaba_host_is_china(host):
        raise AlibabaAuthError("Alibaba Token Plan mint host is not the international endpoint.")
    signed_headers = _alibaba_acs3_signed_headers(
        access_key_id=str(auth["access_key_id"]),
        access_key_secret=str(auth["access_key_secret"]),
        host=host,
        pathname=ALIBABA_TOKEN_PLAN_MINT_PATH,
        action=ALIBABA_TOKEN_PLAN_MINT_ACTION,
        version=ALIBABA_TOKEN_PLAN_MINT_VERSION,
        method="POST",
        body="",
        query_string="",
        acs_date=acs_date,
        signature_nonce=signature_nonce,
    )
    request_headers = {
        "host": signed_headers["host"],
        "content-type": signed_headers["content-type"],
        "x-acs-action": signed_headers["x-acs-action"],
        "x-acs-version": signed_headers["x-acs-version"],
        "x-acs-date": signed_headers["x-acs-date"],
        "x-acs-signature-nonce": signed_headers["x-acs-signature-nonce"],
        "x-acs-content-sha256": signed_headers["x-acs-content-sha256"],
        "authorization": signed_headers["authorization"],
    }
    try:
        status_code, response_body = ALIBABA_MINT_HTTP_POST_FN(
            host=host,
            path=ALIBABA_TOKEN_PLAN_MINT_PATH,
            headers=request_headers,
            body=b"",
            timeout_seconds=config.alibaba_quota_poll_http_timeout_seconds,
        )
    except (TimeoutError, OSError, ssl.SSLError) as exc:
        raise _alibaba_quota_poll_error(
            endpoint="authentication",
            status_code=None,
            telemetry_class="transport",
            attempt_count=1,
            retry_count=0,
            mint_attempted=True,
            message=("Alibaba Token Plan console token mint failed while contacting " "the international mint host."),
        ) from exc
    payload: Optional[Mapping[str, Any]] = None
    try:
        loaded = json.loads(response_body) if response_body else None
        if isinstance(loaded, Mapping):
            payload = loaded
    except json.JSONDecodeError:
        payload = None
    if _alibaba_mint_payload_is_auth_failure(status_code=status_code, payload=payload):
        raise _alibaba_quota_poll_error(
            endpoint="authentication",
            status_code=status_code,
            telemetry_class="auth",
            attempt_count=1,
            retry_count=0,
            mint_attempted=True,
            message="Alibaba Token Plan console token mint was denied.",
        )
    token = _extract_alibaba_cli_access_token(payload or {})
    if status_code != 200 or token is None:
        raise _alibaba_quota_poll_error(
            endpoint="authentication",
            status_code=status_code,
            telemetry_class="auth" if status_code in {401, 403} else "malformed_telemetry",
            attempt_count=1,
            retry_count=0,
            mint_attempted=True,
            message="Alibaba Token Plan console token mint returned no usable token.",
        )
    return token


def _cache_alibaba_access_token(
    task_state: Optional[SidecarTaskState],
    session: AlibabaConsoleSession,
) -> None:
    if task_state is None:
        return
    task_state.alibaba_access_token = session.access_token
    task_state.alibaba_console_session = session


def _ensure_alibaba_console_session(
    state: SidecarTaskState,
    *,
    auth: Mapping[str, Any],
) -> tuple[AlibabaConsoleSession, bool]:
    fingerprint = str(auth["credential_fingerprint"])
    previous = state.alibaba_console_session
    credential_reset = bool(previous is not None and previous.credential_fingerprint != fingerprint)
    if previous is None or credential_reset:
        cached_token = None if credential_reset else state.alibaba_access_token
        state.alibaba_console_session = AlibabaConsoleSession(
            credential_fingerprint=fingerprint,
            access_token=cached_token,
        )
        if credential_reset:
            state.alibaba_access_token = None
    elif previous.access_token is None and state.alibaba_access_token:
        previous.access_token = state.alibaba_access_token
    assert state.alibaba_console_session is not None
    _cache_alibaba_access_token(state, state.alibaba_console_session)
    return state.alibaba_console_session, credential_reset


def _ensure_alibaba_console_access_token(
    config: ProviderStatusLoopConfig,
    session: AlibabaConsoleSession,
    auth: Mapping[str, Any],
    state: AlibabaQuotaFetchState,
    *,
    task_state: Optional[SidecarTaskState] = None,
) -> str:
    if session.access_token:
        _cache_alibaba_access_token(task_state, session)
        return session.access_token
    state.mint_attempted = True
    token = _mint_alibaba_console_access_token(config, auth)
    session.access_token = token
    state.mint_succeeded = True
    _cache_alibaba_access_token(task_state, session)
    return token


def _refresh_alibaba_console_access_token(
    config: ProviderStatusLoopConfig,
    session: AlibabaConsoleSession,
    auth: Mapping[str, Any],
    state: AlibabaQuotaFetchState,
    *,
    endpoint: str,
    status_code: Optional[int],
    task_state: Optional[SidecarTaskState] = None,
) -> None:
    if state.refresh_attempted:
        raise _alibaba_quota_poll_error(
            endpoint=endpoint,
            status_code=status_code,
            telemetry_class="auth",
            **state.error_metadata(),
        )
    state.refresh_attempted = True
    state.mint_attempted = True
    session.access_token = None
    _cache_alibaba_access_token(task_state, session)
    try:
        token = _mint_alibaba_console_access_token(config, auth)
    except AlibabaQuotaPollError as exc:
        raise _alibaba_quota_poll_error(
            endpoint=endpoint,
            status_code=exc.status_code if exc.endpoint == "authentication" else status_code,
            telemetry_class=exc.telemetry_class,
            message=str(exc),
            **state.error_metadata(),
        ) from exc
    session.access_token = token
    state.mint_succeeded = True
    state.refresh_succeeded = True
    _cache_alibaba_access_token(task_state, session)


def _alibaba_quota_request_url(
    config: ProviderStatusLoopConfig,
    *,
    api_name: str,
) -> str:
    parsed = urlsplit(config.alibaba_quota_gateway_url)
    hostname = (parsed.hostname or "").lower().rstrip(".")
    if parsed.scheme.lower() != "https" or not hostname:
        raise AlibabaAuthError("Alibaba quota gateway must use a configured HTTPS host.")
    if _alibaba_host_is_china(hostname):
        raise AlibabaAuthError("Alibaba Token Plan quota polling does not use China console hosts.")
    existing = [
        (key, value)
        for key, value in parse_qsl(parsed.query, keep_blank_values=True)
        if key not in {"action", "product", "api", "_v"}
    ]
    query = urlencode(
        existing
        + [
            ("action", "IntlBroadScopeAspnGateway"),
            ("product", "sfm_bailian"),
            ("api", api_name),
        ]
    )
    return parsed._replace(query=query).geturl()


def _alibaba_cornerstone_param() -> Dict[str, Any]:
    return {
        "feTraceId": str(uuid.uuid4()),
        "feURL": ALIBABA_TOKEN_PLAN_CONSOLE_URL,
        "protocol": "V2",
        "console": "ONE_CONSOLE",
        "productCode": "p_efm",
        "switchAgent": 1217382,
        "switchUserType": 3,
        "domain": "modelstudio.console.alibabacloud.com",
        "consoleSite": "MODELSTUDIO_ALBABACLOUD",
        "userNickName": "",
        "userPrincipalName": "",
        "xsp_lang": "en-US",
        "X-Anonymous-Id": None,
    }


def _build_alibaba_quota_request(
    config: ProviderStatusLoopConfig,
    *,
    api_name: str,
    access_token: str,
) -> urllib_request.Request:
    data: Dict[str, Any] = {
        "cornerstoneParam": _alibaba_cornerstone_param(),
    }
    if api_name == ALIBABA_TOKEN_PLAN_SUBSCRIPTION_API:
        data["queryInstanceInfoRequest"] = {
            "commodityCode": ALIBABA_TOKEN_PLAN_COMMODITY_CODE,
        }
    request_params = {
        "Api": api_name,
        "V": "1.0",
        "Data": data,
    }
    body = urlencode(
        [
            ("params", json.dumps(request_params, separators=(",", ":"))),
            ("region", "ap-southeast-1"),
        ]
    ).encode("utf-8")
    return urllib_request.Request(
        _alibaba_quota_request_url(config, api_name=api_name),
        data=body,
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "Authorization": f"Bearer {access_token}",
        },
        method="POST",
    )


def _alibaba_quota_http_telemetry_class(status_code: int) -> str:
    if status_code in {401, 403}:
        return "auth"
    if status_code == 429:
        return "rate_limit"
    if status_code >= 500:
        return "upstream"
    return "http_error"


def _alibaba_quota_poll_error(
    *,
    endpoint: str,
    status_code: Optional[int],
    telemetry_class: str,
    attempt_count: int,
    retry_count: int,
    message: Optional[str] = None,
    mint_attempted: bool = False,
    mint_succeeded: bool = False,
    refresh_attempted: bool = False,
    refresh_succeeded: bool = False,
) -> AlibabaQuotaPollError:
    if message is None:
        message = f"Alibaba Token Plan {endpoint} poll failed"
        if status_code is not None:
            message += f" with HTTP {status_code}"
        message += "."
    return AlibabaQuotaPollError(
        message,
        status_code=status_code,
        telemetry_class=telemetry_class,
        attempt_count=attempt_count,
        retry_count=retry_count,
        endpoint=endpoint,
        mint_attempted=mint_attempted,
        mint_succeeded=mint_succeeded,
        refresh_attempted=refresh_attempted,
        refresh_succeeded=refresh_succeeded,
    )


def _alibaba_console_envelope_is_auth_failure(
    response: Mapping[str, Any],
) -> bool:
    """Detect a known application-level auth/session-expired envelope.

    The Alibaba console gateway returns HTTP 200 with top-level
    ``successResponse=true`` (gateway transport success) but
    ``success=false`` carrying ``errorCode``/``errorMsg`` when the web
    session has expired or the credential is invalid.  The live envelope
    places these fields directly under top-level ``data`` (no DataV2
    wrapper); a nested DataV2 envelope is also possible.  This is a
    structured auth envelope, not contract drift.

    Classification is deliberately NARROW: not every ``success=false`` +
    error field is auth.  Quota/capacity and internal/server error envelopes
    must NOT be classified as auth (they remain fail-closed under
    ``contract_drift``).  Only a secret-safe allowlist of known
    login/session/auth-expiry signals qualifies.

    Detection requires ALL of:
    - ``response`` is a Mapping with ``success`` explicitly ``False``;
    - at least one of ``errorCode`` or ``errorMsg`` is present; AND
    - the lowercased ``errorCode``/``errorMsg`` text matches a known
      login/session/auth-expiry allowlist pattern.

    Raw errorCode/errorMsg values are never logged or stored.
    """
    if not isinstance(response, Mapping):
        return False
    if response.get("success") is not False:
        return False
    if "errorCode" not in response and "errorMsg" not in response:
        return False
    return _alibaba_error_text_matches_auth_allowlist(response)


# Secret-safe keyword classification for Alibaba application-level auth/
# session-expiry envelopes (Finding 3).  Matched case-insensitively against
# ALPHANUMERIC WORD TOKENS extracted from errorCode/errorMsg, so natural
# language such as "The login session has expired" is recognized while raw
# secret values are never logged, stored, or returned (only a boolean match
# escapes).
#
# Classification is deliberately NARROW and fail-closed:
# - A NON_AUTH keyword (quota/capacity/throttle/internal/server) anywhere in
#   the text forces a non-auth verdict, even if an auth keyword also appears.
# - Otherwise, a STRONG_AUTH keyword alone qualifies (e.g. "unauthorized",
#   "needlogin", "permissiondenied").
# - A WEAK_AUTH keyword (e.g. "session", "token", "credential") qualifies only
#   when paired with an EXPIRY/INVALID keyword, so a bare "session" mention in
#   a quota/server message is not auth.
_ALIBABA_AUTH_STRONG_KEYWORDS = frozenset(
    {
        "needlogin",
        "notlogin",
        "notlogined",
        "unlogin",
        "unauthorized",
        "unauthenticated",
        "notauthorized",
        "notauthorised",
        "loginrequired",
        "authenticationfailed",
        "authfailure",
        "forbidden",
        "nopermission",
        "permissiondenied",
        "accessdenied",
        "authoritypolicies",
    }
)
_ALIBABA_AUTH_WEAK_KEYWORDS = frozenset(
    {
        "session",
        "token",
        "accesstoken",
        "credential",
        "credentials",
        "auth",
        "authentication",
        "login",
        "signin",
    }
)
_ALIBABA_AUTH_EXPIRY_KEYWORDS = frozenset(
    {
        "expired",
        "expiry",
        "expire",
        "invalid",
        "revoked",
        "rejected",
        "timeout",
        "timedout",
    }
)
_ALIBABA_NON_AUTH_KEYWORDS = frozenset(
    {
        "quota",
        "quotas",
        "capacity",
        "throttle",
        "throttled",
        "throttling",
        "ratelimit",
        "ratelimited",
        "toomanyrequests",
        "internal",
        "internalerror",
        "server",
        "servererror",
        "serviceunavailable",
        "badgateway",
        "upstream",
        "overloaded",
        "exhausted",
        "limitexceeded",
        "insufficient",
        "balance",
    }
)


def _alibaba_error_text_matches_auth_allowlist(response: Mapping[str, Any]) -> bool:
    """Return True only if the errorCode/errorMsg text matches a known
    login/session/auth-expiry signal.

    Text is normalized by splitting camelCase and separators into alphanumeric
    WORD tokens, and also into a separator-stripped ``joined`` form for
    multi-word identifiers (e.g. ``ConsoleNeedLogin`` -> ``needlogin``).
    Classification against secret-safe keyword sets:

    - A NON_AUTH keyword (quota/capacity/throttle/internal/server) present as a
      word forces False, even if an auth keyword also appears (fail-closed).
    - A STRONG_AUTH keyword (as a word, or as a substring of the joined form)
      alone qualifies.
    - A WEAK_AUTH keyword (session/token/credential/login) qualifies only when
      paired with an EXPIRY/INVALID keyword, so a bare "session" mention in a
      quota/server message is not auth.

    Raw values are read in memory for classification only and are never logged,
    stored, or returned; only a boolean match escapes.
    """
    haystack_parts: list[str] = []
    for field in ("errorCode", "errorMsg"):
        value = response.get(field)
        if isinstance(value, str):
            haystack_parts.append(value)
        elif value is not None:
            haystack_parts.append(str(value))
    if not haystack_parts:
        return False
    raw = " ".join(haystack_parts)
    # Split camelCase boundaries (lowercase/digit -> uppercase) before tokenizing.
    split_text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", raw)
    word_list = re.findall(r"[a-z0-9]+", split_text.lower())
    if not word_list:
        return False
    words = set(word_list)
    # Build the joined form from the ORDERED token list (not the set) so
    # multi-word strong keywords such as "needlogin" remain contiguous.
    joined = "".join(word_list)
    # Fail-closed guard: quota/capacity/internal/server envelopes are never
    # auth, even if an auth keyword also appears.
    if words & _ALIBABA_NON_AUTH_KEYWORDS:
        return False
    if words & _ALIBABA_AUTH_STRONG_KEYWORDS:
        return True
    if any(keyword in joined for keyword in _ALIBABA_AUTH_STRONG_KEYWORDS):
        return True
    if words & _ALIBABA_AUTH_WEAK_KEYWORDS and words & _ALIBABA_AUTH_EXPIRY_KEYWORDS:
        return True
    return False


def _extract_alibaba_console_data(
    payload: Mapping[str, Any],
    *,
    endpoint: str,
) -> Mapping[str, Any]:
    outer_data = payload.get("data")
    data_v2 = outer_data.get("DataV2") if isinstance(outer_data, Mapping) else None
    response = data_v2.get("data") if isinstance(data_v2, Mapping) else None
    provider_data = response.get("data") if isinstance(response, Mapping) else None
    if (
        not isinstance(response, Mapping)
        or response.get("code") != "SUCCESS"
        or response.get("success") is not True
        or not isinstance(provider_data, Mapping)
    ):
        # Classify known application-level auth envelopes as "auth" rather
        # than "contract_drift".  The envelope structure is well-known; the
        # session simply expired.  Fail closed either way.
        # The live console gateway places the auth envelope directly under
        # top-level ``data`` (``payload.data.success=false`` + errorCode/
        # errorMsg, no DataV2 wrapper).  A nested DataV2 envelope is also
        # recognized for forward compatibility.  Check both key paths.
        if _alibaba_console_envelope_is_auth_failure(outer_data) or _alibaba_console_envelope_is_auth_failure(response):
            telemetry_class = "auth"
            message = (
                f"Alibaba Token Plan {endpoint} endpoint returned an "
                "application-level authentication failure envelope."
            )
        else:
            telemetry_class = "contract_drift"
            message = f"Alibaba Token Plan {endpoint} endpoint returned an " "unrecognized response contract."
        raise _alibaba_quota_poll_error(
            endpoint=endpoint,
            status_code=200,
            telemetry_class=telemetry_class,
            attempt_count=1,
            retry_count=0,
            message=message,
        )
    return provider_data


def _extract_alibaba_console_reset_card_list(
    payload: Mapping[str, Any],
    *,
    endpoint: str,
) -> list[Any]:
    outer_data = payload.get("data")
    data_v2 = outer_data.get("DataV2") if isinstance(outer_data, Mapping) else None
    response = data_v2.get("data") if isinstance(data_v2, Mapping) else None
    provider_data = response.get("data") if isinstance(response, Mapping) else None
    if (
        not isinstance(response, Mapping)
        or response.get("code") != "SUCCESS"
        or response.get("success") is not True
        or not isinstance(provider_data, list)
    ):
        if _alibaba_console_envelope_is_auth_failure(outer_data) or _alibaba_console_envelope_is_auth_failure(response):
            telemetry_class = "auth"
            message = (
                f"Alibaba Token Plan {endpoint} endpoint returned an "
                "application-level authentication failure envelope."
            )
        else:
            telemetry_class = "contract_drift"
            message = f"Alibaba Token Plan {endpoint} endpoint returned an " "unrecognized response contract."
        raise _alibaba_quota_poll_error(
            endpoint=endpoint,
            status_code=200,
            telemetry_class=telemetry_class,
            attempt_count=1,
            retry_count=0,
            message=message,
        )
    return provider_data


def _handle_alibaba_quota_http_error(
    config: ProviderStatusLoopConfig,
    state: AlibabaQuotaFetchState,
    exc: urllib_error.HTTPError,
    *,
    endpoint: str,
    auth: Mapping[str, Any],
    task_state: Optional[SidecarTaskState] = None,
) -> None:
    try:
        try:
            exc.read(ALIBABA_QUOTA_HTTP_ERROR_BODY_MAX_BYTES)
        except Exception:
            pass
    finally:
        exc.close()
    auth_failure = exc.code in {401, 403}
    if auth_failure and not state.refresh_attempted:
        _refresh_alibaba_console_access_token(
            config,
            state.session,
            auth,
            state,
            endpoint=endpoint,
            status_code=exc.code,
            task_state=task_state,
        )
        return
    if auth_failure:
        raise _alibaba_quota_poll_error(
            endpoint=endpoint,
            status_code=exc.code,
            telemetry_class="auth",
            **state.error_metadata(),
        ) from None
    if (
        exc.code in ALIBABA_QUOTA_RETRYABLE_HTTP_STATUS_CODES
        and state.retry_count < max(1, config.alibaba_quota_poll_max_attempts) - 1
    ):
        state.retry_count += 1
        ALIBABA_QUOTA_POLL_SLEEP_FN(config.alibaba_quota_poll_retry_backoff_seconds * (2 ** (state.retry_count - 1)))
        return
    raise _alibaba_quota_poll_error(
        endpoint=endpoint,
        status_code=exc.code,
        telemetry_class=_alibaba_quota_http_telemetry_class(exc.code),
        **state.error_metadata(),
    ) from None


def _handle_alibaba_quota_transport_error(
    config: ProviderStatusLoopConfig,
    state: AlibabaQuotaFetchState,
    exc: BaseException,
    *,
    endpoint: str,
) -> None:
    if state.retry_count < max(1, config.alibaba_quota_poll_max_attempts) - 1:
        state.retry_count += 1
        ALIBABA_QUOTA_POLL_SLEEP_FN(config.alibaba_quota_poll_retry_backoff_seconds * (2 ** (state.retry_count - 1)))
        return
    raise _alibaba_quota_poll_error(
        endpoint=endpoint,
        status_code=None,
        telemetry_class="transport",
        message=(f"Alibaba Token Plan {endpoint} poll failed while contacting " "the console gateway."),
        **state.error_metadata(),
    ) from exc


def _parse_alibaba_quota_success(
    config: ProviderStatusLoopConfig,
    state: AlibabaQuotaFetchState,
    *,
    endpoint: str,
    status_code: Optional[int],
    response_body: Optional[str],
    auth: Mapping[str, Any],
    task_state: Optional[SidecarTaskState] = None,
) -> Optional[Any]:
    if status_code is None or status_code < 200 or status_code >= 300:
        raise _alibaba_quota_poll_error(
            endpoint=endpoint,
            status_code=status_code,
            telemetry_class="http_error",
            **state.error_metadata(),
        )
    try:
        payload = json.loads(response_body or "")
    except json.JSONDecodeError as exc:
        raise _alibaba_quota_poll_error(
            endpoint=endpoint,
            status_code=status_code,
            telemetry_class="malformed_telemetry",
            message=(f"Alibaba Token Plan {endpoint} endpoint returned invalid JSON."),
            **state.error_metadata(),
        ) from exc
    if not isinstance(payload, Mapping):
        raise _alibaba_quota_poll_error(
            endpoint=endpoint,
            status_code=status_code,
            telemetry_class="malformed_telemetry",
            message=(f"Alibaba Token Plan {endpoint} endpoint returned a " "non-object payload."),
            **state.error_metadata(),
        )
    try:
        if endpoint == "reset_cards":
            return _extract_alibaba_console_reset_card_list(
                payload,
                endpoint=endpoint,
            )
        return _extract_alibaba_console_data(payload, endpoint=endpoint)
    except AlibabaQuotaPollError as exc:
        if exc.telemetry_class == "auth" and not state.refresh_attempted:
            _refresh_alibaba_console_access_token(
                config,
                state.session,
                auth,
                state,
                endpoint=endpoint,
                status_code=status_code,
                task_state=task_state,
            )
            return None
        raise _alibaba_quota_poll_error(
            endpoint=endpoint,
            status_code=exc.status_code,
            telemetry_class=exc.telemetry_class,
            message=str(exc),
            **state.error_metadata(),
        ) from exc


def _fetch_alibaba_quota_payload(
    config: ProviderStatusLoopConfig,
    *,
    api_name: str,
    endpoint: str,
    auth: Mapping[str, Any],
    session: Optional[AlibabaConsoleSession] = None,
    task_state: Optional[SidecarTaskState] = None,
) -> Dict[str, Any]:
    if session is None:
        session = AlibabaConsoleSession(
            credential_fingerprint=str(auth["credential_fingerprint"]),
            access_token=(None if task_state is None else task_state.alibaba_access_token),
        )
    state = AlibabaQuotaFetchState(session=session)
    while True:
        access_token = _ensure_alibaba_console_access_token(
            config,
            session,
            auth,
            state,
            task_state=task_state,
        )
        state.attempt_count += 1
        request = _build_alibaba_quota_request(
            config,
            api_name=api_name,
            access_token=access_token,
        )
        status_code: Optional[int] = None
        response_body: Optional[str] = None
        try:
            with ALIBABA_QUOTA_HTTP_OPEN_FN(
                request,
                timeout=config.alibaba_quota_poll_http_timeout_seconds,
            ) as response:
                status_code = int(getattr(response, "status", None) or response.getcode())
                response_body = response.read().decode("utf-8")
        except urllib_error.HTTPError as exc:
            _handle_alibaba_quota_http_error(
                config,
                state,
                exc,
                endpoint=endpoint,
                auth=auth,
                task_state=task_state,
            )
            continue
        except (urllib_error.URLError, TimeoutError, OSError) as exc:
            _handle_alibaba_quota_transport_error(
                config,
                state,
                exc,
                endpoint=endpoint,
            )
            continue

        provider_payload = _parse_alibaba_quota_success(
            config,
            state,
            endpoint=endpoint,
            status_code=status_code,
            response_body=response_body,
            auth=auth,
            task_state=task_state,
        )
        if provider_payload is None:
            continue
        _cache_alibaba_access_token(task_state, session)
        return {
            "status_code": status_code,
            "payload": provider_payload,
            **state.result_metadata(),
        }


def _parse_alibaba_consumed_fraction(value: Any, *, field_name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"Alibaba {field_name} is not numeric.")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Alibaba {field_name} is not numeric.") from exc
    if not math.isfinite(parsed) or parsed < 0 or parsed > 1:
        raise ValueError(f"Alibaba {field_name} is outside the expected fraction.")
    return parsed


def _parse_alibaba_timestamp_ms(value: Any, *, field_name: str) -> datetime:
    if isinstance(value, bool):
        raise ValueError(f"Alibaba {field_name} is not a millisecond timestamp.")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Alibaba {field_name} is not a millisecond timestamp.") from exc
    if not math.isfinite(numeric) or numeric < 100_000_000_000:
        raise ValueError(f"Alibaba {field_name} is not a millisecond timestamp.")
    try:
        return datetime.fromtimestamp(numeric / 1000.0, tz=timezone.utc)
    except (OverflowError, OSError, ValueError) as exc:
        raise ValueError(f"Alibaba {field_name} is not a valid millisecond timestamp.") from exc


def _parse_alibaba_reset_time(
    value: Any,
    *,
    field_name: str,
    consumed_fraction: float,
) -> tuple[Optional[datetime], str]:
    if value is None and consumed_fraction == 0:
        return None, "absent_unused_window"
    return _parse_alibaba_timestamp_ms(value, field_name=field_name), "valid"


def _parse_alibaba_subscription_payload(
    payload: Mapping[str, Any],
) -> Dict[str, Any]:
    status = payload.get("status")
    if status != "VALID":
        raise ValueError("Alibaba Token Plan subscription is not active.")
    instance_code = payload.get("instanceCode")
    spec_code = payload.get("specCode")
    if not isinstance(instance_code, str) or not instance_code.strip():
        raise ValueError("Alibaba subscription response has no instanceCode.")
    if not isinstance(spec_code, str) or not spec_code.strip():
        raise ValueError("Alibaba subscription response has no specCode.")
    start_at = _parse_alibaba_timestamp_ms(
        payload.get("startTime"),
        field_name="startTime",
    )
    end_at = _parse_alibaba_timestamp_ms(
        payload.get("endTime"),
        field_name="endTime",
    )
    if end_at <= start_at:
        raise ValueError("Alibaba subscription period is invalid.")
    # Period membership is checked by _alibaba_subscription_is_usable. Parse
    # stays fail-closed on missing bounds via _parse_alibaba_timestamp_ms.
    remaining_days = payload.get("remainingDays")
    if (
        isinstance(remaining_days, bool)
        or not isinstance(remaining_days, (int, float))
        or not math.isfinite(float(remaining_days))
        or float(remaining_days) < 0
    ):
        remaining_days = None
    account_hash = alibaba_token_plan_subscription_identity(instance_code)
    if account_hash is None:
        raise ValueError("Alibaba subscription response has no instanceCode.")
    return {
        "account_hash": account_hash,
        "spec_code": spec_code.strip(),
        "status": status,
        "remaining_days": remaining_days,
        "start_at": start_at,
        "end_at": end_at,
    }


def _alibaba_subscription_interval(
    subscription: Mapping[str, Any],
) -> tuple[datetime, datetime]:
    start_at = subscription.get("start_at")
    end_at = subscription.get("end_at")
    if not isinstance(start_at, datetime) or not isinstance(end_at, datetime):
        raise ValueError("Alibaba subscription period bounds are unavailable.")
    if start_at.tzinfo is None or end_at.tzinfo is None:
        raise ValueError("Alibaba subscription period bounds are not timezone-aware.")
    if end_at <= start_at:
        raise ValueError("Alibaba subscription period is invalid.")
    return start_at, end_at


def _alibaba_subscription_is_usable(
    subscription: Optional[Mapping[str, Any]],
    now: datetime,
) -> bool:
    """Usable iff start_at - 120s <= now < end_at.

    Skew opens the start early. At and after end_at stay not usable.
    """
    if not subscription or subscription.get("status") != "VALID":
        return False
    if now.tzinfo is None:
        return False
    try:
        start_at, end_at = _alibaba_subscription_interval(subscription)
    except (TypeError, ValueError):
        return False
    skew = timedelta(seconds=ALIBABA_SUBSCRIPTION_CLOCK_SKEW_SECONDS)
    return start_at - skew <= now < end_at


def _require_alibaba_subscription_usable(
    subscription: Mapping[str, Any],
    observed_at: datetime,
) -> None:
    if _alibaba_subscription_is_usable(subscription, observed_at):
        return
    raise ValueError("Alibaba Token Plan subscription is outside its active interval.")


def _alibaba_subscription_refresh_lead_seconds(
    subscription: Mapping[str, Any],
) -> float:
    """Lead is the interval-derived window, at least 60 seconds.

    The regular poll interval does not shorten it. A long plan must refresh
    while it is still usable, before ``end_at`` can invalidate the cache.
    """
    start_at, end_at = _alibaba_subscription_interval(subscription)
    duration_seconds = (end_at - start_at).total_seconds()
    return max(
        ALIBABA_SUBSCRIPTION_REFRESH_LEAD_FLOOR_SECONDS,
        0.05 * duration_seconds,
    )


def _parse_alibaba_reset_card_text(
    value: Any,
    *,
    field_name: str,
    max_length: int,
) -> str:
    if not isinstance(value, str):
        raise ValueError(f"Alibaba reset-card {field_name} is not a string.")
    normalized = value.strip()
    if not normalized or len(normalized) > max_length or any(ord(character) < 32 for character in normalized):
        raise ValueError(f"Alibaba reset-card {field_name} is invalid.")
    return normalized


def _build_alibaba_reset_card_observations(
    config: ProviderStatusLoopConfig,
    *,
    observed_at: datetime,
    reset_cards: Sequence[Any],
    subscription: Mapping[str, Any],
    status_code: int,
    attempt_count: int,
    retry_count: int,
    auth_source: str = "unknown",
) -> tuple[List[Dict[str, Any]], int]:
    parsed_cards: list[Dict[str, Any]] = []
    seen_identities: set[str] = set()
    account_hash = str(subscription["account_hash"])
    for entry in reset_cards:
        if not isinstance(entry, Mapping):
            raise ValueError("Alibaba reset-card list entry is not an object.")
        card_no = _parse_alibaba_reset_card_text(
            entry.get("cardNo"),
            field_name="cardNo",
            max_length=512,
        )
        card_type = _parse_alibaba_reset_card_text(
            entry.get("cardType"),
            field_name="cardType",
            max_length=128,
        )
        effective_at = _parse_alibaba_timestamp_ms(
            entry.get("effectiveAt"),
            field_name="reset-card effectiveAt",
        )
        expires_at = _parse_alibaba_timestamp_ms(
            entry.get("expiresAt"),
            field_name="reset-card expiresAt",
        )
        if expires_at <= effective_at:
            raise ValueError("Alibaba reset-card validity period is invalid.")
        credit_identity = probes.derive_provider_credit_identity(
            account_hash=account_hash,
            credit_family=ALIBABA_TOKEN_PLAN_RESET_CARD_CREDIT_FAMILY,
            granted_at=effective_at,
            expires_at=expires_at,
            reset_type=card_type,
            provider_credit_id=card_no,
            hash_provider_credit_id=True,
        )
        if credit_identity in seen_identities:
            raise ValueError("Alibaba reset-card list contains a duplicate card.")
        seen_identities.add(credit_identity)
        parsed_cards.append(
            {
                "credit_identity": credit_identity,
                "card_type": card_type,
                "effective_at": effective_at,
                "expires_at": expires_at,
                "status": "expired" if observed_at >= expires_at else "available",
                "effective_at_provider": entry.get("effectiveAt"),
                "expires_at_provider": entry.get("expiresAt"),
            }
        )

    available_count = sum(1 for parsed in parsed_cards if parsed["status"] == "available")
    observations: List[Dict[str, Any]] = []
    for parsed in parsed_cards:
        observations.append(
            {
                "observed_at": observed_at,
                "environment": config.environment,
                "provider": ALIBABA_TOKEN_PLAN_PROVIDER,
                "account_hash": account_hash,
                "credit_family": ALIBABA_TOKEN_PLAN_RESET_CARD_CREDIT_FAMILY,
                "credit_type": ALIBABA_TOKEN_PLAN_RESET_CARD_CREDIT_TYPE,
                "credit_identity": parsed["credit_identity"],
                "available_count": 1 if parsed["status"] == "available" else 0,
                "granted_at": parsed["effective_at"],
                "expires_at": parsed["expires_at"],
                "status": parsed["status"],
                "redeem_started_at": None,
                "redeemed_at": None,
                "operator_annotation": None,
                "source_url": None,
                "raw_provider_fields": {
                    "parser_version": ALIBABA_TOKEN_PLAN_RESET_CARD_PARSER_VERSION,
                    "cardType": parsed["card_type"],
                    "effectiveAt": parsed["effective_at_provider"],
                    "expiresAt": parsed["expires_at_provider"],
                },
                "evidence": {
                    "signals": [
                        "alibaba_token_plan_reset_card_list",
                        "alibaba_token_plan_manual_quota_reset",
                    ],
                    "parser_version": ALIBABA_TOKEN_PLAN_RESET_CARD_PARSER_VERSION,
                    "telemetry_status": "valid",
                    "source_endpoint": "reset_card_list",
                    "source_endpoint_class": "read_only_inventory",
                    "api_contract": ALIBABA_TOKEN_PLAN_RESET_CARD_LIST_API,
                    "auth_source": auth_source,
                    "visible_card_count": len(parsed_cards),
                    "available_count": available_count,
                },
                "source": ALIBABA_TOKEN_PLAN_RESET_CARD_SOURCE,
            }
        )
    return observations, available_count


def _build_alibaba_quota_rate_limit_payloads(
    config: ProviderStatusLoopConfig,
    *,
    observed_at: datetime,
    usage_payload: Mapping[str, Any],
    subscription: Mapping[str, Any],
    auth_source: str = "unknown",
) -> list[tuple[Any, ...]]:
    _require_alibaba_subscription_usable(subscription, observed_at)
    definitions = (
        (
            "5h",
            "per5HourPercentage",
            "per5HourResetTime",
            ALIBABA_TOKEN_PLAN_5H_QUOTA_KEY,
        ),
        (
            "7d",
            "per1WeekPercentage",
            "per1WeekResetTime",
            ALIBABA_TOKEN_PLAN_7D_QUOTA_KEY,
        ),
        (
            "monthly",
            "per1MonthPercentage",
            "per1MonthResetTime",
            ALIBABA_TOKEN_PLAN_MONTHLY_QUOTA_KEY,
        ),
    )
    payloads: list[tuple[Any, ...]] = []
    for window, percentage_field, reset_field, quota_key in definitions:
        # A window is absent only when both its percentage and reset keys are
        # missing from the provider payload (the console omits unused windows,
        # e.g. weekly fields on a monthly-only account). Wholly absent
        # windows are skipped; partial/malformed windows still fail closed.
        if percentage_field not in usage_payload and reset_field not in usage_payload:
            continue
        consumed_fraction = _parse_alibaba_consumed_fraction(
            usage_payload.get(percentage_field),
            field_name=percentage_field,
        )
        reset_at, reset_state = _parse_alibaba_reset_time(
            usage_payload.get(reset_field),
            field_name=reset_field,
            consumed_fraction=consumed_fraction,
        )
        remaining_pct = max(0.0, min(100.0, (1.0 - consumed_fraction) * 100.0))
        raw_provider_fields = {
            "parser_version": ALIBABA_TOKEN_PLAN_PARSER_VERSION,
            "window": window,
            "quota_unit": "credits",
            "consumed_fraction": consumed_fraction,
            "consumed_pct": consumed_fraction * 100.0,
            "remaining_pct": remaining_pct,
            "reset_at_ms": usage_payload.get(reset_field),
            "reset_at_state": reset_state,
            "subscription_spec": subscription["spec_code"],
            "subscription_status": subscription["status"],
            "subscription_remaining_days": subscription.get("remaining_days"),
            "subscription_start_at": subscription["start_at"].isoformat(),
            "subscription_end_at": subscription["end_at"].isoformat(),
            "subscription_identity": subscription["account_hash"],
            "subscription_identity_source": (ALIBABA_TOKEN_PLAN_SUBSCRIPTION_IDENTITY_SOURCE),
        }
        evidence = {
            "signals": [
                "alibaba_token_plan_usage_payload",
                "alibaba_token_plan_subscription_active",
                "alibaba_token_plan_percentage_only",
                f"alibaba_token_plan_reset_{reset_state}",
            ],
            "subscription_identity": subscription["account_hash"],
            "subscription_identity_source": (ALIBABA_TOKEN_PLAN_SUBSCRIPTION_IDENTITY_SOURCE),
            "parser_version": ALIBABA_TOKEN_PLAN_PARSER_VERSION,
            "telemetry_status": "valid",
            "environment": config.environment,
            "window": window,
            "auth_source": auth_source,
            "unit_note": (
                "Alibaba reports a consumed Credit fraction; absolute Credit "
                "limits are not present in this console response."
            ),
            "quota_scope": (
                "account-wide; shared across all configured Token Plan model "
                f"identities: {', '.join(ALIBABA_TOKEN_PLAN_ACTIVE_MODELS)}"
            ),
        }
        for model_identity in ALIBABA_TOKEN_PLAN_ACTIVE_MODELS:
            payloads.append(
                (
                    observed_at,
                    ALIBABA_TOKEN_PLAN_CLIENT,
                    None,
                    subscription["account_hash"],
                    ALIBABA_TOKEN_PLAN_PROVIDER,
                    model_identity,
                    quota_key,
                    window,
                    "credits",
                    reset_at,
                    remaining_pct,
                    None,
                    None,
                    None,
                    subscription["start_at"],
                    subscription["end_at"],
                    json.dumps(raw_provider_fields, sort_keys=True),
                    json.dumps(evidence, sort_keys=True),
                    ALIBABA_TOKEN_PLAN_SOURCE,
                    None,
                    None,
                    f"alibaba-quota-poll-{observed_at.strftime('%Y%m%d%H%M%S')}",
                )
            )
    if not payloads:
        raise ValueError("Alibaba usage payload has no recognized quota window.")
    return payloads


def _set_alibaba_quota_database_timeouts(
    cur: Any,
    *,
    lock_timeout_ms: int,
    statement_timeout_ms: int,
) -> None:
    cur.execute(
        "SELECT set_config('application_name', %s, false)",
        (f"{probes._provider_status_db_application_name()}-alibaba-quota",),
    )
    cur.execute("SELECT set_config('lock_timeout', %s, true)", (f"{lock_timeout_ms}ms",))
    cur.execute(
        "SELECT set_config('statement_timeout', %s, true)",
        (f"{statement_timeout_ms}ms",),
    )


def _persist_alibaba_quota_observations(
    config: ProviderStatusLoopConfig,
    payloads: Sequence[tuple[Any, ...]],
) -> int:
    if not payloads:
        return 0
    dsn = _resolve_dsn(config)
    inserted_count = 0
    try:
        with probes.psycopg.connect(dsn) as conn:
            try:
                with conn.cursor() as cur:
                    _set_alibaba_quota_database_timeouts(
                        cur,
                        lock_timeout_ms=config.db_lock_timeout_ms,
                        statement_timeout_ms=config.db_statement_timeout_ms,
                    )
                    for payload in payloads:
                        cur.execute(GROK_BILLING_RATE_LIMIT_INSERT_SQL, payload)
                        inserted_count += max(0, cur.rowcount)
            except (
                probes.psycopg.errors.LockNotAvailable,
                probes.psycopg.errors.QueryCanceled,
            ) as exc:
                conn.rollback()
                raise probes.ProviderStatusDatabaseWriteSkipped(
                    error_class=exc.__class__.__name__,
                    message=str(exc),
                ) from exc
    except probes.ProviderStatusDatabaseWriteSkipped:
        raise
    return inserted_count


def _synthesize_alibaba_reset_card_lifecycle_observations(
    config: ProviderStatusLoopConfig,
    *,
    observed_at: datetime,
    account_hash: str,
    visible_identities: set[str],
    visible_card_count: int,
    available_count: int,
    status_code: int,
    attempt_count: int,
    retry_count: int,
) -> List[Dict[str, Any]]:
    current_rows = probes.load_provider_credit_current_rows(
        _resolve_dsn(config),
        environment=config.environment,
        provider=ALIBABA_TOKEN_PLAN_PROVIDER,
        account_hash=account_hash,
        credit_family=ALIBABA_TOKEN_PLAN_RESET_CARD_CREDIT_FAMILY,
        source=ALIBABA_TOKEN_PLAN_RESET_CARD_SOURCE,
        lock_timeout_ms=config.db_lock_timeout_ms,
        statement_timeout_ms=config.db_statement_timeout_ms,
    )
    synthesized: List[Dict[str, Any]] = []
    for current in current_rows:
        identity = str(current.get("credit_identity") or "").strip()
        if not identity or identity in visible_identities:
            continue
        if str(current.get("status") or "").lower() != "available":
            continue
        expires_at = current.get("expires_at")
        if not isinstance(expires_at, datetime):
            expires_at = probes._normalize_provider_credit_timestamp(expires_at)
        if expires_at is None:
            raise ValueError("Stored Alibaba reset-card current state has no valid expires_at.")
        next_status = "expired" if observed_at >= expires_at else "used"
        evidence = dict(current.get("evidence") or {})
        evidence.update(
            {
                "lifecycle_inference": next_status,
                "lifecycle_reason": ("card_missing_before_expiry" if next_status == "used" else "card_past_expiry"),
                "source_endpoint": "reset_card_list",
                "source_endpoint_class": "read_only_inventory",
                "api_contract": ALIBABA_TOKEN_PLAN_RESET_CARD_LIST_API,
                "status_code": status_code,
                "attempt_count": attempt_count,
                "retry_count": retry_count,
                "visible_card_count": visible_card_count,
                "available_count": available_count,
            }
        )
        synthesized.append(
            {
                "observed_at": observed_at,
                "environment": config.environment,
                "provider": ALIBABA_TOKEN_PLAN_PROVIDER,
                "account_hash": account_hash,
                "credit_family": ALIBABA_TOKEN_PLAN_RESET_CARD_CREDIT_FAMILY,
                "credit_type": current.get("credit_type") or ALIBABA_TOKEN_PLAN_RESET_CARD_CREDIT_TYPE,
                "credit_identity": identity,
                "available_count": 0,
                "granted_at": current.get("granted_at"),
                "expires_at": expires_at,
                "status": next_status,
                "redeem_started_at": None,
                "redeemed_at": None,
                "operator_annotation": current.get("operator_annotation"),
                "source_url": current.get("source_url"),
                "raw_provider_fields": current.get("raw_provider_fields") or {},
                "evidence": evidence,
                "source": ALIBABA_TOKEN_PLAN_RESET_CARD_SOURCE,
            }
        )
    return synthesized


def _persist_alibaba_reset_card_observations(
    config: ProviderStatusLoopConfig,
    *,
    observed_at: datetime,
    observations: Sequence[Dict[str, Any]],
    account_hash: str,
    available_count: int,
    status_code: int,
    attempt_count: int,
    retry_count: int,
) -> tuple[int, int]:
    visible_identities = {
        str(row.get("credit_identity") or "").strip()
        for row in observations
        if str(row.get("credit_identity") or "").strip()
    }
    lifecycle_rows = _synthesize_alibaba_reset_card_lifecycle_observations(
        config,
        observed_at=observed_at,
        account_hash=account_hash,
        visible_identities=visible_identities,
        visible_card_count=len(observations),
        available_count=available_count,
        status_code=status_code,
        attempt_count=attempt_count,
        retry_count=retry_count,
    )
    rows = list(observations) + lifecycle_rows
    inserted_count = probes.insert_provider_credit_observations(
        _resolve_dsn(config),
        rows,
        lock_timeout_ms=config.db_lock_timeout_ms,
        statement_timeout_ms=config.db_statement_timeout_ms,
    )
    return len(rows), inserted_count


def _alibaba_quota_request_contract_summary(
    config: ProviderStatusLoopConfig,
) -> Dict[str, Any]:
    parsed = urlsplit(config.alibaba_quota_gateway_url)
    return {
        "http_client": "urllib",
        "request_method": "POST",
        "gateway_host": parsed.hostname,
        "gateway_path": parsed.path,
        "usage_contract": ALIBABA_TOKEN_PLAN_USAGE_API,
        "subscription_contract": ALIBABA_TOKEN_PLAN_SUBSCRIPTION_API,
        "reset_card_contract": ALIBABA_TOKEN_PLAN_RESET_CARD_LIST_API,
        "parser_version": ALIBABA_TOKEN_PLAN_PARSER_VERSION,
        "reset_card_parser_version": ALIBABA_TOKEN_PLAN_RESET_CARD_PARSER_VERSION,
        "auth_source": None,
        "header_names": ["authorization", "content-type"],
        "token_cached": False,
        "mint_attempted": False,
        "mint_succeeded": False,
        "refresh_attempted": False,
        "refresh_succeeded": False,
        "usage_interval_seconds": config.alibaba_quota_poll_interval_seconds,
        "subscription_interval_seconds": (config.alibaba_subscription_poll_interval_seconds),
        "poll_max_attempts": max(1, config.alibaba_quota_poll_max_attempts),
    }


@dataclass(frozen=True)
class XaiGrpcWebFrames:
    data_payloads: List[bytes]
    grpc_status: Optional[int] = None
    grpc_message: str = ""
    truncated: bool = False
    leftover: bool = False


@dataclass(frozen=True)
class XaiResetToken:
    token_id: str
    validity_start: Optional[int] = None
    validity_end: Optional[int] = None


@dataclass(frozen=True)
class XaiRemainingResetsParseResult:
    outcome: str
    grpc_status: Optional[int] = None
    tokens: tuple[XaiResetToken, ...] = ()
    last_good_state_retained: bool = False
    reason: Optional[str] = None
    status: str = "unknown"
    known_zero: bool = False
    tokens_field_present: bool = False
    unexpired_count: int = 0
    unknown: bool = True
    auth_error: Any = None


def _decode_protobuf_varint(buffer: bytes, offset: int) -> tuple[int, int]:
    shift = 0
    value = 0
    while offset < len(buffer):
        octet = buffer[offset]
        offset += 1
        value |= (octet & 0x7F) << shift
        if octet & 0x80 == 0:
            return value, offset
        shift += 7
        if shift > 70:
            break
    raise ValueError("truncated protobuf varint")


def walk_xai_protobuf_fields(buffer: bytes) -> List[tuple[int, int, Any]]:
    fields: List[tuple[int, int, Any]] = []
    offset = 0
    length = len(buffer)
    while offset < length:
        key, offset = _decode_protobuf_varint(buffer, offset)
        field_number = key >> 3
        wire_type = key & 0x07
        if wire_type == 0:
            value, offset = _decode_protobuf_varint(buffer, offset)
        elif wire_type == 1:
            if offset + 8 > length:
                raise ValueError("truncated protobuf 64-bit field")
            value = buffer[offset : offset + 8]
            offset += 8
        elif wire_type == 2:
            payload_length, offset = _decode_protobuf_varint(buffer, offset)
            end = offset + payload_length
            if end > length:
                raise ValueError("truncated protobuf length-delimited field")
            value = buffer[offset:end]
            offset = end
        elif wire_type == 5:
            if offset + 4 > length:
                raise ValueError("truncated protobuf 32-bit field")
            value = buffer[offset : offset + 4]
            offset += 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire_type}")
        fields.append((field_number, wire_type, value))
    return fields


def _parse_grpc_web_header_block(payload: bytes) -> Dict[str, str]:
    headers: Dict[str, str] = {}
    text = payload.decode("utf-8", errors="replace").replace("\r\n", "\n")
    for raw_line in text.split("\n"):
        line = raw_line.strip()
        if not line or ":" not in line:
            continue
        name, value = line.split(":", 1)
        headers[name.strip().lower()] = value.strip()
    return headers


def _grpc_status_from_mapping(headers: Optional[Mapping[str, Any]]) -> Optional[int]:
    if not headers:
        return None
    for key, value in headers.items():
        if str(key).lower() != "grpc-status":
            continue
        text = str(value).strip()
        if not text:
            continue
        try:
            return int(text)
        except ValueError:
            return None
    return None


def split_xai_grpc_web_frames(body: bytes) -> XaiGrpcWebFrames:
    offset = 0
    data_payloads: List[bytes] = []
    grpc_status: Optional[int] = None
    grpc_message = ""
    truncated = False
    leftover = False
    length = len(body)
    while offset < length:
        remaining = length - offset
        if remaining < 5:
            leftover = True
            truncated = True
            break
        flags = body[offset]
        frame_length = int.from_bytes(body[offset + 1 : offset + 5], "big")
        start = offset + 5
        end = start + frame_length
        if end > length:
            truncated = True
            leftover = True
            break
        payload = body[start:end]
        offset = end
        if flags & 0x80:
            trailer_headers = _parse_grpc_web_header_block(payload)
            status = _grpc_status_from_mapping(trailer_headers)
            if status is not None:
                grpc_status = status
            grpc_message = str(trailer_headers.get("grpc-message") or grpc_message)
            continue
        if flags & 0x01:
            try:
                payload = gzip.decompress(payload)
            except OSError as exc:
                raise ValueError("invalid gzip gRPC-Web frame") from exc
        data_payloads.append(payload)
    return XaiGrpcWebFrames(
        data_payloads=data_payloads,
        grpc_status=grpc_status,
        grpc_message=grpc_message,
        truncated=truncated,
        leftover=leftover,
    )


def _timestamp_seconds(payload: bytes) -> Optional[int]:
    try:
        fields = walk_xai_protobuf_fields(payload)
    except ValueError:
        return None
    for field_number, wire_type, value in fields:
        if field_number == 1 and wire_type == 0 and isinstance(value, int):
            return value
    return None


def _parse_xai_reset_token(payload: bytes) -> Optional[XaiResetToken]:
    try:
        fields = walk_xai_protobuf_fields(payload)
    except ValueError as exc:
        raise ValueError("truncated reset token") from exc
    token_id = ""
    validity_start: Optional[int] = None
    validity_end: Optional[int] = None
    for field_number, wire_type, value in fields:
        if wire_type != 2 or not isinstance(value, (bytes, bytearray)):
            continue
        if field_number == 10:
            token_id = bytes(value).decode("utf-8", errors="replace")
        elif field_number == 20:
            validity_start = _timestamp_seconds(bytes(value))
        elif field_number == 30:
            validity_end = _timestamp_seconds(bytes(value))
    return XaiResetToken(
        token_id=token_id,
        validity_start=validity_start,
        validity_end=validity_end,
    )


def _xai_parse_result(
    *,
    outcome: str,
    grpc_status: Optional[int] = None,
    tokens: Sequence[XaiResetToken] = (),
    last_good_state_retained: bool = False,
    reason: Optional[str] = None,
    tokens_field_present: bool = False,
) -> XaiRemainingResetsParseResult:
    token_tuple = tuple(tokens)
    now_ts = int(time.time())
    unexpired_count = sum(
        1
        for token in token_tuple
        if token.token_id.strip() and token.validity_end is not None and token.validity_end > now_ts
    )
    known_zero = outcome == "zero"
    unknown = outcome == "unknown"
    auth = outcome == "auth"
    status = "ok" if outcome in {"ok", "zero"} else outcome
    auth_error: Any = None
    if auth:
        auth_error = reason or "reauthentication_required"
        last_good_state_retained = True
    elif unknown:
        last_good_state_retained = True
    return XaiRemainingResetsParseResult(
        outcome=outcome,
        grpc_status=grpc_status,
        tokens=token_tuple,
        last_good_state_retained=last_good_state_retained,
        reason=reason,
        status=status,
        known_zero=known_zero,
        tokens_field_present=tokens_field_present,
        unexpired_count=unexpired_count,
        unknown=unknown,
        auth_error=auth_error,
    )


def parse_xai_remaining_resets_grpc_web(
    body: bytes,
    headers: Optional[Mapping[str, Any]] = None,
) -> XaiRemainingResetsParseResult:
    header_status = _grpc_status_from_mapping(headers)
    try:
        frames = split_xai_grpc_web_frames(body)
    except ValueError:
        return _xai_parse_result(outcome="unknown", grpc_status=header_status)
    grpc_status = frames.grpc_status if frames.grpc_status is not None else header_status
    if frames.truncated or frames.leftover:
        return _xai_parse_result(
            outcome="unknown",
            grpc_status=grpc_status,
            reason="truncated" if frames.truncated else "leftover",
        )
    if grpc_status == 16:
        return _xai_parse_result(
            outcome="auth",
            grpc_status=16,
            reason="reauthentication_required",
        )
    if grpc_status not in (None, 0):
        return _xai_parse_result(
            outcome="unknown",
            grpc_status=grpc_status,
            reason=f"grpc_status_{grpc_status}",
        )
    payload = b"".join(frames.data_payloads)
    if not payload:
        return _xai_parse_result(
            outcome="zero",
            grpc_status=grpc_status if grpc_status is not None else 0,
        )
    try:
        fields = walk_xai_protobuf_fields(payload)
    except ValueError:
        return _xai_parse_result(outcome="unknown", grpc_status=grpc_status)
    tokens: List[XaiResetToken] = []
    tokens_field_present = False
    for field_number, wire_type, value in fields:
        if field_number != 10 or wire_type != 2 or not isinstance(value, (bytes, bytearray)):
            continue
        tokens_field_present = True
        try:
            token = _parse_xai_reset_token(bytes(value))
        except ValueError:
            return _xai_parse_result(outcome="unknown", grpc_status=grpc_status)
        if token is not None:
            tokens.append(token)
    if not tokens_field_present:
        return _xai_parse_result(outcome="unknown", grpc_status=grpc_status)
    return _xai_parse_result(
        outcome="ok",
        grpc_status=grpc_status if grpc_status is not None else 0,
        tokens=tokens,
        tokens_field_present=True,
    )


def classify_xai_remaining_resets_http_error(
    status_code: int,
    _body: bytes = b"",
) -> XaiRemainingResetsParseResult:
    if int(status_code) in {401, 403}:
        return _xai_parse_result(
            outcome="auth",
            grpc_status=16,
            reason="reauthentication_required",
        )
    return _xai_parse_result(
        outcome="unknown",
        reason=f"http_{status_code}",
    )


def classify_xai_remaining_resets_missing_auth(
    _auth_file: Optional[str] = None,
) -> XaiRemainingResetsParseResult:
    return _xai_parse_result(
        outcome="auth",
        grpc_status=16,
        reason="reauthentication_required",
    )


def should_persist_xai_reset_token_observations(
    parsed: XaiRemainingResetsParseResult,
) -> bool:
    return parsed.outcome in {"ok", "zero"}


def build_xai_reset_poll_request(
    access_token: str,
    *,
    url: Optional[str] = None,
) -> tuple[str, Dict[str, str], bytes]:
    token = str(access_token or "").strip()
    if not token:
        raise ValueError("Grok OIDC access token is required for GetRemainingResets.")
    headers = {
        "Origin": "https://grok.com",
        "Referer": "https://grok.com/?_s=usage",
        "Accept": "*/*",
        "Content-Type": "application/grpc-web+proto",
        "x-grpc-web": "1",
        "x-user-agent": "connect-es/2.1.1",
        "Authorization": f"Bearer {token}",
        "User-Agent": XAI_RESET_POLL_USER_AGENT,
    }
    return (
        str(url or DEFAULT_XAI_RESET_POLL_URL).strip() or DEFAULT_XAI_RESET_POLL_URL,
        headers,
        XAI_RESET_POLL_EMPTY_FRAME,
    )


def fetch_xai_remaining_resets(
    *,
    access_token: str,
    url: str = DEFAULT_XAI_RESET_POLL_URL,
    timeout: float = DEFAULT_XAI_RESET_POLL_HTTP_TIMEOUT_SECONDS,
    max_attempts: int = XAI_RESET_POLL_ATTEMPTS,
) -> tuple[int, Dict[str, str], bytes]:
    request_url, headers, body = build_xai_reset_poll_request(access_token, url=url)
    last_error: Optional[BaseException] = None
    attempts = max(1, int(max_attempts))
    for attempt in range(1, attempts + 1):
        request = urllib.request.Request(
            request_url,
            data=body,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                status_code = int(getattr(response, "status", None) or response.getcode() or 200)
                response_headers = {str(key): str(value) for key, value in response.headers.items()}
                return status_code, response_headers, response.read()
        except urllib.error.HTTPError as exc:
            last_error = exc
            error_body = b""
            try:
                error_body = exc.read() or b""
            except Exception:
                error_body = b""
            if int(exc.code) in {401, 403}:
                return int(exc.code), dict(getattr(exc, "headers", {}) or {}), error_body
            if attempt >= attempts or int(exc.code) in GROK_BILLING_NON_RETRYABLE_HTTP_STATUS_CODES:
                raise
        except urllib.error.URLError as exc:
            last_error = exc
            if attempt >= attempts:
                raise
        time.sleep(float(XAI_RESET_POLL_BACKOFF_SECONDS))
    if last_error is not None:
        raise last_error
    raise urllib.error.URLError("GetRemainingResets poll failed.")


def derive_xai_reset_credit_identity(token_id: str) -> str:
    return probes.derive_provider_credit_identity(
        account_hash="",
        credit_family=XAI_RESET_CREDIT_FAMILY,
        granted_at=None,
        expires_at=None,
        reset_type=None,
        provider_credit_id=token_id,
        hash_provider_credit_id=True,
    )


def _xai_account_identity_hash(user_id: Any) -> Optional[str]:
    return probes.account_identity_hash(user_id)


def _xai_unix_timestamp(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return int(value.astimezone(timezone.utc).timestamp())
    if isinstance(value, (int, float)):
        return int(value)
    if isinstance(value, str) and value.strip():
        normalized = value.strip()
        if normalized.endswith("Z"):
            normalized = normalized[:-1] + "+00:00"
        try:
            return int(datetime.fromisoformat(normalized).timestamp())
        except ValueError:
            try:
                return int(normalized)
            except ValueError:
                return None
    return None


def _xai_datetime_from_unix(value: Optional[int]) -> Optional[datetime]:
    if value is None:
        return None
    try:
        return datetime.fromtimestamp(int(value), timezone.utc)
    except (OSError, OverflowError, ValueError):
        return None


def _xai_persistable_tokens(
    parsed: XaiRemainingResetsParseResult,
    *,
    now: int,
) -> List[XaiResetToken]:
    persistable: List[XaiResetToken] = []
    seen: set[str] = set()
    for token in parsed.tokens:
        token_id = str(token.token_id or "").strip()
        if not token_id or token.validity_end is None or token.validity_end <= now:
            continue
        identity = derive_xai_reset_credit_identity(token_id)
        if identity in seen:
            continue
        seen.add(identity)
        persistable.append(token)
    return persistable


def _xai_reset_credit_row(
    *,
    token: Optional[XaiResetToken] = None,
    credit_identity: str,
    account_hash: str,
    status: str,
    now: int,
    granted_at: Any = None,
    expires_at: Any = None,
    environment: str = "dev",
) -> Dict[str, Any]:
    granted_ts = _xai_unix_timestamp(token.validity_start if token is not None else granted_at)
    expires_ts = _xai_unix_timestamp(token.validity_end if token is not None else expires_at)
    available = status == "available"
    return {
        "observed_at": _xai_datetime_from_unix(now) or datetime.now(timezone.utc),
        "environment": environment,
        "provider": XAI_RESET_CREDIT_PROVIDER,
        "account_hash": account_hash,
        "credit_family": XAI_RESET_CREDIT_FAMILY,
        "credit_type": XAI_RESET_CREDIT_TYPE,
        "credit_identity": credit_identity,
        "available_count": 1 if available else 0,
        "granted_at": _xai_datetime_from_unix(granted_ts),
        "expires_at": _xai_datetime_from_unix(expires_ts) or expires_ts,
        "status": status,
        "redeem_started_at": None,
        "redeemed_at": None,
        "redeem_status": None,
        "redeem_at": None,
        "operator_annotation": None,
        "source_url": None,
        "parser_version": XAI_RESET_CREDIT_PARSER_VERSION,
        "raw_provider_fields": {
            "parser_version": XAI_RESET_CREDIT_PARSER_VERSION,
        },
        "evidence": {
            "signals": ["xai_grok_web_remaining_resets"],
            "parser_version": XAI_RESET_CREDIT_PARSER_VERSION,
            "source_endpoint": "GetRemainingResets",
            "source_endpoint_class": "read_only_inventory",
        },
        "source": XAI_RESET_CREDIT_SOURCE,
    }


def plan_xai_reset_credit_writes(
    *,
    parse_result: XaiRemainingResetsParseResult,
    previous_rows: Sequence[Mapping[str, Any]],
    now: int,
    user_id: Optional[str] = None,
    account_hasher: Optional[Callable[[str], str]] = None,
    environment: str = "dev",
) -> List[Dict[str, Any]]:
    if parse_result.outcome not in {"ok", "zero"}:
        return []
    if account_hasher is not None and user_id:
        account_hash = str(account_hasher(user_id))
    else:
        account_hash = _xai_account_identity_hash(user_id) or ""
    writes: List[Dict[str, Any]] = []
    visible: set[str] = set()
    for token in _xai_persistable_tokens(parse_result, now=now):
        identity = derive_xai_reset_credit_identity(token.token_id)
        visible.add(identity)
        writes.append(
            _xai_reset_credit_row(
                token=token,
                credit_identity=identity,
                account_hash=account_hash,
                status="available",
                now=now,
                environment=environment,
            )
        )
    for previous in previous_rows:
        if str(previous.get("status") or "").lower() != "available":
            continue
        identity = str(previous.get("credit_identity") or "").strip()
        if not identity or identity in visible:
            continue
        expires_at = _xai_unix_timestamp(previous.get("expires_at"))
        next_status = "expired" if expires_at is not None and expires_at <= now else "used"
        writes.append(
            _xai_reset_credit_row(
                credit_identity=identity,
                account_hash=str(previous.get("account_hash") or account_hash),
                status=next_status,
                now=now,
                granted_at=previous.get("granted_at"),
                expires_at=previous.get("expires_at"),
                environment=str(previous.get("environment") or environment),
            )
        )
    return writes


def synthesize_xai_reset_token_lifecycle_observations(
    *,
    previous_observations: Sequence[Mapping[str, Any]],
    current_tokens: Sequence[Any],
    now_ts: int,
) -> List[Dict[str, Any]]:
    parsed_tokens: List[XaiResetToken] = []
    for token in current_tokens:
        if isinstance(token, XaiResetToken):
            parsed_tokens.append(token)
            continue
        if isinstance(token, Mapping):
            parsed_tokens.append(
                XaiResetToken(
                    token_id=str(token.get("token_id") or ""),
                    validity_start=_xai_unix_timestamp(token.get("validity_start")),
                    validity_end=_xai_unix_timestamp(token.get("validity_end")),
                )
            )
    parse_result = _xai_parse_result(
        outcome="ok",
        tokens=parsed_tokens,
        tokens_field_present=True,
    )
    return plan_xai_reset_credit_writes(
        parse_result=parse_result,
        previous_rows=previous_observations,
        now=now_ts,
    )


def build_xai_reset_token_observations(
    parsed: XaiRemainingResetsParseResult,
    *,
    now: Optional[int] = None,
    user_id: Optional[str] = None,
    previous_rows: Sequence[Mapping[str, Any]] = (),
    environment: str = "dev",
) -> List[Dict[str, Any]]:
    if not should_persist_xai_reset_token_observations(parsed):
        return []
    return plan_xai_reset_credit_writes(
        parse_result=parsed,
        previous_rows=previous_rows,
        now=int(time.time() if now is None else now),
        user_id=user_id,
        environment=environment,
    )


def _commit_xai_reset_credit_writes(
    writes: Sequence[Mapping[str, Any]],
    *,
    config: Optional[ProviderStatusLoopConfig] = None,
) -> int:
    rows = [dict(row) for row in writes]
    if not rows or config is None or not config.apply:
        return 0
    dsn = _resolve_dsn(config)
    return probes.insert_provider_credit_observations(
        dsn,
        rows,
        lock_timeout_ms=config.db_lock_timeout_ms,
        statement_timeout_ms=config.db_statement_timeout_ms,
    )


def _emit_xai_reset_poll_telemetry(
    *,
    outcome: str,
    last_good_state_retained: bool,
    grpc_status: Optional[int] = None,
    persisted: bool = False,
    observation_count: int = 0,
    status_code: Optional[int] = None,
    error_class: Optional[str] = None,
    error_message: Optional[str] = None,
    environment: str = "dev",
) -> Dict[str, Any]:
    payload = {
        "event": "xai_reset_poll",
        "observed_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "environment": environment,
        "outcome": outcome,
        "last_good_state_retained": last_good_state_retained,
        "grpc_status": grpc_status,
        "persisted": persisted,
        "observation_count": observation_count,
        "status_code": status_code,
        "error_class": error_class,
        "error_message": _redacted_failure_message(error_message),
    }
    sys.stdout.write(json.dumps(payload, sort_keys=True) + "\n")
    sys.stdout.flush()
    return payload


def _xai_auth_context_user_id(auth_context: Mapping[str, Any]) -> Optional[str]:
    for key in ("user_id", "account_id"):
        value = auth_context.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    identity_headers = auth_context.get("identity_headers")
    if isinstance(identity_headers, Mapping):
        for header_name in ("x-userid", "x-grok-user-id"):
            value = identity_headers.get(header_name)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return None


def _run_xai_reset_poll_once(
    config: Optional[ProviderStatusLoopConfig] = None,
    state: Optional[SidecarTaskState] = None,
) -> Optional[Dict[str, Any]]:
    del state
    enabled = bool(config.xai_reset_poll_enabled) if config is not None else xai_reset_poll_enabled()
    if not enabled:
        return None
    environment = config.environment if config is not None else "dev"
    auth_file = config.grok_oidc_auth_file if config is not None else os.getenv("AAWM_GROK_OIDC_AUTH_FILE")
    try:
        try:
            auth_context = _load_grok_billing_auth_context(auth_file)  # type: ignore[arg-type]
        except TypeError:
            auth_context = _load_grok_billing_auth_context()  # type: ignore[misc]
    except Exception:
        parsed = classify_xai_remaining_resets_missing_auth(auth_file)
        return _emit_xai_reset_poll_telemetry(
            outcome=parsed.outcome,
            last_good_state_retained=True,
            environment=environment,
            error_class="reauthentication_required",
        )
    access_token = str(auth_context.get("access_token") or "").strip()
    if not access_token:
        parsed = classify_xai_remaining_resets_missing_auth(auth_file)
        return _emit_xai_reset_poll_telemetry(
            outcome=parsed.outcome,
            last_good_state_retained=True,
            environment=environment,
            error_class="reauthentication_required",
        )
    poll_url = config.xai_reset_poll_url if config is not None else DEFAULT_XAI_RESET_POLL_URL
    timeout = (
        config.xai_reset_poll_http_timeout_seconds
        if config is not None
        else DEFAULT_XAI_RESET_POLL_HTTP_TIMEOUT_SECONDS
    )
    max_attempts = config.xai_reset_poll_max_attempts if config is not None else XAI_RESET_POLL_ATTEMPTS
    status_code, response_headers, response_body = fetch_xai_remaining_resets(
        access_token=access_token,
        url=poll_url,
        timeout=timeout,
        max_attempts=max_attempts,
    )
    if int(status_code) in {401, 403}:
        parsed = classify_xai_remaining_resets_http_error(status_code, response_body)
    else:
        parsed = parse_xai_remaining_resets_grpc_web(
            response_body,
            headers=response_headers,
        )
    writes: List[Dict[str, Any]] = []
    previous_state_load_failed = False
    if should_persist_xai_reset_token_observations(parsed):
        previous_rows: Sequence[Mapping[str, Any]] = []
        if config is not None and config.apply:
            try:
                user_id = _xai_auth_context_user_id(auth_context)
                account_hash = _xai_account_identity_hash(user_id)
                if account_hash:
                    previous_rows = probes.load_provider_credit_current_rows(
                        _resolve_dsn(config),
                        environment=config.environment,
                        provider=XAI_RESET_CREDIT_PROVIDER,
                        account_hash=account_hash,
                        credit_family=XAI_RESET_CREDIT_FAMILY,
                        source=XAI_RESET_CREDIT_SOURCE,
                        lock_timeout_ms=config.db_lock_timeout_ms,
                        statement_timeout_ms=config.db_statement_timeout_ms,
                    )
            except Exception:
                previous_state_load_failed = True
        if not previous_state_load_failed:
            writes = plan_xai_reset_credit_writes(
                parse_result=parsed,
                previous_rows=previous_rows,
                now=int(time.time()),
                user_id=_xai_auth_context_user_id(auth_context),
                environment=environment,
            )
            if writes:
                _commit_xai_reset_credit_writes(writes, config=config)
    return _emit_xai_reset_poll_telemetry(
        outcome="unknown" if previous_state_load_failed else parsed.outcome,
        last_good_state_retained=(True if previous_state_load_failed else parsed.last_good_state_retained),
        grpc_status=parsed.grpc_status,
        persisted=bool(writes) and not previous_state_load_failed,
        observation_count=0 if previous_state_load_failed else len(writes),
        status_code=status_code,
        environment=environment,
        error_class=("previous_credit_state_load_failed" if previous_state_load_failed else None),
    )


def _run_xai_reset_poll_task(
    config: Optional[ProviderStatusLoopConfig] = None,
    state: Optional[SidecarTaskState] = None,
    *,
    now_monotonic: Optional[float] = None,
) -> Any:
    async def _async_guard() -> None:
        try:
            _run_xai_reset_poll_once(config, state)
        except Exception:
            return None
        return None

    if config is None:
        return _async_guard()
    if not config.xai_reset_poll_enabled:
        return None
    if state is not None and now_monotonic is not None:
        last_attempt = state.xai_reset_poll_last_attempt_monotonic
        if last_attempt is not None and now_monotonic - last_attempt < config.xai_reset_poll_interval_seconds:
            return None
        state.xai_reset_poll_last_attempt_monotonic = now_monotonic
    try:
        return _run_xai_reset_poll_once(config, state)
    except Exception as exc:
        return _emit_xai_reset_poll_telemetry(
            outcome="unknown",
            last_good_state_retained=True,
            environment=config.environment,
            error_class=exc.__class__.__name__,
            error_message=str(exc),
        )


def poll_grok_billing(
    config: ProviderStatusLoopConfig,
    state: SidecarTaskState,
    *,
    now_monotonic: float,
) -> Optional[Dict[str, Any]]:
    return _run_grok_billing_poll_task(
        config,
        state,
        now_monotonic=now_monotonic,
    )


def poll_xai_remaining_resets(
    config: ProviderStatusLoopConfig,
    state: SidecarTaskState,
    *,
    now_monotonic: float,
) -> Any:
    return _run_xai_reset_poll_task(
        config,
        state,
        now_monotonic=now_monotonic,
    )


def iter_scheduled_provider_poll_tasks(
    config: Any,
) -> List[tuple[str, Callable[..., Any]]]:
    tasks: List[tuple[str, Callable[..., Any]]] = []
    if getattr(config, "grok_billing_poll_enabled", False):
        tasks.append(("grok_billing_poll", poll_grok_billing))
    if getattr(config, "xai_reset_poll_enabled", False):
        tasks.append(("xai_reset_poll", poll_xai_remaining_resets))
    return tasks


def run_independent_grok_polls(
    *,
    poll_grok_billing: Callable[..., Any],
    poll_xai_remaining_resets: Callable[..., Any],
) -> Dict[str, Any]:
    billing_ok = True
    resets_ok = True
    try:
        poll_grok_billing()
    except Exception:
        billing_ok = False
    try:
        poll_xai_remaining_resets()
    except Exception:
        resets_ok = False
    return {"billing_ok": billing_ok, "resets_ok": resets_ok}


def _load_grok_billing_auth_context(auth_file: Optional[str] = None) -> Dict[str, Any]:
    if not auth_file:
        auth_file, _source = _resolve_grok_sidecar_auth_file(None)
    payload = grok_oidc_refresh._read_credential_payload(Path(auth_file).expanduser())
    scope = grok_oidc_refresh._resolve_scope(None)
    credential = grok_oidc_refresh._select_credential_record(payload, scope)
    for field_name in ("access_token", "key"):
        token = credential.get(field_name)
        if isinstance(token, str) and token.strip():
            return {
                "access_token": token.strip(),
                "identity_headers": _grok_billing_identity_headers(credential),
            }
    raise ValueError("Grok OIDC auth file does not contain a usable access token for billing poll.")


def _grok_billing_identity_headers(
    credential: Mapping[str, Any],
) -> Dict[str, str]:
    headers: Dict[str, str] = {}
    missing_fields: list[str] = []
    for header_name, credential_field in GROK_BILLING_IDENTITY_HEADER_FIELDS:
        value = credential.get(credential_field)
        if isinstance(value, str) and value.strip():
            headers[header_name] = value.strip()
        elif credential_field not in missing_fields:
            missing_fields.append(credential_field)
    if missing_fields:
        joined_fields = ", ".join(sorted(missing_fields))
        raise ValueError("Grok OIDC auth file does not contain required billing identity " f"fields: {joined_fields}.")
    return headers


def _build_grok_billing_request_headers(
    config: ProviderStatusLoopConfig,
    *,
    access_token: str,
    identity_headers: Optional[Mapping[str, str]] = None,
) -> GrokBillingRequestHeaders:
    version_resolution = _resolve_grok_billing_client_version(config)
    request_id = str(uuid.uuid4())
    headers = {
        "accept": "application/json",
        "authorization": f"Bearer {access_token}",
        "content-type": "application/json",
        "user-agent": f"grok/{version_resolution.version}",
        "x-grok-client-identifier": config.grok_billing_client_identifier,
        "x-grok-client-version": version_resolution.version,
        "x-grok-req-id": request_id,
        "x-request-id": request_id,
        "x-xai-token-auth": config.grok_billing_xai_token_auth,
    }
    model_override = str(config.grok_billing_model).strip()
    if config.grok_billing_include_model_override and model_override:
        headers["x-grok-model-override"] = model_override
    if identity_headers:
        for header_name, _credential_field in GROK_BILLING_IDENTITY_HEADER_FIELDS:
            value = identity_headers.get(header_name)
            if isinstance(value, str) and value.strip():
                headers[header_name] = value.strip()
    return GrokBillingRequestHeaders(
        headers,
        version_resolution=version_resolution,
    )


def _grok_billing_request_target_summary(
    config: ProviderStatusLoopConfig,
) -> Dict[str, Any]:
    parsed_url = urlsplit(config.grok_billing_url)
    query_keys = sorted(
        {
            key
            for key, _value in parse_qsl(
                parsed_url.query,
                keep_blank_values=True,
            )
            if key
        }
    )
    return {
        "http_client": "urllib",
        "request_method": config.grok_billing_http_method,
        "billing_host": parsed_url.hostname,
        "billing_path": parsed_url.path or "/",
        "billing_query_keys": query_keys,
        "billing_query_present": bool(parsed_url.query),
        "include_model_override": config.grok_billing_include_model_override,
        "model_override_configured": bool(
            config.grok_billing_include_model_override and str(config.grok_billing_model).strip()
        ),
        "client_identifier": config.grok_billing_client_identifier,
        "x_xai_token_auth_configured": bool(config.grok_billing_xai_token_auth),
        "resolved_auth_file": config.grok_oidc_auth_file,
        "auth_file_source": config.grok_oidc_auth_file_source,
        "poll_max_attempts": max(1, config.grok_billing_poll_max_attempts),
    }


def _grok_billing_request_contract_summary(
    config: ProviderStatusLoopConfig,
    *,
    request_headers: GrokBillingRequestHeaders,
) -> Dict[str, Any]:
    target_summary = _grok_billing_request_target_summary(config)
    header_names = sorted(request_headers.keys())
    client_version = request_headers["x-grok-client-version"]
    user_agent = request_headers["user-agent"]
    version_source_metadata = request_headers.version_resolution.sanitized_metadata()
    fingerprint_payload = {
        "billing_host": target_summary["billing_host"],
        "billing_path": target_summary["billing_path"],
        "billing_query_keys": target_summary["billing_query_keys"],
        "client_identifier": config.grok_billing_client_identifier,
        "client_version": client_version,
        "header_names": header_names,
        "http_client": "urllib",
        "include_model_override": config.grok_billing_include_model_override,
        "method": config.grok_billing_http_method,
        "model_override_configured": bool(
            config.grok_billing_include_model_override and str(config.grok_billing_model).strip()
        ),
        "user_agent": user_agent,
        "x_xai_token_auth_configured": bool(config.grok_billing_xai_token_auth),
    }
    fingerprint = hashlib.sha256(
        json.dumps(fingerprint_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        **target_summary,
        "header_names": header_names,
        "client_version": client_version,
        "user_agent": user_agent,
        **version_source_metadata,
        "request_contract_fingerprint": fingerprint,
    }


def _grok_billing_poll_sleep(seconds: float) -> None:
    if seconds <= 0:
        return
    GROK_BILLING_POLL_SLEEP_FN(seconds)


def _grok_billing_http_error_hint(exc: urllib_error.HTTPError) -> Optional[str]:
    try:
        response_body = exc.read().decode("utf-8", errors="replace")
    except Exception:
        return None
    error_hint = grok_oidc_refresh._extract_oauth_error_hint(response_body)
    if error_hint:
        return error_hint
    try:
        payload = json.loads(response_body)
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    code = payload.get("code")
    if isinstance(code, str) and code.strip():
        return grok_oidc_refresh._sanitize_error_message(code.strip())
    return None


def _grok_billing_retryable_http_error(
    exc: urllib_error.HTTPError,
    *,
    error_hint: Optional[str],
) -> bool:
    status_code = exc.code
    if status_code in {401, 403, 429}:
        return False
    normalized_hint = (error_hint or "").strip().lower()
    if (
        status_code == 400
        and normalized_hint
        and any(hint in normalized_hint for hint in GROK_BILLING_RETRYABLE_ERROR_HINTS)
    ):
        return True
    if status_code in GROK_BILLING_NON_RETRYABLE_HTTP_STATUS_CODES:
        return False
    if status_code in GROK_BILLING_RETRYABLE_HTTP_STATUS_CODES:
        return True
    return False


def _grok_billing_retryable_url_error(exc: urllib_error.URLError) -> bool:
    reason = getattr(exc, "reason", None)
    if isinstance(reason, TimeoutError):
        return True
    if isinstance(reason, OSError) and getattr(reason, "errno", None) in {
        110,
        111,
        113,
    }:
        return True
    message = str(reason or exc).strip().lower()
    return any(hint in message for hint in GROK_BILLING_RETRYABLE_ERROR_HINTS)


def _grok_billing_poll_backoff_seconds(
    config: ProviderStatusLoopConfig,
    *,
    retry_count: int,
) -> float:
    if config.grok_billing_poll_retry_backoff_seconds <= 0:
        return 0.0
    return config.grok_billing_poll_retry_backoff_seconds * retry_count


def _grok_billing_poll_failure_message(
    *,
    status_code: Optional[int],
    error_hint: Optional[str],
    fallback_message: str,
) -> str:
    message = "Grok billing poll failed"
    if status_code is not None:
        message += f" with HTTP {status_code}"
    if error_hint:
        message += f" ({error_hint})"
    elif fallback_message:
        message += f" ({fallback_message})"
    return message + "."


def _fetch_grok_billing_payload(
    config: ProviderStatusLoopConfig,
) -> Dict[str, Any]:
    max_attempts = max(1, config.grok_billing_poll_max_attempts)
    attempt_count = 0
    retry_count = 0
    last_status_code: Optional[int] = None
    last_error_hint: Optional[str] = None
    last_error_message = "Grok billing poll failed."

    while attempt_count < max_attempts:
        attempt_count += 1
        request_headers: Optional[GrokBillingRequestHeaders] = None
        try:
            auth_context = _load_grok_billing_auth_context(config.grok_oidc_auth_file)
            request_headers = _build_grok_billing_request_headers(
                config,
                access_token=auth_context["access_token"],
                identity_headers=auth_context["identity_headers"],
            )
            request = urllib_request.Request(
                config.grok_billing_url,
                headers=request_headers,
                method=config.grok_billing_http_method,
            )
            with urllib_request.urlopen(
                request,
                timeout=config.grok_billing_poll_http_timeout_seconds,
            ) as response:
                status_code = getattr(response, "status", None) or response.getcode()
                response_body = response.read().decode("utf-8")
        except urllib_error.HTTPError as exc:
            last_status_code = exc.code
            last_error_hint = _grok_billing_http_error_hint(exc)
            last_error_message = _grok_billing_poll_failure_message(
                status_code=last_status_code,
                error_hint=last_error_hint,
                fallback_message="",
            )
            if attempt_count < max_attempts and _grok_billing_retryable_http_error(
                exc,
                error_hint=last_error_hint,
            ):
                retry_count += 1
                _grok_billing_poll_sleep(
                    _grok_billing_poll_backoff_seconds(
                        config,
                        retry_count=retry_count,
                    )
                )
                continue
            raise GrokBillingPollError(
                last_error_message,
                status_code=last_status_code,
                attempt_count=attempt_count,
                retry_count=retry_count,
                request_headers=request_headers,
            ) from exc
        except urllib_error.URLError as exc:
            last_status_code = None
            last_error_hint = None
            last_error_message = "Grok billing poll failed while contacting the billing endpoint."
            if attempt_count < max_attempts and _grok_billing_retryable_url_error(exc):
                retry_count += 1
                _grok_billing_poll_sleep(
                    _grok_billing_poll_backoff_seconds(
                        config,
                        retry_count=retry_count,
                    )
                )
                continue
            raise GrokBillingPollError(
                last_error_message,
                status_code=last_status_code,
                attempt_count=attempt_count,
                retry_count=retry_count,
                request_headers=request_headers,
            ) from exc

        try:
            payload = json.loads(response_body)
        except json.JSONDecodeError as exc:
            raise GrokBillingPollError(
                "Grok billing endpoint returned invalid JSON.",
                status_code=int(status_code),
                attempt_count=attempt_count,
                retry_count=retry_count,
                request_headers=request_headers,
            ) from exc
        if not isinstance(payload, dict):
            raise GrokBillingPollError(
                "Grok billing endpoint returned a non-object payload.",
                status_code=int(status_code),
                attempt_count=attempt_count,
                retry_count=retry_count,
                request_headers=request_headers,
            )
        if request_headers is None:
            raise RuntimeError("Grok billing request headers were not built for a successful attempt.")
        return {
            "status_code": int(status_code),
            "payload": payload,
            "attempt_count": attempt_count,
            "retry_count": retry_count,
            "request_headers": request_headers,
        }

    raise GrokBillingPollError(
        last_error_message,
        status_code=last_status_code,
        attempt_count=attempt_count,
        retry_count=retry_count,
    )


def _safe_float(value: Any) -> Optional[float]:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _grok_billing_quota_value(value: Any) -> Optional[float]:
    if isinstance(value, dict):
        value = value.get("val")
    return _safe_float(value)


def _parse_grok_billing_timestamp(value: Any) -> Optional[datetime]:
    if not isinstance(value, str) or not value.strip():
        return None
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _json_safe_grok_billing_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(key): _json_safe_grok_billing_value(nested)
            for key, nested in value.items()
            if str(key).lower() not in {"access_token", "authorization", "id_token", "refresh_token"}
        }
    if isinstance(value, list):
        return [_json_safe_grok_billing_value(item) for item in value[:50]]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _grok_billing_config(response_body: Dict[str, Any]) -> Dict[str, Any]:
    config = response_body.get("config")
    if isinstance(config, dict):
        return config
    return response_body


def _grok_billing_current_period(config: Dict[str, Any]) -> Dict[str, Any]:
    current_period = config.get("currentPeriod")
    return current_period if isinstance(current_period, dict) else {}


def _grok_billing_is_weekly_period(config: Dict[str, Any]) -> bool:
    current_period = _grok_billing_current_period(config)
    period_type = str(current_period.get("type") or "").strip()
    return period_type == USAGE_PERIOD_TYPE_WEEKLY


def _grok_billing_period_bounds(
    config: Dict[str, Any],
) -> tuple[Optional[datetime], Optional[datetime]]:
    current_period = _grok_billing_current_period(config)
    billing_period_start_at = _parse_grok_billing_timestamp(
        config.get("billingPeriodStart") or current_period.get("start")
    )
    billing_period_end_at = _parse_grok_billing_timestamp(config.get("billingPeriodEnd") or current_period.get("end"))
    return billing_period_start_at, billing_period_end_at


def _grok_billing_snapshot_parts(
    config: Dict[str, Any],
    *,
    base_evidence: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    if not isinstance(config, dict):
        return None

    billing_period_start_at, billing_period_end_at = _grok_billing_period_bounds(config)
    is_weekly = _grok_billing_is_weekly_period(config)
    monthly_limit = _grok_billing_quota_value(config.get("monthlyLimit"))
    used = _grok_billing_quota_value(config.get("used"))
    credit_usage_percent = _safe_float(config.get("creditUsagePercent"))

    evidence: Dict[str, Any] = dict(base_evidence or {})
    signals = list(evidence.get("signals") or [])
    if "grok_billing_payload" not in signals:
        signals.append("grok_billing_payload")
    evidence["signals"] = signals

    if monthly_limit is not None and monthly_limit > 0 and used is not None and used >= 0:
        used_percentage = max(0.0, min(100.0, (used / monthly_limit) * 100.0))
        remaining_pct = float(int(max(0.0, min(100.0, 100.0 - used_percentage)) + 0.5))
        quota_remaining = max(0.0, monthly_limit - used)
        if "grok_billing_monthly_counter" not in signals:
            signals.append("grok_billing_monthly_counter")
        return {
            "quota_key": GROK_BILLING_MONTHLY_REQUESTS_QUOTA_KEY,
            "quota_period": "monthly",
            "quota_type": "requests",
            "remaining_pct": remaining_pct,
            "quota_limit": monthly_limit,
            "quota_used": used,
            "quota_remaining": quota_remaining,
            "billing_period_start_at": billing_period_start_at,
            "billing_period_end_at": billing_period_end_at,
            "raw_provider_fields": {
                "monthlyLimit": _json_safe_grok_billing_value(config.get("monthlyLimit")),
                "used": _json_safe_grok_billing_value(config.get("used")),
                "onDemandCap": _json_safe_grok_billing_value(config.get("onDemandCap")),
                "billingPeriodStart": config.get("billingPeriodStart"),
                "billingPeriodEnd": config.get("billingPeriodEnd"),
                "quota_unit": "grok_billing_used",
                "quota_unit_interpretation": "requests",
            },
            "evidence": {
                **evidence,
                "provider_fields": [
                    "config.monthlyLimit.val",
                    "config.used.val",
                    "config.billingPeriodEnd",
                ],
                "rounding": "whole_remaining_percentage",
                "unit_note": ("Grok billing does not label used.val; observed tool traffic " "behaves request-like."),
            },
        }

    if is_weekly and credit_usage_percent is not None:
        used_percentage = max(0.0, min(100.0, credit_usage_percent))
        remaining_pct = max(0.0, min(100.0, 100.0 - used_percentage))
        for signal in (
            "grok_billing_weekly_credit",
            "grok_billing_percentage_only",
        ):
            if signal not in signals:
                signals.append(signal)
        return {
            "quota_key": GROK_BILLING_WEEKLY_CREDITS_QUOTA_KEY,
            "quota_period": "weekly",
            "quota_type": "credits",
            "remaining_pct": remaining_pct,
            "quota_limit": None,
            "quota_used": None,
            "quota_remaining": None,
            "billing_period_start_at": billing_period_start_at,
            "billing_period_end_at": billing_period_end_at,
            "raw_provider_fields": {
                "creditUsagePercent": _json_safe_grok_billing_value(config.get("creditUsagePercent")),
                "productUsage": _json_safe_grok_billing_value(config.get("productUsage")),
                "currentPeriod": _json_safe_grok_billing_value(config.get("currentPeriod")),
                "billingPeriodStart": config.get("billingPeriodStart"),
                "billingPeriodEnd": config.get("billingPeriodEnd"),
                "quota_unit": "grok_billing_credit_usage_percent",
                "quota_unit_interpretation": "percent_of_credit_quota",
            },
            "evidence": {
                **evidence,
                "provider_fields": [
                    "config.creditUsagePercent",
                    "config.productUsage",
                    "config.currentPeriod.type",
                    "config.billingPeriodEnd",
                ],
                "rounding": "none",
                "unit_note": (
                    "Grok billing provided percentage-only weekly credit usage; "
                    "absolute quota counts are intentionally left null."
                ),
            },
        }

    if is_weekly and (billing_period_start_at is not None or billing_period_end_at is not None):
        if "grok_billing_weekly_fresh_period" not in signals:
            signals.append("grok_billing_weekly_fresh_period")
        return {
            "quota_key": GROK_BILLING_WEEKLY_CREDITS_QUOTA_KEY,
            "quota_period": "weekly",
            "quota_type": "credits",
            "remaining_pct": 100.0,
            "quota_limit": None,
            "quota_used": None,
            "quota_remaining": None,
            "billing_period_start_at": billing_period_start_at,
            "billing_period_end_at": billing_period_end_at,
            "raw_provider_fields": {
                "currentPeriod": _json_safe_grok_billing_value(config.get("currentPeriod")),
                "billingPeriodStart": config.get("billingPeriodStart"),
                "billingPeriodEnd": config.get("billingPeriodEnd"),
                "quota_unit": "grok_billing_weekly_credit_fresh_period",
                "quota_unit_interpretation": "percent_of_credit_quota",
            },
            "evidence": {
                **evidence,
                "provider_fields": [
                    "config.currentPeriod.type",
                    "config.currentPeriod.start",
                    "config.currentPeriod.end",
                    "config.billingPeriodEnd",
                ],
                "rounding": "none",
                "unit_note": (
                    "Fresh weekly Grok Build credit periods omit creditUsagePercent; "
                    "remaining percent is inferred as 100% used / 0% consumed."
                ),
            },
        }

    if credit_usage_percent is not None:
        used_percentage = max(0.0, min(100.0, credit_usage_percent))
        remaining_pct = max(0.0, min(100.0, 100.0 - used_percentage))
        if "grok_billing_percentage_only" not in signals:
            signals.append("grok_billing_percentage_only")
        if "grok_billing_legacy_monthly_credit" not in signals:
            signals.append("grok_billing_legacy_monthly_credit")
        return {
            "quota_key": GROK_BILLING_MONTHLY_CREDITS_QUOTA_KEY,
            "quota_period": "monthly",
            "quota_type": "credits",
            "remaining_pct": remaining_pct,
            "quota_limit": None,
            "quota_used": None,
            "quota_remaining": None,
            "billing_period_start_at": billing_period_start_at,
            "billing_period_end_at": billing_period_end_at,
            "raw_provider_fields": {
                "creditUsagePercent": _json_safe_grok_billing_value(config.get("creditUsagePercent")),
                "productUsage": _json_safe_grok_billing_value(config.get("productUsage")),
                "billingPeriodStart": config.get("billingPeriodStart"),
                "billingPeriodEnd": config.get("billingPeriodEnd"),
                "quota_unit": "grok_billing_credit_usage_percent",
                "quota_unit_interpretation": "percent_of_credit_quota",
            },
            "evidence": {
                **evidence,
                "provider_fields": [
                    "config.creditUsagePercent",
                    "config.productUsage",
                    "config.billingPeriodEnd",
                ],
                "rounding": "none",
                "unit_note": (
                    "Grok billing provided percentage-only credit usage; "
                    "absolute quota counts are intentionally left null."
                ),
            },
        }

    return None


def _grok_billing_sidecar_request_contract_evidence(
    config: ProviderStatusLoopConfig,
    *,
    request_headers: GrokBillingRequestHeaders,
) -> Dict[str, Any]:
    summary = _grok_billing_request_contract_summary(
        config,
        request_headers=request_headers,
    )
    evidence: Dict[str, Any] = {
        "request_contract_fingerprint": summary["request_contract_fingerprint"],
        "request_contract_source": "grok_billing_sidecar_poll",
    }
    for summary_key, evidence_key in (
        ("http_client", "request_contract_http_client"),
        ("request_method", "request_contract_method"),
        ("billing_host", "request_contract_target_host"),
        ("billing_path", "request_contract_target_path"),
        ("billing_query_keys", "request_contract_query_keys"),
        ("header_names", "request_contract_header_names"),
        ("client_identifier", "request_contract_client_identifier"),
        ("client_version", "request_contract_client_version"),
        ("user_agent", "request_contract_user_agent"),
        ("client_version_source", "request_contract_client_version_source"),
        (
            "client_version_cache_source",
            "request_contract_client_version_cache_source",
        ),
        (
            "client_version_cache_path_class",
            "request_contract_client_version_cache_path_class",
        ),
    ):
        value = summary.get(summary_key)
        if value is not None and value != "" and value != []:
            evidence[evidence_key] = value
    for summary_key, evidence_key in (
        ("billing_query_present", "request_contract_query_present"),
        ("include_model_override", "request_contract_include_model_override"),
        ("model_override_configured", "request_contract_model_override_configured"),
        ("x_xai_token_auth_configured", "request_contract_x_xai_token_auth_configured"),
    ):
        value = summary.get(summary_key)
        if value is not None:
            evidence[evidence_key] = value
    return evidence


def _build_grok_billing_rate_limit_payload(
    config: ProviderStatusLoopConfig,
    *,
    observed_at: datetime,
    response_body: Dict[str, Any],
    request_headers: GrokBillingRequestHeaders,
) -> tuple[Any, ...]:
    billing_config = _grok_billing_config(response_body)
    snapshot = _grok_billing_snapshot_parts(
        billing_config,
        base_evidence=_grok_billing_sidecar_request_contract_evidence(
            config,
            request_headers=request_headers,
        ),
    )
    if snapshot is None:
        raise ValueError("Grok billing payload did not include absolute or percentage quota fields.")

    evidence = dict(snapshot["evidence"])
    signals = evidence.setdefault("signals", [])
    if "grok_billing_sidecar_request_contract" not in signals:
        signals.append("grok_billing_sidecar_request_contract")

    billing_period_start_at = snapshot["billing_period_start_at"]
    billing_period_end_at = snapshot["billing_period_end_at"]

    return (
        observed_at,
        "grok-build",
        request_headers["x-grok-client-version"],
        None,
        "xai",
        config.grok_billing_model,
        snapshot["quota_key"],
        snapshot["quota_period"],
        snapshot["quota_type"],
        billing_period_end_at,
        snapshot["remaining_pct"],
        snapshot["quota_limit"],
        snapshot["quota_used"],
        snapshot["quota_remaining"],
        billing_period_start_at,
        billing_period_end_at,
        json.dumps(snapshot["raw_provider_fields"], sort_keys=True),
        json.dumps(evidence, sort_keys=True),
        "grok_billing",
        None,
        None,
        f"grok-billing-poll-{observed_at.strftime('%Y%m%d%H%M%S')}",
    )


def _persist_grok_billing_observations(
    config: ProviderStatusLoopConfig,
    *,
    observed_at: datetime,
    response_body: Dict[str, Any],
    request_headers: GrokBillingRequestHeaders,
) -> tuple[int, int]:
    payload = _build_grok_billing_rate_limit_payload(
        config,
        observed_at=observed_at,
        response_body=response_body,
        request_headers=request_headers,
    )
    dsn = _resolve_dsn(config)
    try:
        with probes.psycopg.connect(dsn) as conn:
            try:
                with conn.cursor() as cur:
                    _set_grok_billing_database_timeouts(
                        cur,
                        lock_timeout_ms=config.db_lock_timeout_ms,
                        statement_timeout_ms=config.db_statement_timeout_ms,
                    )
                    cur.execute(GROK_BILLING_RATE_LIMIT_INSERT_SQL, payload)
                    inserted_count = max(0, cur.rowcount)
            except (
                probes.psycopg.errors.LockNotAvailable,
                probes.psycopg.errors.QueryCanceled,
            ) as exc:
                conn.rollback()
                raise probes.ProviderStatusDatabaseWriteSkipped(
                    error_class=exc.__class__.__name__,
                    message=str(exc),
                ) from exc
    except probes.ProviderStatusDatabaseWriteSkipped:
        raise
    return 1, inserted_count


def _set_grok_billing_database_timeouts(
    cur: Any,
    *,
    lock_timeout_ms: int,
    statement_timeout_ms: int,
) -> None:
    cur.execute(
        "SELECT set_config('application_name', %s, false)",
        (f"{probes._provider_status_db_application_name()}-grok-billing",),
    )
    cur.execute("SELECT set_config('lock_timeout', %s, true)", (f"{lock_timeout_ms}ms",))
    cur.execute(
        "SELECT set_config('statement_timeout', %s, true)",
        (f"{statement_timeout_ms}ms",),
    )


def _set_observability_anomaly_scan_database_timeouts(
    cur: Any,
    *,
    lock_timeout_ms: int,
    statement_timeout_ms: int,
) -> None:
    cur.execute(
        "SELECT set_config('application_name', %s, false)",
        (f"{probes._provider_status_db_application_name()}-anomaly-scan",),
    )
    cur.execute("SELECT set_config('lock_timeout', %s, true)", (f"{lock_timeout_ms}ms",))
    cur.execute(
        "SELECT set_config('statement_timeout', %s, true)",
        (f"{statement_timeout_ms}ms",),
    )
    cur.execute("SELECT set_config('jit', 'off', true)")


def _rows_as_dicts(cur: Any) -> list[Dict[str, Any]]:
    columns = []
    for column in cur.description or ():
        name = getattr(column, "name", None)
        if name is None:
            name = column[0]
        columns.append(name)
    return [dict(zip(columns, row)) for row in cur.fetchall()]


def _collect_observability_anomalies(
    config: ProviderStatusLoopConfig,
) -> list[Dict[str, Any]]:
    dsn = _resolve_dsn(config)
    lookback_hours = config.observability_anomaly_scan_lookback_hours
    sample_limit = OBSERVABILITY_ANOMALY_SAMPLE_LIMIT
    anomalies: list[Dict[str, Any]] = []
    try:
        with probes.psycopg.connect(dsn) as conn:
            try:
                with conn.cursor() as cur:
                    _set_observability_anomaly_scan_database_timeouts(
                        cur,
                        lock_timeout_ms=config.db_lock_timeout_ms,
                        statement_timeout_ms=(config.observability_anomaly_scan_statement_timeout_ms),
                    )
                    cur.execute(
                        OBSERVABILITY_SESSION_HISTORY_ANOMALY_SQL,
                        (
                            lookback_hours,
                            lookback_hours,
                            OBSERVABILITY_NULL_REPOSITORY_CLUSTER_MIN_ROWS,
                            sample_limit,
                        ),
                    )
                    anomalies.extend(_rows_as_dicts(cur))
                    cur.execute(
                        OBSERVABILITY_RATE_LIMIT_ANOMALY_SQL,
                        (lookback_hours, lookback_hours, sample_limit),
                    )
                    anomalies.extend(_rows_as_dicts(cur))
            except (
                probes.psycopg.errors.LockNotAvailable,
                probes.psycopg.errors.QueryCanceled,
            ) as exc:
                conn.rollback()
                raise probes.ProviderStatusDatabaseWriteSkipped(
                    error_class=exc.__class__.__name__,
                    message=str(exc),
                ) from exc
    except probes.ProviderStatusDatabaseWriteSkipped:
        raise

    return [
        {
            **anomaly,
            "row_count": int(anomaly.get("row_count") or 0),
            "examples": anomaly.get("examples") or [],
        }
        for anomaly in anomalies
        if int(anomaly.get("row_count") or 0) > 0
    ]


def _observability_anomaly_error_log_path(
    config: ProviderStatusLoopConfig,
) -> Path:
    directory = Path(config.observability_anomaly_scan_error_log_dir).expanduser()
    environment = re.sub(
        r"[^A-Za-z0-9_.-]+",
        "_",
        (config.environment or "unknown").strip() or "unknown",
    )
    return directory / f"{environment}-error.jsonl"


def _parse_error_log_non_negative_int_env(name: str) -> Optional[int]:
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    try:
        value = int(raw, 10)
    except ValueError:
        return None
    if value < 0:
        return None
    return value


def _parse_error_log_file_mode_env() -> Optional[int]:
    raw = os.getenv("LITELLM_AAWM_ERROR_LOG_FILE_MODE", "").strip()
    if not raw:
        return None
    try:
        mode = int(raw, 8)
    except ValueError:
        return None
    if mode < 0 or mode > 0o777:
        return None
    return mode


def _normalize_error_log_file_metadata(path: Path) -> None:
    """Best-effort host bind-mount ownership repair for sidecar JSONL intake."""
    try:
        parent_stat = path.parent.stat()
        uid_raw = os.getenv("LITELLM_AAWM_ERROR_LOG_FILE_UID", "").strip()
        gid_raw = os.getenv("LITELLM_AAWM_ERROR_LOG_FILE_GID", "").strip()
        target_uid = (
            _parse_error_log_non_negative_int_env("LITELLM_AAWM_ERROR_LOG_FILE_UID") if uid_raw else parent_stat.st_uid
        )
        target_gid = (
            _parse_error_log_non_negative_int_env("LITELLM_AAWM_ERROR_LOG_FILE_GID") if gid_raw else parent_stat.st_gid
        )
        current_stat = path.stat()
        if (
            target_uid is not None
            and target_gid is not None
            and (current_stat.st_uid, current_stat.st_gid) != (target_uid, target_gid)
            and hasattr(os, "chown")
        ):
            try:
                os.chown(path, target_uid, target_gid)
            except OSError:
                pass

        target_mode = _parse_error_log_file_mode_env()
        if target_mode is not None and (current_stat.st_mode & 0o777) != target_mode:
            try:
                os.chmod(path, target_mode)
            except OSError:
                pass
    except Exception:
        # The anomaly scan should never fail because local intake repair failed.
        return


def _build_observability_anomaly_error_record(
    config: ProviderStatusLoopConfig,
    *,
    observed_at: datetime,
    anomaly: Mapping[str, Any],
) -> Dict[str, Any]:
    anomaly_class = str(anomaly.get("anomaly_class") or "observability_anomaly")
    row_count = int(anomaly.get("row_count") or 0)
    expected = str(anomaly.get("expected") or "observability data should be consistent")
    return {
        "event": "aawm_observability_anomaly",
        "observed_at": observed_at.isoformat().replace("+00:00", "Z"),
        "environment": config.environment,
        "error_class": "ObservabilityAnomaly",
        "error_message": (
            f"{anomaly_class}: {row_count} recent row(s) violated "
            "session-history or rate-limit telemetry expectations"
        ),
        "anomaly_class": anomaly_class,
        "anomaly_source": "provider_status_observations_sidecar",
        "lookback_hours": config.observability_anomaly_scan_lookback_hours,
        "row_count": row_count,
        "expected": expected,
        "examples": anomaly.get("examples") or [],
        "recommended_todo": (
            "Investigate the underlying telemetry mapping or persistence path, "
            "add/update the matching .analysis/todo.md item, verify healthy data, "
            "then remove or archive this error intake file."
        ),
        "cleanup_requirement": (
            "Clean up this environment error JSONL after the anomaly is resolved " "and represented in completed notes."
        ),
    }


def _observability_anomaly_error_log_max_bytes() -> int:
    """Max bytes for the active shared anomaly intake file before append refusal."""
    raw = os.getenv("LITELLM_AAWM_ERROR_LOG_MAX_BYTES", "").strip()
    if not raw:
        return DEFAULT_OBSERVABILITY_ANOMALY_ERROR_LOG_MAX_BYTES
    try:
        value = int(raw, 10)
    except ValueError:
        return DEFAULT_OBSERVABILITY_ANOMALY_ERROR_LOG_MAX_BYTES
    return value if value > 0 else DEFAULT_OBSERVABILITY_ANOMALY_ERROR_LOG_MAX_BYTES


def _encode_observability_anomaly_error_line(record: Mapping[str, Any]) -> str:
    return (
        json.dumps(
            _json_safe_grok_billing_value(record),
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    )


def _observability_anomaly_identity_key(
    record: Mapping[str, Any],
) -> Optional[tuple[Any, ...]]:
    """Stable identity for sidecar anomaly rows that may be standing.

    Recurring scans for the same anomaly_class + environment should not append
    unbounded hourly duplicates. Unrelated / non-anomaly rows return None so
    they are never treated as standing anomaly identities.
    """
    if str(record.get("event") or "") != "aawm_observability_anomaly":
        return None
    anomaly_class = str(record.get("anomaly_class") or "").strip()
    if not anomaly_class:
        return None
    environment = str(record.get("environment") or "").strip() or "unknown"
    anomaly_source = str(record.get("anomaly_source") or "").strip() or "provider_status_observations_sidecar"
    return (environment, anomaly_source, anomaly_class)


def _observability_anomaly_example_identity(example: Any) -> tuple[Any, ...]:
    if not isinstance(example, Mapping):
        return ("raw", repr(example))
    preferred_keys = (
        "row_id",
        "id",
        "session_id",
        "trace_id",
        "litellm_call_id",
        "model",
        "client_name",
        "provider",
        "quota_key",
    )
    parts: list[Any] = []
    for key in preferred_keys:
        if key in example and example.get(key) is not None:
            parts.append((key, example.get(key)))
    if parts:
        return tuple(parts)
    try:
        return (
            "json",
            json.dumps(
                _json_safe_grok_billing_value(example),
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            ),
        )
    except Exception:
        return ("repr", repr(example))


def _observability_anomaly_content_signature(
    record: Mapping[str, Any],
) -> tuple[Any, ...]:
    examples = record.get("examples") or []
    if not isinstance(examples, Sequence) or isinstance(examples, (str, bytes)):
        example_ids: tuple[Any, ...] = ()
    else:
        example_ids = tuple(_observability_anomaly_example_identity(example) for example in examples)
    return (
        int(record.get("row_count") or 0),
        str(record.get("expected") or ""),
        float(record.get("lookback_hours") or 0.0),
        example_ids,
    )


def _read_error_log_jsonl_records(path: Path) -> list[Dict[str, Any]]:
    """Read-only parse of shared intake. Never used to rewrite the active file."""
    if not path.exists():
        return []
    records: list[Dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    records.append(
                        {
                            "event": "aawm_error_log_malformed_line",
                            "raw_text": line[:2048],
                        }
                    )
                    continue
                if isinstance(payload, dict):
                    records.append(payload)
                else:
                    records.append(
                        {
                            "event": "aawm_error_log_non_object_line",
                            "raw_payload": payload,
                        }
                    )
    except OSError:
        return []
    return records


def _latest_observability_anomaly_records_by_identity(
    existing_records: Sequence[Mapping[str, Any]],
) -> Dict[tuple[Any, ...], Dict[str, Any]]:
    """Map anomaly identity -> latest prior row (read-only index over shared JSONL)."""
    latest: Dict[tuple[Any, ...], Dict[str, Any]] = {}
    for record in existing_records:
        key = _observability_anomaly_identity_key(record)
        if key is None:
            continue
        latest[key] = dict(record)
    return latest


def _select_observability_anomaly_records_to_append(
    existing_records: Sequence[Mapping[str, Any]],
    *,
    new_records: Sequence[Mapping[str, Any]],
) -> list[Dict[str, Any]]:
    """Choose append-only anomaly rows without rewriting shared intake.

    Standing identical anomalies (same identity + content signature as the
    latest prior row for that identity) are skipped. Material changes and new
    identities are returned for O_APPEND. Unrelated non-anomaly rows are never
    modified; this function only decides what new lines to append.
    """
    latest_by_key = _latest_observability_anomaly_records_by_identity(existing_records)
    to_append: list[Dict[str, Any]] = []
    for new_record in new_records:
        payload = dict(new_record)
        key = _observability_anomaly_identity_key(payload)
        if key is None:
            # Non-identity rows from this writer are still append-only.
            to_append.append(payload)
            continue
        existing = latest_by_key.get(key)
        if existing is not None and (
            _observability_anomaly_content_signature(existing) == _observability_anomaly_content_signature(payload)
        ):
            continue
        to_append.append(payload)
        latest_by_key[key] = payload
    return to_append


def _error_log_path_size_bytes(path: Path) -> int:
    try:
        if path.exists():
            return int(path.stat().st_size)
    except OSError:
        return 0
    return 0


def _append_error_log_jsonl_lines(path: Path, lines: Sequence[str]) -> None:
    """Append UTF-8 JSONL lines with O_APPEND so concurrent writers cannot clobber.

    This path never truncates, rewrites, renames, or unlinks the shared active
    intake file. Ownership/mode repair runs after a successful append only.
    """
    if not lines:
        return
    payload = "".join(lines).encode("utf-8")
    if not payload:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_APPEND | os.O_CREAT | os.O_WRONLY
    fd = os.open(path, flags, 0o644)
    try:
        # Single write of the full batch; O_APPEND seeks to EOF per write on Linux.
        os.write(fd, payload)
        try:
            os.fsync(fd)
        except OSError:
            pass
    finally:
        os.close(fd)
    _normalize_error_log_file_metadata(path)


def _write_observability_anomaly_error_records(
    config: ProviderStatusLoopConfig,
    *,
    observed_at: datetime,
    anomalies: Sequence[Mapping[str, Any]],
) -> tuple[int, Path]:
    """Append anomaly intake with standing dedupe + projected-size backpressure.

    Concurrency / retention contract (RR-089):
    - The shared ``<environment>-error.jsonl`` file is append-only for this
      writer. It is never rewritten via temp+``os.replace``, rotated, truncated,
      or unlinked by the sidecar (including when backup-count-style envs are 0).
    - Generic / terminal AAWM JSONL writers that also append to the same path
      therefore cannot lose rows to a read/merge/replace race from this path.
    - Standing anomalies (same class/environment + same content signature as the
      latest prior row for that identity) are not re-appended every scan.
    - Material changes append a fresh durable row (prior rows remain until
      operator cleanup of the intake file).
    - Unrelated non-anomaly JSONL records are preserved because the active file
      is never rewritten or deleted here.
    - Growth is bounded by refusing appends whose projected size would exceed
      ``LITELLM_AAWM_ERROR_LOG_MAX_BYTES``; refusal leaves existing unresolved
      intake untouched.
    """
    path = _observability_anomaly_error_log_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)

    new_records = [
        _build_observability_anomaly_error_record(
            config,
            observed_at=observed_at,
            anomaly=anomaly,
        )
        for anomaly in anomalies
    ]
    if not new_records:
        return 0, path

    existing_records = _read_error_log_jsonl_records(path)
    to_append = _select_observability_anomaly_records_to_append(
        existing_records,
        new_records=new_records,
    )
    if not to_append:
        if path.exists():
            _normalize_error_log_file_metadata(path)
        return 0, path

    encoded_lines = [_encode_observability_anomaly_error_line(record) for record in to_append]
    pending_bytes = sum(len(line.encode("utf-8")) for line in encoded_lines)
    current_bytes = _error_log_path_size_bytes(path)
    max_bytes = _observability_anomaly_error_log_max_bytes()
    if current_bytes + pending_bytes > max_bytes:
        # Refuse rather than rewrite/rotate/delete shared unresolved intake.
        if path.exists():
            _normalize_error_log_file_metadata(path)
        return 0, path

    _append_error_log_jsonl_lines(path, encoded_lines)
    return len(to_append), path


def _build_grok_billing_observations_for_dry_run(
    config: ProviderStatusLoopConfig,
    *,
    observed_at: datetime,
    response_body: Dict[str, Any],
    request_headers: GrokBillingRequestHeaders,
) -> int:
    _build_grok_billing_rate_limit_payload(
        config,
        observed_at=observed_at,
        response_body=response_body,
        request_headers=request_headers,
    )
    return 1


def _normalize_scheduler_wall_now(now_wall: Optional[datetime]) -> datetime:
    value = now_wall or datetime.now(timezone.utc)
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _scheduler_timestamp(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _inspect_oauth_refresh_eligibility(
    inspector: Callable[..., Mapping[str, Any]],
    *,
    wall_now: datetime,
    inspector_kwargs: Optional[Mapping[str, Any]] = None,
    fallback_poll_interval_seconds: float = 300.0,
) -> Dict[str, Any]:
    try:
        return dict(
            inspector(
                now=lambda: wall_now,
                **dict(inspector_kwargs or {}),
            )
        )
    except Exception as exc:
        return {
            "eligibility_checked_at": _scheduler_timestamp(wall_now),
            "expires_at": None,
            "refresh_due_at": None,
            "next_refresh_check_at": _scheduler_timestamp(
                wall_now + timedelta(seconds=max(1.0, fallback_poll_interval_seconds))
            ),
            "eligible": True,
            "credential_health": "malformed",
            "usable": False,
            "error_class": exc.__class__.__name__,
            "error_message": _redacted_failure_message(str(exc)),
        }


def _merge_oauth_refresh_eligibility(
    pre: Mapping[str, Any],
    post: Mapping[str, Any],
    *,
    wall_now: datetime,
    operation_summary: Optional[Mapping[str, Any]] = None,
    cadence_seconds: float = 300.0,
    buffer_seconds: Optional[float] = None,
    threshold_seconds: Optional[float] = None,
) -> Dict[str, Any]:
    merged = dict(post)
    if merged.get("credential_identity") in {None, ""} and pre.get("credential_identity") not in {None, ""}:
        merged["credential_identity"] = pre.get("credential_identity")
    if merged.get("credential_generation") in {None, ""} and pre.get("credential_generation") not in {None, ""}:
        merged["credential_generation"] = pre.get("credential_generation")
    effective_threshold_seconds = post.get("refresh_threshold_seconds")
    if effective_threshold_seconds is None:
        effective_threshold_seconds = pre.get("refresh_threshold_seconds")
    if effective_threshold_seconds is None:
        effective_threshold_seconds = threshold_seconds
    if effective_threshold_seconds is not None:
        merged["refresh_threshold_seconds"] = effective_threshold_seconds
    summary_expires_at = _parse_sidecar_timestamp((operation_summary or {}).get("expires_at"))
    known_expires_at = (
        _parse_sidecar_timestamp(merged.get("expires_at"))
        or summary_expires_at
        or _parse_sidecar_timestamp(pre.get("expires_at"))
    )
    retry_at = wall_now + timedelta(seconds=max(1.0, cadence_seconds))
    retry_deadline = known_expires_at - timedelta(seconds=1) if known_expires_at is not None else None
    if retry_deadline is not None and wall_now < retry_deadline <= retry_at:
        retry_at = retry_deadline
    if post.get("error_class") and summary_expires_at is not None:
        merged["expires_at"] = _scheduler_timestamp(summary_expires_at)
        merged["credential_health"] = "expired" if summary_expires_at <= wall_now else "fresh"
        merged["usable"] = summary_expires_at > wall_now
        window_seconds = effective_threshold_seconds if effective_threshold_seconds is not None else buffer_seconds
        if window_seconds is not None:
            due_at = summary_expires_at - timedelta(seconds=max(0, window_seconds))
            merged["refresh_due_at"] = _scheduler_timestamp(due_at)
            merged["eligible"] = wall_now >= due_at
        merged["next_refresh_check_at"] = _scheduler_timestamp(retry_at)
    elif operation_summary and operation_summary.get("error_class"):
        # A token-endpoint failure with a successful post-read must still
        # schedule the next bounded retry independently of the outer cycle.
        # The post-read remains authoritative for expiry and eligibility.
        if merged.get("eligible") or not merged.get("expires_at"):
            merged["next_refresh_check_at"] = _scheduler_timestamp(retry_at)
    # A transient post-call read failure must not erase the last known expiry
    # or deadline. The next outer cycle rereads the pathname again.
    if post.get("error_class") and not post.get("expires_at"):
        for key in (
            "expires_at",
            "refresh_due_at",
            "next_refresh_check_at",
            "usable",
            "credential_health",
            "issued_lifetime_seconds",
            "refresh_threshold_seconds",
            "refresh_threshold_source",
            "refresh_threshold_degraded",
            "credential_identity",
            "credential_generation",
        ):
            if pre.get(key) is not None:
                merged[key] = pre[key]
            elif (
                key
                in {
                    "issued_lifetime_seconds",
                    "refresh_threshold_source",
                    "refresh_threshold_degraded",
                }
                and key in pre
            ):
                merged[key] = pre[key]
        if merged.get("refresh_due_at"):
            due_at = _parse_sidecar_timestamp(merged["refresh_due_at"])
            merged["eligible"] = due_at is None or wall_now >= due_at
    return merged


def _oauth_refresh_result_class(
    eligibility: Mapping[str, Any],
    *,
    wall_now: datetime,
    actual_attempt_count: int,
    operation_error_class: Optional[str],
    prior_result_class: Optional[str],
    preserve_failure_when_not_due: bool = False,
) -> str:
    if preserve_failure_when_not_due:
        if operation_error_class:
            return "refresh_failed"
        if actual_attempt_count == 0 and prior_result_class == "refresh_failed":
            return "refresh_failed"
    expires_at = _parse_sidecar_timestamp(eligibility.get("expires_at"))
    if expires_at is not None and expires_at <= wall_now:
        return "expired"
    eligible = bool(eligibility.get("eligible")) or not eligibility.get("expires_at")
    if not eligible:
        return "refresh_not_due"
    if operation_error_class:
        return "refresh_failed"
    if actual_attempt_count == 0 and prior_result_class == "refresh_failed":
        return "refresh_failed"
    return "refresh_due"


def _refresh_summary_reports_success(
    summary: Mapping[str, Any],
) -> bool:
    return bool(not summary.get("error_class") and (summary.get("refreshed") or summary.get("skipped")))


def _effective_oauth_credential_health(
    eligibility: Mapping[str, Any],
    *,
    result_class: str,
    operation_summary: Optional[Mapping[str, Any]] = None,
) -> Optional[str]:
    """Project scheduling state into the existing health vocabulary."""
    if (
        operation_summary is not None
        and _refresh_summary_reports_success(operation_summary)
        and operation_summary.get("health_status") in {"fresh", "degraded", "malformed"}
    ):
        return str(operation_summary["health_status"])
    if result_class == "expired":
        return "expired"
    inspected_health = _redacted_summary_field(eligibility.get("credential_health"))
    if inspected_health in {"malformed", "degraded", "revoked"}:
        return inspected_health
    if result_class in {"refresh_due", "refresh_failed"}:
        return "degraded"
    if result_class == "refresh_not_due":
        return "fresh"
    return inspected_health


def _oauth_refresh_schedule_evidence(
    *,
    schedule: OAuthRefreshScheduleState,
    pre: Mapping[str, Any],
    final: Mapping[str, Any],
    pre_result_class: str,
    result_class: str,
    actual_attempt_count: int,
    eligibility_cadence_seconds: float,
    attempt_interval_seconds: float,
    buffer_seconds: Optional[float] = None,
    threshold_seconds: Optional[float] = None,
    credential_health: Optional[str] = None,
    terminal_refresh_blocked: bool = False,
    resolved_credential_identity: Optional[str] = None,
    resolved_credential_generation: Optional[str] = None,
) -> Dict[str, Any]:
    effective_threshold_seconds = final.get("refresh_threshold_seconds")
    if effective_threshold_seconds is None:
        effective_threshold_seconds = pre.get("refresh_threshold_seconds")
    if effective_threshold_seconds is None:
        effective_threshold_seconds = threshold_seconds
    return {
        "pre_refresh_result_class": pre_result_class,
        "refresh_result_class": result_class,
        "eligibility_checked_at": final.get("eligibility_checked_at"),
        "pre_eligibility_checked_at": pre.get("eligibility_checked_at"),
        "pre_expires_at": pre.get("expires_at"),
        "expires_at": final.get("expires_at"),
        "refresh_due_at": final.get("refresh_due_at"),
        "pre_refresh_due_at": pre.get("refresh_due_at"),
        "next_refresh_check_at": final.get("next_refresh_check_at"),
        "last_actual_attempt_at": schedule.last_actual_attempt_at,
        "actual_attempted": actual_attempt_count > 0,
        "actual_attempt_count": actual_attempt_count,
        "actual_attempt_count_total": schedule.actual_attempt_count,
        "eligibility_cadence_seconds": eligibility_cadence_seconds,
        "refresh_attempt_interval_seconds": attempt_interval_seconds,
        "refresh_buffer_seconds": buffer_seconds,
        "refresh_threshold_seconds": effective_threshold_seconds,
        "credential_identity": resolved_credential_identity
        or final.get("credential_identity")
        or pre.get("credential_identity")
        or schedule.credential_identity,
        "credential_generation": resolved_credential_generation
        or final.get("credential_generation")
        or pre.get("credential_generation")
        or schedule.credential_generation,
        "structurally_valid": final.get("structurally_valid")
        if final.get("structurally_valid") is not None
        else pre.get("structurally_valid"),
        "access_available": final.get("access_available")
        if final.get("access_available") is not None
        else pre.get("access_available"),
        "refresh_possible": final.get("refresh_possible")
        if final.get("refresh_possible") is not None
        else pre.get("refresh_possible"),
        "route_usable": final.get("route_usable") if final.get("route_usable") is not None else pre.get("route_usable"),
        "route_unusable": final.get("route_unusable")
        if final.get("route_unusable") is not None
        else pre.get("route_unusable"),
        "refresh_due": final.get("refresh_due") if final.get("refresh_due") is not None else pre.get("refresh_due"),
        "expiry_available": final.get("expiry_available")
        if final.get("expiry_available") is not None
        else pre.get("expiry_available"),
        "terminal_unrefreshable": final.get("terminal_unrefreshable")
        if final.get("terminal_unrefreshable") is not None
        else pre.get("terminal_unrefreshable"),
        "lifecycle_state": final.get("lifecycle_state")
        if final.get("lifecycle_state") is not None
        else pre.get("lifecycle_state"),
        "route_unusable_reason": (
            final.get("route_unusable_reason") if "route_unusable_reason" in final else pre.get("route_unusable_reason")
        ),
        "route_unusable_at": final.get("route_unusable_at")
        if final.get("route_unusable_at") is not None
        else pre.get("route_unusable_at"),
        "route_safety_buffer_seconds": final.get("route_safety_buffer_seconds")
        if final.get("route_safety_buffer_seconds") is not None
        else pre.get("route_safety_buffer_seconds"),
        "credential_health": credential_health if credential_health is not None else final.get("credential_health"),
        "usable": final.get("usable"),
        "scheduler_error_class": schedule.last_error_class,
        "scheduler_error_message": schedule.last_error_message,
        "last_result_class": schedule.last_result_class,
        "terminal_refresh_blocked": terminal_refresh_blocked,
        "terminal_refresh_error_class": schedule.terminal_refresh_error_class,
    }


def _oauth_refresh_retry_throttled(
    last_attempt_monotonic: Optional[float],
    *,
    now_monotonic: float,
    attempt_interval_seconds: float,
) -> bool:
    return (
        last_attempt_monotonic is not None
        and now_monotonic >= last_attempt_monotonic
        and now_monotonic - last_attempt_monotonic < attempt_interval_seconds
    )


def _oauth_terminal_refresh_error_class(error_class: Optional[str]) -> Optional[str]:
    cleaned = _redacted_summary_field(error_class)
    if cleaned in _OAUTH_TERMINAL_REFRESH_ERROR_CLASSES:
        return cleaned
    return None


def _oauth_refresh_identity(eligibility: Mapping[str, Any]) -> Optional[str]:
    identity = eligibility.get("credential_identity")
    if isinstance(identity, str) and identity.strip():
        return identity.strip()
    return None


def _oauth_refresh_generation(eligibility: Mapping[str, Any]) -> Optional[str]:
    generation = eligibility.get("credential_generation")
    if isinstance(generation, str) and generation.strip():
        return generation.strip()
    return None


def _oauth_refresh_generation_key(
    eligibility: Mapping[str, Any],
) -> Optional[str]:
    return _oauth_refresh_generation(eligibility) or _oauth_refresh_identity(eligibility)


def _oauth_refresh_failure_remains_authoritative(
    schedule: OAuthRefreshScheduleState,
) -> bool:
    return bool(
        schedule.last_result_class == "refresh_failed"
        or schedule.last_error_class
        or schedule.terminal_refresh_error_class
    )


def _clear_oauth_refresh_failure_on_usable_identity_change(
    schedule: OAuthRefreshScheduleState,
    eligibility: Mapping[str, Any],
) -> bool:
    candidate_identity = _oauth_refresh_identity(eligibility)
    candidate_generation = _oauth_refresh_generation(eligibility)
    if (
        not _oauth_refresh_failure_remains_authoritative(schedule)
        or schedule.credential_identity is None
        or candidate_identity is None
        or candidate_identity != schedule.credential_identity
        or schedule.credential_generation is None
        or candidate_generation is None
        or candidate_generation == schedule.credential_generation
        or not eligibility.get("usable")
    ):
        return False
    schedule.last_result_class = None
    schedule.last_error_class = None
    schedule.last_error_message = None
    schedule.terminal_refresh_error_class = None
    schedule.terminal_refresh_identity = None
    schedule.credential_identity = candidate_identity or schedule.credential_identity
    schedule.credential_generation = candidate_generation
    schedule.credential_health = _redacted_summary_field(eligibility.get("credential_health"))
    schedule.usable = bool(eligibility.get("usable"))
    return True


def _oauth_refresh_terminal_blocked(
    schedule: OAuthRefreshScheduleState,
    eligibility: Mapping[str, Any],
) -> bool:
    if schedule.terminal_refresh_error_class is None or schedule.terminal_refresh_identity is None:
        return False
    current_generation_key = _oauth_refresh_generation_key(eligibility)
    return current_generation_key == schedule.terminal_refresh_identity


def _record_oauth_refresh_schedule_outcome(
    *,
    schedule: OAuthRefreshScheduleState,
    pre: Mapping[str, Any],
    final: Mapping[str, Any],
    operation_summary: Mapping[str, Any],
    should_call: bool,
    terminal_blocked: bool,
    current_generation_key: Optional[str],
    actual_attempt_count: int,
    wall_now: datetime,
    pre_result_class: str,
    eligibility_cadence_seconds: float,
    attempt_interval_seconds: float,
    buffer_seconds: Optional[float],
    threshold_seconds: Optional[float],
    preserve_failure_when_not_due: bool = False,
    clear_failure_on_usable_identity_change: bool = False,
) -> tuple[str, Dict[str, Any]]:
    operation_error_class = _redacted_summary_field(operation_summary.get("error_class"))
    operation_generation = _oauth_refresh_generation(operation_summary)
    if clear_failure_on_usable_identity_change and not operation_error_class:
        _clear_oauth_refresh_failure_on_usable_identity_change(schedule, final)
    prior_failure_active = preserve_failure_when_not_due and _oauth_refresh_failure_remains_authoritative(schedule)
    prior_result_class = "refresh_failed" if prior_failure_active else schedule.last_result_class
    result_class = _oauth_refresh_result_class(
        final,
        wall_now=wall_now,
        actual_attempt_count=actual_attempt_count,
        operation_error_class=operation_error_class,
        prior_result_class=prior_result_class if not should_call else None,
        preserve_failure_when_not_due=preserve_failure_when_not_due,
    )
    effective_health = _effective_oauth_credential_health(
        final,
        result_class=result_class,
        operation_summary=operation_summary,
    )
    schedule.eligibility_checked_at = final.get("eligibility_checked_at")
    schedule.refresh_due_at = final.get("refresh_due_at")
    schedule.next_refresh_check_at = final.get("next_refresh_check_at")
    schedule.expires_at = final.get("expires_at")
    schedule.last_result_class = result_class
    if preserve_failure_when_not_due and operation_error_class:
        recorded_generation = (
            operation_generation
            or _oauth_refresh_generation(pre)
            or _oauth_refresh_generation(final)
            or schedule.credential_generation
        )
    elif prior_failure_active and result_class == "refresh_failed" and actual_attempt_count == 0:
        recorded_generation = (
            schedule.credential_generation or _oauth_refresh_generation(final) or _oauth_refresh_generation(pre)
        )
    else:
        recorded_generation = _oauth_refresh_generation(final) or _oauth_refresh_generation(pre)
    if recorded_generation is not None:
        schedule.credential_generation = recorded_generation
    recorded_identity = _oauth_refresh_identity(final) or _oauth_refresh_identity(pre)
    if recorded_identity is not None:
        schedule.credential_identity = recorded_identity
    if operation_error_class:
        schedule.last_error_class = operation_error_class
        schedule.last_error_message = _redacted_failure_message(operation_summary.get("error_message"))
        terminal_error = _oauth_terminal_refresh_error_class(operation_error_class)
        if preserve_failure_when_not_due:
            stored_identity = operation_generation or recorded_generation or current_generation_key
        else:
            stored_identity = current_generation_key or recorded_generation
        if terminal_error and stored_identity is not None:
            schedule.terminal_refresh_error_class = terminal_error
            schedule.terminal_refresh_identity = stored_identity
    elif (
        result_class != "refresh_failed"
        and not terminal_blocked
        and not (preserve_failure_when_not_due and prior_failure_active and actual_attempt_count == 0)
    ):
        schedule.last_error_class = None
        schedule.last_error_message = None
    if should_call and operation_summary.get("refreshed"):
        schedule.terminal_refresh_error_class = None
        schedule.terminal_refresh_identity = None
    schedule.credential_health = effective_health
    schedule.usable = final.get("usable")
    evidence = _oauth_refresh_schedule_evidence(
        schedule=schedule,
        pre=pre,
        final=final,
        pre_result_class=pre_result_class,
        result_class=result_class,
        actual_attempt_count=actual_attempt_count,
        eligibility_cadence_seconds=eligibility_cadence_seconds,
        attempt_interval_seconds=attempt_interval_seconds,
        buffer_seconds=buffer_seconds,
        threshold_seconds=threshold_seconds,
        credential_health=effective_health,
        terminal_refresh_blocked=terminal_blocked,
        resolved_credential_identity=(schedule.credential_identity if preserve_failure_when_not_due else None),
        resolved_credential_generation=(schedule.credential_generation if preserve_failure_when_not_due else None),
    )
    evidence["helper_called"] = should_call
    return result_class, evidence


def _run_oauth_refresh_schedule(
    *,
    schedule: OAuthRefreshScheduleState,
    last_attempt_monotonic: Optional[float],
    set_last_attempt_monotonic: Callable[[float], None],
    now_monotonic: float,
    wall_now: datetime,
    eligibility_inspector: Callable[..., Mapping[str, Any]],
    refresh_call: Callable[[Callable[[], None]], Mapping[str, Any]],
    force: bool,
    attempt_interval_seconds: float,
    eligibility_cadence_seconds: float,
    buffer_seconds: Optional[float] = None,
    threshold_seconds: Optional[float] = None,
    eligibility_inspector_kwargs: Optional[Mapping[str, Any]] = None,
    preserve_failure_when_not_due: bool = False,
    clear_failure_on_usable_identity_change: bool = False,
) -> tuple[
    Dict[str, Any],
    Dict[str, Any],
    Optional[Mapping[str, Any]],
    Dict[str, Any],
    bool,
]:
    pre = _inspect_oauth_refresh_eligibility(
        eligibility_inspector,
        wall_now=wall_now,
        inspector_kwargs=eligibility_inspector_kwargs,
        fallback_poll_interval_seconds=eligibility_cadence_seconds,
    )
    current_generation_key = _oauth_refresh_generation_key(pre)
    if clear_failure_on_usable_identity_change:
        _clear_oauth_refresh_failure_on_usable_identity_change(schedule, pre)
    prior_failure_active = preserve_failure_when_not_due and _oauth_refresh_failure_remains_authoritative(schedule)
    pre_result_class = _oauth_refresh_result_class(
        pre,
        wall_now=wall_now,
        actual_attempt_count=0,
        operation_error_class=None,
        prior_result_class=("refresh_failed" if prior_failure_active else schedule.last_result_class),
        preserve_failure_when_not_due=preserve_failure_when_not_due,
    )
    actual_attempt_count = 0
    operation_summary: Mapping[str, Any] = {}
    effective_attempt_interval_seconds = attempt_interval_seconds
    pre_expires_at = _parse_sidecar_timestamp(pre.get("expires_at"))
    if pre_expires_at is not None and pre_expires_at > wall_now:
        remaining_lifetime_seconds = (pre_expires_at - wall_now).total_seconds()
        effective_attempt_interval_seconds = min(
            attempt_interval_seconds,
            max(1.0, remaining_lifetime_seconds - 1.0),
        )
    actual_throttled = _oauth_refresh_retry_throttled(
        last_attempt_monotonic,
        now_monotonic=now_monotonic,
        attempt_interval_seconds=effective_attempt_interval_seconds,
    )
    if (
        current_generation_key is not None
        and schedule.terminal_refresh_identity is not None
        and current_generation_key != schedule.terminal_refresh_identity
    ):
        if not clear_failure_on_usable_identity_change or bool(pre.get("usable")):
            schedule.terminal_refresh_error_class = None
            schedule.terminal_refresh_identity = None
    terminal_blocked = _oauth_refresh_terminal_blocked(schedule, pre)

    def on_token_endpoint_attempt() -> None:
        nonlocal actual_attempt_count
        actual_attempt_count += 1
        set_last_attempt_monotonic(now_monotonic)
        schedule.last_actual_attempt_at = _scheduler_timestamp(wall_now)
        schedule.actual_attempt_count += 1

    should_call = (force or bool(pre.get("eligible"))) and not actual_throttled and not terminal_blocked
    if should_call:
        try:
            operation_summary = refresh_call(on_token_endpoint_attempt)
        except Exception as exc:
            operation_summary = {
                "attempted": True,
                "refreshed": False,
                "skipped": False,
                "error_class": exc.__class__.__name__,
                "error_message": _redacted_failure_message(str(exc)),
            }
        post = _inspect_oauth_refresh_eligibility(
            eligibility_inspector,
            wall_now=wall_now,
            inspector_kwargs=eligibility_inspector_kwargs,
            fallback_poll_interval_seconds=eligibility_cadence_seconds,
        )
        final = _merge_oauth_refresh_eligibility(
            pre,
            post,
            wall_now=wall_now,
            operation_summary=operation_summary,
            cadence_seconds=min(
                max(1.0, eligibility_cadence_seconds),
                max(1.0, attempt_interval_seconds),
            ),
            buffer_seconds=buffer_seconds,
            threshold_seconds=threshold_seconds,
        )
    else:
        post = None
        final = dict(pre)

    _result_class, evidence = _record_oauth_refresh_schedule_outcome(
        schedule=schedule,
        pre=pre,
        final=final,
        operation_summary=operation_summary,
        should_call=should_call,
        terminal_blocked=terminal_blocked,
        current_generation_key=current_generation_key,
        actual_attempt_count=actual_attempt_count,
        wall_now=wall_now,
        pre_result_class=pre_result_class,
        eligibility_cadence_seconds=eligibility_cadence_seconds,
        attempt_interval_seconds=attempt_interval_seconds,
        buffer_seconds=buffer_seconds,
        threshold_seconds=threshold_seconds,
        preserve_failure_when_not_due=preserve_failure_when_not_due,
        clear_failure_on_usable_identity_change=(clear_failure_on_usable_identity_change),
    )
    return dict(final), dict(operation_summary), post, evidence, should_call


def _run_grok_oidc_refresh_task(
    config: ProviderStatusLoopConfig,
    state: SidecarTaskState,
    *,
    now_monotonic: float,
    now_wall: Optional[datetime] = None,
) -> Optional[Dict[str, Any]]:
    if not config.grok_oidc_refresh_enabled:
        return None
    wall_now = _normalize_scheduler_wall_now(now_wall)
    final, summary, _post, evidence, helper_called = _run_oauth_refresh_schedule(
        schedule=state.grok_oidc_refresh_schedule,
        last_attempt_monotonic=state.grok_oidc_last_attempt_monotonic,
        set_last_attempt_monotonic=lambda value: setattr(state, "grok_oidc_last_attempt_monotonic", value),
        now_monotonic=now_monotonic,
        wall_now=wall_now,
        eligibility_inspector=lambda *, now: grok_oidc_refresh.inspect_grok_oidc_refresh_eligibility(
            config.grok_oidc_auth_file,
            buffer_seconds=config.grok_oidc_refresh_buffer_seconds,
            now=now,
            poll_interval_seconds=config.interval_seconds,
        ),
        refresh_call=lambda callback: grok_oidc_refresh.refresh_grok_oidc_auth_file(
            config.grok_oidc_auth_file,
            buffer_seconds=config.grok_oidc_refresh_buffer_seconds,
            force=config.grok_oidc_force_refresh,
            lock_file=config.grok_oidc_lock_file,
            http_timeout_seconds=config.grok_oidc_http_timeout_seconds,
            on_token_endpoint_attempt=callback,
        ),
        force=config.grok_oidc_force_refresh,
        attempt_interval_seconds=config.grok_oidc_refresh_interval_seconds,
        eligibility_cadence_seconds=config.interval_seconds,
        buffer_seconds=config.grok_oidc_refresh_buffer_seconds,
    )

    event = {
        "event": "grok_oidc_refresh",
        "observed_at": _scheduler_timestamp(wall_now),
        "environment": config.environment,
        "attempted": bool(summary.get("attempted")),
        "refreshed": bool(summary.get("refreshed")),
        "skipped": bool(summary.get("skipped")) or (not helper_called and not summary.get("error_class")),
        "auth_file": config.grok_oidc_auth_file,
        "scope": summary.get("scope"),
        "expires_at": final.get("expires_at") or summary.get("expires_at"),
        "error_class": _redacted_summary_field(summary.get("error_class")),
        "error_message": _redacted_failure_message(summary.get("error_message")),
        **evidence,
    }
    (
        persisted,
        inserted_count,
        skip_error_class,
        skip_reason,
    ) = _persist_grok_oidc_auth_observation(config, event)
    event["auth_observation_status"] = _provider_auth_status_from_event(event)
    event["auth_observation_persisted"] = persisted
    event["auth_observation_inserted_count"] = inserted_count
    event["auth_observation_skip_error_class"] = skip_error_class
    event["auth_observation_skip_reason"] = skip_reason
    return event


def _run_grok_oidc_metadata_repair_task(
    config: ProviderStatusLoopConfig,
    state: SidecarTaskState,
    *,
    now_monotonic: float,
) -> Optional[Dict[str, Any]]:
    del state, now_monotonic
    if not config.grok_oidc_refresh_enabled:
        return None

    try:
        summary = grok_oidc_refresh.repair_grok_oidc_auth_file_metadata(
            config.grok_oidc_auth_file,
            lock_file=config.grok_oidc_lock_file,
        )
    except Exception as exc:
        summary = {
            "attempted": True,
            "repaired": False,
            "auth_file": config.grok_oidc_auth_file,
            "error_class": exc.__class__.__name__,
            "error_message": _redacted_failure_message(str(exc)),
        }

    if not summary.get("repaired") and not summary.get("error_class"):
        return None

    return {
        "event": "grok_oidc_metadata_repair",
        "observed_at": _utc_timestamp(),
        "environment": config.environment,
        **summary,
    }


def _refresh_event_succeeded(event: Mapping[str, Any]) -> bool:
    return bool(not event.get("error_class") and (event.get("refreshed") or event.get("skipped")))


def _codex_account_aggregate_event(
    *,
    event_name: str,
    config: ProviderStatusLoopConfig,
    inventory_generation: Optional[str] = None,
    records: Sequence[CodexOAuthCredentialRecord],
    usable_by_label: Mapping[str, bool],
    status_by_label: Mapping[str, str],
) -> Dict[str, Any]:
    if inventory_generation is None or (isinstance(inventory_generation, str) and not inventory_generation.strip()):
        inventory_generation_status = "missing"
        safe_inventory_generation = None
    elif is_codex_oauth_inventory_generation(inventory_generation):
        inventory_generation_status = "valid"
        safe_inventory_generation = inventory_generation
    else:
        inventory_generation_status = "invalid"
        safe_inventory_generation = None

    accounts = [
        {
            "account_label": record.label,
            "account_hash": record.expected_account_hash,
            "status": status_by_label.get(record.label, "unknown"),
            "usable": bool(usable_by_label.get(record.label, False)),
        }
        for record in records
    ]
    usable_count = sum(account["usable"] for account in accounts)
    fully_healthy_statuses = {
        "absent",
        "fresh",
        "healthy",
        "refreshed",
        "skipped",
    }
    if (
        accounts
        and usable_count == len(accounts)
        and all(account["status"] in fully_healthy_statuses for account in accounts)
    ):
        health = "healthy"
    elif usable_count > 0:
        health = "degraded"
    else:
        health = "terminal"
    return {
        "event": event_name,
        "observed_at": _utc_timestamp(),
        "environment": config.environment,
        "codex_oauth_inventory_generation": safe_inventory_generation,
        "codex_oauth_inventory_generation_status": inventory_generation_status,
        "health": health,
        "account_count": len(accounts),
        "usable_count": usable_count,
        "unusable_count": len(accounts) - usable_count,
        "accounts": accounts,
    }


def _run_codex_oauth_refresh_task(
    config: ProviderStatusLoopConfig,
    state: SidecarTaskState,
    *,
    now_monotonic: float,
    now_wall: Optional[datetime] = None,
    rejected_record: Optional[CodexOAuthCredentialRecord] = None,
) -> list[Dict[str, Any]]:
    if not config.codex_oauth_refresh_enabled:
        return []

    inventory = _require_codex_oauth_inventory(config)
    records = inventory.ordered_records(enabled_only=True)
    events: list[Dict[str, Any]] = []
    if not records:
        inventory_generation = codex_oauth_inventory_generation_digest(inventory)
        events.append(
            {
                "event": "codex_oauth_refresh",
                "observed_at": _utc_timestamp(),
                "environment": config.environment,
                "codex_oauth_inventory_generation": inventory_generation,
                "attempted": True,
                "refreshed": False,
                "skipped": False,
                "error_class": "NoEnabledCodexOAuthAccounts",
                "error_message": "No enabled Codex OAuth account is configured.",
            }
        )
        events.append(
            _codex_account_aggregate_event(
                event_name="codex_oauth_refresh_aggregate",
                config=config,
                inventory_generation=inventory_generation,
                records=records,
                usable_by_label=state.codex_oauth_usable_by_label,
                status_by_label=state.codex_oauth_status_by_label,
            )
        )
        return events

    wall_now = _normalize_scheduler_wall_now(now_wall)
    attempted_any = False
    force = config.codex_force_refresh and rejected_record is None
    for record in records:
        if rejected_record is not None and record != rejected_record:
            continue
        schedule = state.codex_oauth_refresh_schedule_by_label.setdefault(
            record.label,
            OAuthRefreshScheduleState(),
        )
        final, summary, _post, evidence, helper_called = _run_oauth_refresh_schedule(
            schedule=schedule,
            last_attempt_monotonic=(state.codex_oauth_last_attempt_monotonic_by_label.get(record.label)),
            set_last_attempt_monotonic=lambda value, label=record.label: (
                state.codex_oauth_last_attempt_monotonic_by_label.__setitem__(label, value)
            ),
            now_monotonic=now_monotonic,
            wall_now=wall_now,
            eligibility_inspector=lambda *, now, selected_record=record: (
                codex_oauth_refresh.inspect_codex_oauth_refresh_eligibility(
                    selected_record.auth_path,
                    buffer_seconds=config.codex_refresh_buffer_seconds,
                    now=now,
                    poll_interval_seconds=config.interval_seconds,
                    credential_record=selected_record,
                    snapshot_reader=_recheck_sidecar_cycle_codex_snapshot,
                )
            ),
            refresh_call=lambda callback, selected_record=record: (
                codex_oauth_refresh.refresh_codex_oauth_inventory_record(
                    selected_record,
                    buffer_seconds=config.codex_refresh_buffer_seconds,
                    force=force,
                    http_timeout_seconds=config.codex_http_timeout_seconds,
                    on_token_endpoint_attempt=callback,
                    snapshot_reader=_recheck_sidecar_cycle_codex_snapshot,
                )
            ),
            force=force,
            attempt_interval_seconds=config.codex_refresh_interval_seconds,
            eligibility_cadence_seconds=config.interval_seconds,
            buffer_seconds=config.codex_refresh_buffer_seconds,
        )
        attempted_any = True

        event = {
            "event": "codex_oauth_refresh",
            "observed_at": _scheduler_timestamp(wall_now),
            "environment": config.environment,
            "codex_oauth_inventory_generation": (codex_oauth_inventory_generation_digest(inventory)),
            "attempted": bool(summary.get("attempted")),
            "refreshed": bool(summary.get("refreshed")),
            "skipped": bool(summary.get("skipped")) or (not helper_called and not summary.get("error_class")),
            "account_label": record.label,
            "account_hash": record.expected_account_hash,
            "expires_at": final.get("expires_at") or summary.get("expires_at"),
            "error_class": _redacted_summary_field(summary.get("error_class")),
            "error_message": _redacted_failure_message(summary.get("error_message")),
            "error_hint": _redacted_summary_field(summary.get("error_hint")),
            "issued_lifetime_seconds": final.get("issued_lifetime_seconds"),
            "refresh_threshold_source": final.get("refresh_threshold_source"),
            "refresh_threshold_degraded": final.get("refresh_threshold_degraded"),
            **evidence,
        }
        (
            persisted,
            inserted_count,
            skip_error_class,
            skip_reason,
        ) = _persist_codex_auth_observation(
            config,
            event,
            record=record,
        )
        event["auth_observation_status"] = _provider_auth_status_from_event(event)
        event["auth_observation_persisted"] = persisted
        event["auth_observation_inserted_count"] = inserted_count
        event["auth_observation_skip_error_class"] = skip_error_class
        event["auth_observation_skip_reason"] = skip_reason
        # Post-inspection is authoritative when available. A missing/invalid
        # post-read retains the pre-read state rather than trusting flags.
        inspected_usable = final.get("usable")
        if inspected_usable is not None:
            state.codex_oauth_usable_by_label[record.label] = bool(inspected_usable)
        elif record.label not in state.codex_oauth_usable_by_label:
            state.codex_oauth_usable_by_label[record.label] = False
        state.codex_oauth_status_by_label[record.label] = event["auth_observation_status"]
        if rejected_record is not None:
            event["refresh_trigger"] = "access_token_rejected"
        events.append(event)

    if attempted_any and rejected_record is None:
        events.append(
            _codex_account_aggregate_event(
                event_name="codex_oauth_refresh_aggregate",
                config=config,
                inventory_generation=codex_oauth_inventory_generation_digest(inventory),
                records=records,
                usable_by_label=state.codex_oauth_usable_by_label,
                status_by_label=state.codex_oauth_status_by_label,
            )
        )
    return events


def _run_xai_oauth_refresh_task(
    config: ProviderStatusLoopConfig,
    state: SidecarTaskState,
    *,
    now_monotonic: float,
    now_wall: Optional[datetime] = None,
) -> Optional[Dict[str, Any]]:
    if not config.xai_oauth_refresh_enabled:
        return None
    wall_now = _normalize_scheduler_wall_now(now_wall)
    final, summary, _post, evidence, helper_called = _run_oauth_refresh_schedule(
        schedule=state.xai_oauth_refresh_schedule,
        last_attempt_monotonic=state.xai_oauth_last_attempt_monotonic,
        set_last_attempt_monotonic=lambda value: setattr(state, "xai_oauth_last_attempt_monotonic", value),
        now_monotonic=now_monotonic,
        wall_now=wall_now,
        eligibility_inspector=lambda *, now: (
            xai_oauth_refresh.inspect_xai_oauth_refresh_eligibility(
                config.xai_oauth_auth_file,
                scope=config.xai_oauth_scope,
                buffer_seconds=config.xai_oauth_refresh_buffer_seconds,
                now=now,
                poll_interval_seconds=config.interval_seconds,
            )
        ),
        refresh_call=lambda callback: xai_oauth_refresh.refresh_xai_oauth_auth_file(
            config.xai_oauth_auth_file,
            scope=config.xai_oauth_scope,
            buffer_seconds=config.xai_oauth_refresh_buffer_seconds,
            force=config.xai_oauth_force_refresh,
            lock_file=_resolve_xai_oauth_sidecar_lock_file(
                config.xai_oauth_lock_file,
                config.xai_oauth_auth_file,
            ),
            http_timeout_seconds=config.xai_oauth_http_timeout_seconds,
            on_token_endpoint_attempt=callback,
        ),
        force=config.xai_oauth_force_refresh,
        attempt_interval_seconds=config.xai_oauth_refresh_interval_seconds,
        eligibility_cadence_seconds=config.interval_seconds,
        buffer_seconds=config.xai_oauth_refresh_buffer_seconds,
        preserve_failure_when_not_due=True,
        clear_failure_on_usable_identity_change=True,
    )

    event = {
        "event": "xai_oauth_refresh",
        "observed_at": _scheduler_timestamp(wall_now),
        "environment": config.environment,
        "attempted": bool(summary.get("attempted")),
        "refreshed": bool(summary.get("refreshed")),
        "skipped": bool(summary.get("skipped")) or (not helper_called and not summary.get("error_class")),
        "auth_file": config.xai_oauth_auth_file,
        "scope": summary.get("scope") or config.xai_oauth_scope,
        "credential_identity": final.get("credential_identity"),
        "auth_file_source": summary.get("auth_file_source") or config.xai_oauth_auth_file_source,
        "scope_source": summary.get("scope_source") or config.xai_oauth_scope_source,
        "expires_at": final.get("expires_at") or summary.get("expires_at"),
        "error_class": _redacted_summary_field(summary.get("error_class")),
        "error_message": _redacted_failure_message(summary.get("error_message")),
        **evidence,
    }
    (
        persisted,
        inserted_count,
        skip_error_class,
        skip_reason,
    ) = _persist_xai_oauth_auth_observation(config, event)
    event["auth_observation_status"] = _provider_auth_status_from_event(event)
    event["auth_observation_persisted"] = persisted
    event["auth_observation_inserted_count"] = inserted_count
    event["auth_observation_skip_error_class"] = skip_error_class
    event["auth_observation_skip_reason"] = skip_reason
    return event


def _run_nous_oauth_refresh_task(
    config: ProviderStatusLoopConfig,
    state: SidecarTaskState,
    *,
    now_monotonic: float,
    now_wall: Optional[datetime] = None,
) -> Optional[Dict[str, Any]]:
    if not config.nous_oauth_refresh_enabled:
        return None
    wall_now = _normalize_scheduler_wall_now(now_wall)
    final, summary, _post, evidence, helper_called = _run_oauth_refresh_schedule(
        schedule=state.nous_oauth_refresh_schedule,
        last_attempt_monotonic=state.nous_oauth_last_attempt_monotonic,
        set_last_attempt_monotonic=lambda value: setattr(state, "nous_oauth_last_attempt_monotonic", value),
        now_monotonic=now_monotonic,
        wall_now=wall_now,
        eligibility_inspector=lambda *, now: (
            nous_oauth_refresh.inspect_nous_oauth_refresh_eligibility(
                config.nous_oauth_auth_file,
                buffer_seconds=config.nous_oauth_refresh_buffer_seconds,
                now=now,
                poll_interval_seconds=config.interval_seconds,
            )
        ),
        refresh_call=lambda callback: nous_oauth_refresh.refresh_nous_oauth_auth_file(
            config.nous_oauth_auth_file,
            buffer_seconds=config.nous_oauth_refresh_buffer_seconds,
            force=config.nous_oauth_force_refresh,
            lock_file=config.nous_oauth_lock_file,
            http_timeout_seconds=config.nous_oauth_http_timeout_seconds,
            on_token_endpoint_attempt=callback,
        ),
        force=config.nous_oauth_force_refresh,
        attempt_interval_seconds=config.nous_oauth_refresh_interval_seconds,
        eligibility_cadence_seconds=config.interval_seconds,
        buffer_seconds=config.nous_oauth_refresh_buffer_seconds,
    )

    event = {
        "event": "nous_oauth_refresh",
        "observed_at": _scheduler_timestamp(wall_now),
        "environment": config.environment,
        "attempted": bool(summary.get("attempted")),
        "refreshed": bool(summary.get("refreshed")),
        "skipped": bool(summary.get("skipped")) or (not helper_called and not summary.get("error_class")),
        "auth_file": config.nous_oauth_auth_file,
        "scope": summary.get("scope") or nous_oauth_refresh.DEFAULT_NOUS_OAUTH_SCOPE,
        "expires_at": final.get("expires_at") or summary.get("expires_at"),
        "error_class": _redacted_summary_field(summary.get("error_class")),
        "error_message": _redacted_failure_message(summary.get("error_message")),
        **evidence,
    }
    (
        persisted,
        inserted_count,
        skip_error_class,
        skip_reason,
    ) = _persist_nous_oauth_auth_observation(config, event)
    event["auth_observation_status"] = _provider_auth_status_from_event(event)
    event["auth_observation_persisted"] = persisted
    event["auth_observation_inserted_count"] = inserted_count
    event["auth_observation_skip_error_class"] = skip_error_class
    event["auth_observation_skip_reason"] = skip_reason
    return event


def _run_cursor_agent_auth_refresh_task(
    config: ProviderStatusLoopConfig,
    state: SidecarTaskState,
    *,
    now_monotonic: float,
    now_wall: Optional[datetime] = None,
) -> Optional[Dict[str, Any]]:
    if not config.cursor_agent_auth_refresh_enabled:
        return None
    wall_now = _normalize_scheduler_wall_now(now_wall)
    final, summary, _post, evidence, helper_called = _run_oauth_refresh_schedule(
        schedule=state.cursor_agent_auth_refresh_schedule,
        last_attempt_monotonic=state.cursor_agent_auth_last_attempt_monotonic,
        set_last_attempt_monotonic=lambda value: setattr(
            state,
            "cursor_agent_auth_last_attempt_monotonic",
            value,
        ),
        now_monotonic=now_monotonic,
        wall_now=wall_now,
        eligibility_inspector=lambda *, now: (
            cursor_agent_auth_refresh.inspect_cursor_agent_auth_refresh_eligibility(
                config.cursor_agent_auth_file,
                buffer_seconds=config.cursor_agent_auth_refresh_buffer_seconds,
                now=now,
                poll_interval_seconds=(config.cursor_agent_auth_refresh_interval_seconds),
                force=config.cursor_agent_auth_force_refresh,
            )
        ),
        refresh_call=lambda callback: (
            cursor_agent_auth_refresh.refresh_cursor_agent_auth_file(
                config.cursor_agent_auth_file,
                buffer_seconds=config.cursor_agent_auth_refresh_buffer_seconds,
                force=config.cursor_agent_auth_force_refresh,
                lock_file=config.cursor_agent_auth_lock_file,
                http_timeout_seconds=config.cursor_agent_auth_http_timeout_seconds,
                on_exchange_attempt=callback,
            )
        ),
        force=config.cursor_agent_auth_force_refresh,
        attempt_interval_seconds=config.cursor_agent_auth_refresh_interval_seconds,
        eligibility_cadence_seconds=config.cursor_agent_auth_refresh_interval_seconds,
        buffer_seconds=config.cursor_agent_auth_refresh_buffer_seconds,
    )

    event = {
        "event": "cursor_agent_auth_refresh",
        "observed_at": _scheduler_timestamp(wall_now),
        "environment": config.environment,
        "health_status": _redacted_summary_field(summary.get("health_status") or final.get("credential_health")),
        "attempted": bool(summary.get("attempted")),
        "refreshed": bool(summary.get("refreshed")),
        "skipped": bool(summary.get("skipped")) or (not helper_called and not summary.get("error_class")),
        "auth_file": config.cursor_agent_auth_file,
        "credential_shape": _redacted_summary_field(summary.get("credential_shape") or final.get("credential_shape")),
        "credential_fingerprint": _redacted_summary_field(
            summary.get("credential_fingerprint") or final.get("credential_fingerprint")
        ),
        "previous_credential_fingerprint": _redacted_summary_field(summary.get("previous_credential_fingerprint")),
        "refresh_capability": _redacted_summary_field(
            summary.get("refresh_capability") or final.get("refresh_capability"),
        ),
        "refresh_method": _redacted_summary_field(summary.get("refresh_method")),
        "expires_at": final.get("expires_at") or summary.get("expires_at"),
        "error_class": _redacted_summary_field(summary.get("error_class")),
        "error_message": _redacted_failure_message(summary.get("error_message")),
        **evidence,
    }
    (
        persisted,
        inserted_count,
        skip_error_class,
        skip_reason,
    ) = _persist_cursor_agent_auth_observation(config, event)
    event["auth_observation_status"] = _provider_auth_status_from_event(event)
    event["auth_observation_persisted"] = persisted
    event["auth_observation_inserted_count"] = inserted_count
    event["auth_observation_skip_error_class"] = skip_error_class
    event["auth_observation_skip_reason"] = skip_reason
    return event


def _run_kimi_oauth_refresh_task(
    config: ProviderStatusLoopConfig,
    state: SidecarTaskState,
    *,
    now_monotonic: float,
    now_wall: Optional[datetime] = None,
) -> Optional[Dict[str, Any]]:
    if not config.kimi_oauth_refresh_enabled:
        return None
    wall_now = _normalize_scheduler_wall_now(now_wall)
    final, summary, _post, evidence, helper_called = _run_oauth_refresh_schedule(
        schedule=state.kimi_oauth_refresh_schedule,
        last_attempt_monotonic=state.kimi_oauth_last_attempt_monotonic,
        set_last_attempt_monotonic=lambda value: setattr(state, "kimi_oauth_last_attempt_monotonic", value),
        now_monotonic=now_monotonic,
        wall_now=wall_now,
        eligibility_inspector=lambda *, now: (
            kimi_oauth_refresh.inspect_kimi_oauth_refresh_eligibility(
                config.kimi_oauth_auth_file,
                now=now,
                poll_interval_seconds=config.interval_seconds,
            )
        ),
        refresh_call=lambda callback: kimi_oauth_refresh.refresh_kimi_oauth_auth_file(
            config.kimi_oauth_auth_file,
            force=config.kimi_oauth_force_refresh,
            lock_file=config.kimi_oauth_lock_file,
            http_timeout_seconds=config.kimi_oauth_http_timeout_seconds,
            on_token_endpoint_attempt=callback,
        ),
        force=config.kimi_oauth_force_refresh,
        attempt_interval_seconds=config.kimi_oauth_refresh_interval_seconds,
        eligibility_cadence_seconds=config.interval_seconds,
        threshold_seconds=float(kimi_oauth_refresh.DEFAULT_KIMI_OAUTH_REFRESH_MIN_SECONDS),
    )

    event = {
        "event": "kimi_oauth_refresh",
        "observed_at": _scheduler_timestamp(wall_now),
        "environment": config.environment,
        "attempted": bool(summary.get("attempted")),
        "refreshed": bool(summary.get("refreshed")),
        "skipped": bool(summary.get("skipped")) or (not helper_called and not summary.get("error_class")),
        "auth_file": config.kimi_oauth_auth_file,
        "scope": summary.get("scope") or kimi_oauth_refresh.DEFAULT_KIMI_OAUTH_SCOPE,
        "expires_at": final.get("expires_at") or summary.get("expires_at"),
        "auth_degraded": bool(summary.get("auth_degraded")),
        "error_class": _redacted_summary_field(summary.get("error_class")),
        "error_message": _redacted_failure_message(summary.get("error_message")),
        **evidence,
    }
    (
        persisted,
        inserted_count,
        skip_error_class,
        skip_reason,
    ) = _persist_kimi_oauth_auth_observation(config, event)
    event["auth_observation_status"] = _provider_auth_status_from_event(event)
    event["auth_observation_persisted"] = persisted
    event["auth_observation_inserted_count"] = inserted_count
    event["auth_observation_skip_error_class"] = skip_error_class
    event["auth_observation_skip_reason"] = skip_reason
    if event.get("refreshed") and config.kimi_usage_poll_enabled:
        state.kimi_usage_refresh_pending = True
    return event


def _inspect_codex_inventory_record_health(
    record: CodexOAuthCredentialRecord,
    *,
    snapshot: Optional[CodexOAuthCredentialSnapshot] = None,
) -> Dict[str, Any]:
    try:
        if snapshot is None:
            snapshot = _get_sidecar_cycle_codex_snapshot(record)
        if codex_oauth_access_token_rejected(snapshot.access_token):
            return {
                "attempted": True,
                "health_status": "revoked",
                "account_label": record.label,
                "account_hash": record.expected_account_hash,
                "expires_at": None,
                "error_class": "CredentialRevokedError",
                "error_message": f"OpenAI rejected the Codex OAuth credential for '{record.label}'.",
            }
        expires_at = snapshot.expires_at
        if expires_at is None:
            return {
                "attempted": True,
                "health_status": "degraded",
                "account_label": record.label,
                "account_hash": record.expected_account_hash,
                "expires_at": None,
                "error_class": "CredentialExpiryUnavailable",
                "error_message": (f"Codex OAuth credential '{record.label}' expiry is unavailable."),
            }
        expires_at_text = datetime.fromtimestamp(expires_at, tz=timezone.utc).isoformat().replace("+00:00", "Z")
        if expires_at <= time.time():
            return {
                "attempted": True,
                "health_status": "expired",
                "account_label": record.label,
                "account_hash": record.expected_account_hash,
                "expires_at": expires_at_text,
                "error_class": "CredentialExpiredError",
                "error_message": (f"Codex OAuth credential '{record.label}' is expired."),
            }
        return {
            "attempted": True,
            "health_status": "fresh",
            "account_label": record.label,
            "account_hash": record.expected_account_hash,
            "expires_at": expires_at_text,
            "error_class": None,
            "error_message": None,
        }
    except Exception as exc:
        return {
            "attempted": True,
            "health_status": "malformed",
            "account_label": record.label,
            "account_hash": record.expected_account_hash,
            "expires_at": None,
            "error_class": exc.__class__.__name__,
            "error_message": (f"Codex OAuth credential '{record.label}' health inspection failed."),
        }


def _persist_codex_passive_auth_observation(
    config: ProviderStatusLoopConfig,
    event: Mapping[str, Any],
    *,
    record: CodexOAuthCredentialRecord,
) -> tuple[bool, int, Optional[str], Optional[str]]:
    observation = _build_passive_provider_auth_observation(
        config,
        event,
        provider="openai",
        auth_family="codex_oauth",
        auth_file=str(record.auth_path),
        auth_file_source="codex_oauth_inventory",
        credential_scope=record.label,
    )
    observation["metadata"].update(
        {
            "account_label": record.label,
            "account_hash": record.expected_account_hash,
            "codex_oauth_inventory_generation": event.get("codex_oauth_inventory_generation"),
        }
    )
    return _persist_passive_provider_auth_observation(config, observation)


def _run_provider_auth_health_poll_task(  # noqa: PLR0915
    config: ProviderStatusLoopConfig,
    state: SidecarTaskState,
    *,
    now_monotonic: float,
) -> list[Dict[str, Any]]:
    """Persist one read-only local credential-health observation per provider."""
    if not config.provider_auth_health_poll_enabled:
        return []
    last_attempt = state.provider_auth_health_poll_last_attempt_monotonic
    non_codex_due = not (
        last_attempt is not None and now_monotonic - last_attempt < config.provider_auth_health_poll_interval_seconds
    )
    inspections: tuple[tuple[Any, ...], ...] = (
        (
            "grok_oidc_passive_health_inspection",
            grok_oidc_refresh.inspect_grok_oidc_credential_health,
            (config.grok_oidc_auth_file,),
            {"scope": None},
            "xai",
            "grok_oidc",
            config.grok_oidc_auth_file,
            config.grok_oidc_auth_file_source,
            "scope",
        ),
        (
            "xai_oauth_passive_health_inspection",
            xai_oauth_refresh.inspect_xai_oauth_credential_health,
            (config.xai_oauth_auth_file,),
            {
                "scope": config.xai_oauth_scope,
                "buffer_seconds": config.xai_oauth_refresh_buffer_seconds,
            },
            "xai",
            "xai_oauth",
            config.xai_oauth_auth_file,
            config.xai_oauth_auth_file_source,
            "scope",
        ),
        (
            "kimi_oauth_passive_health_inspection",
            kimi_oauth_refresh.inspect_kimi_oauth_credential_health,
            (config.kimi_oauth_auth_file,),
            {},
            "kimi_code",
            "kimi_oauth",
            config.kimi_oauth_auth_file,
            config.kimi_oauth_auth_file_source,
            "scope",
        ),
        (
            "nous_oauth_passive_health_inspection",
            nous_oauth_refresh.inspect_nous_oauth_credential_health,
            (config.nous_oauth_auth_file,),
            {},
            "nous",
            "nous_oauth",
            config.nous_oauth_auth_file,
            config.nous_oauth_auth_file_source,
            "scope",
        ),
    )
    events: list[Dict[str, Any]] = []
    if non_codex_due:
        state.provider_auth_health_poll_last_attempt_monotonic = now_monotonic
        for (
            event_name,
            inspector,
            inspector_args,
            inspector_kwargs,
            provider,
            auth_family,
            auth_file,
            auth_file_source,
            scope_field,
        ) in inspections:
            try:
                summary = inspector(*inspector_args, **inspector_kwargs)
            except Exception as exc:
                summary = {
                    "attempted": True,
                    "refreshed": False,
                    "skipped": False,
                    "auth_file": auth_file,
                    "health_status": "malformed",
                    "error_class": exc.__class__.__name__,
                    "error_message": _redacted_failure_message(str(exc)),
                }
            if event_name == "xai_oauth_passive_health_inspection":
                summary = _project_xai_oauth_passive_health_event(
                    state.xai_oauth_refresh_schedule,
                    summary,
                    reinspect=lambda: inspector(*inspector_args, **inspector_kwargs),
                )
            event = {
                "event": event_name,
                "source_task": "provider_auth_health_poll",
                "observed_at": _utc_timestamp(),
                "environment": config.environment,
                **{key: value for key, value in summary.items() if key != "auth_file"},
            }
            if event_name == "xai_oauth_passive_health_inspection":
                observation = _build_xai_oauth_passive_auth_observation(
                    config,
                    event,
                )
            else:
                observation = _build_passive_provider_auth_observation(
                    config,
                    event,
                    provider=provider,
                    auth_family=auth_family,
                    auth_file=auth_file,
                    auth_file_source=auth_file_source,
                    credential_scope=summary.get(scope_field),
                )
            persisted, inserted_count, skip_error_class, skip_reason = _persist_passive_provider_auth_observation(
                config, observation
            )
            event["auth_observation_status"] = observation["status"]
            event["auth_observation_persisted"] = persisted
            event["auth_observation_inserted_count"] = inserted_count
            event["auth_observation_skip_error_class"] = skip_error_class
            event["auth_observation_skip_reason"] = skip_reason
            events.append(event)

    try:
        inventory = _resolve_codex_oauth_inventory(config)
    except CodexOAuthInventoryError as exc:
        if not non_codex_due:
            return events
        events.append(
            {
                "event": "codex_oauth_passive_health_inspection",
                "source_task": "provider_auth_health_poll",
                "observed_at": _utc_timestamp(),
                "environment": config.environment,
                "attempted": True,
                "refreshed": False,
                "skipped": True,
                "health_status": "malformed",
                "error_class": _redacted_summary_field(exc.__class__.__name__),
                "error_message": _redacted_failure_message(str(exc)),
                "auth_observation_status": "malformed",
                "auth_observation_persisted": False,
                "auth_observation_inserted_count": 0,
                "auth_observation_skip_error_class": None,
                "auth_observation_skip_reason": "inventory_unavailable",
            }
        )
        return events
    if inventory is None:
        if not non_codex_due:
            return events
        try:
            summary = codex_oauth_refresh.inspect_codex_oauth_credential_health(
                config.codex_auth_file,
                buffer_seconds=config.codex_refresh_buffer_seconds,
            )
        except Exception as exc:
            summary = {
                "attempted": True,
                "health_status": "malformed",
                "error_class": exc.__class__.__name__,
                "error_message": _redacted_failure_message(str(exc)),
            }
        event = {
            "event": "codex_oauth_passive_health_inspection",
            "source_task": "provider_auth_health_poll",
            "observed_at": _utc_timestamp(),
            "environment": config.environment,
            **{key: value for key, value in summary.items() if key not in {"auth_file", "account_id"}},
        }
        observation = _build_passive_provider_auth_observation(
            config,
            event,
            provider="openai",
            auth_family="codex_oauth",
            auth_file=config.codex_auth_file,
            auth_file_source=config.codex_auth_file_source,
            credential_scope=summary.get("account_id"),
        )
        persisted, inserted_count, skip_error_class, skip_reason = _persist_passive_provider_auth_observation(
            config, observation
        )
        event["auth_observation_status"] = observation["status"]
        event["auth_observation_persisted"] = persisted
        event["auth_observation_inserted_count"] = inserted_count
        event["auth_observation_skip_error_class"] = skip_error_class
        event["auth_observation_skip_reason"] = skip_reason
        events.append(event)
        return events

    records = inventory.ordered_records(enabled_only=True)
    inventory_generation = codex_oauth_inventory_generation_digest(inventory)
    inspected_any = False
    for record in records:
        last_codex_attempt = state.codex_auth_health_last_attempt_monotonic_by_label.get(record.label)
        if (
            last_codex_attempt is not None
            and now_monotonic - last_codex_attempt < config.provider_auth_health_poll_interval_seconds
        ):
            continue
        inspected_any = True
        state.codex_auth_health_last_attempt_monotonic_by_label[record.label] = now_monotonic
        summary = _inspect_codex_inventory_record_health(record)
        event = {
            "event": "codex_oauth_passive_health_inspection",
            "source_task": "provider_auth_health_poll",
            "observed_at": _utc_timestamp(),
            "environment": config.environment,
            "codex_oauth_inventory_generation": inventory_generation,
            **summary,
        }
        persisted, inserted_count, skip_error_class, skip_reason = _persist_codex_passive_auth_observation(
            config,
            event,
            record=record,
        )
        event["auth_observation_status"] = summary["health_status"]
        event["auth_observation_persisted"] = persisted
        event["auth_observation_inserted_count"] = inserted_count
        event["auth_observation_skip_error_class"] = skip_error_class
        event["auth_observation_skip_reason"] = skip_reason
        usable = summary["health_status"] == "fresh"
        state.codex_auth_health_usable_by_label[record.label] = usable
        state.codex_auth_health_status_by_label[record.label] = summary["health_status"]
        events.append(event)
    if inspected_any or not records:
        events.append(
            _codex_account_aggregate_event(
                event_name="codex_oauth_health_aggregate",
                config=config,
                inventory_generation=inventory_generation,
                records=records,
                usable_by_label=state.codex_auth_health_usable_by_label,
                status_by_label=state.codex_auth_health_status_by_label,
            )
        )
    return events


def _run_kimi_usage_poll_task(
    config: ProviderStatusLoopConfig,
    state: SidecarTaskState,
    *,
    now_monotonic: float,
) -> Optional[Dict[str, Any]]:
    if not config.kimi_usage_poll_enabled:
        return None
    refresh_triggered = state.kimi_usage_refresh_pending
    last_attempt = state.kimi_usage_last_attempt_monotonic
    if (
        not refresh_triggered
        and last_attempt is not None
        and now_monotonic - last_attempt < config.kimi_usage_poll_interval_seconds
    ):
        return None

    state.kimi_usage_last_attempt_monotonic = now_monotonic
    state.kimi_usage_refresh_pending = False
    observed_at = datetime.now(timezone.utc)
    try:
        _summary_contract = _kimi_resolve_contract()
    except _KimiNativeContractError:
        _summary_contract = None
    _summary_usage_url = _kimi_resolve_endpoint_url(
        _summary_contract,
        "usages",
    )
    summary: Dict[str, Any] = {
        "attempted": True,
        "persisted": False,
        "skipped": False,
        "trigger": "oauth_refresh" if refresh_triggered else "interval",
        "credential_source": config.kimi_oauth_auth_file_source,
        "usage_url": _summary_usage_url,
        "observation_count": 0,
        "inserted_count": 0,
        "status_code": None,
        "attempt_count": 0,
        "retry_count": 0,
        "refresh_attempted": False,
        "refresh_succeeded": False,
        "telemetry_class": None,
        "telemetry_status": None,
        "error_class": None,
        "error_message": None,
    }
    try:
        fetched = _fetch_kimi_usage_payload(config)
        summary["status_code"] = fetched["status_code"]
        for field_name in (
            "attempt_count",
            "retry_count",
            "refresh_attempted",
            "refresh_succeeded",
        ):
            summary[field_name] = fetched.get(field_name, summary[field_name])
        payloads, parser_summary = _build_kimi_usage_rate_limit_payloads(
            config,
            observed_at=observed_at,
            response_body=fetched["payload"],
        )
        summary.update(parser_summary)
        summary["observation_count"] = len(payloads)
        if config.apply:
            summary["inserted_count"] = _persist_kimi_usage_observations(
                config,
                payloads,
            )
            summary["persisted"] = bool(payloads)
        if summary["telemetry_status"] in {
            "malformed",
            "missing_account_identity",
        }:
            summary["telemetry_class"] = "malformed_telemetry"
    except Exception as exc:
        summary["error_class"] = exc.__class__.__name__
        summary["error_message"] = _redacted_failure_message(str(exc))
        if isinstance(exc, KimiUsagePollError):
            summary["status_code"] = exc.status_code
            summary["telemetry_class"] = exc.telemetry_class
            summary["attempt_count"] = exc.attempt_count
            summary["retry_count"] = exc.retry_count
            summary["refresh_attempted"] = exc.refresh_attempted
            summary["refresh_succeeded"] = exc.refresh_succeeded
        elif isinstance(exc, kimi_oauth_refresh.KimiOAuthError):
            summary["telemetry_class"] = "auth"
        else:
            summary["telemetry_class"] = "malformed_telemetry"

    return {
        "event": "kimi_usage_poll",
        "observed_at": observed_at.isoformat().replace("+00:00", "Z"),
        "environment": config.environment,
        **summary,
    }


def _run_cursor_agent_usage_poll_task(
    config: ProviderStatusLoopConfig,
    state: SidecarTaskState,
    *,
    now_monotonic: float,
) -> Optional[Dict[str, Any]]:
    if not config.cursor_agent_usage_poll_enabled:
        return None
    last_attempt = state.cursor_agent_usage_last_attempt_monotonic
    if last_attempt is not None and now_monotonic - last_attempt < config.cursor_agent_usage_poll_interval_seconds:
        return None

    state.cursor_agent_usage_last_attempt_monotonic = now_monotonic
    observed_at = datetime.now(timezone.utc)
    grok_bot = grok_bot_reevaluation_checkpoint()
    summary: Dict[str, Any] = {
        "attempted": True,
        "persisted": False,
        "skipped": False,
        "usage_url": _cursor_agent_usage_url(config),
        "observation_count": 0,
        "inserted_count": 0,
        "status_code": None,
        "attempt_count": 0,
        "retry_count": 0,
        "telemetry_class": None,
        "telemetry_status": None,
        "error_class": None,
        "error_message": None,
        "weekly_grok_bot": grok_bot["status"],
        "weekly_grok_bot_quota_key": grok_bot["quota_key"],
        "weekly_grok_bot_reevaluation_ready": bool(grok_bot["reevaluation_ready"]),
        "last_good_state_retained": False,
    }
    try:
        fetched = _fetch_cursor_agent_usage_payload(config)
        summary["status_code"] = fetched["status_code"]
        summary["attempt_count"] = fetched.get("attempt_count", 1)
        summary["retry_count"] = fetched.get("retry_count", 0)
        payloads, parser_summary = _build_cursor_agent_usage_rate_limit_payloads(
            config,
            observed_at=observed_at,
            response_body=fetched["payload"],
            fetched=fetched,
        )
        summary.update(parser_summary)
        summary["observation_count"] = len(payloads)
        if config.apply:
            summary["inserted_count"] = _persist_cursor_agent_usage_observations(
                config,
                payloads,
            )
            summary["persisted"] = bool(payloads)
        if summary["telemetry_status"] in {
            "malformed",
            "missing_account_identity",
            "absent",
        }:
            summary["telemetry_class"] = "malformed_telemetry"
            summary["last_good_state_retained"] = True
    except Exception as exc:
        summary["error_class"] = exc.__class__.__name__
        summary["error_message"] = _redacted_failure_message(str(exc))
        summary["last_good_state_retained"] = True
        if isinstance(exc, CursorAgentUsagePollError):
            summary["status_code"] = exc.status_code
            summary["telemetry_class"] = exc.telemetry_class
            summary["attempt_count"] = exc.attempt_count
            summary["retry_count"] = exc.retry_count
        else:
            summary["telemetry_class"] = "malformed_telemetry"

    return {
        "event": "cursor_agent_usage_poll",
        "observed_at": observed_at.isoformat().replace("+00:00", "Z"),
        "environment": config.environment,
        **summary,
    }


def _chatgpt_conversation_init_poll_summary(
    *,
    collector_source: str,
    coverage_mode: str,
    coverage_scope: str,
) -> Dict[str, Any]:
    return {
        "attempted": True,
        "persisted": False,
        "skipped": False,
        "observation_count": 0,
        "inserted_count": 0,
        "status_code": None,
        "telemetry_class": None,
        "telemetry_status": None,
        "error_class": None,
        "error_message": None,
        "last_good_state_retained": False,
        "collector_source": collector_source,
        "request_method": "POST",
        "request_body_omitted": None,
        "request_body_omission_status": "not_observed",
        "has_model_message": False,
        "has_conversation_content": False,
        "coverage_mode": coverage_mode,
        "coverage_scope": coverage_scope,
        "coverage_status": "not_attempted",
        "capture_coverage_status": "not_attempted",
        "persistence_coverage_status": "not_attempted",
        "account_coverage": [],
        "bound_account_count": None,
        "fresh_capture_count": 0,
        "persisted_account_count": 0,
        "unmatched_binding_labels": [],
    }


def _is_canonical_codex_account_hash(value: Any) -> bool:
    return bool(
        isinstance(value, str)
        and len(value) == CODEX_OAUTH_ACCOUNT_HASH_LENGTH
        and all(character in "0123456789abcdef" for character in value)
    )


def _new_chatgpt_conversation_init_account_coverage(
    record: CodexOAuthCredentialRecord,
    *,
    binding_configured: bool,
) -> Dict[str, Any]:
    return {
        "account_label": record.label,
        "expected_account_hash": record.expected_account_hash,
        "binding_configured": binding_configured,
        "auth_status": "not_attempted",
        "capture_status": "not_attempted",
        "persistence_status": "not_attempted",
        "collector_written": False,
        "account_identity_verified": False,
        "verified_account_hash": None,
        "parser_account_identity_source": None,
        "observation_count": 0,
        "inserted_count": 0,
        "persisted": False,
        "fresh_capture": False,
        "status_code": None,
        "retry_after_seconds": None,
        "telemetry_class": None,
        "telemetry_status": None,
        "browser_challenge": False,
        "model_limits_state": "absent_unknown",
        "limits_progress_state": "absent_unknown",
        "blocked_features_state": "absent_unknown",
        "malformed_entry_count": 0,
        "valid_observation_count": 0,
        "projection_truncated": False,
        "malformed_collection_projection": False,
        "request_body_omitted": None,
        "error_class": None,
        "error_message": None,
        "cleanup_error_class": None,
        "cleanup_error_message": None,
        "collector_failure_reason": None,
        "history_usage": {
            "capture_status": "not_attempted",
            "attempt_count": 0,
            "inserted": 0,
            "deduplicated": 0,
            "quota_charge": False,
            "failure_reason": None,
        },
    }


def _set_chatgpt_account_failure(
    coverage: Dict[str, Any],
    *,
    stage: str,
    error_class: str,
    error_message: str,
    telemetry_class: Optional[str] = None,
    capture_status: str = "failed",
    status_field: str = "capture_status",
) -> None:
    coverage["failure_stage"] = stage
    coverage[status_field] = capture_status
    coverage["error_class"] = _redacted_summary_field(error_class)
    coverage["error_message"] = _redacted_failure_message(error_message)
    if telemetry_class is not None:
        coverage["telemetry_class"] = telemetry_class


def _set_chatgpt_account_capture_exception(
    coverage: Dict[str, Any],
    exc: Exception,
) -> None:
    coverage["cleanup_error_class"] = _redacted_summary_field(exc.__class__.__name__)
    coverage["cleanup_error_message"] = _redacted_failure_message(str(exc))
    collector_telemetry_class = coverage.get("telemetry_class")
    browser_challenge = coverage.get("browser_challenge") is True
    retry_after_seconds = _chatgpt_conversation_init_retry_after_seconds(getattr(exc, "retry_after_seconds", None))
    if retry_after_seconds is not None:
        coverage["retry_after_seconds"] = retry_after_seconds
    telemetry_class = getattr(exc, "telemetry_class", None)
    if isinstance(exc, (ImportError, ModuleNotFoundError)):
        stage = "dependency"
        telemetry_class = "dependency_unavailable"
        capture_status = "dependency_unavailable"
    elif telemetry_class == "auth":
        stage = "capture"
        capture_status = "auth_failed"
    elif telemetry_class == "dependency_unavailable":
        stage = "capture"
        capture_status = "dependency_unavailable"
    else:
        stage = "capture"
        telemetry_class = (
            collector_telemetry_class
            if browser_challenge and isinstance(collector_telemetry_class, str)
            else telemetry_class or "malformed_telemetry"
        )
        capture_status = "capture_failed"
    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        coverage["status_code"] = status_code
    _set_chatgpt_account_failure(
        coverage,
        stage=stage,
        error_class=exc.__class__.__name__,
        error_message=str(exc),
        telemetry_class=telemetry_class,
        capture_status=capture_status,
    )


def _chatgpt_conversation_init_retry_after_seconds(
    value: Any,
) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(seconds) or seconds < 0:
        return None
    return seconds


def _chatgpt_conversation_init_is_throttled(
    coverage: Mapping[str, Any],
) -> bool:
    if coverage.get("browser_challenge") is True:
        return True
    status_code = coverage.get("status_code")
    try:
        if status_code is not None and not isinstance(status_code, bool) and int(status_code) == 429:
            return True
    except (TypeError, ValueError):
        pass

    for key in (
        "telemetry_status",
        "telemetry_class",
        "capture_status",
        "error_class",
    ):
        value = coverage.get(key)
        if not isinstance(value, str):
            continue
        normalized = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
        if (
            normalized
            in {
                "browser_challenge",
                "challenge",
                "captcha",
                "rate_limit",
                "rate_limited",
                "throttle",
                "throttled",
            }
            or "challenge" in normalized
            or "captcha" in normalized
        ):
            return True
    return False


def _chatgpt_conversation_init_throttle_seconds(
    coverage: Mapping[str, Any],
) -> float:
    retry_after_seconds = _chatgpt_conversation_init_retry_after_seconds(coverage.get("retry_after_seconds"))
    if retry_after_seconds is None:
        return DEFAULT_CHATGPT_CONVERSATION_INIT_THROTTLE_BACKOFF_SECONDS
    return max(
        DEFAULT_CHATGPT_CONVERSATION_INIT_THROTTLE_BACKOFF_SECONDS,
        retry_after_seconds,
    )


def _chatgpt_conversation_init_canonical_profile_path(
    value: Any,
) -> Optional[str]:
    if not isinstance(value, (str, os.PathLike)):
        return None
    try:
        raw_path = os.fspath(value)
    except TypeError:
        return None
    if not isinstance(raw_path, str) or not raw_path.strip():
        return None
    try:
        path = Path(raw_path).expanduser().resolve(strict=False)
    except (OSError, RuntimeError):
        path = Path(os.path.abspath(os.path.expanduser(raw_path)))
    return os.path.normcase(str(path))


def _chatgpt_conversation_init_cdp_session_key(
    value: Any,
) -> Optional[str]:
    if not isinstance(value, str) or not value.strip():
        return None
    raw_endpoint = value.strip()
    try:
        parsed = urlsplit(raw_endpoint)
    except ValueError:
        parsed = None
    if parsed is not None and parsed.scheme and parsed.netloc:
        endpoint = f"{parsed.scheme.lower()}://{parsed.netloc.lower()}" f"{parsed.path.rstrip('/')}"
        if parsed.query:
            endpoint = f"{endpoint}?{parsed.query}"
    else:
        endpoint = raw_endpoint.rstrip("/")
    return f"cdp:{endpoint}" if endpoint else None


def _chatgpt_conversation_init_session_keys(
    binding: ChatGPTConversationInitAccountBinding,
    *,
    account_label: str,
) -> tuple[str, ...]:
    keys: List[str] = []
    profile_path = _chatgpt_conversation_init_canonical_profile_path(getattr(binding, "oracle_profile_path", None))
    if profile_path:
        keys.append(f"profile:{profile_path}")
    cdp_key = _chatgpt_conversation_init_cdp_session_key(getattr(binding, "cdp_endpoint", None))
    if cdp_key:
        keys.append(cdp_key)
    if not keys:
        page_target_id = getattr(binding, "page_target_id", None)
        if isinstance(page_target_id, str) and page_target_id.strip():
            keys.append(f"target:{page_target_id.strip()}")
    if not keys:
        keys.append(f"account:{account_label}")
    return tuple(dict.fromkeys(keys))


def _chatgpt_conversation_init_session_cooldown_active(
    state: SidecarTaskState,
    session_keys: Sequence[str],
    *,
    now_monotonic: float,
) -> bool:
    for session_key in session_keys:
        cooldown_until = state.chatgpt_conversation_init_cooldown_until_monotonic_by_session.get(session_key)
        if cooldown_until is not None and now_monotonic < cooldown_until:
            return True
    return False


def _set_chatgpt_conversation_init_cooldown(
    state: SidecarTaskState,
    *,
    session_keys: Sequence[str],
    capture_completed_monotonic: float,
    coverage: Mapping[str, Any],
) -> None:
    cooldown_until = capture_completed_monotonic + _chatgpt_conversation_init_throttle_seconds(coverage)
    for session_key in session_keys:
        prior_cooldown_until = state.chatgpt_conversation_init_cooldown_until_monotonic_by_session.get(session_key)
        if prior_cooldown_until is None or cooldown_until > prior_cooldown_until:
            state.chatgpt_conversation_init_cooldown_until_monotonic_by_session[session_key] = cooldown_until


def _append_chatgpt_conversation_init_cooldown_skip(
    summary: Dict[str, Any],
    record: CodexOAuthCredentialRecord,
    *,
    binding_configured: bool,
) -> None:
    coverage = _new_chatgpt_conversation_init_account_coverage(
        record,
        binding_configured=binding_configured,
    )
    if binding_configured:
        _set_chatgpt_account_failure(
            coverage,
            stage="shared_session_throttle",
            error_class="ChatGPTConversationInitSharedSessionCooldown",
            error_message=(
                "Conversation-init capture skipped because the shared "
                "browser session is cooling down after a throttle."
            ),
            telemetry_class="throttled",
            capture_status="shared_session_cooldown",
        )
    else:
        _set_chatgpt_account_failure(
            coverage,
            stage="binding",
            error_class="ChatGPTConversationInitBindingMissing",
            error_message=(f"No browser binding configured for Codex OAuth account " f"'{record.label}'."),
            telemetry_class="configuration",
            capture_status="missing_binding",
        )
    summary["account_coverage"].append(coverage)


def _chatgpt_account_coverage_status(success_count: int, total_count: int) -> str:
    if not total_count:
        return "no_enabled_accounts"
    if success_count == total_count:
        return "complete"
    return "partial" if success_count else "failed"


def _chatgpt_request_body_omission_summary(
    values: Sequence[Any],
) -> tuple[Optional[bool], str]:
    observed = [value for value in values if isinstance(value, bool)]
    if not observed:
        return None, "not_observed"
    if all(value == observed[0] for value in observed):
        return observed[0], "observed"
    return None, "mixed"


def _chatgpt_native_capture_request_body_omitted(
    collector_summary: Mapping[str, Any],
) -> Optional[bool]:
    native_capture = collector_summary.get("native_capture")
    if not isinstance(native_capture, Mapping):
        return None
    request_body_omitted = native_capture.get("request_body_omitted")
    return request_body_omitted if isinstance(request_body_omitted, bool) else None


def _stamp_chatgpt_conversation_init_account_hash(
    payloads: Sequence[tuple[Any, ...]],
    *,
    parser_summary: Mapping[str, Any],
    account_hash: str,
) -> List[tuple[Any, ...]]:
    identity_source = parser_summary.get("account_identity_source")
    if identity_source not in {
        "provider_payload",
        "native_request_header",
    }:
        raise ValueError("Bound conversation-init parser returned no bound identity.")
    if not parser_summary.get("account_identity_hashed"):
        raise ValueError("Bound conversation-init parser returned no bound identity.")
    if identity_source == "native_request_header" and (
        not parser_summary.get("account_identity_verified") or parser_summary.get("account_hash") != account_hash
    ):
        raise ValueError("Bound conversation-init parser returned unverified native identity.")

    stamped: List[tuple[Any, ...]] = []
    for payload in payloads:
        if len(payload) < 4:
            raise ValueError("Bound conversation-init parser returned an invalid insert tuple.")
        stamped.append(tuple(payload[:3]) + (account_hash,) + tuple(payload[4:]))
    return stamped


def _chatgpt_conversation_init_collection_state(value: Any) -> str:
    if value in _CHATGPT_COLLECTION_STATE_VALUES:
        return str(value)
    return "malformed"


def _chatgpt_conversation_init_diagnostic_count(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    try:
        count = int(value)
    except (TypeError, ValueError, OverflowError):
        return 0
    return max(0, min(count, _CHATGPT_COLLECTION_DIAGNOSTIC_COUNT_LIMIT))


def _record_chatgpt_collector_summary(
    coverage: Dict[str, Any],
    collector_summary: Mapping[str, Any],
) -> None:
    coverage["collector_written"] = bool(collector_summary.get("written"))
    coverage["status_code"] = collector_summary.get("status_code")
    coverage["retry_after_seconds"] = _chatgpt_conversation_init_retry_after_seconds(
        collector_summary.get("retry_after_seconds")
    )
    coverage["telemetry_class"] = collector_summary.get("telemetry_class")
    coverage["telemetry_status"] = collector_summary.get("telemetry_status")
    coverage["browser_challenge"] = bool(collector_summary.get("browser_challenge"))
    coverage["request_body_omitted"] = _chatgpt_native_capture_request_body_omitted(collector_summary)
    coverage["account_identity_verified"] = bool(collector_summary.get("account_identity_verified"))
    coverage["verified_account_hash"] = collector_summary.get("account_hash")
    for field_name in (
        "model_limits_state",
        "limits_progress_state",
        "blocked_features_state",
    ):
        coverage[field_name] = _chatgpt_conversation_init_collection_state(collector_summary.get(field_name))
    for field_name in ("malformed_entry_count", "valid_observation_count"):
        coverage[field_name] = _chatgpt_conversation_init_diagnostic_count(collector_summary.get(field_name))
    coverage["projection_truncated"] = bool(collector_summary.get("projection_truncated"))
    coverage["malformed_collection_projection"] = bool(collector_summary.get("malformed_collection_projection"))
    coverage["collector_failure_reason"] = _redacted_summary_field(collector_summary.get("failure_reason"))


def _collect_bound_chatgpt_conversation_init_account(  # noqa: PLR0915 - bounded account capture
    config: ProviderStatusLoopConfig,
    record: CodexOAuthCredentialRecord,
    binding: ChatGPTConversationInitAccountBinding,
    *,
    observed_at: datetime,
    state: SidecarTaskState,
) -> tuple[List[tuple[Any, ...]], Dict[str, Any]]:
    coverage = _new_chatgpt_conversation_init_account_coverage(
        record,
        binding_configured=True,
    )

    try:
        auth_record = record
        if binding.auth_file_path is not None:
            auth_path = Path(binding.auth_file_path).expanduser()
            auth_record = replace(
                record,
                auth_path=auth_path,
                lock_path=Path(f"{auth_path}.lock"),
            )
        credential = (
            _get_sidecar_cycle_codex_snapshot(auth_record)
            if auth_record is record
            else load_codex_oauth_credential(auth_record)
        )
        if credential.account_hash != record.expected_account_hash:
            _set_chatgpt_account_failure(
                coverage,
                stage="auth_identity",
                error_class="CodexOAuthIdentityMismatchError",
                error_message=(
                    f"Codex OAuth credential '{record.label}' does not match " "its configured account identity."
                ),
                telemetry_class="auth",
                capture_status="auth_mismatch",
            )
            return [], coverage
        coverage["auth_status"] = "verified"
    except Exception as exc:
        _set_chatgpt_account_failure(
            coverage,
            stage="auth",
            error_class=exc.__class__.__name__,
            error_message=str(exc),
            telemetry_class="auth",
            capture_status="auth_failed",
        )
        return [], coverage

    collector_summary: Optional[Mapping[str, Any]] = None
    capture_complete = False
    completed_payloads: List[tuple[Any, ...]] = []
    try:
        source_parent = Path(config.chatgpt_conversation_init_source_path).expanduser().parent
        source_parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=f".conversation-init-{record.expected_account_hash}-",
            dir=str(source_parent),
        ) as snapshot_dir:
            snapshot_path = str(Path(snapshot_dir) / "snapshot.json")
            try:
                with _chatgpt_oracle_browser_binding(
                    binding,
                    history_task_state=state,
                ) as history_binding:
                    # Dedicated Oracle session for native history. Sharing the
                    # conversation-init session leftover Fetch/cleanup otherwise
                    # aborts reconstructable GET bodies.
                    _capture_chatgpt_native_history_usage(
                        config,
                        record,
                        history_binding,
                        coverage,
                        auth_headers={
                            "Authorization": f"Bearer {credential.access_token}",
                            "ChatGPT-Account-Id": credential.account_id,
                        },
                    )
            except OracleBrowserCleanupError as exc:
                history_usage = coverage.setdefault(
                    "history_usage",
                    {
                        "capture_status": "not_attempted",
                        "attempt_count": 0,
                        "inserted": 0,
                        "deduplicated": 0,
                        "quota_charge": False,
                        "failure_reason": None,
                    },
                )
                if history_usage.get("capture_status") in (
                    None,
                    "not_attempted",
                ):
                    history_usage["capture_status"] = "capture_failed"
                    history_usage["failure_reason"] = exc.__class__.__name__
                history_usage["cleanup_unproven"] = True
                history_usage["cleanup_error_class"] = _redacted_summary_field(exc.__class__.__name__)
                if history_usage.get("error_class") is None:
                    history_usage["error_class"] = _redacted_summary_field(exc.__class__.__name__)
                coverage["cleanup_error_class"] = _redacted_summary_field(exc.__class__.__name__)
                coverage["cleanup_error_message"] = _redacted_failure_message(str(exc))
            with _chatgpt_oracle_browser_binding(
                binding,
                history_task_state=state,
            ) as resolved_binding:
                collector_summary = collect_conversation_init_snapshot_from_oracle_browser(
                    snapshot_path,
                    cdp_endpoint=resolved_binding.cdp_endpoint,
                    page_target_id=resolved_binding.page_target_id,
                    expected_account_hash=record.expected_account_hash,
                    auth_headers={
                        "Authorization": f"Bearer {credential.access_token}",
                        "ChatGPT-Account-Id": credential.account_id,
                    },
                    timeout_seconds=(DEFAULT_CHATGPT_CONVERSATION_INIT_BROWSER_TIMEOUT_SECONDS),
                    request_url=config.chatgpt_conversation_init_url,
                )
                _record_chatgpt_collector_summary(coverage, collector_summary)
                verified_account_hash = coverage["verified_account_hash"]

                if not coverage["collector_written"]:
                    identity_error = collector_summary.get("account_identity_verification_error")
                    if identity_error not in (
                        "account_identity_mismatch",
                        "missing_authoritative_account_id",
                        "conflicting_authoritative_account_id",
                    ):
                        identity_error = None
                    coverage["account_identity_verification_error"] = identity_error
                    _set_chatgpt_account_failure(
                        coverage,
                        stage="capture",
                        error_class=(
                            collector_summary.get("error_class")
                            or collector_summary.get("failure_reason")
                            or identity_error
                            or "ChatGPTConversationInitCaptureNotWritten"
                        ),
                        error_message=(
                            collector_summary.get("error_message")
                            or identity_error
                            or "Current conversation-init capture was not written."
                        ),
                        telemetry_class=collector_summary.get("telemetry_class"),
                        capture_status=(
                            "dependency_unavailable"
                            if collector_summary.get("telemetry_class") == "dependency_unavailable"
                            else "capture_failed"
                        ),
                    )
                    return [], coverage

                identity_failure: Optional[tuple[str, str, str]] = None
                if not coverage["account_identity_verified"]:
                    identity_failure = (
                        "ChatGPTConversationInitIdentityUnverified",
                        "Conversation-init capture did not verify the browser " "account identity.",
                        "identity_unverified",
                    )
                elif (
                    not _is_canonical_codex_account_hash(verified_account_hash)
                    or verified_account_hash != record.expected_account_hash
                ):
                    identity_failure = (
                        "ChatGPTConversationInitIdentityMismatch",
                        "Conversation-init capture returned an invalid or " "unexpected account identity hash.",
                        "identity_mismatch",
                    )
                if identity_failure is not None:
                    _set_chatgpt_account_failure(
                        coverage,
                        stage="identity",
                        error_class=identity_failure[0],
                        error_message=identity_failure[1],
                        telemetry_class="auth",
                        capture_status=identity_failure[2],
                    )
                    return [], coverage

                payloads, parser_summary = collect_conversation_init_observations(
                    snapshot_path,
                    observed_at=observed_at,
                    request_url=config.chatgpt_conversation_init_url,
                )
                coverage["parser_account_identity_source"] = parser_summary.get("account_identity_source")
                if not payloads:
                    _set_chatgpt_account_failure(
                        coverage,
                        stage="parse",
                        error_class="ChatGPTConversationInitNoCurrentObservations",
                        error_message=(
                            "Current identity-verified conversation-init capture " "produced no observations."
                        ),
                        telemetry_class=parser_summary.get("telemetry_class"),
                        capture_status="parse_failed",
                    )
                    return [], coverage

                bound_payloads = _stamp_chatgpt_conversation_init_account_hash(
                    payloads,
                    parser_summary=parser_summary,
                    account_hash=record.expected_account_hash,
                )
                coverage["observation_count"] = len(bound_payloads)
                coverage["fresh_capture"] = True
                coverage["capture_status"] = "parsed"
                capture_complete = True
                completed_payloads = bound_payloads
        if capture_complete:
            return completed_payloads, coverage
    except OracleBrowserCleanupError as exc:
        coverage["cleanup_error_class"] = _redacted_summary_field(exc.__class__.__name__)
        coverage["cleanup_error_message"] = _redacted_failure_message(str(exc))
        if capture_complete:
            return completed_payloads, coverage
        if collector_summary is not None:
            _record_chatgpt_collector_summary(coverage, collector_summary)
            coverage["collector_written"] = False
            coverage["fresh_capture"] = False
        _set_chatgpt_account_capture_exception(coverage, exc)
        return [], coverage
    except Exception as exc:
        if capture_complete:
            coverage["cleanup_error_class"] = _redacted_summary_field(exc.__class__.__name__)
            coverage["cleanup_error_message"] = _redacted_failure_message(str(exc))
            return completed_payloads, coverage
        if collector_summary is not None:
            _record_chatgpt_collector_summary(coverage, collector_summary)
            coverage["collector_written"] = False
            coverage["fresh_capture"] = False
        _set_chatgpt_account_capture_exception(coverage, exc)
        return [], coverage


def _run_chatgpt_conversation_init_bound_poll(  # noqa: PLR0915
    config: ProviderStatusLoopConfig,
    summary: Dict[str, Any],
    *,
    observed_at: datetime,
    state: SidecarTaskState,
) -> None:
    try:
        inventory = _require_codex_oauth_inventory(config)
    except Exception as exc:
        summary["coverage_status"] = "inventory_unavailable"
        summary["capture_coverage_status"] = "inventory_unavailable"
        summary["persistence_coverage_status"] = "inventory_unavailable"
        summary["error_class"] = exc.__class__.__name__
        summary["error_message"] = _redacted_failure_message(str(exc))
        summary["telemetry_class"] = "auth"
        return

    records = inventory.ordered_records(enabled_only=True)
    bindings = config.chatgpt_conversation_init_account_bindings or {}
    labels = {record.label for record in records}
    summary["bound_account_count"] = len(records)
    summary["unmatched_binding_labels"] = sorted(label for label in bindings if label not in labels)

    for record in records:
        binding = bindings.get(record.label)
        if binding is None:
            coverage = _new_chatgpt_conversation_init_account_coverage(
                record,
                binding_configured=False,
            )
            _set_chatgpt_account_failure(
                coverage,
                stage="binding",
                error_class="ChatGPTConversationInitBindingMissing",
                error_message=(f"No browser binding configured for Codex OAuth account " f"'{record.label}'."),
                telemetry_class="configuration",
                capture_status="missing_binding",
            )
            coverage["history_usage"]["capture_status"] = "missing_binding"
            coverage["history_usage"]["failure_reason"] = "missing_binding"
            if config.apply:
                try:
                    _persist_chatgpt_history_coverage_gap(
                        config,
                        collector_account_id=record.expected_account_hash,
                        reason="missing_binding",
                        source_id=record.expected_account_hash,
                    )
                    coverage["history_usage"]["ledger_gap"] = "recorded"
                except Exception as exc:
                    coverage["history_usage"]["ledger_gap"] = "record_failed"
                    coverage["history_usage"]["error_class"] = exc.__class__.__name__
            summary["account_coverage"].append(coverage)
            continue

        session_keys = _chatgpt_conversation_init_session_keys(
            binding,
            account_label=record.label,
        )
        if _chatgpt_conversation_init_session_cooldown_active(
            state,
            session_keys,
            now_monotonic=time.monotonic(),
        ):
            summary["last_good_state_retained"] = True
            _append_chatgpt_conversation_init_cooldown_skip(
                summary,
                record,
                binding_configured=True,
            )
            continue

        payloads, coverage = _collect_bound_chatgpt_conversation_init_account(
            config,
            record,
            binding,
            observed_at=observed_at,
            state=state,
        )
        capture_completed_monotonic = time.monotonic()

        summary["observation_count"] += coverage["observation_count"]
        if payloads and config.apply:
            try:
                coverage["inserted_count"] = _persist_chatgpt_conversation_init_observations(
                    config,
                    payloads,
                )
                coverage["persisted"] = True
                coverage["persistence_status"] = "persisted"
                summary["inserted_count"] += coverage["inserted_count"]
                summary["persisted"] = True
            except Exception as exc:
                skipped = isinstance(
                    exc,
                    probes.ProviderStatusDatabaseWriteSkipped,
                )
                persistence_status = "database_write_skipped" if skipped else "database_write_failed"
                _set_chatgpt_account_failure(
                    coverage,
                    stage="persistence",
                    error_class=exc.__class__.__name__,
                    error_message=str(exc),
                    telemetry_class=persistence_status,
                    capture_status=persistence_status,
                    status_field="persistence_status",
                )
                summary["skipped"] = summary["skipped"] or skipped
                summary["last_good_state_retained"] = True
        elif payloads:
            coverage["persistence_status"] = "not_applied"
        summary["account_coverage"].append(coverage)
        if _chatgpt_conversation_init_is_throttled(coverage):
            summary["last_good_state_retained"] = True
            _set_chatgpt_conversation_init_cooldown(
                state,
                session_keys=session_keys,
                capture_completed_monotonic=capture_completed_monotonic,
                coverage=coverage,
            )

    fresh_capture_count = sum(1 for coverage in summary["account_coverage"] if coverage.get("fresh_capture"))
    persisted_account_count = sum(1 for coverage in summary["account_coverage"] if coverage.get("persisted"))
    summary["fresh_capture_count"] = fresh_capture_count
    summary["persisted_account_count"] = persisted_account_count
    capture_status = _chatgpt_account_coverage_status(
        fresh_capture_count,
        len(records),
    )
    persistence_status = (
        "not_applied"
        if not config.apply
        else _chatgpt_account_coverage_status(
            persisted_account_count,
            len(records),
        )
    )
    summary["capture_coverage_status"] = capture_status
    summary["persistence_coverage_status"] = persistence_status
    (
        summary["request_body_omitted"],
        summary["request_body_omission_status"],
    ) = _chatgpt_request_body_omission_summary(
        [coverage.get("request_body_omitted") for coverage in summary["account_coverage"]]
    )
    if not records:
        summary["coverage_status"] = "no_enabled_accounts"
    elif not config.apply:
        summary["coverage_status"] = capture_status
    elif capture_status == "complete" and persistence_status == "complete":
        summary["coverage_status"] = "complete"
    elif fresh_capture_count or persisted_account_count:
        summary["coverage_status"] = "partial"
    else:
        summary["coverage_status"] = "failed"


def _run_chatgpt_conversation_init_poll_task(  # noqa: PLR0915
    config: ProviderStatusLoopConfig,
    state: SidecarTaskState,
    *,
    now_monotonic: float,
) -> Optional[Dict[str, Any]]:
    if not config.chatgpt_conversation_init_poll_enabled:
        return None
    last_attempt = state.chatgpt_conversation_init_last_attempt_monotonic
    if (
        last_attempt is not None
        and now_monotonic - last_attempt < config.chatgpt_conversation_init_poll_interval_seconds
    ):
        return None
    state.chatgpt_conversation_init_last_attempt_monotonic = now_monotonic
    observed_at = datetime.now(timezone.utc)
    bound_mode = config.chatgpt_conversation_init_account_bindings is not None
    summary = _chatgpt_conversation_init_poll_summary(
        collector_source=("oracle_browser_bound_per_account" if bound_mode else "file"),
        coverage_mode="bound_live" if bound_mode else "file_only_legacy",
        coverage_scope=("enabled_codex_oauth_inventory_accounts" if bound_mode else "single_configured_snapshot"),
    )
    if bound_mode:
        _run_chatgpt_conversation_init_bound_poll(
            config,
            summary,
            observed_at=observed_at,
            state=state,
        )
    else:
        try:
            payloads, parser_summary = collect_conversation_init_observations(
                config.chatgpt_conversation_init_source_path,
                observed_at=observed_at,
                request_url=config.chatgpt_conversation_init_url,
            )
            summary.update(parser_summary)
            summary["observation_count"] = len(payloads)
            body_omitted = summary.get("request_body_omitted")
            summary["request_body_omission_status"] = "observed" if isinstance(body_omitted, bool) else "not_observed"
            summary["capture_coverage_status"] = "legacy_file_snapshot" if payloads else "no_current_snapshot"
            if config.apply and payloads:
                summary["persistence_coverage_status"] = "attempted"
                summary["inserted_count"] = _persist_chatgpt_conversation_init_observations(
                    config,
                    payloads,
                )
                summary["persisted"] = True
                summary["persistence_coverage_status"] = "persisted"
            elif payloads:
                summary["persistence_coverage_status"] = "not_applied"
            if payloads:
                summary["coverage_status"] = "single_snapshot"
            else:
                summary["coverage_status"] = "no_current_snapshot"
                summary["last_good_state_retained"] = True
                if summary.get("telemetry_class") is None:
                    status = summary.get("telemetry_status")
                    if status == "auth":
                        summary["telemetry_class"] = "auth"
                    elif status in {"malformed", "missing_account_identity"}:
                        summary["telemetry_class"] = "malformed_telemetry"
                    elif status:
                        summary["telemetry_class"] = "http_error"
        except probes.ProviderStatusDatabaseWriteSkipped as exc:
            summary["error_class"] = exc.__class__.__name__
            summary["error_message"] = _redacted_failure_message(str(exc))
            summary["telemetry_class"] = "database_write_skipped"
            summary["skipped"] = True
            summary["last_good_state_retained"] = True
            summary["coverage_status"] = "database_write_skipped"
            summary["persistence_coverage_status"] = "database_write_skipped"
        except Exception as exc:
            summary["error_class"] = exc.__class__.__name__
            summary["error_message"] = _redacted_failure_message(str(exc))
            summary["last_good_state_retained"] = True
            if summary["persistence_coverage_status"] == "attempted":
                summary["coverage_status"] = "database_write_failed"
                summary["persistence_coverage_status"] = "database_write_failed"
                summary["telemetry_class"] = "database_write_failed"
            else:
                summary["coverage_status"] = "no_current_snapshot"
                if isinstance(exc, ChatGPTConversationInitError):
                    summary["status_code"] = exc.status_code
                    summary["telemetry_class"] = exc.telemetry_class
                else:
                    summary["telemetry_class"] = "malformed_telemetry"

    return {
        "event": "chatgpt_conversation_init_poll",
        "observed_at": observed_at.isoformat().replace("+00:00", "Z"),
        "environment": config.environment,
        **summary,
    }


def _alibaba_subscription_refresh_due(
    config: ProviderStatusLoopConfig,
    state: SidecarTaskState,
    *,
    now_monotonic: float,
    credential_fingerprint: str,
    observed_at: datetime,
) -> bool:
    auth_changed = state.alibaba_auth_fingerprint != credential_fingerprint
    state.alibaba_auth_fingerprint = credential_fingerprint
    interval_due = False
    subscription = state.alibaba_subscription_payload
    if subscription is not None:
        try:
            start_at, end_at = _alibaba_subscription_interval(subscription)
        except ValueError:
            interval_due = True
        else:
            lead_seconds = _alibaba_subscription_refresh_lead_seconds(subscription)
            # Due before either boundary can invalidate the cache: not yet
            # inside the interval, or inside the lead window before end_at.
            interval_due = bool(
                observed_at < start_at
                or observed_at >= end_at - timedelta(seconds=lead_seconds)
            )
    return bool(
        auth_changed
        or subscription is None
        or interval_due
        or state.alibaba_subscription_last_attempt_monotonic is None
        or now_monotonic - state.alibaba_subscription_last_attempt_monotonic
        >= config.alibaba_subscription_poll_interval_seconds
    )


def _merge_alibaba_fetch_summary(
    summary: Dict[str, Any],
    fetched: Mapping[str, Any],
    *,
    endpoint: str,
) -> None:
    summary[f"{endpoint}_status_code"] = fetched["status_code"]
    summary[f"{endpoint}_attempt_count"] = fetched.get("attempt_count", 1)
    summary[f"{endpoint}_retry_count"] = fetched.get("retry_count", 0)
    summary["mint_attempted"] = bool(summary["mint_attempted"] or fetched.get("mint_attempted"))
    summary["mint_succeeded"] = bool(summary["mint_succeeded"] or fetched.get("mint_succeeded"))
    summary["refresh_attempted"] = bool(summary["refresh_attempted"] or fetched.get("refresh_attempted"))
    summary["refresh_succeeded"] = bool(summary["refresh_succeeded"] or fetched.get("refresh_succeeded"))


def _alibaba_reset_card_timestamp(value: Optional[datetime]) -> Optional[str]:
    if value is None:
        return None
    return value.isoformat().replace("+00:00", "Z")


def _new_alibaba_reset_card_inventory_summary() -> Dict[str, Any]:
    return {
        "attempted": False,
        "collected": False,
        "persisted": False,
        "status_code": None,
        "attempt_count": 0,
        "retry_count": 0,
        "visible_count": None,
        "available_count": None,
        "observation_count": 0,
        "inserted_count": 0,
        "telemetry_class": None,
        "telemetry_status": None,
        "error_endpoint": None,
        "error_class": None,
        "error_message": None,
        "freshness_at": None,
        "freshness_status": "unavailable",
        "current_provider_evidence": False,
        "stale_inventory_reused": False,
        "inventory_state_unchanged": True,
        "mint_attempted": False,
        "mint_succeeded": False,
        "refresh_attempted": False,
        "refresh_succeeded": False,
    }


def _record_alibaba_reset_card_inventory_failure(
    summary: Dict[str, Any],
    exc: BaseException,
    *,
    last_success_at: Optional[datetime],
) -> None:
    """Record an inventory failure without promoting stored cards to current evidence."""
    summary["attempted"] = True
    summary["collected"] = False
    summary["persisted"] = False
    summary["visible_count"] = None
    summary["available_count"] = None
    summary["observation_count"] = 0
    summary["inserted_count"] = 0
    summary["telemetry_status"] = "degraded"
    summary["current_provider_evidence"] = False
    summary["stale_inventory_reused"] = False
    summary["inventory_state_unchanged"] = True
    summary["freshness_at"] = _alibaba_reset_card_timestamp(last_success_at)
    summary["freshness_status"] = "stale" if last_success_at is not None else "unavailable"
    summary["error_class"] = exc.__class__.__name__
    summary["error_message"] = _redacted_failure_message(str(exc))
    if isinstance(exc, AlibabaQuotaPollError):
        summary["telemetry_class"] = exc.telemetry_class
        summary["error_endpoint"] = exc.endpoint
        summary["status_code"] = exc.status_code
        summary["attempt_count"] = exc.attempt_count
        summary["retry_count"] = exc.retry_count
        summary["mint_attempted"] = bool(summary.get("mint_attempted") or exc.mint_attempted)
        summary["mint_succeeded"] = bool(summary.get("mint_succeeded") or exc.mint_succeeded)
        summary["refresh_attempted"] = bool(summary.get("refresh_attempted") or exc.refresh_attempted)
        summary["refresh_succeeded"] = bool(summary.get("refresh_succeeded") or exc.refresh_succeeded)
    elif isinstance(exc, probes.ProviderStatusDatabaseWriteSkipped):
        summary["telemetry_class"] = "database_write_skipped"
        summary["error_endpoint"] = "database"
    elif isinstance(exc, ValueError):
        summary["telemetry_class"] = "malformed_telemetry"
        summary["error_endpoint"] = "reset_cards"
    else:
        summary["telemetry_class"] = "internal"
        summary["error_endpoint"] = "reset_cards"


def _mark_alibaba_reset_card_inventory_not_collected(
    summary: Dict[str, Any],
    *,
    last_success_at: Optional[datetime],
    reason: str,
) -> None:
    summary["attempted"] = False
    summary["collected"] = False
    summary["persisted"] = False
    summary["telemetry_status"] = "not_collected"
    summary["telemetry_class"] = "not_collected"
    summary["error_class"] = "AlibabaResetCardInventoryNotCollected"
    summary["error_message"] = reason
    summary["freshness_at"] = _alibaba_reset_card_timestamp(last_success_at)
    summary["freshness_status"] = "stale" if last_success_at is not None else "unavailable"
    summary["current_provider_evidence"] = False
    summary["stale_inventory_reused"] = False
    summary["inventory_state_unchanged"] = True


def _collect_alibaba_current_quota(
    config: ProviderStatusLoopConfig,
    state: SidecarTaskState,
    summary: Dict[str, Any],
    *,
    now_monotonic: float,
    observed_at: datetime,
) -> Optional[Dict[str, Any]]:
    """Fetch and normalize current usage. Reset-card inventory is not collected here."""
    auth = _load_alibaba_ram_auth(config)
    summary["auth_source"] = auth["auth_source"]
    summary["credential_reloaded"] = bool(auth["credential_reloaded"])
    session, credential_reset = _ensure_alibaba_console_session(
        state,
        auth=auth,
    )
    summary["credential_reset"] = credential_reset
    summary["token_cached"] = bool(session.access_token)
    subscription_due = _alibaba_subscription_refresh_due(
        config,
        state,
        now_monotonic=now_monotonic,
        credential_fingerprint=str(auth["credential_fingerprint"]),
        observed_at=observed_at,
    )
    if subscription_due:
        state.alibaba_subscription_last_attempt_monotonic = now_monotonic
        previous_subscription = state.alibaba_subscription_payload
        try:
            fetched_subscription = _fetch_alibaba_quota_payload(
                config,
                api_name=ALIBABA_TOKEN_PLAN_SUBSCRIPTION_API,
                endpoint="subscription",
                auth=auth,
                session=session,
                task_state=state,
            )
            _merge_alibaba_fetch_summary(
                summary,
                fetched_subscription,
                endpoint="subscription",
            )
            parsed_subscription = _parse_alibaba_subscription_payload(
                fetched_subscription["payload"],
            )
            _require_alibaba_subscription_usable(parsed_subscription, observed_at)
        except Exception:
            if _alibaba_subscription_is_usable(previous_subscription, observed_at):
                state.alibaba_subscription_payload = previous_subscription
            else:
                state.alibaba_subscription_payload = None
            raise
        state.alibaba_subscription_payload = parsed_subscription
        summary["subscription_refreshed"] = True
        summary["subscription_freshness_status"] = "fresh"

    subscription = state.alibaba_subscription_payload
    if not _alibaba_subscription_is_usable(subscription, observed_at):
        state.alibaba_subscription_payload = None
        raise ValueError("Alibaba Token Plan subscription metadata is unavailable.")
    if summary.get("subscription_freshness_status") != "fresh":
        summary["subscription_freshness_status"] = "stale"

    fetched_usage = _fetch_alibaba_quota_payload(
        config,
        api_name=ALIBABA_TOKEN_PLAN_USAGE_API,
        endpoint="usage",
        auth=auth,
        session=session,
        task_state=state,
    )
    _merge_alibaba_fetch_summary(summary, fetched_usage, endpoint="usage")
    payloads = _build_alibaba_quota_rate_limit_payloads(
        config,
        observed_at=observed_at,
        usage_payload=fetched_usage["payload"],
        subscription=subscription,
        auth_source=str(auth["auth_source"]),
    )
    summary["observation_count"] = len(payloads)
    if config.apply:
        summary["inserted_count"] = _persist_alibaba_quota_observations(
            config,
            payloads,
        )
        summary["persisted"] = bool(payloads)
    summary["telemetry_status"] = "valid"
    summary["token_cached"] = bool(state.alibaba_access_token)
    return {
        "auth": auth,
        "session": session,
        "subscription": subscription,
    }


def _collect_alibaba_reset_card_inventory(
    config: ProviderStatusLoopConfig,
    state: SidecarTaskState,
    summary: Dict[str, Any],
    *,
    observed_at: datetime,
    auth: Mapping[str, Any],
    session: AlibabaConsoleSession,
    subscription: Mapping[str, Any],
) -> None:
    """Collect and persist reset-card inventory. Failures stay on this summary."""
    last_success_at = state.alibaba_reset_card_last_success_at
    summary["attempted"] = True
    summary["freshness_at"] = _alibaba_reset_card_timestamp(last_success_at)
    summary["freshness_status"] = "stale" if last_success_at is not None else "unavailable"
    try:
        fetched_reset_cards = _fetch_alibaba_quota_payload(
            config,
            api_name=ALIBABA_TOKEN_PLAN_RESET_CARD_LIST_API,
            endpoint="reset_cards",
            auth=auth,
            session=session,
            task_state=state,
        )
        _merge_alibaba_fetch_summary(
            summary,
            fetched_reset_cards,
            endpoint="reset_cards",
        )
        summary["status_code"] = fetched_reset_cards["status_code"]
        summary["attempt_count"] = fetched_reset_cards.get("attempt_count", 1)
        summary["retry_count"] = fetched_reset_cards.get("retry_count", 0)
        try:
            reset_card_observations, reset_card_available_count = _build_alibaba_reset_card_observations(
                config,
                observed_at=observed_at,
                reset_cards=fetched_reset_cards["payload"],
                subscription=subscription,
                status_code=int(fetched_reset_cards["status_code"]),
                attempt_count=int(fetched_reset_cards.get("attempt_count", 1)),
                retry_count=int(fetched_reset_cards.get("retry_count", 0)),
                auth_source=str(auth["auth_source"]),
            )
        except ValueError as exc:
            raise _alibaba_quota_poll_error(
                endpoint="reset_cards",
                status_code=int(fetched_reset_cards["status_code"]),
                telemetry_class="malformed_telemetry",
                attempt_count=int(fetched_reset_cards.get("attempt_count", 1)),
                retry_count=int(fetched_reset_cards.get("retry_count", 0)),
                message=str(exc),
            ) from exc
        summary["visible_count"] = len(reset_card_observations)
        summary["available_count"] = reset_card_available_count
        summary["observation_count"] = len(reset_card_observations)
        if config.apply:
            (
                summary["observation_count"],
                summary["inserted_count"],
            ) = _persist_alibaba_reset_card_observations(
                config,
                observed_at=observed_at,
                observations=reset_card_observations,
                account_hash=str(subscription["account_hash"]),
                available_count=reset_card_available_count,
                status_code=int(fetched_reset_cards["status_code"]),
                attempt_count=int(fetched_reset_cards.get("attempt_count", 1)),
                retry_count=int(fetched_reset_cards.get("retry_count", 0)),
            )
            summary["persisted"] = True
        summary["collected"] = True
        summary["telemetry_status"] = "valid"
        summary["telemetry_class"] = None
        summary["error_class"] = None
        summary["error_message"] = None
        summary["error_endpoint"] = None
        summary["freshness_at"] = _alibaba_reset_card_timestamp(observed_at)
        summary["freshness_status"] = "fresh"
        summary["current_provider_evidence"] = True
        summary["stale_inventory_reused"] = False
        summary["inventory_state_unchanged"] = not summary["persisted"]
        state.alibaba_reset_card_last_success_at = observed_at
    except Exception as exc:
        _record_alibaba_reset_card_inventory_failure(
            summary,
            exc,
            last_success_at=state.alibaba_reset_card_last_success_at,
        )


def _record_alibaba_poll_failure(
    summary: Dict[str, Any],
    exc: BaseException,
    *,
    last_good_state_retained: bool,
) -> None:
    summary["telemetry_status"] = "degraded"
    summary["last_good_state_retained"] = last_good_state_retained
    summary["subscription_freshness_status"] = "stale" if last_good_state_retained else "unavailable"
    summary["error_class"] = exc.__class__.__name__
    summary["error_message"] = _redacted_failure_message(str(exc))
    if isinstance(exc, AlibabaQuotaPollError):
        summary["telemetry_class"] = exc.telemetry_class
        summary["error_endpoint"] = exc.endpoint
        summary[f"{exc.endpoint}_status_code"] = exc.status_code
        summary[f"{exc.endpoint}_attempt_count"] = exc.attempt_count
        summary[f"{exc.endpoint}_retry_count"] = exc.retry_count
        summary["mint_attempted"] = bool(summary.get("mint_attempted") or exc.mint_attempted)
        summary["mint_succeeded"] = bool(summary.get("mint_succeeded") or exc.mint_succeeded)
        summary["refresh_attempted"] = bool(summary.get("refresh_attempted") or exc.refresh_attempted)
        summary["refresh_succeeded"] = bool(summary.get("refresh_succeeded") or exc.refresh_succeeded)
    elif isinstance(exc, probes.ProviderStatusDatabaseWriteSkipped):
        summary["telemetry_class"] = "database_write_skipped"
        summary["error_endpoint"] = "database"
    elif isinstance(exc, AlibabaAuthError):
        summary["telemetry_class"] = "auth"
        summary["error_endpoint"] = "authentication"
    elif isinstance(exc, ValueError):
        summary["telemetry_class"] = "malformed_telemetry"
    else:
        summary["telemetry_class"] = "internal"


def _run_alibaba_quota_poll_task(
    config: ProviderStatusLoopConfig,
    state: SidecarTaskState,
    *,
    now_monotonic: float,
) -> Optional[List[Dict[str, Any]]]:
    if not config.alibaba_quota_poll_enabled:
        return None
    last_attempt = state.alibaba_quota_last_attempt_monotonic
    if last_attempt is not None and now_monotonic - last_attempt < config.alibaba_quota_poll_interval_seconds:
        return None

    state.alibaba_quota_last_attempt_monotonic = now_monotonic
    observed_at = datetime.now(timezone.utc)
    observed_at_text = observed_at.isoformat().replace("+00:00", "Z")
    summary: Dict[str, Any] = {
        "attempted": True,
        "persisted": False,
        "skipped": False,
        "subscription_refreshed": False,
        "observation_count": 0,
        "inserted_count": 0,
        "usage_status_code": None,
        "subscription_status_code": None,
        "usage_attempt_count": 0,
        "usage_retry_count": 0,
        "subscription_attempt_count": 0,
        "subscription_retry_count": 0,
        "telemetry_class": None,
        "telemetry_status": None,
        "error_endpoint": None,
        "error_class": None,
        "error_message": None,
        "credential_reloaded": False,
        "credential_reset": False,
        "last_good_state_retained": False,
        "subscription_freshness_status": "unavailable",
        **_alibaba_quota_request_contract_summary(config),
    }
    reset_summary = _new_alibaba_reset_card_inventory_summary()
    quota_context: Optional[Dict[str, Any]] = None
    try:
        quota_context = _collect_alibaba_current_quota(
            config,
            state,
            summary,
            now_monotonic=now_monotonic,
            observed_at=observed_at,
        )
    except Exception as exc:
        summary["token_cached"] = bool(state.alibaba_access_token)
        retained = _alibaba_subscription_is_usable(
            state.alibaba_subscription_payload,
            observed_at,
        )
        if not retained:
            state.alibaba_subscription_payload = None
        _record_alibaba_poll_failure(
            summary,
            exc,
            last_good_state_retained=retained,
        )

    if quota_context is None:
        _mark_alibaba_reset_card_inventory_not_collected(
            reset_summary,
            last_success_at=state.alibaba_reset_card_last_success_at,
            reason=("Alibaba reset-card inventory was not collected because " "current quota polling did not succeed."),
        )
    else:
        _collect_alibaba_reset_card_inventory(
            config,
            state,
            reset_summary,
            observed_at=observed_at,
            auth=quota_context["auth"],
            session=quota_context["session"],
            subscription=quota_context["subscription"],
        )

    return [
        {
            "event": "alibaba_quota_poll",
            "observed_at": observed_at_text,
            "environment": config.environment,
            **summary,
        },
        {
            "event": ALIBABA_RESET_CARD_INVENTORY_EVENT,
            "observed_at": observed_at_text,
            "environment": config.environment,
            "provider": ALIBABA_TOKEN_PLAN_PROVIDER,
            "source": ALIBABA_TOKEN_PLAN_RESET_CARD_SOURCE,
            **reset_summary,
        },
    ]


def _run_grok_billing_poll_task(
    config: ProviderStatusLoopConfig,
    state: SidecarTaskState,
    *,
    now_monotonic: float,
) -> Optional[Dict[str, Any]]:
    if not config.grok_billing_poll_enabled:
        return None
    last_attempt = state.grok_billing_last_attempt_monotonic
    if last_attempt is not None and now_monotonic - last_attempt < config.grok_billing_poll_interval_seconds:
        return None

    state.grok_billing_last_attempt_monotonic = now_monotonic
    observed_at = datetime.now(timezone.utc)
    summary: Dict[str, Any] = {
        "attempted": True,
        "persisted": False,
        "skipped": False,
        "auth_file": config.grok_oidc_auth_file,
        "resolved_auth_file": config.grok_oidc_auth_file,
        "auth_file_source": config.grok_oidc_auth_file_source,
        "billing_url": config.grok_billing_url,
        "client_version": None,
        "user_agent": None,
        "client_version_source": None,
        "client_version_cache_source": None,
        "client_version_cache_path_class": None,
        "model": config.grok_billing_model,
        "observation_count": 0,
        "inserted_count": 0,
        "status_code": None,
        "attempt_count": 0,
        "retry_count": 0,
        "poll_max_attempts": max(1, config.grok_billing_poll_max_attempts),
        "error_class": None,
        "error_message": None,
        **_grok_billing_request_target_summary(config),
    }
    try:
        fetched = _fetch_grok_billing_payload(config)
        request_headers = fetched.get("request_headers")
        if not isinstance(request_headers, GrokBillingRequestHeaders):
            raise TypeError("Grok billing fetch did not return the request headers used.")
        summary.update(
            _grok_billing_request_contract_summary(
                config,
                request_headers=request_headers,
            )
        )
        summary["status_code"] = fetched["status_code"]
        summary["attempt_count"] = fetched.get("attempt_count", 1)
        summary["retry_count"] = fetched.get("retry_count", 0)
        if config.apply:
            observation_count, inserted_count = _persist_grok_billing_observations(
                config,
                observed_at=observed_at,
                response_body=fetched["payload"],
                request_headers=request_headers,
            )
            summary["observation_count"] = observation_count
            summary["inserted_count"] = inserted_count
            summary["persisted"] = True
        else:
            summary["observation_count"] = _build_grok_billing_observations_for_dry_run(
                config,
                observed_at=observed_at,
                response_body=fetched["payload"],
                request_headers=request_headers,
            )
            summary["persisted"] = False
    except Exception as exc:
        if isinstance(exc, GrokBillingClientVersionError):
            summary.update(exc.source_metadata)
        elif isinstance(exc, GrokBillingPollError) and exc.request_headers is not None:
            summary.update(
                _grok_billing_request_contract_summary(
                    config,
                    request_headers=exc.request_headers,
                )
            )
        summary["error_class"] = exc.__class__.__name__
        summary["error_message"] = _redacted_failure_message(str(exc))
        if isinstance(exc, GrokBillingPollError):
            summary["status_code"] = exc.status_code
            summary["attempt_count"] = exc.attempt_count
            summary["retry_count"] = exc.retry_count
        elif summary["status_code"] is None:
            status_match = re.search(r"with HTTP (\d{3})", str(exc))
            if status_match is not None:
                summary["status_code"] = int(status_match.group(1))
        if summary["attempt_count"] == 0:
            summary["attempt_count"] = 1

    return {
        "event": "grok_billing_poll",
        "observed_at": observed_at.isoformat().replace("+00:00", "Z"),
        "environment": config.environment,
        **summary,
    }


def _run_observability_anomaly_scan_task(
    config: ProviderStatusLoopConfig,
    state: SidecarTaskState,
    *,
    now_monotonic: float,
) -> Optional[Dict[str, Any]]:
    if not config.observability_anomaly_scan_enabled:
        return None
    last_attempt = state.observability_anomaly_scan_last_attempt_monotonic
    if last_attempt is not None and now_monotonic - last_attempt < config.observability_anomaly_scan_interval_seconds:
        return None

    state.observability_anomaly_scan_last_attempt_monotonic = now_monotonic
    observed_at = datetime.now(timezone.utc)
    summary: Dict[str, Any] = {
        "attempted": True,
        "status": "healthy",
        "lookback_hours": config.observability_anomaly_scan_lookback_hours,
        "anomaly_count": 0,
        "anomaly_classes": [],
        "error_log_record_count": 0,
        "error_log_path": str(_observability_anomaly_error_log_path(config)),
    }
    try:
        anomalies = _collect_observability_anomalies(config)
        if anomalies:
            written_count, path = _write_observability_anomaly_error_records(
                config,
                observed_at=observed_at,
                anomalies=anomalies,
            )
            summary.update(
                {
                    "status": "anomalies_found",
                    "anomaly_count": len(anomalies),
                    "anomaly_classes": [anomaly.get("anomaly_class") for anomaly in anomalies],
                    "error_log_record_count": written_count,
                    "error_log_path": str(path),
                }
            )
    except Exception as exc:
        summary.update(
            {
                "status": "scan_failed",
                "error_class": exc.__class__.__name__,
                "error_message": _redacted_failure_message(str(exc)),
            }
        )

    return {
        "event": "observability_anomaly_scan",
        "observed_at": observed_at.isoformat().replace("+00:00", "Z"),
        "environment": config.environment,
        **summary,
    }


SIDECAR_OPTIONAL_POLL_DEADLINE_SECONDS = 0.05
SIDECAR_OPTIONAL_POLL_MAX_WORKERS = 1
SIDECAR_OPTIONAL_POLL_ONCE_DEADLINE_SECONDS = (
    DEFAULT_CHATGPT_NATIVE_HISTORY_PROBE_TIMEOUT_SECONDS
    + DEFAULT_CHATGPT_CONVERSATION_INIT_BROWSER_TIMEOUT_SECONDS
    + (2 * (DEFAULT_CHATGPT_ORACLE_STARTUP_TIMEOUT_SECONDS + DEFAULT_CHATGPT_ORACLE_CLEANUP_TIMEOUT_SECONDS))
)
_SIDECAR_MAX_WAKE_DELAY_SECONDS = 86_400.0
_SIDECAR_OPTIONAL_POLL_EXECUTOR: Optional[ThreadPoolExecutor] = None


def _append_optional_poll_future_result(
    events: list[Dict[str, Any]],
    config: ProviderStatusLoopConfig,
    event_name: str,
    future: Future[Any],
) -> None:
    try:
        result = future.result()
    except Exception as exc:
        result = {
            "event": event_name,
            "observed_at": _utc_timestamp(),
            "environment": config.environment,
            "attempted": True,
            "error_class": exc.__class__.__name__,
            "error_message": _redacted_failure_message(str(exc)),
        }
    if isinstance(result, list):
        events.extend(result)
    elif result is not None:
        events.append(result)


def run_due_sidecar_tasks(
    config: ProviderStatusLoopConfig,
    state: SidecarTaskState,
    *,
    now_monotonic: Optional[float] = None,
    now_wall: Optional[datetime] = None,
) -> list[Dict[str, Any]]:
    with _codex_oauth_snapshot_cycle():
        return _run_due_sidecar_tasks(config, state, now_monotonic=now_monotonic, now_wall=now_wall)


def _run_due_sidecar_tasks(  # noqa: PLR0915 - bounded scheduler dispatch
    config: ProviderStatusLoopConfig,
    state: SidecarTaskState,
    *,
    now_monotonic: Optional[float] = None,
    now_wall: Optional[datetime] = None,
) -> list[Dict[str, Any]]:
    now = time.monotonic() if now_monotonic is None else now_monotonic
    wall_now = _normalize_scheduler_wall_now(now_wall)
    events: list[Dict[str, Any]] = []
    last_inventory_observation = state.codex_oauth_inventory_last_observation_monotonic
    if last_inventory_observation is None or now - last_inventory_observation >= config.interval_seconds:
        state.codex_oauth_inventory_last_observation_monotonic = now
        try:
            events.append(
                _run_codex_oauth_inventory_observation_task(
                    config,
                    now_wall=wall_now,
                )
            )
        except Exception as exc:
            events.append(
                {
                    "event": CODEX_OAUTH_INVENTORY_OBSERVATION_EVENT,
                    "observed_at": _scheduler_timestamp(wall_now),
                    "environment": config.environment,
                    "provider": "openai",
                    "auth_family": CODEX_OAUTH_INVENTORY_OBSERVATION_AUTH_FAMILY,
                    "credential_scope": CODEX_OAUTH_INVENTORY_OBSERVATION_SCOPE,
                    "auth_file_hash": None,
                    "source_task": CODEX_OAUTH_INVENTORY_OBSERVATION_SOURCE_TASK,
                    "status": "failed",
                    "attempted": True,
                    "refreshed": False,
                    "skipped": False,
                    "expires_at": None,
                    "last_success_at": None,
                    "codex_oauth_inventory_generation": None,
                    "codex_oauth_inventory_generation_status": "invalid",
                    "inventory_state": "invalid",
                    "account_count": None,
                    "enabled_account_count": None,
                    "observation_cadence_seconds": config.interval_seconds,
                    "error_class": _redacted_summary_field(exc.__class__.__name__),
                    "error_message": _redacted_failure_message(str(exc)),
                    "metadata": {
                        "codex_oauth_inventory_generation": None,
                        "inventory_state": "invalid",
                        "account_count": None,
                        "enabled_account_count": None,
                        "observation_cadence_seconds": config.interval_seconds,
                    },
                    "auth_observation_persisted": False,
                    "auth_observation_inserted_count": 0,
                    "auth_observation_skip_error_class": None,
                    "auth_observation_skip_reason": "publisher_failed",
                }
            )
    required_runners = {
        _run_grok_oidc_metadata_repair_task,
        _run_grok_oidc_refresh_task,
        _run_codex_oauth_refresh_task,
        _run_xai_oauth_refresh_task,
        _run_kimi_oauth_refresh_task,
        _run_nous_oauth_refresh_task,
        _run_cursor_agent_auth_refresh_task,
    }
    optional_pending: list[tuple[str, Any]] = []
    for runner, event_name in (
        (_run_grok_oidc_metadata_repair_task, "grok_oidc_metadata_repair"),
        (_run_grok_oidc_refresh_task, "grok_oidc_refresh"),
        (_run_codex_oauth_refresh_task, "codex_oauth_refresh"),
        (_run_xai_oauth_refresh_task, "xai_oauth_refresh"),
        (_run_kimi_oauth_refresh_task, "kimi_oauth_refresh"),
        (_run_nous_oauth_refresh_task, "nous_oauth_refresh"),
        (_run_cursor_agent_auth_refresh_task, "cursor_agent_auth_refresh"),
        (_run_kimi_usage_poll_task, "kimi_usage_poll"),
        (_run_zai_coding_plan_quota_poll_task, "zai_coding_plan_quota_poll"),
        (_run_cursor_agent_usage_poll_task, "cursor_agent_usage_poll"),
        # A usage 401 can make a credential due. Check before the long browser poll.
        (_run_codex_reset_credit_poll_task, "codex_reset_credit_poll"),
        (
            _run_chatgpt_conversation_init_poll_task,
            "chatgpt_conversation_init_poll",
        ),
        (_run_alibaba_quota_poll_task, "alibaba_quota_poll"),
        (_run_grok_billing_poll_task, "grok_billing_poll"),
        (_run_xai_reset_poll_task, "xai_reset_poll"),
        (_run_observability_anomaly_scan_task, "observability_anomaly_scan"),
    ):
        if runner in required_runners:
            try:
                runner_kwargs = {"now_monotonic": now}
                if runner in {
                    _run_grok_oidc_refresh_task,
                    _run_codex_oauth_refresh_task,
                    _run_xai_oauth_refresh_task,
                    _run_kimi_oauth_refresh_task,
                    _run_nous_oauth_refresh_task,
                    _run_cursor_agent_auth_refresh_task,
                }:
                    runner_kwargs["now_wall"] = wall_now
                result = runner(config, state, **runner_kwargs)
            except Exception as exc:
                result = {
                    "event": event_name,
                    "observed_at": _utc_timestamp(),
                    "environment": config.environment,
                    "attempted": True,
                    "error_class": exc.__class__.__name__,
                    "error_message": _redacted_failure_message(str(exc)),
                }
            if isinstance(result, list):
                events.extend(result)
            elif result is not None:
                events.append(result)
            continue
        optional_pending.append((event_name, runner))

    global _SIDECAR_OPTIONAL_POLL_EXECUTOR
    pending_optional_names = set(state.optional_poll_futures)
    for event_name, future in list(state.optional_poll_futures.items()):
        if not future.done():
            continue
        del state.optional_poll_futures[event_name]
        _append_optional_poll_future_result(events, config, event_name, future)

    optional_to_submit = [
        (event_name, runner) for event_name, runner in optional_pending if event_name not in pending_optional_names
    ]
    if optional_to_submit:
        executor = _SIDECAR_OPTIONAL_POLL_EXECUTOR
        if executor is None:
            max_workers = SIDECAR_OPTIONAL_POLL_MAX_WORKERS
            if config.once:
                max_workers = max(
                    SIDECAR_OPTIONAL_POLL_MAX_WORKERS,
                    len(optional_to_submit),
                )
            executor = ThreadPoolExecutor(
                max_workers=max_workers,
                thread_name_prefix="sidecar-optional-poll",
            )
            _SIDECAR_OPTIONAL_POLL_EXECUTOR = executor

        def _run_optional(event_name: str, runner: Callable[..., Any]) -> Any:
            try:
                return runner(config, state, now_monotonic=now)
            except Exception as exc:
                return {
                    "event": event_name,
                    "observed_at": _utc_timestamp(),
                    "environment": config.environment,
                    "attempted": True,
                    "error_class": exc.__class__.__name__,
                    "error_message": _redacted_failure_message(str(exc)),
                }

        for event_name, runner in optional_to_submit:
            state.optional_poll_futures[event_name] = executor.submit(
                copy_context().run,
                _run_optional,
                event_name,
                runner,
            )

    if state.optional_poll_futures:
        done, _not_done = futures_wait(
            list(state.optional_poll_futures.values()),
            timeout=(
                SIDECAR_OPTIONAL_POLL_ONCE_DEADLINE_SECONDS if config.once else SIDECAR_OPTIONAL_POLL_DEADLINE_SECONDS
            ),
        )
        for event_name, future in list(state.optional_poll_futures.items()):
            if future not in done:
                continue
            del state.optional_poll_futures[event_name]
            _append_optional_poll_future_result(events, config, event_name, future)
    events.extend(
        _run_provider_auth_health_poll_task(
            config,
            state,
            now_monotonic=now,
        )
    )
    return events


def _sidecar_one_shot_policy(event: Mapping[str, Any]) -> str:
    event_name = str(event.get("event") or "")
    if event_name == CODEX_OAUTH_INVENTORY_OBSERVATION_EVENT:
        return "summary"
    if event_name in {
        "grok_oidc_refresh",
        "codex_oauth_refresh",
        "xai_oauth_refresh",
        "kimi_oauth_refresh",
        "nous_oauth_refresh",
        "cursor_agent_auth_refresh",
    }:
        return "required"
    if event_name.endswith("_aggregate"):
        return "summary"
    return "optional"


_CODEX_OAUTH_GENERATION_AGGREGATE_EVENTS = frozenset(
    {
        "codex_oauth_refresh_aggregate",
        "codex_oauth_health_aggregate",
        "codex_quota_poll_aggregate",
    }
)


def _codex_oauth_generation_maintenance_status(  # noqa: PLR0915 - bounded one-shot generation summary
    config: ProviderStatusLoopConfig,
    events: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Summarize whether this one-shot run published a usable generation."""
    inventory_events = [event for event in events if event.get("event") == CODEX_OAUTH_INVENTORY_OBSERVATION_EVENT]
    if inventory_events:
        marker = inventory_events[-1]
        generation = marker.get("codex_oauth_inventory_generation")
        safe_generation = generation if is_codex_oauth_inventory_generation(generation) else None
        inventory_state = marker.get("inventory_state")
        if inventory_state == "valid" and safe_generation is not None:
            if marker.get("auth_observation_persisted") is True:
                status = "healthy"
                reason = "codex_generation_valid"
            else:
                status = "unknown"
                skip_reason = marker.get("auth_observation_skip_reason")
                skip_error_class = marker.get("auth_observation_skip_error_class")
                if skip_reason == "apply_disabled":
                    reason = "codex_generation_publication_not_performed"
                elif (
                    skip_error_class == "RuntimeError"
                    and isinstance(skip_reason, str)
                    and skip_reason.startswith("No database DSN found")
                ):
                    reason = "codex_generation_publication_dsn_unavailable"
                elif skip_error_class in {"LockNotAvailable", "QueryCanceled"}:
                    reason = "codex_generation_publication_database_write_skipped"
                elif skip_error_class:
                    reason = "codex_generation_publication_database_write_failed"
                else:
                    reason = "codex_generation_publication_failed"
        elif inventory_state == "unconfigured":
            status = "unknown"
            reason = "codex_inventory_unconfigured"
        elif inventory_state == "invalid":
            status = "unknown"
            reason = "codex_inventory_invalid"
        else:
            status = "unknown"
            reason = "codex_generation_unavailable"
        return {
            "status": status,
            "generation": safe_generation,
            "generations": [safe_generation] if safe_generation is not None else [],
            "observation_count": len(inventory_events),
            "reason": reason,
        }

    maintenance_enabled = any(
        (
            config.codex_oauth_refresh_enabled,
            config.codex_reset_credit_poll_enabled,
            config.provider_auth_health_poll_enabled,
        )
    )
    aggregate_events = [event for event in events if event.get("event") in _CODEX_OAUTH_GENERATION_AGGREGATE_EVENTS]
    if not maintenance_enabled:
        return {
            "status": "not_applicable",
            "generation": None,
            "generations": [],
            "observation_count": 0,
            "reason": "codex_maintenance_disabled",
        }
    if not aggregate_events:
        return {
            "status": "unknown",
            "generation": None,
            "generations": [],
            "observation_count": 0,
            "reason": "no_codex_generation_observation",
        }

    generation_values: set[str] = set()
    generation_states: set[str] = set()
    for event in aggregate_events:
        generation = event.get("codex_oauth_inventory_generation")
        generation_status = event.get("codex_oauth_inventory_generation_status")
        if generation_status not in {"valid", "missing", "invalid"}:
            if generation is None or (isinstance(generation, str) and not generation.strip()):
                generation_status = "missing"
            elif is_codex_oauth_inventory_generation(generation):
                generation_status = "valid"
            else:
                generation_status = "invalid"
        generation_states.add(str(generation_status))
        if generation_status == "valid" and is_codex_oauth_inventory_generation(generation):
            generation_values.add(generation)

    generations = sorted(generation_values)
    generation = generations[0] if len(generations) == 1 else None
    if "invalid" in generation_states:
        status = "degraded"
        reason = "codex_generation_invalid"
    elif len(generations) > 1:
        status = "degraded"
        reason = "codex_generation_mismatch"
    elif "missing" in generation_states:
        status = "unknown"
        reason = "codex_generation_missing"
    elif generation is not None:
        status = "healthy"
        reason = "codex_generation_valid"
    else:
        status = "unknown"
        reason = "codex_generation_unavailable"
    return {
        "status": status,
        "generation": generation,
        "generations": generations,
        "observation_count": len(aggregate_events),
        "reason": reason,
    }


def _required_one_shot_refresh_failures(
    events: Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    failures: list[Mapping[str, Any]] = []
    for event in events:
        if _sidecar_one_shot_policy(event) != "required":
            continue
        if _refresh_event_succeeded(event):
            continue
        failures.append(event)
    return failures


_CHATGPT_CONVERSATION_INIT_OPTIONAL_DEGRADED_STATUSES = frozenset(
    {
        "inventory_unavailable",
        "partial",
        "failed",
        "database_write_failed",
        "database_write_skipped",
    }
)


def _optional_one_shot_event_failed(event: Mapping[str, Any]) -> bool:
    if event.get("error_class"):
        return True
    if event.get("event") != "chatgpt_conversation_init_poll":
        return False
    return any(
        event.get(field) in _CHATGPT_CONVERSATION_INIT_OPTIONAL_DEGRADED_STATUSES
        for field in (
            "capture_coverage_status",
            "persistence_coverage_status",
        )
    )


def _build_one_shot_status_event(
    config: ProviderStatusLoopConfig,
    events: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    required_events = [event for event in events if _sidecar_one_shot_policy(event) == "required"]
    optional_events = [event for event in events if _sidecar_one_shot_policy(event) == "optional"]
    failures = _required_one_shot_refresh_failures(events)
    optional_failures = [event for event in optional_events if _optional_one_shot_event_failed(event)]
    codex_generation_status = _codex_oauth_generation_maintenance_status(
        config,
        events,
    )
    return {
        "event": "provider_status_sidecar_one_shot_status",
        "observed_at": _utc_timestamp(),
        "environment": config.environment,
        "status": "failed" if failures else "healthy",
        "codex_oauth_inventory_generation": codex_generation_status["generation"],
        "codex_oauth_inventory_generation_status": codex_generation_status["status"],
        "codex_oauth_inventory_generation_reason": codex_generation_status["reason"],
        "codex_oauth_inventory_generations": codex_generation_status["generations"],
        "codex_oauth_inventory_generation_observation_count": (codex_generation_status["observation_count"]),
        "required_task_count": len(required_events),
        "required_failure_count": len(failures),
        "required_tasks": [event.get("event") for event in required_events],
        "optional_status": "degraded" if optional_failures else "healthy",
        "optional_task_count": len(optional_events),
        "optional_failure_count": len(optional_failures),
        "optional_tasks": [event.get("event") for event in optional_events],
        "required_failures": [
            {
                "task": failure.get("event"),
                "account_label": failure.get("account_label"),
                "account_hash": failure.get("account_hash"),
                "error_class": failure.get("error_class"),
            }
            for failure in failures
        ],
    }


def _emit(payload: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, sort_keys=True))
    sys.stdout.write("\n")
    sys.stdout.flush()


def _sidecar_refresh_deadline(
    schedule: Optional[OAuthRefreshScheduleState],
    *,
    now: float,
    wall_now: Optional[datetime] = None,
) -> Optional[float]:
    """Translate a sanitized wall-clock refresh deadline into monotonic time."""
    if schedule is None:
        return None
    due_at = _parse_sidecar_timestamp(schedule.next_refresh_check_at)
    if due_at is None:
        return None
    if due_at.tzinfo is None:
        due_at = due_at.replace(tzinfo=timezone.utc)
    current_wall = _normalize_scheduler_wall_now(wall_now)
    delay_seconds = (due_at - current_wall).total_seconds()
    return now + max(0.0, min(delay_seconds, _SIDECAR_MAX_WAKE_DELAY_SECONDS))


def _cursor_agent_auth_refresh_is_due(
    config: ProviderStatusLoopConfig,
    state: SidecarTaskState,
    *,
    now: float,
) -> bool:
    if not config.cursor_agent_auth_refresh_enabled:
        return False
    deadline = _sidecar_refresh_deadline(
        state.cursor_agent_auth_refresh_schedule,
        now=now,
    )
    return deadline is not None and deadline <= now


def _run_due_cursor_agent_auth_task(
    config: ProviderStatusLoopConfig,
    state: SidecarTaskState,
    *,
    now: float,
) -> list[Dict[str, Any]]:
    if not _cursor_agent_auth_refresh_is_due(config, state, now=now):
        return []
    try:
        cursor_event = _run_cursor_agent_auth_refresh_task(
            config,
            state,
            now_monotonic=now,
        )
    except Exception as exc:
        _emit(
            {
                "event": "provider_status_sidecar_task_error",
                "observed_at": _utc_timestamp(),
                "environment": config.environment,
                "task": "cursor_agent_auth_refresh",
                "error_class": exc.__class__.__name__,
                "error_message": _redacted_failure_message(str(exc)),
                "traceback": traceback.format_exc(limit=5),
            }
        )
        return []
    if cursor_event is None:
        return []
    _emit(cursor_event)
    return [cursor_event]


def _managed_refresh_schedule_items(
    config: ProviderStatusLoopConfig,
    state: SidecarTaskState,
) -> list[tuple[str, OAuthRefreshScheduleState]]:
    items: list[tuple[str, OAuthRefreshScheduleState]] = []
    if config.grok_oidc_refresh_enabled:
        items.append(("grok_oidc_refresh", state.grok_oidc_refresh_schedule))
    if config.codex_oauth_refresh_enabled:
        items.extend(
            (
                f"codex_oauth_refresh:{label}",
                schedule,
            )
            for label, schedule in state.codex_oauth_refresh_schedule_by_label.items()
        )
    if config.xai_oauth_refresh_enabled:
        items.append(("xai_oauth_refresh", state.xai_oauth_refresh_schedule))
    if config.kimi_oauth_refresh_enabled:
        items.append(("kimi_oauth_refresh", state.kimi_oauth_refresh_schedule))
    if config.nous_oauth_refresh_enabled:
        items.append(("nous_oauth_refresh", state.nous_oauth_refresh_schedule))
    if config.cursor_agent_auth_refresh_enabled:
        items.append(
            (
                "cursor_agent_auth_refresh",
                state.cursor_agent_auth_refresh_schedule,
            )
        )
    return items


def _managed_refresh_deadlines(
    config: ProviderStatusLoopConfig,
    state: SidecarTaskState,
    *,
    now: float,
    wall_now: Optional[datetime] = None,
) -> list[tuple[str, float]]:
    deadlines: list[tuple[str, float]] = []
    for name, schedule in _managed_refresh_schedule_items(config, state):
        deadline = _sidecar_refresh_deadline(
            schedule,
            now=now,
            wall_now=wall_now,
        )
        if deadline is not None:
            deadlines.append((name, deadline))
    return deadlines


def _run_due_managed_refresh_tasks(
    config: ProviderStatusLoopConfig,
    state: SidecarTaskState,
    *,
    now: float,
    wall_now: Optional[datetime] = None,
) -> list[Dict[str, Any]]:
    due_names = {
        name
        for name, deadline in _managed_refresh_deadlines(
            config,
            state,
            now=now,
            wall_now=wall_now,
        )
        if deadline <= now
    }
    if not due_names:
        return []

    wall = _normalize_scheduler_wall_now(wall_now)
    runners: list[tuple[str, Callable[..., Any], bool]] = [
        (
            "grok_oidc_refresh",
            _run_grok_oidc_refresh_task,
            "grok_oidc_refresh" in due_names,
        ),
        (
            "codex_oauth_refresh",
            _run_codex_oauth_refresh_task,
            any(name.startswith("codex_oauth_refresh:") for name in due_names),
        ),
        (
            "xai_oauth_refresh",
            _run_xai_oauth_refresh_task,
            "xai_oauth_refresh" in due_names,
        ),
        (
            "kimi_oauth_refresh",
            _run_kimi_oauth_refresh_task,
            "kimi_oauth_refresh" in due_names,
        ),
        (
            "nous_oauth_refresh",
            _run_nous_oauth_refresh_task,
            "nous_oauth_refresh" in due_names,
        ),
        (
            "cursor_agent_auth_refresh",
            _run_cursor_agent_auth_refresh_task,
            "cursor_agent_auth_refresh" in due_names,
        ),
    ]
    events: list[Dict[str, Any]] = []
    for event_name, runner, due in runners:
        if not due:
            continue
        try:
            result = runner(
                config,
                state,
                now_monotonic=now,
                now_wall=wall,
            )
        except Exception as exc:
            result = {
                "event": event_name,
                "observed_at": _utc_timestamp(),
                "environment": config.environment,
                "attempted": True,
                "error_class": exc.__class__.__name__,
                "error_message": _redacted_failure_message(str(exc)),
            }
        if isinstance(result, list):
            events.extend(result)
        elif result is not None:
            events.append(result)
    return events


def _utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _next_sidecar_wake_delay(
    config: ProviderStatusLoopConfig,
    state: SidecarTaskState,
    *,
    now: float,
    wall_now: Optional[datetime] = None,
) -> float:
    generic_cycle_deadline = state.next_generic_cycle_due_monotonic
    if generic_cycle_deadline is None:
        generic_cycle_deadline = now + config.interval_seconds
    managed_deadlines = _managed_refresh_deadlines(
        config,
        state,
        now=now,
        wall_now=wall_now,
    )
    next_deadline = generic_cycle_deadline
    if managed_deadlines:
        next_deadline = min(
            next_deadline,
            *(deadline for _name, deadline in managed_deadlines),
        )
    return max(0.0, next_deadline - now)


def _open_codex_rejection_listeners(config: ProviderStatusLoopConfig, state: SidecarTaskState) -> None:
    """Only the scheduled writer serves notifications for enabled records."""
    if config.once or not config.codex_oauth_refresh_enabled or config.codex_oauth_inventory is None:
        return
    for record in config.codex_oauth_inventory.ordered_records(enabled_only=True):
        path = codex_oauth_refresh_socket_path(record)
        listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            try:
                listener.bind(str(path))
            except OSError as exc:
                if exc.errno != errno.EADDRINUSE:
                    raise
                # Recover an abandoned socket after a crash. Never displace a
                # live listener, symlink, ordinary file or different owner.
                prior = path.lstat()
                if not stat.S_ISSOCK(prior.st_mode) or prior.st_uid != os.geteuid():
                    raise
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
                    probe.settimeout(0.25)
                    if probe.connect_ex(str(path)) != errno.ECONNREFUSED:
                        raise
                if path.lstat().st_ino != prior.st_ino:
                    raise
                path.unlink()
                listener.bind(str(path))
            path.chmod(0o600)
            listener.listen(64)
            state.codex_rejection_listeners[listener] = (record, path.lstat().st_ino)
        except OSError as exc:
            listener.close()
            _emit({
                "event": "codex_oauth_rejection_listener_error",
                "account_label": record.label,
                "error_class": type(exc).__name__,
            })


def _serve_codex_rejection(
    config: ProviderStatusLoopConfig, state: SidecarTaskState, listener: socket.socket
) -> None:
    record, _ = state.codex_rejection_listeners[listener]
    try:
        connection, _ = listener.accept()
        with connection, _codex_oauth_snapshot_cycle():
            connection.settimeout(0.25)
            with connection.makefile("rb") as stream:
                reported = stream.read(64)
            if len(reported) != 64:
                return
            snapshot = _recheck_sidecar_cycle_codex_snapshot(record)
            fingerprint = codex_oauth_access_token_fingerprint(snapshot.access_token)
            if not hmac.compare_digest(reported, fingerprint.encode("ascii")):
                return
            record_codex_oauth_rejection(fingerprint)
            # Same scheduler, retry limits, locked recheck and atomic publish
            # as a timed refresh. Closing the connection wakes the reader.
            for event in _run_codex_oauth_refresh_task(
                config, state, now_monotonic=time.monotonic(), rejected_record=record
            ):
                _emit(event)
    except Exception as exc:
        _emit({
            "event": "codex_oauth_rejection_error",
            "account_label": record.label,
            "error_class": type(exc).__name__,
        })


def _sleep_until_next_sidecar_deadline(
    config: ProviderStatusLoopConfig,
    state: SidecarTaskState,
    *,
    should_stop: Callable[[], bool],
) -> None:
    now = time.monotonic()
    wake_delay = _next_sidecar_wake_delay(
        config,
        state,
        now=now,
    )
    sleep_deadline = now + wake_delay
    while wake_delay > 0 and not should_stop():
        delay = min(wake_delay, 1.0)
        if state.codex_rejection_listeners:
            ready, _, _ = select.select(list(state.codex_rejection_listeners), [], [], delay)
            if ready and not should_stop():
                _serve_codex_rejection(config, state, ready[0])
                return
        else:
            time.sleep(delay)
        wake_delay = sleep_deadline - time.monotonic()


def _persist_chatgpt_history_coverage_gap(
    config: ProviderStatusLoopConfig,
    *,
    collector_account_id: str,
    reason: str,
    source_id: str,
) -> None:
    """Persist an explicit usage-ledger coverage gap for one hashed account."""

    from scripts.chatgpt_chat_usage_capture.native_history_ingest import (
        persist_coverage_gap,
    )
    from scripts.chatgpt_chat_usage_capture.pg_ledger import PgLedger

    ledger = PgLedger(
        _resolve_codex_quota_dsn(config),
        application_name=(f"{probes._provider_status_db_application_name()}-chatgpt-usage-ledger"),
        lock_timeout_ms=config.db_lock_timeout_ms,
        statement_timeout_ms=config.db_statement_timeout_ms,
    )
    persist_coverage_gap(
        ledger,
        collector_account_id=collector_account_id,
        reason=reason,
        source_id=source_id,
    )


def _capture_chatgpt_native_history_usage(
    config: ProviderStatusLoopConfig,
    record: CodexOAuthCredentialRecord,
    resolved_binding: ChatGPTConversationInitResolvedBinding,
    coverage: Dict[str, Any],
    *,
    auth_headers: Optional[Mapping[str, str]] = None,
) -> None:
    """Persist reconstructed Chat history attempts for one bound account."""

    history_usage = coverage.setdefault(
        "history_usage",
        {
            "capture_status": "not_attempted",
            "attempt_count": 0,
            "inserted": 0,
            "deduplicated": 0,
            "quota_charge": False,
            "failure_reason": None,
        },
    )
    if resolved_binding.lifecycle_capability is None:
        history_usage["capture_status"] = "lifecycle_unavailable"
        history_usage["failure_reason"] = "lifecycle_unavailable"
        return
    try:
        observation = observe_native_chatgpt_history_from_oracle_browser(
            page_target_id=resolved_binding.page_target_id,
            cdp_endpoint=resolved_binding.cdp_endpoint,
            lifecycle_capability=resolved_binding.lifecycle_capability,
            expected_account_hash=record.expected_account_hash,
            timeout_seconds=DEFAULT_CHATGPT_NATIVE_HISTORY_PROBE_TIMEOUT_SECONDS,
            auth_headers=auth_headers,
        )
    except Exception as exc:
        history_usage["capture_status"] = "capture_failed"
        history_usage["error_class"] = exc.__class__.__name__
        history_usage["failure_reason"] = _redacted_failure_message(str(exc)) or exc.__class__.__name__
        return
    if not isinstance(observation, Mapping):
        history_usage["capture_status"] = "capture_failed"
        history_usage["failure_reason"] = "malformed_observation"
        return
    history_usage["account_identity_verified"] = observation.get("account_identity_verified")
    for field_name in (
        "credential_headers_configured",
        "credential_headers_applied",
        "credential_headers_observed",
    ):
        history_usage[field_name] = bool(observation.get(field_name))
    history_usage["observation_state"] = observation.get("observation_state")
    if observation.get("cleanup_unproven"):
        history_usage["cleanup_unproven"] = True
        history_usage["cleanup_error_class"] = observation.get("cleanup_error_class")
    pages = observation.get("history_pages")
    if observation.get("observation_state") != "history_observed" or not isinstance(pages, list) or not pages:
        history_usage["capture_status"] = str(observation.get("observation_state") or "no_history_observed")
        history_usage["failure_reason"] = (
            observation.get("failure_reason") or observation.get("observation_state") or "no_history_observed"
        )
        if config.apply:
            try:
                _persist_chatgpt_history_coverage_gap(
                    config,
                    collector_account_id=record.expected_account_hash,
                    reason=str(history_usage["failure_reason"]),
                    source_id=record.expected_account_hash,
                )
                history_usage["ledger_gap"] = "recorded"
            except Exception as exc:
                history_usage["ledger_gap"] = "record_failed"
                history_usage["error_class"] = exc.__class__.__name__
        return
    if not config.apply:
        history_usage["capture_status"] = "not_applied"
        history_usage["page_count"] = len(pages)
        history_usage["quota_charge"] = False
        return
    try:
        from scripts.chatgpt_chat_usage_capture.native_history_ingest import (
            persist_reconstructed_attempts,
        )
        from scripts.chatgpt_chat_usage_capture.pg_ledger import PgLedger

        ledger = PgLedger(
            _resolve_codex_quota_dsn(config),
            application_name=(f"{probes._provider_status_db_application_name()}-chatgpt-usage-ledger"),
            lock_timeout_ms=config.db_lock_timeout_ms,
            statement_timeout_ms=config.db_statement_timeout_ms,
        )
        persisted = persist_reconstructed_attempts(
            ledger,
            collector_account_id=record.expected_account_hash,
            pages=pages,
            provider_user_id=record.expected_account_hash,
            workspace_id=record.expected_account_hash,
            quota_owner_id=record.expected_account_hash,
        )
        history_usage["capture_status"] = "persisted"
        history_usage["attempt_count"] = persisted["attempt_count"]
        history_usage["inserted"] = persisted["inserted"]
        history_usage["deduplicated"] = persisted["deduplicated"]
        history_usage["quota_charge"] = False
    except Exception as exc:
        history_usage["capture_status"] = "persist_failed"
        history_usage["failure_reason"] = exc.__class__.__name__
        history_usage["error_class"] = exc.__class__.__name__


def _chatgpt_native_history_probe_requested(
    argv: Optional[Sequence[str]],
) -> bool:
    """Detect probe intent without parsing or echoing untrusted config values."""
    if os.getenv(CHATGPT_NATIVE_HISTORY_PROBE_ACCOUNT_LABEL_ENV):
        return True
    arguments = sys.argv[1:] if argv is None else argv
    probe_options = (
        "--chatgpt-native-history-probe-account-label",
        "--chatgpt-native-history-probe-cooldown-cleared",
    )
    for argument in arguments:
        if not isinstance(argument, str) or not argument.startswith("--"):
            continue
        option = argument.split("=", 1)[0]
        if len(option) > 2 and any(option_name.startswith(option) for option_name in probe_options):
            return True
    return False


def _set_chatgpt_native_history_probe_failure(
    event: Dict[str, Any],
    *,
    error_class: str,
    telemetry_class: str,
) -> None:
    event["error_class"] = error_class
    event["telemetry_class"] = telemetry_class


def _chatgpt_native_history_probe_exception_class(exc: BaseException) -> tuple[str, str]:
    if isinstance(exc, OracleBrowserCleanupError):
        return "ChatGPTNativeHistoryProbeCleanupFailed", "cleanup"
    if isinstance(exc, TimeoutError):
        return "ChatGPTNativeHistoryProbeDeadlineExceeded", "timeout"
    if isinstance(exc, ChatGPTConversationInitError):
        return "ChatGPTNativeHistoryProbeBoundaryUnavailable", "boundary"
    return "ChatGPTNativeHistoryProbeFailed", "internal"


def _sanitize_chatgpt_native_history_probe_observation(
    value: Any,
) -> Optional[Dict[str, Any]]:
    if not isinstance(value, Mapping):
        return None
    state = value.get("observation_state")
    if state not in _CHATGPT_NATIVE_HISTORY_PROBE_OBSERVATION_STATES:
        return None
    return {key: value[key] for key in _CHATGPT_NATIVE_HISTORY_PROBE_OBSERVATION_KEYS if key in value}



def _chatgpt_native_history_probe_exit_status(
    event: Mapping[str, Any],
) -> int:
    if event.get("error_class"):
        return 1
    observation = event.get("observation")
    if not isinstance(observation, Mapping):
        return 1
    observation_state = observation.get("observation_state")
    if observation_state == "history_observation_failed":
        return 1
    if observation_state == "no_history_observed":
        return 0 if observation.get("failure_reason") in (None, "no_history_observed") else 1
    if observation_state == "history_observed":
        return 0 if observation.get("failure_reason") is None else 1
    return 1


def _run_chatgpt_native_history_probe(  # noqa: PLR0915 - bounded one-shot probe
    config: ProviderStatusLoopConfig,
    state: SidecarTaskState,
) -> Dict[str, Any]:
    """Run exactly one supervised native-history observation, without persistence."""

    event: Dict[str, Any] = {
        "event": "chatgpt_native_history_probe",
        "observed_at": _utc_timestamp(),
        "environment": config.environment,
        "attempted": False,
    }
    probe_deadline = time.monotonic() + DEFAULT_CHATGPT_NATIVE_HISTORY_PROBE_TIMEOUT_SECONDS
    state.chatgpt_native_history_probe_operation_deadline = probe_deadline

    label = config.chatgpt_native_history_probe_account_label
    if label is None:
        _set_chatgpt_native_history_probe_failure(
            event,
            error_class="ChatGPTNativeHistoryProbeNotConfigured",
            telemetry_class="configuration",
        )
        return event

    try:
        inventory = _require_codex_oauth_inventory(config)
    except Exception:
        _set_chatgpt_native_history_probe_failure(
            event,
            error_class="ChatGPTNativeHistoryProbeInventoryUnavailable",
            telemetry_class="configuration",
        )
        return event

    try:
        matches = [record for record in inventory.ordered_records(enabled_only=True) if record.label == label]
    except Exception:
        _set_chatgpt_native_history_probe_failure(
            event,
            error_class="ChatGPTNativeHistoryProbeInventoryUnavailable",
            telemetry_class="configuration",
        )
        return event
    if not matches:
        _set_chatgpt_native_history_probe_failure(
            event,
            error_class="ChatGPTNativeHistoryProbeAccountNotFound",
            telemetry_class="configuration",
        )
        return event
    if len(matches) != 1:
        _set_chatgpt_native_history_probe_failure(
            event,
            error_class="ChatGPTNativeHistoryProbeAccountNotUnique",
            telemetry_class="configuration",
        )
        return event

    record = matches[0]
    event["account_label"] = record.label
    event["account_hash"] = record.expected_account_hash
    try:
        credential = _get_sidecar_cycle_codex_snapshot(record)
    except Exception as exc:
        _set_chatgpt_native_history_probe_failure(
            event,
            error_class="ChatGPTNativeHistoryProbeAuthUnavailable",
            telemetry_class="auth",
        )
        event["error_message"] = _redacted_failure_message(str(exc))
        return event

    binding = (config.chatgpt_conversation_init_account_bindings or {}).get(label)
    if binding is None:
        _set_chatgpt_native_history_probe_failure(
            event,
            error_class="ChatGPTNativeHistoryProbeBindingMissing",
            telemetry_class="configuration",
        )
        return event
    if binding.oracle_profile_path is None:
        _set_chatgpt_native_history_probe_failure(
            event,
            error_class="ChatGPTNativeHistoryProbeProfileBindingRequired",
            telemetry_class="configuration",
        )
        return event

    session_keys = _chatgpt_conversation_init_session_keys(
        binding,
        account_label=record.label,
    )
    if _chatgpt_conversation_init_session_cooldown_active(
        state,
        session_keys,
        now_monotonic=time.monotonic(),
    ):
        _set_chatgpt_native_history_probe_failure(
            event,
            error_class="ChatGPTNativeHistoryProbeSharedSessionCooldown",
            telemetry_class="throttled",
        )
        return event
    if not config.chatgpt_native_history_probe_cooldown_cleared:
        _set_chatgpt_native_history_probe_failure(
            event,
            error_class="ChatGPTNativeHistoryProbeCooldownClearanceRequired",
            telemetry_class="configuration",
        )
        return event

    effective_deadline = probe_deadline
    cancellation_deadline = state.chatgpt_oracle_browser_shutdown_deadline
    if cancellation_deadline is not None:
        effective_deadline = min(effective_deadline, cancellation_deadline)
    remaining = effective_deadline - time.monotonic()
    if remaining <= DEFAULT_CHATGPT_ORACLE_STARTUP_TIMEOUT_SECONDS:
        _set_chatgpt_native_history_probe_failure(
            event,
            error_class="ChatGPTNativeHistoryProbeDeadlineExceeded",
            telemetry_class="timeout",
        )
        return event

    event["attempted"] = True
    try:
        with _chatgpt_oracle_browser_binding(
            binding,
            history_task_state=state,
            operation_deadline=probe_deadline,
        ) as resolved:
            effective_deadline = probe_deadline
            cancellation_deadline = state.chatgpt_oracle_browser_shutdown_deadline
            if cancellation_deadline is not None:
                effective_deadline = min(effective_deadline, cancellation_deadline)
            remaining = effective_deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("native-history probe deadline expired")
            result = observe_native_chatgpt_history_from_oracle_browser(
                page_target_id=resolved.page_target_id,
                cdp_endpoint=resolved.cdp_endpoint,
                lifecycle_capability=resolved.lifecycle_capability,
                expected_account_hash=record.expected_account_hash,
                timeout_seconds=min(
                    DEFAULT_CHATGPT_NATIVE_HISTORY_PROBE_TIMEOUT_SECONDS,
                    remaining,
                ),
                auth_headers={
                    "Authorization": f"Bearer {credential.access_token}",
                    "ChatGPT-Account-Id": credential.account_id,
                },
            )
        observation = _sanitize_chatgpt_native_history_probe_observation(result)
        if observation is None:
            _set_chatgpt_native_history_probe_failure(
                event,
                error_class="ChatGPTNativeHistoryProbeMalformedObservation",
                telemetry_class="boundary",
            )
        else:
            event["observation"] = observation
    except Exception as exc:
        error_class, telemetry_class = _chatgpt_native_history_probe_exception_class(exc)
        if isinstance(exc, OracleBrowserCleanupError):
            message = exc.args[0] if len(exc.args) == 1 else None
            event["cleanup_subreason"] = (
                _CHATGPT_NATIVE_HISTORY_PROBE_CLEANUP_SUBREASONS.get(message, "unknown")
                if isinstance(message, str)
                else "unknown"
            )
        _set_chatgpt_native_history_probe_failure(
            event,
            error_class=error_class,
            telemetry_class=telemetry_class,
        )
    return event


def _run_chatgpt_native_history_probe_once(
    config: ProviderStatusLoopConfig,
    state: SidecarTaskState,
) -> int:
    result = _run_chatgpt_native_history_probe(config, state)
    _emit_probe_diagnostic_best_effort(result)
    return _chatgpt_native_history_probe_exit_status(result)


def _emit_probe_diagnostic_best_effort(payload: Dict[str, Any]) -> bool:
    """Never let a closed diagnostic stream bypass owner supervision."""
    try:
        _emit(payload)
    except (BrokenPipeError, OSError, ValueError):
        return False
    return True


def main(  # noqa: PLR0915 - bounded sidecar lifecycle loop
    argv: Optional[Sequence[str]] = None,
) -> int:
    native_probe_requested = _chatgpt_native_history_probe_requested(argv)
    try:
        config = parse_config(
            argv,
            suppress_parser_errors=native_probe_requested,
        )
    except SystemExit:
        if native_probe_requested:
            _emit_probe_diagnostic_best_effort(
                {
                    "event": "chatgpt_native_history_probe",
                    "observed_at": _utc_timestamp(),
                    "environment": os.getenv("AAWM_LITELLM_ENVIRONMENT", "dev"),
                    "attempted": False,
                    "error_class": ("ChatGPTNativeHistoryProbeConfigurationInvalid"),
                    "telemetry_class": "configuration",
                }
            )
            return 1
        raise
    except Exception as exc:
        if native_probe_requested:
            _emit_probe_diagnostic_best_effort(
                {
                    "event": "chatgpt_native_history_probe",
                    "observed_at": _utc_timestamp(),
                    "environment": os.getenv("AAWM_LITELLM_ENVIRONMENT", "dev"),
                    "attempted": False,
                    "error_class": ("ChatGPTNativeHistoryProbeConfigurationInvalid"),
                    "telemetry_class": "configuration",
                }
            )
            return 1
        _emit(
            {
                "event": "provider_status_observations_config_error",
                "observed_at": _utc_timestamp(),
                "environment": os.getenv("AAWM_LITELLM_ENVIRONMENT", "dev"),
                "error_class": exc.__class__.__name__,
                "error_message": _redacted_failure_message(str(exc)),
            }
        )
        return 1
    stopping = False
    sidecar_state: Optional[SidecarTaskState] = None

    native_probe_label = config.chatgpt_native_history_probe_account_label

    def _stop(_signum: int, _frame: object) -> None:
        nonlocal stopping
        stopping = True
        if sidecar_state is not None:
            if sidecar_state.chatgpt_oracle_browser_shutdown_deadline is None:
                sidecar_state.chatgpt_oracle_browser_shutdown_deadline = (
                    time.monotonic() + DEFAULT_CHATGPT_ORACLE_CLEANUP_TIMEOUT_SECONDS
                )
            sidecar_state.chatgpt_oracle_browser_owners_stopping = True
            with sidecar_state.pending_chatgpt_oracle_browser_owners_lock:
                owners = list(sidecar_state.pending_chatgpt_oracle_browser_owners.values())
            for owner in owners:
                owner.request_shutdown(deadline=sidecar_state.chatgpt_oracle_browser_shutdown_deadline)

    if native_probe_label is not None:
        exit_status = 1
        drained = True
        sidecar_state = SidecarTaskState()
        try:
            _admit_sidecar_task_state(sidecar_state)
            signal.signal(signal.SIGINT, _stop)
            signal.signal(signal.SIGTERM, _stop)
            exit_status = _run_chatgpt_native_history_probe_once(
                config,
                sidecar_state,
            )
        except Exception:
            # The probe event itself uses only fixed classifications. A failure
            # before it can be emitted must still reach the bounded drain.
            exit_status = 1
        finally:
            fallback_shutdown_deadline = time.monotonic() + DEFAULT_CHATGPT_ORACLE_CLEANUP_TIMEOUT_SECONDS

            def _probe_shutdown_deadline() -> float:
                """Re-read the shared cutoff so cancellation can shorten drain."""
                deadlines = [
                    deadline
                    for deadline in (
                        sidecar_state.chatgpt_native_history_probe_operation_deadline,
                        sidecar_state.chatgpt_oracle_browser_shutdown_deadline,
                    )
                    if deadline is not None
                ]
                return min(deadlines) if deadlines else fallback_shutdown_deadline

            try:
                drained = _drain_pending_chatgpt_oracle_browser_owners(
                    sidecar_state,
                    deadline=_probe_shutdown_deadline(),
                )
            except Exception:
                drained = False
            if not drained:
                _emit_probe_diagnostic_best_effort(
                    {
                        "event": "provider_status_sidecar_task_error",
                        "observed_at": _utc_timestamp(),
                        "environment": config.environment,
                        "task": "chatgpt_oracle_browser_owner_shutdown",
                        "error_class": "OracleBrowserCleanupError",
                        "error_message": (
                            "Retained Oracle browser owners remained after " "the bounded shutdown drain."
                        ),
                    }
                )
                # Keep the admitted state alive while an owner remains pending.
                # Returning here would abandon the only in-memory supervisor.
                while True:
                    shutdown_deadline = _probe_shutdown_deadline()
                    try:
                        _service_pending_chatgpt_oracle_browser_owners(
                            sidecar_state,
                            deadline=shutdown_deadline,
                        )
                    except Exception:
                        pass
                    with sidecar_state.pending_chatgpt_oracle_browser_owners_lock:
                        pending = bool(sidecar_state.pending_chatgpt_oracle_browser_owners)
                    if not pending:
                        drained = True
                        break
                    time.sleep(0.1)
            if drained:
                _release_sidecar_task_state(sidecar_state)
        return exit_status or (0 if drained else 1)

    try:
        validate_runtime_guardrails(config)
    except Exception as exc:
        _emit(
            {
                "event": "provider_status_observations_guardrail_error",
                "observed_at": _utc_timestamp(),
                "environment": config.environment,
                "error_class": exc.__class__.__name__,
                "error_message": str(exc),
            }
        )
        return 1

    if config.apply and config.setup_schema:
        try:
            _emit(setup_schema_once(config))
        except Exception as exc:
            _emit(
                {
                    "event": "provider_status_observations_schema_error",
                    "observed_at": _utc_timestamp(),
                    "environment": config.environment,
                    "error_class": exc.__class__.__name__,
                    "error_message": str(exc),
                    "traceback": traceback.format_exc(limit=5),
                }
            )
            if config.once:
                return 1

    sidecar_state = SidecarTaskState()
    _admit_sidecar_task_state(sidecar_state)
    _open_codex_rejection_listeners(config, sidecar_state)
    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    def _drain_owners(deadline: float) -> bool:
        try:
            if _drain_pending_chatgpt_oracle_browser_owners(
                sidecar_state,
                deadline=deadline,
            ):
                return True
            _emit(
                {
                    "event": "provider_status_sidecar_task_error",
                    "observed_at": _utc_timestamp(),
                    "environment": config.environment,
                    "task": "chatgpt_oracle_browser_owner_shutdown",
                    "error_class": "OracleBrowserCleanupError",
                    "error_message": ("Retained Oracle browser owners remained after " "the bounded shutdown drain."),
                }
            )
            return False
        except Exception as exc:
            _emit(
                {
                    "event": "provider_status_sidecar_task_error",
                    "observed_at": _utc_timestamp(),
                    "environment": config.environment,
                    "task": "chatgpt_oracle_browser_owner_shutdown",
                    "error_class": exc.__class__.__name__,
                    "error_message": _redacted_failure_message(str(exc)),
                }
            )
            return False

    def _shutdown_and_wait() -> bool:
        """Service retained owners under the cutoff captured at cancellation."""
        if sidecar_state.chatgpt_oracle_browser_shutdown_deadline is None:
            sidecar_state.chatgpt_oracle_browser_shutdown_deadline = (
                time.monotonic() + DEFAULT_CHATGPT_ORACLE_CLEANUP_TIMEOUT_SECONDS
            )
        shutdown_deadline = sidecar_state.chatgpt_oracle_browser_shutdown_deadline
        drained = _drain_owners(shutdown_deadline)
        while not drained:
            remaining = shutdown_deadline - time.monotonic()
            if remaining <= 0:
                break
            _service_pending_chatgpt_oracle_browser_owners(
                sidecar_state,
                deadline=shutdown_deadline,
            )
            with sidecar_state.pending_chatgpt_oracle_browser_owners_lock:
                pending = bool(sidecar_state.pending_chatgpt_oracle_browser_owners)
            if not pending:
                drained = True
                break
            remaining = shutdown_deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(0.1, remaining))
        _release_sidecar_task_state(sidecar_state)
        return drained

    while not stopping:
        now = time.monotonic()
        generic_cycle_deadline = sidecar_state.next_generic_cycle_due_monotonic
        if generic_cycle_deadline is None:
            generic_cycle_deadline = now
            sidecar_state.next_generic_cycle_due_monotonic = generic_cycle_deadline
        if now < generic_cycle_deadline:
            with _codex_oauth_snapshot_cycle():
                sidecar_events = _run_due_managed_refresh_tasks(
                    config,
                    sidecar_state,
                    now=now,
                )
            for event in sidecar_events:
                _emit(event)
            _sleep_until_next_sidecar_deadline(
                config,
                sidecar_state,
                should_stop=lambda: stopping,
            )
            continue

        sidecar_state.next_generic_cycle_due_monotonic = generic_cycle_deadline + config.interval_seconds
        try:
            _emit(run_cycle(config))
        except Exception as exc:
            _emit(
                {
                    "event": "provider_status_observations_error",
                    "observed_at": _utc_timestamp(),
                    "environment": config.environment,
                    "error_class": exc.__class__.__name__,
                    "error_message": str(exc),
                    "traceback": traceback.format_exc(limit=5),
                }
            )
            if config.once:
                _shutdown_and_wait()
                return 1
        try:
            sidecar_events = run_due_sidecar_tasks(config, sidecar_state)
            for event in sidecar_events:
                _emit(event)
        except Exception as exc:
            _emit(
                {
                    "event": "provider_status_sidecar_task_error",
                    "observed_at": _utc_timestamp(),
                    "environment": config.environment,
                    "task": "sidecar_tasks",
                    "error_class": exc.__class__.__name__,
                    "error_message": _redacted_failure_message(str(exc)),
                    "traceback": traceback.format_exc(limit=5),
                }
            )
            if config.once:
                _shutdown_and_wait()
                return 1

        if config.once:
            one_shot_status = _build_one_shot_status_event(
                config,
                sidecar_events,
            )
            _emit(one_shot_status)
            drained = _shutdown_and_wait()
            return 1 if one_shot_status["required_failure_count"] or not drained else 0

        _sleep_until_next_sidecar_deadline(
            config,
            sidecar_state,
            should_stop=lambda: stopping,
        )

    drained = _shutdown_and_wait()
    _emit(
        {
            "event": "provider_status_observations_stopped",
            "observed_at": _utc_timestamp(),
            "environment": config.environment,
        }
    )
    return 0 if drained else 1


if __name__ == "__main__":
    raise SystemExit(main())
