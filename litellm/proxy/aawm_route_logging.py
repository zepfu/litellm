import asyncio
import atexit
import concurrent.futures
import hashlib
import importlib
import ipaddress
import json
import logging
import os
import re
import socket
import sys
import threading
import time
import types
import weakref
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, NamedTuple, Optional, Union
from urllib.parse import parse_qsl, quote, urlencode, urlparse

import httpx
from fastapi import Request

from litellm._logging import (
    escalate_aawm_route_access_log_replacement_all_statuses,
    json_logs,
    register_aawm_route_access_log_replacement,
    verbose_aawm_route_logger,
)
from litellm.integrations.aawm_review_decisions import (
    AawmReviewDecision,
    parse_aawm_review_decision,
)
from litellm.proxy.pass_through_endpoints.aawm_request_policy.observability_metadata import (
    _extract_passthrough_repository,
)
from litellm.secret_managers.codex_oauth_inventory import (
    CODEX_OAUTH_ACCOUNT_HASH_LENGTH,
    codex_oauth_valid_account_email,
)

_AAWM_ROUTE_ACCESS_LOG_SCOPE_KEY = "aawm_route_access_log_emitted"
_AAWM_ROUTE_ACCESS_LOG_REPLACEMENT_SCOPE_KEY = (
    "aawm_route_access_log_replacement_key"
)
_AAWM_ROUTE_ACCESS_LOGGER_NAME = verbose_aawm_route_logger.name
_AAWM_ROUTE_ACCESS_LOG_TYPE = "ROUTE"
_AAWM_ROUTE_LOG_MAX_FIELD_CHARS = 180
_AAWM_ROUTE_LOG_MAX_IDENTITY_CHARS = 96
_AAWM_ROUTE_LOG_MAX_CODEX_TURN_METADATA_CHARS = 4096
_AAWM_ROUTE_ROLLUP_MEMORY_WORKLOAD_ALIAS = "AUTO-MEMORY"
_AAWM_ROUTE_LOG_DEDUP_LIMIT = 4096
_AAWM_ROUTE_ROLLUP_INTERVAL_ENV = "AAWM_ROUTE_ROLLUP_INTERVAL_SECONDS"
_AAWM_ROUTE_ROLLUP_DEFAULT_INTERVAL_SECONDS = 60
_AAWM_ROUTE_ROLLUP_MAX_GROUPS = 256
_AAWM_ROUTE_ROLLUP_MAX_SUBLINES = 16
_AAWM_ROUTE_ROLLUP_MAX_ORIGIN_IDENTITIES = 256
_AAWM_ROUTE_ROLLUP_MAX_REVIEW_RATIONALES = 8
_AAWM_ROUTE_ROLLUP_CONTEXT_METADATA_KEY = "aawm_route_rollup_context"
_AAWM_ROUTE_ROLLUP_PERSISTENT_EFFORT_MODEL_RE = re.compile(
    r"\A(?:[A-Za-z0-9_.-]+/)*gpt-6(?:\.\d+)?-astra(?:\([^()\s]*\))?\Z"
)
_AAWM_ROUTE_ROLLUP_ACCOUNT_HASH_RE = re.compile(
    rf"\A[0-9a-f]{{{CODEX_OAUTH_ACCOUNT_HASH_LENGTH}}}\Z"
)
_AAWM_ROUTE_ROLLUP_ACCOUNT_DISPLAY_FILE_NAME = "codex_oauth_account_display.json"
_AAWM_ROUTE_ROLLUP_ACCOUNT_DISPLAY_ENVIRONMENT_ENV = "AAWM_LITELLM_ENVIRONMENT"
_aawm_route_rollup_account_display_lock = threading.Lock()
_aawm_route_rollup_account_display: Optional[dict[str, str]] = None
_AAWM_ROUTE_ROLLUP_OBSERVATION_SETTING_KEY = (
    "aawm_route_rollup_provenance_observation"
)
_AAWM_ROUTE_ROLLUP_OBSERVATION_EVENT = "aawm_route_rollup_provenance"
_AAWM_ROUTE_ROLLUP_OBSERVATION_SCHEMA = 2
_AAWM_ROUTE_ROLLUP_OBSERVATION_CODE_DIGEST_ALGORITHM = (
    "aawm-code-object-sha256-v1"
)
_AAWM_ROUTE_ROLLUP_OBSERVATION_CALL_ID_DIGEST_DOMAIN = (
    "aawm-litellm-call-id-v1:"
)
_AAWM_ROUTE_ROLLUP_OBSERVATION_SCOPE_KEYS = (
    "litellm_call_id",
    "trace_id",
    "session_id",
)
_AAWM_ROUTE_HOST_ATTRIBUTION_STATE_KEY = "aawm_route_host_attribution"
_AAWM_PARSED_CODEX_REVIEW_DECISIONS_KWARGS_KEY = (
    "_aawm_parsed_codex_review_decisions"
)
_AAWM_ROUTE_LOG_REASONING_EFFORT_METADATA_KEY = "reasoning_effort_native_value"
_AAWM_ROUTE_ROLLUP_REASONING_EFFORT_MAX_CHARS = 32
_AAWM_ROUTE_ROLLUP_RED = "\033[91m"
_AAWM_ROUTE_ROLLUP_GREEN = "\033[92m"
_AAWM_ROUTE_ROLLUP_BLUE = "\033[94m"
_AAWM_ROUTE_ROLLUP_YELLOW = "\033[93m"
_AAWM_ROUTE_ROLLUP_RESET = "\033[0m"

_AAWM_ROUTE_HOST_REVERSE_DNS_TIMEOUT_SECONDS = 0.35
_AAWM_ROUTE_HOST_REVERSE_DNS_CACHE_TTL_SECONDS = 300.0
_AAWM_ROUTE_HOST_IP_LITERAL_CACHE_TTL_SECONDS = 60.0
_AAWM_ROUTE_HOST_REVERSE_DNS_CACHE_MAX_ENTRIES = 1024
_AAWM_ROUTE_HOST_LOOPBACK_LABEL = "localhost"
_AAWM_ROUTE_HOST_DOCKER_BRIDGE_NETWORKS = (
    ipaddress.ip_network("172.16.0.0/12"),
)
_AAWM_ROUTE_HOST_TAILSCALE_CGNAT_NETWORK = ipaddress.ip_network("100.64.0.0/10")
_AAWM_ROUTE_HOST_MAGICDNS_RESOLVER = "100.100.100.100"
_AAWM_ROUTE_HOST_MAGICDNS_PORT = 53
_AAWM_ROUTE_HOST_LOCAL_LOOKUP_CACHE_KEY = "__aawm_local_display_host__"
_AAWM_ROUTE_HOST_LOCAL_DISCOVERY_MAX_CANDIDATES = 4
_AAWM_ROUTE_HOST_LOCAL_DISCOVERY_TIMEOUT_SECONDS = 0.2
_AAWM_ROUTE_HOST_RESOLV_CONF_PATH = "/etc/resolv.conf"
_AAWM_ROUTE_HOST_FIB_TRIE_PATH = "/proc/net/fib_trie"
_AAWM_ROUTE_HOST_ROUTE_PATH = "/proc/net/route"
_aawm_route_host_docker_gateway_cache: Optional[frozenset[str]] = None
_AAWM_ROUTE_HOST_HOSTNAME_LOOKUP_PATHS = (
    "/etc/hostname",
    "/proc/sys/kernel/hostname",
    "/host/etc/hostname",
    "/host/proc/sys/kernel/hostname",
)
_AAWM_ROUTE_HOST_TAILSCALE_SELF_SNAPSHOT_DEFAULT_PATHS = (
    "/host/aawm/tailscale-self.json",
    "/app/.analysis/tailscale-self.json",
)
_AAWM_ROUTE_HOST_TAILSCALE_SELF_SNAPSHOT_ENV = (
    "AAWM_ROUTE_HOST_TAILSCALE_SELF_SNAPSHOT_PATH"
)
_AAWM_ROUTE_HOST_TAILSCALE_SELF_CACHE_KEY = (
    "__aawm_tailscale_self_display_host__"
)
_AAWM_ROUTE_HOST_LOCAL_SERVICE_VIP_ENV = "AAWM_ROUTE_HOST_LOCAL_SERVICE_VIP"


def _aawm_route_host_tailscale_self_snapshot_paths() -> tuple[str, ...]:
    override = _clean_aawm_route_log_field(
        os.environ.get(_AAWM_ROUTE_HOST_TAILSCALE_SELF_SNAPSHOT_ENV)
    )
    if override:
        return (override,)
    return _AAWM_ROUTE_HOST_TAILSCALE_SELF_SNAPSHOT_DEFAULT_PATHS


def _parse_tailscale_self_snapshot_payload(
    payload: Any,
) -> Optional[dict[str, Any]]:
    if not isinstance(payload, dict):
        return None

    self_section = payload.get("Self")
    if not isinstance(self_section, dict):
        self_section = {}

    dns_name = (
        payload.get("self_dns_name")
        or payload.get("SelfDNSName")
        or self_section.get("DNSName")
    )
    dns_name = _clean_aawm_route_log_field(dns_name)
    if dns_name:
        dns_name = dns_name.rstrip(".")

    tailscale_ips_raw = (
        payload.get("self_tailscale_ips")
        or payload.get("SelfTailscaleIPs")
        or self_section.get("TailscaleIPs")
    )
    tailscale_ips: list[str] = []
    if isinstance(tailscale_ips_raw, (list, tuple)):
        for raw_ip in tailscale_ips_raw:
            normalized_ip = _normalize_aawm_route_client_ip(raw_ip)
            if normalized_ip and _is_tailscale_cgnat_client_ip(normalized_ip):
                if normalized_ip not in tailscale_ips:
                    tailscale_ips.append(normalized_ip)

    magic_dns_suffix = payload.get("magic_dns_suffix") or payload.get(
        "MagicDNSSuffix"
    )
    current_tailnet = payload.get("CurrentTailnet")
    if not magic_dns_suffix and isinstance(current_tailnet, dict):
        magic_dns_suffix = current_tailnet.get("MagicDNSSuffix")
    magic_dns_suffix = _clean_aawm_route_log_field(magic_dns_suffix)
    if magic_dns_suffix:
        magic_dns_suffix = magic_dns_suffix.rstrip(".")

    if not dns_name and not tailscale_ips:
        return None

    return {
        "dns_name": dns_name,
        "tailscale_ips": tailscale_ips,
        "magic_dns_suffix": magic_dns_suffix,
    }


def _hostname_label_from_tailscale_self_dns_name(dns_name: str) -> Optional[str]:
    cleaned = _clean_aawm_route_log_field(dns_name)
    if not cleaned:
        return None
    cleaned = cleaned.rstrip(".")
    if not _is_aawm_route_tailnet_domain(cleaned):
        return None
    return _hostname_label_from_reverse_lookup(cleaned)


def _load_tailscale_self_identity_snapshot(
    *,
    snapshot_paths: Optional[tuple[str, ...]] = None,
) -> Optional[dict[str, Any]]:
    paths = (
        snapshot_paths
        if snapshot_paths is not None
        else _aawm_route_host_tailscale_self_snapshot_paths()
    )
    for snapshot_path in paths:
        try:
            with open(snapshot_path, encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            continue
        parsed = _parse_tailscale_self_snapshot_payload(payload)
        if parsed is not None:
            parsed["snapshot_path"] = snapshot_path
            return parsed
    return None


def _resolve_aawm_route_host_name_from_tailscale_self_identity(
    *,
    snapshot_paths: Optional[tuple[str, ...]] = None,
    monotonic_now: Optional[float] = None,
) -> Optional[tuple[str, str]]:
    now = time.monotonic() if monotonic_now is None else monotonic_now
    with _aawm_route_host_reverse_dns_cache_lock:
        cached = _aawm_route_host_reverse_dns_cache.get(
            _AAWM_ROUTE_HOST_TAILSCALE_SELF_CACHE_KEY
        )
        if cached is not None:
            host_name, cached_source, expires_at = cached
            if expires_at > now:
                return host_name, _aawm_route_host_local_cache_source_label(
                    cached_source
                )
            _aawm_route_host_reverse_dns_cache.pop(
                _AAWM_ROUTE_HOST_TAILSCALE_SELF_CACHE_KEY, None
            )

    snapshot = _load_tailscale_self_identity_snapshot(snapshot_paths=snapshot_paths)
    if snapshot is None:
        return None

    resolved_host: Optional[str] = None
    dns_name = snapshot.get("dns_name")
    if isinstance(dns_name, str) and dns_name:
        resolved_host = _hostname_label_from_tailscale_self_dns_name(dns_name)

    if not resolved_host:
        for candidate_ip in snapshot.get("tailscale_ips") or []:
            resolved_host = _resolve_hostname_via_magicdns(candidate_ip)
            if resolved_host:
                break

    if not resolved_host:
        return None

    with _aawm_route_host_reverse_dns_cache_lock:
        if (
            len(_aawm_route_host_reverse_dns_cache)
            >= _AAWM_ROUTE_HOST_REVERSE_DNS_CACHE_MAX_ENTRIES
        ):
            _aawm_route_host_reverse_dns_cache.clear()
        _aawm_route_host_reverse_dns_cache[
            _AAWM_ROUTE_HOST_TAILSCALE_SELF_CACHE_KEY
        ] = (
            resolved_host,
            "tailscale_self",
            now + _aawm_route_host_local_cache_ttl_for_source("tailscale_self"),
        )
    return resolved_host, "tailscale_self"


def _load_aawm_route_rollup_account_display_map(path: str) -> dict[str, str]:
    """Read the optional local ``account hash -> full email`` display map.

    Keys must be the validated server-side account hash and values must pass
    the same strict email validation as the inventory's masked display, so an
    operator-owned file cannot inject control characters or free-form text into
    the rollup. Malformed entries are skipped. A missing, unreadable, or
    non-object file yields an empty map and the rollup keeps the masked display.
    """
    try:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, UnicodeDecodeError, ValueError):
        return {}
    if not isinstance(payload, dict):
        return {}
    display_map: dict[str, str] = {}
    for account_hash, email in payload.items():
        if not isinstance(account_hash, str):
            continue
        normalized_hash = account_hash.strip().lower()
        if _AAWM_ROUTE_ROLLUP_ACCOUNT_HASH_RE.fullmatch(normalized_hash) is None:
            continue
        full_email = codex_oauth_valid_account_email(email)
        if full_email is not None:
            display_map[normalized_hash] = full_email
    return display_map


def _get_aawm_route_rollup_account_display_map() -> dict[str, str]:
    """Return the worker's account display map, reading it once on first use.

    The map lives under the environment-scoped runtime directory
    (``<LITELLM_AAWM_ERROR_LOG_DIR>/runtime/<AAWM_LITELLM_ENVIRONMENT>/``).
    Only a deployment that names its environment and provisions the file there
    resolves full login emails; every other runtime keeps the masked display.
    Changes to the file are picked up by the normal worker reload.
    """
    global _aawm_route_rollup_account_display
    with _aawm_route_rollup_account_display_lock:
        if _aawm_route_rollup_account_display is None:
            log_dir = _clean_aawm_route_log_field(
                os.environ.get("LITELLM_AAWM_ERROR_LOG_DIR")
            )
            environment = _clean_aawm_route_log_field(
                os.environ.get(_AAWM_ROUTE_ROLLUP_ACCOUNT_DISPLAY_ENVIRONMENT_ENV)
            )
            _aawm_route_rollup_account_display = (
                _load_aawm_route_rollup_account_display_map(
                    os.path.join(
                        log_dir,
                        "runtime",
                        environment,
                        _AAWM_ROUTE_ROLLUP_ACCOUNT_DISPLAY_FILE_NAME,
                    )
                )
                if log_dir and environment
                else {}
            )
        return _aawm_route_rollup_account_display


_AAWM_ROUTE_HOST_LOCAL_FALLBACK_SOURCES = {
    "loopback",
    "unspecified",
    "link_local",
    "docker_bridge_gateway",
    "local_service_vip",
}
_aawm_route_host_reverse_dns_cache_lock = threading.Lock()
_aawm_route_host_reverse_dns_cache: dict[str, tuple[str, str, float]] = {}

# Dedicated pools so hot-path callers never block the event loop on reverse DNS /
# MagicDNS, and so timeout wrappers never deadlock with enrichment workers.
_aawm_route_host_dns_lookup_executor = concurrent.futures.ThreadPoolExecutor(
    max_workers=4,
    thread_name_prefix="aawm-host-dns-lookup",
)
_aawm_route_host_enrichment_executor = concurrent.futures.ThreadPoolExecutor(
    max_workers=2,
    thread_name_prefix="aawm-host-dns-enrich",
)
_aawm_route_host_enrichment_lock = threading.Lock()
_aawm_route_host_enrichment_inflight: set[str] = set()
_aawm_route_host_enrichment_local_key = "__aawm_local_display_host_enrich__"


def _close_aawm_route_host_dns_executors() -> None:
    for executor in (
        _aawm_route_host_dns_lookup_executor,
        _aawm_route_host_enrichment_executor,
    ):
        try:
            executor.shutdown(wait=False, cancel_futures=True)
        except TypeError:
            # Python <3.9 has no cancel_futures
            try:
                executor.shutdown(wait=False)
            except Exception:
                pass
        except Exception:
            pass


atexit.register(_close_aawm_route_host_dns_executors)


def _run_socket_call_with_timeout(
    fn: Callable[..., Any],
    timeout_seconds: float,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Run a blocking socket/NSS helper with a per-call timeout.

    Never mutates process-global ``socket.setdefaulttimeout``.
    """
    future = _aawm_route_host_dns_lookup_executor.submit(fn, *args, **kwargs)
    try:
        return future.result(timeout=timeout_seconds)
    except concurrent.futures.TimeoutError as exc:
        raise TimeoutError(
            f"socket call timed out after {timeout_seconds}s"
        ) from exc


def _gethostbyaddr_with_timeout(
    client_ip: str,
    *,
    timeout_seconds: float = _AAWM_ROUTE_HOST_REVERSE_DNS_TIMEOUT_SECONDS,
) -> Optional[str]:
    try:
        hostname, _, _ = _run_socket_call_with_timeout(
            socket.gethostbyaddr,
            timeout_seconds,
            client_ip,
        )
    except Exception:
        return None
    return hostname


def _getaddrinfo_with_timeout(
    name: str,
    *,
    timeout_seconds: float = _AAWM_ROUTE_HOST_LOCAL_DISCOVERY_TIMEOUT_SECONDS,
) -> list[Any]:
    try:
        return list(
            _run_socket_call_with_timeout(
                socket.getaddrinfo,
                timeout_seconds,
                name,
                None,
                socket.AF_INET,
                socket.SOCK_DGRAM,
            )
        )
    except Exception:
        return []


def _store_aawm_route_host_reverse_dns_cache(
    cache_key: str,
    host_name: str,
    source: str,
    *,
    now: float,
    ttl_for_source: Optional[Callable[[str], float]] = None,
) -> None:
    ttl_fn = ttl_for_source or _aawm_route_host_cache_ttl_for_source
    with _aawm_route_host_reverse_dns_cache_lock:
        if (
            len(_aawm_route_host_reverse_dns_cache)
            >= _AAWM_ROUTE_HOST_REVERSE_DNS_CACHE_MAX_ENTRIES
        ):
            _aawm_route_host_reverse_dns_cache.clear()
        _aawm_route_host_reverse_dns_cache[cache_key] = (
            host_name,
            source,
            now + ttl_fn(source),
        )


def _schedule_aawm_route_host_name_enrichment(
    client_ip: str,
    *,
    local_source: Optional[str] = None,
) -> None:
    """Background-enrich reverse DNS / MagicDNS without blocking the caller."""
    if local_source is not None:
        work_key = f"{_aawm_route_host_enrichment_local_key}:{local_source}"
    else:
        normalized = _normalize_aawm_route_client_ip(client_ip)
        if not normalized:
            return
        work_key = normalized
        client_ip = normalized

    with _aawm_route_host_enrichment_lock:
        if work_key in _aawm_route_host_enrichment_inflight:
            return
        _aawm_route_host_enrichment_inflight.add(work_key)

    def _work() -> None:
        try:
            if local_source is not None:
                _resolve_aawm_route_local_display_host(
                    local_source=local_source,
                    allow_blocking_lookup=True,
                )
            else:
                _resolve_aawm_route_host_name_from_ip(
                    client_ip,
                    allow_blocking_lookup=True,
                )
        except Exception:
            pass
        finally:
            with _aawm_route_host_enrichment_lock:
                _aawm_route_host_enrichment_inflight.discard(work_key)

    try:
        _aawm_route_host_enrichment_executor.submit(_work)
    except RuntimeError:
        with _aawm_route_host_enrichment_lock:
            _aawm_route_host_enrichment_inflight.discard(work_key)


def _clean_aawm_route_client_ip(value: Any) -> Optional[str]:
    cleaned = _clean_aawm_route_log_field(value)
    if not cleaned:
        return None
    if "," in cleaned:
        cleaned = cleaned.split(",", 1)[0].strip()
    try:
        return str(ipaddress.ip_address(cleaned))
    except ValueError:
        return cleaned


def _normalize_aawm_route_client_ip(value: Any) -> Optional[str]:
    cleaned = _clean_aawm_route_client_ip(value)
    if not cleaned:
        return None
    try:
        parsed = ipaddress.ip_address(cleaned)
    except ValueError:
        return cleaned
    return str(parsed)


def _proc_net_route_hex_ipv4(value: str) -> Optional[str]:
    cleaned = value.strip()
    if len(cleaned) != 8:
        return None
    try:
        raw = bytes.fromhex(cleaned)
    except ValueError:
        return None
    return ".".join(str(octet) for octet in raw[::-1])


def _is_docker_bridge_dot_one(parsed: Union[ipaddress.IPv4Address, ipaddress.IPv6Address]) -> bool:
    if parsed.version != 4:
        return False
    if str(parsed).rsplit(".", 1)[-1] != "1":
        return False
    return any(
        parsed in network
        for network in _AAWM_ROUTE_HOST_DOCKER_BRIDGE_NETWORKS
    )


def _configured_local_service_vip() -> Optional[str]:
    raw_value = _clean_aawm_route_log_field(
        os.environ.get(_AAWM_ROUTE_HOST_LOCAL_SERVICE_VIP_ENV)
    )
    if not raw_value:
        return None
    normalized = _normalize_aawm_route_client_ip(raw_value)
    if not normalized or not _is_tailscale_cgnat_client_ip(normalized):
        return None
    return normalized


def _docker_bridge_gateway_ips() -> frozenset[str]:
    global _aawm_route_host_docker_gateway_cache
    cached = _aawm_route_host_docker_gateway_cache
    if cached is not None:
        return cached
    gateways: set[str] = set()
    try:
        with open(
            _AAWM_ROUTE_HOST_ROUTE_PATH,
            encoding="utf-8",
            errors="ignore",
        ) as handle:
            next(handle, None)
            for line in handle:
                fields = line.split()
                if len(fields) < 3 or fields[1] != "00000000":
                    continue
                gateway = _proc_net_route_hex_ipv4(fields[2])
                if not gateway:
                    continue
                parsed = ipaddress.ip_address(gateway)
                if _is_docker_bridge_dot_one(parsed):
                    gateways.add(str(parsed))
    except OSError:
        gateways = set()
    cached = frozenset(gateways)
    _aawm_route_host_docker_gateway_cache = cached
    return cached


def _is_aawm_route_local_display_ip(client_ip: Optional[str]) -> tuple[bool, str]:
    if not client_ip:
        return False, "unknown"
    if client_ip.lower() == _AAWM_ROUTE_HOST_LOOPBACK_LABEL:
        return True, "loopback"
    try:
        parsed = ipaddress.ip_address(client_ip)
    except ValueError:
        return False, "ip_literal"
    if parsed.is_loopback:
        return True, "loopback"
    if parsed.is_unspecified:
        return True, "unspecified"
    if parsed.is_link_local:
        return True, "link_local"
    if (
        _is_docker_bridge_dot_one(parsed)
        and str(parsed) in _docker_bridge_gateway_ips()
    ):
        return True, "docker_bridge_gateway"
    if str(parsed) == _configured_local_service_vip():
        return True, "local_service_vip"
    return False, "remote"


def _hostname_label_from_reverse_lookup(hostname: str) -> Optional[str]:
    cleaned = _clean_aawm_route_log_field(hostname)
    if not cleaned:
        return None
    cleaned = cleaned.rstrip(".")
    if not cleaned:
        return None
    first_label = cleaned.split(".", 1)[0].strip()
    if not first_label:
        return cleaned
    if _is_aawm_route_log_slug(first_label):
        return first_label
    return cleaned


def _is_tailscale_cgnat_client_ip(client_ip: str) -> bool:
    try:
        parsed = ipaddress.ip_address(client_ip)
    except ValueError:
        return False
    return parsed.version == 4 and parsed in _AAWM_ROUTE_HOST_TAILSCALE_CGNAT_NETWORK


def _aawm_route_host_local_cache_ttl_for_source(source: str) -> float:
    if source in _AAWM_ROUTE_HOST_LOCAL_FALLBACK_SOURCES:
        return _AAWM_ROUTE_HOST_IP_LITERAL_CACHE_TTL_SECONDS
    return _AAWM_ROUTE_HOST_REVERSE_DNS_CACHE_TTL_SECONDS


def _aawm_route_host_local_cache_key(local_source: str) -> str:
    return f"{_AAWM_ROUTE_HOST_LOCAL_LOOKUP_CACHE_KEY}:{local_source}"


def _aawm_route_host_local_cache_source_label(source: str) -> str:
    if source in _AAWM_ROUTE_HOST_LOCAL_FALLBACK_SOURCES:
        return source
    return _aawm_route_host_cache_source_label(source)


def _is_aawm_route_tailnet_domain(value: str) -> bool:
    lowered = value.rstrip(".").lower()
    return (
        lowered == "ts.net"
        or lowered.endswith(".ts.net")
        or lowered == "tailscale.net"
        or lowered.endswith(".tailscale.net")
    )


def _tailnet_search_domains_from_resolv_conf(
    *,
    resolv_conf_path: str = _AAWM_ROUTE_HOST_RESOLV_CONF_PATH,
    max_domains: int = 8,
) -> list[str]:
    domains: list[str] = []
    try:
        with open(resolv_conf_path, encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped or stripped.startswith("#") or stripped.startswith(";"):
                    continue
                lower = stripped.lower()
                if lower.startswith("search "):
                    tokens = stripped.split()[1:]
                elif lower.startswith("domain "):
                    tokens = stripped.split()[1:2]
                else:
                    continue
                for token in tokens:
                    cleaned = token.strip().rstrip(".")
                    if not cleaned or cleaned in domains:
                        continue
                    if _is_aawm_route_tailnet_domain(cleaned):
                        domains.append(cleaned)
                    if len(domains) >= max_domains:
                        return domains
    except OSError:
        return domains
    return domains


def _parse_proc_net_fib_trie_tailscale_local_ips(
    *,
    fib_trie_path: str = _AAWM_ROUTE_HOST_FIB_TRIE_PATH,
    max_candidates: int = _AAWM_ROUTE_HOST_LOCAL_DISCOVERY_MAX_CANDIDATES,
) -> list[str]:
    import re

    candidates: list[str] = []
    seen: set[str] = set()
    current_ip: Optional[str] = None
    try:
        with open(fib_trie_path, encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                match = re.match(r"\s*\|--\s+(\d+\.\d+\.\d+\.\d+)", line)
                if match:
                    current_ip = match.group(1)
                    continue
                if current_ip is None or "host LOCAL" not in line:
                    continue
                try:
                    parsed = ipaddress.ip_address(current_ip)
                except ValueError:
                    current_ip = None
                    continue
                if (
                    parsed.version == 4
                    and parsed in _AAWM_ROUTE_HOST_TAILSCALE_CGNAT_NETWORK
                    and current_ip not in seen
                ):
                    candidates.append(current_ip)
                    seen.add(current_ip)
                    if len(candidates) >= max_candidates:
                        break
                current_ip = None
    except OSError:
        return candidates
    return candidates


def _hostname_lookup_file_candidates(
    *,
    lookup_paths: tuple[str, ...] = _AAWM_ROUTE_HOST_HOSTNAME_LOOKUP_PATHS,
    max_candidates: int = _AAWM_ROUTE_HOST_LOCAL_DISCOVERY_MAX_CANDIDATES,
) -> list[str]:
    candidates: list[str] = []
    seen: set[str] = set()
    for path in lookup_paths:
        try:
            with open(path, encoding="utf-8", errors="ignore") as handle:
                raw_value = handle.readline()
        except OSError:
            continue
        cleaned = _clean_aawm_route_log_field(raw_value)
        normalized = cleaned.rstrip(".") if cleaned else None
        if (
            not normalized
            or normalized.lower() in {"localhost", "localhost.localdomain"}
            or normalized in seen
        ):
            continue
        candidates.append(normalized)
        seen.add(normalized)
        if len(candidates) >= max_candidates:
            break
    return candidates


def _local_tailscale_hostname_lookup_names() -> list[str]:
    try:
        host_name = _clean_aawm_route_log_field(socket.gethostname())
    except OSError:
        host_name = None
    candidate_names: list[str] = []
    seen_names: set[str] = set()
    try:
        fqdn = socket.getfqdn()
    except OSError:
        fqdn = None
    for raw_name in (fqdn, host_name):
        cleaned = _clean_aawm_route_log_field(raw_name)
        normalized_name = cleaned.rstrip(".") if cleaned else None
        if normalized_name and normalized_name not in seen_names:
            candidate_names.append(normalized_name)
            seen_names.add(normalized_name)
    for file_host_name in _hostname_lookup_file_candidates():
        if file_host_name not in seen_names:
            candidate_names.append(file_host_name)
            seen_names.add(file_host_name)
    for domain in _tailnet_search_domains_from_resolv_conf():
        for base_name in list(candidate_names):
            if "." in base_name:
                continue
            fqdn = f"{base_name}.{domain}".rstrip(".")
            if fqdn not in seen_names:
                candidate_names.append(fqdn)
                seen_names.add(fqdn)
    return candidate_names


def _discover_hostname_tailscale_ipv4_candidates(
    *,
    max_candidates: int = _AAWM_ROUTE_HOST_LOCAL_DISCOVERY_MAX_CANDIDATES,
    timeout_seconds: float = _AAWM_ROUTE_HOST_LOCAL_DISCOVERY_TIMEOUT_SECONDS,
) -> list[str]:
    candidate_names = _local_tailscale_hostname_lookup_names()
    candidates: list[str] = []
    seen_ips: set[str] = set()
    # Resolver-local timeouts only — never mutate process-global
    # socket.setdefaulttimeout (RR-041 / RR-049 / D1-529).
    for name in candidate_names:
        infos = _getaddrinfo_with_timeout(name, timeout_seconds=timeout_seconds)
        for info in infos:
            sockaddr = info[4]
            if not isinstance(sockaddr, tuple) or not sockaddr:
                continue
            ip = str(sockaddr[0])
            if not _is_tailscale_cgnat_client_ip(ip) or ip in seen_ips:
                continue
            candidates.append(ip)
            seen_ips.add(ip)
            if len(candidates) >= max_candidates:
                return candidates
        if _is_aawm_route_tailnet_domain(name):
            for ip in _resolve_ipv4_via_magicdns(name):
                if ip in seen_ips:
                    continue
                candidates.append(ip)
                seen_ips.add(ip)
                if len(candidates) >= max_candidates:
                    return candidates
    return candidates


def _discover_local_tailscale_ipv4_candidates(
    *,
    max_candidates: int = _AAWM_ROUTE_HOST_LOCAL_DISCOVERY_MAX_CANDIDATES,
) -> list[str]:
    candidates: list[str] = []
    seen: set[str] = set()
    for ip in _parse_proc_net_fib_trie_tailscale_local_ips(
        max_candidates=max_candidates,
    ):
        if ip not in seen:
            candidates.append(ip)
            seen.add(ip)
    if len(candidates) < max_candidates:
        for ip in _discover_hostname_tailscale_ipv4_candidates(
            max_candidates=max_candidates - len(candidates),
        ):
            if ip not in seen:
                candidates.append(ip)
                seen.add(ip)
            if len(candidates) >= max_candidates:
                break
    return candidates


def _resolve_aawm_route_local_display_host(
    *,
    local_source: str,
    monotonic_now: Optional[float] = None,
    snapshot_paths: Optional[tuple[str, ...]] = None,
    allow_blocking_lookup: bool = True,
) -> tuple[str, str]:
    now = time.monotonic() if monotonic_now is None else monotonic_now
    fallback_cache_key = _aawm_route_host_local_cache_key(local_source)
    with _aawm_route_host_reverse_dns_cache_lock:
        cached = _aawm_route_host_reverse_dns_cache.get(
            _AAWM_ROUTE_HOST_LOCAL_LOOKUP_CACHE_KEY
        )
        if cached is not None:
            host_name, cached_source, expires_at = cached
            if expires_at > now:
                return host_name, _aawm_route_host_local_cache_source_label(
                    cached_source
                )
            _aawm_route_host_reverse_dns_cache.pop(
                _AAWM_ROUTE_HOST_LOCAL_LOOKUP_CACHE_KEY, None
            )
        cached = _aawm_route_host_reverse_dns_cache.get(fallback_cache_key)
        if cached is not None:
            host_name, cached_source, expires_at = cached
            if expires_at > now:
                return host_name, _aawm_route_host_local_cache_source_label(
                    cached_source
                )
            _aawm_route_host_reverse_dns_cache.pop(fallback_cache_key, None)

    # Tailscale self-identity snapshot is local file I/O only (no DNS).
    tailscale_self = _resolve_aawm_route_host_name_from_tailscale_self_identity(
        monotonic_now=now,
        snapshot_paths=snapshot_paths,
    )
    if tailscale_self is not None:
        return tailscale_self

    if not allow_blocking_lookup:
        # Fast path for hot request handlers: return loopback immediately and
        # enrich MagicDNS / hostname discovery in the background.
        _schedule_aawm_route_host_name_enrichment(
            local_source,
            local_source=local_source,
        )
        return _AAWM_ROUTE_HOST_LOOPBACK_LABEL, local_source

    resolved_host: Optional[str] = None
    resolved_source = "magicdns_local"
    for candidate_ip in _discover_local_tailscale_ipv4_candidates():
        resolved_host = _resolve_hostname_via_magicdns(candidate_ip)
        if resolved_host:
            break

    if resolved_host:
        _store_aawm_route_host_reverse_dns_cache(
            _AAWM_ROUTE_HOST_LOCAL_LOOKUP_CACHE_KEY,
            resolved_host,
            resolved_source,
            now=now,
            ttl_for_source=_aawm_route_host_local_cache_ttl_for_source,
        )
        return resolved_host, resolved_source

    _store_aawm_route_host_reverse_dns_cache(
        fallback_cache_key,
        _AAWM_ROUTE_HOST_LOOPBACK_LABEL,
        local_source,
        now=now,
        ttl_for_source=_aawm_route_host_local_cache_ttl_for_source,
    )
    return _AAWM_ROUTE_HOST_LOOPBACK_LABEL, local_source


def _aawm_route_host_cache_ttl_for_source(source: str) -> float:
    if source == "ip_literal":
        return _AAWM_ROUTE_HOST_IP_LITERAL_CACHE_TTL_SECONDS
    return _AAWM_ROUTE_HOST_REVERSE_DNS_CACHE_TTL_SECONDS


def _aawm_route_host_cache_source_label(source: str) -> str:
    if source.endswith("_cache"):
        return source
    return f"{source}_cache"


def _aawm_route_host_ptr_qname(client_ip: str) -> Optional[str]:
    try:
        parsed = ipaddress.ip_address(client_ip)
    except ValueError:
        return None
    if parsed.version != 4:
        return None
    return ".".join(reversed(str(parsed).split("."))) + ".in-addr.arpa"


def _encode_dns_name(name: str) -> bytes:
    encoded = bytearray()
    for label in name.split("."):
        if not label:
            continue
        label_bytes = label.encode("idna")
        if len(label_bytes) > 63:
            raise ValueError("dns label too long")
        encoded.append(len(label_bytes))
        encoded.extend(label_bytes)
    encoded.append(0)
    return bytes(encoded)


def _decode_dns_name(data: bytes, offset: int) -> tuple[str, int]:
    labels: list[str] = []
    next_offset = offset
    jumped = False
    jumps = 0
    while offset < len(data):
        length = data[offset]
        if length == 0:
            offset += 1
            if not jumped:
                next_offset = offset
            break
        if length & 0xC0 == 0xC0:
            if offset + 1 >= len(data):
                break
            pointer = ((length & 0x3F) << 8) | data[offset + 1]
            jumps += 1
            if jumps > 16:
                break
            if not jumped:
                next_offset = offset + 2
                jumped = True
            offset = pointer
            continue
        offset += 1
        end = offset + length
        labels.append(data[offset:end].decode("ascii", errors="ignore"))
        offset = end
        if not jumped:
            next_offset = offset
    return ".".join(label for label in labels if label), next_offset


def _build_dns_query(
    qname: str,
    *,
    query_type: int,
    transaction_id: int = 0x1357,
) -> bytes:
    import random
    import struct

    tid = transaction_id if transaction_id is not None else random.randint(0, 65535)
    header = struct.pack("!HHHHHH", tid, 0x0100, 1, 0, 0, 0)
    query = _encode_dns_name(qname) + struct.pack("!HH", query_type, 1)
    return header + query


def _build_dns_ptr_query(qname: str, *, transaction_id: int = 0x1357) -> bytes:
    return _build_dns_query(
        qname,
        query_type=12,
        transaction_id=transaction_id,
    )


def _build_dns_a_query(qname: str, *, transaction_id: int = 0x2468) -> bytes:
    return _build_dns_query(
        qname,
        query_type=1,
        transaction_id=transaction_id,
    )


def _extract_ptr_hostnames_from_dns_response(data: bytes) -> list[str]:
    import struct

    if len(data) < 12:
        return []
    _, _, qdcount, ancount, _, _ = struct.unpack("!HHHHHH", data[:12])
    offset = 12
    for _ in range(qdcount):
        _, offset = _decode_dns_name(data, offset)
        if offset + 4 > len(data):
            return []
        offset += 4
    hostnames: list[str] = []
    for _ in range(ancount):
        _, offset = _decode_dns_name(data, offset)
        if offset + 10 > len(data):
            break
        rtype, _, _, rdlength = struct.unpack("!HHIH", data[offset : offset + 10])
        offset += 10
        rdata_end = offset + rdlength
        if rdata_end > len(data):
            break
        if rtype in {5, 12}:
            hostname, _ = _decode_dns_name(data, offset)
            if hostname:
                hostnames.append(hostname.rstrip("."))
        offset = rdata_end
    return hostnames


def _extract_ipv4_addresses_from_dns_response(data: bytes) -> list[str]:
    import struct

    if len(data) < 12:
        return []
    _, _, qdcount, ancount, _, _ = struct.unpack("!HHHHHH", data[:12])
    offset = 12
    for _ in range(qdcount):
        _, offset = _decode_dns_name(data, offset)
        if offset + 4 > len(data):
            return []
        offset += 4
    addresses: list[str] = []
    for _ in range(ancount):
        _, offset = _decode_dns_name(data, offset)
        if offset + 10 > len(data):
            break
        rtype, _, _, rdlength = struct.unpack("!HHIH", data[offset : offset + 10])
        offset += 10
        rdata_end = offset + rdlength
        if rdata_end > len(data):
            break
        if rtype == 1 and rdlength == 4:
            try:
                addresses.append(str(ipaddress.ip_address(data[offset:rdata_end])))
            except ValueError:
                pass
        offset = rdata_end
    return addresses


def _resolve_ipv4_via_magicdns(
    hostname: str,
    *,
    resolver: str = _AAWM_ROUTE_HOST_MAGICDNS_RESOLVER,
    port: int = _AAWM_ROUTE_HOST_MAGICDNS_PORT,
    timeout_seconds: float = _AAWM_ROUTE_HOST_REVERSE_DNS_TIMEOUT_SECONDS,
) -> list[str]:
    cleaned = _clean_aawm_route_log_field(hostname)
    if not cleaned or not _is_aawm_route_tailnet_domain(cleaned):
        return []
    query = _build_dns_a_query(cleaned.rstrip("."))
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.settimeout(timeout_seconds)
        sock.sendto(query, (resolver, port))
        data, _ = sock.recvfrom(4096)
    except Exception:
        return []
    finally:
        sock.close()

    addresses: list[str] = []
    for address in _extract_ipv4_addresses_from_dns_response(data):
        if _is_tailscale_cgnat_client_ip(address):
            addresses.append(address)
    return addresses


def _resolve_hostname_via_magicdns(
    client_ip: str,
    *,
    resolver: str = _AAWM_ROUTE_HOST_MAGICDNS_RESOLVER,
    port: int = _AAWM_ROUTE_HOST_MAGICDNS_PORT,
    timeout_seconds: float = _AAWM_ROUTE_HOST_REVERSE_DNS_TIMEOUT_SECONDS,
) -> Optional[str]:
    qname = _aawm_route_host_ptr_qname(client_ip)
    if not qname:
        return None
    query = _build_dns_ptr_query(qname)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.settimeout(timeout_seconds)
        sock.sendto(query, (resolver, port))
        data, _ = sock.recvfrom(4096)
    except Exception:
        return None
    finally:
        sock.close()

    for hostname in _extract_ptr_hostnames_from_dns_response(data):
        resolved = _hostname_label_from_reverse_lookup(hostname)
        if resolved:
            return resolved
    return None


def _resolve_aawm_route_host_name_from_ip(
    client_ip: Optional[str],
    *,
    monotonic_now: Optional[float] = None,
    allow_blocking_lookup: bool = True,
) -> tuple[Optional[str], Optional[str]]:
    normalized_ip = _normalize_aawm_route_client_ip(client_ip)
    if not normalized_ip:
        return None, None
    is_local, local_source = _is_aawm_route_local_display_ip(normalized_ip)
    if is_local:
        return _resolve_aawm_route_local_display_host(
            local_source=local_source,
            monotonic_now=monotonic_now,
            allow_blocking_lookup=allow_blocking_lookup,
        )
    try:
        ipaddress.ip_address(normalized_ip)
    except ValueError:
        return normalized_ip, "ip_literal"

    now = time.monotonic() if monotonic_now is None else monotonic_now
    with _aawm_route_host_reverse_dns_cache_lock:
        cached = _aawm_route_host_reverse_dns_cache.get(normalized_ip)
        if cached is not None:
            host_name, cached_source, expires_at = cached
            if expires_at > now:
                return host_name, _aawm_route_host_cache_source_label(cached_source)
            _aawm_route_host_reverse_dns_cache.pop(normalized_ip, None)

    if not allow_blocking_lookup:
        # Critical path: return IP attribution immediately. Do not cache the
        # provisional IP-literal so background enrichment can still perform
        # reverse DNS / MagicDNS and populate the cache for later requests
        # (RR-041 / RR-049 / D1-529).
        _schedule_aawm_route_host_name_enrichment(normalized_ip)
        return normalized_ip, "ip_literal"

    host_name = normalized_ip
    source = "ip_literal"
    # Never touch process-global socket.setdefaulttimeout. Use a dedicated
    # executor + per-call future timeout for gethostbyaddr; MagicDNS already
    # uses sock.settimeout on its own UDP socket.
    hostname = _gethostbyaddr_with_timeout(normalized_ip)
    if hostname:
        resolved = _hostname_label_from_reverse_lookup(hostname)
        if resolved:
            host_name = resolved
            source = "reverse_dns"
    if source == "ip_literal" and _is_tailscale_cgnat_client_ip(normalized_ip):
        resolved = _resolve_hostname_via_magicdns(normalized_ip)
        if resolved:
            host_name = resolved
            source = "magicdns_reverse"

    _store_aawm_route_host_reverse_dns_cache(
        normalized_ip,
        host_name,
        source,
        now=now,
    )
    return host_name, source


def _extract_aawm_route_request_client_ip(
    request: Request,
    *,
    general_settings: Optional[dict[str, Any]] = None,
) -> tuple[Optional[str], Optional[str]]:
    from litellm.proxy.auth.ip_address_utils import IPAddressUtils

    if general_settings is None:
        try:
            from litellm.proxy.proxy_server import (
                general_settings as proxy_general_settings,
            )

            general_settings = proxy_general_settings
        except ImportError:
            general_settings = {}

    effective_general_settings = dict(general_settings or {})
    if "aawm_route_use_x_forwarded_for" in effective_general_settings:
        effective_general_settings["use_x_forwarded_for"] = (
            effective_general_settings["aawm_route_use_x_forwarded_for"]
        )
        effective_general_settings["mcp_trusted_proxy_ranges"] = (
            effective_general_settings.get("aawm_route_trusted_proxy_ranges")
        )

    raw_ip = IPAddressUtils.get_mcp_client_ip(
        request,
        effective_general_settings,
    )
    scope = getattr(request, "scope", None)
    client = scope.get("client") if isinstance(scope, dict) else None
    if isinstance(client, (list, tuple)) and client:
        request_client_ip = str(client[0])
    elif getattr(request, "client", None) is not None:
        request_client_ip = getattr(request.client, "host", None)
    else:
        request_client_ip = None
    request_client_normalized_ip = _normalize_aawm_route_client_ip(request_client_ip)

    if not raw_ip:
        raw_ip = request_client_ip
    normalized_ip = _normalize_aawm_route_client_ip(raw_ip)
    if not raw_ip:
        return normalized_ip, None
    headers = dict(getattr(request, "headers", {}) or {})
    x_forwarded_for = _get_case_insensitive_header_value(
        headers,
        ("x-forwarded-for",),
    )
    if x_forwarded_for:
        x_forwarded_for_normalized = _normalize_aawm_route_client_ip(x_forwarded_for)
        if x_forwarded_for_normalized:
            try:
                # Treat malformed/non-IP XFF values as untrusted and preserve the
                # actual request-socket client attribution.
                ipaddress.ip_address(x_forwarded_for_normalized)
            except ValueError:
                return request_client_normalized_ip, "request_client"
            if x_forwarded_for_normalized == normalized_ip:
                return normalized_ip, "x_forwarded_for"

    return normalized_ip, "request_client"


def _normalize_aawm_route_host_attribution(
    value: Any,
) -> Optional[dict[str, Optional[str]]]:
    if not isinstance(value, dict):
        return None
    attribution = {
        "client_ip": _normalize_aawm_route_client_ip(value.get("client_ip")),
        "client_ip_source": _clean_aawm_route_log_field(value.get("client_ip_source")),
        "host_name": _clean_aawm_route_log_field(value.get("host_name")),
        "host_name_source": _clean_aawm_route_log_field(
            value.get("host_name_source")
        ),
    }
    if not any(attribution.values()):
        return None
    return attribution


def _get_aawm_route_host_attribution_from_request_state(
    request: Optional[Request],
) -> Optional[dict[str, Optional[str]]]:
    if request is None:
        return None
    request_state = getattr(request, "state", None)
    if request_state is None:
        return None
    return _normalize_aawm_route_host_attribution(
        getattr(request_state, _AAWM_ROUTE_HOST_ATTRIBUTION_STATE_KEY, None)
    )


def _set_aawm_route_host_attribution_request_state(
    request: Optional[Request],
    attribution: Any,
) -> None:
    if request is None:
        return
    request_state = getattr(request, "state", None)
    if request_state is None:
        return
    normalized = _normalize_aawm_route_host_attribution(attribution)
    if normalized is None:
        return
    setattr(request_state, _AAWM_ROUTE_HOST_ATTRIBUTION_STATE_KEY, normalized)


def _extract_aawm_route_host_attribution_from_metadata(
    metadata: Optional[dict[str, Any]],
) -> Optional[dict[str, Optional[str]]]:
    if not isinstance(metadata, dict):
        return None
    return _normalize_aawm_route_host_attribution(
        {
            "client_ip": (
                metadata.get("client_ip")
                or metadata.get("requester_ip_address")
            ),
            "client_ip_source": metadata.get("client_ip_source"),
            "host_name": metadata.get("host_name"),
            "host_name_source": metadata.get("host_name_source"),
        }
    )


def _select_aawm_route_host_attribution_for_request(
    request: Optional[Request],
    metadata: dict[str, Any],
) -> Optional[dict[str, Optional[str]]]:
    """Return precomputed host attribution that still matches request IP.

    State-scoped attribution from pre-call should be reused on the same request
    when the computed client IP still matches.  Stale metadata/state is ignored
    so fresh request data remains authoritative.
    """
    if request is None:
        return None

    try:
        request_client_ip, _ = _extract_aawm_route_request_client_ip(request)
    except Exception:  # noqa: BLE001
        request_client_ip = None

    cached = _get_aawm_route_host_attribution_from_request_state(request)
    if cached is not None:
        if request_client_ip is None or cached.get("client_ip") == request_client_ip:
            return cached

    metadata_attribution = _extract_aawm_route_host_attribution_from_metadata(
        metadata,
    )
    if metadata_attribution is None:
        return None
    metadata_client_ip = metadata_attribution.get("client_ip")
    if request_client_ip is None or metadata_client_ip == request_client_ip:
        return metadata_attribution
    return None


def resolve_aawm_route_host_attribution(
    request: Request,
    *,
    general_settings: Optional[dict[str, Any]] = None,
    client_ip: Optional[str] = None,
    client_ip_source: Optional[str] = None,
    allow_blocking_lookup: bool = False,
) -> dict[str, Optional[str]]:
    """Resolve client IP + host label for route attribution.

    By default this is a non-blocking fast path suitable for hot request
    handlers: cache hits and local-file Tailscale identity return immediately,
    while reverse DNS / MagicDNS are scheduled as background enrichment.
    Pass ``allow_blocking_lookup=True`` (or use
    ``aresolve_aawm_route_host_attribution``) when the caller can wait for a
    full resolution off the event loop.
    """
    if client_ip is None:
        client_ip, client_ip_source = _extract_aawm_route_request_client_ip(
            request,
            general_settings=general_settings,
        )
    else:
        client_ip = _normalize_aawm_route_client_ip(client_ip)
    host_name, host_name_source = _resolve_aawm_route_host_name_from_ip(
        client_ip,
        allow_blocking_lookup=allow_blocking_lookup,
    )
    return {
        "client_ip": client_ip,
        "client_ip_source": client_ip_source,
        "host_name": host_name,
        "host_name_source": host_name_source,
    }


async def aresolve_aawm_route_host_attribution(
    request: Request,
    *,
    general_settings: Optional[dict[str, Any]] = None,
    client_ip: Optional[str] = None,
    client_ip_source: Optional[str] = None,
    allow_blocking_lookup: bool = True,
) -> dict[str, Optional[str]]:
    """Async host attribution that never blocks the event loop on DNS.

    When ``allow_blocking_lookup`` is True (default), reverse DNS / MagicDNS
    run via ``asyncio.to_thread``. When False, returns the same immediate
    IP-literal / cache fast path as the sync API.
    """
    if not allow_blocking_lookup:
        return resolve_aawm_route_host_attribution(
            request,
            general_settings=general_settings,
            client_ip=client_ip,
            client_ip_source=client_ip_source,
            allow_blocking_lookup=False,
        )
    return await asyncio.to_thread(
        resolve_aawm_route_host_attribution,
        request,
        general_settings=general_settings,
        client_ip=client_ip,
        client_ip_source=client_ip_source,
        allow_blocking_lookup=True,
    )


def _format_aawm_route_client_version_label(
    client_product_label: Optional[str],
) -> Optional[str]:
    if not client_product_label:
        return None
    if "/" in client_product_label:
        client_name, client_version = client_product_label.split("/", 1)
        return (
            f"{_normalize_aawm_route_log_known_client_name(client_name)}"
            f"[{client_version}]"
        )
    return _normalize_aawm_route_log_known_client_name(client_product_label)


def build_aawm_route_repo_client_host_label(
    *,
    repository: Optional[str],
    client_product_label: Optional[str],
    host_name: Optional[str],
) -> Optional[str]:
    repository_label = _normalize_aawm_route_log_repository_label(repository)
    client_label = _format_aawm_route_client_version_label(client_product_label)
    host_label = _clean_aawm_route_log_field(host_name)
    segments: list[str] = []
    if repository_label and client_label:
        segments.append(f"{repository_label}#{client_label}")
    elif repository_label:
        segments.append(repository_label)
    elif client_label:
        segments.append(client_label)
    if not segments:
        return host_label
    base = segments[0]
    if host_label:
        return f"{base}@{host_label}"
    return base


_AAWM_ROUTE_ROLLUP_STATUS_VALUES = (
    "Degraded",
    "Cooling Down",
    "Failed",
    "Exhausted",
    "Ineligible",
    "Incomplete",
    "Recovered",
)
_AAWM_ROUTE_ROLLUP_REQUEST_TERMINAL_STATUS_VALUES = frozenset(
    {"Failed", "Exhausted", "Recovered"}
)
_aawm_route_rollup_lock = threading.Lock()
_aawm_route_rollup_accumulator: Optional["AawmRouteRollupAccumulator"] = None
_aawm_route_rollup_flush_stop = threading.Event()
_aawm_route_rollup_flush_thread: Optional[threading.Thread] = None
_aawm_route_rollup_flush_thread_lock = threading.Lock()
_aawm_route_rollup_flush_poll_seconds = 1.0
_aawm_route_rollup_monotonic_now: Callable[[], float] = time.monotonic
_aawm_route_log_dedup_lock = threading.Lock()
_aawm_route_log_dedup_seen: dict[tuple[str, ...], float] = {}
_aawm_route_log_dedup_order: deque[tuple[str, ...]] = deque()
_aawm_route_observation_lock = threading.Lock()
_aawm_route_observation_digest_cache: "weakref.WeakKeyDictionary[Any, str]" = (
    weakref.WeakKeyDictionary()
)
_aawm_route_observation_logger_name = "litellm.proxy.aawm_route_rollup_observation"
_AAWM_ROUTE_OBSERVATION_MAX_ENDPOINT_CHARS = 96
_AAWM_ROUTE_OBSERVATION_MAX_GROUP_HEADER_CHARS = 256
_AAWM_ROUTE_OBSERVATION_MAX_MODEL_CHARS = 128
_AAWM_ROUTE_LOG_SAFE_QUERY_KEYS = frozenset(
    {
        "alt",
        "api-version",
        "beta",
        "stream",
    }
)
_AAWM_ROUTE_LOG_AGENT_METADATA_KEYS = (
    "agent_name",
    "aawm_agent_name",
    "aawm_claude_agent_name",
    "codex_agent_name",
)
_AAWM_ROUTE_LOG_AGENT_ID_METADATA_KEYS = (
    "agent_id",
    "aawm_agent_id",
    "aawm_claude_agent_id",
    "claude_agent_id",
    "codex_agent_id",
    "actor_id",
    "aawm_actor_id",
)
_AAWM_ROUTE_LOG_AGENT_HEADER_KEYS = (
    "x-aawm-agent-name",
    "x-litellm-agent-name",
    "x-agent-name",
)
_AAWM_ROUTE_LOG_AGENT_ID_HEADER_KEYS = (
    "x-aawm-agent-id",
    "x-litellm-agent-id",
    "x-agent-id",
    "x-claude-agent-id",
    "x-codex-agent-id",
    "x-aawm-actor-id",
    "x-actor-id",
)
_AAWM_ROUTE_ROLLUP_SESSION_METADATA_KEYS = (
    "session_id",
    "aawm_session_id",
    "codex_session_id",
    "claude_session_id",
    "anthropic_session_id",
)
_AAWM_ROUTE_ROLLUP_SESSION_HEADER_KEYS = (
    "session_id",
    "x-session-id",
    "x-aawm-session-id",
    "x-codex-session-id",
    "x-claude-session-id",
    "anthropic-beta-session-id",
)
_AAWM_ROUTE_ROLLUP_THREAD_ID_METADATA_KEYS = (
    "thread_id",
    "aawm_thread_id",
    "codex_thread_id",
    "claude_thread_id",
)
_AAWM_ROUTE_ROLLUP_THREAD_ID_HEADER_KEYS = (
    "x-thread-id",
    "x-aawm-thread-id",
    "x-codex-thread-id",
    "x-claude-thread-id",
)
_AAWM_ROUTE_ROLLUP_PARENT_THREAD_ID_METADATA_KEYS = (
    "parent_thread_id",
)
_AAWM_ROUTE_ROLLUP_PARENT_THREAD_ID_HEADER_KEYS = (
    "x-codex-parent-thread-id",
)
_AAWM_ROUTE_ROLLUP_PARENT_ACTOR_ID_METADATA_KEYS = (
    "parent_actor_id",
    "parent_agent_id",
)
_AAWM_ROUTE_ROLLUP_ORIGINATING_CALL_ID_METADATA_KEYS = (
    "originating_litellm_call_id",
    "parent_litellm_call_id",
)
_AAWM_ROUTE_LOG_REPOSITORY_METADATA_KEYS = (
    "repository",
    "aawm_repository",
    "source_repository",
    "repo",
    "repo_name",
    "repository_name",
    "git_repository",
    "vcs_repository",
    "workspace_root",
    "workspaceRoot",
    "project_root",
    "projectRoot",
    "root_path",
    "rootPath",
    "working_directory",
    "workingDirectory",
    "cwd_path",
    "cwdPath",
    "cwd_uri",
    "cwdUri",
    "aawm_claude_project",
)
_AAWM_ROUTE_LOG_REPOSITORY_HEADER_KEYS = (
    "x-aawm-repository",
    "x-litellm-repository",
    "x-repository",
    "x-git-repository",
)
_AAWM_ROUTE_LOG_REPOSITORY_TENANT_HEADER_KEYS = (
    "x-aawm-tenant-id",
    "x-litellm-tenant-id",
    "x-litellm-organization-id",
    "x-litellm-org-id",
    "x-organization-id",
    "x-org-id",
    "x-litellm-team-id",
    "x-team-id",
)
_AAWM_ROUTE_LOG_CLIENT_LABEL_METADATA_KEYS = (
    "client_name_version",
    "client_label",
    "aawm_client_label",
    "client_user_agent",
    "user_agent",
)
_AAWM_ROUTE_LOG_CLIENT_NAME_METADATA_KEYS = (
    "client_name",
    "aawm_client_name",
    "application_name",
    "app_name",
)
_AAWM_ROUTE_LOG_CLIENT_VERSION_METADATA_KEYS = (
    "client_version",
    "aawm_client_version",
    "application_version",
    "app_version",
)
_AAWM_ROUTE_LOG_CLIENT_LABEL_HEADER_KEYS = (
    "x-aawm-client",
    "x-litellm-client",
    "x-client",
    "x-client-name-version",
    "user-agent",
)
_AAWM_ROUTE_LOG_CLIENT_NAME_HEADER_KEYS = (
    "x-aawm-client-name",
    "x-litellm-client-name",
    "x-client-name",
)
_AAWM_ROUTE_LOG_CLIENT_VERSION_HEADER_KEYS = (
    "x-aawm-client-version",
    "x-litellm-client-version",
    "x-client-version",
)
_AAWM_ROUTE_LOG_MODEL_ALIAS_METADATA_KEYS = (
    "inbound_model_alias",
    "requested_model_alias",
    "model_alias_label",
    "anthropic_auto_agent_alias",
    "codex_auto_agent_alias",
)
_AAWM_ROUTE_LOG_SELECTED_MODEL_METADATA_KEYS = (
    "codex_auto_agent_selected_model",
    "anthropic_auto_agent_selected_model",
    "anthropic_adapter_model",
    "xai_oauth_public_model",
    "xai_oauth_upstream_model",
    "grok_model_override",
)
_AAWM_ROUTE_LOG_TOP_LEVEL_METADATA_KEYS = (
    _AAWM_ROUTE_LOG_AGENT_METADATA_KEYS
    + _AAWM_ROUTE_LOG_AGENT_ID_METADATA_KEYS
    + _AAWM_ROUTE_LOG_REPOSITORY_METADATA_KEYS
    + _AAWM_ROUTE_LOG_CLIENT_LABEL_METADATA_KEYS
    + _AAWM_ROUTE_LOG_CLIENT_NAME_METADATA_KEYS
    + _AAWM_ROUTE_LOG_CLIENT_VERSION_METADATA_KEYS
    + _AAWM_ROUTE_LOG_MODEL_ALIAS_METADATA_KEYS
    + _AAWM_ROUTE_LOG_SELECTED_MODEL_METADATA_KEYS
    + _AAWM_ROUTE_ROLLUP_SESSION_METADATA_KEYS
    + _AAWM_ROUTE_ROLLUP_THREAD_ID_METADATA_KEYS
    + (
        _AAWM_ROUTE_LOG_REASONING_EFFORT_METADATA_KEY,
        "canonical_session_identity",
        "canonical_thread_id",
        "parent_thread_id",
        "litellm_call_id",
        "logical_model",
        "trace_name",
        "trace_user_id",
        "workload_type",
        "workload_subtype",
    )
)
_AAWM_ROUTE_LOG_TENANT_REPOSITORY_FRAGMENTS = (
    "harness",
    "validation",
)
_AAWM_ROUTE_ROLLUP_AGENT_NAME_PROVENANCE_VALUES = frozenset(
    {
        "absent",
        "codex_turn",
        "header",
        "agent_dispatch",
        "client_metadata",
        "structured",
        "structured_nested",
        "inferred_role",
    }
)
_AAWM_ROUTE_ROLLUP_IDENTITY_SOURCE_KIND_KEY = (
    "_aawm_route_rollup_identity_source_kind"
)
_AAWM_ROUTE_ROLLUP_PROVENANCE_SOURCE_KEY = "aawm_agent_name_source"
_AAWM_ROUTE_LOG_REPOSITORY_PLACEHOLDER_VALUES = {
    ".analysis",
    ".codex",
    "agent-ok",
    "deep",
    "docker-compose.yml",
    "fixture",
    "myapp",
    "nonexistent-worktree",
    "two",
    "wt",
    "wt-ops-xyz",
    "x",
}


def _get_aawm_route_log_dedup_window_seconds() -> float:
    raw_value = os.getenv("AAWM_ROUTE_LOG_DEDUP_WINDOW_SECONDS", "5")
    try:
        return max(0.0, float(raw_value))
    except Exception:
        return 5.0


def clear_aawm_route_log_dedup_state() -> None:
    with _aawm_route_log_dedup_lock:
        _aawm_route_log_dedup_seen.clear()
        _aawm_route_log_dedup_order.clear()


def get_aawm_route_rollup_interval_seconds() -> int:
    raw_value = os.getenv(
        _AAWM_ROUTE_ROLLUP_INTERVAL_ENV,
        str(_AAWM_ROUTE_ROLLUP_DEFAULT_INTERVAL_SECONDS),
    )
    try:
        return max(0, int(float(raw_value)))
    except Exception:
        return _AAWM_ROUTE_ROLLUP_DEFAULT_INTERVAL_SECONDS


def aawm_route_rollups_enabled() -> bool:
    return get_aawm_route_rollup_interval_seconds() > 0


def _normalize_aawm_route_rollup_status(status: Optional[str]) -> Optional[str]:
    if status is None:
        return None
    cleaned = " ".join(str(status).strip().split())
    if not cleaned:
        return None
    for allowed_status in _AAWM_ROUTE_ROLLUP_STATUS_VALUES:
        if cleaned.casefold() == allowed_status.casefold():
            return allowed_status
    return None


def _normalize_aawm_route_log_reasoning_effort(
    value: Any,
) -> str:
    """Return the request's effort token for rollup ``model:effort``.

    Absent/empty effort stays ``none``. A populated value is logged as sent
    after log-safe sanitizing; it is not clamped to a fixed allowlist.
    """

    if value is None:
        return "none"
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        return "none"
    cleaned = _clean_aawm_route_log_field(value)
    if not cleaned:
        return "none"
    token = cleaned.casefold()
    if token.startswith(("bearer ", "sk-", "pk-", "xai-", "ya29.")):
        return "none"
    if len(token) > _AAWM_ROUTE_ROLLUP_REASONING_EFFORT_MAX_CHARS:
        token = token[: _AAWM_ROUTE_ROLLUP_REASONING_EFFORT_MAX_CHARS]
    return token


def _extract_aawm_route_log_provider_bound_reasoning_effort(
    provider_bound_body: Optional[dict[str, Any]],
) -> tuple[bool, Optional[str]]:
    if not isinstance(provider_bound_body, dict):
        return False, None

    reasoning = provider_bound_body.get("reasoning")
    if isinstance(reasoning, dict) and "effort" in reasoning:
        return True, _normalize_aawm_route_log_reasoning_effort(reasoning.get("effort"))
    if isinstance(reasoning, str) and reasoning.strip():
        return True, _normalize_aawm_route_log_reasoning_effort(reasoning)

    if "reasoning_effort" in provider_bound_body:
        return (
            True,
            _normalize_aawm_route_log_reasoning_effort(
                provider_bound_body.get("reasoning_effort")
            ),
        )

    output_config = provider_bound_body.get("output_config")
    if isinstance(output_config, dict) and "effort" in output_config:
        return True, _normalize_aawm_route_log_reasoning_effort(
            output_config.get("effort")
        )

    return False, None


def _format_aawm_route_rollup_client_context_label(
    *,
    group_header_label: str,
    client_product_label: Optional[str],
    host_name: Optional[str] = None,
) -> Optional[str]:
    if "@" in group_header_label or "#" in group_header_label:
        cleaned = _clean_aawm_route_log_field(group_header_label)
        if cleaned:
            return cleaned
    return build_aawm_route_repo_client_host_label(
        repository=group_header_label,
        client_product_label=client_product_label,
        host_name=host_name,
    )


def build_aawm_route_rollup_group_header_label(
    *,
    repository: Optional[str],
    client_product_label: Optional[str],
    host_name: Optional[str] = None,
    agent_name: Optional[str] = None,
) -> Optional[str]:
    label = build_aawm_route_repo_client_host_label(
        repository=repository,
        client_product_label=client_product_label,
        host_name=host_name,
    )
    normalized_agent_name = _normalize_aawm_route_log_agent_label(agent_name)
    if label and normalized_agent_name:
        return f"{label}[{normalized_agent_name}]"
    if normalized_agent_name:
        return f"[{normalized_agent_name}]"
    return label


def _format_aawm_route_rollup_status_tag(status: Optional[str]) -> str:
    normalized_status = _normalize_aawm_route_rollup_status(status)
    if not normalized_status:
        return ""
    return f" [{normalized_status}]"


def _resolve_aawm_route_rollup_default_destination(
    incoming_endpoint: str,
) -> Optional[str]:
    parsed_endpoint = urlparse(incoming_endpoint)
    endpoint_path = parsed_endpoint.path
    if endpoint_path.startswith("/anthropic/"):
        return f"api.anthropic.com{endpoint_path.removeprefix('/anthropic')}"
    if endpoint_path.startswith("/openai_passthrough/"):
        provider_path = endpoint_path.removeprefix("/openai_passthrough/")
        if provider_path.startswith("v1/"):
            provider_path = provider_path.removeprefix("v1/")
        if provider_path:
            return f"chatgpt.com/backend-api/codex/{provider_path}"
    return None


class _RollupSublineKey(NamedTuple):
    model: str
    effort: str
    target: str
    account: "str | None"
    daybreak_enabled: bool
    status: "str | None" = None


_RollupSublineFields = tuple[
    str,
    str,
    int,
    "str | None",
    str,
    "str | None",
    int,
    tuple[str, ...],
    int,
    tuple[str, ...],
    "str | None",
    int,
    float,
    tuple[str, ...],
    bool,
]


def _resolve_aawm_route_rollup_redundant_destination(
    *,
    incoming_endpoint: str,
    sublines: list[_RollupSublineFields],
) -> Optional[str]:
    default_destination = _resolve_aawm_route_rollup_default_destination(
        incoming_endpoint
    )
    if default_destination is not None:
        return default_destination
    if not sublines:
        return None

    destinations: set[str] = set()
    for subline in sublines:
        outgoing_target = subline[4]
        if not outgoing_target:
            continue
        destinations.add(outgoing_target)
        if len(destinations) > 1:
            return None
    if not destinations:
        return None
    return next(iter(destinations))


def _format_aawm_route_rollup_subline_destination_suffix(
    *,
    outgoing_target: str,
    common_destination: Optional[str],
) -> str:
    if not outgoing_target:
        return ""
    if common_destination is not None and outgoing_target == common_destination:
        return ""
    return f" -> {outgoing_target}"


def _format_aawm_route_rollup_elapsed_wait(seconds: float) -> str:
    elapsed = max(0.0, float(seconds))
    if elapsed >= 60.0:
        minutes = elapsed / 60.0
        if abs(minutes - round(minutes)) < 0.05:
            amount = int(round(minutes))
            unit = "minute" if amount == 1 else "minutes"
            return f"{amount} {unit}"
        rendered = f"{minutes:.1f}".rstrip("0").rstrip(".")
        return f"{rendered} minutes"
    if abs(elapsed - round(elapsed)) < 0.05:
        amount = int(round(elapsed))
        unit = "second" if amount == 1 else "seconds"
        return f"{amount} {unit}"
    rendered = f"{elapsed:.1f}".rstrip("0").rstrip(".")
    return f"{rendered} seconds"


def _format_aawm_route_rollup_retry_suffix(
    *,
    retry_count: int,
    elapsed_wait_seconds: float,
    reasons: tuple[str, ...],
) -> str:
    if retry_count <= 0:
        return ""
    reason_text = ", ".join(reason for reason in reasons if reason) or "Unspecified"
    return (
        f" [Retry ({reason_text}): {retry_count} | Elapsed Wait: "
        f"{_format_aawm_route_rollup_elapsed_wait(elapsed_wait_seconds)}]"
    )


def _display_reasoning_level(model_label: str, effort: str) -> str:
    if effort == "disabled" and _AAWM_ROUTE_ROLLUP_PERSISTENT_EFFORT_MODEL_RE.fullmatch(model_label):
        return "persistent"
    return effort


def _format_aawm_route_rollup_lines(
    *,
    group_header_label: str,
    incoming_endpoint: str,
    sublines: list[_RollupSublineFields],
    request_outcome: Optional[str] = None,
    now: Optional[datetime] = None,
    early: bool = False,
) -> list[str]:
    timestamp = (now or datetime.now()).strftime("%Y%m%d %H:%M:%S")
    header_segments = [timestamp]
    if early:
        header_segments.append("[EARLY]")
    header_segments.extend(
        [
            group_header_label,
            incoming_endpoint,
        ]
    )
    lines = [" ".join(header_segments)]
    common_destination = _resolve_aawm_route_rollup_redundant_destination(
        incoming_endpoint=incoming_endpoint,
        sublines=sublines,
    )
    for (
        model_label,
        effort,
        turns,
        status,
        outgoing_target,
        message,
        approved_reviews,
        approved_rationales,
        denied_reviews,
        denied_rationales,
        account_display,
        retry_count,
        retry_wait_seconds,
        retry_reasons,
        daybreak_enabled,
    ) in sublines:
        message_suffix = f" [{message}]" if message else ""
        account_suffix = f" ({account_display})" if account_display else ""
        display_effort = _display_reasoning_level(model_label, effort)
        daybreak_suffix = " [Daybreak]" if daybreak_enabled else ""
        lines.append(
            f" - {model_label}{account_suffix}:{display_effort}{daybreak_suffix} - Turns: {turns}"
            f"{_format_aawm_route_rollup_retry_suffix(retry_count=retry_count, elapsed_wait_seconds=retry_wait_seconds, reasons=retry_reasons)}"
            f"{message_suffix}"
            f"{_format_aawm_route_rollup_status_tag(status)}"
            f"{_format_aawm_route_rollup_subline_destination_suffix(outgoing_target=outgoing_target, common_destination=common_destination)}"
        )
        if approved_reviews:
            lines.append(f"   - Approved: {approved_reviews}")
            lines.extend(f"     - {rationale}" for rationale in approved_rationales)
        if denied_reviews:
            lines.append(f"   - Denied: {denied_reviews}")
            lines.extend(f"     - {rationale}" for rationale in denied_rationales)
    if request_outcome:
        lines.append(f" - Request: [{request_outcome}]")
    return lines


@dataclass(frozen=True)
class _AawmRouteRollupOriginIdentity:
    litellm_call_id: Optional[str] = None
    canonical_session_identity: Optional[str] = None
    actor_id: Optional[str] = None
    thread_id: Optional[str] = None
    provider: Optional[str] = None
    account_identity: Optional[str] = None
    account_display: Optional[str] = None


@dataclass(frozen=True)
class _AawmRouteRollupReviewCorrelation:
    originating_litellm_call_id: Optional[str] = None
    canonical_session_identity: Optional[str] = None
    parent_actor_id: Optional[str] = None
    parent_thread_id: Optional[str] = None


@dataclass(frozen=True)
class _AawmRouteRollupRequestTerminalState:
    status: str
    sequence: int
    message: Optional[str] = None


@dataclass
class _AawmRouteRollupSubline:
    turns: int = 0
    status: Optional[str] = None
    status_sequence: int = 0
    message: Optional[str] = None
    origin_identities: set[_AawmRouteRollupOriginIdentity] = field(
        default_factory=set
    )
    request_terminal_states: dict[str, _AawmRouteRollupRequestTerminalState] = (
        field(default_factory=dict)
    )
    unscoped_terminal_state: Optional[_AawmRouteRollupRequestTerminalState] = None
    approved_reviews: int = 0
    approved_rationales: list[str] = field(default_factory=list)
    denied_reviews: int = 0
    denied_rationales: list[str] = field(default_factory=list)
    retry_logical_count: int = 0
    retry_elapsed_wait_seconds: float = 0.0
    retry_failed_attempt_seconds: float = 0.0
    retry_reasons: list[str] = field(default_factory=list)

    def add_retry_facts(self, facts: Optional[dict[str, Any]]) -> None:
        """Add one request-final retry snapshot once.

        The metadata flag stops the same cumulative snapshot from landing on
        another account row or a second finalization of this request.
        """

        if not isinstance(facts, dict):
            return
        source = facts.get("source")
        if isinstance(source, dict) and source.get("aawm_openai_retry_rollup_applied") is True:
            return
        count = facts.get("logical_retries")
        if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
            return
        wait = facts.get("elapsed_wait_seconds")
        if not isinstance(wait, (int, float)) or isinstance(wait, bool):
            wait = 0.0
        failed = facts.get("failed_attempt_seconds")
        if not isinstance(failed, (int, float)) or isinstance(failed, bool):
            failed = 0.0
        reasons = facts.get("reasons")
        if not isinstance(reasons, tuple):
            reasons = ()
        self.retry_logical_count += count
        self.retry_elapsed_wait_seconds += max(0.0, float(wait))
        self.retry_failed_attempt_seconds += max(0.0, float(failed))
        for reason in reasons:
            if isinstance(reason, str) and reason and reason not in self.retry_reasons:
                self.retry_reasons.append(reason)
        if isinstance(source, dict):
            source["aawm_openai_retry_rollup_applied"] = True

    def has_flushable_activity(self) -> bool:
        """True when the subline is a completed turn or a tagged/status row.

        Untagged ``Turns: 0`` inventory siblings (effort-split or
        candidate-selection rows with no status/message) are not operator
        visible and must not flush as if they were failed turns.
        """
        return (
            self.turns > 0
            or self.status is not None
            or bool(self.message)
            or self.approved_reviews > 0
            or self.denied_reviews > 0
            or self.retry_logical_count > 0
        )

    def register_origin_identity(
        self,
        identity: _AawmRouteRollupOriginIdentity,
    ) -> None:
        if len(self.origin_identities) >= _AAWM_ROUTE_ROLLUP_MAX_ORIGIN_IDENTITIES:
            return
        self.origin_identities.add(identity)

    def record_terminal_status(
        self,
        *,
        status: str,
        sequence: int,
        message: Optional[str],
        origin_identity: Optional[_AawmRouteRollupOriginIdentity],
    ) -> None:
        state = _AawmRouteRollupRequestTerminalState(
            status=status,
            sequence=sequence,
            message=message,
        )
        request_identity = (
            _normalize_aawm_route_rollup_identity(origin_identity.litellm_call_id)
            if origin_identity is not None
            else None
        )
        if request_identity and (
            request_identity in self.request_terminal_states
            or len(self.request_terminal_states)
            < _AAWM_ROUTE_ROLLUP_MAX_ORIGIN_IDENTITIES
        ):
            self.request_terminal_states[request_identity] = state
        elif not (
            state.status == "Recovered"
            and self.unscoped_terminal_state is not None
            and self.unscoped_terminal_state.status in {"Failed", "Exhausted"}
        ):
            # A terminal state without a stable request identity cannot be
            # reconciled safely by a later recovered request.
            self.unscoped_terminal_state = state

        effective_state = self._effective_terminal_state()
        if effective_state is None:
            return
        self.status = effective_state.status
        self.status_sequence = effective_state.sequence
        self.message = effective_state.message

    def _effective_terminal_state(
        self,
    ) -> Optional[_AawmRouteRollupRequestTerminalState]:
        states = list(self.request_terminal_states.values())
        if self.unscoped_terminal_state is not None:
            states.append(self.unscoped_terminal_state)
        if not states:
            return None

        unresolved = [
            state
            for state in states
            if state.status in {"Failed", "Exhausted"}
        ]
        if unresolved:
            return max(unresolved, key=lambda state: state.sequence)
        return max(states, key=lambda state: state.sequence)

    @staticmethod
    def _append_review_rationale(
        rationales: list[str],
        rationale: Optional[str],
    ) -> None:
        if rationale is None or len(rationales) >= _AAWM_ROUTE_ROLLUP_MAX_REVIEW_RATIONALES:
            return
        normalized = rationale.casefold()
        if any(existing.casefold() == normalized for existing in rationales):
            return
        rationales.append(rationale)

    def record_review(self, decision: AawmReviewDecision) -> None:
        if decision.outcome == "allow":
            self.approved_reviews += 1
            self._append_review_rationale(
                self.approved_rationales,
                decision.rationale,
            )
            return
        self.denied_reviews += 1
        self._append_review_rationale(
            self.denied_rationales,
            decision.rationale,
        )


@dataclass
class _AawmRouteRollupGroup:
    group_header_label: str
    incoming_endpoint: str
    provenance_snapshot: Optional[dict[str, Any]] = None
    provenance_contributing_origin_ids: set[str] = field(default_factory=set)
    provenance_nonmatching_contributing_origin_ids: set[str] = field(
        default_factory=set
    )
    provenance_unknown_origin_event_count: int = 0
    provenance_untracked_origin_events_count: int = 0
    sublines: dict[_RollupSublineKey, _AawmRouteRollupSubline] = field(default_factory=dict)
    subline_order: list[_RollupSublineKey] = field(default_factory=list)
    account_display_by_identity: dict[str, str] = field(default_factory=dict)
    request_terminal_states: dict[str, _AawmRouteRollupRequestTerminalState] = (
        field(default_factory=dict)
    )
    unscoped_terminal_state: Optional[_AawmRouteRollupRequestTerminalState] = None
    event_sequence: int = 0

    def record_request_terminal_status(
        self,
        *,
        status: str,
        sequence: int,
        message: Optional[str],
        request_identity: Optional[str],
    ) -> None:
        state = _AawmRouteRollupRequestTerminalState(
            status=status,
            sequence=sequence,
            message=message,
        )
        if request_identity and (
            request_identity in self.request_terminal_states
            or len(self.request_terminal_states)
            < _AAWM_ROUTE_ROLLUP_MAX_ORIGIN_IDENTITIES
        ):
            self.request_terminal_states[request_identity] = state
        elif not (
            state.status == "Recovered"
            and self.unscoped_terminal_state is not None
            and self.unscoped_terminal_state.status in {"Failed", "Exhausted"}
        ):
            self.unscoped_terminal_state = state

    def record_provenance_snapshot(
        self,
        snapshot: dict[str, Any],
        *,
        matches_observation_scope: bool,
    ) -> None:
        if self.provenance_snapshot is None:
            self.provenance_snapshot = dict(snapshot)
        origin_id = str(snapshot.get("litellm_call_id") or "")
        if not origin_id:
            self.provenance_unknown_origin_event_count += 1
        elif origin_id not in self.provenance_contributing_origin_ids:
            if (
                len(self.provenance_contributing_origin_ids)
                >= _AAWM_ROUTE_ROLLUP_MAX_ORIGIN_IDENTITIES
            ):
                self.provenance_untracked_origin_events_count += 1
                if matches_observation_scope:
                    self.provenance_snapshot.update(snapshot)
                return
            if not matches_observation_scope:
                self.provenance_nonmatching_contributing_origin_ids.add(
                    origin_id
                )
            self.provenance_contributing_origin_ids.add(origin_id)
        if matches_observation_scope:
            self.provenance_snapshot.update(snapshot)

    def effective_request_terminal_state(
        self,
    ) -> Optional[_AawmRouteRollupRequestTerminalState]:
        states = [
            *self.request_terminal_states.values(),
            *([self.unscoped_terminal_state] if self.unscoped_terminal_state else []),
        ]
        if not states:
            return None
        unresolved = [
            state
            for state in states
            if state.status in {"Failed", "Exhausted"}
        ]
        if unresolved:
            return max(unresolved, key=lambda state: state.sequence)
        return max(states, key=lambda state: state.sequence)

    def ordered_sublines(self) -> list[_RollupSublineFields]:
        account_display_map = _get_aawm_route_rollup_account_display_map()
        return [
            (
                subline_key.model,
                subline_key.effort,
                self.sublines[subline_key].turns,
                self.sublines[subline_key].status,
                subline_key.target,
                self.sublines[subline_key].message,
                self.sublines[subline_key].approved_reviews,
                tuple(self.sublines[subline_key].approved_rationales),
                self.sublines[subline_key].denied_reviews,
                tuple(self.sublines[subline_key].denied_rationales),
                account_display_map.get(subline_key.account)
                or self.account_display_by_identity.get(subline_key.account)
                if subline_key.account is not None
                else None,
                self.sublines[subline_key].retry_logical_count,
                self.sublines[subline_key].retry_elapsed_wait_seconds,
                tuple(self.sublines[subline_key].retry_reasons),
                subline_key.daybreak_enabled,
            )
            for subline_key in self.subline_order
            if subline_key in self.sublines
            and self.sublines[subline_key].has_flushable_activity()
        ]


class AawmRouteRollupAccumulator:
    def __init__(
        self,
        *,
        interval_seconds: Optional[int] = None,
        max_groups: int = _AAWM_ROUTE_ROLLUP_MAX_GROUPS,
        max_sublines: int = _AAWM_ROUTE_ROLLUP_MAX_SUBLINES,
    ) -> None:
        self._interval_seconds = (
            get_aawm_route_rollup_interval_seconds()
            if interval_seconds is None
            else max(0, int(interval_seconds))
        )
        self._max_groups = max(1, max_groups)
        self._max_sublines = max(1, max_sublines)
        self._groups: dict[tuple[str, str], _AawmRouteRollupGroup] = {}
        self._last_flush_monotonic = time.monotonic()

    def interval_seconds(self) -> int:
        return self._interval_seconds

    def enabled(self) -> bool:
        return self._interval_seconds > 0

    def clear(self) -> None:
        self._groups.clear()
        self._last_flush_monotonic = time.monotonic()

    def record(  # noqa: PLR0915 - inherited statement growth
        self,
        *,
        group_header_label: str,
        incoming_endpoint: str,
        outgoing_target: str,
        model_label: str,
        effort: str = "none",
        daybreak_enabled: bool = False,
        turns: int = 1,
        status: Optional[str] = None,
        message: Optional[str] = None,
        request_status: Optional[str] = None,
        provenance_snapshot: Optional[dict[str, Any]] = None,
        provenance_context_missing: bool = False,
        request_only: bool = False,
        origin_identity: Optional[_AawmRouteRollupOriginIdentity] = None,
        review_decision: Optional[AawmReviewDecision] = None,
        review_correlation: Optional[_AawmRouteRollupReviewCorrelation] = None,
        retry_facts: Optional[dict[str, Any]] = None,
        now: Optional[datetime] = None,
        _companion_collector: Optional[
            list[tuple[list[str], dict[str, Any]]]
        ] = None,
    ) -> list[str]:
        if not self.enabled():
            return []

        cleaned_group_header = _clean_aawm_route_log_field(group_header_label)
        cleaned_incoming_endpoint = _clean_aawm_route_log_field(incoming_endpoint)
        cleaned_outgoing_target = _clean_aawm_route_log_field(outgoing_target)
        cleaned_model_label = _clean_aawm_route_log_field(model_label)
        cleaned_message = _clean_aawm_route_log_field(message)
        if (
            not cleaned_group_header
            or not cleaned_incoming_endpoint
            or not cleaned_outgoing_target
            or (not cleaned_model_label and not request_only)
        ):
            return []

        normalized_status = _normalize_aawm_route_rollup_status(status)
        normalized_request_status = _normalize_aawm_route_rollup_status(request_status)
        if (
            request_only
            and normalized_request_status
            not in _AAWM_ROUTE_ROLLUP_REQUEST_TERMINAL_STATUS_VALUES
        ):
            return []
        emitted_lines: list[str] = []

        def register_provenance_snapshot(
            target_group: _AawmRouteRollupGroup,
        ) -> None:
            if provenance_snapshot is None:
                if provenance_context_missing:
                    target_group.provenance_unknown_origin_event_count += 1
                return
            target_group.record_provenance_snapshot(
                provenance_snapshot,
                matches_observation_scope=(
                    _aawm_route_rollup_observation_scope_matches(
                        provenance_snapshot.get("context"),
                        origin_identity=provenance_snapshot.get("origin_identity"),
                    )
                ),
            )

        correlated_group: Optional[_AawmRouteRollupGroup] = None
        if review_decision is not None and review_correlation is not None:
            correlated_group = self._record_correlated_review(
                decision=review_decision,
                correlation=review_correlation,
            )
        if correlated_group is not None:
            register_provenance_snapshot(correlated_group)
            emitted_lines.extend(
                self.flush_due(
                    now=now,
                    _companion_collector=_companion_collector,
                )
            )
            return emitted_lines

        group_key = (
            cleaned_group_header,
            cleaned_incoming_endpoint,
        )
        cleaned_effort = _normalize_aawm_route_log_reasoning_effort(effort)
        group = self._groups.get(group_key)
        if group is None and len(self._groups) >= self._max_groups:
            emitted_lines.extend(
                self.flush(
                    force=True,
                    now=now,
                    early=True,
                    _companion_collector=_companion_collector,
                )
            )
            group = None
        if group is None:
            group = _AawmRouteRollupGroup(
                group_header_label=cleaned_group_header,
                incoming_endpoint=cleaned_incoming_endpoint,
            )
            self._groups[group_key] = group

        if request_only:
            assert normalized_request_status is not None
            group.event_sequence += 1
            group.record_request_terminal_status(
                status=normalized_request_status,
                sequence=group.event_sequence,
                message=None,
                request_identity=(
                    origin_identity.litellm_call_id
                    if origin_identity is not None
                    else None
                ),
            )
            register_provenance_snapshot(group)
            emitted_lines.extend(
                self.flush_due(
                    now=now,
                    _companion_collector=_companion_collector,
                )
            )
            return emitted_lines

        account_identity = (
            origin_identity.account_identity
            if origin_identity is not None
            else None
        )
        account_display = (
            origin_identity.account_display
            if origin_identity is not None
            else None
        )
        if (
            account_identity is not None
            and account_display is not None
            and group.account_display_by_identity.get(account_identity)
            != account_display
        ):
            group.account_display_by_identity[account_identity] = account_display
        subline_key = _RollupSublineKey(
            cleaned_model_label,
            cleaned_effort,
            cleaned_outgoing_target,
            account_identity,
            daybreak_enabled,
        )
        subline = group.sublines.get(subline_key)
        subline_already_existed = subline is not None
        barren_zero_turn = (
            turns <= 0
            and normalized_status is None
            and not cleaned_message
        )
        if barren_zero_turn and subline is None:
            if (
                normalized_request_status
                in _AAWM_ROUTE_ROLLUP_REQUEST_TERMINAL_STATUS_VALUES
            ):
                group.event_sequence += 1
                group.record_request_terminal_status(
                    status=normalized_request_status,
                    sequence=group.event_sequence,
                    message=None,
                    request_identity=(
                        origin_identity.litellm_call_id
                        if origin_identity is not None
                        else None
                    ),
                )
                register_provenance_snapshot(group)
            elif (
                not group.sublines
                and group.effective_request_terminal_state() is None
            ):
                self._groups.pop(group_key, None)
            emitted_lines.extend(
                self.flush_due(
                    now=now,
                    _companion_collector=_companion_collector,
                )
            )
            return emitted_lines
        if (
            subline is not None
            and subline.turns > 0
            and turns <= 0
            and normalized_status is not None
            and normalized_status
            not in _AAWM_ROUTE_ROLLUP_REQUEST_TERMINAL_STATUS_VALUES
        ):
            # Keep completed Turns unstained. Later Ineligible/Cooling Down
            # inventory must not overwrite a successful sibling on the same
            # model/effort/target key (live Nous contract_incompatible).
            subline_key = subline_key._replace(status=normalized_status)
            subline = group.sublines.get(subline_key)
            subline_already_existed = subline is not None
        elif (
            subline is not None
            and subline.turns <= 0
            and turns > 0
            and subline.status is not None
            and subline.status != "Incomplete"
            and subline.status
            not in _AAWM_ROUTE_ROLLUP_REQUEST_TERMINAL_STATUS_VALUES
        ):
            # Live 00:43:38 order: Ineligible first, then completed Turns on
            # the same key. Move the tagged zero-turn aside so success does
            # not emit Turns: N [Ineligible]. Incomplete still recovers.
            tagged_key = subline_key._replace(status=subline.status)
            if tagged_key not in group.sublines:
                group.sublines[tagged_key] = subline
                try:
                    order_index = group.subline_order.index(subline_key)
                except ValueError:
                    group.subline_order.append(tagged_key)
                else:
                    group.subline_order[order_index] = tagged_key
            group.sublines.pop(subline_key, None)
            subline = None
            subline_already_existed = False
        if subline is None:
            if len(group.subline_order) >= self._max_sublines:
                emitted_lines.extend(
                    self._flush_group(
                        group,
                        now=now,
                        early=True,
                        remove=True,
                        _companion_collector=_companion_collector,
                    )
                )
                group = _AawmRouteRollupGroup(
                    group_header_label=cleaned_group_header,
                    incoming_endpoint=cleaned_incoming_endpoint,
                )
                self._groups[group_key] = group
                subline = None

        if subline is None:
            subline = _AawmRouteRollupSubline()
            group.sublines[subline_key] = subline
            group.subline_order.append(subline_key)

        retry_count_before = subline.retry_logical_count
        self._record_subline_activity(
            group=group,
            subline=subline,
            subline_already_existed=subline_already_existed,
            turns=turns,
            normalized_status=normalized_status,
            message=cleaned_message,
            origin_identity=origin_identity,
        )
        subline.add_retry_facts(retry_facts)

        if normalized_request_status in _AAWM_ROUTE_ROLLUP_REQUEST_TERMINAL_STATUS_VALUES:
            group.event_sequence += 1
            group.record_request_terminal_status(
                status=normalized_request_status,
                sequence=group.event_sequence,
                message=None,
                request_identity=(
                    origin_identity.litellm_call_id
                    if origin_identity is not None
                    else None
                ),
            )

        if (
            turns > 0
            or normalized_status is not None
            or cleaned_message is not None
            or normalized_request_status
            in _AAWM_ROUTE_ROLLUP_REQUEST_TERMINAL_STATUS_VALUES
            or subline.retry_logical_count > retry_count_before
        ):
            register_provenance_snapshot(group)

        emitted_lines.extend(
            self.flush_due(
                now=now,
                _companion_collector=_companion_collector,
            )
        )
        return emitted_lines

    @staticmethod
    def _record_subline_activity(
        *,
        group: _AawmRouteRollupGroup,
        subline: _AawmRouteRollupSubline,
        subline_already_existed: bool,
        turns: int,
        normalized_status: Optional[str],
        message: Optional[str],
        origin_identity: Optional[_AawmRouteRollupOriginIdentity],
    ) -> None:
        if turns > 0:
            subline.turns += turns
            if origin_identity is not None:
                subline.register_origin_identity(origin_identity)
            if (
                subline_already_existed
                and normalized_status is None
                and subline.status == "Incomplete"
            ):
                group.event_sequence += 1
                subline.status = "Recovered"
                subline.status_sequence = group.event_sequence
        if normalized_status is None:
            if message is not None:
                subline.message = message
            return

        group.event_sequence += 1
        if normalized_status in _AAWM_ROUTE_ROLLUP_REQUEST_TERMINAL_STATUS_VALUES:
            group.record_request_terminal_status(
                status=normalized_status,
                sequence=group.event_sequence,
                message=message,
                request_identity=(
                    origin_identity.litellm_call_id
                    if origin_identity is not None
                    else None
                ),
            )
            subline.record_terminal_status(
                status=normalized_status,
                sequence=group.event_sequence,
                message=message,
                origin_identity=origin_identity,
            )
            return

        subline.status = normalized_status
        subline.status_sequence = group.event_sequence
        if message is not None:
            subline.message = message

    def _matching_origin_group_sublines(
        self,
        predicate: Callable[[_AawmRouteRollupOriginIdentity], bool],
    ) -> list[tuple[_AawmRouteRollupGroup, _AawmRouteRollupSubline]]:
        matches: dict[
            int, tuple[_AawmRouteRollupGroup, _AawmRouteRollupSubline]
        ] = {}
        for group in self._groups.values():
            for subline in group.sublines.values():
                if any(predicate(identity) for identity in subline.origin_identities):
                    matches[id(subline)] = (group, subline)
        return list(matches.values())

    def _record_correlated_review(
        self,
        *,
        decision: AawmReviewDecision,
        correlation: _AawmRouteRollupReviewCorrelation,
    ) -> Optional[_AawmRouteRollupGroup]:
        if correlation.canonical_session_identity is None or (
            correlation.parent_actor_id is None
            and correlation.parent_thread_id is None
        ):
            return None

        def matches_parent(
            identity: _AawmRouteRollupOriginIdentity,
        ) -> bool:
            if (
                identity.canonical_session_identity
                != correlation.canonical_session_identity
            ):
                return False
            if (
                correlation.parent_actor_id is not None
                and identity.actor_id != correlation.parent_actor_id
            ):
                return False
            if (
                correlation.parent_thread_id is not None
                and identity.thread_id != correlation.parent_thread_id
            ):
                return False
            if (
                correlation.originating_litellm_call_id is not None
                and identity.litellm_call_id
                != correlation.originating_litellm_call_id
            ):
                return False
            return True

        matches = self._matching_origin_group_sublines(matches_parent)

        if len(matches) != 1:
            return None
        group, subline = matches[0]
        subline.record_review(decision)
        return group

    def flush_due(
        self,
        *,
        now: Optional[datetime] = None,
        monotonic_now: Optional[float] = None,
        _companion_collector: Optional[
            list[tuple[list[str], dict[str, Any]]]
        ] = None,
    ) -> list[str]:
        if not self.enabled() or not self._groups:
            return []
        current_monotonic = (
            time.monotonic() if monotonic_now is None else monotonic_now
        )
        if current_monotonic - self._last_flush_monotonic < self._interval_seconds:
            return []
        return self.flush(
            force=True,
            now=now,
            _companion_collector=_companion_collector,
        )

    def flush(
        self,
        *,
        force: bool = False,
        now: Optional[datetime] = None,
        early: bool = False,
        _companion_collector: Optional[
            list[tuple[list[str], dict[str, Any]]]
        ] = None,
    ) -> list[str]:
        if not self._groups:
            return []
        if not force and not self.enabled():
            return []

        emitted_lines: list[str] = []
        for group_key, group in list(self._groups.items()):
            emitted_lines.extend(
                self._flush_group(
                    group,
                    now=now,
                    early=early,
                    remove=True,
                    _companion_collector=_companion_collector,
                )
            )
            self._groups.pop(group_key, None)
        self._last_flush_monotonic = time.monotonic()
        return emitted_lines

    def _flush_group(
        self,
        group: _AawmRouteRollupGroup,
        *,
        now: Optional[datetime] = None,
        early: bool = False,
        remove: bool,
        _companion_collector: Optional[
            list[tuple[list[str], dict[str, Any]]]
        ] = None,
    ) -> list[str]:
        request_terminal_state = group.effective_request_terminal_state()
        sublines = group.ordered_sublines()
        if not sublines and request_terminal_state is None:
            return []
        lines = _format_aawm_route_rollup_lines(
            group_header_label=group.group_header_label,
            incoming_endpoint=group.incoming_endpoint,
            sublines=sublines,
            request_outcome=(
                request_terminal_state.status
                if request_terminal_state is not None
                else None
            ),
            now=now,
            early=early,
        )
        if lines and _companion_collector is not None:
            snapshot = group.provenance_snapshot
            if snapshot is not None:
                companion_snapshot = dict(snapshot)
                companion_snapshot["matching_origin_count"] = len(
                    group.provenance_contributing_origin_ids
                    - group.provenance_nonmatching_contributing_origin_ids
                )
                companion_snapshot["nonmatching_origin_count"] = (
                    len(group.provenance_nonmatching_contributing_origin_ids)
                )
                companion_snapshot["origin_tracking_complete"] = (
                    group.provenance_untracked_origin_events_count == 0
                )
                companion_snapshot["unknown_origin_event_count"] = (
                    group.provenance_unknown_origin_event_count
                )
                companion_snapshot["untracked_origin_events_count"] = (
                    group.provenance_untracked_origin_events_count
                )
                common_outgoing_target = (
                    sublines[0][4]
                    if sublines
                    and all(
                        subline[4] == sublines[0][4]
                        for subline in sublines
                    )
                    else None
                )
                common_model_label = (
                    sublines[0][0]
                    if sublines
                    and all(
                        subline[0] == sublines[0][0]
                        for subline in sublines
                    )
                    else None
                )
                common_effort = (
                    sublines[0][1]
                    if sublines
                    and all(
                        subline[1] == sublines[0][1]
                        for subline in sublines
                    )
                    else None
                )
                companion_snapshot["rollup_emission"] = {
                    "group_header_label": _clean_aawm_route_rollup_observation_label(
                        group.group_header_label,
                        max_chars=_AAWM_ROUTE_OBSERVATION_MAX_GROUP_HEADER_CHARS,
                    ),
                    "incoming_endpoint": _clean_aawm_route_rollup_observation_label(
                        group.incoming_endpoint,
                        max_chars=_AAWM_ROUTE_OBSERVATION_MAX_ENDPOINT_CHARS,
                    ),
                    "outgoing_target": _clean_aawm_route_rollup_observation_target(
                        common_outgoing_target
                    ),
                    "model_label": _clean_aawm_route_rollup_observation_label(
                        common_model_label,
                        max_chars=_AAWM_ROUTE_OBSERVATION_MAX_MODEL_CHARS,
                    ),
                    "effort": _clean_aawm_route_rollup_observation_label(
                        common_effort,
                        max_chars=_AAWM_ROUTE_ROLLUP_REASONING_EFFORT_MAX_CHARS,
                    ),
                    "turn_count": sum(subline[2] for subline in sublines),
                    "request_outcome": (
                        request_terminal_state.status
                        if request_terminal_state is not None
                        else None
                    ),
                    "request_only": not sublines
                    and request_terminal_state is not None,
                    "sublines": [
                        {
                            "model_label": _clean_aawm_route_rollup_observation_label(
                                subline[0],
                                max_chars=_AAWM_ROUTE_OBSERVATION_MAX_MODEL_CHARS,
                            ),
                            "effort": _clean_aawm_route_rollup_observation_label(
                                subline[1],
                                max_chars=_AAWM_ROUTE_ROLLUP_REASONING_EFFORT_MAX_CHARS,
                            ),
                            "turn_count": subline[2],
                            "status": subline[3],
                            "outgoing_target": _clean_aawm_route_rollup_observation_target(
                                subline[4]
                            ),
                            "approved_reviews": subline[6],
                            "denied_reviews": subline[8],
                            "retry_count": subline[11],
                        }
                        for subline in sublines
                    ],
                }
                _companion_collector.append((lines, companion_snapshot))
        if remove:
            group_key = (
                group.group_header_label,
                group.incoming_endpoint,
            )
            self._groups.pop(group_key, None)
        return lines


def _get_or_replace_aawm_route_rollup_accumulator_locked() -> "AawmRouteRollupAccumulator":
    """Return the configured singleton.

    Caller must hold ``_aawm_route_rollup_lock``. Replaces the singleton when it
    is missing or when the configured interval no longer matches so callers that
    mutate rollup state never operate on an orphaned instance.
    """
    global _aawm_route_rollup_accumulator
    interval_seconds = get_aawm_route_rollup_interval_seconds()
    if (
        _aawm_route_rollup_accumulator is None
        or _aawm_route_rollup_accumulator.interval_seconds() != interval_seconds
    ):
        _aawm_route_rollup_accumulator = AawmRouteRollupAccumulator()
    return _aawm_route_rollup_accumulator


def get_aawm_route_rollup_accumulator() -> AawmRouteRollupAccumulator:
    with _aawm_route_rollup_lock:
        accumulator = _get_or_replace_aawm_route_rollup_accumulator_locked()
    # Flush-worker lifecycle uses a separate lock and may join a worker that
    # itself takes `_aawm_route_rollup_lock`; never call it while holding that lock.
    _ensure_aawm_route_rollup_flush_worker()
    return accumulator


def clear_aawm_route_rollups() -> None:
    with _aawm_route_rollup_lock:
        _get_or_replace_aawm_route_rollup_accumulator_locked().clear()


def _set_aawm_route_rollup_monotonic_now_for_tests(
    monotonic_now: Optional[Callable[[], float]],
) -> None:
    global _aawm_route_rollup_monotonic_now
    _aawm_route_rollup_monotonic_now = (
        time.monotonic if monotonic_now is None else monotonic_now
    )


def _tick_aawm_route_rollup_interval_flush() -> None:
    if not aawm_route_rollups_enabled():
        return
    companions: list[tuple[list[str], dict[str, Any]]] = []
    with _aawm_route_rollup_lock:
        # Obtain/replace under the same critical section as flush_due so a
        # concurrent interval change cannot leave this tick mutating an orphan.
        accumulator = _get_or_replace_aawm_route_rollup_accumulator_locked()
        if not accumulator.enabled():
            return
        lines = accumulator.flush_due(
            monotonic_now=_aawm_route_rollup_monotonic_now(),
            _companion_collector=companions,
        )
    _emit_aawm_route_rollup_lines(lines)
    _emit_aawm_route_rollup_companions(companions)


def _aawm_route_rollup_flush_worker_main() -> None:
    while not _aawm_route_rollup_flush_stop.is_set():
        interval_seconds = get_aawm_route_rollup_interval_seconds()
        if interval_seconds <= 0:
            if _aawm_route_rollup_flush_stop.wait(timeout=_aawm_route_rollup_flush_poll_seconds):
                break
            continue
        _tick_aawm_route_rollup_interval_flush()
        if _aawm_route_rollup_flush_stop.wait(
            timeout=min(float(interval_seconds), _aawm_route_rollup_flush_poll_seconds)
        ):
            break


def _stop_aawm_route_rollup_flush_worker() -> None:
    global _aawm_route_rollup_flush_thread
    _aawm_route_rollup_flush_stop.set()
    with _aawm_route_rollup_flush_thread_lock:
        worker = _aawm_route_rollup_flush_thread
        _aawm_route_rollup_flush_thread = None
    if worker is not None and worker.is_alive() and worker is not threading.current_thread():
        worker.join(timeout=1.0)
    _aawm_route_rollup_flush_stop.clear()


def _ensure_aawm_route_rollup_flush_worker() -> None:
    global _aawm_route_rollup_flush_thread
    interval_seconds = get_aawm_route_rollup_interval_seconds()
    if interval_seconds <= 0:
        _stop_aawm_route_rollup_flush_worker()
        return
    with _aawm_route_rollup_flush_thread_lock:
        worker = _aawm_route_rollup_flush_thread
        if worker is not None and worker.is_alive():
            return
        _aawm_route_rollup_flush_stop.clear()
        _aawm_route_rollup_flush_thread = threading.Thread(
            target=_aawm_route_rollup_flush_worker_main,
            name="aawm-route-rollup-flush",
            daemon=True,
        )
        _aawm_route_rollup_flush_thread.start()


def flush_aawm_route_rollups(
    *,
    force: bool = True,
    now: Optional[datetime] = None,
    early: bool = False,
    _companion_collector: Optional[
        list[tuple[list[str], dict[str, Any]]]
    ] = None,
) -> list[str]:
    with _aawm_route_rollup_lock:
        accumulator = _get_or_replace_aawm_route_rollup_accumulator_locked()
        lines = accumulator.flush(
            force=force,
            now=now,
            early=early,
            _companion_collector=_companion_collector,
        )
    # Ensure the background flush worker tracks the current interval without
    # holding the rollup lock (worker stop may re-enter that lock).
    _ensure_aawm_route_rollup_flush_worker()
    return lines


def _rollup_line_turn_count(line: str) -> int:
    marker = "Turns: "
    index = line.find(marker)
    if index < 0:
        return 0
    start = index + len(marker)
    end = start
    while end < len(line) and line[end].isdigit():
        end += 1
    if end == start:
        return 0
    return int(line[start:end])


def _colorize_retry_word(line: str) -> str:
    marker = "[Retry ("
    index = line.find(marker)
    if index < 0:
        return line
    color = (
        _AAWM_ROUTE_ROLLUP_RED
        if _rollup_line_turn_count(line) <= 0
        or " [Failed]" in line
        or " [Exhausted]" in line
        else _AAWM_ROUTE_ROLLUP_GREEN
    )
    word_at = index + 1
    return (
        f"{line[:word_at]}{color}Retry{_AAWM_ROUTE_ROLLUP_RESET}"
        f"{line[word_at + len('Retry'):]}"
    )


def _colorize_aawm_route_rollup_line(line: str) -> str:
    if json_logs or not line.startswith(" - "):
        return line
    if "[Retry (" in line:
        return _colorize_retry_word(line)
    if " [Cooling Down]" in line:
        return f"{_AAWM_ROUTE_ROLLUP_BLUE}{line}{_AAWM_ROUTE_ROLLUP_RESET}"
    if " [Failed]" in line or " [Exhausted]" in line or " [Ineligible]" in line:
        return f"{_AAWM_ROUTE_ROLLUP_RED}{line}{_AAWM_ROUTE_ROLLUP_RESET}"
    return line


def _colorize_aawm_route_rollup_lines(lines: list[str]) -> list[str]:
    if json_logs:
        return lines

    rendered: list[str] = []
    denied_section = False
    for line in lines:
        if line.startswith("   - Denied:"):
            denied_section = True
        elif line.startswith((" - ", "   - Approved:")):
            denied_section = False

        if denied_section and line.startswith(("   - Denied:", "     - ")):
            rendered.append(
                f"{_AAWM_ROUTE_ROLLUP_YELLOW}{line}{_AAWM_ROUTE_ROLLUP_RESET}"
            )
        else:
            rendered.append(_colorize_aawm_route_rollup_line(line))
    return rendered


def _emit_aawm_route_rollup_lines(lines: list[str]) -> None:
    if not lines:
        return
    rendered_lines = _colorize_aawm_route_rollup_lines(lines)
    logging.getLogger(_AAWM_ROUTE_ACCESS_LOGGER_NAME).info(
        "%s", "\n".join(rendered_lines)
    )


def _emit_aawm_route_rollup_companions(
    companions: list[tuple[list[str], dict[str, Any]]],
) -> None:
    for emitted_lines, snapshot in companions:
        if not emitted_lines:
            continue
        _record_aawm_route_rollup_provenance_observation(snapshot=snapshot)


def emit_flush_aawm_route_rollups(
    *,
    force: bool = True,
    now: Optional[datetime] = None,
    early: bool = False,
) -> None:
    companions: list[tuple[list[str], dict[str, Any]]] = []
    lines = flush_aawm_route_rollups(
        force=force,
        now=now,
        early=early,
        _companion_collector=companions,
    )
    _emit_aawm_route_rollup_lines(lines)
    _emit_aawm_route_rollup_companions(companions)


def _get_aawm_route_rollup_metadata(kwargs: Optional[dict]) -> Optional[dict[str, Any]]:
    if not isinstance(kwargs, dict):
        return None
    litellm_params = kwargs.get("litellm_params")
    if isinstance(litellm_params, dict):
        metadata = litellm_params.get("metadata")
        if isinstance(metadata, dict):
            return metadata
    metadata = kwargs.get("metadata")
    if isinstance(metadata, dict):
        return metadata
    return None


def _set_aawm_route_rollup_metadata(
    kwargs: Optional[dict],
) -> Optional[dict[str, Any]]:
    if not isinstance(kwargs, dict):
        return None
    litellm_params = kwargs.get("litellm_params")
    if not isinstance(litellm_params, dict):
        litellm_params = {}
        kwargs["litellm_params"] = litellm_params
    metadata = litellm_params.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}
        litellm_params["metadata"] = metadata
    return metadata


def _resolve_aawm_route_rollup_reasoning_effort(
    *,
    metadata: dict[str, Any],
    provider_bound_body: Optional[dict[str, Any]],
) -> str:
    has_provider_body_effort, resolved_effort = (
        _extract_aawm_route_log_provider_bound_reasoning_effort(provider_bound_body)
    )
    if has_provider_body_effort:
        return _normalize_aawm_route_log_reasoning_effort(resolved_effort)

    metadata_effort = metadata.get(_AAWM_ROUTE_LOG_REASONING_EFFORT_METADATA_KEY)
    if metadata_effort is None:
        metadata_effort = metadata.get("reasoning_effort_config_value")
    return _normalize_aawm_route_log_reasoning_effort(metadata_effort)


def _openai_reasoning_log_fields(
    *,
    outgoing_target: str,
    model_label: str,
    effort: str,
    turn_metadata: dict[str, str],
    provider_bound_body: "dict[str, Any] | None",
) -> dict[str, Any]:
    """Describe the selected Codex preset separately from the effort sent upstream."""
    if os.getenv("AAWM_LITELLM_ENVIRONMENT", "").strip() != "litellm-alpha":
        return {}
    if outgoing_target not in (
        "chatgpt.com/backend-api/codex/responses",
        "api.openai.com/v1/responses",
    ):
        return {}

    # Stock Codex resolves Ultra to the model's multi-agent effort before egress.
    ultra = turn_metadata.get("reasoning_effort") == "ultra" or (
        effort == "ultra" and _extract_aawm_route_log_provider_bound_reasoning_effort(provider_bound_body)[0]
    )
    fields: dict[str, Any] = {
        "codex_reasoning_level": "pro" if ultra else _display_reasoning_level(model_label, effort),
    }
    if isinstance(provider_bound_body, dict):
        programs = provider_bound_body.get("access_programs")
        cyber = programs.get("cyber") if isinstance(programs, dict) else None
        fields["codex_daybreak_enabled"] = cyber in ("daybreak_blue", "daybreak_red")
    return fields


def _get_aawm_route_rollup_model_label(
    *,
    model_label: Optional[str],
) -> Optional[str]:
    if not model_label:
        return None
    return model_label


def _is_aawm_route_rollup_memory_workload(
    metadata: dict[str, Any],
) -> bool:
    return (
        metadata.get("workload_type") == "agent_memory"
        and metadata.get("workload_subtype") == "codex_memory_writer"
    )


def _prepare_aawm_route_rollup_memory_workload(
    *,
    kwargs: Optional[dict],
    metadata: dict[str, Any],
    repository: Optional[str],
    request_body: Optional[dict[str, Any]],
) -> None:
    if _is_aawm_route_rollup_memory_workload(metadata) or not repository:
        return

    from litellm.integrations.aawm_agent_identity import (
        _apply_codex_memory_workflow_repository,
    )

    _apply_codex_memory_workflow_repository(
        kwargs if isinstance(kwargs, dict) else {},
        metadata,
        repository,
        request_body=request_body,
    )


def _aawm_route_rollup_observation_enabled() -> bool:
    """Gate observation to the supported alpha runtime signal.

    Exact-request scope is intentionally separate: an absent, malformed, or
    empty ``aawm_route_rollup_provenance_observation`` mapping remains off.
    """
    if os.getenv("AAWM_LITELLM_ENVIRONMENT", "").strip() != "litellm-alpha":
        return False
    return True


def _get_aawm_route_rollup_observation_logger() -> logging.Logger:
    return logging.getLogger(_aawm_route_observation_logger_name)


def _clean_aawm_route_rollup_observation_label(
    value: Any,
    *,
    max_chars: int,
) -> Optional[str]:
    cleaned = _clean_aawm_route_log_field(value)
    if not cleaned:
        return None
    return cleaned[:max_chars]


def _digest_aawm_route_rollup_observation_identity(value: Any) -> Optional[str]:
    normalized_value = _normalize_aawm_route_rollup_identity(value)
    if not normalized_value:
        return None
    digest = hashlib.sha256(
        _AAWM_ROUTE_ROLLUP_OBSERVATION_CALL_ID_DIGEST_DOMAIN.encode("utf-8")
        + normalized_value.encode("utf-8")
    ).hexdigest()
    return f"sha256:{digest}"


def _get_aawm_route_rollup_observation_settings() -> dict[str, Any]:
    try:
        from litellm.proxy.proxy_server import general_settings
    except (ImportError, AttributeError):
        return {}
    if not isinstance(general_settings, dict):
        return {}
    value = general_settings.get(_AAWM_ROUTE_ROLLUP_OBSERVATION_SETTING_KEY)
    if not isinstance(value, dict):
        return {}
    return value


def _get_aawm_route_rollup_observation_scope() -> dict[str, str]:
    """Return exact trusted-scope filters required to observe.

    A present but invalid selector rejects the entire mapping, rather than
    retaining its valid selectors and broadening the requested request scope.
    """
    settings = _get_aawm_route_rollup_observation_settings()
    filters: dict[str, str] = {}
    for key in _AAWM_ROUTE_ROLLUP_OBSERVATION_SCOPE_KEYS:
        if key not in settings:
            continue
        value = _normalize_aawm_route_rollup_identity(settings.get(key))
        if value:
            filters[key] = value
        else:
            return {}
    return filters


def _hash_aawm_route_observation_code_object(function: Any) -> Optional[str]:
    """Hash one in-memory function and directly referenced loaded code.

    The digest starts with the function's own code metadata and bytecode, then
    walks only code-object constants. It does not read source or bytecode from
    disk, hashes in-memory modules, or attest loaded imports beyond referenced
    direct constants. Cached by code object so repeated observations do no
    per-event graph hashing or I/O.
    """
    code_object = getattr(function, "__code__", None)
    if not isinstance(code_object, types.CodeType):
        return None
    with _aawm_route_observation_lock:
        cached_digest = _aawm_route_observation_digest_cache.get(code_object)
    if cached_digest:
        return cached_digest

    digest = hashlib.sha256()
    visited: set[int] = set()

    def update_code(current: types.CodeType) -> None:
        if id(current) in visited:
            return
        visited.add(id(current))
        digest.update(
            _AAWM_ROUTE_ROLLUP_OBSERVATION_CODE_DIGEST_ALGORITHM.encode("ascii")
            + b"\x00"
            + str(current.co_argcount).encode("ascii")
            + b"\x00"
            + str(current.co_kwonlyargcount).encode("ascii")
            + b"\x00"
            + str(current.co_posonlyargcount).encode("ascii")
            + b"\x00"
            + str(current.co_flags).encode("ascii")
            + b"\x00"
            + str(current.co_names).encode("utf-8")
            + b"\x00"
            + str(current.co_varnames).encode("utf-8")
            + b"\x00"
            + str(current.co_freevars).encode("utf-8")
            + b"\x00"
            + str(current.co_cellvars).encode("utf-8")
            + b"\x00"
        )
        digest.update(current.co_code)
        digest.update(b"\x00aawm-code-object-constants\x00")
        for constant in current.co_consts:
            if isinstance(constant, types.CodeType):
                update_code(constant)
            else:
                digest.update(
                    repr(constant).encode("utf-8", errors="backslashreplace")
                )
                digest.update(b"\x00")

    update_code(code_object)
    result = (
        f"{_AAWM_ROUTE_ROLLUP_OBSERVATION_CODE_DIGEST_ALGORITHM}:"
        f"python={sys.version_info.major}.{sys.version_info.minor}."
        f"{sys.version_info.micro}:sha256={digest.hexdigest()}"
    )
    with _aawm_route_observation_lock:
        _aawm_route_observation_digest_cache[code_object] = result
    return result


def _get_aawm_route_rollup_observation_code_provenance() -> dict[str, Any]:
    def describe_function(function_name: str) -> dict[str, str]:
        function = getattr(sys.modules.get(__name__), function_name, None)
        digest = _hash_aawm_route_observation_code_object(function)
        return {"symbol": function_name, "digest": digest}

    function_names = (
        "_resolve_aawm_route_rollup_agent_name_with_provenance",
        "_get_aawm_route_rollup_agent_name",
        "record_aawm_route_rollup",
    )
    return {
        "algorithm": _AAWM_ROUTE_ROLLUP_OBSERVATION_CODE_DIGEST_ALGORITHM,
        "input": "loaded_code_objects_and_referenced_code_constants",
        "python": ".".join(map(str, sys.version_info[:3])),
        "functions": [describe_function(name) for name in function_names],
    }


def _load_aawm_route_observation_module(
    module_name: str,
) -> Optional[types.ModuleType]:
    try:
        return importlib.import_module(module_name)
    except Exception:
        return None


def _get_aawm_route_rollup_observation_module_provenance() -> dict[str, Any]:
    current_module = sys.modules.get(__name__)
    entries: list[dict[str, str]] = []
    module_names = (
        __name__,
        "litellm.proxy.pass_through_endpoints.aawm_alias_routing.rollup",
    )
    for module_name in module_names:
        module = (
            current_module
            if module_name == __name__
            else _load_aawm_route_observation_module(module_name)
        )
        digest = _hash_aawm_route_observation_code_object(
            getattr(module, "record_aawm_route_rollup", None)
        )
        if digest:
            entries.append(
                {
                    "symbol": f"{module_name}.record_aawm_route_rollup",
                    "digest": digest,
                }
            )
    return {
        "loaded_module_symbols": entries,
        "limits": "per-symbol loaded-code digest only; not a module-wide or import-graph attestation",
    }


def _aawm_route_rollup_observation_scope_matches(
    context: Optional[dict[str, Any]],
    *,
    origin_identity: Optional[_AawmRouteRollupOriginIdentity],
) -> bool:
    filters = _get_aawm_route_rollup_observation_scope()
    if not filters:
        return False
    context_trace_id = _normalize_aawm_route_rollup_identity(
        context.get("trace_id") if context else None
    )
    context_session_id = _normalize_aawm_route_rollup_identity(
        context.get("session_id") if context else None
    )
    context_call_id = _normalize_aawm_route_rollup_identity(
        context.get("litellm_call_id") if isinstance(context, dict) else None
    ) or _normalize_aawm_route_rollup_identity(
        origin_identity.litellm_call_id
        if origin_identity is not None
        else None
    )
    checks = {
        "litellm_call_id": context_call_id,
        "trace_id": context_trace_id,
    }
    if "session_id" in filters:
        checks["session_id"] = context_session_id
    return all(filters.get(key) == checks.get(key) for key in filters)


def _build_aawm_route_rollup_provenance_snapshot(
    *,
    group_header_label: str,
    incoming_endpoint: str,
    outgoing_target: str,
    model_label: str,
    effort: str,
    turns: int,
    request_status: Optional[str],
    request_only: bool,
    origin_identity: Optional[_AawmRouteRollupOriginIdentity],
    context: Optional[dict[str, Any]],
) -> dict[str, Any]:
    context_map = context if isinstance(context, dict) else {}
    cleaned_context: dict[str, Any] = {
        key: _normalize_aawm_route_rollup_identity(context_map.get(key))
        for key in _AAWM_ROUTE_ROLLUP_OBSERVATION_SCOPE_KEYS
        if key in context_map
    }
    normalized_call_id = cleaned_context.get(
        "litellm_call_id"
    ) or _normalize_aawm_route_rollup_identity(
        origin_identity.litellm_call_id if origin_identity is not None else None
    )
    source_value = _normalize_aawm_route_rollup_identity(
        context_map.get(_AAWM_ROUTE_ROLLUP_PROVENANCE_SOURCE_KEY)
    )
    turn_count = (
        turns
        if isinstance(turns, int) and not isinstance(turns, bool) and turns >= 0
        else 0
    )
    return {
        _AAWM_ROUTE_ROLLUP_PROVENANCE_SOURCE_KEY: source_value,
        "litellm_call_id": normalized_call_id,
        "origin_identity": origin_identity,
        "context": cleaned_context,
        "context_cached": isinstance(context, dict),
        "group_header_label": _clean_aawm_route_rollup_observation_label(
            group_header_label,
            max_chars=_AAWM_ROUTE_OBSERVATION_MAX_GROUP_HEADER_CHARS,
        ),
        "incoming_endpoint": _clean_aawm_route_rollup_observation_label(
            incoming_endpoint,
            max_chars=_AAWM_ROUTE_OBSERVATION_MAX_ENDPOINT_CHARS,
        ),
        "outgoing_target": _clean_aawm_route_rollup_observation_target(
            outgoing_target,
        ),
        "model_label": _clean_aawm_route_rollup_observation_label(
            model_label,
            max_chars=_AAWM_ROUTE_OBSERVATION_MAX_MODEL_CHARS,
        ),
        "effort": _clean_aawm_route_rollup_observation_label(
            effort,
            max_chars=_AAWM_ROUTE_ROLLUP_REASONING_EFFORT_MAX_CHARS,
        ),
        "turns": turn_count,
        "request_status": _normalize_aawm_route_rollup_status(request_status),
        "request_only": bool(request_only),
        "matching_origin_count": 0,
        "nonmatching_origin_count": 0,
        "origin_tracking_complete": False,
        "unknown_origin_event_count": 0,
        "untracked_origin_events_count": 0,
        "sample_scope": "held_first",
    }


def _get_aawm_route_rollup_observation_group(
    accumulator: AawmRouteRollupAccumulator,
    *,
    group_header_label: str,
    incoming_endpoint: str,
) -> Optional[_AawmRouteRollupGroup]:
    cleaned_group_header = _clean_aawm_route_log_field(group_header_label)
    cleaned_incoming_endpoint = _clean_aawm_route_log_field(incoming_endpoint)
    if not cleaned_group_header or not cleaned_incoming_endpoint:
        return None
    return accumulator._groups.get(
        (cleaned_group_header, cleaned_incoming_endpoint)
    )


def _clean_aawm_route_rollup_observation_target(value: Any) -> Optional[str]:
    cleaned = _clean_aawm_route_log_field(value)
    if not cleaned:
        return None
    return urlparse(cleaned)._replace(query=None, fragment=None).geturl()[
        :_AAWM_ROUTE_OBSERVATION_MAX_ENDPOINT_CHARS
    ]


def _record_aawm_route_rollup_provenance_observation(
    *,
    snapshot: dict[str, Any],
) -> None:
    try:
        if not _aawm_route_rollup_observation_enabled():
            return
        snapshot_context = snapshot.get("context")
        if not _aawm_route_rollup_observation_scope_matches(
            snapshot_context,
            origin_identity=snapshot.get("origin_identity"),
        ):
            return
        origin = snapshot.get("origin_identity")
        agent_name_source = _normalize_aawm_route_rollup_identity(
            snapshot.get(_AAWM_ROUTE_ROLLUP_PROVENANCE_SOURCE_KEY)
        )
        if agent_name_source not in _AAWM_ROUTE_ROLLUP_AGENT_NAME_PROVENANCE_VALUES:
            agent_name_source = "unknown"
        payload: dict[str, Any] = {
            "event": _AAWM_ROUTE_ROLLUP_OBSERVATION_EVENT,
            "schema": _AAWM_ROUTE_ROLLUP_OBSERVATION_SCHEMA,
            "agent_name_source": agent_name_source,
            "rollup_emission": snapshot.get("rollup_emission", {}),
            "context_cached": snapshot.get("context_cached", False),
            "matching_origin_count": snapshot.get("matching_origin_count", 0),
            "nonmatching_origin_count": snapshot.get(
                "nonmatching_origin_count",
                0,
            ),
            "origin_tracking_complete": bool(
                snapshot.get("origin_tracking_complete", False)
            ),
            "unknown_origin_event_count": max(
                0,
                snapshot.get("unknown_origin_event_count", 0)
                if isinstance(snapshot.get("unknown_origin_event_count"), int)
                else 0,
            ),
            "untracked_origin_events_count": max(
                0,
                snapshot.get("untracked_origin_events_count", 0)
                if isinstance(snapshot.get("untracked_origin_events_count"), int)
                else 0,
            ),
            "call_id_digest": _digest_aawm_route_rollup_observation_identity(
                (
                    snapshot_context.get("litellm_call_id")
                    if isinstance(snapshot_context, dict)
                    else None
                )
                or (
                    origin.litellm_call_id
                    if isinstance(origin, _AawmRouteRollupOriginIdentity)
                    else None
                )
            ),
            "code_provenance": _get_aawm_route_rollup_observation_code_provenance(),
            "loaded_module_provenance": (
                _get_aawm_route_rollup_observation_module_provenance()
            ),
        }
        payload["sample_scope"] = snapshot.get("sample_scope", "held_first")
        _get_aawm_route_rollup_observation_logger().info(
            "%s",
            json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                default=str,
            ),
        )
    except Exception:
        return


def _normalize_aawm_route_rollup_identity(value: Any) -> Optional[str]:
    cleaned = _clean_aawm_route_log_field(value)
    if not cleaned or len(cleaned) > _AAWM_ROUTE_LOG_MAX_IDENTITY_CHARS:
        return None
    if not any(char.isalnum() for char in cleaned):
        return None
    if not all(char.isalnum() or char in "._:-" for char in cleaned):
        return None
    return cleaned


def _iter_aawm_route_rollup_identity_sources(
    *,
    request: Request,
    request_body: Optional[dict[str, Any]],
    metadata: dict[str, Any],
) -> list[dict[str, Any]]:
    sources: list[dict[str, Any]] = []

    def append_source(candidate: Any, source_kind: Optional[str] = None) -> None:
        if not isinstance(candidate, dict):
            return
        tagged_candidate = dict(candidate)
        if source_kind is not None:
            tagged_candidate[_AAWM_ROUTE_ROLLUP_IDENTITY_SOURCE_KIND_KEY] = (
                source_kind
            )
        sources.append(tagged_candidate)
        for nested_key in ("client_metadata", "source"):
            nested = candidate.get(nested_key)
            if isinstance(nested, dict):
                nested_kind = (
                    "structured_nested"
                    if nested_key == "source"
                    else "client_metadata"
                )
                tagged_nested = dict(nested)
                tagged_nested[_AAWM_ROUTE_ROLLUP_IDENTITY_SOURCE_KIND_KEY] = (
                    nested_kind
                )
                sources.append(tagged_nested)

    append_source(metadata, source_kind="client_metadata")
    append_source(request_body, source_kind="client_metadata")
    if isinstance(request_body, dict):
        append_source(
            request_body.get("litellm_metadata"),
            source_kind="structured",
        )
        append_source(
            request_body.get("metadata"),
            source_kind="structured",
        )
        append_source(
            request_body.get("client_metadata"),
            source_kind="client_metadata",
        )

    request_state = getattr(request, "state", None)
    audit_context = (
        getattr(request_state, "aawm_alias_request_context", None)
        if request_state is not None
        else None
    )
    append_source(audit_context, source_kind="client_metadata")
    if isinstance(audit_context, dict):
        append_source(
            audit_context.get("agent_dispatch"),
            source_kind="agent_dispatch",
        )
    request_call_id = (
        getattr(request_state, "aawm_alias_request_litellm_call_id", None)
        if request_state is not None
        else None
    )
    if isinstance(request_call_id, str):
        sources.append(
            {
                "litellm_call_id": request_call_id,
                _AAWM_ROUTE_ROLLUP_IDENTITY_SOURCE_KIND_KEY: "client_metadata",
            }
        )
    return sources


def _get_aawm_route_rollup_litellm_call_id(
    *,
    identity_sources: list[dict[str, Any]],
    kwargs: Optional[dict],
) -> Optional[str]:
    direct_value = kwargs.get("litellm_call_id") if isinstance(kwargs, dict) else None
    return _normalize_aawm_route_rollup_identity(
        direct_value
    ) or _first_aawm_route_log_value(
        *identity_sources,
        keys=("litellm_call_id",),
        normalizer=_normalize_aawm_route_rollup_identity,
    )


def _get_aawm_route_rollup_canonical_session_identity(
    *,
    identity_sources: list[dict[str, Any]],
    headers: dict[str, Any],
) -> Optional[str]:
    return _first_aawm_route_log_value(
        *identity_sources,
        keys=("canonical_thread_id",),
        normalizer=_normalize_aawm_route_rollup_identity,
    ) or _first_aawm_route_log_value(
        *identity_sources,
        keys=("canonical_session_identity",),
        normalizer=_normalize_aawm_route_rollup_identity,
    ) or _first_aawm_route_log_value(
        *identity_sources,
        keys=_AAWM_ROUTE_ROLLUP_SESSION_METADATA_KEYS,
        normalizer=_normalize_aawm_route_rollup_identity,
    ) or _get_case_insensitive_header_value(
        headers,
        _AAWM_ROUTE_ROLLUP_SESSION_HEADER_KEYS,
        normalizer=_normalize_aawm_route_rollup_identity,
    )


def _is_aawm_codex_auto_review_request(
    *,
    request_body: Optional[dict[str, Any]],
    metadata: dict[str, Any],
) -> bool:
    candidates: list[Any] = []
    if isinstance(request_body, dict):
        candidates.append(request_body.get("model"))
    for key in (
        "logical_model",
        "inbound_model_alias",
        "requested_model_alias",
        "model_alias_label",
        "codex_auto_agent_alias",
    ):
        candidates.append(metadata.get(key))
    return any(
        isinstance(candidate, str)
        and candidate.strip().casefold()
        in {"codex-auto-review", "chatgpt/codex-auto-review"}
        for candidate in candidates
    )


def build_aawm_route_rollup_context(
    *,
    request: Request,
    target: Union[str, httpx.URL],
    request_body: Optional[dict[str, Any]] = None,
    kwargs: Optional[dict] = None,
    provider_bound_body: Optional[dict[str, Any]] = None,
    route_type: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    metadata = _extract_aawm_route_log_metadata(request_body, kwargs)
    bound_account_context: dict[str, Optional[str]] = {}
    request_state = getattr(request, "state", None)
    bound_account = (
        getattr(request_state, "aawm_codex_oauth_selected_account", None)
        if request_state is not None
        else None
    )
    if isinstance(bound_account, dict):
        bound_provider = _normalize_aawm_route_rollup_identity(
            bound_account.get("provider")
        )
        bound_account_hash = _normalize_aawm_route_rollup_identity(
            bound_account.get("account_hash")
        )
        if bound_provider == "openai" and bound_account_hash:
            bound_account_context = {
                "codex_auto_agent_selected_provider": bound_provider,
                "codex_oauth_account_hash": bound_account_hash,
                "codex_oauth_account_display": _clean_aawm_route_log_field(
                    bound_account.get("account_display")
                ),
            }
    headers = dict(getattr(request, "headers", {}) or {})
    codex_turn_metadata = _get_aawm_route_log_codex_turn_metadata(
        headers=headers,
        request_body=request_body,
        preserve_agent_name=True,
    )
    identity_sources = [
        *(
            [
                {
                    **codex_turn_metadata,
                    _AAWM_ROUTE_ROLLUP_IDENTITY_SOURCE_KIND_KEY: "codex_turn",
                }
            ]
            if codex_turn_metadata is not None
            else []
        ),
        *_iter_aawm_route_rollup_identity_sources(
            request=request,
            request_body=request_body,
            metadata=metadata,
        ),
    ]
    client_product_label = _get_aawm_route_log_client_product_label(metadata, headers)
    repository = _get_aawm_route_log_codex_turn_repository(
        codex_turn_metadata
    ) or _first_aawm_route_log_value(
        metadata,
        keys=_AAWM_ROUTE_LOG_REPOSITORY_METADATA_KEYS,
        normalizer=_normalize_aawm_route_log_repository_label,
    ) or _get_case_insensitive_header_value(
        headers,
        _AAWM_ROUTE_LOG_REPOSITORY_HEADER_KEYS,
        normalizer=_normalize_aawm_route_log_repository_label,
    ) or _get_aawm_route_log_trace_user_repository(
        metadata,
        headers,
    ) or _get_case_insensitive_header_value(
        headers,
        _AAWM_ROUTE_LOG_REPOSITORY_TENANT_HEADER_KEYS,
        normalizer=_normalize_aawm_route_log_tenant_repository_label,
    )
    if client_product_label and client_product_label.split("/", 1)[0] == "Ohmypi":
        repository = _extract_passthrough_repository(request, request_body) or repository
    _prepare_aawm_route_rollup_memory_workload(
        kwargs=kwargs,
        metadata=metadata,
        repository=repository,
        request_body=request_body,
    )
    if request is not None:
        host_attribution = _select_aawm_route_host_attribution_for_request(
            request=request,
            metadata=metadata,
        )
        if host_attribution is None:
            host_attribution = resolve_aawm_route_host_attribution(request)
    else:
        host_attribution = resolve_aawm_route_host_attribution(
            request,
            client_ip=_clean_aawm_route_client_ip(metadata.get("client_ip"))
            or _clean_aawm_route_client_ip(metadata.get("requester_ip_address")),
            client_ip_source=_clean_aawm_route_log_field(
                metadata.get("client_ip_source")
            ),
        )
    agent_name, agent_name_source = (
        _resolve_aawm_route_rollup_agent_name_with_provenance(
            *identity_sources,
            headers=headers,
            metadata=metadata,
            request_body=request_body,
        )
    )
    group_header_label = build_aawm_route_rollup_group_header_label(
        repository=repository,
        client_product_label=client_product_label,
        host_name=host_attribution.get("host_name"),
        agent_name=agent_name,
    )
    model_label = _get_aawm_route_rollup_model_label(
        model_label=_get_aawm_route_log_model_label(
            request_body,
            metadata,
            alias_override=(
                _AAWM_ROUTE_ROLLUP_MEMORY_WORKLOAD_ALIAS
                if _is_aawm_route_rollup_memory_workload(metadata)
                else None
            ),
        ),
    )
    incoming_endpoint = _safe_aawm_route_endpoint_label(request)
    outgoing_target = _safe_aawm_route_target_label(target)
    log_type = _normalize_aawm_route_log_type(route_type, incoming_endpoint)
    if not group_header_label or not model_label:
        return None
    trace_id = _first_aawm_route_log_value(
        *identity_sources,
        keys=("trace_id", "langfuse_trace_id", "aawm_trace_id"),
        normalizer=_normalize_aawm_route_rollup_identity,
    )
    session_id = _first_aawm_route_log_value(
        *identity_sources,
        keys=_AAWM_ROUTE_ROLLUP_SESSION_METADATA_KEYS,
        normalizer=_normalize_aawm_route_rollup_identity,
    ) or _get_case_insensitive_header_value(
        headers,
        _AAWM_ROUTE_ROLLUP_SESSION_HEADER_KEYS,
        normalizer=_normalize_aawm_route_rollup_identity,
    )
    origin_actor_id = _first_aawm_route_log_value(
        *identity_sources,
        keys=_AAWM_ROUTE_LOG_AGENT_ID_METADATA_KEYS,
        normalizer=_normalize_aawm_route_rollup_identity,
    ) or _get_case_insensitive_header_value(
        headers,
        _AAWM_ROUTE_LOG_AGENT_ID_HEADER_KEYS,
        normalizer=_normalize_aawm_route_rollup_identity,
    )
    origin_thread_id = _first_aawm_route_log_value(
        *identity_sources,
        keys=("canonical_thread_id",),
        normalizer=_normalize_aawm_route_rollup_identity,
    ) or _first_aawm_route_log_value(
        *identity_sources,
        keys=_AAWM_ROUTE_ROLLUP_THREAD_ID_METADATA_KEYS,
        normalizer=_normalize_aawm_route_rollup_identity,
    ) or _get_case_insensitive_header_value(
        headers,
        _AAWM_ROUTE_ROLLUP_THREAD_ID_HEADER_KEYS,
        normalizer=_normalize_aawm_route_rollup_identity,
    )
    effort = _resolve_aawm_route_rollup_reasoning_effort(
        metadata=metadata,
        provider_bound_body=provider_bound_body,
    )
    return {
        "group_header_label": group_header_label,
        "aawm_agent_name_source": agent_name_source,
        "trace_id": trace_id,
        "session_id": session_id,
        "incoming_endpoint": incoming_endpoint,
        "outgoing_target": outgoing_target,
        "model_label": model_label,
        "reasoning_effort": effort,
        **_openai_reasoning_log_fields(
            outgoing_target=outgoing_target,
            model_label=model_label,
            effort=effort,
            turn_metadata=codex_turn_metadata,
            provider_bound_body=provider_bound_body,
        ),
        "route_type": log_type,
        "client_ip": host_attribution.get("client_ip"),
        "client_ip_source": host_attribution.get("client_ip_source"),
        "host_name": host_attribution.get("host_name"),
        "host_name_source": host_attribution.get("host_name_source"),
        "litellm_call_id": _get_aawm_route_rollup_litellm_call_id(
            identity_sources=identity_sources,
            kwargs=kwargs,
        ),
        "canonical_session_identity": (
            _get_aawm_route_rollup_canonical_session_identity(
                identity_sources=identity_sources,
                headers=headers,
            )
        ),
        "origin_actor_id": origin_actor_id,
        "origin_thread_id": origin_thread_id,
        **bound_account_context,
        "is_codex_auto_review": _is_aawm_codex_auto_review_request(
            request_body=request_body,
            metadata=metadata,
        ),
        "review_originating_litellm_call_id": _first_aawm_route_log_value(
            *identity_sources,
            keys=_AAWM_ROUTE_ROLLUP_ORIGINATING_CALL_ID_METADATA_KEYS,
            normalizer=_normalize_aawm_route_rollup_identity,
        ),
        "review_parent_actor_id": _first_aawm_route_log_value(
            *identity_sources,
            keys=_AAWM_ROUTE_ROLLUP_PARENT_ACTOR_ID_METADATA_KEYS,
            normalizer=_normalize_aawm_route_rollup_identity,
        ),
        "review_parent_thread_id": _get_case_insensitive_header_value(
            headers,
            _AAWM_ROUTE_ROLLUP_PARENT_THREAD_ID_HEADER_KEYS,
            normalizer=_normalize_aawm_route_rollup_identity,
        )
        or _first_aawm_route_log_value(
            *identity_sources,
            keys=_AAWM_ROUTE_ROLLUP_PARENT_THREAD_ID_METADATA_KEYS,
            normalizer=_normalize_aawm_route_rollup_identity,
        ),
    }


def attach_aawm_route_rollup_context(
    *,
    request: Request,
    target: Union[str, httpx.URL],
    request_body: Optional[dict[str, Any]] = None,
    kwargs: Optional[dict] = None,
    provider_bound_body: Optional[dict[str, Any]] = None,
    route_type: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    context = build_aawm_route_rollup_context(
        request=request,
        target=target,
        request_body=request_body,
        kwargs=kwargs,
        provider_bound_body=provider_bound_body,
        route_type=route_type,
    )
    if context is None:
        return None
    metadata = _set_aawm_route_rollup_metadata(kwargs)
    if metadata is not None:
        metadata[_AAWM_ROUTE_ROLLUP_CONTEXT_METADATA_KEY] = context
        for key in ("codex_reasoning_level", "codex_daybreak_enabled"):
            if key in context:
                metadata[key] = context[key]
        request_state = getattr(request, "state", None)
        if request_state is not None:
            setattr(request_state, "_aawm_route_rollup_context", context)
        for key in ("client_ip", "client_ip_source", "host_name", "host_name_source"):
            value = context.get(key)
            if value:
                metadata[key] = value
    return context


def record_aawm_route_rollup(
    *,
    group_header_label: str,
    incoming_endpoint: str,
    outgoing_target: str,
    model_label: str,
    effort: str = "none",
    turns: int = 1,
    status: Optional[str] = None,
    message: Optional[str] = None,
    request_status: Optional[str] = None,
    request_only: bool = False,
    origin_identity: Optional[_AawmRouteRollupOriginIdentity] = None,
    review_decision: Optional[AawmReviewDecision] = None,
    review_correlation: Optional[_AawmRouteRollupReviewCorrelation] = None,
    retry_facts: Optional[dict[str, Any]] = None,
    now: Optional[datetime] = None,
    observation_context: Optional[dict[str, Any]] = None,
) -> None:
    companions: list[tuple[list[str], dict[str, Any]]] = []
    with _aawm_route_rollup_lock:
        # Get-or-replace and record under one continuous critical section so an
        # interval-driven singleton swap cannot orphan this mutation.
        accumulator = _get_or_replace_aawm_route_rollup_accumulator_locked()
        observation_scope_enabled = bool(
            _get_aawm_route_rollup_observation_scope()
        )
        context = observation_context or {}
        lines = accumulator.record(
            group_header_label=group_header_label,
            incoming_endpoint=incoming_endpoint,
            outgoing_target=outgoing_target,
            model_label=model_label,
            effort="pro" if context.get("codex_reasoning_level") == "pro" else effort,
            daybreak_enabled=context.get("codex_daybreak_enabled") is True,
            turns=turns,
            status=status,
            message=message,
            request_status=request_status,
            request_only=request_only,
            provenance_snapshot=(
                _build_aawm_route_rollup_provenance_snapshot(
                    group_header_label=group_header_label,
                    incoming_endpoint=incoming_endpoint,
                    outgoing_target=outgoing_target,
                    model_label=model_label,
                    effort=effort,
                    turns=turns,
                    request_status=request_status,
                    request_only=request_only,
                    origin_identity=origin_identity,
                    context=observation_context,
                )
                if observation_context is not None
                and observation_scope_enabled
                else None
            ),
            provenance_context_missing=(
                observation_context is None and observation_scope_enabled
            ),
            origin_identity=origin_identity,
            review_decision=review_decision,
            review_correlation=review_correlation,
            retry_facts=retry_facts,
            now=now,
            _companion_collector=companions,
        )
    _ensure_aawm_route_rollup_flush_worker()
    _emit_aawm_route_rollup_lines(lines)
    _emit_aawm_route_rollup_companions(companions)


def _attach_codex_review_decision_event(
    kwargs: dict[str, Any],
    context: dict[str, Any],
    *,
    decision: AawmReviewDecision,
    correlation: _AawmRouteRollupReviewCorrelation,
) -> None:
    """Attach one validated D1-616 ``codex_review_decisions`` event.

    Runs on the private callback kwargs that AawmAgentIdentity turns into a
    session-history record, before sync/async success callbacks observe them.
    Only completed, valid decisions are attached (the caller passes a
    successfully parsed D1-615 decision). Stable attempt identity is explicit
    (reviewer ``litellm_call_id``-scoped), never keyed on mutable
    outcome/rationale. Correlation fields come from the D1-615 rollup context;
    governed tool/action IDs are never populated here and stay NULL. The
    parser-owned list replaces any prior private value.
    """
    reviewer_litellm_call_id = _normalize_aawm_route_rollup_identity(
        context.get("litellm_call_id")
    )
    if reviewer_litellm_call_id is None:
        # No stable reviewer identity: the D1-616 builder would refuse the
        # event anyway; do not attach an identity-poor placeholder.
        return

    event: dict[str, Any] = {
        "outcome": decision.outcome,
        "reviewer_litellm_call_id": reviewer_litellm_call_id,
        # Explicit stable attempt identity scoped to this review call. Never
        # derived from outcome/rationale; the reviewer call ID is the only
        # immutable identity available at the success callback.
        "review_attempt_key": f"{reviewer_litellm_call_id}:codex-review:1",
        "review_attempt_number": 1,
        "metadata": {
            "source": "aawm_route_logging.record_aawm_route_rollup_turn",
            "capture_source": "codex_auto_review_success_callback",
        },
    }
    if decision.rationale is not None:
        event["rationale"] = decision.rationale
    if correlation.canonical_session_identity is not None:
        event["session_id"] = correlation.canonical_session_identity
    if correlation.originating_litellm_call_id is not None:
        event["parent_litellm_call_id"] = correlation.originating_litellm_call_id
    if correlation.parent_thread_id is not None:
        event["parent_thread_id"] = correlation.parent_thread_id
    if correlation.parent_actor_id is not None:
        event["parent_agent_id"] = correlation.parent_actor_id

    kwargs[_AAWM_PARSED_CODEX_REVIEW_DECISIONS_KWARGS_KEY] = [event]


def _build_aawm_route_rollup_origin_identity(
    context: dict[str, Any],
    *,
    metadata: Optional[dict[str, Any]] = None,
    include_account_attribution: bool = False,
) -> Optional[_AawmRouteRollupOriginIdentity]:
    if context.get("is_codex_auto_review") is True:
        return None

    def _identity_value(key: str) -> Optional[str]:
        return _normalize_aawm_route_rollup_identity(
            context.get(key)
        ) or _normalize_aawm_route_rollup_identity(
            metadata.get(key) if isinstance(metadata, dict) else None
        )

    account_provider: Optional[str] = None
    account_identity: Optional[str] = None
    account_display: Optional[str] = None
    if include_account_attribution:
        account_provider = _normalize_aawm_route_rollup_identity(
            context.get("codex_auto_agent_selected_provider")
        )
        account_identity = _normalize_aawm_route_rollup_identity(
            context.get("codex_oauth_account_hash")
        )
        if account_provider != "openai" or account_identity is None:
            account_provider = None
            account_identity = None
        else:
            account_display = _clean_aawm_route_log_field(
                context.get("codex_oauth_account_display")
            )

    candidate_identity = _AawmRouteRollupOriginIdentity(
        litellm_call_id=_identity_value("litellm_call_id"),
        canonical_session_identity=_identity_value("canonical_session_identity"),
        actor_id=_identity_value("origin_actor_id"),
        thread_id=_identity_value("origin_thread_id"),
        provider=account_provider,
        account_identity=account_identity,
        account_display=account_display,
    )
    if not any(
        (
            candidate_identity.litellm_call_id,
            candidate_identity.canonical_session_identity,
            candidate_identity.actor_id,
            candidate_identity.thread_id,
        )
    ):
        return None
    return candidate_identity


def _openai_retry_facts_from_metadata(
    metadata: Optional[dict[str, Any]],
) -> Optional[dict[str, Any]]:
    if not isinstance(metadata, dict):
        return None
    if metadata.get("aawm_openai_retry_rollup_applied") is True:
        return None
    count = metadata.get("aawm_openai_retry_logical_count")
    if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
        return None
    wait = metadata.get("aawm_openai_retry_elapsed_wait_seconds")
    if not isinstance(wait, (int, float)) or isinstance(wait, bool):
        wait = 0.0
    failed = metadata.get("aawm_openai_retry_failed_attempt_seconds")
    if not isinstance(failed, (int, float)) or isinstance(failed, bool):
        failed = 0.0
    reasons = metadata.get("aawm_openai_retry_reasons")
    if not isinstance(reasons, list):
        reasons = []
    return {
        "logical_retries": count,
        "elapsed_wait_seconds": float(wait),
        "failed_attempt_seconds": float(failed),
        "reasons": tuple(
            reason for reason in reasons if isinstance(reason, str) and reason.strip()
        ),
        "source": metadata,
    }


def record_aawm_route_rollup_turn(
    kwargs: Optional[dict],
    *,
    response_body: Any = None,
    turns: int = 1,
    now: Optional[datetime] = None,
) -> None:
    metadata = _get_aawm_route_rollup_metadata(kwargs)
    if not isinstance(metadata, dict):
        return
    context = metadata.get(_AAWM_ROUTE_ROLLUP_CONTEXT_METADATA_KEY)
    if not isinstance(context, dict):
        return
    if metadata.get("aawm_route_rollup_turn_recorded"):
        return
    metadata["aawm_route_rollup_turn_recorded"] = True
    if isinstance(kwargs, dict):
        kwargs.pop(_AAWM_PARSED_CODEX_REVIEW_DECISIONS_KWARGS_KEY, None)
    review_decision: Optional[AawmReviewDecision] = None
    review_correlation: Optional[_AawmRouteRollupReviewCorrelation] = None
    is_codex_auto_review = context.get("is_codex_auto_review") is True
    if is_codex_auto_review:
        parsed_review = parse_aawm_review_decision(response_body)
        if parsed_review.ok:
            review_decision = parsed_review.decision
            review_correlation = _AawmRouteRollupReviewCorrelation(
                originating_litellm_call_id=(
                    _normalize_aawm_route_rollup_identity(
                        context.get("review_originating_litellm_call_id")
                    )
                ),
                canonical_session_identity=(
                    _normalize_aawm_route_rollup_identity(
                        context.get("canonical_session_identity")
                    )
                ),
                parent_actor_id=_normalize_aawm_route_rollup_identity(
                    context.get("review_parent_actor_id")
                ),
                parent_thread_id=_normalize_aawm_route_rollup_identity(
                    context.get("review_parent_thread_id")
                ),
            )
            _attach_codex_review_decision_event(
                kwargs,
                context,
                decision=review_decision,
                correlation=review_correlation,
            )

    if not aawm_route_rollups_enabled():
        return

    record_aawm_route_rollup(
        group_header_label=str(context.get("group_header_label") or ""),
        incoming_endpoint=str(context.get("incoming_endpoint") or ""),
        outgoing_target=str(context.get("outgoing_target") or ""),
        model_label=str(context.get("model_label") or ""),
        effort=str(context.get("reasoning_effort") or "none"),
        turns=turns,
        origin_identity=_build_aawm_route_rollup_origin_identity(
            context,
            metadata=metadata,
            include_account_attribution=True,
        ),
        review_decision=review_decision,
        review_correlation=review_correlation,
        retry_facts=_openai_retry_facts_from_metadata(metadata),
        now=now,
        observation_context=context,
    )


def record_aawm_route_rollup_failure(
    kwargs: Optional[dict],
    *,
    message: Optional[str],
    status: str = "Failed",
    now: Optional[datetime] = None,
) -> bool:
    if not aawm_route_rollups_enabled():
        return False
    metadata = _get_aawm_route_rollup_metadata(kwargs)
    if not isinstance(metadata, dict):
        return False
    context = metadata.get(_AAWM_ROUTE_ROLLUP_CONTEXT_METADATA_KEY)
    if not isinstance(context, dict):
        return False
    record_aawm_route_rollup(
        group_header_label=str(context.get("group_header_label") or ""),
        incoming_endpoint=str(context.get("incoming_endpoint") or ""),
        outgoing_target=str(context.get("outgoing_target") or ""),
        model_label=str(context.get("model_label") or ""),
        effort=str(context.get("reasoning_effort") or "none"),
        turns=0,
        status=status,
        message=message,
        origin_identity=_build_aawm_route_rollup_origin_identity(
            context,
            metadata=metadata,
        ),
        retry_facts=_openai_retry_facts_from_metadata(metadata),
        now=now,
        observation_context=context,
    )
    return True


def emit_aawm_route_status_event(
    *,
    alias_model: Optional[str],
    model_label: Optional[str],
    status: str,
    message: Optional[str],
    now: Optional[datetime] = None,
) -> None:
    normalized_status = _normalize_aawm_route_rollup_status(status) or status
    alias = _clean_aawm_route_log_field(alias_model) or "unknown-alias"
    model = _clean_aawm_route_log_field(model_label) or "unknown-model"
    detail = _clean_aawm_route_log_field(message) or "no detail"
    timestamp = (now or datetime.now()).strftime("%Y%m%d %H:%M:%S")
    message_line = (
        f"{timestamp} - {alias}: {model} Status: {normalized_status} "
        f"- Message: {detail}"
    )
    if not json_logs:
        if normalized_status == "Cooling Down":
            message_line = (
                f"{_AAWM_ROUTE_ROLLUP_BLUE}{message_line}{_AAWM_ROUTE_ROLLUP_RESET}"
            )
        elif normalized_status in {"Failed", "Exhausted", "Ineligible"}:
            message_line = (
                f"{_AAWM_ROUTE_ROLLUP_RED}{message_line}{_AAWM_ROUTE_ROLLUP_RESET}"
            )
    logging.getLogger(_AAWM_ROUTE_ACCESS_LOGGER_NAME).warning("%s", message_line)


def _flush_aawm_route_rollups_at_exit() -> None:
    try:
        emit_flush_aawm_route_rollups(force=True)
    except Exception:
        logging.getLogger(_AAWM_ROUTE_ACCESS_LOGGER_NAME).debug(
            "Failed to flush AAWM route rollups at process exit",
            exc_info=True,
        )


atexit.register(_flush_aawm_route_rollups_at_exit)


def _should_emit_aawm_route_access_log_key(key: tuple[str, ...]) -> bool:
    window_seconds = _get_aawm_route_log_dedup_window_seconds()
    if window_seconds <= 0:
        return True

    now = time.monotonic()
    with _aawm_route_log_dedup_lock:
        expiry = _aawm_route_log_dedup_seen.get(key)
        if expiry is not None and expiry > now:
            return False

        _aawm_route_log_dedup_seen[key] = now + window_seconds
        _aawm_route_log_dedup_order.append(key)
        while _aawm_route_log_dedup_order:
            oldest_key = _aawm_route_log_dedup_order[0]
            oldest_expiry = _aawm_route_log_dedup_seen.get(oldest_key)
            if (
                oldest_expiry is not None
                and oldest_expiry > now
                and len(_aawm_route_log_dedup_order) <= _AAWM_ROUTE_LOG_DEDUP_LIMIT
            ):
                break
            _aawm_route_log_dedup_order.popleft()
            if oldest_expiry is None or oldest_expiry <= now:
                _aawm_route_log_dedup_seen.pop(oldest_key, None)
        return True


def _normalize_aawm_route_log_type(
    route_type: Optional[str],
    incoming_endpoint: Optional[str] = None,
) -> str:
    route_type_label = (route_type or "").lower().strip()
    endpoint_label = (incoming_endpoint or "").lower()
    if route_type_label in {"aembedding", "embedding", "embeddings"}:
        return "EMBED"
    if route_type_label in {"arerank", "rerank"}:
        return "RERANK"
    if "/embeddings" in endpoint_label:
        return "EMBED"
    if "/rerank" in endpoint_label:
        return "RERANK"
    return _AAWM_ROUTE_ACCESS_LOG_TYPE


def _clean_aawm_route_log_field(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, (dict, list, tuple, set)) or not isinstance(
        value, (str, int, float)
    ):
        return None

    cleaned = "".join(
        char if char.isprintable() and char not in "\r\n\t" else " "
        for char in str(value).strip()
    )
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        return None

    lower_cleaned = cleaned.lower()
    if lower_cleaned.startswith(("bearer ", "sk-", "pk-", "xai-", "ya29.")):
        return None

    if len(cleaned) > _AAWM_ROUTE_LOG_MAX_FIELD_CHARS:
        cleaned = cleaned[: _AAWM_ROUTE_LOG_MAX_FIELD_CHARS - 3] + "..."
    return cleaned


def _is_aawm_route_log_slug(value: str) -> bool:
    return bool(value) and any(char.isalnum() for char in value) and all(
        char.isalnum() or char in "._-" for char in value
    )


def _normalize_aawm_route_log_agent_label(value: Any) -> Optional[str]:
    cleaned = _clean_aawm_route_log_field(value)
    if not cleaned or len(cleaned) > _AAWM_ROUTE_LOG_MAX_IDENTITY_CHARS:
        return None

    if "://" in cleaned or any(char in cleaned for char in "@;,=:{}`[]<>|\\"):
        return None
    if cleaned.endswith(".") or len(cleaned.split()) > 6:
        return None
    if not any(char.isalnum() for char in cleaned):
        return None
    if not all(char.isalnum() or char in " ._/-" for char in cleaned):
        return None
    return cleaned


def _normalize_aawm_route_log_agent_id(value: Any) -> Optional[str]:
    cleaned = _clean_aawm_route_log_field(value)
    if not cleaned or len(cleaned) > _AAWM_ROUTE_LOG_MAX_IDENTITY_CHARS:
        return None
    if _is_aawm_route_log_slug(cleaned):
        return cleaned
    return None


def _normalize_aawm_route_log_repository_label(value: Any) -> Optional[str]:
    cleaned = _clean_aawm_route_log_field(value)
    if not cleaned or len(cleaned) > _AAWM_ROUTE_LOG_MAX_IDENTITY_CHARS:
        return None
    if any(char in cleaned for char in " @;,=:{}`[]<>|\\"):
        return None

    parsed = urlparse(cleaned)
    if parsed.scheme and parsed.path:
        cleaned = parsed.path

    if "/" in cleaned:
        path_parts = [part for part in cleaned.rstrip("/").split("/") if part]
        if not path_parts:
            return None
        if not cleaned.startswith("/") and len(path_parts) == 2:
            owner, repo = path_parts
            if _is_aawm_route_log_slug(owner) and _is_aawm_route_log_slug(repo):
                return f"{owner}/{repo}"
        cleaned = path_parts[-1]

    if _is_aawm_route_log_slug(cleaned):
        if cleaned.lower() in _AAWM_ROUTE_LOG_REPOSITORY_PLACEHOLDER_VALUES:
            return None
        return cleaned
    return None


def _normalize_aawm_route_log_tenant_repository_label(value: Any) -> Optional[str]:
    repository = _normalize_aawm_route_log_repository_label(value)
    if repository is None:
        return None

    normalized = repository.lower()
    if any(
        fragment in normalized
        for fragment in _AAWM_ROUTE_LOG_TENANT_REPOSITORY_FRAGMENTS
    ):
        return "litellm"
    if normalized.endswith("-dev") or "tenant" in normalized:
        return None
    return repository


def _normalize_aawm_route_log_known_client_name(name: str) -> str:
    normalized_name = name.lower().replace("_", "-")
    if normalized_name in {"claude", "claude-cli", "claude-code"}:
        return "Claude"
    if normalized_name in {"codex", "codex-cli", "codex-tui", "codex-cli-rs"}:
        return "Codex"
    if normalized_name in {"grok", "grok-build", "grok-pager"}:
        return "Grok"
    if normalized_name in {"gemini", "gemini-cli"}:
        return "Gemini"
    if normalized_name in {"opencode", "opencode-tui"}:
        return "OpenCode"
    if normalized_name in {"cursor", "cursor-cli"}:
        return "Cursor"
    if normalized_name in {"omp", "ohmypi", "oh-my-pi", "oh my pi"}:
        return "Ohmypi"
    return name


def _ohmypi_display_client_product(cleaned: str) -> Optional[str]:
    """Map Ohmypi display names. First-token parsing would turn 'Oh My Pi' into 'Oh'."""
    lowered = " ".join(cleaned.replace("_", " ").replace("-", " ").split()).lower()
    prefix = "oh my pi"
    if lowered == prefix:
        return "Ohmypi"
    if lowered.startswith(prefix + "/"):
        version = cleaned.split("/", 1)[1].strip().split()[0]
        if version and _is_aawm_route_log_slug(version):
            return f"Ohmypi/{version}"
        return None
    return None


def _is_aawm_route_log_runtime_user_agent_client(name: str) -> bool:
    return name.lower().replace("_", "-") in {"bun"}


def _normalize_aawm_route_log_client_product(value: Any) -> Optional[str]:
    cleaned = _clean_aawm_route_log_field(value)
    if not cleaned or len(cleaned) > _AAWM_ROUTE_LOG_MAX_IDENTITY_CHARS:
        return None

    ohmypi_label = _ohmypi_display_client_product(cleaned)
    if ohmypi_label:
        return ohmypi_label

    product = cleaned.split()[0].strip("()")
    if not product or any(char in product for char in " @;,=:{}`[]<>|\\"):
        return None
    if "/" in product:
        name, version = product.split("/", 1)
        if not (_is_aawm_route_log_slug(name) and _is_aawm_route_log_slug(version)):
            return None
        if _is_aawm_route_log_runtime_user_agent_client(name):
            return None
        return f"{_normalize_aawm_route_log_known_client_name(name)}/{version}"
    if _is_aawm_route_log_slug(product):
        if _is_aawm_route_log_runtime_user_agent_client(product):
            return None
        return _normalize_aawm_route_log_known_client_name(product)
    return None


def _first_aawm_route_log_value(
    *sources: Optional[dict[str, Any]],
    keys: tuple[str, ...],
    normalizer: Callable[[Any], Optional[str]] = _clean_aawm_route_log_field,
) -> Optional[str]:
    for source in sources:
        if not isinstance(source, dict):
            continue
        for key in keys:
            value = normalizer(source.get(key))
            if value:
                return value
    return None


def _extract_aawm_route_log_metadata(
    request_body: Optional[dict[str, Any]],
    kwargs: Optional[dict],
) -> dict[str, Any]:
    body_metadata: dict[str, Any] = {}
    if isinstance(request_body, dict):
        for key in _AAWM_ROUTE_LOG_TOP_LEVEL_METADATA_KEYS:
            if key in request_body:
                body_metadata[key] = request_body[key]
        for metadata_key in ("litellm_metadata", "metadata"):
            metadata_value = request_body.get(metadata_key)
            if isinstance(metadata_value, dict):
                body_metadata.update(
                    {
                        key: value
                        for key, value in metadata_value.items()
                        if key in _AAWM_ROUTE_LOG_TOP_LEVEL_METADATA_KEYS
                    }
                )

    kwargs_metadata: dict[str, Any] = {}
    if isinstance(kwargs, dict):
        litellm_params = kwargs.get("litellm_params")
        if isinstance(litellm_params, dict):
            metadata = litellm_params.get("metadata")
            if isinstance(metadata, dict):
                kwargs_metadata = metadata
    return {**body_metadata, **kwargs_metadata}


def _get_case_insensitive_header_value(
    headers: Optional[dict[str, Any]],
    keys: tuple[str, ...],
    normalizer: Callable[[Any], Optional[str]] = _clean_aawm_route_log_field,
) -> Optional[str]:
    if not isinstance(headers, dict):
        return None
    normalized_headers = {str(key).lower(): value for key, value in headers.items()}
    for key in keys:
        value = normalizer(normalized_headers.get(key.lower()))
        if value:
            return value
    return None


def _decode_aawm_route_log_codex_turn_metadata(
    value: Any,
    *,
    preserve_agent_name: bool = False,
) -> dict[str, str]:
    if not isinstance(value, str):
        return {}
    raw_value = value.strip()
    if (
        not raw_value
        or len(raw_value) > _AAWM_ROUTE_LOG_MAX_CODEX_TURN_METADATA_CHARS
    ):
        return {}
    try:
        parsed_value = json.loads(raw_value)
    except Exception:
        return {}
    if not isinstance(parsed_value, dict):
        return {}

    sanitized: dict[str, str] = {}
    if parsed_value.get("reasoning_effort") == "ultra":
        sanitized["reasoning_effort"] = "ultra"
    project_path = _clean_aawm_route_log_field(parsed_value.get("project_path"))
    if project_path:
        sanitized["project_path"] = project_path
    if preserve_agent_name:
        agent_name = _normalize_aawm_route_log_agent_label(
            parsed_value.get("agent_name")
        )
        if agent_name:
            sanitized["agent_name"] = agent_name
    for key in (
        *_AAWM_ROUTE_ROLLUP_SESSION_METADATA_KEYS,
        *_AAWM_ROUTE_ROLLUP_THREAD_ID_METADATA_KEYS,
        *_AAWM_ROUTE_ROLLUP_PARENT_THREAD_ID_METADATA_KEYS,
        *_AAWM_ROUTE_ROLLUP_PARENT_ACTOR_ID_METADATA_KEYS,
    ):
        normalized = _normalize_aawm_route_rollup_identity(parsed_value.get(key))
        if normalized:
            sanitized[key] = normalized
    return sanitized


def _get_aawm_route_log_codex_turn_metadata(
    *,
    headers: Optional[dict[str, Any]],
    request_body: Optional[dict[str, Any]],
    preserve_agent_name: bool = False,
) -> dict[str, str]:
    normalized_headers = (
        {str(key).lower(): value for key, value in headers.items()}
        if isinstance(headers, dict)
        else {}
    )
    candidates = []
    if isinstance(request_body, dict):
        client_metadata = request_body.get("client_metadata")
        if isinstance(client_metadata, dict):
            candidates.append(client_metadata.get("x-codex-turn-metadata"))
    candidates.append(normalized_headers.get("x-codex-turn-metadata"))
    if isinstance(request_body, dict):
        candidates.append(request_body.get("x-codex-turn-metadata"))
    for candidate in candidates:
        decoded = _decode_aawm_route_log_codex_turn_metadata(
            candidate,
            preserve_agent_name=preserve_agent_name,
        )
        if decoded:
            return decoded
    return {}


def _get_aawm_route_log_codex_turn_repository(
    codex_turn_metadata: Optional[dict[str, Any]],
) -> Optional[str]:
    if not isinstance(codex_turn_metadata, dict):
        return None
    return _normalize_aawm_route_log_repository_label(
        codex_turn_metadata.get("project_path")
    )


def _get_aawm_route_log_client_product_label(
    metadata: dict[str, Any],
    headers: dict[str, Any],
) -> Optional[str]:
    direct_label = _first_aawm_route_log_value(
        metadata,
        keys=_AAWM_ROUTE_LOG_CLIENT_LABEL_METADATA_KEYS,
        normalizer=_normalize_aawm_route_log_client_product,
    ) or _get_case_insensitive_header_value(
        headers,
        _AAWM_ROUTE_LOG_CLIENT_LABEL_HEADER_KEYS,
        normalizer=_normalize_aawm_route_log_client_product,
    )

    client_name = _first_aawm_route_log_value(
        metadata,
        keys=_AAWM_ROUTE_LOG_CLIENT_NAME_METADATA_KEYS,
        normalizer=_normalize_aawm_route_log_client_product,
    ) or _get_case_insensitive_header_value(
        headers,
        _AAWM_ROUTE_LOG_CLIENT_NAME_HEADER_KEYS,
        normalizer=_normalize_aawm_route_log_client_product,
    )

    client_version = _first_aawm_route_log_value(
        metadata,
        keys=_AAWM_ROUTE_LOG_CLIENT_VERSION_METADATA_KEYS,
        normalizer=_normalize_aawm_route_log_client_product,
    ) or _get_case_insensitive_header_value(
        headers,
        _AAWM_ROUTE_LOG_CLIENT_VERSION_HEADER_KEYS,
        normalizer=_normalize_aawm_route_log_client_product,
    )
    if client_name and client_version:
        return f"{client_name}/{client_version}"
    if client_name == "Ohmypi" and not client_version:
        # Prefer omp / Oh My Pi user-agents. Bun/... is the Ohmypi runtime,
        # not the TUI product; the product normalizer drops it.
        user_agent_label = _get_case_insensitive_header_value(
            headers,
            ("user-agent",),
            normalizer=_normalize_aawm_route_log_client_product,
        )
        if user_agent_label and user_agent_label.startswith("Ohmypi/"):
            return user_agent_label
    if direct_label:
        return direct_label
    return client_name


def _safe_aawm_route_endpoint_label(request: Request) -> str:
    request_url = getattr(request, "url", None)
    parsed_url = urlparse(str(request_url or ""))
    path = parsed_url.path or getattr(request, "path", None) or "/"
    query_pairs = []
    for key, value in parse_qsl(parsed_url.query, keep_blank_values=True):
        normalized_key = key.lower()
        if normalized_key not in _AAWM_ROUTE_LOG_SAFE_QUERY_KEYS:
            continue
        safe_key = _clean_aawm_route_log_field(key)
        safe_value = _clean_aawm_route_log_field(value)
        if not safe_key or safe_value is None or "->" in safe_value:
            continue
        query_pairs.append((safe_key, safe_value))

    if not query_pairs:
        return path
    return f"{path}?{urlencode(query_pairs)}"


def _safe_aawm_route_target_label(target: Union[str, httpx.URL]) -> str:
    parsed_url = urlparse(str(target))
    hostname = parsed_url.hostname or "unknown-target"
    path = parsed_url.path or "/"
    return f"{hostname}{path}"


def _get_aawm_route_client_label(request: Request) -> Optional[str]:
    scope = getattr(request, "scope", None)
    client = scope.get("client") if isinstance(scope, dict) else None
    if isinstance(client, tuple) and len(client) >= 2:
        host = _clean_aawm_route_log_field(client[0])
        port = _clean_aawm_route_log_field(client[1])
        if host and port:
            return f"{host}:{port}"

    request_client = getattr(request, "client", None)
    host = _clean_aawm_route_log_field(getattr(request_client, "host", None))
    port = _clean_aawm_route_log_field(getattr(request_client, "port", None))
    if host and port:
        return f"{host}:{port}"
    return None


def _get_aawm_route_native_access_log_path(request: Request) -> Optional[str]:
    scope = getattr(request, "scope", None)
    if not isinstance(scope, dict):
        return None

    path = scope.get("path")
    if not isinstance(path, str):
        return None

    full_path = quote(path)
    query_string = scope.get("query_string")
    if not query_string:
        return full_path

    try:
        if isinstance(query_string, bytes):
            query_label = query_string.decode("ascii")
        else:
            query_label = str(query_string)
    except UnicodeDecodeError:
        return full_path

    return f"{full_path}?{query_label}"


_AAWM_OPENAI_PASSTHROUGH_RESPONSES_INGRESS_PATH = (
    "/openai_passthrough/responses"
)


def is_aawm_openai_passthrough_responses_ingress(
    request: Any,
    *,
    request_route: Optional[str] = None,
) -> bool:
    """True for AAWM /openai_passthrough/responses ingress only."""
    path = ""
    if request is not None:
        scope = getattr(request, "scope", None)
        if isinstance(scope, dict):
            scope_path = scope.get("path")
            if isinstance(scope_path, str) and scope_path:
                path = scope_path
        if not path:
            request_url = getattr(request, "url", None)
            url_path = getattr(request_url, "path", None)
            if isinstance(url_path, str) and url_path:
                path = url_path
            else:
                parsed_path = urlparse(str(request_url or "")).path
                if isinstance(parsed_path, str) and parsed_path:
                    path = parsed_path
    if not path and request_route:
        path = str(request_route)
    if not path:
        return False
    candidate = path.split("?", 1)[0]
    parsed_path = urlparse(candidate).path
    if parsed_path:
        candidate = parsed_path
    if not candidate:
        return False
    canonical = _AAWM_OPENAI_PASSTHROUGH_RESPONSES_INGRESS_PATH
    return candidate == canonical or candidate == f"{canonical}/"


def _register_aawm_route_access_log_replacement(
    request: Request,
    *,
    suppress_all_statuses: bool = False,
) -> None:
    scope = getattr(request, "scope", None)
    if not isinstance(scope, dict):
        return

    client = scope.get("client")
    client_addr = None
    if isinstance(client, (list, tuple)) and len(client) >= 2:
        client_addr = f"{client[0]}:{client[1]}"

    method = str(scope.get("method") or getattr(request, "method", "") or "")
    full_path = _get_aawm_route_native_access_log_path(request)
    http_version = str(scope.get("http_version") or "")
    if not client_addr or not method or not full_path or not http_version:
        return

    replacement_key = (client_addr, method, full_path, http_version)
    previous_key = scope.get(_AAWM_ROUTE_ACCESS_LOG_REPLACEMENT_SCOPE_KEY)
    if previous_key == replacement_key:
        if suppress_all_statuses:
            escalate_aawm_route_access_log_replacement_all_statuses(
                client_addr=client_addr,
                method=method,
                full_path=full_path,
                http_version=http_version,
            )
        return
    # Keep the inbound uvicorn ACCESS key. Re-keying onto an adapted
    # display path used to discard it, so a later native 429 leaked.
    register_aawm_route_access_log_replacement(
        client_addr=client_addr,
        method=method,
        full_path=full_path,
        http_version=http_version,
        suppress_all_statuses=suppress_all_statuses,
    )
    scope[_AAWM_ROUTE_ACCESS_LOG_REPLACEMENT_SCOPE_KEY] = replacement_key


def register_aawm_route_rollup_access_log_replacement(request: Request) -> None:
    if not aawm_route_rollups_enabled():
        return
    _register_aawm_route_access_log_replacement(
        request,
        suppress_all_statuses=True,
    )


def _get_aawm_route_log_model_label(
    request_body: Optional[dict[str, Any]],
    metadata: dict[str, Any],
    *,
    alias_override: Optional[str] = None,
) -> Optional[str]:
    model = None
    if isinstance(request_body, dict):
        model = _clean_aawm_route_log_field(request_body.get("model"))
    if model is None:
        model = _first_aawm_route_log_value(
            metadata,
            keys=_AAWM_ROUTE_LOG_SELECTED_MODEL_METADATA_KEYS,
        )

    alias = alias_override or _first_aawm_route_log_value(
        metadata,
        keys=_AAWM_ROUTE_LOG_MODEL_ALIAS_METADATA_KEYS,
    )
    if model and alias and alias != model:
        return f"{model}({alias})"
    return model or alias


def _get_aawm_route_log_context_label(
    *,
    agent_name: Optional[str],
    agent_id: Optional[str],
    repository: Optional[str],
    model_label: Optional[str],
) -> Optional[str]:
    agent_label = agent_name
    if agent_label and agent_id:
        agent_label = f"{agent_label}#{agent_id}"
    elif agent_id:
        agent_label = f"#{agent_id}"

    owner_label: Optional[str]
    if agent_label and repository:
        owner_label = f"{agent_label}@{repository}"
    else:
        owner_label = agent_label or repository

    if owner_label and model_label:
        return f"{owner_label}.{model_label}"
    return owner_label or model_label


def _get_aawm_route_log_trace_user_repository(
    metadata: dict[str, Any],
    headers: dict[str, Any],
) -> Optional[str]:
    trace_name = _first_aawm_route_log_value(
        metadata,
        keys=("trace_name",),
    ) or _get_case_insensitive_header_value(
        headers,
        ("langfuse_trace_name",),
    )
    if not trace_name:
        return None

    normalized_trace_name = trace_name.lower()
    if not normalized_trace_name.startswith(
        ("claude-code", "codex", "grok-build", "grok")
    ):
        return None

    return _first_aawm_route_log_value(
        metadata,
        keys=("trace_user_id",),
        normalizer=_normalize_aawm_route_log_repository_label,
    ) or _get_case_insensitive_header_value(
        headers,
        ("langfuse_trace_user_id",),
        normalizer=_normalize_aawm_route_log_repository_label,
    )


def _get_aawm_route_rollup_agent_name(
    *identity_sources: dict[str, Any],
    headers: dict[str, Any],
    metadata: dict[str, Any],
    request_body: Optional[dict[str, Any]] = None,
) -> Optional[str]:
    agent_name, _ = _resolve_aawm_route_rollup_agent_name_with_provenance(
        *identity_sources,
        headers=headers,
        metadata=metadata,
        request_body=request_body,
    )
    return agent_name


def _resolve_aawm_route_rollup_agent_name_with_provenance(
    *identity_sources: dict[str, Any],
    headers: dict[str, Any],
    metadata: dict[str, Any],
    request_body: Optional[dict[str, Any]] = None,
) -> tuple[Optional[str], str]:
    """Resolve one agent label and classify its winning source.

    Each source is classified where it is constructed. The first winning value
    carries that trusted source kind; no winning value is re-inferred from raw
    field presence afterward.
    """
    structured_sources: list[dict[str, Any]] = []
    structured_source_kinds: list[str] = []
    if isinstance(request_body, dict):
        for candidate in (
            request_body.get("litellm_metadata"),
            request_body.get("metadata"),
            request_body.get("source"),
        ):
            if isinstance(candidate, dict):
                structured_sources.append(candidate)
                structured_source_kinds.append("structured")
                nested_source = candidate.get("source")
                if isinstance(nested_source, dict):
                    structured_sources.append(nested_source)
                    structured_source_kinds.append("structured_nested")
    structured_sources.append(metadata)
    structured_source_kinds.append("structured")
    structured_agent_name, source_kind = _first_aawm_route_rollup_agent_name_and_source(
        *structured_sources,
        source_kinds=tuple(structured_source_kinds),
    )
    if structured_agent_name:
        return structured_agent_name, source_kind

    native_agent_name, source_kind = _first_aawm_route_rollup_agent_name_and_source(
        *identity_sources,
        source_kinds=tuple(
            source.get(
                _AAWM_ROUTE_ROLLUP_IDENTITY_SOURCE_KIND_KEY,
                "unknown",
            )
            if isinstance(source, dict)
            else "unknown"
            for source in identity_sources
        ),
    )
    if native_agent_name:
        return native_agent_name, _classify_aawm_route_rollup_identity_source(
            source_kind
        )

    header_agent_name = _get_case_insensitive_header_value(
        headers,
        _AAWM_ROUTE_LOG_AGENT_HEADER_KEYS,
        normalizer=_normalize_aawm_route_log_agent_label,
    )
    if header_agent_name:
        return header_agent_name, "header"
    return None, "absent"


def _first_aawm_route_rollup_agent_name_and_source(
    *sources: Optional[dict[str, Any]],
    source_kinds: tuple[str, ...],
) -> tuple[Optional[str], str]:
    """Return the first winning value and the source kind from one iteration."""
    for source_index, source in enumerate(sources):
        if not isinstance(source, dict):
            continue
        for key in _AAWM_ROUTE_LOG_AGENT_METADATA_KEYS:
            value = _normalize_aawm_route_log_agent_label(source.get(key))
            if value:
                return value, source_kinds[source_index]
    return None, "absent"


def _classify_aawm_route_rollup_identity_source(
    source_kind: Any,
) -> str:
    """Return the trusted provenance label for a constructed carrier."""
    normalized_source_kind = _normalize_aawm_route_rollup_identity(source_kind)
    if normalized_source_kind == "header":
        return "header"
    if normalized_source_kind == "agent_dispatch":
        return "agent_dispatch"
    if normalized_source_kind in {
        "codex_turn",
        "structured",
        "structured_nested",
        "client_metadata",
        "inferred_role",
    }:
        return normalized_source_kind
    return "unknown"


def _build_aawm_route_access_log_line_and_key(
    *,
    request: Request,
    target: Union[str, httpx.URL],
    request_body: Optional[dict[str, Any]] = None,
    kwargs: Optional[dict] = None,
    provider_bound_body: Optional[dict[str, Any]] = None,
    route_type: Optional[str] = None,
    now: Optional[datetime] = None,
) -> tuple[str, tuple[str, ...]]:
    metadata = _extract_aawm_route_log_metadata(request_body, kwargs)
    headers = dict(getattr(request, "headers", {}) or {})
    client_product_label = _get_aawm_route_log_client_product_label(
        metadata,
        headers,
    )
    agent_name = _first_aawm_route_log_value(
        metadata,
        keys=_AAWM_ROUTE_LOG_AGENT_METADATA_KEYS,
        normalizer=_normalize_aawm_route_log_agent_label,
    ) or _get_case_insensitive_header_value(
        headers,
        _AAWM_ROUTE_LOG_AGENT_HEADER_KEYS,
        normalizer=_normalize_aawm_route_log_agent_label,
    )
    agent_id = _first_aawm_route_log_value(
        metadata,
        keys=_AAWM_ROUTE_LOG_AGENT_ID_METADATA_KEYS,
        normalizer=_normalize_aawm_route_log_agent_id,
    ) or _get_case_insensitive_header_value(
        headers,
        _AAWM_ROUTE_LOG_AGENT_ID_HEADER_KEYS,
        normalizer=_normalize_aawm_route_log_agent_id,
    )
    repository = _first_aawm_route_log_value(
        metadata,
        keys=_AAWM_ROUTE_LOG_REPOSITORY_METADATA_KEYS,
        normalizer=_normalize_aawm_route_log_repository_label,
    ) or _get_case_insensitive_header_value(
        headers,
        _AAWM_ROUTE_LOG_REPOSITORY_HEADER_KEYS,
        normalizer=_normalize_aawm_route_log_repository_label,
    ) or _get_aawm_route_log_trace_user_repository(
        metadata,
        headers,
    ) or _get_case_insensitive_header_value(
        headers,
        _AAWM_ROUTE_LOG_REPOSITORY_TENANT_HEADER_KEYS,
        normalizer=_normalize_aawm_route_log_tenant_repository_label,
    )
    model_label = _get_aawm_route_log_model_label(request_body, metadata)
    context_label = _get_aawm_route_log_context_label(
        agent_name=agent_name,
        agent_id=agent_id,
        repository=repository,
        model_label=model_label,
    )
    client_label = _get_aawm_route_client_label(request)
    method = _clean_aawm_route_log_field(getattr(request, "method", None)) or "REQUEST"
    incoming_endpoint = _safe_aawm_route_endpoint_label(request)
    log_type = _normalize_aawm_route_log_type(route_type, incoming_endpoint)
    outgoing_target = _safe_aawm_route_target_label(target)
    timestamp = (now or datetime.now()).strftime("%Y%m%d %H:%M:%S")

    segments: list[str] = [timestamp, f"[{log_type}]"]
    if client_product_label:
        segments.append(client_product_label)
    if context_label:
        segments.append(f"- {context_label}")
    segments.append(method)
    if client_label:
        segments.append(client_label)
    segments.append(f"{incoming_endpoint} -> {outgoing_target}")
    return " ".join(segments), (
        log_type,
        client_product_label or "",
        context_label or "",
        method,
        incoming_endpoint,
        outgoing_target,
    )


def build_aawm_route_access_log_line(
    *,
    request: Request,
    target: Union[str, httpx.URL],
    request_body: Optional[dict[str, Any]] = None,
    kwargs: Optional[dict] = None,
    provider_bound_body: Optional[dict[str, Any]] = None,
    route_type: Optional[str] = None,
    now: Optional[datetime] = None,
) -> str:
    line, _dedup_key = _build_aawm_route_access_log_line_and_key(
        request=request,
        target=target,
        request_body=request_body,
        kwargs=kwargs,
        provider_bound_body=provider_bound_body,
        route_type=route_type,
        now=now,
    )
    return line


def _restamp_pc16_route_body(request: Request, provider_bound_body: Optional[dict[str, Any]]) -> None:
    """The Muse parse is a new dict. Put the server token on the body it uses."""

    if not isinstance(provider_bound_body, dict):
        return
    from litellm.integrations.aawm_session_history.pc16_cache_accounting import (
        restamp_pc16_server_workload_body,
    )

    restamp_pc16_server_workload_body(request, provider_bound_body)


def emit_aawm_route_access_log(
    *,
    request: Request,
    target: Union[str, httpx.URL],
    request_body: Optional[dict[str, Any]] = None,
    kwargs: Optional[dict] = None,
    provider_bound_body: Optional[dict[str, Any]] = None,
    route_type: Optional[str] = None,
    completed: bool = False,
) -> None:
    scope = getattr(request, "scope", None)
    if isinstance(scope, dict):
        if scope.get(_AAWM_ROUTE_ACCESS_LOG_SCOPE_KEY):
            _restamp_pc16_route_body(request, provider_bound_body)
            _register_aawm_route_access_log_replacement(request)
            return
        scope[_AAWM_ROUTE_ACCESS_LOG_SCOPE_KEY] = True

    line, dedup_key = _build_aawm_route_access_log_line_and_key(
        request=request,
        target=target,
        request_body=request_body,
        kwargs=kwargs,
        provider_bound_body=provider_bound_body,
        route_type=route_type,
    )
    _restamp_pc16_route_body(request, provider_bound_body)
    rollup_context = attach_aawm_route_rollup_context(
        request=request,
        target=target,
        request_body=request_body,
        kwargs=kwargs,
        provider_bound_body=provider_bound_body,
        route_type=route_type,
    )
    if aawm_route_rollups_enabled():
        _register_aawm_route_access_log_replacement(
            request,
            suppress_all_statuses=rollup_context is not None,
        )
        if completed:
            record_aawm_route_rollup_turn(kwargs)
        return
    _register_aawm_route_access_log_replacement(request)
    if not _should_emit_aawm_route_access_log_key(dedup_key):
        return
    logging.getLogger(_AAWM_ROUTE_ACCESS_LOGGER_NAME).info("%s", line)
