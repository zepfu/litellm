"""MS-056 second OS process against the shared durable admission lease.

A throwaway Redis holds the lease. The parent acquires the only unit through
``KimiParallelGate.try_acquire``. A second Python process calls the same
function against that Redis and is denied before it marks provider contact.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from litellm.caching.redis_cache import RedisCache
from litellm.llms.kimi_code.parallel_admission import KimiParallelGate
from litellm.proxy.pass_through_endpoints.aawm_alias_routing import admission

_NOW = 1_700_000_000.0
_ACCOUNT = "ab" * 8
_REPO = Path(__file__).resolve().parents[4]


class _Dual:
    def __init__(self, port: int) -> None:
        self.redis_cache = RedisCache(host="127.0.0.1", port=port, namespace="kimi-ms056")


def _install(port: int) -> None:
    admission.durable.get_aawm_alias_routing_dual_cache = lambda: _Dual(port)  # type: ignore[method-assign]


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _redis_ready(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.2) as sock:
            sock.sendall(b"PING\r\n")
            return sock.recv(16).startswith(b"+PONG")
    except OSError:
        return False


@pytest.fixture()
def redis_port() -> int:
    port = _free_port()
    container = f"kimi-ms056-redis-{port}"
    started = subprocess.run(
        [
            "docker", "run", "-d", "--rm", "--name", container,
            "-p", f"127.0.0.1:{port}:6379", "redis:7-alpine",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if started.returncode != 0:
        pytest.skip(f"throwaway redis did not start: {started.stderr}")
    try:
        for _ in range(30):
            if _redis_ready(port):
                break
            time.sleep(0.2)
        else:
            pytest.skip("throwaway redis did not answer PING")
        yield port
    finally:
        subprocess.run(["docker", "rm", "-f", container], check=False, capture_output=True)


def test_second_os_process_is_denied_on_the_shared_durable_lease(redis_port: int, tmp_path: Path) -> None:
    original = admission.durable.get_aawm_alias_routing_dual_cache
    result_path = tmp_path / "second-process.json"
    _install(redis_port)
    worker = f"""
import json
from tests.test_litellm.llms.kimi_code.test_ms056_second_worker import _ACCOUNT, _NOW, _install
from litellm.llms.kimi_code.parallel_admission import KimiParallelGate

_install({redis_port})
gate = KimiParallelGate(limit=1, account_hash=_ACCOUNT)
decision = gate.try_acquire(now=_NOW)
contacted = False
if decision.allowed:
    contacted = True
    gate.mark_transport(decision)
open({str(result_path)!r}, "w", encoding="utf-8").write(json.dumps({{
    "allowed": decision.allowed,
    "reason": decision.reason,
    "provider_contact": bool(decision.provider_contact),
    "lease_durable": bool(getattr(decision.lease, "durable", False)),
    "contacted": contacted,
    "pid": __import__("os").getpid(),
}}))
"""
    try:
        holder = KimiParallelGate(limit=1, account_hash=_ACCOUNT)
        first = holder.try_acquire(now=_NOW)
        assert first.allowed is True, first
        assert getattr(first.lease, "durable", False) is True
        holder.mark_transport(first)
        completed = subprocess.run(
            [sys.executable, "-c", worker],
            cwd=_REPO,
            env={**os.environ, "PYTHONPATH": str(_REPO)},
            check=False,
            capture_output=True,
            text=True,
            timeout=40,
        )
        assert completed.returncode == 0, completed.stderr
        second = json.loads(result_path.read_text(encoding="utf-8"))
    finally:
        admission.durable.get_aawm_alias_routing_dual_cache = original

    assert second["pid"] != os.getpid()
    assert second["allowed"] is False
    assert second["reason"] == "at_limit"
    assert second["provider_contact"] is False
    assert second["contacted"] is False
