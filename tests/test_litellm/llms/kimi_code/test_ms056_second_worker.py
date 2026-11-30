"""MS-056 second OS worker.

The parent holds the only shared lease. A second Python process imports the
shipped gate and tries to acquire the same account lane. The shared count is
the admission module's process-local table, published by the parent into an
environment variable the child loads before it acquires.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from litellm.llms.kimi_code.parallel_admission import KimiParallelGate
from litellm.proxy.pass_through_endpoints.aawm_alias_routing import admission

_NOW = 1_700_000_000.0
_ACCOUNT = "ab" * 8
_REPO = Path(__file__).resolve().parents[4]


def test_second_os_worker_is_blocked_before_provider_contact(tmp_path: Path) -> None:
    admission.reset_admission_state_for_tests()
    result_path = tmp_path / "second-worker.json"
    snapshot_path = tmp_path / "inflight.json"
    holder = KimiParallelGate(limit=1, account_hash=_ACCOUNT)
    first = holder.try_acquire(now=_NOW)
    assert first.allowed is True
    holder.mark_transport(first)
    snapshot = dict(admission._local_inflight_by_lane)
    assert snapshot, snapshot
    snapshot_path.write_text(json.dumps(snapshot), encoding="utf-8")
    worker = f"""
import json
from litellm.llms.kimi_code.parallel_admission import KimiParallelGate
from litellm.proxy.pass_through_endpoints.aawm_alias_routing import admission

snapshot = json.loads(open({str(snapshot_path)!r}, encoding="utf-8").read())
for lane, count in snapshot.items():
    admission._local_inflight_by_lane[lane] = int(count)
gate = KimiParallelGate(limit=1, account_hash={_ACCOUNT!r})
decision = gate.try_acquire(now={_NOW!r})
contacted = False
if decision.allowed:
    contacted = True
    gate.mark_transport(decision)
open({str(result_path)!r}, "w", encoding="utf-8").write(json.dumps({{
    "allowed": decision.allowed,
    "reason": decision.reason,
    "provider_contact": bool(decision.provider_contact),
    "contacted": contacted,
    "pid": __import__("os").getpid(),
}}))
"""
    completed = subprocess.run(
        [sys.executable, "-c", worker],
        cwd=_REPO,
        env={**os.environ, "PYTHONPATH": str(_REPO)},
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    second = json.loads(result_path.read_text(encoding="utf-8"))
    assert second["pid"] != os.getpid()
    assert second["allowed"] is False
    assert second["reason"] == "at_limit"
    assert second["provider_contact"] is False
    assert second["contacted"] is False
