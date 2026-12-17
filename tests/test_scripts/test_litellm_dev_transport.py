"""Generated transport rules for the shared alpha VIP."""

import subprocess
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO_ROOT / "scripts" / "litellm-dev-transport.sh"
_ALPHA_VIP = "100.109.19.233"
_DEV_PORT = "4001"
_ALPHA_PORT = "4011"
_TAILNET = "100.64.0.0/10"
_MARK = "0x00040000"
_CLEAR_MASK = "0xfffbffff"


def _render_rules() -> str:
    result = subprocess.run(
        ["bash", str(_SCRIPT), "render-rules"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


def _chain_body(rules: str, chain_name: str) -> str:
    marker = f"chain {chain_name} {{"
    start = rules.index(marker) + len(marker)
    end = rules.index("}", start)
    return " ".join(rules[start:end].split())


def _mark_clear(port: str) -> str:
    return (
        f"ip saddr {_TAILNET} meta l4proto tcp "
        f"ct original ip daddr {_ALPHA_VIP} ct original proto-dst {port} "
        f"meta mark & {_MARK} == {_MARK} "
        f"meta mark set meta mark & {_CLEAR_MASK}"
    )


def test_render_rules_clears_alpha_mark_without_broadening_dev_guard() -> None:
    rules = _render_rules()
    pre_dnat = _chain_body(rules, "pre_dnat")
    postroute = _chain_body(rules, "postroute_mark_clear")

    assert pre_dnat == (
        "type filter hook prerouting priority -300; policy accept; "
        f"ip daddr {_ALPHA_VIP} tcp dport {_DEV_PORT} "
        'iifname != "tailscale0" drop'
    )
    assert _mark_clear(_DEV_PORT) in postroute
    assert _mark_clear(_ALPHA_PORT) in postroute
    assert f"proto-dst {_ALPHA_PORT}" not in pre_dnat
    assert "drop" not in postroute
