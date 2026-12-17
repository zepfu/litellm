"""Generated transport rules follow the published compose bindings."""

import subprocess
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO_ROOT / "scripts" / "litellm-dev-transport.sh"


def _published_vip_ports(compose_name: str) -> set[tuple[str, str]]:
    bindings: set[tuple[str, str]] = set()
    for line in (_REPO_ROOT / compose_name).read_text(encoding="utf-8").splitlines():
        entry = line.strip().removeprefix("- ").strip("'\"")
        if entry.count(":") != 2 or not entry[0].isdigit():
            continue
        host, port, container_port = entry.split(":")
        if host in {"127.0.0.1", "0.0.0.0"} or port != container_port:
            continue
        bindings.add((host, port))
    return bindings


def _render_rules() -> str:
    result = subprocess.run(
        ["bash", str(_SCRIPT), "render-rules"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


def _chain_text(rules: str, chain_name: str) -> str:
    lines = rules.splitlines()
    start = next(index for index, line in enumerate(lines) if line.strip() == f"chain {chain_name} {{")
    end = next(index for index, line in enumerate(lines[start + 1 :], start + 1) if line.strip() == "}")
    return " ".join(line.strip() for line in lines[start + 1 : end])


def test_render_rules_follow_published_compose_bindings() -> None:
    dev_bindings = _published_vip_ports("docker-compose.dev.yml")
    alpha_bindings = _published_vip_ports("docker-compose.alpha.yml")
    assert len({*dev_bindings, *alpha_bindings}) == 2

    published = dev_bindings | alpha_bindings
    vips = {host for host, _port in published}
    assert len(vips) == 1
    vip = next(iter(vips))
    dev_port = next(port for host, port in dev_bindings if host == vip)
    ports = sorted(int(port) for _host, port in published)

    rules = _render_rules()
    pre_dnat = _chain_text(rules, "pre_dnat")
    mark_clear = _chain_text(rules, "postroute_mark_clear")

    assert pre_dnat.count("drop") == 1
    assert f"ip daddr {vip} tcp dport {dev_port}" in pre_dnat
    assert str(next(port for port in ports if port != int(dev_port))) not in pre_dnat
    assert "drop" not in mark_clear
    assert f"ct original ip daddr {vip}" in mark_clear
    assert all(str(port) in mark_clear for port in ports)
