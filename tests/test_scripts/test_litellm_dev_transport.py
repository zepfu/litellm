"""Generated transport rules follow the published compose bindings."""

import re
import subprocess
from pathlib import Path

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT = _REPO_ROOT / "scripts" / "litellm-dev-transport.sh"
_SERVICES = {
    "docker-compose.dev.yml": "litellm-dev",
    "docker-compose.alpha.yml": "litellm-alpha",
}
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _published_binding(compose_name: str, service_name: str) -> tuple[str, int]:
    document = yaml.safe_load((_REPO_ROOT / compose_name).read_text(encoding="utf-8"))
    bindings = set()
    for entry in document["services"][service_name]["ports"]:
        host, host_port, container_port = str(entry).rsplit(":", 2)
        if host in _LOOPBACK_HOSTS or host_port != container_port:
            continue
        bindings.add((host, int(host_port)))
    (binding,) = bindings
    return binding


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


def test_render_rules_follow_published_service_ports() -> None:
    dev_vip, dev_port = _published_binding("docker-compose.dev.yml", _SERVICES["docker-compose.dev.yml"])
    alpha_vip, alpha_port = _published_binding("docker-compose.alpha.yml", _SERVICES["docker-compose.alpha.yml"])
    assert dev_vip == alpha_vip
    published_ports = {dev_port, alpha_port}

    rules = _render_rules()
    pre_dnat = _chain_text(rules, "pre_dnat")
    mark_clear = _chain_text(rules, "postroute_mark_clear")
    (original_ports,) = re.findall(r"ct original proto-dst \{([^}]*)\}", mark_clear)
    rendered_ports = {int(port) for port in original_ports.replace(",", " ").split()}

    assert rendered_ports == published_ports
    assert re.search(
        r"ip saddr 100\.64\.0\.0/10 meta l4proto tcp\s+"
        rf"ct original ip daddr {re.escape(dev_vip)}\s+"
        r"ct original proto-dst \{[^}]*\}\s+"
        r"meta mark & 0x00040000 == 0x00040000\s+"
        r"meta mark set meta mark & 0xfffbffff",
        mark_clear,
    )
    assert f"ip daddr {dev_vip} tcp dport {dev_port}" in pre_dnat
    assert str(alpha_port) not in pre_dnat
