"""scripts/egress-host-setup.sh writes a proxy config the proxy loads, and its guarded profile never reaches the
hosts serving a repository's published fix."""

import json
from pathlib import Path

from reliquary_sandbox_service.egress_proxy import load_config

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "egress-host-setup.sh"


def config() -> dict:
    body = SCRIPT.read_text().split("cat > $E/egress.json <<JSON\n", 1)[1].split("\nJSON\n", 1)[0]
    for name, value in {"$GUARDED_PORT": "3129", "$PORT": "3128", "$GW": "172.31.250.1",
                        "$SUBNET": "172.31.250.0/24", "$STAMP": "20261111T000000Z"}.items():
        body = body.replace(name, value)
    return json.loads(body)


def reaches(hosts, host):
    return any(host == h or (h.startswith("*.") and host.endswith(h[1:])) for h in hosts)


def test_the_written_config_loads_with_both_profiles_on_their_ports():
    profiles, _, listen, _, _ = load_config(config())
    assert listen == [("172.31.250.1", 3128, "packages"), ("172.31.250.1", 3129, "packages-guarded")]
    assert reaches(profiles["packages"].hosts, "cdn-lfs.hf.co") and reaches(profiles["packages"].hosts, "huggingface.co")


def test_the_guarded_profile_is_packages_less_pypi_and_github():
    profiles, *_ = load_config(config())
    packages, guarded = set(profiles["packages"].hosts), set(profiles["packages-guarded"].hosts)
    assert guarded < packages
    for host in ("pypi.org", "files.pythonhosted.org", "github.com", "api.github.com", "raw.githubusercontent.com",
                 "codeload.github.com", "objects.githubusercontent.com"):
        assert not reaches(guarded, host), host
    assert reaches(guarded, "proxy.golang.org") and reaches(guarded, "index.crates.io")
