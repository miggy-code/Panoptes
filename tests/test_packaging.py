"""Import weight and packaging promises."""

import subprocess
import sys
from importlib.metadata import requires
from pathlib import Path

from packaging.requirements import Requirement

import panoptes

ROOT = Path(panoptes.__file__).parent


def run(code):
    return subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        cwd=str(ROOT.parent),
    )


def test_importing_the_store_loads_neither_yaml_nor_an_http_client():
    result = run(
        "import sys\n"
        "import panoptes\n"
        "from panoptes import AuditDB, validate_event, SCHEMA_VERSION\n"
        "from panoptes.hooks import ProxyHooks, Reject, Upstream\n"
        "bad = [m for m in ('yaml', 'httpx', 'panoptes.proxy') if m in sys.modules]\n"
        "print(bad)\n"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"


def test_the_policy_engine_and_its_names_are_gone():
    result = run(
        "import importlib.util, panoptes\n"
        "assert importlib.util.find_spec('panoptes.policy') is None\n"
        "assert not hasattr(panoptes, 'PolicyEngine')\n"
        "try:\n    panoptes.Nope\nexcept AttributeError:\n    print('ok')\n"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


def test_http_client_is_an_optional_proxy_dependency():
    dependencies = [Requirement(spec) for spec in requires("panoptes-observe") or ()]

    def installed_for(extra):
        return {
            dep.name
            for dep in dependencies
            if dep.marker is None or dep.marker.evaluate({"extra": extra})
        }

    assert installed_for("") == set()
    assert "httpx" in installed_for("proxy")


def test_a_missing_httpx_gives_an_install_hint():
    code = (
        "import sys\nsys.modules['httpx'] = None\n"
        "from panoptes.cli import main\n"
        "main(['proxy', '--port', '0'])\n"
    )
    result = run(code)
    assert result.returncode == 2
    assert "panoptes-observe[proxy]" in result.stderr


def test_the_hermes_ingest_server_runs_without_the_policy_engine(tmp_path):
    result = run(
        "import sys\n"
        "from panoptes.hermes_ingest import make_server\n"
        f"server = make_server(('127.0.0.1', 0), {str(tmp_path / 'ingest.db')!r})\n"
        "server.server_close()\n"
        "bad = [m for m in ('yaml', 'httpx', 'panoptes.proxy') if m in sys.modules]\n"
        "print(bad)\n"
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"
