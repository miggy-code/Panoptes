"""Hermes installer filesystem safety."""

from __future__ import annotations

import json
import stat
import subprocess
import sys

import pytest

import panoptes.install_hermes_plugin as installer
from panoptes._message_hash import message_hashes


def test_installer_writes_private_files_atomically(tmp_path, monkeypatch):
    plugin_dir = tmp_path / "plugins" / "panoptes"
    monkeypatch.setattr(installer, "get_plugin_dir", lambda: plugin_dir)

    assert installer.install()
    assert stat.S_IMODE(plugin_dir.stat().st_mode) == 0o700
    assert stat.S_IMODE((plugin_dir / "manifest.json").stat().st_mode) == 0o600
    assert stat.S_IMODE((plugin_dir / "plugin.py").stat().st_mode) == 0o600
    assert "authorize_tool_call" not in (plugin_dir / "plugin.py").read_text(
        encoding="utf-8"
    )

    # A repeat install replaces complete files without leaving temporary data.
    assert installer.install()
    assert list(plugin_dir.glob(".*.json.*")) == []
    assert list(plugin_dir.glob(".*.py.*")) == []


def test_installer_rejects_symlink_plugin_directory(tmp_path, monkeypatch):
    target = tmp_path / "target"
    target.mkdir()
    plugin_dir = tmp_path / "panoptes"
    plugin_dir.symlink_to(target, target_is_directory=True)
    monkeypatch.setattr(installer, "get_plugin_dir", lambda: plugin_dir)

    with pytest.raises(RuntimeError, match="symlink"):
        installer.install()
    with pytest.raises(RuntimeError, match="symlink"):
        installer.uninstall()


def test_installer_rejects_symlink_plugin_file(tmp_path, monkeypatch):
    plugin_dir = tmp_path / "panoptes"
    plugin_dir.mkdir()
    target = tmp_path / "outside.py"
    target.write_text("do not replace", encoding="utf-8")
    (plugin_dir / "plugin.py").symlink_to(target)
    monkeypatch.setattr(installer, "get_plugin_dir", lambda: plugin_dir)

    with pytest.raises(RuntimeError, match="symlink"):
        installer.install()
    assert target.read_text(encoding="utf-8") == "do not replace"


def test_manifest_reports_the_installed_version(tmp_path, monkeypatch):
    import json

    from panoptes import __version__

    plugin_dir = tmp_path / "panoptes"
    monkeypatch.setattr(installer, "get_plugin_dir", lambda: plugin_dir)
    assert installer.install()
    manifest = json.loads((plugin_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["version"] == __version__


def test_uninstall_removes_only_installed_files(tmp_path, monkeypatch):
    plugin_dir = tmp_path / "panoptes"
    monkeypatch.setattr(installer, "get_plugin_dir", lambda: plugin_dir)
    assert installer.install()
    (plugin_dir / "notes.txt").write_text("mine", encoding="utf-8")

    assert installer.uninstall()
    assert sorted(p.name for p in plugin_dir.iterdir()) == ["notes.txt"]

    (plugin_dir / "notes.txt").unlink()
    assert installer.install()
    assert installer.uninstall()
    assert not plugin_dir.exists()


def test_installer_writes_current_hermes_plugin_files(tmp_path, monkeypatch):
    plugin_dir = tmp_path / "hermes-home" / "plugins" / "panoptes"
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes-home"))
    assert installer.get_plugin_dir() == plugin_dir
    assert installer.install()
    assert "on_session_start" in (plugin_dir / "plugin.yaml").read_text()
    assert (
        "from .hermes_hooks import register" in (plugin_dir / "__init__.py").read_text()
    )
    for name in ("plugin.yaml", "__init__.py", "hermes_hooks.py"):
        assert stat.S_IMODE((plugin_dir / name).stat().st_mode) == 0o600


def test_installer_rejects_modern_entrypoint_symlink(tmp_path, monkeypatch):
    plugin_dir = tmp_path / "panoptes"
    plugin_dir.mkdir()
    target = tmp_path / "outside"
    target.write_text("unchanged")
    (plugin_dir / "__init__.py").symlink_to(target)
    monkeypatch.setattr(installer, "get_plugin_dir", lambda: plugin_dir)
    with pytest.raises(RuntimeError, match="symlink"):
        installer.install()
    assert target.read_text() == "unchanged"


def test_installed_hooks_run_without_the_panoptes_package(tmp_path, monkeypatch):
    """A sink-mode plugin loads with only the standard library available.

    Its message hashes must match the proxy's, so the two records join.
    """
    plugin_dir = tmp_path / "plugins" / "panoptes"
    monkeypatch.setattr(installer, "get_plugin_dir", lambda: plugin_dir)
    assert installer.install()
    messages = [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "hello"},
    ]
    script = (
        "import json, sys\n"
        f"sys.path.insert(0, {str(plugin_dir.parent)!r})\n"
        "from panoptes.hermes_hooks import request_fingerprint\n"
        "print(json.dumps(request_fingerprint(json.load(sys.stdin))))\n"
    )
    # -S drops site-packages, so the installed panoptes package is out of reach.
    result = subprocess.run(
        [sys.executable, "-I", "-S", "-c", script],
        input=json.dumps({"request_messages": messages}),
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout)["messages"] == message_hashes(messages)
    assert len(message_hashes(messages)) == 1
