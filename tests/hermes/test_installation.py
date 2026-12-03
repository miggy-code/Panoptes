"""Hermes installer filesystem safety."""

from __future__ import annotations

import json
import stat
import subprocess
import sys
import threading

import httpx
import pytest

import panoptes.install_hermes_plugin as installer
from panoptes.db import AuditDB
from panoptes.hermes_ingest import make_server
from panoptes.proxy import ProxyServer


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


def test_installed_hermes_hook_hashes_match_persisted_proxy_request(
    tmp_path, monkeypatch, upstream
):
    plugin_dir = tmp_path / "plugins" / "panoptes"
    monkeypatch.setattr(installer, "get_plugin_dir", lambda: plugin_dir)
    assert installer.install()

    messages = [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "hello"},
    ]
    changed = [messages[0], {"role": "user", "content": "goodbye"}]
    db_path = tmp_path / "audit.db"
    journal = tmp_path / "hermes.jsonl"
    sink = make_server(("127.0.0.1", 0), db_path, journal)
    thread = threading.Thread(target=sink.serve_forever, daemon=True)
    thread.start()
    monkeypatch.setenv(
        "PANOPTES_HERMES_SINK", f"http://127.0.0.1:{sink.server_port}/lifecycle"
    )

    script = f"""
import json, sys
sys.path.insert(0, {str(plugin_dir.parent)!r})
from panoptes import register

class Context:
    hooks = {{}}

    def register_hook(self, name, callback):
        self.hooks[name] = callback

ctx = Context()
register(ctx)
ctx.hooks["pre_api_request"](session_id="hermes", request_messages=json.load(sys.stdin))
"""
    try:
        # The installed plugin runs with only the standard library available.
        subprocess.run(
            [sys.executable, "-I", "-S", "-c", script],
            input=json.dumps(messages),
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    finally:
        sink.shutdown()
        thread.join()
        sink.server_close()

    upstream.mode = "raw"
    upstream.raw = (
        200,
        [("Content-Type", "application/json")],
        json.dumps(
            {
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "model": "gpt-test",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "response"},
                        "finish_reason": "stop",
                    }
                ],
            }
        ).encode(),
    )
    proxy = ProxyServer(port=0, db_path=str(db_path))
    try:
        url = f"http://127.0.0.1:{proxy.start()}/v1/chat/completions"
        with httpx.Client(trust_env=False, timeout=5) as client:
            assert (
                client.post(
                    url, json=dict(model="gpt-test", messages=messages)
                ).status_code
                == 200
            )
            assert (
                client.post(
                    url, json=dict(model="gpt-test", messages=changed)
                ).status_code
                == 200
            )
    finally:
        proxy.stop()

    hook = json.loads(journal.read_text())
    assert hook["hook"] == "pre_api_request"
    hermes_hashes = hook["data"]["messages"]
    assert len(hermes_hashes) == 1 and len(hermes_hashes[0]) == 16
    db = AuditDB.open_readonly(str(db_path))
    try:
        original, modified = db.iter_events(event_type="model_request")
    finally:
        db.close()
    assert original["action"]["message_hashes"] == hermes_hashes
    assert modified["action"]["message_hashes"] != hermes_hashes
    assert len(modified["action"]["message_hashes"]) == 1
