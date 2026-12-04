"""Run docs/investigating-a-session.md against the installed wheel."""

import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

DOC = Path(__file__).with_name("investigating-a-session.md")
BIN = Path(sys.executable).with_name("panoptes")


def wait_for_url(process, log, pattern):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        output = log.read_text()
        match = re.search(pattern, output)
        if match:
            return match[1]
        assert process.poll() is None, output
        time.sleep(0.02)
    raise AssertionError(f"Listener did not start: {log.read_text()}")


def test_investigate_a_session_from_the_installed_cli(tmp_path):
    doc = DOC.read_text()
    upstream_code = re.search(r"```python\n(.*?)\n```", doc, re.S)[1]
    # Let the OS allocate the port and report it before serving requests.
    source, bind = upstream_code.rsplit("\nHTTPServer", 1)
    upstream_script = tmp_path / "fake_upstream.py"
    upstream_script.write_text(
        source
        + "\nserver = HTTPServer"
        + bind.removesuffix(".serve_forever()")
        + '\nprint(f"http://127.0.0.1:{server.server_port}", flush=True)\n'
        + "server.serve_forever()\n"
    )
    upstream_log = tmp_path / "upstream.log"
    proxy_log = tmp_path / "proxy.log"
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)

    def cli(*args):
        return subprocess.check_output(
            [BIN, *args, "--db-path", "demo.db"],
            cwd=tmp_path,
            env=env,
            text=True,
            timeout=10,
        )

    with upstream_log.open("w") as output:
        upstream = subprocess.Popen(
            [sys.executable, "-I", upstream_script, "0"],
            cwd=tmp_path,
            stdout=output,
            stderr=subprocess.STDOUT,
        )
    try:
        origin = wait_for_url(upstream, upstream_log, r"(http://127\.0\.0\.1:\d+)")
        with proxy_log.open("w") as output:
            proxy = subprocess.Popen(
                [BIN, "proxy", "--port", "0", "--db-path", "demo.db"],
                cwd=tmp_path,
                env=dict(env, PYTHONUNBUFFERED="1", PANOPTES_UPSTREAM_ANTHROPIC=origin),
                stdout=output,
                stderr=subprocess.STDOUT,
            )
        try:
            url = wait_for_url(
                proxy, proxy_log, r"running on (http://127\.0\.0\.1:\d+)"
            )
            first, second = re.findall(r"```bash\n(curl .*?)\n```", doc, re.S)
            for command in (first, second):
                args = shlex.split(command.replace("\\\n", ""))
                subprocess.run(
                    [
                        *args[:1],
                        "--fail",
                        "--show-error",
                        "--noproxy",
                        "*",
                        *[
                            arg.replace("http://127.0.0.1:8091", url)
                            for arg in args[1:]
                        ],
                    ],
                    cwd=tmp_path,
                    check=True,
                    timeout=10,
                    capture_output=True,
                )
        finally:
            if proxy.poll() is None:
                proxy.send_signal(signal.SIGINT)
            try:
                proxy.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proxy.kill()
                proxy.wait()
                raise
        assert proxy.returncode == 0, proxy_log.read_text()
    finally:
        upstream.terminate()
        upstream.wait(timeout=10)

    status = cli("status")
    assert "Total events: 7" in status
    timeline = json.loads(cli("session", "demo-session", "--json"))
    assert timeline["selected_count"] == timeline["matching_count"] == 7
    assert timeline["partial"] is False
    events = timeline["events"]
    assert [e["event_type"] for e in events] == [
        "model_request",
        "model_response",
        "tool_call",
        "model_request",
        "tool_result",
        "model_response",
        "tool_call",
    ]
    first_id, second_id = (events[i]["attributes"]["exchange_id"] for i in (0, 3))
    assert first_id != second_id
    assert [e["attributes"]["exchange_id"] for e in events] == [first_id] * 3 + [
        second_id
    ] * 4
    first_run = events[0]["agent"]["run_id"]
    second_run = events[3]["agent"]["run_id"]
    assert first_run and second_run and first_run != second_run
    assert [e["agent"]["run_id"] for e in events] == [first_run] * 3 + [second_run] * 4
    proposal, result, repeated = events[2], events[4], events[6]
    assert proposal["event_id"] != repeated["event_id"]
    assert (
        proposal["action"]["call_id"]
        == repeated["action"]["call_id"]
        == result["action"]["call_id"]
        == "toolu_demo1"
    )
    assert proposal["outcome"]["status"] == repeated["outcome"]["status"] == "pending"
    evidence = cli("evidence", result["event_id"])
    assert "(5 steps)" in evidence
    assert "execution=client-reported" in evidence
    assert "api-7d9f 1/1 Running" in evidence
    assert evidence.count("tool_call") == 2
    report = json.loads(cli("verify"))
    assert report["valid"] is True and report["chain"] == "intact"

    checkpoint = tmp_path / "checkpoint.json"
    checkpoint.write_text(cli("checkpoint"))
    checked = json.loads(cli("verify", "--checkpoint", checkpoint))
    assert checked["valid"] is True and checked["appended_events"] == 0
