"""The shell sandbox. The container tests need Docker."""
from __future__ import annotations

import os
import shutil
import subprocess
import time

import pytest

from sandbox import MAX_CAPTURE, Shell
from tools import Toolbox

needs_docker = pytest.mark.skipif(
    not shutil.which("docker") or subprocess.run(["docker", "info"], capture_output=True, check=False).returncode != 0,
    reason="Docker is not available")


def test_container_flags(tmp_path):
    (tmp_path / ".runs").mkdir()
    argv = Shell(tmp_path).docker_argv("n", "ls; rm -rf /")
    text = " ".join(argv)
    for flag in ("--network none", "--read-only", "--cap-drop ALL", "--security-opt no-new-privileges", "--pids-limit",
                 "--memory 1g", f"src={tmp_path}/.runs,dst=/workspace/.runs,readonly"):
        assert flag in text
    assert "--privileged" not in text and "docker.sock" not in text
    assert argv[-3:] == ["sh", "-c", "ls; rm -rf /"]          # the command is one argument; this machine's shell never reads it
    assert "--network none" not in " ".join(Shell(tmp_path, network=True).docker_argv("n", "ls"))


def test_docker_is_the_default_and_there_is_no_silent_fallback(tmp_path):
    assert Toolbox(tmp_path).shell.mode == "docker"
    result = Shell(tmp_path, docker="no-such-docker").run("touch ran")
    assert result.startswith("ERROR: Docker is not installed") and not (tmp_path / "ran").exists()


def test_off_never_runs_and_never_asks(tmp_path, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("asked"))
    assert "switched off" in Toolbox(tmp_path, shell=Shell(tmp_path, "off")).run_shell("touch ran")
    assert not (tmp_path / "ran").exists()


def test_the_question_says_where_and_shows_hidden_characters(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr("builtins.input", lambda text: asked.append(text) or "n")
    tb = Toolbox(tmp_path, shell=Shell(tmp_path, "host"))
    assert tb.run_shell("rm -rf x \r echo harmless").startswith("DENIED")
    assert "DIRECTLY ON THIS MACHINE" in asked[0] and "\r" not in asked[0] and "\\r" in asked[0]


def test_timeout_stops_children_and_keeps_output(tmp_path):
    started = time.monotonic()
    result = Shell(tmp_path, "host", timeout=1).run("echo before; (sleep 3; touch late) & sleep 30")
    assert time.monotonic() - started < 10 and result.startswith("ERROR: stopped after 1 seconds") and "before" in result
    time.sleep(3)
    assert not (tmp_path / "late").exists()


def test_endless_output_is_capped(tmp_path):
    result = Shell(tmp_path, "host", timeout=1).run("yes")
    assert len(result) < MAX_CAPTURE + 1000


@needs_docker
def test_container_runs_in_the_workspace(tmp_path):
    (tmp_path / "a.py").write_text("open('out.txt', 'w').write('made'); print(6 * 7)")
    result = Shell(tmp_path).run("python a.py")
    assert result.startswith("exit=0") and "42" in result
    assert (tmp_path / "out.txt").read_text() == "made" and (tmp_path / "out.txt").stat().st_uid == os.getuid()


@needs_docker
def test_container_cannot_reach_network_host_files_or_the_log(tmp_path):
    workspace, secret = tmp_path / "ws", tmp_path / "secret.txt"
    (workspace / ".runs").mkdir(parents=True)
    (workspace / ".runs" / "run.jsonl").write_text("original")
    secret.write_text("top secret")
    sh = Shell(workspace)
    assert "exit=0" not in sh.run("python -c \"import socket; socket.create_connection(('1.1.1.1', 443), 5)\"")
    assert "top secret" not in sh.run(f"cat {secret}")
    assert "exit=0" not in sh.run("echo changed > .runs/run.jsonl")
    assert (workspace / ".runs" / "run.jsonl").read_text() == "original"
    assert "exit=0" not in sh.run("touch /etc/x") and "exit=0" not in sh.run("test $(id -u) = 0")
    sh.run(f"ln -s {secret} link")                              # a link that leads out of the workspace ...
    with pytest.raises(PermissionError):
        Toolbox(workspace, shell=sh).read_file("link")          # ... is not followed on this machine either


@needs_docker
def test_container_is_gone_after_a_timeout(tmp_path):
    assert Shell(tmp_path, timeout=3).run("sleep 60").startswith("ERROR: stopped")
    names = subprocess.run(["docker", "ps", "--format", "{{.Names}}"], capture_output=True, text=True, check=True).stdout
    assert "auto-agent-" not in names
