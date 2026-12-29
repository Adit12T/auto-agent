"""Where run_shell commands run: in a locked Docker container (default), on this machine, or nowhere.

The model writes the command, and a web page or document can influence the model. In the container a command has no
network, no access to files outside the workspace, no privileges, and limits on memory, CPU, processes and time.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import threading
import uuid
from pathlib import Path

DEFAULT_IMAGE = "python:3.12-slim"
MAX_CAPTURE = 200_000  # bytes kept per stream; the rest is read and dropped, so output cannot fill the memory
MODES = ("docker", "host", "off")


class Shell:
    def __init__(self, workspace: Path, mode: str = "docker", image: str = DEFAULT_IMAGE, network: bool = False,
                 timeout: int = 120, docker: str = "docker"):
        if mode not in MODES:
            raise ValueError(f"shell mode must be one of {', '.join(MODES)}")
        self.workspace, self.mode, self.image = workspace, mode, image
        self.network, self.timeout, self.docker = network, timeout, docker

    @property
    def where(self) -> str:
        """For the question to the user, so that they know what they allow."""
        if self.mode == "docker":
            return "in a container " + ("WITH network" if self.network else "without network")
        return "DIRECTLY ON THIS MACHINE"

    def docker_argv(self, name: str, command: str) -> list[str]:
        mount = str(self.workspace)
        if "," in mount or '"' in mount:
            raise ValueError("the workspace path must not contain a comma or a quote")
        argv = [self.docker, "run", "--rm", "--name", name, "--init",
                "--mount", f"type=bind,src={mount},dst=/workspace",
                "--read-only", "--tmpfs", "/tmp:rw,size=256m,mode=1777",
                "--memory", "1g", "--memory-swap", "1g", "--cpus", "2", "--pids-limit", "256",
                "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                "--workdir", "/workspace", "--env", "HOME=/tmp", "--env", "PYTHONDONTWRITEBYTECODE=1"]
        logs = self.workspace / ".runs"
        if logs.is_dir():  # a command must not change the log that shows what it did
            argv += ["--mount", f"type=bind,src={logs},dst=/workspace/.runs,readonly"]
        # Never root. On Linux and macOS it is your own user, so files in the workspace belong to you.
        # Windows has no user ids; there Docker Desktop lets any container user write to the mounted folder.
        uid, gid = (os.getuid(), os.getgid()) if hasattr(os, "getuid") else (0, 0)
        argv += ["--user", f"{uid or 65534}:{gid or 65534}"]
        if not self.network:
            argv += ["--network", "none"]
        return [*argv, self.image, "sh", "-c", command]

    def prepare(self) -> str | None:
        """Call once at the start. Downloads the image if it is missing, because the time limit of a command is too
        short for that. Returns what is wrong, or None."""
        if self.mode != "docker":
            return None
        if not shutil.which(self.docker):
            return "Docker is not installed. Get it from https://docs.docker.com/get-started/get-docker/"
        try:
            if subprocess.run([self.docker, "info"], capture_output=True, timeout=30, check=False).returncode != 0:
                return "Docker is installed but does not run. Start Docker Desktop (or the Docker service)"
            known = subprocess.run([self.docker, "image", "inspect", self.image], capture_output=True, timeout=30, check=False)
            if known.returncode != 0:
                print(f"Downloading the container image {self.image} (first run only) ...", flush=True)
                if subprocess.run([self.docker, "pull", "--quiet", self.image], timeout=900, check=False).returncode != 0:
                    return f"cannot download the image {self.image}"
        except (OSError, subprocess.TimeoutExpired) as e:
            return f"Docker does not answer ({type(e).__name__})"
        return None

    def run(self, command: str) -> str:
        if self.mode == "off":
            return "ERROR: shell commands are switched off. Use the other tools."
        if self.mode == "host":
            return self._execute(command, shell=True)
        if not shutil.which(self.docker):
            return ("ERROR: Docker is not installed, so the command did not run. Use the other tools. "
                    "(The user can install Docker, or allow commands on this machine with --shell host.)")
        name = f"auto-agent-{uuid.uuid4().hex[:12]}"
        return self._execute(self.docker_argv(name, command), container=name)

    def _execute(self, command: str | list[str], shell: bool = False, container: str | None = None) -> str:
        proc = subprocess.Popen(command, shell=shell, cwd=self.workspace, stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)
        kept = {"stdout": bytearray(), "stderr": bytearray()}
        readers = [threading.Thread(target=_read, args=(getattr(proc, key), kept[key]), daemon=True) for key in kept]
        for r in readers:
            r.start()
        timed_out = False
        try:
            proc.wait(timeout=self.timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            if proc.poll() is None:
                self._stop(proc, container)
        for r in readers:
            r.join(timeout=5)
        out, err = (bytes(b).decode("utf-8", errors="replace") for b in kept.values())
        head = f"ERROR: stopped after {self.timeout} seconds" if timed_out else f"exit={proc.returncode}"
        return f"{head}\nstdout:\n{out}\nstderr:\n{err}"

    def _stop(self, proc: subprocess.Popen, container: str | None) -> None:
        if container:  # ending the docker client alone leaves the container running
            subprocess.run([self.docker, "kill", container], capture_output=True, timeout=30, check=False)
        if hasattr(os, "killpg"):  # the whole group, so children of the shell stop too
            try:
                os.killpg(proc.pid, 9)
            except ProcessLookupError:
                pass
        else:
            proc.kill()
        proc.wait()


def _read(stream, into: bytearray) -> None:
    while chunk := stream.read1(65536):
        into += chunk[: max(0, MAX_CAPTURE - len(into))]
