"""Run untrusted Python code inside a locked-down, throw-away Docker container."""

from __future__ import annotations

import asyncio
import shutil
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from agentguard.errors import ToolExecutionError
from agentguard.utils import new_id

MAX_OUTPUT_CHARS = 10_000

# (command, stdin, timeout_s) -> (return_code, stdout, stderr, timed_out)
Runner = Callable[[list[str], bytes, float], Awaitable[tuple[int, str, str, bool]]]


@dataclass
class SandboxResult:
    stdout: str
    stderr: str
    exit_code: int


async def _subprocess_runner(cmd: list[str], stdin: bytes, timeout_s: float) -> tuple[int, str, str, bool]:
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(stdin), timeout=timeout_s)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return -1, "", "", True
    return proc.returncode or 0, out.decode(errors="replace"), err.decode(errors="replace"), False


class DockerSandbox:
    """No network, read-only filesystem, no capabilities, CPU/memory/process limits."""

    def __init__(
        self,
        image: str = "python:3.12-slim",
        memory: str = "128m",
        cpus: str = "0.5",
        pids_limit: int = 64,
        runner: Runner | None = None,
    ):
        self.image = image
        self.memory = memory
        self.cpus = cpus
        self.pids_limit = pids_limit
        self._runner = runner or _subprocess_runner

    @staticmethod
    def docker_installed() -> bool:
        return shutil.which("docker") is not None

    def build_command(self, container_name: str) -> list[str]:
        return [
            "docker", "run", "--rm", "-i", "--name", container_name,
            "--network", "none",
            "--memory", self.memory, "--cpus", self.cpus, "--pids-limit", str(self.pids_limit),
            "--read-only", "--tmpfs", "/tmp:size=16m",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--user", "65534:65534",
            self.image, "python", "-I", "-",
        ]

    async def run_python(self, code: str, timeout_s: float = 10.0) -> SandboxResult:
        if self._runner is _subprocess_runner and not self.docker_installed():
            raise ToolExecutionError("Docker is not installed, so the code sandbox is unavailable")
        name = new_id("agentguard-")
        rc, out, err, timed_out = await self._runner(self.build_command(name), code.encode(), timeout_s)
        if timed_out:
            # killing the docker CLI does not stop the container, so remove it explicitly
            await self._runner(["docker", "rm", "-f", name], b"", 10.0)
            raise ToolExecutionError(f"Sandboxed code exceeded the {timeout_s}s time limit")
        if rc == 125:  # docker itself failed (daemon down, image missing, ...)
            raise ToolExecutionError(f"Docker sandbox failed to start: {err.strip()[:300]}")
        return SandboxResult(out[:MAX_OUTPUT_CHARS], err[:MAX_OUTPUT_CHARS], rc)
