from __future__ import annotations

import asyncio
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from uuid import uuid4


@dataclass(frozen=True, slots=True)
class SandboxResult:
    returncode: int | None
    stdout: bytes = b""
    stderr: bytes = b""
    stdout_bytes: int = 0
    stderr_bytes: int = 0
    stdout_truncated: bool = False
    stderr_truncated: bool = False
    timed_out: bool = False
    reason: str = "completed"
    backend: str = "unknown"


class ScriptSandbox(Protocol):
    """Isolation boundary used to execute Agent Skill scripts."""

    async def run(
        self,
        *,
        skill_root: Path,
        script_path: Path,
        arguments: list[str],
        stdin: str | None,
        timeout_seconds: float,
        max_output_bytes: int,
    ) -> SandboxResult: ...


@dataclass(frozen=True, slots=True)
class DockerSandboxConfig:
    image: str = "agentic-rag-skill-sandbox:latest"
    memory_mb: int = 256
    cpus: float = 1.0
    pids_limit: int = 64
    tmpfs_mb: int = 64
    network_enabled: bool = False


class DockerSkillSandbox:
    """Fail-closed OCI sandbox for untrusted Agent Skill scripts.

    The skill directory is mounted read-only, networking is disabled by
    default, Linux capabilities are dropped, no host environment is forwarded,
    and a fresh container is removed after every execution.
    """

    backend_name = "docker"

    def __init__(self, config: DockerSandboxConfig | None = None) -> None:
        self.config = config or DockerSandboxConfig()

    async def run(
        self,
        *,
        skill_root: Path,
        script_path: Path,
        arguments: list[str],
        stdin: str | None,
        timeout_seconds: float,
        max_output_bytes: int,
    ) -> SandboxResult:
        docker = shutil.which("docker")
        if docker is None:
            message = b"Docker is not installed; refusing to run a skill script on the host."
            return SandboxResult(
                returncode=None,
                stderr=message,
                stderr_bytes=len(message),
                reason="sandbox_unavailable",
                backend=self.backend_name,
            )

        root = skill_root.resolve(strict=True)
        resolved_script = script_path.resolve(strict=True)
        relative_script = resolved_script.relative_to(root).as_posix()
        container_script = f"/skill/{relative_script}"
        runtime_command = self._container_command(
            resolved_script, container_script, arguments
        )
        container_name = f"agent-skill-{uuid4().hex}"
        network = "bridge" if self.config.network_enabled else "none"
        command = [
            docker,
            "run",
            "--rm",
            "--init",
            "--name",
            container_name,
            "--network",
            network,
            "--read-only",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--pids-limit",
            str(self.config.pids_limit),
            "--memory",
            f"{self.config.memory_mb}m",
            "--cpus",
            str(self.config.cpus),
            "--tmpfs",
            f"/tmp:rw,noexec,nosuid,nodev,size={self.config.tmpfs_mb}m",
            "--user",
            "65534:65534",
            "--mount",
            f"type=bind,src={root},dst=/skill,readonly",
            "--workdir",
            "/skill",
            self.config.image,
            *runtime_command,
        ]
        result = await _run_process(
            command,
            cwd=None,
            stdin=stdin,
            timeout_seconds=timeout_seconds,
            max_output_bytes=max_output_bytes,
            env=self._docker_client_environment(),
            backend=self.backend_name,
        )
        if result.timed_out:
            await self._force_remove(docker, container_name)
        if result.returncode == 125:
            return SandboxResult(
                returncode=result.returncode,
                stdout=result.stdout,
                stderr=result.stderr,
                stdout_bytes=result.stdout_bytes,
                stderr_bytes=result.stderr_bytes,
                stdout_truncated=result.stdout_truncated,
                stderr_truncated=result.stderr_truncated,
                reason="sandbox_unavailable",
                backend=self.backend_name,
            )
        return result

    @staticmethod
    def _container_command(
        script_path: Path, container_script: str, arguments: list[str]
    ) -> list[str]:
        suffix = script_path.suffix.lower()
        if suffix == ".py":
            return ["python3", container_script, *arguments]
        if suffix == ".sh":
            return ["sh", container_script, *arguments]
        if suffix == ".bash":
            return ["bash", container_script, *arguments]
        if suffix in {".js", ".mjs", ".cjs"}:
            return ["node", container_script, *arguments]
        if os.access(script_path, os.X_OK):
            return [container_script, *arguments]
        raise ValueError(
            f"Script '{script_path.name}' is not executable and has no supported .py, .sh, .bash, or .js extension."
        )

    @staticmethod
    def _docker_client_environment() -> dict[str, str]:
        # This environment is consumed by the Docker CLI only. No -e/--env
        # flags are passed, so none of it reaches the skill container.
        allowed = ("DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CERT_PATH", "DOCKER_TLS_VERIFY")
        env = {key: os.environ[key] for key in allowed if key in os.environ}
        env["PATH"] = os.environ.get("PATH", os.defpath)
        return env

    @staticmethod
    async def _force_remove(docker: str, container_name: str) -> None:
        process = await asyncio.create_subprocess_exec(
            docker,
            "rm",
            "-f",
            container_name,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            await asyncio.wait_for(process.wait(), timeout=5)
        except TimeoutError:
            process.kill()
            await process.wait()


class UnsafeLocalSkillSandbox:
    """Explicit development-only backend with no OS isolation.

    This backend exists for local development and unit tests. It must never be
    selected implicitly when the secure backend is unavailable.
    """

    backend_name = "unsafe-local"

    async def run(
        self,
        *,
        skill_root: Path,
        script_path: Path,
        arguments: list[str],
        stdin: str | None,
        timeout_seconds: float,
        max_output_bytes: int,
    ) -> SandboxResult:
        command = self._local_command(script_path, arguments)
        return await _run_process(
            command,
            cwd=skill_root,
            stdin=stdin,
            timeout_seconds=timeout_seconds,
            max_output_bytes=max_output_bytes,
            env=None,
            backend=self.backend_name,
        )

    @staticmethod
    def _local_command(script_path: Path, arguments: list[str]) -> list[str]:
        suffix = script_path.suffix.lower()
        if suffix == ".py":
            return [sys.executable, str(script_path), *arguments]
        if suffix in {".sh", ".bash"}:
            shell = shutil.which("bash") if suffix == ".bash" else shutil.which("sh")
            if shell is None:
                raise ValueError(f"No interpreter is available for {script_path.name}.")
            return [shell, str(script_path), *arguments]
        if suffix in {".js", ".mjs", ".cjs"}:
            node = shutil.which("node")
            if node is None:
                raise ValueError(f"Node.js is required to run {script_path.name}.")
            return [node, str(script_path), *arguments]
        if os.access(script_path, os.X_OK):
            return [str(script_path), *arguments]
        raise ValueError(
            f"Script '{script_path.name}' is not executable and has no supported .py, .sh, .bash, or .js extension."
        )


async def _read_limited(
    stream: asyncio.StreamReader | None, max_output_bytes: int
) -> tuple[bytes, int, bool]:
    if stream is None:
        return b"", 0, False
    kept = bytearray()
    total = 0
    while chunk := await stream.read(8192):
        total += len(chunk)
        remaining = max_output_bytes - len(kept)
        if remaining > 0:
            kept.extend(chunk[:remaining])
    return bytes(kept), total, total > len(kept)


async def _run_process(
    command: list[str],
    *,
    cwd: Path | None,
    stdin: str | None,
    timeout_seconds: float,
    max_output_bytes: int,
    env: dict[str, str] | None,
    backend: str,
) -> SandboxResult:
    process = await asyncio.create_subprocess_exec(
        *command,
        cwd=cwd,
        env=env,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout_task = asyncio.create_task(_read_limited(process.stdout, max_output_bytes))
    stderr_task = asyncio.create_task(_read_limited(process.stderr, max_output_bytes))
    assert process.stdin is not None
    timed_out = False
    try:
        if stdin is not None:
            process.stdin.write(stdin.encode("utf-8"))
            await process.stdin.drain()
        process.stdin.close()
        await process.stdin.wait_closed()
        await asyncio.wait_for(process.wait(), timeout=timeout_seconds)
    except TimeoutError:
        timed_out = True
        if process.returncode is None:
            process.kill()
        await process.wait()
    except asyncio.CancelledError:
        if process.returncode is None:
            process.kill()
        await process.wait()
        await asyncio.gather(stdout_task, stderr_task, return_exceptions=True)
        raise

    stdout, stderr = await asyncio.gather(stdout_task, stderr_task)
    reason = "timeout" if timed_out else ("nonzero_exit" if process.returncode else "completed")
    return SandboxResult(
        returncode=process.returncode,
        stdout=stdout[0],
        stderr=stderr[0],
        stdout_bytes=stdout[1],
        stderr_bytes=stderr[1],
        stdout_truncated=stdout[2],
        stderr_truncated=stderr[2],
        timed_out=timed_out,
        reason=reason,
        backend=backend,
    )
