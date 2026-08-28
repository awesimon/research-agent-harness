from __future__ import annotations

import asyncio
import os
import re
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from app.models import SkillInfo, ToolExecutionResult


_SKILL_NAME_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


@dataclass(frozen=True, slots=True)
class Skill:
    info: SkillInfo
    content: str
    path: Path

    @property
    def root(self) -> Path:
        return self.path.parent


class SkillManager:
    """Load Agent Skills packages and execute their declared scripts on demand."""

    def __init__(
        self,
        root: Path,
        *,
        script_timeout_seconds: float = 30.0,
        max_script_output_bytes: int = 30_000,
    ):
        self.root = root
        self.script_timeout_seconds = script_timeout_seconds
        self.max_script_output_bytes = max_script_output_bytes
        self._skills: dict[str, Skill] = {}
        self.reload()

    def reload(self) -> None:
        skills: dict[str, Skill] = {}
        if not self.root.exists():
            self._skills = skills
            return
        for path in sorted(self.root.glob("*/SKILL.md")):
            skill = self._parse(path)
            if skill.info.name in skills:
                raise ValueError(f"Duplicate skill name: {skill.info.name}")
            skills[skill.info.name] = skill
        self._skills = skills

    @staticmethod
    def _parse(path: Path) -> Skill:
        text = path.read_text(encoding="utf-8")
        if not text.startswith("---\n"):
            raise ValueError(f"Skill has no YAML frontmatter: {path}")
        try:
            raw_metadata, content = text[4:].split("\n---\n", 1)
        except ValueError as exc:
            raise ValueError(f"Skill frontmatter is not closed: {path}") from exc
        metadata = yaml.safe_load(raw_metadata) or {}
        if not isinstance(metadata, dict):
            raise ValueError(f"Skill frontmatter must be a mapping: {path}")

        name = metadata.get("name")
        if not isinstance(name, str) or not _SKILL_NAME_RE.fullmatch(name) or len(name) > 64:
            raise ValueError(
                f"Skill name must be 1-64 lowercase letters, numbers, or single hyphens: {path}"
            )
        if name != path.parent.name:
            raise ValueError(f"Skill name '{name}' must match parent directory '{path.parent.name}'")

        description = metadata.get("description")
        if not isinstance(description, str) or not description or len(description) > 1024:
            raise ValueError(f"Skill description must be 1-1024 characters: {path}")

        license_name = metadata.get("license")
        if license_name is not None and not isinstance(license_name, str):
            raise ValueError(f"Skill license must be a string: {path}")

        compatibility = metadata.get("compatibility")
        if compatibility is not None and (
            not isinstance(compatibility, str) or len(compatibility) > 500
        ):
            raise ValueError(f"Skill compatibility must be a string of at most 500 characters: {path}")

        raw_skill_metadata = metadata.get("metadata") or {}
        if not isinstance(raw_skill_metadata, dict) or not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in raw_skill_metadata.items()
        ):
            raise ValueError(f"Skill metadata must map strings to strings: {path}")

        allowed_tools = SkillManager._parse_allowed_tools(metadata, path)
        scripts = SkillManager._discover_scripts(path.parent)
        info = SkillInfo(
            name=name,
            description=description,
            license=license_name,
            compatibility=compatibility,
            metadata=raw_skill_metadata,
            allowed_tools=allowed_tools,
            scripts=scripts,
        )
        return Skill(info=info, content=content.strip(), path=path)

    @staticmethod
    def _parse_allowed_tools(metadata: dict[str, Any], path: Path) -> list[str]:
        # ``allowed-tools`` is the Agent Skills field. Keep accepting the
        # historical underscore/list form so existing local skills still load.
        raw = metadata.get("allowed-tools")
        if raw is None:
            raw = metadata.get("allowed_tools") or []
        if isinstance(raw, str):
            return raw.split()
        if isinstance(raw, list) and all(isinstance(item, str) for item in raw):
            return raw
        raise ValueError(f"Skill allowed-tools must be a space-separated string: {path}")

    @staticmethod
    def _discover_scripts(skill_root: Path) -> list[str]:
        scripts_root = skill_root / "scripts"
        if not scripts_root.is_dir():
            return []
        resolved_root = scripts_root.resolve()
        discovered: list[str] = []
        for path in sorted(scripts_root.rglob("*")):
            if "__pycache__" in path.parts or path.name.startswith("."):
                continue
            try:
                resolved = path.resolve(strict=True)
            except FileNotFoundError:
                continue
            if resolved.is_file() and resolved.is_relative_to(resolved_root):
                discovered.append(path.relative_to(skill_root).as_posix())
        return discovered

    def list(self) -> list[SkillInfo]:
        return [skill.info for skill in self._skills.values()]

    def load(self, name: str) -> Skill:
        try:
            return self._skills[name]
        except KeyError as exc:
            available = ", ".join(sorted(self._skills)) or "none"
            raise KeyError(f"Unknown skill '{name}'. Available skills: {available}") from exc

    def catalog_prompt(self) -> str:
        if not self._skills:
            return "No skills are installed."
        lines = ["Available skills (load only when relevant with load_skill):"]
        for skill in self._skills.values():
            tools = f"; tools: {', '.join(skill.info.allowed_tools)}" if skill.info.allowed_tools else ""
            scripts = f"; scripts: {len(skill.info.scripts)}" if skill.info.scripts else ""
            lines.append(f"- {skill.info.name}: {skill.info.description}{tools}{scripts}")
        return "\n".join(lines)

    async def run_script(
        self,
        skill_name: str,
        script: str,
        *,
        arguments: list[str] | None = None,
        stdin: str | None = None,
    ) -> ToolExecutionResult:
        try:
            skill = self.load(skill_name)
            script_path, display_path = self._resolve_script(skill, script)
            command = self._script_command(script_path, arguments or [])
        except (KeyError, ValueError) as exc:
            return ToolExecutionResult(
                content=str(exc),
                is_error=True,
                metadata={"skill": skill_name, "script": script, "reason": "invalid_script"},
            )

        process = await asyncio.create_subprocess_exec(
            *command,
            cwd=skill.root,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_task = asyncio.create_task(self._read_limited(process.stdout))
        stderr_task = asyncio.create_task(self._read_limited(process.stderr))
        assert process.stdin is not None
        try:
            if stdin is not None:
                process.stdin.write(stdin.encode("utf-8"))
                await process.stdin.drain()
            process.stdin.close()
            await process.stdin.wait_closed()
            await asyncio.wait_for(process.wait(), timeout=self.script_timeout_seconds)
        except TimeoutError:
            await self._kill_process(process)
            stdout, stderr = await asyncio.gather(stdout_task, stderr_task)
            return self._script_result(
                skill_name,
                display_path,
                process.returncode,
                stdout,
                stderr,
                timed_out=True,
            )
        except asyncio.CancelledError:
            await self._kill_process(process)
            await asyncio.gather(stdout_task, stderr_task, return_exceptions=True)
            raise

        stdout, stderr = await asyncio.gather(stdout_task, stderr_task)
        return self._script_result(
            skill_name,
            display_path,
            process.returncode,
            stdout,
            stderr,
            timed_out=False,
        )

    @staticmethod
    def _resolve_script(skill: Skill, script: str) -> tuple[Path, str]:
        requested = Path(script)
        if requested.is_absolute() or not requested.parts or ".." in requested.parts:
            raise ValueError("Script must be a relative path inside the skill's scripts/ directory.")
        if requested.parts[0] == "scripts":
            requested = Path(*requested.parts[1:])
        if not requested.parts:
            raise ValueError("Script path must name a file inside scripts/.")

        scripts_root = (skill.root / "scripts").resolve()
        if not scripts_root.is_dir():
            raise ValueError(f"Skill '{skill.info.name}' has no scripts/ directory.")
        try:
            candidate = (scripts_root / requested).resolve(strict=True)
        except FileNotFoundError as exc:
            raise ValueError(f"Unknown script '{script}' for skill '{skill.info.name}'.") from exc
        if not candidate.is_relative_to(scripts_root) or not candidate.is_file():
            raise ValueError("Script must resolve to a file inside the skill's scripts/ directory.")
        return candidate, candidate.relative_to(skill.root.resolve()).as_posix()

    @staticmethod
    def _script_command(script_path: Path, arguments: list[str]) -> list[str]:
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
            f"Script '{script_path.name}' is not executable and has no supported .py, .sh, or .js extension."
        )

    async def _read_limited(
        self, stream: asyncio.StreamReader | None
    ) -> tuple[bytes, int, bool]:
        if stream is None:
            return b"", 0, False
        kept = bytearray()
        total = 0
        while chunk := await stream.read(8192):
            total += len(chunk)
            remaining = self.max_script_output_bytes - len(kept)
            if remaining > 0:
                kept.extend(chunk[:remaining])
        return bytes(kept), total, total > len(kept)

    @staticmethod
    async def _kill_process(process: asyncio.subprocess.Process) -> None:
        if process.returncode is None:
            process.kill()
        await process.wait()

    @staticmethod
    def _script_result(
        skill_name: str,
        script: str,
        returncode: int | None,
        stdout: tuple[bytes, int, bool],
        stderr: tuple[bytes, int, bool],
        *,
        timed_out: bool,
    ) -> ToolExecutionResult:
        stdout_bytes, stdout_size, stdout_truncated = stdout
        stderr_bytes, stderr_size, stderr_truncated = stderr
        stdout_text = stdout_bytes.decode("utf-8", errors="replace")
        stderr_text = stderr_bytes.decode("utf-8", errors="replace")
        status = (
            "timed out"
            if timed_out
            else f"exited with code {returncode if returncode is not None else 'unknown'}"
        )
        sections = [f"Skill script '{skill_name}/{script}' {status}."]
        if stdout_text:
            sections.append(f"stdout:\n{stdout_text}")
        if stderr_text:
            sections.append(f"stderr:\n{stderr_text}")
        if stdout_truncated or stderr_truncated:
            sections.append("Output was truncated by the harness limit.")
        return ToolExecutionResult(
            content="\n\n".join(sections),
            is_error=timed_out or returncode != 0,
            metadata={
                "skill": skill_name,
                "script": script,
                "returncode": returncode,
                "timed_out": timed_out,
                "stdout_bytes": stdout_size,
                "stderr_bytes": stderr_size,
                "stdout_truncated": stdout_truncated,
                "stderr_truncated": stderr_truncated,
                "reason": "timeout" if timed_out else ("nonzero_exit" if returncode else "completed"),
            },
        )
