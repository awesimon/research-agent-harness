from __future__ import annotations

import base64
import mimetypes
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from app.harness.sandbox import DockerSkillSandbox, ScriptSandbox
from app.models import SkillInfo, ToolExecutionResult


_SKILL_NAME_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


@dataclass(frozen=True, slots=True)
class Skill:
    """A parsed Agent Skills package.

    ``document`` is the complete SKILL.md, including YAML frontmatter. The
    ``instructions`` property contains only the Markdown body so callers can
    choose the appropriate progressive-disclosure level.
    """

    info: SkillInfo
    document: str
    instructions: str
    path: Path

    @property
    def root(self) -> Path:
        return self.path.parent

    @property
    def content(self) -> str:
        """Backward-compatible alias for the Markdown instructions body."""

        return self.instructions


class SkillManager:
    """Load standard Agent Skills and execute scripts through a sandbox."""

    def __init__(
        self,
        root: Path,
        *,
        sandbox: ScriptSandbox | None = None,
        script_timeout_seconds: float = 30.0,
        max_script_output_bytes: int = 30_000,
        max_resource_bytes: int = 1_000_000,
    ):
        if script_timeout_seconds <= 0:
            raise ValueError("script_timeout_seconds must be positive")
        if max_script_output_bytes < 1:
            raise ValueError("max_script_output_bytes must be positive")
        if max_resource_bytes < 1:
            raise ValueError("max_resource_bytes must be positive")
        self.root = root
        self.sandbox = sandbox or DockerSkillSandbox()
        self.script_timeout_seconds = script_timeout_seconds
        self.max_script_output_bytes = max_script_output_bytes
        self.max_resource_bytes = max_resource_bytes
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
            raw_metadata, instructions = text[4:].split("\n---\n", 1)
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
        if not isinstance(description, str) or not description.strip() or len(description) > 1024:
            raise ValueError(f"Skill description must be 1-1024 characters: {path}")

        license_name = metadata.get("license")
        if license_name is not None and not isinstance(license_name, str):
            raise ValueError(f"Skill license must be a string: {path}")

        compatibility = metadata.get("compatibility")
        if compatibility is not None and (
            not isinstance(compatibility, str)
            or not compatibility.strip()
            or len(compatibility) > 500
        ):
            raise ValueError(f"Skill compatibility must be 1-500 characters when present: {path}")

        raw_skill_metadata = metadata.get("metadata") or {}
        if not isinstance(raw_skill_metadata, dict) or not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in raw_skill_metadata.items()
        ):
            raise ValueError(f"Skill metadata must map strings to strings: {path}")

        allowed_tools = SkillManager._parse_allowed_tools(metadata, path)
        scripts = SkillManager._discover_files(path.parent / "scripts", path.parent)
        resources = SkillManager._discover_resources(path.parent)
        info = SkillInfo(
            name=name,
            description=description,
            license=license_name,
            compatibility=compatibility,
            metadata=raw_skill_metadata,
            allowed_tools=allowed_tools,
            scripts=scripts,
            resources=resources,
        )
        return Skill(
            info=info,
            document=text,
            instructions=instructions.strip(),
            path=path,
        )

    @staticmethod
    def _parse_allowed_tools(metadata: dict[str, Any], path: Path) -> str | None:
        """Return the standard space-separated ``allowed-tools`` value.

        A list under the historical ``allowed_tools`` key is accepted as a
        migration aid, but the public model always exposes the standard string.
        """

        if "allowed-tools" in metadata:
            raw = metadata["allowed-tools"]
        elif "allowed_tools" in metadata:
            raw = metadata["allowed_tools"]
        else:
            return None
        if isinstance(raw, str):
            return raw
        if isinstance(raw, list) and all(isinstance(item, str) for item in raw):
            return " ".join(raw)
        raise ValueError(f"Skill allowed-tools must be a space-separated string: {path}")

    @staticmethod
    def _discover_files(directory: Path, skill_root: Path) -> list[str]:
        if not directory.is_dir():
            return []
        resolved_root = directory.resolve()
        discovered: list[str] = []
        for path in sorted(directory.rglob("*")):
            if path.name.startswith(".") or "__pycache__" in path.parts:
                continue
            try:
                resolved = path.resolve(strict=True)
            except FileNotFoundError:
                continue
            if resolved.is_file() and resolved.is_relative_to(resolved_root):
                discovered.append(path.relative_to(skill_root).as_posix())
        return discovered

    @staticmethod
    def _discover_resources(skill_root: Path) -> list[str]:
        resources: list[str] = []
        for path in sorted(skill_root.rglob("*")):
            if path == skill_root / "SKILL.md" or path.name.startswith(".") or "__pycache__" in path.parts:
                continue
            try:
                resolved = path.resolve(strict=True)
            except FileNotFoundError:
                continue
            if resolved.is_file() and resolved.is_relative_to(skill_root.resolve()):
                resources.append(path.relative_to(skill_root).as_posix())
        return resources

    def list(self) -> list[SkillInfo]:
        return [skill.info for skill in self._skills.values()]

    def load(self, name: str) -> Skill:
        try:
            return self._skills[name]
        except KeyError as exc:
            available = ", ".join(sorted(self._skills)) or "none"
            raise KeyError(f"Unknown skill '{name}'. Available skills: {available}") from exc

    def catalog_prompt(self) -> str:
        """Return only the metadata-level catalog used for initial disclosure."""

        if not self._skills:
            return "No skills are installed."
        lines = ["Available skills (load only when relevant with load_skill):"]
        lines.extend(f"- {skill.info.name}: {skill.info.description}" for skill in self._skills.values())
        return "\n".join(lines)

    def _resolve_resource(self, skill: Skill, resource: str) -> tuple[Path, str]:
        requested = Path(resource)
        if requested.is_absolute() or not requested.parts or ".." in requested.parts:
            raise ValueError("Resource path must be relative and must not contain '..'.")
        skill_root = skill.root.resolve(strict=True)
        try:
            candidate = (skill_root / requested).resolve(strict=True)
        except FileNotFoundError as exc:
            raise ValueError(f"Unknown resource '{resource}' for skill '{skill.info.name}'.") from exc
        if not candidate.is_relative_to(skill_root) or not candidate.is_file():
            raise ValueError("Resource must resolve to a file inside the skill directory.")
        return candidate, candidate.relative_to(skill_root).as_posix()

    def read_resource(self, skill_name: str, resource: str) -> ToolExecutionResult:
        try:
            skill = self.load(skill_name)
            path, display_path = self._resolve_resource(skill, resource)
            size = path.stat().st_size
            if size > self.max_resource_bytes:
                return ToolExecutionResult(
                    content=(
                        f"Resource '{skill_name}/{display_path}' is {size} bytes, exceeding "
                        f"the {self.max_resource_bytes}-byte limit."
                    ),
                    is_error=True,
                    metadata={
                        "skill": skill_name,
                        "path": display_path,
                        "reason": "resource_too_large",
                        "bytes": size,
                    },
                )
            data = path.read_bytes()
        except (KeyError, ValueError, OSError) as exc:
            return ToolExecutionResult(
                content=str(exc),
                is_error=True,
                metadata={"skill": skill_name, "path": resource, "reason": "invalid_resource"},
            )

        media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        is_text = media_type.startswith("text/") or media_type in {
            "application/json",
            "application/javascript",
            "application/xml",
            "application/yaml",
        }
        if is_text:
            try:
                content = data.decode("utf-8")
                encoding = "utf-8"
            except UnicodeDecodeError:
                content = base64.b64encode(data).decode("ascii")
                encoding = "base64"
        else:
            content = base64.b64encode(data).decode("ascii")
            encoding = "base64"
        return ToolExecutionResult(
            content=content,
            metadata={
                "skill": skill_name,
                "path": display_path,
                "media_type": media_type,
                "bytes": len(data),
                "encoding": encoding,
            },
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
        except (KeyError, ValueError) as exc:
            return ToolExecutionResult(
                content=str(exc),
                is_error=True,
                metadata={"skill": skill_name, "script": script, "reason": "invalid_script"},
            )

        try:
            result = await self.sandbox.run(
                skill_root=skill.root,
                script_path=script_path,
                arguments=arguments or [],
                stdin=stdin,
                timeout_seconds=self.script_timeout_seconds,
                max_output_bytes=self.max_script_output_bytes,
            )
        except Exception as exc:
            return ToolExecutionResult(
                content=f"Skill sandbox failed closed: {type(exc).__name__}: {exc}",
                is_error=True,
                metadata={
                    "skill": skill_name,
                    "script": display_path,
                    "backend": getattr(self.sandbox, "backend_name", "unknown"),
                    "reason": "sandbox_error",
                },
            )

        stdout = result.stdout.decode("utf-8", errors="replace")
        stderr = result.stderr.decode("utf-8", errors="replace")
        status = "timed out" if result.timed_out else f"exited with code {result.returncode}"
        sections = [f"Skill script '{skill_name}/{display_path}' {status}."]
        if stdout:
            sections.append(f"stdout:\n{stdout}")
        if stderr:
            sections.append(f"stderr:\n{stderr}")
        if result.stdout_truncated or result.stderr_truncated:
            sections.append("Output was truncated by the harness limit.")
        return ToolExecutionResult(
            content="\n\n".join(sections),
            is_error=result.timed_out or result.returncode != 0 or result.reason == "sandbox_unavailable",
            metadata={
                "skill": skill_name,
                "script": display_path,
                "backend": result.backend,
                "reason": result.reason,
                "returncode": result.returncode,
                "timed_out": result.timed_out,
                "stdout_bytes": result.stdout_bytes,
                "stderr_bytes": result.stderr_bytes,
                "stdout_truncated": result.stdout_truncated,
                "stderr_truncated": result.stderr_truncated,
            },
        )
