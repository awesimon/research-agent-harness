from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from app.models import SkillInfo


@dataclass(frozen=True, slots=True)
class Skill:
    info: SkillInfo
    content: str
    path: Path


class SkillManager:
    """Loads SKILL.md packages with progressive disclosure."""

    def __init__(self, root: Path):
        self.root = root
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
        info = SkillInfo(
            name=metadata.get("name", path.parent.name),
            description=metadata.get("description", ""),
            allowed_tools=metadata.get("allowed_tools") or [],
        )
        if not info.description:
            raise ValueError(f"Skill description is required: {path}")
        return Skill(info=info, content=content.strip(), path=path)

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
            lines.append(f"- {skill.info.name}: {skill.info.description}{tools}")
        return "\n".join(lines)

