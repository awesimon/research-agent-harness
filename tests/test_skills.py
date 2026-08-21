from pathlib import Path

from app.harness.skills import SkillManager


def test_skill_progressive_disclosure(tmp_path: Path) -> None:
    skill_dir = tmp_path / "demo"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        """---
name: demo
description: A test research workflow.
allowed_tools:
  - search
---
# Instructions

Always inspect evidence.
""",
        encoding="utf-8",
    )

    manager = SkillManager(tmp_path)
    assert manager.list()[0].name == "demo"
    assert "A test research workflow" in manager.catalog_prompt()
    assert "Always inspect evidence" not in manager.catalog_prompt()
    assert "Always inspect evidence" in manager.load("demo").content

