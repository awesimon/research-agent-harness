import asyncio
import shutil
from pathlib import Path

import pytest

from app.harness.skills import SkillManager


def write_skill(root: Path, *, frontmatter: str = "") -> Path:
    skill_dir = root / "demo"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        f"""---
name: demo
description: A test research workflow.
{frontmatter}---
# Instructions

Always inspect evidence.
""",
        encoding="utf-8",
    )
    return skill_dir


def test_skill_progressive_disclosure_and_standard_metadata(tmp_path: Path) -> None:
    skill_dir = write_skill(
        tmp_path,
        frontmatter="""license: Apache-2.0
compatibility: Requires Python 3.
metadata:
  author: example
  version: "1.0"
allowed-tools: search fetch
""",
    )
    scripts = skill_dir / "scripts"
    scripts.mkdir()
    (scripts / "echo.py").write_text("print('ok')\n", encoding="utf-8")

    manager = SkillManager(tmp_path)
    info = manager.list()[0]
    assert info.name == "demo"
    assert info.license == "Apache-2.0"
    assert info.compatibility == "Requires Python 3."
    assert info.metadata == {"author": "example", "version": "1.0"}
    assert info.allowed_tools == ["search", "fetch"]
    assert info.scripts == ["scripts/echo.py"]
    assert "A test research workflow" in manager.catalog_prompt()
    assert "Always inspect evidence" not in manager.catalog_prompt()
    assert "Always inspect evidence" in manager.load("demo").content


def test_legacy_allowed_tools_list_still_loads(tmp_path: Path) -> None:
    write_skill(
        tmp_path,
        frontmatter="""allowed_tools:
  - search
""",
    )
    assert SkillManager(tmp_path).list()[0].allowed_tools == ["search"]


def test_skill_name_must_match_standard_and_directory(tmp_path: Path) -> None:
    skill_dir = tmp_path / "demo"
    skill_dir.mkdir()
    (skill_dir / "SKILL.md").write_text(
        """---
name: Different_Name
description: Invalid standard name.
---
body
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Skill name"):
        SkillManager(tmp_path)


def test_run_python_skill_script_with_arguments_stdin_and_skill_cwd(tmp_path: Path) -> None:
    skill_dir = write_skill(tmp_path)
    (skill_dir / "assets").mkdir()
    (skill_dir / "assets" / "value.txt").write_text("asset-value", encoding="utf-8")
    scripts = skill_dir / "scripts"
    scripts.mkdir()
    (scripts / "echo.py").write_text(
        """from pathlib import Path
import sys
print(Path("assets/value.txt").read_text())
print("args=" + "|".join(sys.argv[1:]))
print("stdin=" + sys.stdin.read())
""",
        encoding="utf-8",
    )

    result = asyncio.run(
        SkillManager(tmp_path).run_script(
            "demo",
            "scripts/echo.py",
            arguments=["one", "two words"],
            stdin="payload",
        )
    )

    assert result.is_error is False
    assert "asset-value" in result.content
    assert "args=one|two words" in result.content
    assert "stdin=payload" in result.content
    assert result.metadata["returncode"] == 0
    assert result.metadata["reason"] == "completed"


@pytest.mark.parametrize(
    ("filename", "source", "required_runtime"),
    [
        ("echo.sh", "printf 'shell=%s\\n' \"$1\"\n", "sh"),
        ("echo.bash", "printf 'bash=%s\\n' \"$1\"\n", "bash"),
        ("echo.js", "console.log(`node=${process.argv[2]}`);\n", "node"),
        ("echo-tool", "#!/bin/sh\nprintf 'executable=%s\\n' \"$1\"\n", "sh"),
    ],
)
def test_run_supported_skill_script_runtimes(
    tmp_path: Path, filename: str, source: str, required_runtime: str
) -> None:
    if shutil.which(required_runtime) is None:
        pytest.skip(f"{required_runtime} is not installed")
    skill_dir = write_skill(tmp_path)
    scripts = skill_dir / "scripts"
    scripts.mkdir()
    script = scripts / filename
    script.write_text(source, encoding="utf-8")
    if filename == "echo-tool":
        script.chmod(script.stat().st_mode | 0o100)

    result = asyncio.run(
        SkillManager(tmp_path).run_script("demo", f"scripts/{filename}", arguments=["ok"])
    )

    assert result.is_error is False
    assert "ok" in result.content
    assert result.metadata["reason"] == "completed"


def test_run_skill_script_reports_nonzero_timeout_and_truncation(tmp_path: Path) -> None:
    skill_dir = write_skill(tmp_path)
    scripts = skill_dir / "scripts"
    scripts.mkdir()
    (scripts / "fail.py").write_text(
        "import sys\nprint('bad', file=sys.stderr)\nraise SystemExit(7)\n",
        encoding="utf-8",
    )
    (scripts / "slow.py").write_text(
        "import time\ntime.sleep(2)\n",
        encoding="utf-8",
    )
    (scripts / "loud.py").write_text(
        "print('abcdefghijklmnop')\n",
        encoding="utf-8",
    )

    manager = SkillManager(tmp_path, script_timeout_seconds=0.05, max_script_output_bytes=8)
    failed = asyncio.run(manager.run_script("demo", "scripts/fail.py"))
    timed_out = asyncio.run(manager.run_script("demo", "scripts/slow.py"))
    truncated = asyncio.run(manager.run_script("demo", "scripts/loud.py"))

    assert failed.is_error is True
    assert failed.metadata["returncode"] == 7
    assert "bad" in failed.content
    assert timed_out.is_error is True
    assert timed_out.metadata["timed_out"] is True
    assert timed_out.metadata["reason"] == "timeout"
    assert truncated.is_error is False
    assert truncated.metadata["stdout_truncated"] is True
    assert "Output was truncated" in truncated.content


def test_run_skill_script_rejects_traversal_and_symlink_escape(tmp_path: Path) -> None:
    skill_dir = write_skill(tmp_path)
    scripts = skill_dir / "scripts"
    scripts.mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("print('escaped')\n", encoding="utf-8")
    (scripts / "escape.py").symlink_to(outside)

    manager = SkillManager(tmp_path)
    traversal = asyncio.run(manager.run_script("demo", "scripts/../SKILL.md"))
    escaped = asyncio.run(manager.run_script("demo", "scripts/escape.py"))

    assert traversal.is_error is True
    assert traversal.metadata["reason"] == "invalid_script"
    assert escaped.is_error is True
    assert escaped.metadata["reason"] == "invalid_script"
    assert manager.list()[0].scripts == []
