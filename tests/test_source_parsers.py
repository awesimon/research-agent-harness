from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.knowledge import LocalDocumentParser, ParseError


def test_force_pdf_uses_ocr_and_emits_page_markdown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "scan.pdf"
    source.write_bytes(b"%PDF-placeholder")
    parser = LocalDocumentParser(ocr_languages="chi_sim+jpn+eng", ocr_mode="force")
    commands: list[list[str]] = []

    monkeypatch.setattr(
        "app.knowledge.shutil.which",
        lambda executable: f"/usr/bin/{executable}",
    )
    monkeypatch.setattr(
        "app.knowledge.subprocess.run",
        lambda command, **_: SimpleNamespace(
            returncode=0,
            stdout="List of available languages in tessdata:\neng\nchi_sim\njpn\n"
            if command[:2] == ["tesseract", "--list-langs"]
            else "",
            stderr="",
        ),
    )

    def fake_run(command: list[str], *, timeout: int = 120) -> str:
        del timeout
        commands.append(command)
        if command[0] == "pdftoppm":
            prefix = Path(command[-1])
            (prefix.parent / f"{prefix.name}-1.png").write_bytes(b"png")
            (prefix.parent / f"{prefix.name}-2.png").write_bytes(b"png")
            return ""
        if command[0] == "tesseract":
            return "识别结果"
        raise AssertionError(f"unexpected command: {command}")

    monkeypatch.setattr(parser, "_run", fake_run)

    markdown = asyncio.run(parser.parse(source, "application/pdf"))

    assert markdown == "## Page 1\n\n识别结果\n\n## Page 2\n\n识别结果"
    assert not list(tmp_path.glob(".ocr-*.png"))
    assert not any(command[0] == "pdftotext" for command in commands)


def test_auto_pdf_keeps_text_layer_without_ocr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "text.pdf"
    source.write_bytes(b"%PDF-placeholder")
    parser = LocalDocumentParser(ocr_mode="auto")

    calls: list[list[str]] = []

    def fake_run(command: list[str], *, timeout: int = 120) -> str:
        del timeout
        calls.append(command)
        return "text layer"

    monkeypatch.setattr(parser, "_run", fake_run)
    monkeypatch.setattr(
        parser,
        "_parse_pdf_with_ocr",
        lambda _: pytest.fail("auto mode should not OCR a non-empty text layer"),
    )

    assert asyncio.run(parser.parse(source, "application/pdf")) == "text layer"
    assert calls == [["pdftotext", "-layout", str(source), "-"]]


def test_force_office_routes_through_pdf_parser(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "slides.pptx"
    source.write_bytes(b"office-placeholder")
    converted = tmp_path / "converted.pdf"
    converted.write_bytes(b"%PDF-placeholder")
    parser = LocalDocumentParser(ocr_mode="force")
    seen: list[Path] = []

    monkeypatch.setattr(parser, "_convert_office_to_pdf", lambda _: converted)
    monkeypatch.setattr(parser, "_parse_pdf", lambda path: seen.append(path) or "## Page 1\n\nOCR")

    assert asyncio.run(parser.parse(source, "application/vnd.openxmlformats-officedocument.presentationml.presentation")) == "## Page 1\n\nOCR"
    assert seen == [converted]


def test_legacy_office_force_requires_conversion_tool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "legacy.doc"
    source.write_bytes(b"office-placeholder")
    parser = LocalDocumentParser(ocr_mode="force")
    monkeypatch.setattr(parser, "_convert_office_to_pdf", lambda _: None)

    with pytest.raises(ParseError, match="Office OCR requires LibreOffice/soffice"):
        asyncio.run(parser.parse(source, "application/msword"))


def test_force_pdf_reports_missing_ocr_tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "scan.pdf"
    source.write_bytes(b"%PDF-placeholder")
    parser = LocalDocumentParser(ocr_mode="force", ocr_languages="eng")
    monkeypatch.setattr("app.knowledge.shutil.which", lambda _: None)

    with pytest.raises(ParseError, match="pdftoppm and tesseract"):
        asyncio.run(parser.parse(source, "application/pdf"))
