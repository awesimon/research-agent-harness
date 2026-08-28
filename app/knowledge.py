from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import shutil
import subprocess
from pathlib import Path
from typing import Protocol
from uuid import uuid4

import httpx

from app.config import Settings
from app.db import SQLiteStore
from app.models import KnowledgeChunk


class DocumentParser(Protocol):
    async def parse(self, path: Path, content_type: str) -> str: ...


class ParseError(RuntimeError):
    pass


class LocalDocumentParser:
    """Best-effort local parser with explicit OCR fallback semantics."""

    def __init__(self, *, ocr_languages: str = "chi_sim+jpn+eng", ocr_mode: str = "force") -> None:
        ocr_mode = ocr_mode.lower()
        if ocr_mode not in {"auto", "force"}:
            raise ValueError("ocr_mode must be 'auto' or 'force'")
        self.ocr_languages = ocr_languages
        self.ocr_mode = ocr_mode

    async def parse(self, path: Path, content_type: str) -> str:
        suffix = path.suffix.lower()
        if suffix in {".md", ".markdown", ".txt"}:
            return path.read_text(encoding="utf-8", errors="replace")
        if suffix == ".pdf":
            return await asyncio.to_thread(self._parse_pdf, path)
        if suffix in {".docx", ".pptx"}:
            return await asyncio.to_thread(self._parse_office, path)
        if suffix in {".doc", ".ppt"}:
            return await asyncio.to_thread(self._parse_legacy_office, path)
        raise ParseError(f"Unsupported document type: {suffix or content_type}")

    @staticmethod
    def _run(command: list[str], *, timeout: int = 120) -> str:
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=timeout, check=False)
        except FileNotFoundError as exc:
            raise ParseError(f"Required parser is not installed: {command[0]}") from exc
        except subprocess.TimeoutExpired as exc:
            raise ParseError(f"Parser timed out: {command[0]}") from exc
        if result.returncode != 0:
            message = (result.stderr or result.stdout).strip()[:500]
            raise ParseError(message or f"Parser failed: {command[0]}")
        return result.stdout

    def _parse_pdf(self, path: Path) -> str:
        if self.ocr_mode == "force":
            return self._parse_pdf_with_ocr(path)
        text = self._run(["pdftotext", "-layout", str(path), "-"])
        if text.strip():
            return text
        return self._parse_pdf_with_ocr(path)

    def _parse_pdf_with_ocr(self, path: Path) -> str:
        """Rasterize every page and convert its OCR output to Markdown."""
        if shutil.which("pdftoppm") is None or shutil.which("tesseract") is None:
            raise ParseError("PDF OCR requires pdftoppm and tesseract")
        self._validate_ocr_languages()
        prefix = path.parent / f".ocr-{uuid4().hex}"
        try:
            self._run(["pdftoppm", "-r", "150", "-png", str(path), str(prefix)], timeout=180)
            pages = sorted(path.parent.glob(prefix.name + "-*.png"))
            if not pages:
                raise ParseError("PDF OCR produced no pages")
            result: list[str] = []
            for index, page in enumerate(pages, 1):
                ocr = self._run(["tesseract", str(page), "stdout", "-l", self.ocr_languages], timeout=180)
                if ocr.strip():
                    result.append(f"## Page {index}\n\n{ocr.strip()}")
            if not result:
                raise ParseError("OCR completed but returned no text")
            return "\n\n".join(result)
        finally:
            for page in path.parent.glob(prefix.name + "-*.png"):
                page.unlink(missing_ok=True)

    def _validate_ocr_languages(self) -> None:
        requested = [item.strip() for item in self.ocr_languages.split("+") if item.strip()]
        if not requested:
            raise ParseError("OCR_LANGUAGES must contain at least one language")
        try:
            result = subprocess.run(["tesseract", "--list-langs"], capture_output=True, text=True, timeout=30, check=False)
        except FileNotFoundError as exc:
            raise ParseError("Required parser is not installed: tesseract") from exc
        if result.returncode != 0:
            raise ParseError((result.stderr or result.stdout).strip()[:500] or "Unable to inspect installed OCR languages")
        installed = {line.strip() for line in result.stdout.splitlines() if line.strip() and not line.lower().startswith("list of")}
        missing = [language for language in requested if language not in installed]
        if missing:
            raise ParseError(f"Configured OCR language(s) not installed: {', '.join(missing)}; installed: {', '.join(sorted(installed))}")

    def _parse_legacy_office(self, path: Path) -> str:
        """Parse legacy binary Office files through the PDF/OCR pipeline."""
        if self.ocr_mode == "force":
            converted = self._convert_office_to_pdf(path)
            if converted is None:
                raise ParseError("Office OCR requires LibreOffice/soffice for legacy files")
            try:
                return self._parse_pdf(converted)
            finally:
                shutil.rmtree(converted.parent, ignore_errors=True)
        # Pandoc handles many .doc/.ppt files directly in compatibility mode.
        try:
            return self._parse_with_pandoc(path)
        except ParseError as pandoc_error:
            converted = self._convert_office_to_pdf(path)
            if converted is None:
                raise pandoc_error
            try:
                return self._parse_pdf(converted)
            finally:
                shutil.rmtree(converted.parent, ignore_errors=True)

    def _convert_office_to_pdf(self, path: Path) -> Path | None:
        executable = shutil.which("soffice") or shutil.which("libreoffice")
        if executable is None:
            return None
        output_dir = path.parent / f".office-{uuid4().hex}"
        output_dir.mkdir(parents=True, exist_ok=True)
        converted = output_dir / f"{path.stem}.pdf"
        try:
            self._run(
                [executable, "--headless", "--convert-to", "pdf", "--outdir", str(output_dir), str(path)],
                timeout=180,
            )
            return converted if converted.exists() else None
        finally:
            if not converted.exists():
                shutil.rmtree(output_dir, ignore_errors=True)

    def _parse_office(self, path: Path) -> str:
        # Force mode makes PDF/OCR the canonical path for both editable and
        # scanned Office documents. Auto mode retains dependency-light fallbacks
        # for local development environments without LibreOffice/Tesseract.
        converted = self._convert_office_to_pdf(path)
        if converted is not None:
            try:
                return self._parse_pdf(converted)
            finally:
                shutil.rmtree(converted.parent, ignore_errors=True)
        if self.ocr_mode == "force":
            raise ParseError("Office OCR requires LibreOffice/soffice")
        if path.suffix.lower() == ".docx":
            try:
                from docx import Document  # type: ignore
                document = Document(str(path))
                return "\n\n".join(p.text for p in document.paragraphs if p.text.strip())
            except ImportError:
                pass
        if path.suffix.lower() == ".pptx":
            try:
                from pptx import Presentation  # type: ignore
                presentation = Presentation(str(path))
                slides = []
                for index, slide in enumerate(presentation.slides, 1):
                    texts = [shape.text for shape in slide.shapes if hasattr(shape, "text") and shape.text.strip()]
                    if texts:
                        slides.append(f"## Slide {index}\n\n" + "\n\n".join(texts))
                return "\n\n".join(slides)
            except ImportError:
                pass
        return self._parse_with_pandoc(path)

    def _parse_with_pandoc(self, path: Path) -> str:
        if shutil.which("pandoc") is None:
            raise ParseError(f"No parser installed for {path.suffix}; install pandoc or the matching Python parser")
        return self._run(["pandoc", str(path), "-t", "gfm", "--wrap=none"], timeout=180)


class Chunker:
    def __init__(self, max_chars: int = 1800, overlap: int = 220) -> None:
        self.max_chars = max_chars
        self.overlap = min(overlap, max_chars // 2)

    def split(self, markdown: str) -> list[tuple[str, dict[str, object]]]:
        normalized = re.sub(r"\n{3,}", "\n\n", markdown.replace("\r\n", "\n")).strip()
        if not normalized:
            return []
        blocks = re.split(r"\n(?=#{1,6}\s)", normalized)
        chunks: list[tuple[str, dict[str, object]]] = []
        current = ""
        heading = ""
        offset = 0
        for block in blocks:
            match = re.match(r"^(#{1,6})\s+(.+)", block)
            if match:
                heading = match.group(2).strip()
            candidate = f"{current}\n\n{block}".strip() if current else block
            if len(candidate) <= self.max_chars:
                current = candidate
                continue
            if current:
                chunks.append((current, {"heading": heading, "start_offset": offset, "end_offset": offset + len(current)}))
                offset += max(1, len(current) - self.overlap)
            if len(block) <= self.max_chars:
                current = block
            else:
                start = 0
                while start < len(block):
                    piece = block[start:start + self.max_chars]
                    chunks.append((piece, {"heading": heading, "start_offset": offset + start, "end_offset": offset + start + len(piece)}))
                    start += self.max_chars - self.overlap
                current = ""
        if current:
            chunks.append((current, {"heading": heading, "start_offset": offset, "end_offset": offset + len(current)}))
        return chunks


class EmbeddingProvider(Protocol):
    model: str
    async def embed(self, texts: list[str]) -> list[list[float]]: ...


class LocalHashEmbedding:
    model = "local-hash-256"

    async def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._one(text) for text in texts]

    @staticmethod
    def _one(text: str) -> list[float]:
        # Deterministic development fallback. It is explicitly named as such so
        # production deployments can replace it with a semantic provider.
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [round((byte / 127.5) - 1.0, 6) for byte in digest]


class OpenAICompatibleEmbedding:
    def __init__(self, base_url: str, api_key: str, model: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model

    async def embed(self, texts: list[str]) -> list[list[float]]:
        async with httpx.AsyncClient(timeout=120) as client:
            response = await client.post(
                f"{self.base_url}/embeddings",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"model": self.model, "input": texts},
            )
            response.raise_for_status()
            payload = response.json()
            data = payload.get("data") if isinstance(payload, dict) else None
            if not isinstance(data, list) or len(data) != len(texts):
                raise RuntimeError("Embedding provider returned an invalid response: data length mismatch")
            ordered: list[list[float] | None] = [None] * len(texts)
            dimension: int | None = None
            for item in data:
                if not isinstance(item, dict) or isinstance(item.get("index"), bool):
                    raise RuntimeError("Embedding provider returned an invalid response: malformed item")
                index = item.get("index")
                embedding = item.get("embedding")
                if not isinstance(index, int) or not 0 <= index < len(texts) or ordered[index] is not None:
                    raise RuntimeError("Embedding provider returned an invalid response: invalid or duplicate index")
                if not isinstance(embedding, list) or not embedding:
                    raise RuntimeError("Embedding provider returned an invalid response: empty embedding")
                try:
                    vector = [float(value) for value in embedding]
                except (TypeError, ValueError) as exc:
                    raise RuntimeError("Embedding provider returned an invalid response: non-numeric vector") from exc
                if any(not math.isfinite(value) for value in vector):
                    raise RuntimeError("Embedding provider returned an invalid response: non-finite vector")
                if dimension is None:
                    dimension = len(vector)
                elif len(vector) != dimension:
                    raise RuntimeError("Embedding provider returned inconsistent vector dimensions")
                ordered[index] = vector
            if any(vector is None for vector in ordered):
                raise RuntimeError("Embedding provider returned an invalid response: missing index")
            return [vector for vector in ordered if vector is not None]


class IngestionManager:
    def __init__(self, *, store: SQLiteStore, settings: Settings, parser: DocumentParser | None = None, chunker: Chunker | None = None, embedder: EmbeddingProvider | None = None) -> None:
        self.store = store
        self.settings = settings
        self.parser = parser or LocalDocumentParser(ocr_languages=settings.ocr_languages, ocr_mode=settings.ocr_mode)
        self.chunker = chunker or Chunker()
        self.embedder = embedder or (OpenAICompatibleEmbedding(settings.embedding_base_url, settings.embedding_api_key, settings.embedding_model) if settings.embedding_base_url and settings.embedding_api_key else LocalHashEmbedding())
        self._tasks: dict[str, asyncio.Task[None]] = {}

    def submit(self, file_id: str) -> None:
        previous = self._tasks.get(file_id)
        if previous is not None and not previous.done():
            return
        task = asyncio.create_task(self.process(file_id), name=f"knowledge-ingestion:{file_id}")
        self._tasks[file_id] = task
        task.add_done_callback(
            lambda completed: self._tasks.pop(file_id, None)
            if self._tasks.get(file_id) is completed
            else None
        )

    async def recover_pending(self) -> None:
        """Re-schedule ingestion interrupted by a process restart.

        Ingestion is intentionally an in-process task for this harness, so a
        restart cannot resume a coroutine. The durable file/job rows are the
        source of truth; pending rows are replayed from the original upload.
        """
        for file_id in self.store.list_pending_knowledge_file_ids():
            self.submit(file_id)
            await asyncio.sleep(0)

    def cancel(self, file_id: str) -> bool:
        task = self._tasks.get(file_id)
        if task is None or task.done():
            return False
        task.cancel()
        return True

    async def wait_for_stop(self, file_id: str) -> None:
        """Wait until a cancelled ingestion task has finished its cleanup."""
        task = self._tasks.get(file_id)
        if task is None:
            return
        try:
            await task
        except asyncio.CancelledError:
            # process() records the cancelled state before re-raising.
            pass
        except Exception:
            # A failed task is already represented in the file progress row.
            pass

    async def process(self, file_id: str) -> None:
        file_row = self.store.get_knowledge_file_for_processing(file_id)
        if file_row is None:
            return
        storage_path = Path(file_row["storage_path"])
        markdown_tmp: Path | None = None
        try:
            old_markdown_path = self.store.prepare_file_for_ingestion(file_id)
            if old_markdown_path:
                Path(old_markdown_path).unlink(missing_ok=True)
            if not self.store.set_file_processing(file_id, status="parsing", phase="parsing", progress=5, parse_progress=5, vector_progress=0, processed_units=0, total_units=0, current_message="Parsing document"):
                return
            markdown = await self.parser.parse(storage_path, file_row["content_type"])
            markdown_path = storage_path.with_suffix(storage_path.suffix + ".md")
            # Publish the derived Markdown atomically. The database is updated
            # only after the temporary file is complete, so readers never see a
            # partial artifact and deletion can cleanly win this race.
            markdown_tmp = markdown_path.with_name(f".{markdown_path.name}.{uuid4().hex}.tmp")
            markdown_tmp.write_text(markdown, encoding="utf-8")
            markdown_tmp.replace(markdown_path)
            markdown_tmp = None
            if not self.store.set_file_processing(file_id, status="chunking", phase="chunking", progress=35, parse_progress=100, current_message="Splitting Markdown", markdown=markdown, markdown_path=str(markdown_path)):
                markdown_path.unlink(missing_ok=True)
                return
            pieces = self.chunker.split(markdown)
            if not self.store.set_file_processing(file_id, status="embedding", phase="embedding", progress=45, parse_progress=100, vector_progress=0, total_units=len(pieces), current_message=f"Embedding {len(pieces)} chunks"):
                markdown_path.unlink(missing_ok=True)
                return
            vectors: list[list[float]] = []
            for start in range(0, len(pieces), 32):
                vectors.extend(await self.embedder.embed([text for text, _ in pieces[start:start + 32]]))
                done = min(start + 32, len(pieces))
                vector_progress = 100 if not pieces else round(done / len(pieces) * 100)
                if not self.store.set_file_processing(file_id, status="embedding", phase="embedding", progress=45 + round(vector_progress * .5), parse_progress=100, vector_progress=vector_progress, processed_units=done, total_units=len(pieces), current_message=f"Embedded {done}/{len(pieces)} chunks"):
                    markdown_path.unlink(missing_ok=True)
                    return
            chunks = [KnowledgeChunk(id=f"chunk_{uuid4().hex}", file_id=file_id, chunk_index=i, content=piece[0], metadata=piece[1], embedding=vectors[i] if i < len(vectors) else [], embedding_model=self.embedder.model) for i, piece in enumerate(pieces)]
            self.store.replace_knowledge_chunks(file_id, chunks)
            if not self.store.set_file_processing(file_id, status="completed", phase="completed", progress=100, parse_progress=100, vector_progress=100, processed_units=len(pieces), total_units=len(pieces), current_message=f"Completed: {len(pieces)} chunks"):
                markdown_path.unlink(missing_ok=True)
        except asyncio.CancelledError:
            self.store.set_file_processing(file_id, status="cancelled", phase="cancelled", progress=0, current_message="Ingestion cancelled")
            raise
        except Exception as exc:
            error = {"type": type(exc).__name__, "message": str(exc)}
            self.store.set_file_processing(file_id, status="failed", phase="failed", progress=0, current_message="Ingestion failed", error=error)
        finally:
            if markdown_tmp is not None:
                markdown_tmp.unlink(missing_ok=True)

    async def close(self) -> None:
        tasks = tuple(self._tasks.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
