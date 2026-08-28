from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
import hashlib
import mimetypes
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from app.config import PROJECT_ROOT, Settings
from app.db import SQLiteStore, SessionOwnershipError
from app.harness.citations import CitationCompiler
from app.harness.context import ContextCompiler
from app.harness.llm import CompatibleLLMClient, LLMClient
from app.harness.loop import AgentHarness
from app.harness.security import EvidenceAuthorizer, PublicEvidenceAuthorizer
from app.harness.skills import SkillManager
from app.harness.tools import ToolRegistry, ToolSpec
from app.models import (
    ChatRequest,
    ChatResponse,
    CitationDetail,
    HarnessEvent,
    RunInfo,
    RunStartResponse,
    SessionSummary,
    ToolExecutionResult,
    WorkspaceSummary,
    KnowledgeBaseCreate, KnowledgeBaseUpdate, KnowledgeBaseSummary, KnowledgeFileSummary,
    KnowledgeFileUpdate, KnowledgeFileContent, IngestionProgress,
)
from app.runtime import EventBroker, RunManager
from app.knowledge import IngestionManager
from app.agui import AGUIProjection, parse_sse_cursor, sse_frame
from app.tools.arxiv import ArxivSearchInput, ArxivSearchTool
from app.tools.ncbi import PubMedSearchInput, PubMedSearchTool
from app.tools.openalex import OpenAlexSearchInput, OpenAlexSearchTool
from app.tools.knowledge_base import KnowledgeBaseSearchInput, KnowledgeBaseSearchTool


class LoadSkillInput(BaseModel):
    name: str = Field(description="Exact skill name from the available skills catalog")


class RunSkillScriptInput(BaseModel):
    skill: str = Field(description="Exact skill name from the available skills catalog")
    script: str = Field(description="Relative path returned by load_skill, such as scripts/extract.py")
    arguments: list[str] = Field(default_factory=list, max_length=64)
    stdin: str | None = Field(default=None, max_length=100_000)


class WorkspaceCreateInput(BaseModel):
    # SaaS clients create a project group by title. ``path`` remains available
    # for the dormant local-workspace flow so it can be re-enabled later.
    title: str | None = Field(default=None, min_length=1, max_length=200)
    path: str | None = Field(default=None, min_length=1, max_length=4096)


class WorkspaceRenameInput(BaseModel):
    title: str = Field(min_length=1, max_length=200)


class WorkspaceOrderInput(BaseModel):
    workspace_ids: list[str]


class SessionOrderInput(BaseModel):
    session_ids: list[str]


def _pick_native_directory() -> str | None:
    """Open the host OS folder chooser without involving the browser sandbox."""
    if sys.platform == "darwin":
        result = subprocess.run(
            [
                "osascript",
                "-e",
                'set selectedFolder to choose folder with prompt "Select Workspace Directory"',
                "-e",
                "POSIX path of selectedFolder",
            ],
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )
        if result.returncode == 0:
            return result.stdout.rstrip("\r\n") or None
        if result.returncode == 1 and ("User canceled" in result.stderr or "-128" in result.stderr):
            return None
        raise RuntimeError(result.stderr.strip() or "macOS directory picker failed")
    if sys.platform.startswith("linux"):
        for command in ("zenity", "kdialog"):
            executable = shutil.which(command)
            if executable is None:
                continue
            args = (
                [executable, "--file-selection", "--directory", "--title=Select Workspace Directory"]
                if command == "zenity"
                else [executable, "--getexistingdirectory", ".", "--title", "Select Workspace Directory"]
            )
            result = subprocess.run(args, capture_output=True, text=True, timeout=300, check=False)
            if result.returncode == 0:
                return result.stdout.rstrip("\r\n") or None
            if result.returncode == 1:
                return None
            raise RuntimeError(result.stderr.strip() or f"{command} directory picker failed")
        raise RuntimeError("No supported directory picker found (install zenity or kdialog)")
    raise RuntimeError(f"Native directory picker is unsupported on {sys.platform}")



def _validated_user_id(value: str) -> str:
    """Validate the temporary tenant identifier used by the harness.

    User IDs are not authentication; they are only a compatibility shim until
    the deployment supplies a real session/JWT dependency. They still must not
    be usable as path components because uploads are partitioned on disk.
    """
    normalized = value.strip()
    if not normalized:
        raise HTTPException(status_code=422, detail="User ID must not be blank")
    if len(normalized) > 200:
        raise HTTPException(status_code=422, detail="User ID is too long")
    if normalized in {".", ".."} or "/" in normalized or "\\" in normalized:
        raise HTTPException(status_code=422, detail="User ID contains an invalid path component")
    if any(ord(character) < 32 or ord(character) == 127 for character in normalized):
        raise HTTPException(status_code=422, detail="User ID contains a control character")
    return normalized


def _request_header_user_id(request: Request) -> str | None:
    """Return the explicitly supplied compatibility identity header.

    Header presence is meaningful: a blank value must fail validation rather
    than silently falling back to a query parameter or the anonymous tenant.
    ``x-rag-user`` is the current name; ``x-user-id`` remains supported for
    older clients.
    """
    header_value = request.headers.get("x-rag-user")
    if header_value is None:
        header_value = request.headers.get("x-user-id")
    return _validated_user_id(header_value) if header_value is not None else None


def _request_user_id(
    request: Request,
    user_id: str = Query(default="anonymous", min_length=1, max_length=200),
) -> str:
    """Resolve and validate the temporary tenant identity used by the browser plugin."""
    # An explicit header wins over the query parameter so a client cannot send
    # a body/query identity that differs from the request-level tenant.
    return _request_header_user_id(request) or _validated_user_id(user_id)


def _body_request_user_id(request: Request, body_user_id: str | None = None) -> str:
    """Resolve identity for JSON endpoints that still accept a legacy body ID.

    New clients send ``x-rag-user`` (or the older ``x-user-id``) and may use
    ``?user_id=`` for compatibility.  The old JSON ``user_id`` field remains a
    fallback so existing harness callers keep working, but it can never
    override a request-level identity.
    """
    header_user_id = _request_header_user_id(request)
    if header_user_id is not None:
        return header_user_id
    query_user_id = request.query_params.get("user_id")
    if query_user_id is not None:
        return _validated_user_id(query_user_id)
    return _validated_user_id(body_user_id or "anonymous")


def _user_storage_dir(settings: Settings, user_id: str, knowledge_base_id: str) -> Path:
    """Return a contained, non-user-controlled upload directory.

    The raw temporary user ID is deliberately never used as a filesystem path
    component. Hashing keeps existing arbitrary IDs compatible while avoiding
    traversal, separators, and problematic Unicode filesystem names.
    """
    root = settings.knowledge_storage_path.resolve()
    user_partition = hashlib.sha256(user_id.encode("utf-8")).hexdigest()
    target = (root / user_partition / knowledge_base_id).resolve()
    if target == root or not target.is_relative_to(root):
        raise HTTPException(status_code=500, detail="Invalid knowledge storage path")
    return target


def _safe_storage_artifact(settings: Settings, raw_path: str | None) -> Path | None:
    """Resolve a stored artifact only when it remains below the storage root."""
    if not raw_path:
        return None
    root = settings.knowledge_storage_path.resolve()
    try:
        candidate = Path(raw_path).resolve(strict=False)
    except OSError:
        return None
    if candidate == root or not candidate.is_relative_to(root):
        return None
    return candidate


def _unlink_knowledge_artifacts(settings: Settings, paths: tuple[str, str | None] | None) -> None:
    for raw_path in paths or ():
        artifact = _safe_storage_artifact(settings, raw_path)
        if artifact is not None:
            artifact.unlink(missing_ok=True)


def _message_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if not isinstance(item, dict):
                continue
            if item.get("type") in {"text", "input_text", "output_text"}:
                text = item.get("text")
                if isinstance(text, str) and text:
                    parts.append(text)
        return "\n".join(parts)
    return ""


def adapt_chat_request(payload: dict[str, Any], *, user_id_override: str | None = None) -> ChatRequest:
    """Accept the internal request shape and the AG-UI thread/run envelope."""
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object")

    messages = payload.get("messages")
    message = payload.get("message")
    if not isinstance(message, str) or not message.strip():
        if isinstance(messages, list):
            for item in reversed(messages):
                if not isinstance(item, dict) or item.get("role") != "user":
                    continue
                message = _message_text(item.get("content"))
                if message.strip():
                    break
    if not isinstance(message, str) or not message.strip():
        raise ValueError("At least one non-empty user message is required")

    metadata = payload.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    user_id = payload.get("user_id") or payload.get("userId") or metadata.get("user_id") or metadata.get("userId")
    session_id = payload.get("session_id") or payload.get("thread_id") or payload.get("threadId")
    run_id = payload.get("run_id") or payload.get("runId")
    knowledge_base_ids = payload.get("knowledge_base_ids")
    if knowledge_base_ids is None:
        knowledge_base_ids = payload.get("knowledgeBaseIds", [])
    adapted = {
        **payload,
        "message": message.strip(),
        # Request-level identity (header/query) is authoritative when the
        # caller supplied one; otherwise preserve the legacy body envelope.
        "user_id": user_id_override or user_id or "anonymous",
        "session_id": session_id,
        "thread_id": session_id,
        "run_id": run_id,
        "knowledge_base_ids": knowledge_base_ids or [],
    }
    # Remove AG-UI-only keys so future strict ChatRequest models stay safe.
    for key in ("messages", "metadata", "threadId", "runId", "userId", "knowledgeBaseIds"):
        adapted.pop(key, None)
    return ChatRequest.model_validate(adapted)


def create_app(
    *,
    settings: Settings | None = None,
    llm: LLMClient | None = None,
    store: SQLiteStore | None = None,
    authorizer: EvidenceAuthorizer | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    store = store or SQLiteStore(settings.database_path)
    skills = SkillManager(
        settings.skills_path,
        script_timeout_seconds=min(30.0, max(0.1, settings.tool_timeout_seconds * 0.9)),
    )
    authorizer = authorizer or PublicEvidenceAuthorizer()
    llm_client = llm or CompatibleLLMClient(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        model=settings.llm_model,
        api_style=settings.llm_api_style,
        auth_mode=settings.llm_auth_mode,
        timeout_seconds=settings.llm_timeout_seconds,
    )
    arxiv_tool = ArxivSearchTool(settings.arxiv_contact_email)
    pubmed_tool = PubMedSearchTool(
        email=settings.ncbi_email,
        api_key=settings.ncbi_api_key,
    )
    openalex_tool = OpenAlexSearchTool(settings.arxiv_contact_email)
    registry = ToolRegistry(
        max_parallel=settings.max_parallel_tools,
        timeout_seconds=settings.tool_timeout_seconds,
    )

    async def load_skill(request: BaseModel) -> ToolExecutionResult:
        parsed = LoadSkillInput.model_validate(request)
        try:
            skill = skills.load(parsed.name)
        except KeyError as exc:
            return ToolExecutionResult(content=str(exc), is_error=True)
        script_help = ""
        if skill.info.scripts:
            script_help = (
                "\n\nAvailable executable skill resources (invoke with run_skill_script):\n- "
                + "\n- ".join(skill.info.scripts)
            )
        return ToolExecutionResult(
            content=(
                f"Loaded skill '{skill.info.name}'. Follow this playbook for the current task:\n\n"
                f"{skill.content}{script_help}"
            ),
            metadata={
                "skill": skill.info.name,
                "allowed_tools": skill.info.allowed_tools,
                "scripts": skill.info.scripts,
            },
        )

    async def run_skill_script(request: BaseModel) -> ToolExecutionResult:
        parsed = RunSkillScriptInput.model_validate(request)
        return await skills.run_script(
            parsed.skill,
            parsed.script,
            arguments=parsed.arguments,
            stdin=parsed.stdin,
        )

    registry.register(
        ToolSpec(
            name="load_skill",
            description="Load the full instructions and resource manifest for one relevant installed skill.",
            input_model=LoadSkillInput,
            handler=load_skill,
            kind="workflow",
            best_for="Load once only when a listed skill clearly matches the user's requested workflow.",
            parallel_safe=False,
        )
    )
    registry.register(
        ToolSpec(
            name="run_skill_script",
            description=(
                "Run one script from a loaded skill's scripts/ directory without a shell. "
                "Supports Python, sh/bash, Node.js, and executable shebang scripts."
            ),
            input_model=RunSkillScriptInput,
            handler=run_skill_script,
            kind="workflow",
            best_for="Execute an exact scripts/... resource listed by load_skill when the skill instructions require it.",
            parallel_safe=False,
        )
    )
    registry.register(
        ToolSpec(
            name=openalex_tool.name,
            description=openalex_tool.description,
            input_model=OpenAlexSearchInput,
            handler=openalex_tool,
            kind="retrieval",
            best_for=(
                "Fast cross-disciplinary scholarly search, exact paper lookup, publication-date "
                "sorting, DOI/landing pages, citation metadata, and papers constrained by an author's "
                "organization/company affiliation. Prefer this as the general source; use institution "
                "for organization publication requests."
            ),
            max_attempts=2,
            cache_ttl_seconds=900,
        )
    )
    registry.register(
        ToolSpec(
            name=arxiv_tool.name,
            description=arxiv_tool.description,
            input_model=ArxivSearchInput,
            handler=arxiv_tool,
            kind="retrieval",
            best_for="Computer science, AI, math, physics, and other preprint-oriented research.",
            # Atom-to-HTML fallback already happens inside this handler.
            max_attempts=1,
            cache_ttl_seconds=900,
        )
    )
    registry.register(
        ToolSpec(
            name=pubmed_tool.name,
            description=pubmed_tool.description,
            input_model=PubMedSearchInput,
            handler=pubmed_tool,
            kind="retrieval",
            best_for=(
                "Biomedical, clinical, life-science, and PubMed-indexed literature. Use "
                "sort='oldest' for earliest-paper questions; one successful call is normally enough. "
                "Do not use it for company/institution publication lookup when a structured affiliation "
                "search is required."
            ),
            max_attempts=2,
            cache_ttl_seconds=900,
        )
    )
    ingestion = IngestionManager(store=store, settings=settings)
    knowledge_search_tool = KnowledgeBaseSearchTool(store=store, embedder=ingestion.embedder)
    registry.register(
        ToolSpec(
            name=knowledge_search_tool.name,
            description=knowledge_search_tool.description,
            input_model=KnowledgeBaseSearchInput,
            handler=knowledge_search_tool,
            kind="retrieval",
            best_for="Search explicitly selected uploaded knowledge bases and return document excerpts with citations.",
            max_attempts=1,
            cache_ttl_seconds=60,
        )
    )
    harness = AgentHarness(
        llm=llm_client,
        tools=registry,
        store=store,
        context=ContextCompiler(skills),
        citation_compiler=CitationCompiler(),
        max_turns=settings.max_agent_turns,
        max_tool_calls=settings.max_tool_calls,
        max_retrieval_rounds=settings.max_retrieval_rounds,
    )
    broker = EventBroker()
    runs = RunManager(harness=harness, store=store, broker=broker)
    @asynccontextmanager
    async def lifespan(_: FastAPI):
        # Rehydrate in-process ingestion workers from durable SQLite rows after
        # a restart. The manager is started before serving requests so clients
        # do not remain stuck at a stale queued state.
        await ingestion.recover_pending()
        yield
        await runs.close()
        await ingestion.close()
        for resource in (llm_client, openalex_tool, arxiv_tool, pubmed_tool):
            close = getattr(resource, "close", None)
            if close is not None:
                result = close()
                if asyncio.iscoroutine(result):
                    await result
        store.close()

    app = FastAPI(
        title="Research Agent Harness",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.store = store
    app.state.skills = skills
    app.state.tools = registry
    app.state.harness = harness
    app.state.broker = broker
    app.state.runs = runs
    app.state.ingestion = ingestion

    static_path = PROJECT_ROOT / "app" / "static"
    app.mount("/static", StaticFiles(directory=static_path), name="static")
    # The upstream DeepSeek Web shell emits root-relative Vite assets and
    # Cordis client bundles.  Keep the Python API as the only backend while
    # serving those two immutable frontend namespaces from the same origin.
    app.mount(
        "/assets",
        StaticFiles(directory=static_path / "assets", check_dir=False),
        name="web-assets",
    )
    app.mount(
        "/plugins",
        StaticFiles(directory=static_path / "plugins", check_dir=False),
        name="cordis-client-plugins",
    )

    @app.exception_handler(SessionOwnershipError)
    async def ownership_error(_: Request, exc: SessionOwnershipError) -> JSONResponse:
        return JSONResponse(status_code=403, content={"detail": str(exc)})

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(static_path / "index.html")

    @app.get("/manifest.webmanifest", include_in_schema=False)
    async def manifest() -> FileResponse:
        return FileResponse(static_path / "manifest.webmanifest", media_type="application/manifest+json")

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": settings.llm_model,
            "api_style": settings.llm_api_style,
            "llm_configured": bool(settings.llm_api_key),
            "tool_count": len(registry.list()),
            "skill_count": len(skills.list()),
        }

    @app.get("/api/tools")
    async def list_tools() -> list[dict[str, Any]]:
        # Knowledge-base search is scoped to an explicitly selected KB and is
        # therefore not part of the general public tool catalog.  The harness
        # still injects it for an authorized run (see AgentHarness).
        return [
            tool.model_dump(mode="json")
            for tool in registry.list()
            if tool.name != "knowledge_base_search"
        ]

    @app.get("/api/skills")
    async def list_skills() -> list[dict[str, Any]]:
        return [skill.model_dump(mode="json") for skill in skills.list()]

    @app.post("/api/chat", response_model=ChatResponse)
    async def chat(request: ChatRequest, http_request: Request) -> ChatResponse:
        request = request.model_copy(update={"user_id": _body_request_user_id(http_request, request.user_id)})
        try:
            return await harness.run(
                request.message,
                thread_id=request.session_id,
                user_id=request.user_id,
                require_sources=request.require_sources,
                retrieval_mode=request.retrieval_mode,
                response_mode=request.response_mode,
                run_mode=request.run_mode,
                thinking_mode=request.thinking_mode,
                knowledge_base_ids=request.knowledge_base_ids,
                run_id=request.run_id,
            )
        except SessionOwnershipError:
            raise
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.post("/api/runs", response_model=RunStartResponse, status_code=202)
    async def start_run(request: ChatRequest, http_request: Request) -> RunStartResponse:
        request = request.model_copy(update={"user_id": _body_request_user_id(http_request, request.user_id)})
        try:
            return runs.start(request)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/runs/{run_id}", response_model=RunInfo)
    async def get_run(
        run_id: str,
        user_id: str = Depends(_request_user_id),
    ) -> RunInfo:
        result = store.get_run(run_id, user_id=user_id)
        if result is None:
            raise HTTPException(status_code=404, detail="Run not found")
        return result

    @app.delete("/api/runs/{run_id}", status_code=202)
    async def cancel_run(
        run_id: str,
        user_id: str = Depends(_request_user_id),
    ) -> dict[str, Any]:
        run = store.get_run(run_id, user_id=user_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")
        return {"run_id": run_id, "cancel_requested": runs.cancel(run_id, user_id=user_id)}

    @app.get("/api/sessions", response_model=list[SessionSummary])
    async def list_sessions(
        user_id: str = Depends(_request_user_id),
        limit: int = Query(default=50, ge=1, le=200),
    ) -> list[SessionSummary]:
        return store.list_sessions(user_id, limit)

    @app.get("/api/workspaces", response_model=list[WorkspaceSummary])
    async def list_workspaces(
        user_id: str = Depends(_request_user_id),
    ) -> list[WorkspaceSummary]:
        return store.list_workspaces(user_id)

    @app.post("/api/workspaces")
    async def create_workspace(
        request: WorkspaceCreateInput,
        user_id: str = Depends(_request_user_id),
    ) -> dict[str, Any]:
        if request.title is not None:
            title = request.title.strip()
            if not title:
                raise HTTPException(status_code=422, detail="Project name cannot be blank")
            workspace, created = store.create_project_group(user_id=user_id, title=title)
            return {"workspace": workspace.model_dump(mode="json"), "created": created}
        if request.path is None:
            raise HTTPException(status_code=422, detail="Either project title or workspace path is required")
        try:
            path = Path(request.path).expanduser().resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail="Workspace path does not exist") from exc
        if not path.is_dir():
            raise HTTPException(status_code=400, detail="Workspace path is not a directory")
        workspace, created = store.create_workspace(
            user_id=user_id,
            path=str(path),
            title=path.name or str(path),
        )
        return {"workspace": workspace.model_dump(mode="json"), "created": created}

    @app.patch("/api/workspaces/{workspace_id}", response_model=WorkspaceSummary)
    async def rename_workspace(
        workspace_id: str,
        request: WorkspaceRenameInput,
        user_id: str = Depends(_request_user_id),
    ) -> WorkspaceSummary:
        title = request.title.strip()
        if not title:
            raise HTTPException(status_code=422, detail="Workspace title cannot be blank")
        try:
            return store.rename_workspace(workspace_id=workspace_id, user_id=user_id, title=title)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.delete("/api/workspaces/{workspace_id}")
    async def delete_workspace(
        workspace_id: str,
        user_id: str = Depends(_request_user_id),
    ) -> dict[str, bool]:
        store.delete_workspace(workspace_id=workspace_id, user_id=user_id)
        return {"deleted": True}

    @app.put("/api/workspaces/order")
    async def reorder_workspaces(
        request: WorkspaceOrderInput,
        user_id: str = Depends(_request_user_id),
    ) -> dict[str, list[str]]:
        try:
            ids = store.reorder_workspaces(user_id=user_id, workspace_ids=request.workspace_ids)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return {"workspace_ids": ids}

    @app.put(
        "/api/workspaces/{workspace_id}/sessions/order",
        response_model=WorkspaceSummary,
    )
    async def reorder_workspace_sessions(
        workspace_id: str,
        request: SessionOrderInput,
        user_id: str = Depends(_request_user_id),
    ) -> WorkspaceSummary:
        try:
            return store.reorder_workspace_sessions(
                workspace_id=workspace_id,
                user_id=user_id,
                session_ids=request.session_ids,
            )
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.post("/api/workspaces/pick-directory")
    async def pick_workspace_directory() -> dict[str, str | None]:
        try:
            return {"path": await asyncio.to_thread(_pick_native_directory)}
        except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/api/knowledge-bases", response_model=list[KnowledgeBaseSummary])
    async def list_knowledge_bases(user_id: str = Depends(_request_user_id)) -> list[KnowledgeBaseSummary]:
        return store.list_knowledge_bases(user_id)

    @app.post("/api/knowledge-bases", response_model=KnowledgeBaseSummary, status_code=201)
    async def create_knowledge_base(body: KnowledgeBaseCreate, user_id: str = Depends(_request_user_id)) -> KnowledgeBaseSummary:
        try:
            return store.create_knowledge_base(user_id=user_id, name=body.name.strip(), description=body.description)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/knowledge-bases/{knowledge_base_id}", response_model=KnowledgeBaseSummary)
    async def get_knowledge_base(knowledge_base_id: str, user_id: str = Depends(_request_user_id)) -> KnowledgeBaseSummary:
        result = store.get_knowledge_base(knowledge_base_id, user_id=user_id)
        if result is None: raise HTTPException(status_code=404, detail="Knowledge base not found")
        return result

    @app.patch("/api/knowledge-bases/{knowledge_base_id}", response_model=KnowledgeBaseSummary)
    async def update_knowledge_base(knowledge_base_id: str, body: KnowledgeBaseUpdate, user_id: str = Depends(_request_user_id)) -> KnowledgeBaseSummary:
        try:
            result = store.update_knowledge_base(knowledge_base_id, user_id=user_id, name=body.name, description=body.description, status=body.status)
        except ValueError as exc: raise HTTPException(status_code=409, detail=str(exc)) from exc
        if result is None: raise HTTPException(status_code=404, detail="Knowledge base not found")
        return result

    @app.delete("/api/knowledge-bases/{knowledge_base_id}")
    async def delete_knowledge_base(knowledge_base_id: str, user_id: str = Depends(_request_user_id)) -> dict[str, bool]:
        if store.get_knowledge_base(knowledge_base_id, user_id=user_id) is None:
            raise HTTPException(status_code=404, detail="Knowledge base not found")
        files = store.list_knowledge_files(knowledge_base_id, user_id=user_id)
        for item in files:
            ingestion.cancel(item.id)
        for item in files:
            await ingestion.wait_for_stop(item.id)
        paths = store.delete_knowledge_base(knowledge_base_id, user_id=user_id)
        if paths is not None:
            for pair in paths:
                _unlink_knowledge_artifacts(settings, pair)
        return {"deleted": True}

    @app.get("/api/knowledge-bases/{knowledge_base_id}/files", response_model=list[KnowledgeFileSummary])
    async def list_knowledge_files(knowledge_base_id: str, user_id: str = Depends(_request_user_id)) -> list[KnowledgeFileSummary]:
        if store.get_knowledge_base(knowledge_base_id, user_id=user_id) is None: raise HTTPException(status_code=404, detail="Knowledge base not found")
        return store.list_knowledge_files(knowledge_base_id, user_id=user_id)

    @app.post("/api/knowledge-bases/{knowledge_base_id}/files", response_model=KnowledgeFileSummary, status_code=202)
    async def upload_knowledge_file(
        knowledge_base_id: str,
        file: UploadFile = File(..., description="One document to ingest"),
        user_id: str = Depends(_request_user_id),
    ) -> KnowledgeFileSummary:
        knowledge_base = store.get_knowledge_base(knowledge_base_id, user_id=user_id)
        if knowledge_base is None:
            raise HTTPException(status_code=404, detail="Knowledge base not found")
        if knowledge_base.status != "active":
            raise HTTPException(status_code=409, detail="Archived knowledge bases cannot accept new files")

        original = Path(file.filename or "upload").name
        suffix = Path(original).suffix.lower()
        allowed = {".txt", ".md", ".markdown", ".pdf", ".doc", ".docx", ".ppt", ".pptx"}
        if suffix not in allowed:
            await file.close()
            raise HTTPException(status_code=415, detail=f"Unsupported file type: {suffix or 'unknown'}")

        # The on-disk blob name is the opaque file id, so retaining Unicode
        # here is safe and keeps Chinese/Japanese names readable in the UI.
        # Only path separators, controls, and dot-directory names are removed.
        safe = re.sub(r"[\x00-\x1f\x7f]", "_", original)
        safe = safe.replace("/", "_").replace("\\", "_").strip()
        if safe in {"", ".", ".."}:
            safe = f"upload{suffix}"
        file_id = f"file_{__import__('uuid').uuid4().hex}"
        target_dir = _user_storage_dir(settings, user_id, knowledge_base_id)
        target_dir.mkdir(parents=True, exist_ok=True)
        tmp = target_dir / f".{file_id}.upload"
        storage_path = target_dir / f"{file_id}{suffix}"
        size = 0
        digest = hashlib.sha256()
        committed = False
        item: KnowledgeFileSummary | None = None
        try:
            # UploadFile is backed by a spooled temporary file. Read it in
            # bounded chunks so the application never copies the whole upload
            # into Python memory, and enforce the limit while writing.
            with tmp.open("wb") as output:
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > settings.knowledge_max_file_size:
                        raise HTTPException(status_code=413, detail="File exceeds configured size limit")
                    digest.update(chunk)
                    output.write(chunk)
            tmp.replace(storage_path)
            committed = True
            content_type = file.content_type or mimetypes.guess_type(safe)[0] or "application/octet-stream"
            item = store.create_knowledge_file(
                kb_id=knowledge_base_id,
                user_id=user_id,
                filename=safe,
                content_type=content_type,
                size=size,
                storage_path=str(storage_path),
                checksum=digest.hexdigest(),
                file_id=file_id,
            )
            try:
                ingestion.submit(item.id)
            except Exception:
                # Do not leave an orphaned database row or blob when the
                # background ingestion task cannot be scheduled.
                try:
                    paths = store.delete_knowledge_file(item.id, user_id=user_id)
                    _unlink_knowledge_artifacts(settings, paths)
                finally:
                    item = None
                raise
            return item
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to store file: {exc}") from exc
        finally:
            await file.close()
            tmp.unlink(missing_ok=True)
            if committed and item is None:
                _unlink_knowledge_artifacts(settings, (str(storage_path), None))

    @app.get("/api/knowledge-bases/{knowledge_base_id}/files/{file_id}", response_model=KnowledgeFileSummary)
    async def get_knowledge_file(knowledge_base_id: str, file_id: str, user_id: str = Depends(_request_user_id)) -> KnowledgeFileSummary:
        item = store.get_knowledge_file(file_id, user_id=user_id)
        if item is None or item.knowledge_base_id != knowledge_base_id: raise HTTPException(status_code=404, detail="Knowledge file not found")
        return item

    @app.patch("/api/knowledge-bases/{knowledge_base_id}/files/{file_id}", response_model=KnowledgeFileSummary)
    async def update_knowledge_file(knowledge_base_id: str, file_id: str, body: KnowledgeFileUpdate, user_id: str = Depends(_request_user_id)) -> KnowledgeFileSummary:
        item = store.get_knowledge_file(file_id, user_id=user_id)
        if item is None or item.knowledge_base_id != knowledge_base_id: raise HTTPException(status_code=404, detail="Knowledge file not found")
        result = store.update_knowledge_file(file_id, user_id=user_id, filename=body.original_filename)
        return result  # type: ignore[return-value]

    @app.delete("/api/knowledge-bases/{knowledge_base_id}/files/{file_id}")
    async def delete_knowledge_file(knowledge_base_id: str, file_id: str, user_id: str = Depends(_request_user_id)) -> dict[str, bool]:
        item = store.get_knowledge_file(file_id, user_id=user_id)
        if item is None or item.knowledge_base_id != knowledge_base_id: raise HTTPException(status_code=404, detail="Knowledge file not found")
        ingestion.cancel(file_id)
        await ingestion.wait_for_stop(file_id)
        paths = store.delete_knowledge_file(file_id, user_id=user_id)
        _unlink_knowledge_artifacts(settings, paths)
        return {"deleted": True}

    @app.get("/api/knowledge-bases/{knowledge_base_id}/files/{file_id}/content", response_model=KnowledgeFileContent)
    async def get_knowledge_file_content(knowledge_base_id: str, file_id: str, user_id: str = Depends(_request_user_id)) -> KnowledgeFileContent:
        item = store.get_knowledge_file(file_id, user_id=user_id)
        if item is None or item.knowledge_base_id != knowledge_base_id: raise HTTPException(status_code=404, detail="Knowledge file not found")
        row = store.get_knowledge_file_for_processing(file_id)
        return KnowledgeFileContent(**item.model_dump(), markdown=row["parsed_markdown"] if row else "")

    @app.get("/api/knowledge-bases/{knowledge_base_id}/files/{file_id}/progress", response_model=IngestionProgress)
    async def knowledge_file_progress(knowledge_base_id: str, file_id: str, user_id: str = Depends(_request_user_id)) -> IngestionProgress:
        item = store.get_knowledge_file(file_id, user_id=user_id)
        if item is None or item.knowledge_base_id != knowledge_base_id: raise HTTPException(status_code=404, detail="Knowledge file not found")
        result = store.get_ingestion_progress(file_id, user_id=user_id)
        if result is None: raise HTTPException(status_code=404, detail="Ingestion job not found")
        return result

    @app.get("/api/sessions/{session_id}/events")
    async def session_events(
        session_id: str,
        user_id: str = Depends(_request_user_id),
        after: int = Query(default=0, ge=0),
        limit: int = Query(default=500, ge=1, le=2000),
    ) -> list[dict[str, Any]]:
        return store.list_events(
            session_id,
            limit,
            after_sequence=after,
            user_id=user_id,
        )

    async def durable_event_stream(
        session_id: str,
        user_id: str,
        after: int,
    ):
        store.get_session(session_id, user_id=user_id)
        queue = broker.subscribe(session_id)
        cursor = after
        try:
            while True:
                backlog = store.list_events(
                    session_id,
                    500,
                    after_sequence=cursor,
                    user_id=user_id,
                )
                if not backlog:
                    break
                for event in backlog:
                    cursor = max(cursor, int(event["seq"]))
                    yield event
                if len(backlog) < 500:
                    break

            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15)
                except TimeoutError:
                    yield None
                    continue
                if event is None:
                    while True:
                        backlog = store.list_events(
                            session_id,
                            500,
                            after_sequence=cursor,
                            user_id=user_id,
                        )
                        for item in backlog:
                            cursor = max(cursor, int(item["seq"]))
                            yield item
                        if len(backlog) < 500:
                            break
                    continue
                if event.seq is None or event.seq <= cursor:
                    continue
                cursor = event.seq
                yield event.model_dump(mode="json")
        finally:
            broker.unsubscribe(session_id, queue)

    @app.get("/api/sessions/{session_id}/stream")
    async def stream_session(
        session_id: str,
        request: Request,
        user_id: str = Depends(_request_user_id),
        after: int = Query(default=0, ge=0),
    ) -> StreamingResponse:
        last_event_id = request.headers.get("last-event-id")
        if last_event_id and last_event_id.isdigit():
            after = max(after, int(last_event_id))
        store.get_session(session_id, user_id=user_id)

        async def generate():
            async for event in durable_event_stream(session_id, user_id, after):
                if event is None:
                    yield ": heartbeat\n\n"
                    continue
                yield (
                    f"id: {event['seq']}\n"
                    "event: event\n"
                    f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                )

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/chat/stream")
    async def chat_stream(http_request: Request) -> StreamingResponse:
        try:
            payload = await http_request.json()
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON") from exc
        try:
            # AG-UI clients often put tenant metadata in the body, while the
            # Cordis connection plugin sends it as a request header/query.
            # Resolve the latter here and make it authoritative.
            header_user_id = _request_header_user_id(http_request)
            query_user_id = (
                _validated_user_id(http_request.query_params["user_id"])
                if "user_id" in http_request.query_params
                else None
            )
            request = adapt_chat_request(
                payload,
                user_id_override=header_user_id or query_user_id,
            )
        except (TypeError, ValueError, ValidationError) as exc:
            detail = str(exc)
            raise HTTPException(status_code=422, detail=detail) from exc
        raw_after = http_request.query_params.get("after", "0") or "0"
        try:
            requested_after = int(raw_after)
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail="after must be an integer") from exc
        if requested_after < 0:
            requested_after = 0

        try:
            started = runs.start(request)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        cursor = parse_sse_cursor(http_request.headers.get("last-event-id"))
        resume_sequence: int | None = None
        resume_frame: int | None = None
        stream_after = requested_after
        if cursor is not None:
            cursor_sequence, cursor_frame = cursor
            # An explicit query cursor can intentionally start later than the
            # header. Otherwise honor the more precise Last-Event-ID cursor.
            if cursor_sequence > requested_after or (
                cursor_sequence == requested_after and cursor_frame is not None
            ):
                resume_sequence = cursor_sequence
                resume_frame = cursor_frame
                stream_after = cursor_sequence if cursor_frame is None else cursor_sequence - 1

        async def generate():
            projection = AGUIProjection(run_id=started.run_id, thread_id=started.session_id)

            # Rebuild the projection state without emitting frames that the
            # client has already received. This matters when a reconnect lands
            # after TEXT_MESSAGE_CONTENT: a later TEXT_MESSAGE_END must still
            # refer to the original assistant message and accumulated text.
            if resume_sequence is not None:
                history_end = resume_sequence if resume_frame is None else resume_sequence - 1
                history_cursor = 0
                while history_cursor < history_end:
                    history = store.list_events(
                        started.session_id,
                        500,
                        after_sequence=history_cursor,
                        user_id=started.user_id,
                    )
                    if not history:
                        break
                    for item in history:
                        sequence = int(item["seq"])
                        history_cursor = max(history_cursor, sequence)
                        if sequence > history_end:
                            break
                        if item["run_id"] == started.run_id:
                            projection.project(item)
                    if len(history) < 500 or history_cursor >= history_end:
                        break

            async for event in durable_event_stream(
                started.session_id,
                started.user_id,
                stream_after,
            ):
                if event is None:
                    yield ": heartbeat\n\n"
                    continue
                if event["run_id"] != started.run_id:
                    continue
                projected = projection.project(event)
                sequence = int(event["seq"]) if event.get("seq") is not None else None
                for index, agui_event in enumerate(projected):
                    if (
                        resume_sequence is not None
                        and sequence == resume_sequence
                        and resume_frame is not None
                        and index <= resume_frame
                    ):
                        continue
                    if sequence is None:
                        frame_id = None
                    elif len(projected) == 1:
                        frame_id = str(sequence)
                    else:
                        frame_id = f"{sequence}:{index}"
                    yield sse_frame(agui_event, frame_id=frame_id)
                if event["type"] in {"run_completed", "run_failed", "run_cancelled"}:
                    break

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache, no-transform",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
                "X-Content-Type-Options": "nosniff",
            },
        )

    @app.get("/api/threads/{thread_id}/events")
    async def thread_events(
        thread_id: str,
        user_id: str = Depends(_request_user_id),
    ) -> list[dict[str, Any]]:
        return store.list_events(thread_id, user_id=user_id)

    @app.get(
        "/api/answers/{answer_id}/citations/{citation_id}",
        response_model=CitationDetail,
    )
    async def citation_detail(
        answer_id: str, citation_id: str, request: Request,
        user_id: str = Depends(_request_user_id),
    ) -> CitationDetail:
        answer = store.get_answer(answer_id)
        if answer is None:
            raise HTTPException(status_code=404, detail="Answer not found")
        store.get_session(answer["thread_id"], user_id=user_id)
        citation = next(
            (item for item in answer["citations"] if item.id == citation_id), None
        )
        if citation is None:
            raise HTTPException(status_code=404, detail="Citation not found")
        evidence_map = store.get_evidence(citation.evidence_ids)
        resolved_evidence = [
            evidence_map[item_id]
            for item_id in citation.evidence_ids
            if item_id in evidence_map
        ]
        if len(resolved_evidence) != len(citation.evidence_ids):
            raise HTTPException(status_code=409, detail="Citation evidence is incomplete")
        if not all([await authorizer.can_read(request, item) for item in resolved_evidence]):
            raise HTTPException(status_code=403, detail="Evidence access denied")
        return CitationDetail(
            **citation.model_dump(),
            evidence=resolved_evidence,
        )

    return app


app = create_app()
