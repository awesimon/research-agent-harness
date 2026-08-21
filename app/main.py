from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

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
)
from app.runtime import EventBroker, RunManager
from app.tools.arxiv import ArxivSearchInput, ArxivSearchTool
from app.tools.ncbi import PubMedSearchInput, PubMedSearchTool
from app.tools.openalex import OpenAlexSearchInput, OpenAlexSearchTool


class LoadSkillInput(BaseModel):
    name: str = Field(description="Exact skill name from the available skills catalog")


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


def create_app(
    *,
    settings: Settings | None = None,
    llm: LLMClient | None = None,
    store: SQLiteStore | None = None,
    authorizer: EvidenceAuthorizer | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    store = store or SQLiteStore(settings.database_path)
    skills = SkillManager(settings.skills_path)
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
        return ToolExecutionResult(
            content=(
                f"Loaded skill '{skill.info.name}'. Follow this playbook for the current task:\n\n"
                f"{skill.content}"
            ),
            metadata={"skill": skill.info.name, "allowed_tools": skill.info.allowed_tools},
        )

    registry.register(
        ToolSpec(
            name="load_skill",
            description="Load the full instructions for one relevant installed skill.",
            input_model=LoadSkillInput,
            handler=load_skill,
            kind="workflow",
            best_for="Load once only when a listed skill clearly matches the user's requested workflow.",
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
        yield
        await runs.close()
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
        return [tool.model_dump(mode="json") for tool in registry.list()]

    @app.get("/api/skills")
    async def list_skills() -> list[dict[str, Any]]:
        return [skill.model_dump(mode="json") for skill in skills.list()]

    @app.post("/api/chat", response_model=ChatResponse)
    async def chat(request: ChatRequest) -> ChatResponse:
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
            )
        except SessionOwnershipError:
            raise
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.post("/api/runs", response_model=RunStartResponse, status_code=202)
    async def start_run(request: ChatRequest) -> RunStartResponse:
        return runs.start(request)

    @app.get("/api/runs/{run_id}", response_model=RunInfo)
    async def get_run(
        run_id: str,
        user_id: str = Query(default="anonymous", min_length=1, max_length=200),
    ) -> RunInfo:
        result = store.get_run(run_id, user_id=user_id)
        if result is None:
            raise HTTPException(status_code=404, detail="Run not found")
        return result

    @app.delete("/api/runs/{run_id}", status_code=202)
    async def cancel_run(
        run_id: str,
        user_id: str = Query(default="anonymous", min_length=1, max_length=200),
    ) -> dict[str, Any]:
        run = store.get_run(run_id, user_id=user_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Run not found")
        return {"run_id": run_id, "cancel_requested": runs.cancel(run_id, user_id=user_id)}

    @app.get("/api/sessions", response_model=list[SessionSummary])
    async def list_sessions(
        user_id: str = Query(default="anonymous", min_length=1, max_length=200),
        limit: int = Query(default=50, ge=1, le=200),
    ) -> list[SessionSummary]:
        return store.list_sessions(user_id, limit)

    @app.get("/api/workspaces", response_model=list[WorkspaceSummary])
    async def list_workspaces(
        user_id: str = Query(default="anonymous", min_length=1, max_length=200),
    ) -> list[WorkspaceSummary]:
        return store.list_workspaces(user_id)

    @app.post("/api/workspaces")
    async def create_workspace(
        request: WorkspaceCreateInput,
        user_id: str = Query(default="anonymous", min_length=1, max_length=200),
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
        user_id: str = Query(default="anonymous", min_length=1, max_length=200),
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
        user_id: str = Query(default="anonymous", min_length=1, max_length=200),
    ) -> dict[str, bool]:
        store.delete_workspace(workspace_id=workspace_id, user_id=user_id)
        return {"deleted": True}

    @app.put("/api/workspaces/order")
    async def reorder_workspaces(
        request: WorkspaceOrderInput,
        user_id: str = Query(default="anonymous", min_length=1, max_length=200),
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
        user_id: str = Query(default="anonymous", min_length=1, max_length=200),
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

    @app.get("/api/sessions/{session_id}/events")
    async def session_events(
        session_id: str,
        user_id: str = Query(default="anonymous", min_length=1, max_length=200),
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
        user_id: str = Query(default="anonymous", min_length=1, max_length=200),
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
    async def chat_stream(request: ChatRequest) -> StreamingResponse:
        started = runs.start(request)

        async def generate():
            async for event in durable_event_stream(
                started.session_id,
                started.user_id,
                0,
            ):
                if event is None or event["run_id"] != started.run_id:
                    continue
                event_type = event["type"]
                if event_type == "run_completed":
                    yield f"event: result\ndata: {json.dumps(event['payload'], ensure_ascii=False)}\n\n"
                    yield "event: done\ndata: {}\n\n"
                    break
                if event_type == "run_failed":
                    yield f"event: error\ndata: {json.dumps(event['payload'], ensure_ascii=False)}\n\n"
                    yield "event: done\ndata: {}\n\n"
                    break
                yield f"event: event\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
        )

    @app.get("/api/threads/{thread_id}/events")
    async def thread_events(
        thread_id: str,
        user_id: str = Query(default="anonymous", min_length=1, max_length=200),
    ) -> list[dict[str, Any]]:
        return store.list_events(thread_id, user_id=user_id)

    @app.get(
        "/api/answers/{answer_id}/citations/{citation_id}",
        response_model=CitationDetail,
    )
    async def citation_detail(
        answer_id: str, citation_id: str, request: Request
    ) -> CitationDetail:
        answer = store.get_answer(answer_id)
        if answer is None:
            raise HTTPException(status_code=404, detail="Answer not found")
        user_id = request.query_params.get("user_id") or request.headers.get(
            "x-user-id", "anonymous"
        )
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
        if not all([await authorizer.can_read(request, item) for item in resolved_evidence]):
            raise HTTPException(status_code=403, detail="Evidence access denied")
        return CitationDetail(
            **citation.model_dump(),
            evidence=resolved_evidence,
        )

    return app


app = create_app()
