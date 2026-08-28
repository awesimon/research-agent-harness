from pathlib import Path
import asyncio
import json
import time

from fastapi.testclient import TestClient

from app.config import Settings
from app.db import SQLiteStore
from app.main import create_app
from app.models import LLMResponse


class SimpleLLM:
    async def complete(self, messages, tools):
        return LLMResponse(content="A direct unsourced answer.", stop_reason="end_turn")


def settings(tmp_path: Path) -> Settings:
    return Settings(
        llm_base_url="https://example.test",
        llm_api_key="test-key",
        llm_model="test-model",
        llm_api_style="anthropic",
        llm_auth_mode="bearer",
        llm_timeout_seconds=5,
        max_agent_turns=4,
        max_tool_calls=4,
        max_retrieval_rounds=2,
        max_parallel_tools=2,
        tool_timeout_seconds=5,
        database_path=tmp_path / "api.db",
        skills_path=tmp_path / "skills",
        ncbi_email="test@example.com",
        ncbi_api_key=None,
        arxiv_contact_email="test@example.com",
        knowledge_storage_path=tmp_path / "knowledge",
        knowledge_max_file_size=1024 * 1024,
        skill_sandbox_backend="unsafe-local",
    )


def test_health_tool_catalog_and_chat_endpoint(tmp_path: Path) -> None:
    app = create_app(settings=settings(tmp_path), llm=SimpleLLM())
    with TestClient(app) as client:
        manifest = client.get("/manifest.webmanifest")
        assert manifest.status_code == 200
        assert manifest.headers["content-type"].startswith("application/manifest+json")
        assert manifest.json()["name"] == "Research Agent Harness"

        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["model"] == "test-model"
        assert {tool["name"] for tool in client.get("/api/tools").json()} == {
            "load_skill",
            "read_skill_resource",
            "run_skill_script",
            "openalex_search",
            "arxiv_search",
            "ncbi_pubmed_search",
        }
        response = client.post(
            "/api/chat",
            json={"message": "hello", "require_sources": False},
        )
        assert response.status_code == 200
        assert response.json()["content"] == [
            {
                "type": "output_text",
                "text": "A direct unsourced answer.",
                "annotations": [],
            }
        ]


def test_durable_run_session_history_and_user_ownership(tmp_path: Path) -> None:
    app = create_app(settings=settings(tmp_path), llm=SimpleLLM())
    with TestClient(app) as client:
        started_response = client.post(
            "/api/runs",
            json={
                "message": "durable hello",
                "user_id": "user-a",
                "require_sources": False,
            },
        )
        assert started_response.status_code == 202
        started = started_response.json()
        assert started["turn_index"] == 0

        for _ in range(100):
            run = client.get(
                f"/api/runs/{started['run_id']}",
                params={"user_id": "user-a"},
            ).json()
            if run["status"] == "completed":
                break
            time.sleep(0.01)
        assert run["status"] == "completed"

        events = client.get(
            f"/api/sessions/{started['session_id']}/events",
            params={"user_id": "user-a"},
        ).json()
        assert events[-1]["type"] == "run_completed"
        assert {event["conversation_turn"] for event in events} == {0}
        replay = client.get(
            f"/api/sessions/{started['session_id']}/events",
            params={"user_id": "user-a", "after": events[-2]["seq"]},
        ).json()
        assert [event["type"] for event in replay] == ["run_completed"]
        sessions = client.get("/api/sessions", params={"user_id": "user-a"}).json()
        assert sessions[0]["session_id"] == started["session_id"]
        assert sessions[0]["running"] is False
        assert sessions[0]["active_run_id"] is None
        forbidden = client.get(
            f"/api/sessions/{started['session_id']}/events",
            params={"user_id": "user-b"},
        )
        assert forbidden.status_code == 403


def test_session_summary_exposes_durable_active_run(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "active.db")
    run = store.create_run(
        run_id="run-active",
        session_id="session-active",
        user_id="user-a",
        message="keep running",
    )
    summary = store.get_session("session-active", user_id="user-a")
    assert summary is not None
    assert summary.running is True
    assert summary.active_run_id == run.run_id
    assert summary.active_run_turn == run.turn_index == 0

    store.update_run(run.run_id, status="completed")
    settled = store.get_session("session-active", user_id="user-a")
    assert settled is not None
    assert settled.running is False
    assert settled.active_run_id is None
    store.close()


def test_repeated_runs_get_stable_conversation_turns(tmp_path: Path) -> None:
    app = create_app(settings=settings(tmp_path), llm=SimpleLLM())
    with TestClient(app) as client:
        first = client.post(
            "/api/runs",
            json={"message": "first", "user_id": "user-a", "require_sources": False},
        ).json()
        session_id = first["session_id"]

        for _ in range(100):
            first_info = client.get(
                f"/api/runs/{first['run_id']}", params={"user_id": "user-a"}
            ).json()
            if first_info["status"] == "completed":
                break
            time.sleep(0.01)

        second = client.post(
            "/api/runs",
            json={
                "message": "second",
                "user_id": "user-a",
                "session_id": session_id,
                "require_sources": False,
            },
        ).json()
        assert (first["turn_index"], second["turn_index"]) == (0, 1)

        for _ in range(100):
            second_info = client.get(
                f"/api/runs/{second['run_id']}", params={"user_id": "user-a"}
            ).json()
            if second_info["status"] == "completed":
                break
            time.sleep(0.01)

        events = client.get(
            f"/api/sessions/{session_id}/events", params={"user_id": "user-a"}
        ).json()
        starts = [event for event in events if event["type"] == "run_started"]
        assert [event["conversation_turn"] for event in starts] == [0, 1]


def test_workspace_projects_and_recent_sessions(tmp_path: Path) -> None:
    app = create_app(settings=settings(tmp_path), llm=SimpleLLM())
    with TestClient(app) as client:
        created = client.post(
            "/api/workspaces",
            params={"user_id": "user-a"},
            json={"title": "research-project"},
        )
        assert created.status_code == 200
        workspace = created.json()["workspace"]
        assert workspace["title"] == "research-project"
        assert workspace["path"].startswith("project://ws_")
        assert created.json()["created"] is True

        duplicate = client.post(
            "/api/workspaces",
            params={"user_id": "user-a"},
            json={"title": "research-project"},
        )
        assert duplicate.json()["created"] is False
        assert duplicate.json()["workspace"]["workspace_id"] == workspace["workspace_id"]

        project_run = client.post(
            "/api/runs",
            json={
                "message": "project question",
                "user_id": "user-a",
                "workspace_id": workspace["workspace_id"],
                "require_sources": False,
            },
        ).json()
        recent_run = client.post(
            "/api/runs",
            json={
                "message": "recent question",
                "user_id": "user-a",
                "require_sources": False,
            },
        ).json()

        sessions = client.get("/api/sessions", params={"user_id": "user-a"}).json()
        by_id = {item["session_id"]: item for item in sessions}
        assert by_id[project_run["session_id"]]["workspace_id"] == workspace["workspace_id"]
        assert by_id[recent_run["session_id"]]["workspace_id"] is None
        listed = client.get("/api/workspaces", params={"user_id": "user-a"}).json()
        assert listed[0]["session_ids"] == [project_run["session_id"]]

        renamed = client.patch(
            f"/api/workspaces/{workspace['workspace_id']}",
            params={"user_id": "user-a"},
            json={"title": "Literature"},
        )
        assert renamed.json()["title"] == "Literature"

        deleted = client.delete(
            f"/api/workspaces/{workspace['workspace_id']}",
            params={"user_id": "user-a"},
        )
        assert deleted.json() == {"deleted": True}
        sessions = client.get("/api/sessions", params={"user_id": "user-a"}).json()
        assert all(item["workspace_id"] is None for item in sessions)


def _parse_sse(text: str) -> list[dict[str, object]]:
    events: list[dict[str, object]] = []
    for block in text.split("\n\n"):
        fields: dict[str, object] = {}
        data: list[str] = []
        for line in block.splitlines():
            if line.startswith("id:"):
                fields["id"] = line[3:].strip()
            elif line.startswith("event:"):
                fields["event"] = line[6:].strip()
            elif line.startswith("data:"):
                data.append(line[5:].lstrip())
        if data:
            fields["data"] = json.loads("\n".join(data))
            events.append(fields)
    return events


def _wait_for_file(client: TestClient, kb_id: str, file_id: str, user_id: str) -> dict[str, object]:
    for _ in range(100):
        response = client.get(
            f"/api/knowledge-bases/{kb_id}/files/{file_id}/progress",
            params={"user_id": user_id},
        )
        assert response.status_code == 200
        progress = response.json()
        if progress["status"] in {"completed", "failed", "cancelled"}:
            return progress
        time.sleep(0.01)
    raise AssertionError("ingestion did not reach a terminal state")


def test_run_id_retries_are_idempotent_and_owner_bound(tmp_path: Path) -> None:
    app = create_app(settings=settings(tmp_path), llm=SimpleLLM())
    with TestClient(app) as client:
        payload = {
            "run_id": "retry-run",
            "session_id": "retry-session",
            "user_id": "user-a",
            "message": "hello",
            "require_sources": False,
        }
        first = client.post("/api/runs", json=payload)
        second = client.post("/api/runs", json=payload)
        assert first.status_code == second.status_code == 202
        first_body = first.json()
        second_body = second.json()
        assert second_body["run_id"] == first_body["run_id"] == "retry-run"
        assert second_body["session_id"] == first_body["session_id"] == "retry-session"
        assert second_body["user_id"] == first_body["user_id"] == "user-a"
        assert second_body["turn_index"] == first_body["turn_index"] == 0

        other_user = {**payload, "user_id": "user-b"}
        assert client.post("/api/runs", json=other_user).status_code == 403

        other_session = {**payload, "session_id": "another-session"}
        conflict = client.post("/api/runs", json=other_session)
        assert conflict.status_code == 409

        events = client.get(
            "/api/sessions/retry-session/events",
            params={"user_id": "user-a"},
        ).json()
        assert len([event for event in events if event["run_id"] == "retry-run" and event["type"] == "run_queued"]) == 1


def test_agui_stream_resumes_from_numeric_and_projected_frame_cursors(tmp_path: Path) -> None:
    app = create_app(settings=settings(tmp_path), llm=SimpleLLM())
    payload = {
        "threadId": "resume-thread",
        "runId": "resume-run",
        "messages": [{"role": "user", "content": "hello"}],
        "metadata": {"user_id": "user-a"},
    }
    with TestClient(app) as client:
        with client.stream("POST", "/api/chat/stream", json=payload) as response:
            assert response.status_code == 200
            initial = _parse_sse(response.read().decode("utf-8"))

        numeric_cursor = next(event["id"] for event in initial if event["data"]["type"] == "RUN_STARTED")
        with client.stream(
            "POST",
            "/api/chat/stream",
            headers={"Last-Event-ID": str(numeric_cursor)},
            json=payload,
        ) as response:
            assert response.status_code == 200
            numeric_replay = _parse_sse(response.read().decode("utf-8"))
        numeric_types = [event["data"]["type"] for event in numeric_replay]
        assert "RUN_STARTED" not in numeric_types
        assert numeric_types[-2:] == ["TEXT_MESSAGE_END", "RUN_FINISHED"]

        content_event = next(
            event for event in initial if event["data"]["type"] == "TEXT_MESSAGE_CONTENT"
        )
        with client.stream(
            "POST",
            "/api/chat/stream",
            headers={"Last-Event-ID": str(content_event["id"])},
            json=payload,
        ) as response:
            assert response.status_code == 200
            frame_replay = _parse_sse(response.read().decode("utf-8"))
        frame_types = [event["data"]["type"] for event in frame_replay]
        assert frame_types == ["TEXT_MESSAGE_END", "RUN_FINISHED"]


def test_chat_stream_rejects_invalid_after_before_starting_a_run(tmp_path: Path) -> None:
    app = create_app(settings=settings(tmp_path), llm=SimpleLLM())
    with TestClient(app) as client:
        response = client.post(
            "/api/chat/stream?after=not-an-integer",
            json={
                "runId": "invalid-after-run",
                "messages": [{"role": "user", "content": "hello"}],
                "metadata": {"user_id": "user-a"},
            },
        )
        assert response.status_code == 422
        assert client.get("/api/sessions", params={"user_id": "user-a"}).json() == []


def test_agui_chat_stream_projects_events_and_accepts_thread_run_envelope(tmp_path: Path) -> None:
    app = create_app(settings=settings(tmp_path), llm=SimpleLLM())
    with TestClient(app) as client:
        with client.stream(
            "POST",
            "/api/chat/stream",
            json={
                "threadId": "thread-agui",
                "runId": "run-agui",
                "messages": [{"role": "user", "content": "hello"}],
                "metadata": {"user_id": "user-a"},
                "knowledgeBaseIds": [],
            },
        ) as response:
            assert response.status_code == 200
            events = _parse_sse(response.read().decode("utf-8"))

        data = [event["data"] for event in events]
        event_types = [item["type"] for item in data]
        assert event_types[0] == "RUN_STARTED"
        assert event_types[-4:] == [
            "TEXT_MESSAGE_START",
            "TEXT_MESSAGE_CONTENT",
            "TEXT_MESSAGE_END",
            "RUN_FINISHED",
        ]
        assert all(item["type"] == "CUSTOM" for item in data[1:-4])
        assert {item["name"] for item in data[1:-4]} >= {"routing_decision", "turn_started"}
        assert all(item["runId"] == "run-agui" for item in data)
        assert all(item["threadId"] == "thread-agui" for item in data)
        assert data[-3]["delta"] == "A direct unsourced answer."


def test_knowledge_base_and_file_crud_ingestion_progress_and_isolation(tmp_path: Path) -> None:
    app = create_app(settings=settings(tmp_path), llm=SimpleLLM())
    with TestClient(app) as client:
        created = client.post(
            "/api/knowledge-bases",
            params={"user_id": "user-a"},
            json={"name": "Research", "description": "papers"},
        )
        assert created.status_code == 201
        kb = created.json()
        kb_id = kb["id"]
        assert kb["file_count"] == 0

        renamed = client.patch(
            f"/api/knowledge-bases/{kb_id}",
            params={"user_id": "user-a"},
            json={"name": "Research v2"},
        )
        assert renamed.status_code == 200
        assert renamed.json()["name"] == "Research v2"

        uploaded = client.post(
            f"/api/knowledge-bases/{kb_id}/files",
            params={"user_id": "user-a"},
            files={"file": ("notes.txt", b"# Notes\n\nhello knowledge base", "text/plain")},
        )
        assert uploaded.status_code == 202
        file = uploaded.json()
        file_id = file["id"]
        assert file["status"] == "queued"

        progress = _wait_for_file(client, kb_id, file_id, "user-a")
        assert progress["status"] == "completed"
        assert progress["progress"] == 100
        assert progress["parse_progress"] == 100
        assert progress["vector_progress"] == 100
        assert progress["total_units"] >= 1

        listed = client.get(
            f"/api/knowledge-bases/{kb_id}/files", params={"user_id": "user-a"}
        )
        assert listed.status_code == 200
        assert listed.json()[0]["chunk_count"] >= 1

        content = client.get(
            f"/api/knowledge-bases/{kb_id}/files/{file_id}/content",
            params={"user_id": "user-a"},
        )
        assert content.status_code == 200
        assert "hello knowledge base" in content.json()["markdown"]

        forbidden_list = client.get(
            f"/api/knowledge-bases/{kb_id}/files", params={"user_id": "user-b"}
        )
        assert forbidden_list.status_code == 404
        forbidden_file = client.get(
            f"/api/knowledge-bases/{kb_id}/files/{file_id}",
            params={"user_id": "user-b"},
        )
        assert forbidden_file.status_code == 404

        storage_files = list((tmp_path / "knowledge").rglob(f"{file_id}*"))
        assert storage_files
        renamed_file = client.patch(
            f"/api/knowledge-bases/{kb_id}/files/{file_id}",
            params={"user_id": "user-a"},
            json={"original_filename": "renamed.txt"},
        )
        assert renamed_file.status_code == 200
        assert renamed_file.json()["original_filename"] == "renamed.txt"

        deleted_file = client.delete(
            f"/api/knowledge-bases/{kb_id}/files/{file_id}",
            params={"user_id": "user-a"},
        )
        assert deleted_file.status_code == 200
        assert deleted_file.json() == {"deleted": True}
        assert not list((tmp_path / "knowledge").rglob(f"{file_id}*"))

        deleted_kb = client.delete(
            f"/api/knowledge-bases/{kb_id}", params={"user_id": "user-a"}
        )
        assert deleted_kb.status_code == 200
        assert client.get("/api/knowledge-bases", params={"user_id": "user-a"}).json() == []


def test_user_identity_headers_are_validated_and_uploads_use_hashed_storage_partition(tmp_path: Path) -> None:
    app = create_app(settings=settings(tmp_path), llm=SimpleLLM())
    with TestClient(app) as client:
        assert client.get(
            "/api/knowledge-bases", headers={"x-rag-user": "../outside"}
        ).status_code == 422
        assert client.get(
            "/api/knowledge-bases", headers={"x-user-id": "   "}
        ).status_code == 422
        assert client.get(
            "/api/knowledge-bases", headers={"x-rag-user": "a\\b"}
        ).status_code == 422

        created = client.post(
            "/api/knowledge-bases",
            headers={"x-rag-user": "tenant.with-unusual-but-valid?"},
            json={"name": "Header tenant"},
        )
        assert created.status_code == 201
        kb_id = created.json()["id"]
        uploaded = client.post(
            f"/api/knowledge-bases/{kb_id}/files",
            headers={"x-rag-user": "tenant.with-unusual-but-valid?"},
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        assert uploaded.status_code == 202
        file_id = uploaded.json()["id"]
        assert list((tmp_path / "knowledge").rglob(f"{file_id}*"))
        assert not (tmp_path / "knowledge" / "tenant").exists()


def test_registered_skill_script_tool_executes_discovered_script(tmp_path: Path) -> None:
    skill_dir = tmp_path / "skills" / "demo"
    scripts = skill_dir / "scripts"
    scripts.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        """---
name: demo
description: Run a deterministic demo script when requested.
---
Run `scripts/echo.py` with the requested value.
""",
        encoding="utf-8",
    )
    (scripts / "echo.py").write_text(
        "import sys\nprint('value=' + sys.argv[1])\n",
        encoding="utf-8",
    )
    app = create_app(settings=settings(tmp_path), llm=SimpleLLM())

    loaded = asyncio.run(app.state.tools.execute("load_skill", {"name": "demo"}))
    executed = asyncio.run(
        app.state.tools.execute(
            "run_skill_script",
            {"skill": "demo", "script": "scripts/echo.py", "arguments": ["ok"]},
        )
    )

    assert loaded.is_error is False
    assert "scripts/echo.py" in loaded.content
    assert executed.is_error is False
    assert "value=ok" in executed.content
