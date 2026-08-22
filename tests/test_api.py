from pathlib import Path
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
    )


def test_health_tool_catalog_and_chat_endpoint(tmp_path: Path) -> None:
    app = create_app(settings=settings(tmp_path), llm=SimpleLLM())
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["model"] == "test-model"
        assert {tool["name"] for tool in client.get("/api/tools").json()} == {
            "load_skill",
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
