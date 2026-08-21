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
        assert response.json()["answer"] == "A direct unsourced answer."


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
        replay = client.get(
            f"/api/sessions/{started['session_id']}/events",
            params={"user_id": "user-a", "after": events[-2]["seq"]},
        ).json()
        assert [event["type"] for event in replay] == ["run_completed"]
        sessions = client.get("/api/sessions", params={"user_id": "user-a"}).json()
        assert sessions[0]["session_id"] == started["session_id"]
        forbidden = client.get(
            f"/api/sessions/{started['session_id']}/events",
            params={"user_id": "user-b"},
        )
        assert forbidden.status_code == 403
