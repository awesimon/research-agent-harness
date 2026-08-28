import asyncio
from pathlib import Path

from pydantic import BaseModel

from app.db import SQLiteStore
from app.harness.citations import citation_marker
from app.harness.context import ContextCompiler
from app.harness.loop import AgentHarness
from app.harness.skills import SkillManager
from app.harness.tools import ToolRegistry, ToolSpec
from app.models import Evidence, LLMResponse, SourceLocator, ToolCall, ToolExecutionResult


class QueryInput(BaseModel):
    query: str


def evidence(item_id: str, value: str) -> Evidence:
    return Evidence(
        id=item_id,
        source_type="test",
        source_object_id=item_id,
        title=f"Evidence {value}",
        uri=f"https://example.test/{item_id}",
        locator=SourceLocator(label="test"),
        excerpt=f"Independent source {value} supports the result.",
        summary=f"Source {value} supports the result.",
        content_hash=f"hash-{value}",
    )


class ParallelPlanningLLM:
    def __init__(self):
        self.calls = 0

    async def complete(self, messages, tools):
        self.calls += 1
        if self.calls == 1:
            return LLMResponse(
                tool_calls=[
                    ToolCall(id="a", name="search_a", arguments={"query": "distinct A"}),
                    ToolCall(id="b", name="search_b", arguments={"query": "distinct B"}),
                ]
            )
        return LLMResponse(
            content=(
                "Independent source A supports the result. "
                f"{citation_marker('turn0block0')} "
                "Independent source B supports the result. "
                f"{citation_marker('turn1block0')}"
            )
        )


class DuplicatePlanningLLM:
    def __init__(self):
        self.calls = 0

    async def complete(self, messages, tools):
        self.calls += 1
        if self.calls == 1:
            return LLMResponse(
                tool_calls=[
                    ToolCall(id="a", name="search", arguments={"query": "same"}),
                    ToolCall(id="b", name="search", arguments={"query": "same"}),
                ]
            )
        return LLMResponse(
            content=(
                "Independent source A supports the result. "
                + citation_marker("turn0block0")
            )
        )


def test_independent_tools_execute_concurrently(tmp_path: Path) -> None:
    async def scenario() -> None:
        store = SQLiteStore(tmp_path / "parallel.db")
        registry = ToolRegistry(max_parallel=2)
        both_started = asyncio.Event()
        starts = 0

        async def handler(request: BaseModel) -> ToolExecutionResult:
            nonlocal starts
            parsed = QueryInput.model_validate(request)
            starts += 1
            if starts == 2:
                both_started.set()
            await asyncio.wait_for(both_started.wait(), timeout=0.5)
            suffix = "a" if parsed.query.endswith("A") else "b"
            item = evidence(f"ev_{suffix}", suffix.upper())
            return ToolExecutionResult(content=f"EVIDENCE_ID: {item.id}", evidence=[item])

        for name in ("search_a", "search_b"):
            registry.register(
                ToolSpec(
                    name=name,
                    description=name,
                    input_model=QueryInput,
                    handler=handler,
                    kind="retrieval",
                    best_for=f"Only evidence need {name[-1].upper()}.",
                )
            )
        harness = AgentHarness(
            llm=ParallelPlanningLLM(),
            tools=registry,
            store=store,
            context=ContextCompiler(SkillManager(tmp_path / "skills")),
        )
        result = await harness.run("compare A and B", require_sources=True)
        assert result.validation.annotation_valid
        assert {item.evidence_ids[0] for item in result.citations} == {"ev_a", "ev_b"}
        store.close()

    asyncio.run(scenario())


def test_equivalent_tool_calls_are_deduplicated(tmp_path: Path) -> None:
    async def scenario() -> None:
        store = SQLiteStore(tmp_path / "dedupe.db")
        registry = ToolRegistry()
        executions = 0

        async def handler(_: BaseModel) -> ToolExecutionResult:
            nonlocal executions
            executions += 1
            item = evidence("ev_a", "A")
            return ToolExecutionResult(content="EVIDENCE_ID: ev_a", evidence=[item])

        registry.register(
            ToolSpec(
                name="search",
                description="search",
                input_model=QueryInput,
                handler=handler,
            )
        )
        harness = AgentHarness(
            llm=DuplicatePlanningLLM(),
            tools=registry,
            store=store,
            context=ContextCompiler(SkillManager(tmp_path / "skills")),
        )
        result = await harness.run("find one thing", require_sources=True)
        assert executions == 1
        assert result.validation.annotation_valid
        duplicate_results = [
            event
            for event in store.list_events(result.session_id)
            if event["type"] == "tool_result"
            and event["payload"].get("metadata", {}).get("reason") == "duplicate_tool_call"
        ]
        assert len(duplicate_results) == 1
        store.close()

    asyncio.run(scenario())
