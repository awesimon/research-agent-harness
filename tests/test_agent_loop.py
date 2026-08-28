import asyncio
from pathlib import Path

from pydantic import BaseModel, Field

from app.db import SQLiteStore
from app.harness.citations import CITATION_START, citation_marker
from app.harness.context import ContextCompiler
from app.harness.loop import AgentHarness
from app.harness.skills import SkillManager
from app.harness.tools import ToolRegistry, ToolSpec
from app.models import (
    ChatMessage,
    Evidence,
    LLMResponse,
    SourceLocator,
    ToolCall,
    ToolExecutionResult,
    HarnessEvent,
)


class SearchInput(BaseModel):
    query: str = Field(min_length=1)


class FakeLLM:
    def __init__(self):
        self.calls = 0

    async def complete(self, messages, tools):
        self.calls += 1
        if self.calls == 1:
            return LLMResponse(
                tool_calls=[
                    ToolCall(id="tool_1", name="demo_search", arguments={"query": "agentic rag"})
                ],
                stop_reason="tool_use",
                usage={"input_tokens": 10, "output_tokens": 5},
            )
        return LLMResponse(
            content=(
                "The evaluation improved accuracy by 18%. "
                + citation_marker("turn0block0")
            ),
            stop_reason="end_turn",
            usage={"input_tokens": 20, "output_tokens": 8},
        )


class TurnBudgetLLM:
    def __init__(self):
        self.calls = 0
        self.final_turn_had_tools = True

    async def complete(self, messages, tools):
        self.calls += 1
        if self.calls < 3:
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id=f"tool_{self.calls}",
                        name="demo_search",
                        arguments={"query": "agentic rag"},
                    )
                ],
                stop_reason="tool_use",
            )
        self.final_turn_had_tools = bool(tools)
        return LLMResponse(
            content="I did not finish the sourced answer.",
            stop_reason="end_turn",
        )


class ToolBudgetLLM:
    def __init__(self):
        self.calls = 0

    async def complete(self, messages, tools):
        self.calls += 1
        if self.calls == 1:
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="over_budget_tool",
                        name="demo_search",
                        arguments={"query": "agentic rag"},
                    )
                ],
                stop_reason="tool_use",
            )
        assert tools == []
        return LLMResponse(content="", stop_reason="end_turn")


class ToolHungryLLM:
    def __init__(self):
        self.tools_seen = None

    async def complete(self, messages, tools):
        self.tools_seen = tools
        if tools:
            return LLMResponse(
                tool_calls=[
                    ToolCall(id="unwanted", name="demo_search", arguments={"query": "event sourcing"})
                ]
            )
        return LLMResponse(content="事件溯源把状态变化记录为不可变事件序列。")


class FailingCapabilityLLM:
    def __init__(self):
        self.calls = 0
        self.catalogs: list[set[str]] = []

    async def complete(self, messages, tools):
        self.calls += 1
        names = {tool.name for tool in tools}
        self.catalogs.append(names)
        if "demo_search" in names:
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id=f"failed_{self.calls}",
                        name="demo_search",
                        arguments={"query": f"attempt {self.calls}"},
                    )
                ]
            )
        return LLMResponse(content="The requested source is currently unavailable.")


class ModeAwareLLM:
    def __init__(self):
        self.calls = 0
        self.first_system_prompt = ""
        self.first_tool_names: set[str] = set()
        self.thinking_flags: list[bool] = []

    async def complete(self, messages, tools, *, thinking=False):
        self.calls += 1
        self.thinking_flags.append(thinking)
        if self.calls == 1:
            self.first_system_prompt = messages[0].content
            self.first_tool_names = {tool.name for tool in tools}
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="mode_search",
                        name="demo_search",
                        arguments={"query": "mode evidence"},
                    )
                ]
            )
        return LLMResponse(
            content=(
                "The evaluation improved accuracy by 18%. "
                + citation_marker("turn0block0")
            )
        )


class MissingCitationLLM:
    def __init__(self):
        self.calls = 0
        self.repair_prompt = ""

    async def complete(self, messages, tools):
        self.calls += 1
        if self.calls == 1:
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="repair_search",
                        name="demo_search",
                        arguments={"query": "agentic rag"},
                    )
                ]
            )
        if self.calls == 2:
            return LLMResponse(
                content="The evaluation improved accuracy by 18%[].",
                usage={"input_tokens": 10, "output_tokens": 5},
            )
        self.repair_prompt = messages[-1].content
        return LLMResponse(
            content=(
                "The evaluation improved accuracy by 18%. "
                "[cite](turn0block0)"
            ),
            usage={"input_tokens": 7, "output_tokens": 3},
        )


async def demo_search(_: BaseModel) -> ToolExecutionResult:
    evidence = Evidence(
        id="ev_demo",
        source_type="test",
        source_object_id="record-1",
        title="Test Evidence",
        uri="https://example.test/evidence",
        locator=SourceLocator(section="Results", label="Results"),
        excerpt="The evaluation improved accuracy by 18%.",
        summary="The test reports an 18% accuracy improvement.",
        content_hash="demo-hash",
    )
    return ToolExecutionResult(
        content="EVIDENCE_ID: ev_demo\nThe evaluation improved accuracy by 18%.",
        evidence=[evidence],
    )


def test_agent_loop_persists_evidence_events_and_answer(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "harness.db")
    tools = ToolRegistry()
    tools.register(
        ToolSpec(
            name="demo_search",
            description="Search demo evidence",
            input_model=SearchInput,
            handler=demo_search,
        )
    )
    harness = AgentHarness(
        llm=FakeLLM(),
        tools=tools,
        store=store,
        context=ContextCompiler(SkillManager(tmp_path / "skills")),
    )

    result = asyncio.run(harness.run("What changed?", thread_id="thread-1"))

    assert result.validation.annotation_valid
    assert result.content[0].text == "The evaluation improved accuracy by 18%."
    assert result.content[0].annotations[0].url == "https://example.test/evidence"
    assert result.usage == {"input_tokens": 30, "output_tokens": 13}
    assert store.get_evidence(["ev_demo"])["ev_demo"].title == "Test Evidence"
    event_types = [event["type"] for event in store.list_events("thread-1")]
    assert event_types == [
        "run_started",
        "user_message",
        "routing_decision",
        "turn_started",
        "llm_message",
        "tool_call",
        "tool_result",
        "turn_started",
        "llm_message",
        "citation_validation",
        "answer_completed",
        "run_completed",
    ]
    tool_result = next(event for event in store.list_events("thread-1") if event["type"] == "tool_result")
    assert tool_result["payload"]["turn"] == 1
    assert "EVIDENCE_ID: ev_demo" in tool_result["payload"]["content"]
    assert tool_result["payload"]["metadata"]["duration_ms"] >= 0
    answer_completed = next(
        event for event in store.list_events("thread-1") if event["type"] == "answer_completed"
    )
    assert answer_completed["payload"]["turn"] == result.turns
    assert answer_completed["payload"]["content"][0]["type"] == "output_text"
    assert answer_completed["payload"]["content"][0]["annotations"][0]["type"] == "url_citation"
    assert CITATION_START not in answer_completed["payload"]["content"][0]["text"]
    store.close()


def test_direct_route_withholds_tools_even_from_a_tool_hungry_model(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "direct-route.db")
    tools = ToolRegistry()
    tools.register(
        ToolSpec(
            name="demo_search",
            description="Search demo evidence",
            input_model=SearchInput,
            handler=demo_search,
            kind="retrieval",
        )
    )
    llm = ToolHungryLLM()
    harness = AgentHarness(
        llm=llm,
        tools=tools,
        store=store,
        context=ContextCompiler(SkillManager(tmp_path / "skills")),
    )

    result = asyncio.run(harness.run("用一句话解释事件溯源是什么", thread_id="direct"))

    assert llm.tools_seen == []
    assert result.turns == 1
    assert result.content[0].text == "事件溯源把状态变化记录为不可变事件序列。"
    assert result.validation.annotation_valid
    assert not result.validation.warnings
    events = store.list_events("direct")
    route = next(event for event in events if event["type"] == "routing_decision")
    assert route["payload"]["route"] == "direct"
    assert not any(event["type"] == "tool_call" for event in events)
    store.close()


def test_research_and_thinking_modes_change_run_policy(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "run-modes.db")
    tools = ToolRegistry()
    tools.register(
        ToolSpec(
            name="demo_search",
            description="Search demo evidence",
            input_model=SearchInput,
            handler=demo_search,
            kind="retrieval",
        )
    )
    llm = ModeAwareLLM()
    harness = AgentHarness(
        llm=llm,
        tools=tools,
        store=store,
        context=ContextCompiler(SkillManager(tmp_path / "skills")),
    )

    result = asyncio.run(
        harness.run(
            "Say hello.",
            thread_id="modes",
            run_mode="research",
            thinking_mode=True,
        )
    )

    assert result.validation.annotation_valid
    assert llm.first_tool_names == {"demo_search"}
    assert "Deep research mode is enabled" in llm.first_system_prompt
    assert "Deep thinking mode is enabled" in llm.first_system_prompt
    assert llm.thinking_flags == [True, True]
    started = store.list_events("modes")[0]
    assert started["payload"] == {
        "user_id": "anonymous",
        "response_mode": "research",
        "retrieval_mode": "always",
        "run_mode": "research",
        "thinking_mode": True,
    }
    store.close()


def test_missing_citations_are_not_repaired_after_stream_completion(
    tmp_path: Path,
) -> None:
    store = SQLiteStore(tmp_path / "citation-repair.db")
    tools = ToolRegistry()
    tools.register(
        ToolSpec(
            name="demo_search",
            description="Search demo evidence",
            input_model=SearchInput,
            handler=demo_search,
            kind="retrieval",
        )
    )
    llm = MissingCitationLLM()
    harness = AgentHarness(
        llm=llm,
        tools=tools,
        store=store,
        context=ContextCompiler(SkillManager(tmp_path / "skills")),
    )

    result = asyncio.run(
        harness.run(
            "Search sources for the reported improvement.",
            thread_id="citation-repair",
        )
    )

    assert llm.calls == 2
    assert llm.repair_prompt == ""
    assert result.content[0].text == "The evaluation improved accuracy by 18%."
    assert "[]" not in result.content[0].text
    assert result.content[0].annotations == []
    assert result.citations == []
    assert not result.validation.annotation_valid
    assert result.validation.evidence_status == "warning"
    assert result.usage == {"input_tokens": 10, "output_tokens": 5}
    store.close()


def test_repeatedly_failing_tool_is_removed_from_later_turns(tmp_path: Path) -> None:
    async def failed_search(_: BaseModel) -> ToolExecutionResult:
        return ToolExecutionResult(
            content="upstream rejected the request",
            is_error=True,
            metadata={"reason": "exception"},
        )

    store = SQLiteStore(tmp_path / "circuit-breaker.db")
    tools = ToolRegistry()
    tools.register(
        ToolSpec(
            name="demo_search",
            description="Search demo evidence",
            input_model=SearchInput,
            handler=failed_search,
            kind="retrieval",
        )
    )
    llm = FailingCapabilityLLM()
    harness = AgentHarness(
        llm=llm,
        tools=tools,
        store=store,
        context=ContextCompiler(SkillManager(tmp_path / "skills")),
        max_turns=6,
    )

    result = asyncio.run(
        harness.run(
            "Search sources for this claim.",
            thread_id="circuit",
            require_sources=False,
        )
    )

    assert result.turns == 3
    assert llm.catalogs == [{"demo_search"}, {"demo_search"}, set()]
    events = store.list_events("circuit")
    assert len([event for event in events if event["type"] == "tool_call"]) == 2
    disabled = [event for event in events if event["type"] == "tool_disabled"]
    assert len(disabled) == 1
    assert disabled[0]["payload"]["failure_count"] == 2
    assert events[-1]["type"] == "run_completed"
    store.close()


def test_turn_budget_reserves_a_final_answer_instead_of_failing(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "turn-budget.db")
    tools = ToolRegistry()
    tools.register(
        ToolSpec(
            name="demo_search",
            description="Search demo evidence",
            input_model=SearchInput,
            handler=demo_search,
        )
    )
    llm = TurnBudgetLLM()
    harness = AgentHarness(
        llm=llm,
        tools=tools,
        store=store,
        context=ContextCompiler(SkillManager(tmp_path / "skills")),
        max_turns=3,
    )

    result = asyncio.run(harness.run("Research until the budget ends.", thread_id="budget"))

    assert result.turns == 3
    assert not llm.final_turn_had_tools
    assert result.validation.annotation_valid
    assert result.validation.evidence_status == "warning"
    assert result.citations == []
    assert result.content[0].text == "I did not finish the sourced answer."
    assert any("Execution budget reached" in item for item in result.validation.warnings)
    event_types = [event["type"] for event in store.list_events("budget")]
    assert "run_failed" not in event_types
    assert event_types[-1] == "run_completed"
    store.close()


def test_uncited_answer_does_not_trigger_hidden_model_repair(
    tmp_path: Path,
) -> None:
    class UncitedAnswerLLM:
        def __init__(self):
            self.calls = 0

        async def complete(self, messages, tools):
            self.calls += 1
            if self.calls == 1:
                return LLMResponse(
                    tool_calls=[
                        ToolCall(
                            id="single_search",
                            name="demo_search",
                            arguments={"query": "agentic rag"},
                        )
                    ]
                )
            return LLMResponse(content="The evaluation improved accuracy by 18%.")

    store = SQLiteStore(tmp_path / "no-review.db")
    tools = ToolRegistry()
    tools.register(
        ToolSpec(
            name="demo_search",
            description="Search demo evidence",
            input_model=SearchInput,
            handler=demo_search,
        )
    )
    llm = UncitedAnswerLLM()
    harness = AgentHarness(
        llm=llm,
        tools=tools,
        store=store,
        context=ContextCompiler(SkillManager(tmp_path / "skills")),
    )

    result = asyncio.run(harness.run("What changed?", thread_id="no-review"))

    assert llm.calls == 2
    assert result.turns == 2
    assert result.content[0].text == "The evaluation improved accuracy by 18%."
    assert result.validation.annotation_valid
    assert result.validation.evidence_status == "warning"
    assert result.citations == []
    assert result.content[0].annotations == []
    assert [
        event["type"] for event in store.list_events("no-review")
    ].count("llm_message") == 2
    store.close()


def test_tool_budget_forces_graceful_finalization(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "tool-budget.db")
    tools = ToolRegistry()
    tools.register(
        ToolSpec(
            name="demo_search",
            description="Search demo evidence",
            input_model=SearchInput,
            handler=demo_search,
        )
    )
    harness = AgentHarness(
        llm=ToolBudgetLLM(),
        tools=tools,
        store=store,
        context=ContextCompiler(SkillManager(tmp_path / "skills")),
        max_turns=3,
        max_tool_calls=0,
    )

    result = asyncio.run(harness.run("Find sources.", thread_id="tool-budget"))

    assert result.turns == 2
    assert not result.validation.annotation_valid
    assert "没有取得足够的可引用证据" in result.content[0].text
    events = store.list_events("tool-budget")
    assert "run_failed" not in [event["type"] for event in events]
    rejected = [
        event
        for event in events
        if event["type"] == "tool_result"
        and event["payload"].get("metadata", {}).get("reason") == "tool_budget_reached"
    ]
    assert len(rejected) == 1
    store.close()


def test_streamed_annotation_event_precedes_completion_and_matches_final_output(
    tmp_path: Path,
) -> None:
    from app.models import LLMStreamChunk

    class StreamingCitationLLM:
        def __init__(self):
            self.stream_calls = 0
            self.complete_calls = 0

        async def complete(self, messages, tools):
            self.complete_calls += 1
            raise AssertionError("streaming run must not invoke hidden completion or repair")

        async def stream(self, messages, tools):
            self.stream_calls += 1
            if self.stream_calls % 2 == 1:
                yield LLMStreamChunk(
                    type="final",
                    response=LLMResponse(
                        tool_calls=[
                            ToolCall(
                                id=f"search-{self.stream_calls}",
                                name="demo_search",
                                arguments={"query": "agentic rag"},
                            )
                        ],
                        stop_reason="tool_use",
                    ),
                )
                return

            marker = citation_marker("turn0block0")
            chunks = [
                "The evaluation improved accuracy by 18%. ",
                marker[:3],
                marker[3:-2],
                marker[-2:],
            ]
            for chunk in chunks:
                yield LLMStreamChunk(type="text_delta", text=chunk)
            yield LLMStreamChunk(
                type="final",
                response=LLMResponse(
                    content="".join(chunks),
                    stop_reason="end_turn",
                ),
            )

    store = SQLiteStore(tmp_path / "streamed-citation.db")
    tools = ToolRegistry()
    tools.register(
        ToolSpec(
            name="demo_search",
            description="Search demo evidence",
            input_model=SearchInput,
            handler=demo_search,
            kind="retrieval",
        )
    )
    llm = StreamingCitationLLM()
    harness = AgentHarness(
        llm=llm,
        tools=tools,
        store=store,
        context=ContextCompiler(SkillManager(tmp_path / "skills")),
    )

    first = asyncio.run(
        harness.run(
            "Find the reported improvement.",
            thread_id="streamed-citation",
            retrieval_mode="always",
        )
    )
    second = asyncio.run(
        harness.run(
            "What was the percentage again?",
            thread_id="streamed-citation",
            retrieval_mode="always",
        )
    )

    assert llm.stream_calls == 4
    assert llm.complete_calls == 0
    assert first.content[0].annotations
    assert second.content[0].annotations

    events = store.list_events("streamed-citation")
    for run_id, result in ((first.run_id, first), (second.run_id, second)):
        run_events = [event for event in events if event["run_id"] == run_id]
        visible = "".join(
            event["payload"]["delta"]
            for event in run_events
            if event["type"] == "assistant_delta"
        )
        annotation_events = [
            event
            for event in run_events
            if event["type"] == "response.output_text.annotation.added"
        ]
        assert visible == result.content[0].text
        assert len(annotation_events) == 1
        assert annotation_events[0]["payload"]["annotation"] == (
            result.content[0].annotations[0].model_dump(mode="json")
        )
        assert run_events.index(annotation_events[0]) < next(
            index
            for index, event in enumerate(run_events)
            if event["type"] == "answer_completed"
        )
        assert "[]" not in visible
        assert CITATION_START not in visible

    store.close()


class LoopLimitLLM:
    def __init__(self):
        self.calls = 0
        self.tool_catalogs: list[set[str]] = []

    async def complete(self, messages, tools):
        self.calls += 1
        self.tool_catalogs.append({tool.name for tool in tools})
        if self.calls == 1:
            return LLMResponse(
                tool_calls=[
                    ToolCall(
                        id="limited_tool",
                        name="demo_search",
                        arguments={"query": "loop limit"},
                    )
                ]
            )
        return LLMResponse(content="Final answer from the evidence already collected.")


def test_max_loop_count_reserves_a_final_answer_call(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "loop-limit.db")
    tools = ToolRegistry()
    tools.register(
        ToolSpec(
            name="demo_search",
            description="Search demo evidence",
            input_model=SearchInput,
            handler=demo_search,
            kind="retrieval",
        )
    )
    llm = LoopLimitLLM()
    harness = AgentHarness(
        llm=llm,
        tools=tools,
        store=store,
        context=ContextCompiler(SkillManager(tmp_path / "skills")),
        max_loop_count=1,
    )

    result = asyncio.run(
        harness.run("Research the topic.", thread_id="loop-limit", run_mode="research")
    )

    assert llm.calls == 2
    assert llm.tool_catalogs == [{"demo_search"}, set()]
    assert result.turns == 2
    assert result.content[0].text == "Final answer from the evidence already collected."
    store.close()


class CompressionLLM:
    def __init__(self):
        self.calls = 0
        self.messages: list[list[ChatMessage]] = []

    async def complete(self, messages, tools):
        self.calls += 1
        self.messages.append(messages)
        if not tools and messages[0].role == "system" and "compress" in messages[0].content:
            return LLMResponse(content="Earlier user goal: compare the two approaches.")
        return LLMResponse(content="Answer using the retained context.")


def test_history_turns_and_optional_compression_are_applied(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "history.db")
    thread_id = "history-thread"
    store.ensure_thread(thread_id, "anonymous")
    for index in range(3):
        store.append_event(
            HarnessEvent(
                thread_id=thread_id,
                run_id=f"prior-{index}",
                type="user_message",
                payload={"message": f"old question {index}"},
            )
        )
        store.append_event(
            HarnessEvent(
                thread_id=thread_id,
                run_id=f"prior-{index}",
                type="answer_completed",
                payload={
                    "content": [
                        {
                            "type": "output_text",
                            "text": f"old answer {index}",
                            "annotations": [],
                        }
                    ]
                },
            )
        )

    llm = CompressionLLM()
    harness = AgentHarness(
        llm=llm,
        tools=ToolRegistry(),
        store=store,
        context=ContextCompiler(SkillManager(tmp_path / "skills")),
        history_turns=3,
        history_compression_enabled=True,
        history_compression_threshold=0.01,
        context_window_tokens=1000,
    )

    asyncio.run(harness.run("new question", thread_id=thread_id, require_sources=False))

    # One model call compresses the older rounds and one answers the request.
    assert llm.calls == 2
    answer_messages = llm.messages[-1]
    contents = [message.content for message in answer_messages]
    assert any("compact summary" in content for content in contents)
    assert "old question 0" not in "\n".join(contents)
    assert "old question 2" in "\n".join(contents)
    compressed_events = [
        event for event in store.list_events(thread_id) if event["type"] == "context_compressed"
    ]
    assert len(compressed_events) == 1
    assert compressed_events[0]["payload"]["summarized_messages"] == 4
    store.close()
