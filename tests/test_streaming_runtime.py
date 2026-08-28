import asyncio
from pathlib import Path

from app.db import SQLiteStore, SessionOwnershipError
from app.harness.context import ContextCompiler
from app.harness.loop import AgentHarness
from app.harness.skills import SkillManager
from app.harness.tools import ToolRegistry
from app.models import ChatRequest, HarnessEvent, LLMResponse, LLMStreamChunk
from app.runtime import EventBroker, RunManager


class StreamingLLM:
    async def stream(self, messages, tools):
        yield LLMStreamChunk(type="reasoning_delta", text="Check the request. ")
        yield LLMStreamChunk(type="reasoning_delta", text="No retrieval is required.")
        yield LLMStreamChunk(type="text_delta", text="A stable ")
        yield LLMStreamChunk(type="text_delta", text="streamed answer.")
        yield LLMStreamChunk(
            type="final",
            response=LLMResponse(
                content="A stable streamed answer.",
                reasoning="Check the request. No retrieval is required.",
                stop_reason="end_turn",
                usage={"input_tokens": 12, "output_tokens": 7},
            ),
        )

    async def complete(self, messages, tools):
        raise AssertionError("The non-streaming fallback should not run")


class StreamingCitationMarkerLLM:
    async def stream(self, messages, tools):
        answer = "A sourced claim.\ue200cite\ue202turn0block0\ue201"
        yield LLMStreamChunk(type="text_delta", text="A sourced claim.\ue200ci")
        yield LLMStreamChunk(type="text_delta", text="te\ue202turn0block0\ue201")
        yield LLMStreamChunk(
            type="final",
            response=LLMResponse(content=answer, stop_reason="end_turn"),
        )

    async def complete(self, messages, tools):
        raise AssertionError("The non-streaming fallback should not run")


def make_harness(tmp_path: Path, store: SQLiteStore) -> AgentHarness:
    return AgentHarness(
        llm=StreamingLLM(),
        tools=ToolRegistry(),
        store=store,
        context=ContextCompiler(SkillManager(tmp_path / "skills")),
        max_turns=3,
    )


def test_stream_chunks_are_durable_and_replayable(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "stream.db")
    harness = make_harness(tmp_path, store)

    result = asyncio.run(
        harness.run(
            "Give a direct answer.",
            thread_id="session-stream",
            user_id="user-a",
            require_sources=False,
        )
    )

    assert result.content[0].text == "A stable streamed answer."
    events = store.list_events("session-stream", user_id="user-a")
    assert [event["seq"] for event in events] == sorted(event["seq"] for event in events)
    assert "reasoning_delta" in [event["type"] for event in events]
    assert "assistant_delta" in [event["type"] for event in events]
    assert events[-1]["type"] == "run_completed"
    cursor = next(event["seq"] for event in events if event["type"] == "assistant_delta")
    replay = store.list_events(
        "session-stream",
        after_sequence=cursor,
        user_id="user-a",
    )
    assert replay
    assert all(event["seq"] > cursor for event in replay)
    store.close()


def test_private_citation_markers_never_reach_stream_deltas(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "citation-stream.db")
    harness = AgentHarness(
        llm=StreamingCitationMarkerLLM(),
        tools=ToolRegistry(),
        store=store,
        context=ContextCompiler(SkillManager(tmp_path / "skills")),
        max_turns=3,
    )

    result = asyncio.run(
        harness.run(
            "Give a direct answer.",
            thread_id="session-citation-stream",
            user_id="user-a",
            require_sources=False,
        )
    )

    deltas = [
        event["payload"]["delta"]
        for event in store.list_events("session-citation-stream", user_id="user-a")
        if event["type"] == "assistant_delta"
    ]
    assert "".join(deltas) == "A sourced claim."
    assert result.content[0].text == "A sourced claim."
    assert result.content[0].annotations == []
    assert all("\ue200" not in delta and "turn0block0" not in delta for delta in deltas)
    store.close()


def test_run_manager_survives_subscriber_disconnect_and_binds_owner(tmp_path: Path) -> None:
    async def scenario() -> None:
        store = SQLiteStore(tmp_path / "manager.db")
        harness = make_harness(tmp_path, store)
        broker = EventBroker()
        manager = RunManager(harness=harness, store=store, broker=broker)
        request = ChatRequest(
            message="stream in the background",
            user_id="user-owner",
            require_sources=False,
        )
        started = manager.start(request)
        queue = broker.subscribe(started.session_id)
        first = await asyncio.wait_for(queue.get(), timeout=1)
        broker.unsubscribe(started.session_id, queue)

        for _ in range(100):
            run = store.get_run(started.run_id, user_id="user-owner")
            if run and run.status == "completed":
                break
            await asyncio.sleep(0.01)
        else:
            raise AssertionError("background run did not complete")

        replay = store.list_events(
            started.session_id,
            after_sequence=first.seq or 0,
            user_id="user-owner",
        )
        assert replay[-1]["type"] == "run_completed"
        try:
            store.list_events(started.session_id, user_id="other-user")
        except SessionOwnershipError:
            pass
        else:
            raise AssertionError("cross-user session access should fail")
        await manager.close()
        store.close()

    asyncio.run(scenario())


def test_broker_overflow_requests_durable_resync() -> None:
    broker = EventBroker(subscriber_buffer=1)
    queue = broker.subscribe("session")
    first = HarnessEvent(
        thread_id="session", session_id="session", run_id="run", type="run_started"
    )
    second = HarnessEvent(
        thread_id="session", session_id="session", run_id="run", type="turn_started"
    )

    broker.publish(first)
    broker.publish(second)

    assert queue.get_nowait() is None


class StreamingMalformedCitationPlaceholderLLM:
    async def stream(self, messages, tools):
        answer = "TGEV 刺突蛋白配体 [cite]..."
        # This boundary used to leak ``[cite]`` into the live Cordis text
        # projection while final compilation removed it.
        yield LLMStreamChunk(type="text_delta", text=answer[:-5])
        yield LLMStreamChunk(type="text_delta", text=answer[-5:])
        yield LLMStreamChunk(
            type="final",
            response=LLMResponse(content=answer, stop_reason="end_turn"),
        )

    async def complete(self, messages, tools):
        raise AssertionError("The non-streaming fallback should not run")


def test_cordis_stream_text_matches_committed_text_for_malformed_placeholder(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "malformed-placeholder.db")
    harness = AgentHarness(
        llm=StreamingMalformedCitationPlaceholderLLM(),
        tools=ToolRegistry(),
        store=store,
        context=ContextCompiler(SkillManager(tmp_path / "skills")),
        max_turns=3,
    )

    result = asyncio.run(
        harness.run(
            "Give a direct answer.",
            thread_id="session-malformed-placeholder",
            user_id="user-a",
            require_sources=False,
        )
    )

    deltas = [
        event["payload"]["delta"]
        for event in store.list_events("session-malformed-placeholder", user_id="user-a")
        if event["type"] == "assistant_delta"
    ]
    assert "".join(deltas) == result.content[0].text == "TGEV 刺突蛋白配体..."
    assert "run_failed" not in [
        event["type"] for event in store.list_events("session-malformed-placeholder", user_id="user-a")
    ]
    store.close()


class StreamingPubMedTextualCitationLLM:
    async def stream(self, messages, tools):
        claim = (
            "Accurate Generation of Conformational Ensembles for Intrinsically "
            "Disordered Proteins with IDPFold（2025，PMID 41082321）——用扩散模型"
            "直接从序列生成固有无序蛋白的构象系综，评估精度优于现有生成式深度学习方法。"
        )
        answer = f"{claim}（cite: turn0block8）"
        split = answer.index("turn0block8") + 1
        yield LLMStreamChunk(type="text_delta", text=answer[:split])
        yield LLMStreamChunk(type="text_delta", text=answer[split:])
        yield LLMStreamChunk(
            type="final",
            response=LLMResponse(content=answer, stop_reason="end_turn"),
        )

    async def complete(self, messages, tools):
        raise AssertionError("The non-streaming fallback should not run")


def test_pubmed_followup_textual_citation_never_leaks_or_breaks_commit(tmp_path: Path) -> None:
    store = SQLiteStore(tmp_path / "pubmed-textual-citation.db")
    harness = AgentHarness(
        llm=StreamingPubMedTextualCitationLLM(),
        tools=ToolRegistry(),
        store=store,
        context=ContextCompiler(SkillManager(tmp_path / "skills")),
        max_turns=3,
    )

    result = asyncio.run(
        harness.run(
            "追问 PubMed 结果。",
            thread_id="session-pubmed-textual-citation",
            user_id="user-a",
            require_sources=False,
        )
    )

    events = store.list_events("session-pubmed-textual-citation", user_id="user-a")
    streamed = "".join(
        event["payload"]["delta"]
        for event in events
        if event["type"] == "assistant_delta"
    )
    assert streamed == result.content[0].text
    assert "cite:" not in streamed
    assert "turn0block8" not in streamed
    assert result.content[0].annotations == []
    assert "run_failed" not in [event["type"] for event in events]
    store.close()
