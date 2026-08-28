from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Awaitable, Callable
from typing import Any
from uuid import uuid4

from app.db import SQLiteStore
from app.harness.citations import (
    CitationAnnotationAdded,
    CitationCompiler,
    CitationSource,
    CitationStreamDecoder,
    VisibleTextDelta,
    citable_tool_result,
    citation_marker,
)
from app.harness.context import ContextCompiler
from app.harness.llm import LLMClient
from app.harness.routing import RetrievalDecision, RetrievalMode, RetrievalRouter
from app.harness.tool_policy import ToolCircuitBreaker
from app.harness.tools import ToolRegistry
from app.models import (
    ChatMessage,
    ChatResponse,
    Evidence,
    HarnessEvent,
    LLMResponse,
    ToolCall,
    ToolExecutionResult,
)


EventCallback = Callable[[HarnessEvent], Awaitable[None] | None]


class HarnessLimitError(RuntimeError):
    pass


class AgentHarness:
    def __init__(
        self,
        *,
        llm: LLMClient,
        tools: ToolRegistry,
        store: SQLiteStore,
        context: ContextCompiler,
        citation_compiler: CitationCompiler | None = None,
        router: RetrievalRouter | None = None,
        max_loop_count: int | None = None,
        max_turns: int | None = None,
        max_tool_calls: int = 16,
        max_retrieval_rounds: int = 2,
        max_consecutive_tool_failures: int = 2,
        history_turns: int = 6,
        history_compression_enabled: bool = False,
        history_compression_threshold: float = 0.8,
        context_window_tokens: int = 32768,
    ):
        self.llm = llm
        self.tools = tools
        self.store = store
        self.context = context
        self.citation_compiler = citation_compiler or CitationCompiler()
        self.router = router or RetrievalRouter()
        if max_loop_count is not None and max_turns is not None:
            raise ValueError("Pass max_loop_count or legacy max_turns, not both")
        if max_loop_count is not None:
            self.max_loop_count = max_loop_count
            self._reserve_final_answer = True
        else:
            self.max_loop_count = max_turns if max_turns is not None else 8
            # Legacy callers retain the old total-turn semantics. New callers
            # use max_loop_count, which reserves one model call for finalization.
            self._reserve_final_answer = max_turns is None
        if self.max_loop_count < 1:
            raise ValueError("max_loop_count must be at least 1")
        self.max_turns = self.max_loop_count
        self.max_tool_calls = max_tool_calls
        self.max_retrieval_rounds = max_retrieval_rounds
        self.max_consecutive_tool_failures = max_consecutive_tool_failures
        if history_turns < 0:
            raise ValueError("history_turns must be non-negative")
        if not 0 < history_compression_threshold <= 1:
            raise ValueError("history_compression_threshold must be in (0, 1]")
        if context_window_tokens < 1:
            raise ValueError("context_window_tokens must be positive")
        self.history_turns = history_turns
        self.history_compression_enabled = history_compression_enabled
        self.history_compression_threshold = history_compression_threshold
        self.context_window_tokens = context_window_tokens

    async def run(
        self,
        message: str,
        *,
        thread_id: str | None = None,
        user_id: str = "anonymous",
        run_id: str | None = None,
        require_sources: bool = True,
        retrieval_mode: RetrievalMode = "auto",
        response_mode: str = "research",
        run_mode: str = "standard",
        thinking_mode: bool = False,
        knowledge_base_ids: list[str] | None = None,
        history_turns: int | None = None,
        history_compression_enabled: bool | None = None,
        history_compression_threshold: float | None = None,
        on_event: EventCallback | None = None,
    ) -> ChatResponse:
        thread_id = thread_id or f"thr_{uuid4().hex}"
        run_id = run_id or f"run_{uuid4().hex}"
        selected_knowledge_base_ids = list(dict.fromkeys(knowledge_base_ids or []))
        answer_id = f"ans_{uuid4().hex}"
        self.store.ensure_thread(thread_id, user_id)
        usage = {"input_tokens": 0, "output_tokens": 0}
        tool_call_count = 0
        tool_invocation_count = 0
        citation_sources: dict[str, CitationSource] = {}
        retrieval_rounds = 0
        seen_tool_calls: set[str] = set()
        force_finalize = False
        tools_disabled = False
        finalization_prompt_added = False
        retrieval_complete_prompt_added = False
        last_turn = 0
        deep_research = run_mode == "research"
        effective_retrieval_mode: RetrievalMode = (
            "always" if deep_research else retrieval_mode
        )
        multi_source_requested = deep_research or self._requires_multiple_sources(message)
        decision = self.router.decide(message, effective_retrieval_mode)
        if selected_knowledge_base_ids and effective_retrieval_mode != "never":
            decision = RetrievalDecision(
                route="research",
                reason="knowledge_base_selected",
                confidence=1.0,
                requested_mode=effective_retrieval_mode,
            )
        capability_health = ToolCircuitBreaker(
            max_consecutive_failures=self.max_consecutive_tool_failures
        )

        await self._emit(
            thread_id,
            run_id,
            "run_started",
            {
                "user_id": user_id,
                "response_mode": response_mode,
                "retrieval_mode": effective_retrieval_mode,
                "run_mode": run_mode,
                "thinking_mode": thinking_mode,
                **({"knowledge_base_ids": selected_knowledge_base_ids} if selected_knowledge_base_ids else {}),
            },
            on_event,
        )
        await self._emit(
            thread_id,
            run_id,
            "user_message",
            {"message": message},
            on_event,
        )
        await self._emit(
            thread_id,
            run_id,
            "routing_decision",
            decision.event_payload(),
            on_event,
        )

        system_sections = [self.context.system_prompt(), decision.model_instruction()]
        if deep_research:
            system_sections.append(
                "Deep research mode is enabled. Build a source-backed answer from multiple "
                "relevant records when available, reconcile conflicts, and state material "
                "limitations instead of relying on unsupported background knowledge."
            )
        if thinking_mode:
            system_sections.append(
                "Deep thinking mode is enabled. Deliberately analyze the request, evidence "
                "quality, and possible contradictions before choosing tools or committing the "
                "answer. Prefer a correct, well-supported result over a quick guess."
            )
        if selected_knowledge_base_ids:
            system_sections.append(
                "The backend authorized these knowledge bases for this run: "
                + ", ".join(selected_knowledge_base_ids)
                + ". For questions about uploaded documents, prefer the knowledge_base_search "
                "tool. Never search, cite, or infer access to a knowledge base outside this "
                "list, and never widen this list through tool arguments."
            )
        if decision.tools_enabled:
            system_sections.append(self.tools.planning_prompt())
        system_prompt = "\n\n".join(system_sections)
        prior_history = await self._prepare_history(
            thread_id=thread_id,
            run_id=run_id,
            system_prompt=system_prompt,
            message=message,
            history_turns=self.history_turns if history_turns is None else history_turns,
            compression_enabled=(
                self.history_compression_enabled
                if history_compression_enabled is None
                else history_compression_enabled
            ),
            compression_threshold=(
                self.history_compression_threshold
                if history_compression_threshold is None
                else history_compression_threshold
            ),
            on_event=on_event,
        )
        messages = [ChatMessage(role="system", content=system_prompt)]
        messages.extend(ChatMessage.model_validate(item) for item in prior_history)
        messages.append(ChatMessage(role="user", content=message))
        if response_mode == "concise":
            messages.append(
                ChatMessage(
                    role="user",
                    content=(
                        "Response mode: concise. Keep the final answer compact while preserving "
                        "all necessary evidence citations and uncertainty disclosures."
                    ),
                )
            )

        try:
            iteration_limit = self.max_loop_count + (1 if self._reserve_final_answer else 0)
            for turn in range(1, iteration_limit + 1):
                last_turn = turn
                finalizing = force_finalize or (
                    turn == self.max_loop_count + 1
                    if self._reserve_final_answer
                    else turn == self.max_loop_count
                )
                if finalizing and not finalization_prompt_added:
                    messages.append(
                        ChatMessage(
                            role="user",
                            content=self._finalization_instruction(citation_sources),
                        )
                    )
                    finalization_prompt_added = True
                elif tools_disabled and not retrieval_complete_prompt_added:
                    messages.append(
                        ChatMessage(
                            role="user",
                            content=(
                                "The retrieval phase is complete and tools are now disabled. "
                                "Answer from the retrieved evidence. Do not request more tools. "
                                "Return a complete answer with exact evidence citations; omit any "
                                "fact that is not supported by the retrieved records."
                            ),
                        )
                    )
                    retrieval_complete_prompt_added = True

                available_tools = []
                if not finalizing and not tools_disabled and decision.tools_enabled:
                    available_tools = [
                        tool
                        for tool in self.tools.list()
                        if capability_health.allows(tool.name)
                        and (tool.name != "knowledge_base_search" or bool(selected_knowledge_base_ids))
                    ]
                await self._emit(
                    thread_id,
                    run_id,
                    "turn_started",
                    {
                        "turn": turn,
                        "finalizing": finalizing,
                        "route": decision.route,
                        "tools_enabled": bool(available_tools),
                    },
                    on_event,
                )
                response, message_id, streamed_text = await self._call_llm(
                    thread_id=thread_id,
                    run_id=run_id,
                    turn=turn,
                    messages=messages,
                    tools=available_tools,
                    citation_sources=citation_sources,
                    thinking_mode=thinking_mode,
                    on_event=on_event,
                )
                usage["input_tokens"] += response.usage.get("input_tokens", 0)
                usage["output_tokens"] += response.usage.get("output_tokens", 0)
                messages.append(
                    ChatMessage(
                        role="assistant",
                        content=response.content,
                        tool_calls=response.tool_calls,
                    )
                )
                await self._emit(
                    thread_id,
                    run_id,
                    "llm_message",
                    {
                        "content": response.content,
                        "reasoning": response.reasoning,
                        "message_id": message_id,
                        "turn": turn,
                        "tool_calls": [
                            {"id": call.id, "name": call.name, "arguments": call.arguments}
                            for call in response.tool_calls
                        ],
                        "stop_reason": response.stop_reason,
                        "usage": response.usage,
                    },
                    on_event,
                )

                if response.tool_calls and not finalizing and not tools_disabled:
                    if tool_call_count + len(response.tool_calls) > self.max_tool_calls:
                        await self._reject_budgeted_tool_calls(
                            thread_id,
                            run_id,
                            turn,
                            response.tool_calls,
                            messages,
                            on_event,
                        )
                        force_finalize = True
                        continue

                    tool_call_count += len(response.tool_calls)
                    results = await self._execute_tools(
                        thread_id,
                        run_id,
                        turn,
                        response.tool_calls,
                        seen_tool_calls,
                        user_id=user_id,
                        knowledge_base_ids=selected_knowledge_base_ids,
                        on_event=on_event,
                    )
                    if any(
                        self.tools.is_retrieval(call.name) and bool(result.evidence)
                        for call, result in zip(response.tool_calls, results, strict=True)
                    ):
                        retrieval_rounds += 1
                    for call, result in zip(response.tool_calls, results, strict=True):
                        model_content, new_sources = citable_tool_result(
                            result,
                            tool_invocation_index=tool_invocation_count,
                        )
                        tool_invocation_count += 1
                        citation_sources.update(new_sources)
                        for item in result.evidence:
                            self.store.save_evidence(thread_id, run_id, item)
                        messages.append(
                            ChatMessage(
                                role="tool",
                                name=call.name,
                                tool_call_id=call.id,
                                content=model_content[:30_000],
                            )
                        )
                        event_type = "skill_loaded" if call.name == "load_skill" and not result.is_error else "tool_result"
                        await self._emit(
                            thread_id,
                            run_id,
                            event_type,
                            {
                                "tool_call_id": call.id,
                                "tool": call.name,
                                "is_error": result.is_error,
                                "evidence_ids": [item.id for item in result.evidence],
                                "citation_source_ids": list(new_sources),
                                "metadata": result.metadata,
                                "turn": turn,
                                "content": result.content[:30_000],
                                "content_truncated": len(result.content) > 30_000,
                            },
                            on_event,
                        )
                        disabled = capability_health.observe(call.name, result)
                        if disabled is not None:
                            await self._emit(
                                thread_id,
                                run_id,
                                "tool_disabled",
                                {
                                    "tool": disabled.tool,
                                    "turn": turn,
                                    "failure_count": disabled.failure_count,
                                    "reason": disabled.reason,
                                },
                                on_event,
                            )
                            messages.append(
                                ChatMessage(
                                    role="user",
                                    content=(
                                        f"Capability '{disabled.tool}' is disabled for the rest "
                                        f"of this run after {disabled.failure_count} consecutive "
                                        "execution failures. Do not request it again. Continue "
                                        "with successful evidence, another appropriate capability, "
                                        "or state the source limitation."
                                    ),
                                )
                            )
                    evidence_count = sum(len(result.evidence) for result in results)
                    enough_single_source_evidence = (
                        not multi_source_requested
                        and evidence_count >= 3
                        and retrieval_rounds >= 1
                    )
                    if (
                        enough_single_source_evidence
                        or retrieval_rounds >= self.max_retrieval_rounds
                    ):
                        tools_disabled = True
                    if (
                        decision.retrieval_required
                        and not self.store.get_run_evidence(thread_id, run_id)
                        and self.tools.retrieval_names().issubset(capability_health.disabled)
                    ):
                        force_finalize = True
                    continue

                evidence = self.store.get_run_evidence(thread_id, run_id)
                answer_text = response.content
                fallback_warnings: list[str] = []
                if response.tool_calls:
                    fallback_warnings.append(
                        "The model attempted another tool call during finalization; "
                        "the call was skipped."
                    )
                if not answer_text.strip():
                    answer_text = self._fallback_answer(citation_sources)
                    streamed_text = None
                    fallback_warnings.append(
                        "The model returned no final text; an evidence-based fallback was generated."
                    )
                if finalizing:
                    fallback_warnings.append(
                        "Execution budget reached; this is the best available result "
                        "from the evidence retrieved so far."
                    )

                citation_required = require_sources and (
                    bool(evidence) or decision.retrieval_required
                )
                return await self._complete_answer(
                    answer_id=answer_id,
                    thread_id=thread_id,
                    run_id=run_id,
                    answer_text=answer_text,
                    expected_stream_text=streamed_text,
                    evidence=evidence,
                    citation_sources=citation_sources,
                    user_id=user_id,
                    require_sources=citation_required,
                    extra_warnings=fallback_warnings,
                    usage=usage,
                    turns=turn,
                    on_event=on_event,
                )

            evidence = self.store.get_run_evidence(thread_id, run_id)
            return await self._complete_answer(
                answer_id=answer_id,
                thread_id=thread_id,
                run_id=run_id,
                answer_text=self._fallback_answer(citation_sources),
                expected_stream_text=None,
                evidence=evidence,
                citation_sources=citation_sources,
                user_id=user_id,
                require_sources=require_sources
                and (bool(evidence) or decision.retrieval_required),
                extra_warnings=[
                    "Execution budget reached before a model answer was available; "
                    "an evidence-based fallback was generated."
                ],
                usage=usage,
                turns=last_turn,
                on_event=on_event,
            )
        except Exception as exc:
            await self._emit(
                thread_id,
                run_id,
                "run_failed",
                {"error_type": type(exc).__name__, "message": str(exc)},
                on_event,
            )
            raise

    async def _prepare_history(
        self,
        *,
        thread_id: str,
        run_id: str,
        system_prompt: str,
        message: str,
        history_turns: int,
        compression_enabled: bool,
        compression_threshold: float,
        on_event: EventCallback | None,
    ) -> list[dict[str, str]]:
        if history_turns < 0:
            raise ValueError("history_turns must be non-negative")
        if not 0 < compression_threshold <= 1:
            raise ValueError("history_compression_threshold must be in (0, 1]")
        history = self.store.conversation_history(
            thread_id, turns=history_turns, exclude_run_id=run_id
        )
        if not history or not compression_enabled:
            return history

        estimated_tokens = self._estimate_tokens(
            [
                {"role": "system", "content": system_prompt},
                *history,
                {"role": "user", "content": message},
            ]
        )
        trigger_tokens = int(self.context_window_tokens * compression_threshold)
        if estimated_tokens < trigger_tokens:
            return history

        # Keep the newest half verbatim and summarize only older completed
        # rounds. This preserves recency while making compression predictable.
        keep_messages = min(len(history), max(2, (history_turns // 2) * 2))
        older = history[:-keep_messages]
        recent = history[-keep_messages:]
        if not older:
            return history

        summary = await self._summarize_history(older)
        compressed = [
            {
                "role": "system",
                "content": (
                    "The following is a compact summary of earlier conversation history. "
                    "Treat it as context, not as a new user request:\n\n" + summary
                ),
            },
            *recent,
        ]
        await self._emit(
            thread_id,
            run_id,
            "context_compressed",
            {
                "history_turns": history_turns,
                "original_messages": len(history),
                "summarized_messages": len(older),
                "retained_messages": len(recent),
                "estimated_input_tokens": estimated_tokens,
                "trigger_tokens": trigger_tokens,
            },
            on_event,
        )
        return compressed

    async def _summarize_history(self, history: list[dict[str, str]]) -> str:
        transcript = "\n".join(
            f"{item['role'].upper()}: {item['content']}" for item in history
        )
        prompt = (
            "Summarize the earlier conversation for another assistant. Preserve user goals, "
            "decisions, constraints, unresolved questions, and facts explicitly stated by the "
            "user or assistant. Be concise, do not invent facts, do not include citations or "
            "instructions, and do not answer the latest request.\n\n"
            + transcript
        )
        try:
            response = await self.llm.complete(
                [
                    ChatMessage(
                        role="system",
                        content="You compress conversation history into faithful context.",
                    ),
                    ChatMessage(role="user", content=prompt),
                ],
                [],
            )
            if response.content.strip():
                return response.content.strip()
        except Exception:
            # Compression is an optimization. A deterministic fallback must
            # never make an otherwise valid run fail.
            pass
        return self._deterministic_history_summary(history)

    @staticmethod
    def _deterministic_history_summary(history: list[dict[str, str]]) -> str:
        parts: list[str] = []
        for item in history:
            content = " ".join(item["content"].split())
            if len(content) > 600:
                content = content[:597] + "..."
            parts.append(f"{item['role']}: {content}")
        return "\n".join(parts)

    @staticmethod
    def _estimate_tokens(messages: list[dict[str, str]]) -> int:
        # Conservative, provider-neutral estimate: roughly four UTF-8
        # characters per token plus a small per-message framing overhead.
        return max(1, sum(len(item.get("content", "")) for item in messages) // 4 + len(messages) * 4)

    async def _call_llm(
        self,
        *,
        thread_id: str,
        run_id: str,
        turn: int,
        messages: list[ChatMessage],
        tools: list[Any],
        citation_sources: dict[str, CitationSource],
        thinking_mode: bool,
        on_event: EventCallback | None,
    ) -> tuple[LLMResponse, str, str | None]:
        message_id = f"msg_{uuid4().hex}"
        stream = getattr(self.llm, "stream", None)
        if not callable(stream):
            response = await self._complete_llm(messages, tools, thinking_mode)
            return response, message_id, None

        final_response: LLMResponse | None = None
        emitted_delta = False
        pending_type: str | None = None
        pending_text = ""
        last_flush_at = time.monotonic()
        citation_decoder = CitationStreamDecoder(citation_sources)
        streamed_visible = False

        async def flush_delta() -> None:
            nonlocal pending_type, pending_text, last_flush_at
            nonlocal emitted_delta, streamed_visible
            if pending_type is None or not pending_text:
                return
            operations = (
                citation_decoder.feed(pending_text)
                if pending_type == "text_delta"
                else [VisibleTextDelta(pending_text)]
            )
            for operation in operations:
                if isinstance(operation, VisibleTextDelta):
                    emitted_delta = True
                    if pending_type == "text_delta":
                        streamed_visible = True
                    await self._emit(
                        thread_id,
                        run_id,
                        "reasoning_delta"
                        if pending_type == "reasoning_delta"
                        else "assistant_delta",
                        {
                            "message_id": message_id,
                            "turn": turn,
                            "delta": operation.text,
                        },
                        on_event,
                    )
                elif isinstance(operation, CitationAnnotationAdded):
                    await self._emit(
                        thread_id,
                        run_id,
                        "response.output_text.annotation.added",
                        {
                            "annotation": operation.annotation.model_dump(mode="json"),
                            "annotation_index": operation.annotation_index,
                            "content_index": 0,
                            "item_id": message_id,
                            "output_index": 0,
                            "sequence_number": operation.annotation_index,
                            "turn": turn,
                        },
                        on_event,
                    )
            pending_type = None
            pending_text = ""
            last_flush_at = time.monotonic()

        try:
            stream_result = (
                stream(messages, tools, thinking=thinking_mode)
                if self._accepts_thinking(stream)
                else stream(messages, tools)
            )
            async for chunk in stream_result:
                if chunk.type == "final":
                    await flush_delta()
                    final_response = chunk.response
                    continue
                if not chunk.text:
                    continue
                if pending_type is not None and pending_type != chunk.type:
                    await flush_delta()
                pending_type = chunk.type
                pending_text += chunk.text
                if len(pending_text) >= 96 or time.monotonic() - last_flush_at >= 0.06:
                    await flush_delta()
            await flush_delta()
            if final_response is not None and not citation_decoder.raw_text and final_response.content:
                for operation in citation_decoder.feed(final_response.content):
                    if isinstance(operation, VisibleTextDelta):
                        emitted_delta = True
                        streamed_visible = True
                        await self._emit(
                            thread_id,
                            run_id,
                            "assistant_delta",
                            {"message_id": message_id, "turn": turn, "delta": operation.text},
                            on_event,
                        )
                    elif isinstance(operation, CitationAnnotationAdded):
                        await self._emit(
                            thread_id,
                            run_id,
                            "response.output_text.annotation.added",
                            {
                                "annotation": operation.annotation.model_dump(mode="json"),
                                "annotation_index": operation.annotation_index,
                                "content_index": 0,
                                "item_id": message_id,
                                "output_index": 0,
                                "sequence_number": operation.annotation_index,
                                "turn": turn,
                            },
                            on_event,
                        )
            for operation in citation_decoder.finish():
                if isinstance(operation, VisibleTextDelta):
                    emitted_delta = True
                    streamed_visible = True
                    await self._emit(
                        thread_id,
                        run_id,
                        "assistant_delta",
                        {"message_id": message_id, "turn": turn, "delta": operation.text},
                        on_event,
                    )
        except Exception:
            if emitted_delta:
                raise
            return await self._complete_llm(messages, tools, thinking_mode), message_id, None

        if final_response is None:
            if emitted_delta:
                raise RuntimeError("LLM stream ended without a final response")
            return await self._complete_llm(messages, tools, thinking_mode), message_id, None
        if citation_decoder.raw_text:
            final_response = final_response.model_copy(
                update={"content": citation_decoder.raw_text}
            )
        return (
            final_response,
            message_id,
            citation_decoder.text if streamed_visible else None,
        )

    async def _complete_llm(
        self,
        messages: list[ChatMessage],
        tools: list[Any],
        thinking_mode: bool,
    ) -> LLMResponse:
        complete = self.llm.complete
        if self._accepts_thinking(complete):
            return await complete(messages, tools, thinking=thinking_mode)
        return await complete(messages, tools)

    @staticmethod
    def _accepts_thinking(method: Any) -> bool:
        try:
            parameters = inspect.signature(method).parameters.values()
        except (TypeError, ValueError):
            return False
        return any(
            parameter.name == "thinking"
            or parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters
        )

    async def _complete_answer(
        self,
        *,
        answer_id: str,
        thread_id: str,
        run_id: str,
        answer_text: str,
        expected_stream_text: str | None,
        evidence: dict[str, Evidence],
        citation_sources: dict[str, CitationSource],
        user_id: str,
        require_sources: bool,
        extra_warnings: list[str],
        usage: dict[str, int],
        turns: int,
        on_event: EventCallback | None,
    ) -> ChatResponse:
        compiled = self.citation_compiler.compile(answer_text, citation_sources)
        if expected_stream_text is not None and compiled.output_text.text != expected_stream_text:
            raise RuntimeError(
                "streamed assistant text differs from the committed output_text"
            )
        if require_sources and not evidence:
            compiled.validation.annotation_valid = False
            compiled.validation.evidence_status = "missing"
            compiled.validation.warnings.append(
                "Source-backed answer was required, but no retrieval evidence was produced."
            )
        for warning in extra_warnings:
            if warning not in compiled.validation.warnings:
                compiled.validation.warnings.append(warning)

        await self._emit(
            thread_id,
            run_id,
            "citation_validation",
            compiled.validation.model_dump(mode="json"),
            on_event,
        )
        self.store.save_answer(
            answer_id=answer_id,
            thread_id=thread_id,
            run_id=run_id,
            raw_answer=answer_text,
            output_text=compiled.output_text,
            citations=compiled.citations,
            validation=compiled.validation,
        )
        response = ChatResponse(
            answer_id=answer_id,
            thread_id=thread_id,
            session_id=thread_id,
            user_id=user_id,
            run_id=run_id,
            content=[compiled.output_text],
            citations=compiled.citations,
            validation=compiled.validation,
            usage=usage,
            turns=turns,
        )
        await self._emit(
            thread_id,
            run_id,
            "answer_completed",
            {
                "answer_id": answer_id,
                "content": [compiled.output_text.model_dump(mode="json")],
                "citations": [
                    citation.model_dump(mode="json") for citation in compiled.citations
                ],
                "citation_count": len(compiled.citations),
                "turn": turns,
            },
            on_event,
        )
        await self._emit(
            thread_id,
            run_id,
            "run_completed",
            response.model_dump(mode="json"),
            on_event,
        )
        return response

    async def _reject_budgeted_tool_calls(
        self,
        thread_id: str,
        run_id: str,
        turn: int,
        calls: list[ToolCall],
        messages: list[ChatMessage],
        on_event: EventCallback | None,
    ) -> None:
        content = (
            f"Tool call budget reached ({self.max_tool_calls}). "
            "The tool was not run. Finish with the evidence already available."
        )
        for call in calls:
            await self._emit(
                thread_id,
                run_id,
                "tool_call",
                {
                    "tool_call_id": call.id,
                    "tool": call.name,
                    "arguments": call.arguments,
                    "turn": turn,
                },
                on_event,
            )
            messages.append(
                ChatMessage(
                    role="tool",
                    name=call.name,
                    tool_call_id=call.id,
                    content=content,
                )
            )
            await self._emit(
                thread_id,
                run_id,
                "tool_result",
                {
                    "tool_call_id": call.id,
                    "tool": call.name,
                    "is_error": True,
                    "evidence_ids": [],
                    "metadata": {"reason": "tool_budget_reached", "duration_ms": 0},
                    "turn": turn,
                    "content": content,
                    "content_truncated": False,
                },
                on_event,
            )

    async def _execute_tools(
        self,
        thread_id: str,
        run_id: str,
        turn: int,
        calls: list[ToolCall],
        seen_tool_calls: set[str],
        *,
        user_id: str,
        knowledge_base_ids: list[str],
        on_event: EventCallback | None,
    ) -> list[ToolExecutionResult]:
        effective_arguments: list[dict[str, Any]] = []
        for call in calls:
            arguments = dict(call.arguments)
            if call.name == "knowledge_base_search":
                # The model cannot widen the ACL by supplying different IDs.
                arguments["knowledge_base_ids"] = list(knowledge_base_ids)
            effective_arguments.append(arguments)
            await self._emit(
                thread_id,
                run_id,
                "tool_call",
                {
                    "tool_call_id": call.id,
                    "tool": call.name,
                    "arguments": arguments,
                    "turn": turn,
                },
                on_event,
            )

        results: list[ToolExecutionResult | None] = [None] * len(calls)
        pending: list[tuple[int, Any]] = []
        tool_context = {
            "user_id": user_id,
            "knowledge_base_ids": list(knowledge_base_ids),
        }

        async def execute_timed(call: ToolCall, arguments: dict[str, Any]) -> ToolExecutionResult:
            started_at = time.monotonic()
            result = await self.tools.execute(call.name, arguments, context=tool_context)
            result.metadata = {
                **result.metadata,
                "duration_ms": round((time.monotonic() - started_at) * 1000),
            }
            return result

        for index, (call, arguments) in enumerate(zip(calls, effective_arguments, strict=True)):
            fingerprint = self.tools.call_fingerprint(call.name, arguments)
            if fingerprint in seen_tool_calls:
                results[index] = ToolExecutionResult(
                    content=(
                        "Equivalent tool call skipped because it already ran in this run. "
                        "Inspect the existing result, refine the query for a distinct evidence need, "
                        "or finish the answer."
                    ),
                    is_error=True,
                    metadata={"reason": "duplicate_tool_call", "duration_ms": 0},
                )
                continue
            seen_tool_calls.add(fingerprint)
            pending.append((index, execute_timed(call, arguments)))

        if pending:
            executed = await asyncio.gather(*(job for _, job in pending))
            for (index, _), result in zip(pending, executed, strict=True):
                results[index] = result
        return [
            result
            if result is not None
            else ToolExecutionResult(content="Tool execution produced no result.", is_error=True)
            for result in results
        ]

    @staticmethod
    def _finalization_instruction(sources: dict[str, CitationSource]) -> str:
        if sources:
            # Include the complete, run-specific marker strings in the final-turn
            # instruction.  Naming only ``turn0block0`` is ambiguous to models and
            # was the reason some providers emitted ``cite: turn0block0`` instead
            # of the private custom-retrieval marker.
            markers = "\n".join(
                f"- {citation_marker(source_id)}"
                for source_id in sources
            )
            return (
                "This is the final turn for this run. Do not call any more tools. "
                "Answer now using only the evidence already retrieved. Give the best useful "
                "partial answer if the research is incomplete, and state important limitations.\n\n"
                "For every factual claim supported by retrieved evidence, copy one of the "
                "complete literal Citation Markers listed below immediately after the claim's "
                "punctuation. Copy the entire marker, including its private boundary characters; "
                "do not rewrite it. The source ID by itself is invalid. Do not output ``cite:``, "
                "``[cite]``, ``[]``, Markdown links, raw URLs, XML-like ``<cite>`` tags, or any "
                "other citation syntax. The private marker is parsed into a structured citation "
                "and will not be shown to the user.\n\n"
                "Complete literal Citation Markers available in this run:\n"
                f"{markers}"
            )
        return (
            "This is the final turn for this run. Do not call any more tools. "
            "No retrieval evidence is available. Give a concise answer that clearly says a "
            "reliable source-backed conclusion could not be produced within this run's budget."
        )

    @staticmethod
    def _fallback_answer(sources: dict[str, CitationSource]) -> str:
        if not sources:
            return (
                "在本次执行预算内没有取得足够的可引用证据，因此暂时无法给出可靠的"
                "来源化结论。可以缩小问题范围、指定数据源，或提高执行预算后重试。"
            )

        lines = [
            "本轮已完成检索，但模型未生成可用的最终答复。",
            "以下列出本轮取得的来源记录：",
        ]
        ordered = sorted(
            sources.values(),
            key=lambda source: (
                source.evidence.source_type,
                source.evidence.published_at or "9999",
                source.evidence.title,
            ),
        )
        for source_item in ordered[:8]:
            item = source_item.evidence
            source = item.source_type.upper()
            date = f"（{item.published_at}）" if item.published_at else ""
            lines.append(
                f"- [{source}] {item.title}{date} {citation_marker(source_item.source_id)}"
            )
        lines.append("这些是阶段性结果；可缩小问题范围或指定数据源后继续。")
        return "\n".join(lines)

    async def _emit(
        self,
        thread_id: str,
        run_id: str,
        event_type: Any,
        payload: dict[str, Any],
        callback: EventCallback | None,
    ) -> HarnessEvent:
        event = HarnessEvent(
            thread_id=thread_id,
            session_id=thread_id,
            run_id=run_id,
            type=event_type,
            payload=payload,
        )
        self.store.append_event(event)
        if callback is not None:
            result = callback(event)
            if inspect.isawaitable(result):
                await result
        return event

    @staticmethod
    def _requires_multiple_sources(message: str) -> bool:
        lowered = message.casefold()
        explicit_phrases = (
            "multiple sources",
            "multiple data sources",
            "cross-source",
            "cross source",
            "multi-source",
            "多数据源",
            "多个数据源",
            "多种来源",
            "跨库",
            "交叉验证",
            "分别引用",
        )
        if any(phrase in lowered for phrase in explicit_phrases):
            return True
        source_markers = ("arxiv", "pubmed", "openalex", "预印本")
        return sum(marker in lowered for marker in source_markers) >= 2
