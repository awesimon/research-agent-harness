from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import Awaitable, Callable
from typing import Any
from uuid import uuid4

from app.db import SQLiteStore
from app.harness.citations import CitationCompiler
from app.harness.context import ContextCompiler
from app.harness.llm import LLMClient
from app.harness.routing import RetrievalMode, RetrievalRouter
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
        max_turns: int = 8,
        max_tool_calls: int = 16,
        max_retrieval_rounds: int = 2,
        max_consecutive_tool_failures: int = 2,
    ):
        self.llm = llm
        self.tools = tools
        self.store = store
        self.context = context
        self.citation_compiler = citation_compiler or CitationCompiler()
        self.router = router or RetrievalRouter()
        self.max_turns = max_turns
        self.max_tool_calls = max_tool_calls
        self.max_retrieval_rounds = max_retrieval_rounds
        self.max_consecutive_tool_failures = max_consecutive_tool_failures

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
        on_event: EventCallback | None = None,
    ) -> ChatResponse:
        thread_id = thread_id or f"thr_{uuid4().hex}"
        run_id = run_id or f"run_{uuid4().hex}"
        answer_id = f"ans_{uuid4().hex}"
        self.store.ensure_thread(thread_id, user_id)
        prior_history = self.store.conversation_history(thread_id)
        usage = {"input_tokens": 0, "output_tokens": 0}
        tool_call_count = 0
        retrieval_rounds = 0
        repair_count = 0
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
        if decision.tools_enabled:
            system_sections.append(self.tools.planning_prompt())
        messages = [ChatMessage(role="system", content="\n\n".join(system_sections))]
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
            for turn in range(1, self.max_turns + 1):
                last_turn = turn
                finalizing = force_finalize or turn == self.max_turns
                if finalizing and not finalization_prompt_added:
                    evidence = self.store.get_run_evidence(thread_id, run_id)
                    messages.append(
                        ChatMessage(
                            role="user",
                            content=self._finalization_instruction(evidence),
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
                response, message_id = await self._call_llm(
                    thread_id=thread_id,
                    run_id=run_id,
                    turn=turn,
                    messages=messages,
                    tools=available_tools,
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
                        on_event,
                    )
                    if any(
                        self.tools.is_retrieval(call.name) and bool(result.evidence)
                        for call, result in zip(response.tool_calls, results, strict=True)
                    ):
                        retrieval_rounds += 1
                    for call, result in zip(response.tool_calls, results, strict=True):
                        for item in result.evidence:
                            self.store.save_evidence(thread_id, run_id, item)
                        messages.append(
                            ChatMessage(
                                role="tool",
                                name=call.name,
                                tool_call_id=call.id,
                                content=result.content[:30_000],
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
                answer_text = response.content.strip()
                fallback_warnings: list[str] = []
                if response.tool_calls:
                    fallback_warnings.append(
                        "The model attempted another tool call during finalization; "
                        "the call was skipped."
                    )
                if not answer_text:
                    answer_text = self._fallback_answer(evidence)
                    fallback_warnings.append(
                        "The model returned no final text; an evidence-based fallback was generated."
                    )

                compiled = self.citation_compiler.compile(answer_text, evidence)
                retrieval_required = decision.retrieval_required
                citation_coverage_required = require_sources and bool(evidence)
                needs_repair = (
                    (retrieval_required and not evidence)
                    or (bool(evidence) and not compiled.citations)
                    or bool(compiled.validation.invalid_evidence_ids)
                    or (
                        citation_coverage_required
                        and bool(compiled.validation.uncited_factual_claims)
                    )
                    or any(
                        citation.verification_status == "unsupported"
                        for citation in compiled.citations
                    )
                )
                if needs_repair and repair_count < 2 and not finalizing:
                    repair_count += 1
                    messages.append(
                        ChatMessage(
                            role="user",
                            content=self._repair_instruction(
                                require_sources=require_sources,
                                retrieval_required=retrieval_required,
                                has_evidence=bool(evidence),
                                invalid_ids=compiled.validation.invalid_evidence_ids,
                                unsupported_claims=[
                                    citation.claim
                                    for citation in compiled.citations
                                    if citation.verification_status == "unsupported"
                                ],
                                uncited_claims=compiled.validation.uncited_factual_claims,
                            ),
                        )
                    )
                    continue

                if needs_repair:
                    answer_text = self._fallback_answer(evidence)
                    fallback_warnings.append(
                        "A citation-complete model answer was unavailable; "
                        "an evidence-based fallback was generated."
                    )
                if finalizing:
                    fallback_warnings.append(
                        "Execution budget reached; this is the best available result "
                        "from the evidence retrieved so far."
                    )

                return await self._complete_answer(
                    answer_id=answer_id,
                    thread_id=thread_id,
                    run_id=run_id,
                    answer_text=answer_text,
                    evidence=evidence,
                    user_id=user_id,
                    require_sources=require_sources
                    and (bool(evidence) or decision.retrieval_required),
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
                answer_text=self._fallback_answer(evidence),
                evidence=evidence,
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

    async def _call_llm(
        self,
        *,
        thread_id: str,
        run_id: str,
        turn: int,
        messages: list[ChatMessage],
        tools: list[Any],
        on_event: EventCallback | None,
    ) -> tuple[LLMResponse, str]:
        message_id = f"msg_{uuid4().hex}"
        stream = getattr(self.llm, "stream", None)
        if not callable(stream):
            response = await self.llm.complete(messages, tools)
            return response, message_id

        final_response: LLMResponse | None = None
        emitted_delta = False
        pending_type: str | None = None
        pending_text = ""
        last_flush_at = time.monotonic()

        async def flush_delta() -> None:
            nonlocal pending_type, pending_text, last_flush_at, emitted_delta
            if pending_type is None or not pending_text:
                return
            emitted_delta = True
            event_type = (
                "reasoning_delta" if pending_type == "reasoning_delta" else "assistant_delta"
            )
            await self._emit(
                thread_id,
                run_id,
                event_type,
                {"message_id": message_id, "turn": turn, "delta": pending_text},
                on_event,
            )
            pending_type = None
            pending_text = ""
            last_flush_at = time.monotonic()

        try:
            async for chunk in stream(messages, tools):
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
        except Exception:
            if emitted_delta:
                raise
            return await self.llm.complete(messages, tools), message_id

        if final_response is None:
            if emitted_delta:
                raise RuntimeError("LLM stream ended without a final response")
            return await self.llm.complete(messages, tools), message_id
        return final_response, message_id

    async def _complete_answer(
        self,
        *,
        answer_id: str,
        thread_id: str,
        run_id: str,
        answer_text: str,
        evidence: dict[str, Evidence],
        user_id: str,
        require_sources: bool,
        extra_warnings: list[str],
        usage: dict[str, int],
        turns: int,
        on_event: EventCallback | None,
    ) -> ChatResponse:
        compiled = self.citation_compiler.compile(answer_text, evidence)
        if require_sources and not evidence:
            compiled.validation.valid = False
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
            rendered_answer=compiled.rendered_answer,
            citations=compiled.citations,
            validation=compiled.validation,
        )
        response = ChatResponse(
            answer_id=answer_id,
            thread_id=thread_id,
            session_id=thread_id,
            user_id=user_id,
            run_id=run_id,
            answer=compiled.rendered_answer,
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
                "answer": compiled.rendered_answer,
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
        on_event: EventCallback | None,
    ) -> list[ToolExecutionResult]:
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

        results: list[ToolExecutionResult | None] = [None] * len(calls)
        pending: list[tuple[int, Any]] = []

        async def execute_timed(call: ToolCall) -> ToolExecutionResult:
            started_at = time.monotonic()
            result = await self.tools.execute(call.name, call.arguments)
            result.metadata = {
                **result.metadata,
                "duration_ms": round((time.monotonic() - started_at) * 1000),
            }
            return result

        for index, call in enumerate(calls):
            fingerprint = self.tools.call_fingerprint(call.name, call.arguments)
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
            pending.append((index, execute_timed(call)))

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
    def _finalization_instruction(evidence: dict[str, Evidence]) -> str:
        if evidence:
            evidence_ids = ", ".join(evidence)
            return (
                "This is the final turn for this run. Do not call any more tools. "
                "Answer now using only the evidence already retrieved. Give the best useful "
                "partial answer if the research is incomplete, state important limitations, "
                "and cite factual claims with the exact available evidence IDs: "
                f"{evidence_ids}. Use [[cite:ev_id]] syntax."
            )
        return (
            "This is the final turn for this run. Do not call any more tools. "
            "No retrieval evidence is available. Give a concise answer that clearly says a "
            "reliable source-backed conclusion could not be produced within this run's budget."
        )

    @staticmethod
    def _fallback_answer(evidence: dict[str, Evidence]) -> str:
        if not evidence:
            return (
                "在本次执行预算内没有取得足够的可引用证据，因此暂时无法给出可靠的"
                "来源化结论。可以缩小问题范围、指定数据源，或提高执行预算后重试。"
            )

        lines = [
            "本轮已完成检索，但综合答案未能通过全部引用校验。",
            "以下仅列出服务端已核验的来源记录，不补充未经证据支持的结论：",
        ]
        ordered = sorted(
            evidence.values(),
            key=lambda item: (item.source_type, item.published_at or "9999", item.title),
        )
        for item in ordered[:8]:
            source = item.source_type.upper()
            date = f"（{item.published_at}）" if item.published_at else ""
            lines.append(f"- [{source}] {item.title}{date} [[cite:{item.id}]]")
        lines.append("这些是阶段性结果；可缩小问题范围或指定数据源后继续。")
        return "\n".join(lines)

    @staticmethod
    def _repair_instruction(
        *,
        require_sources: bool,
        retrieval_required: bool,
        has_evidence: bool,
        invalid_ids: list[str],
        unsupported_claims: list[str],
        uncited_claims: list[str],
    ) -> str:
        if retrieval_required and not has_evidence:
            return (
                "This turn requires retrieval, but no evidence was retrieved. "
                "Use an appropriate search tool now. Then answer from its evidence."
            )
        if invalid_ids:
            return (
                "Citation validation failed because these evidence IDs do not exist: "
                f"{', '.join(invalid_ids)}. Rewrite the answer using only exact IDs from tool results."
            )
        if unsupported_claims:
            return (
                "Citation support validation failed for these claims: "
                f"{' | '.join(unsupported_claims[:10])}. Return a complete replacement final "
                "answer, not a patch, commentary, or explanation. Rewrite the listed claims to "
                "match the cited evidence exactly, or remove them if evidence is insufficient."
            )
        if uncited_claims:
            return (
                "Citation coverage validation found factual claims without a nearby citation: "
                f"{' | '.join(uncited_claims[:10])}. Return a complete replacement final answer, "
                "not a patch, commentary, or explanation. Ensure every listed claim has an exact "
                "evidence ID immediately after it, or remove unsupported details."
            )
        return (
            "Evidence was retrieved but the final answer did not cite it. Rewrite the answer and "
            "place [[cite:ev_id]] immediately after every supported factual claim."
        )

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
