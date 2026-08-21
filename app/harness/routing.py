from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal


RetrievalMode = Literal["auto", "always", "never"]
Route = Literal["direct", "research", "auto"]


@dataclass(frozen=True, slots=True)
class RetrievalDecision:
    """A turn-level capability decision, separate from the agent loop itself."""

    route: Route
    reason: str
    confidence: float
    requested_mode: RetrievalMode

    @property
    def tools_enabled(self) -> bool:
        return self.route != "direct"

    @property
    def retrieval_required(self) -> bool:
        return self.route == "research"

    def model_instruction(self) -> str:
        if self.route == "direct":
            return (
                "Turn capability decision: answer directly. No tools are available for this "
                "turn because the request can be handled from the conversation and general "
                "reasoning. Do not ask for or simulate a tool call."
            )
        if self.route == "research":
            return (
                "Turn capability decision: retrieval is required because the user explicitly "
                "asked for research, sources, current information, or forced retrieval. Use the "
                "smallest sufficient set of tools, then answer from their evidence."
            )
        return (
            "Turn capability decision: retrieval is optional. First decide whether the answer "
            "actually depends on external, current, or source-specific evidence. If not, answer "
            "directly without calling any tool. Tool availability is permission, not an "
            "instruction to use a tool."
        )

    def event_payload(self) -> dict[str, object]:
        return {
            "route": self.route,
            "reason": self.reason,
            "confidence": self.confidence,
            "requested_mode": self.requested_mode,
            "tools_enabled": self.tools_enabled,
            "retrieval_required": self.retrieval_required,
        }


class RetrievalRouter:
    """Conservative high-confidence gate; ambiguous requests remain agent-decided."""

    _EXPLICIT_RESEARCH_PATTERNS = tuple(
        re.compile(pattern, re.IGNORECASE)
        for pattern in (
            r"\b(search|browse|look\s*up|research|cite|citation|sources?|evidence)\b",
            r"\b(arxiv|pubmed|openalex|doi)\b",
            r"(?:搜索|检索|查(?:一下|一查|找|资料)|搜一下|调研|研究一下|帮我研究)",
            r"(?:引用|出处|来源|证据|文献|论文|数据源|交叉验证)",
        )
    )
    _FRESHNESS_PATTERNS = tuple(
        re.compile(pattern, re.IGNORECASE)
        for pattern in (
            r"\b(latest|recent|current|today|this\s+(?:week|month|year))\b",
            r"(?:最新|最近|近期|当前|目前|现在|截至|今天|本周|本月|今年)",
        )
    )
    _TRANSFORMATION_PATTERNS = tuple(
        re.compile(pattern, re.IGNORECASE)
        for pattern in (
            r"\b(?:translate|rewrite|rephrase|proofread|polish|draft|brainstorm)\b",
            r"\b(?:summari[sz]e|extract)\b.{0,24}\b(?:following|below|this\s+text)\b",
            r"(?:翻译|改写|重写|润色|校对|起草|写一封|写个|生成一段|头脑风暴)",
            r"(?:总结|概括|提取).{0,12}(?:以下|下面|这段|上述|这份)",
            r"\b(?:write|implement|debug|refactor)\b.{0,40}\b(?:code|function|class|script|sql|regex)\b",
            r"(?:写|实现|调试|重构).{0,40}(?:代码|函数|类|脚本|SQL|正则)",
        )
    )
    _DIRECT_PATTERNS = tuple(
        re.compile(pattern, re.IGNORECASE)
        for pattern in (
            r"^\s*(?:hi|hello|hey|thanks?|thank\s+you|good\s+(?:morning|afternoon|evening))\b",
            r"^\s*(?:你好|您好|嗨|哈喽|谢谢|多谢|早上好|下午好|晚上好)[！!。,.，\s]*$",
            r"\b(?:translate|rewrite|rephrase|proofread|polish|draft|brainstorm)\b",
            r"\b(?:summari[sz]e|extract)\b.{0,24}\b(?:following|below|this\s+text)\b",
            r"(?:翻译|改写|重写|润色|校对|起草|写一封|写个|生成一段|头脑风暴)",
            r"(?:总结|概括|提取).{0,12}(?:以下|下面|这段|上述|这份)",
            r"^(?:请)?(?:简单|简要|用一句话)?(?:解释|说明|介绍).{0,80}$",
            r"^.{0,60}(?:是什么|什么意思|怎么理解|有何区别|有什么区别)[？?。.!！\s]*$",
            r"\b(?:write|implement|debug|refactor)\b.{0,40}\b(?:code|function|class|script|sql|regex)\b",
            r"(?:写|实现|调试|重构).{0,40}(?:代码|函数|类|脚本|SQL|正则)",
        )
    )

    def decide(self, message: str, requested_mode: RetrievalMode = "auto") -> RetrievalDecision:
        if requested_mode == "always":
            return RetrievalDecision(
                route="research",
                reason="retrieval_mode_always",
                confidence=1.0,
                requested_mode=requested_mode,
            )
        if requested_mode == "never":
            return RetrievalDecision(
                route="direct",
                reason="retrieval_mode_never",
                confidence=1.0,
                requested_mode=requested_mode,
            )

        text = message.strip()
        if any(pattern.search(text) for pattern in self._EXPLICIT_RESEARCH_PATTERNS):
            return RetrievalDecision(
                route="research",
                reason="explicit_research_or_freshness_signal",
                confidence=0.96,
                requested_mode=requested_mode,
            )
        if any(pattern.search(text) for pattern in self._TRANSFORMATION_PATTERNS):
            return RetrievalDecision(
                route="direct",
                reason="high_confidence_direct_task",
                confidence=0.92,
                requested_mode=requested_mode,
            )
        if any(pattern.search(text) for pattern in self._FRESHNESS_PATTERNS):
            return RetrievalDecision(
                route="research",
                reason="freshness_signal",
                confidence=0.94,
                requested_mode=requested_mode,
            )
        if any(pattern.search(text) for pattern in self._DIRECT_PATTERNS):
            return RetrievalDecision(
                route="direct",
                reason="high_confidence_direct_task",
                confidence=0.92,
                requested_mode=requested_mode,
            )
        return RetrievalDecision(
            route="auto",
            reason="ambiguous_agent_decides",
            confidence=0.6,
            requested_mode=requested_mode,
        )
