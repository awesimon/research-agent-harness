from __future__ import annotations

import asyncio
import json
import time
from contextvars import ContextVar
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from app.models import ToolExecutionResult, ToolInfo


InputT = TypeVar("InputT", bound=BaseModel)
ToolHandler = Callable[[BaseModel], Awaitable[ToolExecutionResult]]

# Identity and authorization context is backend-controlled rather than exposed
# as an LLM tool argument. ContextVars also isolate concurrent tool calls.
current_tool_context: ContextVar[dict[str, Any]] = ContextVar("current_tool_context", default={})


@dataclass(slots=True)
class ToolSpec:
    name: str
    description: str
    input_model: type[BaseModel]
    handler: ToolHandler
    kind: str = "capability"
    best_for: str = "Use when its description directly matches the task."
    parallel_safe: bool = True
    max_attempts: int = 1
    cache_ttl_seconds: float = 0

    def info(self) -> ToolInfo:
        schema = self.input_model.model_json_schema()
        schema.pop("title", None)
        return ToolInfo(
            name=self.name,
            description=self.description,
            input_schema=schema,
        )


class ToolRegistry:
    def __init__(self, *, max_parallel: int = 4, timeout_seconds: float = 45):
        self._tools: dict[str, ToolSpec] = {}
        self._cache: dict[str, tuple[float, ToolExecutionResult]] = {}
        self._semaphore = asyncio.Semaphore(max_parallel)
        self.timeout_seconds = timeout_seconds

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._tools:
            raise ValueError(f"Duplicate tool: {spec.name}")
        self._tools[spec.name] = spec

    def list(self) -> list[ToolInfo]:
        return [tool.info() for tool in self._tools.values()]

    def is_retrieval(self, name: str) -> bool:
        tool = self._tools.get(name)
        return bool(tool and tool.kind == "retrieval")

    def retrieval_names(self) -> set[str]:
        return {name for name, tool in self._tools.items() if tool.kind == "retrieval"}

    def planning_prompt(self) -> str:
        lines = [
            "Tool planning policy:",
            "- Calling no tool is the correct plan when external evidence is unnecessary.",
            "- Never call a tool merely because it is available. Each call must close a specific evidence gap in the user's request.",
            "- Decompose the question into the smallest necessary evidence needs before calling tools.",
            "- Select tools from their declared best-for scope; never call every source speculatively.",
            "- Unless the user explicitly requests cross-source corroboration or names multiple source types, choose exactly one best retrieval tool. Do not query OpenAlex and arXiv for the same paper.",
            "- Put independent, parallel-safe calls in one assistant tool-call response so the harness runs them concurrently.",
            "- Use focused queries with distinct purposes. Never repeat an equivalent tool call.",
            "- For papers from an organization, company, university, or institute, use a structured institution/affiliation field when the selected tool provides one. Treat this as an author-affiliation constraint, not a topical keyword search.",
            "- Keep the topic query empty when the user asks only for an organization's publications. Never guess a topic from the organization's products or business.",
            "- After results arrive, check coverage and stop as soon as the evidence supports the answer.",
            "- For a single-source question, one successful retrieval with at least three relevant records is normally enough; do not broaden merely to accumulate results.",
            "Available tool routing metadata:",
        ]
        for tool in self._tools.values():
            parallel = "parallel-safe" if tool.parallel_safe else "serial"
            lines.append(f"- {tool.name} [{tool.kind}, {parallel}]: {tool.best_for}")
        return "\n".join(lines)

    @staticmethod
    def call_fingerprint(
        name: str,
        arguments: dict[str, Any],
        *,
        context: dict[str, Any] | None = None,
    ) -> str:
        normalized = json.dumps(
            {"arguments": arguments, "context": context or {}},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return f"{name}:{normalized}"

    async def execute(self, name: str, arguments: dict[str, Any], *, context: dict[str, Any] | None = None) -> ToolExecutionResult:
        spec = self._tools.get(name)
        if spec is None:
            return ToolExecutionResult(
                content=f"Tool '{name}' is not available.",
                is_error=True,
            )
        try:
            validated = spec.input_model.model_validate(arguments)
        except ValidationError as exc:
            return ToolExecutionResult(
                content=f"Invalid arguments for {name}: {exc}",
                is_error=True,
            )
        fingerprint = self.call_fingerprint(name, arguments, context=context)
        cached = self._cache.get(fingerprint)
        if cached is not None and cached[0] > time.monotonic():
            result = cached[1].model_copy(deep=True)
            result.metadata = {**result.metadata, "cache_hit": True}
            return result

        for attempt in range(1, max(1, spec.max_attempts) + 1):
            try:
                async with self._semaphore:
                    token = current_tool_context.set(dict(context or {}))
                    try:
                        result = await asyncio.wait_for(
                            spec.handler(validated), timeout=self.timeout_seconds
                        )
                    finally:
                        current_tool_context.reset(token)
                result.metadata = {**result.metadata, "attempts": attempt}
                if spec.cache_ttl_seconds > 0 and not result.is_error:
                    self._cache[fingerprint] = (
                        time.monotonic() + spec.cache_ttl_seconds,
                        result.model_copy(deep=True),
                    )
                return result
            except TimeoutError:
                failure = ToolExecutionResult(
                    content=f"Tool '{name}' timed out after {self.timeout_seconds:g} seconds.",
                    is_error=True,
                    metadata={"reason": "timeout", "attempts": attempt},
                )
            except Exception as exc:  # returned to the model as an observation
                failure = ToolExecutionResult(
                    content=f"Tool '{name}' failed: {type(exc).__name__}: {exc}",
                    is_error=True,
                    metadata={
                        "reason": "exception",
                        "error_type": type(exc).__name__,
                        "attempts": attempt,
                    },
                )
            if attempt < spec.max_attempts:
                await asyncio.sleep(min(1.0, 0.2 * 2 ** (attempt - 1)))
        return failure
