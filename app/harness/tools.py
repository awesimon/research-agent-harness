from __future__ import annotations

import asyncio
import inspect
import json
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, ClassVar, Generic, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel, ValidationError

from app.models import ToolExecutionResult, ToolInfo


InputT = TypeVar("InputT", bound=BaseModel)
ToolHandler = Callable[[BaseModel], Awaitable[ToolExecutionResult]]
ContextualToolHandler = Callable[
    [BaseModel, "ToolContext"], Awaitable[ToolExecutionResult]
]
_TOOL_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


@dataclass(frozen=True, slots=True)
class ToolContext:
    """Backend-owned execution context that is never exposed in the tool schema."""

    values: Mapping[str, Any]

    def get(self, key: str, default: Any = None) -> Any:
        return self.values.get(key, default)


@dataclass(frozen=True, slots=True)
class ToolDefinition:
    """Provider-neutral contract for every tool registered in the harness.

    Provider adapters convert this definition to OpenAI function tools,
    Anthropic tools, or another wire format. Tool implementations never need to
    depend on a provider-specific request schema.
    """

    name: str
    description: str
    input_model: type[BaseModel]
    kind: str = "capability"
    best_for: str = "Use when its description directly matches the task."
    parallel_safe: bool = True
    max_attempts: int = 1
    cache_ttl_seconds: float = 0

    def __post_init__(self) -> None:
        if not _TOOL_NAME_RE.fullmatch(self.name):
            raise ValueError(
                "Tool name must be 1-64 letters, numbers, underscores, or hyphens."
            )
        if not self.description.strip():
            raise ValueError("Tool description must not be empty.")
        if not inspect.isclass(self.input_model) or not issubclass(
            self.input_model, BaseModel
        ):
            raise TypeError("Tool input_model must be a Pydantic BaseModel class.")
        if self.max_attempts < 1:
            raise ValueError("Tool max_attempts must be at least 1.")
        if self.cache_ttl_seconds < 0:
            raise ValueError("Tool cache_ttl_seconds must not be negative.")

    def info(self) -> ToolInfo:
        schema = self.input_model.model_json_schema()
        schema.pop("title", None)
        return ToolInfo(
            name=self.name,
            description=self.description,
            input_schema=schema,
        )


@runtime_checkable
class Tool(Protocol):
    """Uniform runtime interface implemented by static and instantiated tools."""

    definition: ToolDefinition

    async def invoke(
        self, request: BaseModel, context: ToolContext
    ) -> ToolExecutionResult: ...


class BaseTool(Generic[InputT], ABC):
    """Base class for tools that need constructor-injected clients or config."""

    definition: ClassVar[ToolDefinition]

    @property
    def name(self) -> str:
        return self.definition.name

    @property
    def description(self) -> str:
        return self.definition.description

    @abstractmethod
    async def invoke(
        self, request: InputT, context: ToolContext
    ) -> ToolExecutionResult:
        raise NotImplementedError

    async def __call__(self, request: BaseModel) -> ToolExecutionResult:
        """Compatibility shim for code that called tool instances directly."""

        return await self.invoke(request, ToolContext(current_tool_context.get()))


@dataclass(slots=True)
class FunctionTool:
    """Tool implementation backed by a static async function."""

    definition: ToolDefinition
    handler: ContextualToolHandler

    async def invoke(
        self, request: BaseModel, context: ToolContext
    ) -> ToolExecutionResult:
        return await self.handler(request, context)

    async def __call__(self, request: BaseModel) -> ToolExecutionResult:
        return await self.invoke(request, ToolContext(current_tool_context.get()))


def tool(
    *,
    name: str,
    description: str,
    input_model: type[InputT],
    kind: str = "capability",
    best_for: str = "Use when its description directly matches the task.",
    parallel_safe: bool = True,
    max_attempts: int = 1,
    cache_ttl_seconds: float = 0,
) -> Callable[[ContextualToolHandler], FunctionTool]:
    """Declare a static function as a provider-neutral harness tool."""

    definition = ToolDefinition(
        name=name,
        description=description,
        input_model=input_model,
        kind=kind,
        best_for=best_for,
        parallel_safe=parallel_safe,
        max_attempts=max_attempts,
        cache_ttl_seconds=cache_ttl_seconds,
    )

    def decorate(handler: ContextualToolHandler) -> FunctionTool:
        return FunctionTool(definition=definition, handler=handler)

    return decorate


@dataclass(slots=True)
class ToolSpec:
    """Backward-compatible adapter for legacy one-argument handlers.

    New static tools should use ``@tool`` and stateful tools should derive from
    ``BaseTool``. Keeping this adapter allows existing integrations to migrate
    without changing their execution semantics.
    """

    name: str
    description: str
    input_model: type[BaseModel]
    handler: ToolHandler
    kind: str = "capability"
    best_for: str = "Use when its description directly matches the task."
    parallel_safe: bool = True
    max_attempts: int = 1
    cache_ttl_seconds: float = 0

    @property
    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            input_model=self.input_model,
            kind=self.kind,
            best_for=self.best_for,
            parallel_safe=self.parallel_safe,
            max_attempts=self.max_attempts,
            cache_ttl_seconds=self.cache_ttl_seconds,
        )

    def info(self) -> ToolInfo:
        return self.definition.info()

    async def invoke(
        self, request: BaseModel, context: ToolContext
    ) -> ToolExecutionResult:
        return await self.handler(request)


# Identity and authorization context remains available as a compatibility shim
# for older handlers. New tools receive ToolContext explicitly via invoke().
current_tool_context: ContextVar[dict[str, Any]] = ContextVar(
    "current_tool_context", default={}
)


class ToolRegistry:
    def __init__(self, *, max_parallel: int = 4, timeout_seconds: float = 45):
        self._tools: dict[str, Tool] = {}
        self._cache: dict[str, tuple[float, ToolExecutionResult]] = {}
        self._semaphore = asyncio.Semaphore(max_parallel)
        self.timeout_seconds = timeout_seconds

    def register(self, registered_tool: Tool) -> None:
        if not isinstance(registered_tool, Tool):
            raise TypeError(
                "Tool must expose a ToolDefinition and async invoke(request, context)."
            )
        definition = registered_tool.definition
        if definition.name in self._tools:
            raise ValueError(f"Duplicate tool: {definition.name}")
        self._tools[definition.name] = registered_tool

    def list(self) -> list[ToolInfo]:
        return [tool.definition.info() for tool in self._tools.values()]

    def is_retrieval(self, name: str) -> bool:
        registered_tool = self._tools.get(name)
        return bool(registered_tool and registered_tool.definition.kind == "retrieval")

    def retrieval_names(self) -> set[str]:
        return {
            name
            for name, registered_tool in self._tools.items()
            if registered_tool.definition.kind == "retrieval"
        }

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
        for registered_tool in self._tools.values():
            definition = registered_tool.definition
            parallel = "parallel-safe" if definition.parallel_safe else "serial"
            lines.append(
                f"- {definition.name} [{definition.kind}, {parallel}]: {definition.best_for}"
            )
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

    async def execute(
        self,
        name: str,
        arguments: dict[str, Any],
        *,
        context: dict[str, Any] | None = None,
    ) -> ToolExecutionResult:
        registered_tool = self._tools.get(name)
        if registered_tool is None:
            return ToolExecutionResult(
                content=f"Tool '{name}' is not available.",
                is_error=True,
            )
        definition = registered_tool.definition
        try:
            validated = definition.input_model.model_validate(arguments)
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

        tool_context = ToolContext(dict(context or {}))
        for attempt in range(1, definition.max_attempts + 1):
            try:
                async with self._semaphore:
                    token = current_tool_context.set(dict(tool_context.values))
                    try:
                        result = await asyncio.wait_for(
                            registered_tool.invoke(validated, tool_context),
                            timeout=self.timeout_seconds,
                        )
                    finally:
                        current_tool_context.reset(token)
                result.metadata = {**result.metadata, "attempts": attempt}
                if definition.cache_ttl_seconds > 0 and not result.is_error:
                    self._cache[fingerprint] = (
                        time.monotonic() + definition.cache_ttl_seconds,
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
            if attempt < definition.max_attempts:
                await asyncio.sleep(min(1.0, 0.2 * 2 ** (attempt - 1)))
        return failure
