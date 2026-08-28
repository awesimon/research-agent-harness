import asyncio

import pytest
from pydantic import BaseModel

from app.harness.tools import BaseTool, ToolContext, ToolDefinition, ToolRegistry, ToolSpec, tool
from app.models import ToolExecutionResult


class AddInput(BaseModel):
    left: int
    right: int


class PrefixInput(BaseModel):
    value: str


def test_static_function_tool_uses_provider_neutral_contract_and_context() -> None:
    @tool(
        name="add_numbers",
        description="Add two integers.",
        input_model=AddInput,
        kind="calculation",
    )
    async def add_numbers(request: BaseModel, context: ToolContext) -> ToolExecutionResult:
        parsed = AddInput.model_validate(request)
        return ToolExecutionResult(
            content=str(parsed.left + parsed.right),
            metadata={"tenant": context.get("tenant")},
        )

    registry = ToolRegistry(timeout_seconds=1)
    registry.register(add_numbers)

    listed = registry.list()
    assert len(listed) == 1
    assert listed[0].name == "add_numbers"
    assert listed[0].input_schema["type"] == "object"
    assert listed[0].input_schema["required"] == ["left", "right"]
    assert listed[0].input_schema["properties"]["left"]["type"] == "integer"
    assert listed[0].input_schema["properties"]["right"]["type"] == "integer"
    assert "context" not in str(listed[0].input_schema)

    result = asyncio.run(registry.execute("add_numbers", {"left": 2, "right": 3}, context={"tenant": "acme"}))
    assert result.content == "5"
    assert result.metadata["tenant"] == "acme"


def test_instantiated_tool_supports_constructor_dependencies() -> None:
    class PrefixTool(BaseTool[PrefixInput]):
        definition = ToolDefinition(
            name="prefix_value",
            description="Prefix a value.",
            input_model=PrefixInput,
        )

        def __init__(self, prefix: str) -> None:
            self.prefix = prefix

        async def invoke(self, request: PrefixInput, context: ToolContext) -> ToolExecutionResult:
            return ToolExecutionResult(
                content=f"{self.prefix}{request.value}",
                metadata={"request_id": context.get("request_id")},
            )

    registry = ToolRegistry(timeout_seconds=1)
    registry.register(PrefixTool("unit:"))
    result = asyncio.run(
        registry.execute("prefix_value", {"value": "ok"}, context={"request_id": "req-1"})
    )
    assert result.content == "unit:ok"
    assert result.metadata["request_id"] == "req-1"


def test_static_and_instantiated_tools_expose_same_tool_info_contract() -> None:
    @tool(name="echo_static", description="Echo a value.", input_model=PrefixInput)
    async def echo_static(request: BaseModel, _context: ToolContext) -> ToolExecutionResult:
        parsed = PrefixInput.model_validate(request)
        return ToolExecutionResult(content=parsed.value)

    class EchoInstance(BaseTool[PrefixInput]):
        definition = ToolDefinition(
            name="echo_instance",
            description="Echo a value.",
            input_model=PrefixInput,
        )

        async def invoke(self, request: PrefixInput, context: ToolContext) -> ToolExecutionResult:
            return ToolExecutionResult(content=request.value)

    registry = ToolRegistry()
    registry.register(echo_static)
    registry.register(EchoInstance())
    by_name = {item.name: item for item in registry.list()}
    assert by_name["echo_static"].description == by_name["echo_instance"].description
    assert by_name["echo_static"].input_schema == by_name["echo_instance"].input_schema


def test_legacy_tool_spec_remains_compatible() -> None:
    async def legacy(request: BaseModel) -> ToolExecutionResult:
        parsed = PrefixInput.model_validate(request)
        return ToolExecutionResult(content=parsed.value)

    registry = ToolRegistry(timeout_seconds=1)
    registry.register(
        ToolSpec(
            name="legacy_echo",
            description="Echo a value.",
            input_model=PrefixInput,
            handler=legacy,
        )
    )
    result = asyncio.run(registry.execute("legacy_echo", {"value": "old"}))
    assert result.content == "old"


def test_tool_definition_validation() -> None:
    with pytest.raises(ValueError):
        ToolDefinition(name="bad name", description="x", input_model=PrefixInput)
    with pytest.raises(ValueError):
        ToolDefinition(name="ok", description=" ", input_model=PrefixInput)
    with pytest.raises(TypeError):
        ToolDefinition(name="ok", description="x", input_model=str)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ToolDefinition(name="ok", description="x", input_model=PrefixInput, max_attempts=0)
    with pytest.raises(ValueError):
        ToolDefinition(name="ok", description="x", input_model=PrefixInput, cache_ttl_seconds=-1)
