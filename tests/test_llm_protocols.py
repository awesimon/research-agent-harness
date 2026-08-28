import asyncio
import json

import httpx

from app.harness.llm import CompatibleLLMClient
from app.models import ChatMessage, ToolCall, ToolInfo


def test_anthropic_tool_result_grouping() -> None:
    messages = [
        ChatMessage(role="system", content="system"),
        ChatMessage(role="user", content="search"),
        ChatMessage(
            role="assistant",
            tool_calls=[ToolCall(id="call_1", name="search", arguments={"q": "rag"})],
        ),
        ChatMessage(role="tool", tool_call_id="call_1", name="search", content="result"),
    ]
    result = CompatibleLLMClient._anthropic_messages(messages)
    assert result[1]["content"][0]["type"] == "tool_use"
    assert result[2]["content"][0]["type"] == "tool_result"
    assert result[2]["content"][0]["tool_use_id"] == "call_1"


def test_openai_tool_call_serialization() -> None:
    message = ChatMessage(
        role="assistant",
        tool_calls=[ToolCall(id="call_1", name="search", arguments={"q": "rag"})],
    )
    result = CompatibleLLMClient._openai_message(message)
    assert result["tool_calls"][0]["function"]["name"] == "search"
    assert '"q": "rag"' in result["tool_calls"][0]["function"]["arguments"]


def test_anthropic_stream_normalizes_reasoning_text_and_tool_calls() -> None:
    def data(payload):
        return f"data: {json.dumps(payload)}\n\n"

    body = "".join(
        [
            data(
                {
                    "type": "message_start",
                    "message": {"id": "msg-test", "usage": {"input_tokens": 11}},
                }
            ),
            data(
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "thinking_delta", "thinking": "plan"},
                }
            ),
            data(
                {
                    "type": "content_block_delta",
                    "index": 1,
                    "delta": {"type": "text_delta", "text": "answer"},
                }
            ),
            data(
                {
                    "type": "content_block_start",
                    "index": 2,
                    "content_block": {"type": "tool_use", "id": "call-1", "name": "search"},
                }
            ),
            data(
                {
                    "type": "content_block_delta",
                    "index": 2,
                    "delta": {"type": "input_json_delta", "partial_json": '{"q":"rag"}'},
                }
            ),
            data(
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "tool_use"},
                    "usage": {"output_tokens": 9},
                }
            ),
        ]
    )

    requests: list[dict] = []

    async def scenario():
        def respond(request: httpx.Request) -> httpx.Response:
            requests.append(json.loads(request.content))
            return httpx.Response(200, content=body, request=request)

        transport = httpx.MockTransport(
            respond
        )
        client = httpx.AsyncClient(transport=transport)
        llm = CompatibleLLMClient(
            base_url="https://example.test",
            api_key="test",
            model="test",
            api_style="anthropic",
            client=client,
        )
        chunks = [
            chunk
            async for chunk in llm.stream(
                [ChatMessage(role="user", content="question")],
                [ToolInfo(name="search", description="search", input_schema={})],
                thinking=True,
            )
        ]
        await client.aclose()
        return chunks

    chunks = asyncio.run(scenario())
    assert [chunk.type for chunk in chunks] == [
        "reasoning_delta",
        "text_delta",
        "final",
    ]
    final = chunks[-1].response
    assert final is not None
    assert final.reasoning == "plan"
    assert final.content == "answer"
    assert final.tool_calls[0].arguments == {"q": "rag"}
    assert final.usage == {"input_tokens": 11, "output_tokens": 9}
    assert requests[0]["thinking"] == {"type": "enabled"}


def test_openai_stream_accumulates_tool_call_fragments_and_sends_function_schema() -> None:
    from types import SimpleNamespace

    requests: list[dict] = []

    def tool_delta(*, index, call_id, name, arguments):
        return SimpleNamespace(
            index=index,
            id=call_id,
            function=SimpleNamespace(name=name, arguments=arguments),
        )

    chunks = [
        SimpleNamespace(
            id="chatcmpl-test",
            usage=None,
            choices=[
                SimpleNamespace(
                    finish_reason=None,
                    delta=SimpleNamespace(
                        content=None,
                        reasoning_content=None,
                        model_extra={},
                        tool_calls=[
                            tool_delta(
                                index=0,
                                call_id="call-1",
                                name="sea",
                                arguments='{"q":',
                            )
                        ],
                    ),
                )
            ],
        ),
        SimpleNamespace(
            id="chatcmpl-test",
            usage=None,
            choices=[
                SimpleNamespace(
                    finish_reason="tool_calls",
                    delta=SimpleNamespace(
                        content=None,
                        reasoning_content=None,
                        model_extra={},
                        tool_calls=[
                            tool_delta(
                                index=0,
                                call_id=None,
                                name="rch",
                                arguments='"rag"}',
                            )
                        ],
                    ),
                )
            ],
        ),
        SimpleNamespace(
            id="chatcmpl-test",
            usage=SimpleNamespace(prompt_tokens=12, completion_tokens=7),
            choices=[],
        ),
    ]

    class FakeStream:
        def __init__(self, values):
            self.values = iter(values)

        def __aiter__(self):
            return self

        async def __anext__(self):
            try:
                return next(self.values)
            except StopIteration as exc:
                raise StopAsyncIteration from exc

    class FakeCompletions:
        async def create(self, **request):
            requests.append(request)
            return FakeStream(chunks)

    async def scenario():
        llm = CompatibleLLMClient(
            base_url="https://example.test/v1",
            api_key="test",
            model="test",
            api_style="openai",
        )
        llm._openai_client = SimpleNamespace(
            chat=SimpleNamespace(completions=FakeCompletions())
        )
        return [
            chunk
            async for chunk in llm.stream(
                [ChatMessage(role="user", content="question")],
                [
                    ToolInfo(
                        name="search",
                        description="Search records",
                        input_schema={
                            "type": "object",
                            "properties": {"q": {"type": "string"}},
                            "required": ["q"],
                        },
                    )
                ],
            )
        ]

    result = asyncio.run(scenario())
    final = result[-1].response
    assert final is not None
    assert final.stop_reason == "tool_calls"
    assert final.tool_calls == [ToolCall(id="call-1", name="search", arguments={"q": "rag"})]
    assert final.usage == {"input_tokens": 12, "output_tokens": 7}
    assert requests[0]["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "search",
                "description": "Search records",
                "parameters": {
                    "type": "object",
                    "properties": {"q": {"type": "string"}},
                    "required": ["q"],
                },
            },
        }
    ]


def test_malformed_openai_tool_arguments_are_preserved_as_raw() -> None:
    assert CompatibleLLMClient._parse_tool_arguments('{"q":') == {"_raw": '{"q":'}
    assert CompatibleLLMClient._parse_tool_arguments('[1, 2]') == {"_raw": "[1, 2]"}


def test_openai_and_anthropic_adapters_consume_the_same_tool_info() -> None:
    tool = ToolInfo(
        name="search",
        description="Search records",
        input_schema={
            "type": "object",
            "properties": {"q": {"type": "string"}},
            "required": ["q"],
        },
    )
    openai = CompatibleLLMClient._openai_tools([tool])
    assert openai[0]["function"]["parameters"] == tool.input_schema

    messages = [ChatMessage(role="user", content="find")]
    # The Anthropic adapter has no provider-specific input model: it carries
    # exactly the same ToolInfo fields under its wire-level names.
    anthropic = CompatibleLLMClient._anthropic_tools([tool])
    assert anthropic == [
        {"name": "search", "description": "Search records", "input_schema": tool.input_schema}
    ]
    assert messages[0].content == "find"
