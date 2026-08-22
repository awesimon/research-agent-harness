from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any, Protocol

import httpx
from openai import APIError, AsyncOpenAI

from app.models import ChatMessage, LLMResponse, LLMStreamChunk, ToolCall, ToolInfo


class LLMError(RuntimeError):
    pass


class LLMClient(Protocol):
    async def complete(
        self,
        messages: list[ChatMessage],
        tools: list[ToolInfo],
        *,
        thinking: bool = False,
    ) -> LLMResponse: ...

    def stream(
        self,
        messages: list[ChatMessage],
        tools: list[ToolInfo],
        *,
        thinking: bool = False,
    ) -> AsyncIterator[LLMStreamChunk]: ...


class CompatibleLLMClient:
    """A normalized client for Anthropic Messages and OpenAI Chat Completions."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        api_style: str,
        auth_mode: str = "auto",
        timeout_seconds: float = 180,
        max_tokens: int = 4096,
        client: httpx.AsyncClient | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.api_style = api_style
        self.auth_mode = auth_mode
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self._owns_client = client is None
        self.client = client or httpx.AsyncClient(timeout=timeout_seconds)
        self._openai_client: AsyncOpenAI | None = None

    async def complete(
        self,
        messages: list[ChatMessage],
        tools: list[ToolInfo],
        *,
        thinking: bool = False,
    ) -> LLMResponse:
        if not self.api_key:
            raise LLMError("LLM_API_KEY is not configured")
        if self.api_style == "anthropic":
            return await self._complete_anthropic(messages, tools, thinking=thinking)
        return await self._complete_openai(messages, tools, thinking=thinking)

    async def stream(
        self,
        messages: list[ChatMessage],
        tools: list[ToolInfo],
        *,
        thinking: bool = False,
    ) -> AsyncIterator[LLMStreamChunk]:
        if not self.api_key:
            raise LLMError("LLM_API_KEY is not configured")
        if self.api_style == "anthropic":
            async for chunk in self._stream_anthropic(messages, tools, thinking=thinking):
                yield chunk
            return
        async for chunk in self._stream_openai(messages, tools, thinking=thinking):
            yield chunk

    async def _complete_anthropic(
        self,
        messages: list[ChatMessage],
        tools: list[ToolInfo],
        *,
        thinking: bool,
    ) -> LLMResponse:
        system = "\n\n".join(message.content for message in messages if message.role == "system")
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": self._anthropic_messages(messages),
            "thinking": {"type": "enabled" if thinking else "disabled"},
        }
        if system:
            payload["system"] = system
        if tools:
            payload["tools"] = [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.input_schema,
                }
                for tool in tools
            ]

        response = await self._post(self._anthropic_endpoint(), payload, self._anthropic_headers())
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in response.get("content", []):
            if block.get("type") == "text":
                content_parts.append(block.get("text", ""))
            elif block.get("type") == "thinking":
                reasoning_parts.append(block.get("thinking", ""))
            elif block.get("type") == "tool_use":
                tool_calls.append(
                    ToolCall(
                        id=block["id"],
                        name=block["name"],
                        arguments=block.get("input") or {},
                    )
                )
        usage = response.get("usage") or {}
        return LLMResponse(
            content="".join(content_parts),
            reasoning="".join(reasoning_parts),
            tool_calls=tool_calls,
            stop_reason=response.get("stop_reason"),
            usage={
                "input_tokens": int(usage.get("input_tokens", 0)),
                "output_tokens": int(usage.get("output_tokens", 0)),
            },
            raw_request_id=response.get("request_id"),
        )

    async def _complete_openai(
        self,
        messages: list[ChatMessage],
        tools: list[ToolInfo],
        *,
        thinking: bool,
    ) -> LLMResponse:
        request: dict[str, Any] = {
            "model": self.model,
            "messages": [self._openai_message(message) for message in messages],
            "extra_body": {"thinking": {"type": "enabled" if thinking else "disabled"}},
        }
        if tools:
            request["tools"] = self._openai_tools(tools)
        try:
            response = await self._openai_sdk().chat.completions.create(**request)
        except APIError as exc:
            raise LLMError(f"OpenAI-compatible request failed: {exc}") from exc
        choice = response.choices[0]
        message = choice.message
        calls: list[ToolCall] = []
        for raw_call in message.tool_calls or []:
            arguments = self._parse_tool_arguments(raw_call.function.arguments)
            calls.append(
                ToolCall(
                    id=raw_call.id,
                    name=raw_call.function.name,
                    arguments=arguments,
                )
            )
        usage = response.usage
        reasoning = getattr(message, "reasoning_content", None)
        if reasoning is None and message.model_extra:
            reasoning = message.model_extra.get("reasoning_content")
        return LLMResponse(
            content=message.content or "",
            reasoning=reasoning or "",
            tool_calls=calls,
            stop_reason=choice.finish_reason,
            usage={
                "input_tokens": int(usage.prompt_tokens if usage else 0),
                "output_tokens": int(usage.completion_tokens if usage else 0),
            },
            raw_request_id=response.id,
        )

    async def _stream_openai(
        self,
        messages: list[ChatMessage],
        tools: list[ToolInfo],
        *,
        thinking: bool,
    ) -> AsyncIterator[LLMStreamChunk]:
        request: dict[str, Any] = {
            "model": self.model,
            "messages": [self._openai_message(message) for message in messages],
            "stream": True,
            "stream_options": {"include_usage": True},
            "extra_body": {"thinking": {"type": "enabled" if thinking else "disabled"}},
        }
        if tools:
            request["tools"] = self._openai_tools(tools)
        try:
            stream = await self._openai_sdk().chat.completions.create(**request)
            content_parts: list[str] = []
            reasoning_parts: list[str] = []
            raw_calls: dict[int, dict[str, str]] = {}
            stop_reason: str | None = None
            request_id: str | None = None
            usage = {"input_tokens": 0, "output_tokens": 0}
            async for chunk in stream:
                request_id = request_id or chunk.id
                if chunk.usage is not None:
                    usage = {
                        "input_tokens": int(chunk.usage.prompt_tokens),
                        "output_tokens": int(chunk.usage.completion_tokens),
                    }
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                delta = choice.delta
                if delta.content:
                    content_parts.append(delta.content)
                    yield LLMStreamChunk(type="text_delta", text=delta.content)
                reasoning = getattr(delta, "reasoning_content", None)
                if reasoning is None and delta.model_extra:
                    reasoning = delta.model_extra.get("reasoning_content")
                if reasoning:
                    reasoning_parts.append(reasoning)
                    yield LLMStreamChunk(type="reasoning_delta", text=reasoning)
                for raw_call in delta.tool_calls or []:
                    target = raw_calls.setdefault(
                        raw_call.index,
                        {"id": "", "name": "", "arguments": ""},
                    )
                    if raw_call.id:
                        target["id"] = raw_call.id
                    if raw_call.function:
                        if raw_call.function.name:
                            target["name"] += raw_call.function.name
                        if raw_call.function.arguments:
                            target["arguments"] += raw_call.function.arguments
                if choice.finish_reason:
                    stop_reason = choice.finish_reason
            calls = [
                ToolCall(
                    id=value["id"] or f"call_{index}",
                    name=value["name"],
                    arguments=self._parse_tool_arguments(value["arguments"]),
                )
                for index, value in sorted(raw_calls.items())
            ]
            yield LLMStreamChunk(
                type="final",
                response=LLMResponse(
                    content="".join(content_parts),
                    reasoning="".join(reasoning_parts),
                    tool_calls=calls,
                    stop_reason=stop_reason,
                    usage=usage,
                    raw_request_id=request_id,
                ),
            )
        except APIError as exc:
            raise LLMError(f"OpenAI-compatible stream failed: {exc}") from exc

    async def _stream_anthropic(
        self,
        messages: list[ChatMessage],
        tools: list[ToolInfo],
        *,
        thinking: bool,
    ) -> AsyncIterator[LLMStreamChunk]:
        system = "\n\n".join(message.content for message in messages if message.role == "system")
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": self._anthropic_messages(messages),
            "stream": True,
            "thinking": {"type": "enabled" if thinking else "disabled"},
        }
        if system:
            payload["system"] = system
        if tools:
            payload["tools"] = [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.input_schema,
                }
                for tool in tools
            ]

        try:
            async with self.client.stream(
                "POST",
                self._anthropic_endpoint(),
                headers=self._anthropic_headers(),
                json=payload,
            ) as response:
                if response.status_code >= 400:
                    detail = (await response.aread()).decode(errors="replace")[:500]
                    request_id = response.headers.get("x-request-id", "unknown")
                    raise LLMError(
                        f"LLM endpoint returned HTTP {response.status_code} "
                        f"(request_id={request_id}): {detail}"
                    )

                content_parts: list[str] = []
                reasoning_parts: list[str] = []
                raw_calls: dict[int, dict[str, str]] = {}
                usage = {"input_tokens": 0, "output_tokens": 0}
                stop_reason: str | None = None
                request_id = response.headers.get("x-request-id")
                async for line in response.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    raw_data = line[5:].strip()
                    if not raw_data or raw_data == "[DONE]":
                        continue
                    try:
                        event = json.loads(raw_data)
                    except json.JSONDecodeError:
                        continue
                    event_type = event.get("type")
                    if event_type == "message_start":
                        message = event.get("message") or {}
                        request_id = request_id or message.get("id")
                        initial_usage = message.get("usage") or {}
                        usage["input_tokens"] = int(initial_usage.get("input_tokens", 0))
                    elif event_type == "content_block_start":
                        block = event.get("content_block") or {}
                        if block.get("type") == "tool_use":
                            raw_calls[int(event.get("index", 0))] = {
                                "id": block.get("id", ""),
                                "name": block.get("name", ""),
                                "arguments": "",
                            }
                    elif event_type == "content_block_delta":
                        delta = event.get("delta") or {}
                        delta_type = delta.get("type")
                        if delta_type == "text_delta":
                            text = delta.get("text", "")
                            if text:
                                content_parts.append(text)
                                yield LLMStreamChunk(type="text_delta", text=text)
                        elif delta_type == "thinking_delta":
                            text = delta.get("thinking", "")
                            if text:
                                reasoning_parts.append(text)
                                yield LLMStreamChunk(type="reasoning_delta", text=text)
                        elif delta_type == "input_json_delta":
                            target = raw_calls.setdefault(
                                int(event.get("index", 0)),
                                {"id": "", "name": "", "arguments": ""},
                            )
                            target["arguments"] += delta.get("partial_json", "")
                    elif event_type == "message_delta":
                        delta = event.get("delta") or {}
                        stop_reason = delta.get("stop_reason") or stop_reason
                        final_usage = event.get("usage") or {}
                        usage["output_tokens"] = int(final_usage.get("output_tokens", 0))

                calls = [
                    ToolCall(
                        id=value["id"] or f"call_{index}",
                        name=value["name"],
                        arguments=self._parse_tool_arguments(value["arguments"]),
                    )
                    for index, value in sorted(raw_calls.items())
                ]
                yield LLMStreamChunk(
                    type="final",
                    response=LLMResponse(
                        content="".join(content_parts),
                        reasoning="".join(reasoning_parts),
                        tool_calls=calls,
                        stop_reason=stop_reason,
                        usage=usage,
                        raw_request_id=request_id,
                    ),
                )
        except httpx.HTTPError as exc:
            raise LLMError(f"LLM stream failed: {exc}") from exc

    async def _post(
        self, endpoint: str, payload: dict[str, Any], headers: dict[str, str]
    ) -> dict[str, Any]:
        try:
            response = await self.client.post(endpoint, headers=headers, json=payload)
            response.raise_for_status()
            body = response.json()
            if not isinstance(body, dict):
                raise LLMError("The LLM endpoint returned a non-object response")
            return body
        except httpx.HTTPStatusError as exc:
            request_id = exc.response.headers.get("x-request-id", "unknown")
            detail = exc.response.text[:500]
            raise LLMError(
                f"LLM endpoint returned HTTP {exc.response.status_code} "
                f"(request_id={request_id}): {detail}"
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"LLM request failed: {exc}") from exc
        except ValueError as exc:
            raise LLMError("LLM endpoint returned invalid JSON") from exc

    def _anthropic_headers(self) -> dict[str, str]:
        mode = self.auth_mode
        if mode == "auto":
            mode = "bearer" if "volces.com" in self.base_url else "x-api-key"
        headers = {"Content-Type": "application/json", "anthropic-version": "2023-06-01"}
        if mode == "bearer":
            headers["Authorization"] = f"Bearer {self.api_key}"
        else:
            headers["x-api-key"] = self.api_key
        return headers

    def _anthropic_endpoint(self) -> str:
        if self.base_url.endswith("/v1"):
            return f"{self.base_url}/messages"
        return f"{self.base_url}/v1/messages"

    def _openai_endpoint(self) -> str:
        if self.base_url.endswith(("/v1", "/v3")):
            return f"{self.base_url}/chat/completions"
        if self.base_url.endswith("/api/coding"):
            return f"{self.base_url}/v3/chat/completions"
        return f"{self.base_url}/chat/completions"

    def _openai_sdk_base_url(self) -> str:
        if self.base_url.endswith("/api/coding"):
            return f"{self.base_url}/v3"
        return self.base_url

    def _openai_sdk(self) -> AsyncOpenAI:
        if self._openai_client is None:
            self._openai_client = AsyncOpenAI(
                api_key=self.api_key,
                base_url=self._openai_sdk_base_url(),
                timeout=self.timeout_seconds,
                max_retries=2,
            )
        return self._openai_client

    @staticmethod
    def _openai_tools(tools: list[ToolInfo]) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.input_schema,
                },
            }
            for tool in tools
        ]

    @staticmethod
    def _parse_tool_arguments(arguments: str | None) -> dict[str, Any]:
        raw = arguments or "{}"
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {"_raw": raw}
        return parsed if isinstance(parsed, dict) else {"_raw": raw}

    @staticmethod
    def _openai_message(message: ChatMessage) -> dict[str, Any]:
        output: dict[str, Any] = {"role": message.role, "content": message.content}
        if message.role == "assistant" and message.tool_calls:
            output["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": json.dumps(call.arguments, ensure_ascii=False),
                    },
                }
                for call in message.tool_calls
            ]
        if message.role == "tool":
            output["tool_call_id"] = message.tool_call_id
            if message.name:
                output["name"] = message.name
        return output

    @staticmethod
    def _anthropic_messages(messages: list[ChatMessage]) -> list[dict[str, Any]]:
        normalized: list[dict[str, Any]] = []
        pending_tool_results: list[dict[str, Any]] = []

        def flush_tool_results() -> None:
            if pending_tool_results:
                normalized.append({"role": "user", "content": list(pending_tool_results)})
                pending_tool_results.clear()

        for message in messages:
            if message.role == "system":
                continue
            if message.role == "tool":
                pending_tool_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": message.tool_call_id,
                        "content": message.content,
                    }
                )
                continue
            flush_tool_results()
            if message.role == "assistant" and message.tool_calls:
                blocks: list[dict[str, Any]] = []
                if message.content:
                    blocks.append({"type": "text", "text": message.content})
                blocks.extend(
                    {
                        "type": "tool_use",
                        "id": call.id,
                        "name": call.name,
                        "input": call.arguments,
                    }
                    for call in message.tool_calls
                )
                normalized.append({"role": "assistant", "content": blocks})
            else:
                role = "assistant" if message.role == "assistant" else "user"
                normalized.append({"role": role, "content": message.content})
        flush_tool_results()
        return normalized

    async def close(self) -> None:
        if self._openai_client is not None:
            await self._openai_client.close()
        if self._owns_client:
            await self.client.aclose()
