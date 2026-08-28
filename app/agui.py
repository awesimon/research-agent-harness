from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterator


@dataclass
class AGUIProjection:
    """Translate durable harness events to the AG-UI SSE event vocabulary."""

    run_id: str
    thread_id: str
    assistant_message_id: str | None = None
    text_started: bool = False
    text_ended: bool = False
    tool_ids: set[str] = field(default_factory=set)

    def _base(self, event_type: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        return {"type": event_type, "runId": self.run_id, "threadId": self.thread_id, **(payload or {})}

    def project(self, event: dict[str, Any]) -> list[dict[str, Any]]:
        kind = event.get("type")
        payload = event.get("payload") or {}
        seq = event.get("seq") or event.get("sequence")
        out: list[dict[str, Any]] = []

        if kind == "run_started":
            out.append(self._base("RUN_STARTED", {"input": payload}))
        elif kind == "run_queued":
            # ``run_queued`` is an internal persistence event. AG-UI clients
            # expect RUN_STARTED to be the first lifecycle event, so do not
            # leak the queue transition as a custom protocol event.
            pass
        elif kind == "assistant_delta":
            if not self.text_started:
                self.assistant_message_id = str(payload.get("message_id") or f"msg_{self.run_id}")
                self.text_started = True
                out.append(self._base("TEXT_MESSAGE_START", {"messageId": self.assistant_message_id, "role": "assistant"}))
            delta = str(payload.get("text") or payload.get("delta") or "")
            if delta:
                out.append(self._base("TEXT_MESSAGE_CONTENT", {"messageId": self.assistant_message_id, "delta": delta}))
        elif kind == "reasoning_delta":
            delta = str(payload.get("text") or payload.get("delta") or "")
            if delta:
                out.append(self._base("CUSTOM", {"name": "reasoning_delta", "value": {"delta": delta, **payload}}))
        elif kind == "tool_call":
            tool_id = str(payload.get("tool_call_id") or payload.get("id") or f"tool_{len(self.tool_ids)}")
            self.tool_ids.add(tool_id)
            out.append(self._base("TOOL_CALL_START", {"toolCallId": tool_id, "toolCallName": payload.get("tool") or payload.get("name") or "tool"}))
            args = payload.get("arguments", {})
            out.append(self._base("TOOL_CALL_ARGS", {"toolCallId": tool_id, "delta": json.dumps(args, ensure_ascii=False)}))
            out.append(self._base("TOOL_CALL_END", {"toolCallId": tool_id}))
        elif kind == "tool_result":
            out.append(self._base("CUSTOM", {"name": "tool_result", "value": payload}))
        elif kind == "answer_completed":
            content = payload.get("content") or []
            text = ""
            if content and isinstance(content[0], dict):
                text = str(content[0].get("text") or "")
            if not self.text_started:
                self.assistant_message_id = str(payload.get("answer_id") or f"msg_{self.run_id}")
                self.text_started = True
                out.append(self._base("TEXT_MESSAGE_START", {"messageId": self.assistant_message_id, "role": "assistant"}))
                if text:
                    out.append(self._base("TEXT_MESSAGE_CONTENT", {"messageId": self.assistant_message_id, "delta": text}))
            if not self.text_ended:
                out.append(self._base("TEXT_MESSAGE_END", {"messageId": self.assistant_message_id}))
                self.text_ended = True
        elif kind == "run_completed":
            if self.text_started and not self.text_ended:
                out.append(self._base("TEXT_MESSAGE_END", {"messageId": self.assistant_message_id}))
                self.text_ended = True
            out.append(self._base("RUN_FINISHED", {"result": payload}))
        elif kind == "run_failed":
            out.append(self._base("RUN_ERROR", {
                "message": payload.get("message", "Run failed"),
                "code": payload.get("error_type") or payload.get("type") or "run_failed",
                "details": payload,
            }))
        elif kind == "run_cancelled":
            out.append(self._base("RUN_ERROR", {"message": "Run cancelled", "code": "cancelled", "details": payload}))
        elif kind in {"citation_validation", "response.output_text.annotation.added", "routing_decision", "turn_started", "skill_loaded", "tool_disabled"}:
            out.append(self._base("CUSTOM", {"name": kind, "value": payload}))
        # Keep event identity attached to every projection for replay/debugging.
        for item in out:
            item["eventId"] = event.get("id")
            if seq is not None:
                item["seq"] = seq
        return out


def parse_sse_cursor(value: str | None) -> tuple[int, int | None] | None:
    """Parse a durable or projected-frame SSE Last-Event-ID.

    Single-frame records use ``<sequence>`` for compatibility. Records that
    project one durable event into multiple AG-UI frames use ``<sequence>:<index>``.
    Invalid client input is ignored by the caller rather than turning a retry
    into a 4xx response.
    """
    if value is None:
        return None
    token = value.strip()
    if not token:
        return None
    parts = token.split(":")
    if len(parts) > 2 or not all(part.isdigit() for part in parts):
        return None
    sequence = int(parts[0])
    if sequence < 1:
        return None
    frame_index = int(parts[1]) if len(parts) == 2 else None
    return sequence, frame_index


def sse_frame(event: dict[str, Any], *, frame_id: str | None = None) -> str:
    """Encode one AG-UI event as an SSE record.

    A durable harness event can project to several AG-UI frames (for example
    one tool call becomes START/ARGS/END). ``frame_id`` lets the stream give
    each projected frame a resumable SSE identity while retaining the durable
    integer sequence in the JSON payload.
    """
    event_type = str(event["type"])
    identifier = frame_id if frame_id is not None else event.get("seq", event.get("eventId", ""))
    return f"id: {identifier}\nevent: {event_type}\ndata: {json.dumps(event, ensure_ascii=False)}\n\n"
