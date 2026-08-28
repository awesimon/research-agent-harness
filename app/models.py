from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field, field_validator, model_validator


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None


class LLMResponse(BaseModel):
    content: str = ""
    reasoning: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    stop_reason: str | None = None
    usage: dict[str, int] = Field(default_factory=dict)
    raw_request_id: str | None = None


class LLMStreamChunk(BaseModel):
    type: Literal["text_delta", "reasoning_delta", "final"]
    text: str = ""
    response: LLMResponse | None = None


class SourceLocator(BaseModel):
    page: int | None = None
    section: str | None = None
    paragraph: int | None = None
    row_ids: list[str] = Field(default_factory=list)
    timestamp: str | None = None
    label: str | None = None


class Evidence(BaseModel):
    id: str
    source_type: str
    source_object_id: str
    title: str
    uri: str | None = None
    locator: SourceLocator = Field(default_factory=SourceLocator)
    excerpt: str
    summary: str
    content_hash: str
    acl_ref: str = "public"
    published_at: str | None = None
    retrieved_at: datetime = Field(default_factory=utc_now)
    metadata: dict[str, Any] = Field(default_factory=dict)


class ToolExecutionResult(BaseModel):
    content: str
    evidence: list[Evidence] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    is_error: bool = False


class Citation(BaseModel):
    id: str
    display_index: int
    claim: str
    evidence_ids: list[str]
    support_summary: str
    verification_status: Literal["verified", "partial", "conflict", "unsupported"]
    source_title: str
    source_type: str
    locator_label: str | None = None
    open_url: str | None = None
    source_ids: list[str] = Field(default_factory=list)
    start_index: int = Field(default=0, ge=0)
    end_index: int = Field(default=0, ge=0)


class UrlCitationAnnotation(BaseModel):
    """OpenAI Responses-compatible URL citation annotation."""

    type: Literal["url_citation"] = "url_citation"
    start_index: int = Field(ge=0)
    end_index: int = Field(ge=0)
    url: str
    title: str


class OutputText(BaseModel):
    """OpenAI Responses-compatible assistant text content part."""

    type: Literal["output_text"] = "output_text"
    text: str
    annotations: list[UrlCitationAnnotation] = Field(default_factory=list)


class CitationDetail(Citation):
    evidence: list[Evidence]


class CitationValidation(BaseModel):
    """Citation protocol validity, separate from evidence-quality warnings."""

    annotation_valid: bool
    evidence_status: Literal["not_applicable", "cited", "warning", "missing"]
    cited_source_ids: list[str] = Field(default_factory=list)
    invalid_source_ids: list[str] = Field(default_factory=list)
    cited_evidence_ids: list[str] = Field(default_factory=list)
    malformed_markers: list[str] = Field(default_factory=list)
    raw_source_mentions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


EventType = Literal[
    "run_queued",
    "run_started",
    "user_message",
    "routing_decision",
    "turn_started",
    "assistant_delta",
    "reasoning_delta",
    "llm_message",
    "tool_call",
    "tool_result",
    "tool_disabled",
    "skill_loaded",
    "citation_validation",
    "response.output_text.annotation.added",
    "answer_completed",
    "run_completed",
    "run_cancelled",
    "run_failed",
    "context_compressed",
]


class HarnessEvent(BaseModel):
    id: str = Field(default_factory=lambda: f"evt_{uuid4().hex}")
    seq: int | None = None
    thread_id: str
    session_id: str | None = None
    run_id: str
    type: EventType
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=utc_now)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=20_000)
    user_id: str = Field(default="anonymous", min_length=1, max_length=200)
    session_id: str | None = Field(default=None, min_length=1, max_length=200)
    workspace_id: str | None = Field(default=None, min_length=1, max_length=200)
    thread_id: str | None = None
    require_sources: bool = True
    retrieval_mode: Literal["auto", "always", "never"] = "auto"
    response_mode: Literal["concise", "research"] = "research"
    run_mode: Literal["standard", "research"] = "standard"
    thinking_mode: bool = False
    knowledge_base_ids: list[str] = Field(default_factory=list, max_length=50)
    run_id: str | None = Field(default=None, min_length=1, max_length=200)
    # Optional per-run overrides; omitted values use the AgentHarness defaults.
    history_turns: int | None = Field(default=None, ge=0, le=100)
    history_compression_enabled: bool | None = None
    history_compression_threshold: float | None = Field(default=None, gt=0, le=1)

    @model_validator(mode="after")
    def normalize_session_id(self) -> "ChatRequest":
        if self.session_id and self.thread_id and self.session_id != self.thread_id:
            raise ValueError("session_id and thread_id must refer to the same session")
        if self.session_id is None:
            self.session_id = self.thread_id
        return self


class ChatResponse(BaseModel):
    answer_id: str
    thread_id: str
    session_id: str
    user_id: str
    run_id: str
    content: list[OutputText]
    citations: list[Citation]
    validation: CitationValidation
    usage: dict[str, int] = Field(default_factory=dict)
    turns: int


RunStatus = Literal["queued", "running", "completed", "failed", "cancelled", "interrupted"]


class RunStartResponse(BaseModel):
    run_id: str
    session_id: str
    user_id: str
    turn_index: int = Field(ge=0)
    status: RunStatus = "queued"


class RunInfo(BaseModel):
    run_id: str
    session_id: str
    user_id: str
    turn_index: int = Field(ge=0)
    status: RunStatus
    answer_id: str | None = None
    error: dict[str, Any] | None = None
    created_at: datetime
    updated_at: datetime


class SessionSummary(BaseModel):
    session_id: str
    user_id: str
    title: str | None = None
    workspace_id: str | None = None
    created_at: datetime
    updated_at: datetime
    last_event_seq: int = 0
    running: bool = False
    active_run_id: str | None = None
    active_run_turn: int | None = Field(default=None, ge=0)


class WorkspaceSummary(BaseModel):
    workspace_id: str
    user_id: str
    path: str
    title: str
    session_ids: list[str] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime


class SkillInfo(BaseModel):
    name: str
    description: str
    license: str | None = None
    compatibility: str | None = None
    metadata: dict[str, str] = Field(default_factory=dict)
    # Agent Skills standard field: a space-separated string, preserved verbatim.
    allowed_tools: str | None = None
    # Runtime manifest fields used for progressive disclosure and script tools.
    scripts: list[str] = Field(default_factory=list)
    resources: list[str] = Field(default_factory=list)


class ToolInfo(BaseModel):
    name: str
    description: str
    input_schema: dict[str, Any]

# Knowledge-base ingestion models. These are intentionally backend-owned so the
# UI can render CRUD and long-running ingestion without knowing storage details.
KnowledgeBaseStatus = Literal["active", "archived"]
KnowledgeFileStatus = Literal["queued", "parsing", "chunking", "embedding", "completed", "failed", "cancelled"]


class KnowledgeBaseCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=2_000)

    @field_validator("name")
    @classmethod
    def name_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Knowledge base name must not be blank")
        return value


class KnowledgeBaseUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=2_000)
    status: KnowledgeBaseStatus | None = None

    @field_validator("name")
    @classmethod
    def optional_name_must_not_be_blank(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("Knowledge base name must not be blank")
        return value


class KnowledgeBaseSummary(BaseModel):
    id: str
    user_id: str
    name: str
    description: str
    status: KnowledgeBaseStatus
    file_count: int = 0
    created_at: datetime
    updated_at: datetime


class KnowledgeFileUpdate(BaseModel):
    original_filename: str | None = Field(default=None, min_length=1, max_length=255)

    @field_validator("original_filename")
    @classmethod
    def optional_filename_must_not_be_blank(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("Filename must not be blank")
        return value


class KnowledgeFileSummary(BaseModel):
    id: str
    knowledge_base_id: str
    user_id: str
    original_filename: str
    content_type: str
    size: int
    checksum: str
    status: KnowledgeFileStatus
    parse_progress: int = Field(ge=0, le=100)
    vector_progress: int = Field(ge=0, le=100)
    error: dict[str, Any] | None = None
    chunk_count: int = 0
    created_at: datetime
    updated_at: datetime


class KnowledgeFileContent(KnowledgeFileSummary):
    markdown: str = ""


class IngestionProgress(BaseModel):
    file_id: str
    status: KnowledgeFileStatus
    phase: str
    progress: int = Field(ge=0, le=100)
    parse_progress: int = Field(ge=0, le=100)
    vector_progress: int = Field(ge=0, le=100)
    processed_units: int = 0
    total_units: int = 0
    current_message: str = ""
    error: dict[str, Any] | None = None
    updated_at: datetime


class KnowledgeChunk(BaseModel):
    id: str
    file_id: str
    chunk_index: int
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    embedding: list[float] = Field(default_factory=list)
    embedding_model: str
