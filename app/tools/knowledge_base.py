from __future__ import annotations

import math
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from app.db import SQLiteStore
from app.harness.tools import BaseTool, ToolContext, ToolDefinition
from app.models import Evidence, SourceLocator, ToolExecutionResult


class KnowledgeBaseSearchInput(BaseModel):
    query: str = Field(min_length=1, max_length=10_000, description="Natural-language query to search selected knowledge bases")
    knowledge_base_ids: list[str] = Field(default_factory=list, max_length=50, description="Knowledge-base IDs explicitly selected by the user")
    top_k: int = Field(default=8, ge=1, le=20)


class KnowledgeBaseSearchTool(BaseTool[KnowledgeBaseSearchInput]):
    name = "knowledge_base_search"
    description = "Search the user's selected uploaded knowledge bases and return citation-ready document excerpts."

    def __init__(self, *, store: SQLiteStore, embedder: Any) -> None:
        self.store = store
        self.embedder = embedder

    definition = ToolDefinition(
        name=name,
        description=description,
        input_model=KnowledgeBaseSearchInput,
        kind="retrieval",
        best_for="Search explicitly selected uploaded knowledge bases and return document excerpts with citations.",
        max_attempts=1,
        cache_ttl_seconds=60,
    )

    async def invoke(
        self, request: BaseModel, context: ToolContext
    ) -> ToolExecutionResult:
        parsed = KnowledgeBaseSearchInput.model_validate(request)
        user_id = str(context.get("user_id") or "")
        if not user_id:
            return ToolExecutionResult(content="Knowledge-base search requires an authenticated user context.", is_error=True)
        if not parsed.knowledge_base_ids:
            return ToolExecutionResult(
                content="No knowledge base was selected. Ask the user to select one before searching uploaded documents.",
                metadata={"reason": "knowledge_base_selection_required"},
            )
        # The store applies the user_id ACL while selecting rows. IDs supplied by
        # the model can never widen access to another user's files.
        query_vector = (await self.embedder.embed([parsed.query]))[0]
        rows = self.store.search_knowledge_chunks(
            user_id=user_id,
            knowledge_base_ids=parsed.knowledge_base_ids,
            query_embedding=query_vector,
            top_k=parsed.top_k,
        )
        if not rows:
            return ToolExecutionResult(
                content="No completed knowledge-base chunks matched the query.",
                metadata={"knowledge_base_ids": parsed.knowledge_base_ids, "result_count": 0},
            )
        evidence: list[Evidence] = []
        lines: list[str] = []
        for rank, row in enumerate(rows, 1):
            metadata = row["metadata"]
            heading = metadata.get("heading") or None
            locator_label = f"chunk {row['chunk_index'] + 1}"
            if heading:
                locator_label += f", {heading}"
            evidence_id = f"ev_{uuid4().hex}"
            evidence.append(
                Evidence(
                    id=evidence_id,
                    source_type="knowledge_base",
                    source_object_id=row["file_id"],
                    title=row["original_filename"],
                    uri=f"/api/knowledge-bases/{row['knowledge_base_id']}/files/{row['file_id']}/content",
                    locator=SourceLocator(label=locator_label),
                    excerpt=row["content"],
                    summary=f"Uploaded document excerpt from {row['original_filename']} ({locator_label}).",
                    content_hash=row["checksum"],
                    acl_ref=f"user:{user_id}",
                    metadata={
                        "knowledge_base_id": row["knowledge_base_id"],
                        "file_id": row["file_id"],
                        "chunk_id": row["chunk_id"],
                        "chunk_index": row["chunk_index"],
                        "similarity": row["similarity"],
                        **metadata,
                    },
                )
            )
            lines.append(f"[{rank}] {row['original_filename']} ({locator_label})\n{row['content']}")
        return ToolExecutionResult(
            content="\n\n".join(lines),
            evidence=evidence,
            metadata={
                "knowledge_base_ids": parsed.knowledge_base_ids,
                "result_count": len(rows),
                "embedding_model": self.embedder.model,
            },
        )


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)
