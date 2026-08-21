from __future__ import annotations

from typing import Protocol

from fastapi import Request

from app.models import Evidence


class EvidenceAuthorizer(Protocol):
    async def can_read(self, request: Request, evidence: Evidence) -> bool: ...


class PublicEvidenceAuthorizer:
    """Safe default: only evidence explicitly marked public is renderable."""

    async def can_read(self, request: Request, evidence: Evidence) -> bool:
        del request
        return evidence.acl_ref == "public"

