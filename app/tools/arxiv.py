from __future__ import annotations

import asyncio
import re
import xml.etree.ElementTree as ET
from datetime import datetime

import httpx
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field

from app.harness.tools import BaseTool, ToolContext, ToolDefinition
from app.models import Evidence, SourceLocator, ToolExecutionResult
from app.tools.common import clean_text, compact_summary, content_hash, evidence_id


ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV = "{http://arxiv.org/schemas/atom}"


class ArxivSearchInput(BaseModel):
    query: str = Field(min_length=2, max_length=500, description="arXiv search query")
    max_results: int = Field(default=5, ge=1, le=10)
    sort_by: str = Field(
        default="relevance",
        pattern="^(relevance|lastUpdatedDate|submittedDate)$",
    )


class ArxivSearchTool(BaseTool[ArxivSearchInput]):
    name = "arxiv_search"
    description = (
        "Search the official arXiv metadata API for scientific preprints. "
        "Returns evidence IDs, titles, abstracts, authors, dates, and canonical URLs."
    )

    def __init__(self, contact_email: str, client: httpx.AsyncClient | None = None):
        self.contact_email = contact_email
        self._owns_client = client is None
        self.client = client or httpx.AsyncClient(timeout=30)
        self._rate_lock = asyncio.Lock()
        self._last_request_at = 0.0

    definition = ToolDefinition(
        name=name,
        description=description,
        input_model=ArxivSearchInput,
        kind="retrieval",
        best_for="Computer science, AI, math, physics, and other preprint-oriented research.",
        max_attempts=1,
        cache_ttl_seconds=900,
    )

    async def invoke(
        self, request: BaseModel, context: ToolContext
    ) -> ToolExecutionResult:
        params = ArxivSearchInput.model_validate(request)
        backend = "atom"
        async with self._rate_lock:
            loop = asyncio.get_running_loop()
            remaining = 3.0 - (loop.time() - self._last_request_at)
            if remaining > 0:
                await asyncio.sleep(remaining)
            try:
                response = await self.client.get(
                    "https://export.arxiv.org/api/query",
                    params={
                        "search_query": f"all:{params.query}",
                        "start": 0,
                        "max_results": params.max_results,
                        "sortBy": params.sort_by,
                        "sortOrder": "descending",
                    },
                    headers={
                        "User-Agent": f"research-agent-harness/0.1 ({self.contact_email})",
                        "Accept": "application/atom+xml",
                    },
                    timeout=8,
                )
                response.raise_for_status()
                evidence = self._parse(response.text)
            except httpx.HTTPError:
                backend = "html_fallback"
                order = (
                    "relevance"
                    if params.sort_by == "relevance"
                    else "-announced_date_first"
                )
                response = await self.client.get(
                    "https://arxiv.org/search/",
                    params={
                        "query": params.query,
                        "searchtype": "all",
                        "abstracts": "show",
                        "order": order,
                        "size": params.max_results,
                    },
                    headers={
                        "User-Agent": f"research-agent-harness/0.1 ({self.contact_email})",
                        "Accept": "text/html",
                    },
                    timeout=28,
                )
                response.raise_for_status()
                evidence = self._parse_search_html(response.text)[: params.max_results]
            finally:
                self._last_request_at = loop.time()
        if not evidence:
            return ToolExecutionResult(
                content=f"arXiv returned no results for query: {params.query}",
                metadata={"query": params.query, "result_count": 0, "backend": backend},
            )
        lines = [f"arXiv returned {len(evidence)} evidence items:"]
        for item in evidence:
            authors = ", ".join(item.metadata.get("authors", [])[:5])
            lines.extend(
                [
                    f"EVIDENCE_ID: {item.id}",
                    f"TITLE: {item.title}",
                    f"AUTHORS: {authors}",
                    f"PUBLISHED: {item.published_at or 'unknown'}",
                    f"ABSTRACT: {item.excerpt}",
                    f"URL: {item.uri}",
                    "---",
                ]
            )
        return ToolExecutionResult(
            content="\n".join(lines),
            evidence=evidence,
            metadata={"query": params.query, "result_count": len(evidence), "backend": backend},
        )

    @staticmethod
    def _parse(xml_text: str) -> list[Evidence]:
        root = ET.fromstring(xml_text)
        items: list[Evidence] = []
        for entry in root.findall(f"{ATOM}entry"):
            raw_id = clean_text(entry.findtext(f"{ATOM}id", default=""))
            object_id = raw_id.rsplit("/", 1)[-1]
            title = clean_text(entry.findtext(f"{ATOM}title", default="Untitled"))
            abstract = clean_text(entry.findtext(f"{ATOM}summary", default=""))
            published = clean_text(entry.findtext(f"{ATOM}published", default="")) or None
            updated = clean_text(entry.findtext(f"{ATOM}updated", default="")) or None
            authors = [
                clean_text(author.findtext(f"{ATOM}name", default=""))
                for author in entry.findall(f"{ATOM}author")
            ]
            categories = [
                category.attrib.get("term", "")
                for category in entry.findall(f"{ATOM}category")
            ]
            doi = clean_text(entry.findtext(f"{ARXIV}doi", default="")) or None
            uri = (raw_id or f"https://arxiv.org/abs/{object_id}").replace(
                "http://arxiv.org", "https://arxiv.org"
            )
            digest = content_hash("arxiv", object_id, abstract)
            items.append(
                Evidence(
                    id=evidence_id("arxiv", object_id, abstract),
                    source_type="arxiv",
                    source_object_id=object_id,
                    title=title,
                    uri=uri,
                    locator=SourceLocator(section="Abstract", label=f"arXiv:{object_id}"),
                    excerpt=abstract,
                    summary=compact_summary(abstract),
                    content_hash=digest,
                    acl_ref="public",
                    published_at=published,
                    metadata={
                        "authors": authors,
                        "categories": categories,
                        "updated": updated,
                        "doi": doi,
                    },
                )
            )
        return items

    @staticmethod
    def _parse_search_html(html_text: str) -> list[Evidence]:
        soup = BeautifulSoup(html_text, "html.parser")
        items: list[Evidence] = []
        for result in soup.select("li.arxiv-result"):
            id_link = result.select_one("p.list-title a[href*='/abs/']")
            if id_link is None:
                continue
            uri = str(id_link.get("href") or "")
            object_id = clean_text(id_link.get_text()).removeprefix("arXiv:")
            title_node = result.select_one("p.title")
            title = clean_text(title_node.get_text(" ") if title_node else "Untitled")
            abstract_node = result.select_one("span.abstract-full") or result.select_one(
                "span.abstract-short"
            )
            abstract = clean_text(abstract_node.get_text(" ") if abstract_node else "")
            abstract = re.sub(r"[△▽]\s*(Less|More)\s*$", "", abstract).strip()
            authors = [clean_text(node.get_text(" ")) for node in result.select("p.authors a")]
            submitted_node = result.select_one("p.is-size-7")
            submitted_text = clean_text(
                submitted_node.get_text(" ") if submitted_node else ""
            )
            published: str | None = None
            match = re.search(r"Submitted\s+(\d{1,2}\s+[A-Za-z]+,\s+\d{4})", submitted_text)
            if match:
                try:
                    published = datetime.strptime(match.group(1), "%d %B, %Y").date().isoformat()
                except ValueError:
                    published = None
            excerpt = abstract or title
            digest = content_hash("arxiv", object_id, excerpt)
            items.append(
                Evidence(
                    id=evidence_id("arxiv", object_id, excerpt),
                    source_type="arxiv",
                    source_object_id=object_id,
                    title=title,
                    uri=uri.replace("http://arxiv.org", "https://arxiv.org"),
                    locator=SourceLocator(section="Abstract", label=f"arXiv:{object_id}"),
                    excerpt=excerpt,
                    summary=compact_summary(excerpt),
                    content_hash=digest,
                    acl_ref="public",
                    published_at=published,
                    metadata={"authors": authors, "categories": [], "fallback": "html"},
                )
            )
        return items

    async def close(self) -> None:
        if self._owns_client:
            await self.client.aclose()
