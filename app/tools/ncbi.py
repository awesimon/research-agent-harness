from __future__ import annotations

import xml.etree.ElementTree as ET
from datetime import UTC, datetime

import httpx
from pydantic import BaseModel, Field

from app.harness.tools import BaseTool, ToolContext, ToolDefinition
from app.models import Evidence, SourceLocator, ToolExecutionResult
from app.tools.common import clean_text, compact_summary, content_hash, evidence_id


class PubMedSearchInput(BaseModel):
    query: str = Field(
        min_length=2,
        max_length=500,
        description="PubMed/Entrez query; NCBI field syntax is allowed",
    )
    max_results: int = Field(default=5, ge=1, le=10)
    sort: str = Field(
        default="relevance",
        pattern="^(relevance|oldest|newest)$",
        description=(
            "Result order. 'oldest' uses bounded publication-date windows so early indexed "
            "papers are returned without sacrificing query relevance."
        ),
    )


def _element_text(element: ET.Element | None) -> str:
    if element is None:
        return ""
    return clean_text("".join(element.itertext()))


class PubMedSearchTool(BaseTool[PubMedSearchInput]):
    name = "ncbi_pubmed_search"
    description = (
        "Search PubMed through NCBI's official E-utilities API and fetch article metadata "
        "and abstracts. Use only for biomedical, clinical, or life-science evidence; do not "
        "use it for general AI, computer-science, or NLP literature unless the question has "
        "an explicit biomedical application. Returns citation-ready evidence IDs and PubMed URLs."
    )

    def __init__(
        self,
        *,
        email: str,
        api_key: str | None = None,
        client: httpx.AsyncClient | None = None,
    ):
        self.email = email
        self.api_key = api_key
        self._owns_client = client is None
        self.client = client or httpx.AsyncClient(timeout=30)
        self.base_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

    def _common_params(self) -> dict[str, str]:
        params = {"tool": "agentic_rag_harness", "email": self.email}
        if self.api_key:
            params["api_key"] = self.api_key
        return params

    definition = ToolDefinition(
        name=name,
        description=description,
        input_model=PubMedSearchInput,
        kind="retrieval",
        best_for=(
            "Biomedical, clinical, life-science, and PubMed-indexed literature. Use "
            "sort='oldest' for earliest-paper questions; one successful call is normally enough. "
            "Do not use it for company/institution publication lookup when a structured affiliation "
            "search is required."
        ),
        max_attempts=2,
        cache_ttl_seconds=900,
    )

    async def invoke(
        self, request: BaseModel, context: ToolContext
    ) -> ToolExecutionResult:
        params = PubMedSearchInput.model_validate(request)
        search_metadata: dict[str, str | int] = {}
        if params.sort == "oldest":
            ids, search_metadata = await self._oldest_ids(
                params.query, params.max_results
            )
        else:
            ids, _ = await self._search(
                term=params.query,
                retmax=params.max_results,
                sort="pub date" if params.sort == "newest" else "relevance",
            )
        if not ids:
            return ToolExecutionResult(
                content=f"PubMed returned no results for query: {params.query}",
                metadata={"query": params.query, "result_count": 0},
            )

        fetch_response = await self.client.get(
            f"{self.base_url}/efetch.fcgi",
            params={
                **self._common_params(),
                "db": "pubmed",
                "id": ",".join(ids),
                "retmode": "xml",
            },
        )
        fetch_response.raise_for_status()
        evidence = self._parse(fetch_response.text)
        if params.sort == "oldest":
            evidence.sort(key=self._publication_key)
            evidence = evidence[: params.max_results]
            for item in evidence:
                item.metadata.update(
                    {
                        "retrieval_query": params.query,
                        "retrieval_window": search_metadata.get("search_window"),
                        "retrieval_context": (
                            "Earliest matches within a bounded PubMed index query; this does "
                            "not prove they are the absolute first publications in all literature."
                        ),
                    }
                )
        lines = [f"PubMed returned {len(evidence)} evidence items:"]
        if params.sort == "oldest":
            lines.append(
                "COVERAGE_NOTE: These are the earliest matches in the bounded PubMed index "
                "query, not proof of the absolute first publications in the full literature."
            )
        for item in evidence:
            authors = ", ".join(item.metadata.get("authors", [])[:5])
            lines.extend(
                [
                    f"EVIDENCE_ID: {item.id}",
                    f"TITLE: {item.title}",
                    f"AUTHORS: {authors}",
                    f"PUBLISHED: {item.published_at or 'unknown'}",
                    f"ABSTRACT: {item.excerpt or '[No abstract available]'}",
                    f"URL: {item.uri}",
                    "---",
                ]
            )
        return ToolExecutionResult(
            content="\n".join(lines),
            evidence=evidence,
            metadata={
                "query": params.query,
                "sort": params.sort,
                "result_count": len(evidence),
                **search_metadata,
            },
        )

    async def _search(
        self,
        *,
        term: str,
        retmax: int,
        sort: str = "relevance",
        retstart: int = 0,
    ) -> tuple[list[str], int]:
        search_response = await self.client.get(
            f"{self.base_url}/esearch.fcgi",
            params={
                **self._common_params(),
                "db": "pubmed",
                "term": term,
                "retmode": "json",
                "retmax": retmax,
                "retstart": retstart,
                "sort": sort,
            },
        )
        search_response.raise_for_status()
        result = search_response.json().get("esearchresult", {})
        return result.get("idlist", []), int(result.get("count") or 0)

    async def _oldest_ids(
        self, query: str, max_results: int
    ) -> tuple[list[str], dict[str, str | int]]:
        """Return the earliest PubMed-indexed matches without an unbounded corpus scan."""
        current_year = datetime.now(UTC).year
        count = 0
        term = query
        end_year = current_year
        for end_year in [1950, 1975, 2000, current_year]:
            term = f"({query}) AND 1800:{end_year}[dp]"
            _, count = await self._search(term=term, retmax=0)
            if count >= max_results or end_year == current_year:
                break

        # PubMed's date order is descending. Fetch its small tail and sort the
        # parsed records locally, avoiding a large or speculative scan.
        batch_size = min(count, max(20, max_results * 3))
        retstart = max(0, count - batch_size)
        if batch_size:
            retstart = min(retstart, max(0, 9_999 - batch_size))
        ids, _ = await self._search(
            term=term,
            retmax=batch_size,
            retstart=retstart,
            sort="pub date",
        )
        return ids, {
            "search_window": f"1800-{end_year}",
            "candidate_count": count,
        }

    @staticmethod
    def _publication_key(item: Evidence) -> tuple[int, str]:
        value = item.published_at or ""
        year_match = next(
            (
                part[:4]
                for part in value.replace("-", " ").split()
                if len(part) >= 4 and part[:4].isdigit()
            ),
            "",
        )
        return (int(year_match) if year_match else 9_999, value)

    @staticmethod
    def _parse(xml_text: str) -> list[Evidence]:
        root = ET.fromstring(xml_text)
        items: list[Evidence] = []
        for record in root.findall(".//PubmedArticle"):
            citation = record.find("MedlineCitation")
            article = citation.find("Article") if citation is not None else None
            if citation is None or article is None:
                continue
            pmid = _element_text(citation.find("PMID"))
            title = _element_text(article.find("ArticleTitle")) or "Untitled"
            abstract_parts: list[str] = []
            for abstract in article.findall("./Abstract/AbstractText"):
                label = abstract.attrib.get("Label")
                text = _element_text(abstract)
                if text:
                    abstract_parts.append(f"{label}: {text}" if label else text)
            abstract_text = clean_text(" ".join(abstract_parts))
            authors: list[str] = []
            for author in article.findall("./AuthorList/Author"):
                collective = _element_text(author.find("CollectiveName"))
                if collective:
                    authors.append(collective)
                    continue
                given = _element_text(author.find("ForeName"))
                family = _element_text(author.find("LastName"))
                name = clean_text(f"{given} {family}")
                if name:
                    authors.append(name)
            journal = _element_text(article.find("./Journal/Title"))
            pub_date = article.find("./Journal/JournalIssue/PubDate")
            year = _element_text(pub_date.find("Year")) if pub_date is not None else ""
            if not year and pub_date is not None:
                year = _element_text(pub_date.find("MedlineDate"))
            doi: str | None = None
            for article_id in record.findall("./PubmedData/ArticleIdList/ArticleId"):
                if article_id.attrib.get("IdType") == "doi":
                    doi = _element_text(article_id)
                    break
            excerpt = abstract_text or title
            digest = content_hash("pubmed", pmid, excerpt)
            items.append(
                Evidence(
                    id=evidence_id("pubmed", pmid, excerpt),
                    source_type="pubmed",
                    source_object_id=pmid,
                    title=title,
                    uri=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                    locator=SourceLocator(section="Abstract", label=f"PMID {pmid}"),
                    excerpt=excerpt,
                    summary=compact_summary(excerpt),
                    content_hash=digest,
                    acl_ref="public",
                    published_at=year or None,
                    metadata={"authors": authors, "journal": journal, "doi": doi},
                )
            )
        return items

    async def close(self) -> None:
        if self._owns_client:
            await self.client.aclose()
