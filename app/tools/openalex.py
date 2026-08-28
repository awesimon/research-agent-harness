from __future__ import annotations

import re
from typing import Any

import httpx
from pydantic import BaseModel, Field, model_validator

from app.harness.tools import BaseTool, ToolContext, ToolDefinition
from app.models import Evidence, SourceLocator, ToolExecutionResult
from app.tools.common import clean_text, compact_summary, content_hash, evidence_id


class OpenAlexSearchInput(BaseModel):
    query: str = Field(
        default="",
        max_length=500,
        description=(
            "Paper title, topic, or other scholarly subject terms only. Leave this empty for a "
            "request such as 'papers from Company X' unless the user explicitly supplied a topic."
        ),
    )
    institution: str | None = Field(
        default=None,
        min_length=2,
        max_length=300,
        description=(
            "Organization, university, institute, or company that must appear in an author's "
            "affiliation. Put organization-publication constraints here, never in query."
        ),
    )
    max_results: int = Field(default=5, ge=1, le=10)
    from_year: int | None = Field(default=None, ge=1800, le=2100)
    to_year: int | None = Field(default=None, ge=1800, le=2100)
    sort: str = Field(default="relevance", pattern="^(relevance|oldest|newest|cited)$")

    @model_validator(mode="after")
    def validate_years(self) -> "OpenAlexSearchInput":
        self.query = clean_text(self.query)
        self.institution = clean_text(self.institution or "") or None
        if not self.query and not self.institution:
            raise ValueError("query or institution must be provided")
        if self.from_year and self.to_year and self.from_year > self.to_year:
            raise ValueError("from_year must be less than or equal to to_year")
        return self


class OpenAlexSearchTool(BaseTool[OpenAlexSearchInput]):
    name = "openalex_search"
    description = (
        "Search the OpenAlex scholarly works index across disciplines. It is the preferred fast "
        "general literature source for titles, publication dates, authors, abstracts, DOI/landing "
        "pages, citation counts, and author affiliations. For papers by an organization or company, "
        "set institution to the organization name and leave query empty unless the user explicitly "
        "gave a topic; do not infer a topic from the organization's products. Use PubMed instead when "
        "biomedical indexing is specifically required, and arXiv when preprint metadata is specifically "
        "required."
    )

    def __init__(self, email: str, client: httpx.AsyncClient | None = None):
        self.email = email
        self._owns_client = client is None
        self.client = client or httpx.AsyncClient(timeout=20)
        self.base_url = "https://api.openalex.org/works"
        self.institutions_url = "https://api.openalex.org/institutions"

    definition = ToolDefinition(
        name=name,
        description=description,
        input_model=OpenAlexSearchInput,
        kind="retrieval",
        best_for=(
            "Fast cross-disciplinary scholarly search, exact paper lookup, publication-date "
            "sorting, DOI/landing pages, citation metadata, and papers constrained by an author's "
            "organization/company affiliation. Prefer this as the general source; use institution "
            "for organization publication requests."
        ),
        max_attempts=2,
        cache_ttl_seconds=900,
    )

    async def invoke(
        self, request: BaseModel, context: ToolContext
    ) -> ToolExecutionResult:
        parsed = OpenAlexSearchInput.model_validate(request)
        filters: list[str] = []
        if parsed.from_year:
            filters.append(f"from_publication_date:{parsed.from_year}-01-01")
        if parsed.to_year:
            filters.append(f"to_publication_date:{parsed.to_year}-12-31")
        resolved_institution = None
        affiliation_filter_type = None
        affiliation_terms: list[str] = []
        if parsed.institution:
            resolved_institution = await self._resolve_institution(parsed.institution)
            if resolved_institution:
                institution_id = str(resolved_institution.get("id") or "").rsplit("/", 1)[-1]
                filters.append(f"authorships.institutions.id:{institution_id}")
                affiliation_filter_type = "linked_institution"
                affiliation_terms = self._institution_names(resolved_institution)
            else:
                # Many companies are present only as raw author affiliations and do not have a
                # first-class OpenAlex Institution entity. The searchable raw field preserves them.
                raw_query = self._raw_affiliation_query(parsed.institution)
                filters.append(f"raw_affiliation_strings.search:{raw_query}")
                affiliation_filter_type = "raw_affiliation"
                affiliation_terms = [parsed.institution, raw_query]
        params: dict[str, str | int] = {
            # A corpus-wide date sort can surface ancient records that only weakly
            # match a generic token. First build a relevance-ranked candidate set.
            "per-page": parsed.max_results
            if parsed.institution and parsed.sort in {"oldest", "newest"}
            else (
                min(100, max(25, parsed.max_results * 5))
                if parsed.sort in {"oldest", "newest"}
                else parsed.max_results
            ),
            "mailto": self.email,
        }
        if parsed.query:
            params["search"] = parsed.query
        if filters:
            params["filter"] = ",".join(filters)
        if parsed.sort == "cited":
            params["sort"] = "cited_by_count:desc"
        elif parsed.institution and parsed.sort in {"oldest", "newest"}:
            # An affiliation constraint is selective enough for a corpus-wide API sort, which
            # guarantees newest/oldest across all matching works instead of a local candidate set.
            direction = "asc" if parsed.sort == "oldest" else "desc"
            params["sort"] = f"publication_date:{direction}"

        response = await self.client.get(self.base_url, params=params)
        response.raise_for_status()
        response_payload = response.json()
        total_count = (response_payload.get("meta") or {}).get("count")
        evidence = self._parse(
            response_payload.get("results") or [],
            affiliation_terms=affiliation_terms,
        )
        for item in evidence:
            item.metadata.update(
                {
                    "retrieval_query": parsed.query,
                    "retrieval_institution": parsed.institution,
                    "affiliation_filter_type": affiliation_filter_type,
                    "resolved_institution_id": (
                        str(resolved_institution.get("id")) if resolved_institution else None
                    ),
                    "resolved_institution_name": (
                        resolved_institution.get("display_name") if resolved_institution else None
                    ),
                    "retrieval_match_count": total_count,
                    "retrieval_from_year": parsed.from_year,
                    "retrieval_to_year": parsed.to_year,
                    "retrieval_sort": parsed.sort,
                    "retrieval_context": (
                        "Results are matches within OpenAlex coverage and the requested filters, "
                        "not proof of absolute historical completeness."
                    ),
                }
            )
        if parsed.sort in {"oldest", "newest"}:
            evidence.sort(
                key=lambda item: item.published_at or "9999-99-99",
                reverse=parsed.sort == "newest",
            )
            evidence = evidence[: parsed.max_results]
        if not evidence:
            target = parsed.query or "all topics"
            if parsed.institution:
                target = f"institution={parsed.institution!r}, topic={target!r}"
            return ToolExecutionResult(
                content=f"OpenAlex returned no results for {target}",
                metadata={
                    "query": parsed.query,
                    "institution": parsed.institution,
                    "affiliation_filter_type": affiliation_filter_type,
                    "result_count": 0,
                },
            )
        lines = [f"OpenAlex returned {len(evidence)} evidence items:"]
        if parsed.institution:
            lines.extend(
                [
                    f"AFFILIATION_QUERY: {parsed.institution}",
                    f"AFFILIATION_FILTER: {affiliation_filter_type}",
                    f"OPENALEX_MATCH_COUNT: {total_count if total_count is not None else 'unknown'}",
                    (
                        "INTERPRETATION: Results are works whose authorship affiliation matched the "
                        "requested organization; this is not a publisher-name keyword search."
                    ),
                    "---",
                ]
            )
        for item in evidence:
            authors = ", ".join(item.metadata.get("authors", [])[:5])
            institutions = "; ".join(item.metadata.get("institutions", [])[:8])
            matched_affiliations = "; ".join(
                item.metadata.get("matched_affiliations", [])[:8]
            )
            author_affiliations = self._format_author_affiliations(
                item.metadata.get("authorships", [])
            )
            lines.extend(
                [
                    f"EVIDENCE_ID: {item.id}",
                    f"TITLE: {item.title}",
                    f"AUTHORS: {authors}",
                    f"INSTITUTIONS: {institutions or 'not supplied'}",
                    f"MATCHED_AFFILIATIONS: {matched_affiliations or 'not supplied'}",
                    f"AUTHOR_AFFILIATIONS: {author_affiliations or 'not supplied'}",
                    f"PUBLISHED: {item.published_at or 'unknown'}",
                    f"ABSTRACT: {item.excerpt}",
                    f"CITED_BY_COUNT: {item.metadata.get('cited_by_count', 0)}",
                    f"URL: {item.uri}",
                    "---",
                ]
            )
        return ToolExecutionResult(
            content="\n".join(lines),
            evidence=evidence,
            metadata={
                "query": parsed.query,
                "institution": parsed.institution,
                "affiliation_filter_type": affiliation_filter_type,
                "resolved_institution": (
                    resolved_institution.get("display_name") if resolved_institution else None
                ),
                "openalex_match_count": total_count,
                "result_count": len(evidence),
            },
        )

    @classmethod
    def _parse(
        cls,
        records: list[dict[str, Any]],
        *,
        affiliation_terms: list[str] | None = None,
    ) -> list[Evidence]:
        items: list[Evidence] = []
        affiliation_terms = affiliation_terms or []
        for record in records:
            openalex_id = str(record.get("id") or "").rsplit("/", 1)[-1]
            if not openalex_id:
                continue
            title = clean_text(record.get("display_name") or "Untitled")
            abstract = cls._abstract(record.get("abstract_inverted_index"))
            excerpt = abstract or title
            location = record.get("primary_location") or {}
            ids = record.get("ids") or {}
            uri = location.get("landing_page_url") or ids.get("doi") or record.get("id")
            authors: list[str] = []
            institution_names: list[str] = []
            institution_ids: list[str] = []
            raw_affiliations: list[str] = []
            authorship_metadata: list[dict[str, Any]] = []
            for authorship in record.get("authorships") or []:
                author = clean_text(
                    (authorship.get("author") or {}).get("display_name") or ""
                )
                if author:
                    authors.append(author)
                linked_institutions: list[dict[str, Any]] = []
                for institution in authorship.get("institutions") or []:
                    name = clean_text(institution.get("display_name") or "")
                    institution_id = str(institution.get("id") or "")
                    if name:
                        institution_names.append(name)
                    if institution_id:
                        institution_ids.append(institution_id)
                    linked_institutions.append(
                        {
                            "name": name or None,
                            "id": institution_id or None,
                            "ror": institution.get("ror"),
                            "country_code": institution.get("country_code"),
                            "type": institution.get("type"),
                        }
                    )
                author_raw = [
                    clean_text(value)
                    for value in authorship.get("raw_affiliation_strings") or []
                    if clean_text(value)
                ]
                author_raw.extend(
                    clean_text((affiliation or {}).get("raw_affiliation_string") or "")
                    for affiliation in authorship.get("affiliations") or []
                )
                author_raw = cls._unique(value for value in author_raw if value)
                raw_affiliations.extend(author_raw)
                authorship_metadata.append(
                    {
                        "author": author or None,
                        "institutions": linked_institutions,
                        "raw_affiliations": author_raw,
                    }
                )
            authors = cls._unique(authors)
            institution_names = cls._unique(institution_names)
            institution_ids = cls._unique(institution_ids)
            raw_affiliations = cls._unique(raw_affiliations)
            affiliation_candidates = raw_affiliations + institution_names
            matched_affiliations = cls._unique(
                candidate
                for candidate in affiliation_candidates
                if any(cls._affiliation_matches(candidate, term) for term in affiliation_terms)
            )
            digest = content_hash("openalex", openalex_id, excerpt)
            items.append(
                Evidence(
                    id=evidence_id("openalex", openalex_id, excerpt),
                    source_type="openalex",
                    source_object_id=openalex_id,
                    title=title,
                    uri=uri,
                    locator=SourceLocator(section="Abstract", label=f"OpenAlex {openalex_id}"),
                    excerpt=excerpt,
                    summary=compact_summary(excerpt),
                    content_hash=digest,
                    acl_ref="public",
                    published_at=record.get("publication_date"),
                    metadata={
                        "authors": authors,
                        "authorships": authorship_metadata,
                        "institutions": institution_names,
                        "institution_ids": institution_ids,
                        "raw_affiliations": raw_affiliations,
                        "matched_affiliations": matched_affiliations,
                        "doi": ids.get("doi"),
                        "openalex_url": record.get("id"),
                        "cited_by_count": record.get("cited_by_count", 0),
                        "work_type": record.get("type"),
                    },
                )
            )
        return items

    async def _resolve_institution(self, query: str) -> dict[str, Any] | None:
        """Resolve exact OpenAlex institution entities; company affiliations fall back to raw text."""
        try:
            response = await self.client.get(
                self.institutions_url,
                params={"search": query, "per-page": 5, "mailto": self.email},
            )
            response.raise_for_status()
        except httpx.HTTPError:
            return None
        query_key = self._normalized_name(query)
        for candidate in response.json().get("results") or []:
            if query_key in {
                self._normalized_name(name)
                for name in self._institution_names(candidate)
            }:
                return candidate
        return None

    @staticmethod
    def _institution_names(institution: dict[str, Any]) -> list[str]:
        names = [institution.get("display_name")]
        names.extend(institution.get("display_name_alternatives") or [])
        names.extend(institution.get("acronyms") or [])
        return OpenAlexSearchTool._unique(clean_text(name or "") for name in names if name)

    @staticmethod
    def _normalized_name(value: str) -> str:
        return "".join(character for character in value.casefold() if character.isalnum())

    @staticmethod
    def _raw_affiliation_query(value: str) -> str:
        """Prefer the Latin scholarly name when the model supplies a bilingual label."""
        parenthetical = re.findall(r"[（(]([^()（）]+)[)）]", value)
        outside = re.sub(r"[（(][^()（）]+[)）]", " ", value)
        candidates = [clean_text(outside), *(clean_text(item) for item in parenthetical)]
        latin_candidates = [item for item in candidates if re.search(r"[A-Za-z]{3}", item)]
        selected = max(latin_candidates or candidates, key=len, default=value)
        return clean_text(re.sub(r"[,;]+", " ", selected))

    @classmethod
    def _affiliation_matches(cls, candidate: str, term: str) -> bool:
        candidate_key = cls._normalized_name(candidate)
        term_key = cls._normalized_name(term)
        return bool(term_key and (term_key in candidate_key or candidate_key in term_key))

    @staticmethod
    def _unique(values: Any) -> list[str]:
        return list(dict.fromkeys(value for value in values if value))

    @staticmethod
    def _format_author_affiliations(authorships: list[dict[str, Any]]) -> str:
        formatted: list[str] = []
        for authorship in authorships[:8]:
            affiliations = authorship.get("raw_affiliations") or [
                item.get("name")
                for item in authorship.get("institutions") or []
                if item.get("name")
            ]
            if affiliations:
                formatted.append(
                    f"{authorship.get('author') or 'unknown author'} — {' | '.join(affiliations[:3])}"
                )
        return "; ".join(formatted)

    @staticmethod
    def _abstract(index: dict[str, list[int]] | None) -> str:
        if not index:
            return ""
        positions = [
            (position, word)
            for word, offsets in index.items()
            for position in offsets
        ]
        return clean_text(" ".join(word for _, word in sorted(positions)))

    async def close(self) -> None:
        if self._owns_client:
            await self.client.aclose()
