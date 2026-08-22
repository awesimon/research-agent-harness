from __future__ import annotations

import json
import re
from dataclasses import dataclass

from app.models import (
    Citation,
    CitationValidation,
    Evidence,
    OutputText,
    ToolExecutionResult,
    UrlCitationAnnotation,
)


# OpenAI's recommended citation-marker grammar for custom retrieval tools.
CITATION_START = "\ue200"
CITATION_DELIMITER = "\ue202"
CITATION_STOP = "\ue201"
SOURCE_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
LINE_LOCATOR_RE = re.compile(r"^L\d+(?:-L\d+)?$")
CITATION_PATTERN = re.compile(
    rf"{re.escape(CITATION_START)}"
    rf"(?P<family>cite)"
    rf"{re.escape(CITATION_DELIMITER)}"
    rf"(?P<body>.*?)"
    rf"{re.escape(CITATION_STOP)}",
    re.DOTALL,
)
RAW_SOURCE_ID_RE = re.compile(r"(?<!\w)turn\d+(?:block|file|url)\d+(?!\w)")
NONCANONICAL_CITATION_PATTERNS = (
    re.compile(r"\[cite\](?P<body>.*?)\[/cite\]", re.IGNORECASE | re.DOTALL),
    re.compile(r"\[\]\(\s*cite\s+(?P<body>[^)]*?)\)", re.IGNORECASE | re.DOTALL),
)


@dataclass(frozen=True, slots=True)
class CitationSource:
    source_id: str
    evidence: Evidence


@dataclass(frozen=True, slots=True)
class ParsedCitation:
    raw: str
    source_ids: list[str]
    locator: str | None
    start: int
    end: int


@dataclass(slots=True)
class CompiledCitations:
    output_text: OutputText
    citations: list[Citation]
    validation: CitationValidation


def citation_marker(*source_ids: str, locator: str | None = None) -> str:
    fields = ["cite", *source_ids]
    if locator is not None:
        fields.append(locator)
    return CITATION_START + CITATION_DELIMITER.join(fields) + CITATION_STOP


def citation_instructions() -> str:
    """Prompt fragment matching OpenAI's official custom-retrieval guidance."""
    example = citation_marker("turn0block0")
    multiple_example = citation_marker("turn0block0", "turn0block1")
    return f"""## Citations

Retrieval tool results contain citable blocks. Each block is identified by the source
reference ID in its `Citation Marker` (for example, `turn0block0`).

Citations are references to those retrieved blocks. A citation to one source must be
written exactly as `{CITATION_START}cite{CITATION_DELIMITER}turn\\d+block\\d+{CITATION_STOP}`
(for example, `{example}`). A citation to multiple sources must use one marker with
source IDs separated by `{CITATION_DELIMITER}` (for example, `{multiple_example}`).

- Place citations at the end of the supported sentence, after punctuation.
- Cite only retrieved blocks that directly support the claim.
- Never invent source IDs or locators that were not returned by a tool.
- Never write a source reference ID verbatim outside a citation marker.
- Never use `[cite]...[/cite]`, `[](cite ...)`, Markdown links, footnotes, or any
  other citation syntax. Only the private marker syntax above is valid.
- Do not put citations inside Markdown bold, italics, links, or code fences.
- A citation outside a code fence must not share a line with the closing fence.
"""


def normalize_model_citations(text: str) -> tuple[str, bool]:
    """Normalize known provider deviations into the official private grammar."""
    normalized = text
    changed = False

    def replace(match: re.Match[str]) -> str:
        nonlocal changed
        changed = True
        source_ids = list(dict.fromkeys(RAW_SOURCE_ID_RE.findall(match.group("body"))))
        return citation_marker(*source_ids) if source_ids else ""

    for pattern in NONCANONICAL_CITATION_PATTERNS:
        normalized = pattern.sub(replace, normalized)
    marker_before_punctuation = re.compile(
        rf"(?P<marker>{re.escape(CITATION_START)}cite"
        rf"{re.escape(CITATION_DELIMITER)}.*?{re.escape(CITATION_STOP)})"
        r"(?P<punctuation>[。！？.!?])",
        re.DOTALL,
    )
    normalized, moved = marker_before_punctuation.subn(
        r"\g<punctuation>\g<marker>", normalized
    )
    changed = changed or moved > 0
    return normalized, changed


class CitationStreamFilter:
    """Hide canonical and known noncanonical citation syntax across stream chunks."""

    _starts = (
        (CITATION_START, CITATION_STOP),
        ("[cite]", "[/cite]"),
        ("[](cite", ")"),
    )

    def __init__(self) -> None:
        self._pending = ""
        self._stop: str | None = None

    def feed(self, text: str) -> str:
        self._pending += text
        visible: list[str] = []
        while self._pending:
            if self._stop is not None:
                stop_at = self._pending.find(self._stop)
                if stop_at >= 0:
                    self._pending = self._pending[stop_at + len(self._stop) :]
                    self._stop = None
                    continue
                keep = min(len(self._pending), len(self._stop) - 1)
                self._pending = self._pending[-keep:] if keep else ""
                break

            found = [
                (self._pending.find(start), start, stop)
                for start, stop in self._starts
                if self._pending.find(start) >= 0
            ]
            if found:
                start_at, start, stop = min(found, key=lambda item: item[0])
                visible.append(self._pending[:start_at])
                self._pending = self._pending[start_at + len(start) :]
                self._stop = stop
                continue

            keep = max(
                (
                    length
                    for start, _ in self._starts
                    for length in range(1, min(len(start), len(self._pending)) + 1)
                    if self._pending.endswith(start[:length])
                ),
                default=0,
            )
            emit_end = len(self._pending) - keep
            visible.append(self._pending[:emit_end])
            self._pending = self._pending[emit_end:]
            break
        return "".join(visible)

    def finish(self) -> str:
        if self._stop is not None:
            self._pending = ""
            self._stop = None
            return ""
        visible = self._pending
        self._pending = ""
        return visible


def citable_tool_result(
    result: ToolExecutionResult,
    *,
    tool_invocation_index: int,
) -> tuple[str, dict[str, CitationSource]]:
    """Represent retrieval evidence as OpenAI-recommended block-level sources."""
    if not result.evidence:
        return result.content, {}

    sources: dict[str, CitationSource] = {}
    blocks: list[str] = []
    for block_index, evidence in enumerate(result.evidence):
        source_id = f"turn{tool_invocation_index}block{block_index}"
        sources[source_id] = CitationSource(source_id=source_id, evidence=evidence)
        metadata = [
            f"Citation Marker: {citation_marker(source_id)}",
            f"Title: {evidence.title}",
        ]
        if evidence.uri:
            metadata.append(f"URL: {evidence.uri}")
        if evidence.published_at:
            metadata.append(f"Published: {evidence.published_at}")
        if evidence.locator.label:
            metadata.append(f"Locator: {evidence.locator.label}")
        metadata.extend(("", f"[Block{block_index + 1}]", evidence.excerpt.strip()))
        blocks.append("\n".join(metadata))
    return "\n\n".join(blocks), sources


def extract_citations(text: str) -> list[ParsedCitation]:
    """Parse OpenAI citation markers while preserving their raw offsets."""
    citations: list[ParsedCitation] = []
    for match in CITATION_PATTERN.finditer(text):
        parts = [
            part.strip()
            for part in match.group("body").split(CITATION_DELIMITER)
            if part.strip()
        ]
        if not parts:
            continue
        locator = parts.pop() if LINE_LOCATOR_RE.fullmatch(parts[-1]) else None
        source_ids = [part for part in parts if SOURCE_ID_RE.fullmatch(part)]
        if not source_ids:
            continue
        citations.append(
            ParsedCitation(
                raw=match.group(0),
                source_ids=list(dict.fromkeys(source_ids)),
                locator=locator,
                start=match.start(),
                end=match.end(),
            )
        )
    return citations


class CitationCompiler:
    """Validate official model markers and emit OpenAI-style output annotations."""

    def compile(
        self,
        answer: str,
        sources: dict[str, CitationSource],
    ) -> CompiledCitations:
        answer, normalized_noncanonical = normalize_model_citations(answer)
        parsed = extract_citations(answer)
        citations: list[Citation] = []
        annotations: list[UrlCitationAnnotation] = []
        cited_source_ids: list[str] = []
        cited_evidence_ids: list[str] = []
        invalid_source_ids: list[str] = []
        output_parts: list[str] = []
        cursor = 0

        for marker in parsed:
            output_parts.append(answer[cursor : marker.start])
            valid_ids = [source_id for source_id in marker.source_ids if source_id in sources]
            invalid_source_ids.extend(
                source_id for source_id in marker.source_ids if source_id not in sources
            )
            if valid_ids:
                current_text = "".join(output_parts)
                claim, start_index, end_index = self._preceding_claim(current_text)
                items = [sources[source_id].evidence for source_id in valid_ids]
                index = len(citations) + 1
                citations.append(
                    self._citation(
                        citation_id=f"cit_{index:03d}",
                        display_index=index,
                        claim=claim,
                        items=items,
                        source_ids=valid_ids,
                        start_index=start_index,
                        end_index=end_index,
                    )
                )
                for item in items:
                    if item.uri:
                        annotations.append(
                            UrlCitationAnnotation(
                                start_index=start_index,
                                end_index=end_index,
                                url=item.uri,
                                title=item.title,
                            )
                        )
                cited_source_ids.extend(valid_ids)
                cited_evidence_ids.extend(item.id for item in items)
            cursor = marker.end

        output_parts.append(answer[cursor:])
        rendered = "".join(output_parts)

        # Malformed private markers cannot become trusted annotations.
        rendered = re.sub(
            rf"{re.escape(CITATION_START)}.*?{re.escape(CITATION_STOP)}",
            "",
            rendered,
            flags=re.DOTALL,
        )
        raw_source_mentions = RAW_SOURCE_ID_RE.findall(rendered)
        rendered = RAW_SOURCE_ID_RE.sub("", rendered)
        rendered, annotations, citations = self._trim_output(
            rendered, annotations, citations
        )

        uncited_claims = self._find_uncited_factual_claims(answer)
        warnings: list[str] = []
        if sources and not citations:
            warnings.append("Evidence was retrieved but the answer contains no valid citations.")
        if uncited_claims:
            warnings.append("Some number-bearing factual claims have no nearby citation.")
        if invalid_source_ids:
            warnings.append("The answer referenced source IDs that do not exist in this run.")
        if raw_source_mentions:
            warnings.append("The answer exposed source IDs outside citation markers.")
        if normalized_noncanonical:
            warnings.append(
                "The model emitted noncanonical citation syntax; it was normalized "
                "before producing output annotations."
            )
        unsupported = [
            citation.id
            for citation in citations
            if citation.verification_status == "unsupported"
        ]
        if unsupported:
            warnings.append(
                "Some cited claims contain values that conflict with their cited evidence."
            )
        validation = CitationValidation(
            valid=(
                not invalid_source_ids
                and not raw_source_mentions
                and not unsupported
                and (bool(citations) or not sources)
                and (not sources or not uncited_claims)
            ),
            cited_source_ids=list(dict.fromkeys(cited_source_ids)),
            invalid_source_ids=list(dict.fromkeys(invalid_source_ids)),
            cited_evidence_ids=list(dict.fromkeys(cited_evidence_ids)),
            uncited_factual_claims=uncited_claims,
            warnings=warnings,
        )
        return CompiledCitations(
            output_text=OutputText(text=rendered, annotations=annotations),
            citations=citations,
            validation=validation,
        )

    @staticmethod
    def _trim_output(
        text: str,
        annotations: list[UrlCitationAnnotation],
        citations: list[Citation],
    ) -> tuple[str, list[UrlCitationAnnotation], list[Citation]]:
        leading = len(text) - len(text.lstrip())
        trimmed = text.strip()
        limit = len(trimmed)
        for annotation in annotations:
            annotation.start_index = max(0, min(limit, annotation.start_index - leading))
            annotation.end_index = max(
                annotation.start_index,
                min(limit, annotation.end_index - leading),
            )
        for citation in citations:
            citation.start_index = max(0, min(limit, citation.start_index - leading))
            citation.end_index = max(
                citation.start_index,
                min(limit, citation.end_index - leading),
            )
        return trimmed, annotations, citations

    @staticmethod
    def _preceding_claim(prefix: str) -> tuple[str, int, int]:
        end = len(prefix.rstrip())
        if end == 0:
            return "", 0, 0
        boundary = max(
            prefix.rfind("\n", 0, end),
            prefix.rfind("。", 0, max(0, end - 1)),
            prefix.rfind("！", 0, max(0, end - 1)),
            prefix.rfind("？", 0, max(0, end - 1)),
            prefix.rfind(". ", 0, max(0, end - 1)),
            prefix.rfind("! ", 0, max(0, end - 1)),
            prefix.rfind("? ", 0, max(0, end - 1)),
        )
        start = boundary + 1
        while start < end and prefix[start].isspace():
            start += 1
        markdown_prefix = re.match(r"[#>*\-\d.\s]+", prefix[start:end])
        if markdown_prefix:
            start += markdown_prefix.end()
        claim = re.sub(r"\s+", " ", prefix[start:end]).strip()[-500:]
        return claim, start, end

    def _citation(
        self,
        *,
        citation_id: str,
        display_index: int,
        claim: str,
        items: list[Evidence],
        source_ids: list[str],
        start_index: int,
        end_index: int,
    ) -> Citation:
        primary = items[0]
        status = self._support_status(claim, items)
        if len(items) == 1:
            summary = primary.summary
            source_title = primary.title
            source_type = primary.source_type
            locator_label = primary.locator.label
        else:
            summary = " ".join(item.summary for item in items[:2])
            source_title = f"{len(items)} sources"
            source_type = "multiple"
            locator_label = None
        return Citation(
            id=citation_id,
            display_index=display_index,
            claim=claim,
            evidence_ids=[item.id for item in items],
            support_summary=summary[:700],
            verification_status=status,
            source_title=source_title,
            source_type=source_type,
            locator_label=locator_label,
            open_url=primary.uri,
            source_ids=source_ids,
            start_index=start_index,
            end_index=end_index,
        )

    @staticmethod
    def _support_status(claim: str, items: list[Evidence]) -> str:
        evidence_text = " ".join(
            (
                f"{item.title} {item.excerpt} {item.published_at or ''} "
                f"{item.uri or ''} "
                f"{json.dumps(item.metadata, ensure_ascii=False, default=str)}"
            )
            for item in items
        ).lower()
        claim_text = claim.lower()
        claim_numbers = CitationCompiler._numeric_values(claim_text)
        evidence_numbers = CitationCompiler._numeric_values(evidence_text)
        if claim_numbers and not claim_numbers.issubset(evidence_numbers):
            return "unsupported"
        terms = {
            token
            for token in re.findall(r"[a-z][a-z0-9_-]{2,}", claim_text)
            if token not in {"the", "and", "with", "from", "that", "this", "were", "was"}
        }
        overlap = sum(1 for term in terms if term in evidence_text)
        if claim_numbers or overlap >= min(2, max(1, len(terms))):
            return "verified"
        return "partial"

    @staticmethod
    def _numeric_values(text: str) -> set[float]:
        normalized = re.sub(r"(?<=\d)\s+(?=\d{3}(?:\D|$))", "", text.lower())
        values: set[float] = set()
        word_numbers = {
            "one": 1,
            "two": 2,
            "three": 3,
            "four": 4,
            "five": 5,
            "six": 6,
            "seven": 7,
            "eight": 8,
            "nine": 9,
            "ten": 10,
        }
        for word, value in word_numbers.items():
            if re.search(rf"\b{word}\b", normalized):
                values.add(float(value))
        pattern = re.compile(
            r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s*"
            r"(%|％|万|亿|thousand|million|billion)?"
        )
        multipliers = {
            "万": 10_000,
            "亿": 100_000_000,
            "thousand": 1_000,
            "million": 1_000_000,
            "billion": 1_000_000_000,
        }
        for match in pattern.finditer(normalized):
            raw, unit = match.groups()
            try:
                value = float(raw.replace(",", "")) * multipliers.get(unit or "", 1)
            except ValueError:
                continue
            values.add(round(value, 8))
        return values

    @staticmethod
    def _find_uncited_factual_claims(answer: str) -> list[str]:
        claims: list[str] = []
        previous_line_cited = False
        for line in answer.splitlines() or [answer]:
            stripped = line.strip()
            if not stripped:
                previous_line_cited = False
                continue
            if stripped.startswith("#"):
                previous_line_cited = False
                continue
            if CITATION_PATTERN.search(line):
                previous_line_cited = True
                continue
            if previous_line_cited and stripped.startswith(("-", "*", "|")):
                previous_line_cited = False
                continue
            previous_line_cited = False
            for sentence in re.split(
                r"(?<=[。！？!?])\s*|(?<=[.])\s+(?=[A-Z0-9])", line
            ):
                sentence = sentence.strip()
                if sentence and CitationCompiler._numeric_values(sentence):
                    claims.append(re.sub(r"\s+", " ", sentence)[:500])
        return claims[:10]
