from __future__ import annotations

import json
import re
from dataclasses import dataclass

from app.models import Citation, CitationValidation, Evidence


# The only model-facing citation grammar. Brace-form evidence references are
# legacy-invalid input and are normalized at the trust boundary below; they
# are not a second public protocol.
CITATION_PATTERN = re.compile(r"\[\[cite:([^\]]+)\]\]", re.IGNORECASE)
LEGACY_EVIDENCE_CITATION_PATTERN = re.compile(
    r"\{\{cite:([^}]*\bev_[a-zA-Z0-9]+[^}]*)\}\}", re.IGNORECASE
)
PLACEHOLDER_PATTERN = re.compile(r"\{\{cite:(cit_\d+)\}\}")
RAW_EVIDENCE_PATTERN = re.compile(r"(?<!cite:)\bev_[a-zA-Z0-9]+\b")


@dataclass(slots=True)
class CompiledCitations:
    rendered_answer: str
    citations: list[Citation]
    validation: CitationValidation


class CitationCompiler:
    """Converts model evidence references into server-owned citation objects."""

    def compile(self, answer: str, evidence: dict[str, Evidence]) -> CompiledCitations:
        answer = self._normalize_legacy_evidence_markers(answer)
        answer = self._auto_tag_exact_evidence(answer, evidence)
        citations: list[Citation] = []
        cited_ids: list[str] = []
        invalid_ids: list[str] = []
        output_parts: list[str] = []
        cursor = 0

        for match in CITATION_PATTERN.finditer(answer):
            output_parts.append(answer[cursor : match.start()])
            requested_ids = self._parse_ids(match.group(1))
            valid_ids = [item_id for item_id in requested_ids if item_id in evidence]
            invalid_ids.extend(item_id for item_id in requested_ids if item_id not in evidence)
            if not valid_ids:
                cursor = match.end()
                continue

            index = len(citations) + 1
            citation_id = f"cit_{index:03d}"
            claim = self._preceding_claim(answer[: match.start()])
            items = [evidence[item_id] for item_id in valid_ids]
            citations.append(self._citation(citation_id, index, claim, items))
            cited_ids.extend(valid_ids)
            output_parts.append(f"{{{{cite:{citation_id}}}}}")
            cursor = match.end()

        output_parts.append(answer[cursor:])
        rendered = "".join(output_parts).strip()
        rendered = RAW_EVIDENCE_PATTERN.sub("", rendered)
        rendered = re.sub(r"[（(]\s*[;；,，]*\s*[）)]", "", rendered)
        uncited_claims = self._find_uncited_factual_claims(answer)
        warnings: list[str] = []
        if evidence and not citations:
            warnings.append("Evidence was retrieved but the answer contains no valid citations.")
        if uncited_claims:
            warnings.append("Some number-bearing factual claims have no nearby citation.")
        if invalid_ids:
            warnings.append("The answer referenced evidence IDs that do not exist in this run.")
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
                not invalid_ids
                and not unsupported
                and (bool(citations) or not evidence)
                and (not evidence or not uncited_claims)
            ),
            cited_evidence_ids=list(dict.fromkeys(cited_ids)),
            invalid_evidence_ids=list(dict.fromkeys(invalid_ids)),
            uncited_factual_claims=uncited_claims,
            warnings=warnings,
        )
        return CompiledCitations(
            rendered_answer=rendered,
            citations=citations,
            validation=validation,
        )

    @staticmethod
    def _parse_ids(raw: str) -> list[str]:
        evidence_ids = re.findall(r"(?<!\w)ev_[a-zA-Z0-9]+(?!\w)", raw)
        if evidence_ids:
            return list(dict.fromkeys(evidence_ids))
        return list(dict.fromkeys(part.strip() for part in raw.split(",") if part.strip()))

    @staticmethod
    def _normalize_legacy_evidence_markers(answer: str) -> str:
        """Recover malformed model output without expanding the public grammar."""
        def replace(match: re.Match[str]) -> str:
            ids = CitationCompiler._parse_ids(match.group(1))
            return f"[[cite:{','.join(ids)}]]" if ids else ""

        return LEGACY_EVIDENCE_CITATION_PATTERN.sub(replace, answer)

    @staticmethod
    def _auto_tag_exact_evidence(answer: str, evidence: dict[str, Evidence]) -> str:
        """Recover omitted tags only when a line names an exact server-known source."""
        tagged_lines: list[str] = []
        for line in answer.splitlines():
            if not line.strip():
                tagged_lines.append(line)
                continue
            without_tags = CITATION_PATTERN.sub("", line)
            raw_mentions = [
                item_id
                for item_id in evidence
                if re.search(rf"(?<!\w){re.escape(item_id)}(?!\w)", without_tags)
            ]
            existing = CITATION_PATTERN.search(line)
            if existing:
                missing = [
                    item_id
                    for item_id in raw_mentions
                    if item_id not in CitationCompiler._parse_ids(existing.group(1))
                ]
                if missing:
                    merged = CitationCompiler._parse_ids(existing.group(1)) + missing
                    line = (
                        line[: existing.start()]
                        + f"[[cite:{','.join(merged)}]]"
                        + line[existing.end() :]
                    )
                tagged_lines.append(line)
                continue
            lowered = line.casefold()
            matched: list[str] = list(raw_mentions)
            for item_id, item in evidence.items():
                exact_title = item.title.strip().rstrip(" .。").casefold()
                exact_uri = (item.uri or "").strip().casefold()
                object_id = item.source_object_id.strip()
                if (
                    (len(exact_title) >= 12 and exact_title in lowered)
                    or (exact_uri and exact_uri in lowered)
                    or (
                        len(object_id) >= 6
                        and re.search(rf"(?<!\w){re.escape(object_id)}(?!\w)", line)
                    )
                ):
                    if item_id not in matched:
                        matched.append(item_id)
            if matched:
                line = f"{line.rstrip()} [[cite:{','.join(matched)}]]"
            tagged_lines.append(line)
        return "\n".join(tagged_lines)

    @staticmethod
    def _preceding_claim(prefix: str) -> str:
        # When one sentence contains several independently cited records, a later
        # citation must not inherit IDs/numbers from the earlier cited clause.
        prefix = CITATION_PATTERN.split(prefix)[-1]
        cleaned = re.sub(r"\s+", " ", prefix).strip()
        if not cleaned:
            return ""
        parts = re.split(
            r"\n+|(?<=[。！？!?])\s*|(?<=[.])\s+(?=[A-Z0-9])",
            prefix.strip(),
        )
        claim = next((part.strip() for part in reversed(parts) if part.strip()), cleaned)
        return re.sub(r"^[#>*\-\d.\s]+", "", claim)[-500:]

    def _citation(
        self,
        citation_id: str,
        display_index: int,
        claim: str,
        items: list[Evidence],
    ) -> Citation:
        primary = items[0]
        status = self._support_status(claim, items)
        if len(items) == 1:
            summary = primary.summary
            source_title = primary.title
            source_type = primary.source_type
            locator_label = primary.locator.label
            url = primary.uri
        else:
            summary = " ".join(item.summary for item in items[:2])
            source_title = f"{len(items)} sources"
            source_type = "multiple"
            locator_label = None
            url = primary.uri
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
            open_url=url,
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
        claim_text = RAW_EVIDENCE_PATTERN.sub("", claim.lower())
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
        # Cross-language claims cannot be verified lexically; preserve the citation but mark it partial.
        return "partial"

    @staticmethod
    def _numeric_values(text: str) -> set[float]:
        """Normalize locale formatting and common magnitude words before comparison."""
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
            # Markdown headings label the supported block below and are not
            # standalone prose claims for citation-coverage purposes.
            if stripped.startswith("#"):
                previous_line_cited = False
                continue
            # A citation at the end of a bullet supports the whole bullet even if
            # an evidence summary contains more than one internal sentence.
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
