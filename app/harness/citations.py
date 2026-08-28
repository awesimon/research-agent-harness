from __future__ import annotations

import re
from dataclasses import dataclass, field
from urllib.parse import urlparse

from app.models import (
    Citation,
    CitationValidation,
    Evidence,
    OutputText,
    ToolExecutionResult,
    UrlCitationAnnotation,
)


# OpenAI custom-retrieval private citation marker grammar.
CITATION_START = "\ue200"
CITATION_DELIMITER = "\ue202"
CITATION_STOP = "\ue201"
SOURCE_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")
LINE_LOCATOR_RE = re.compile(r"^L\d+(?:-L\d+)?$")
RAW_SOURCE_ID_RE = re.compile(r"(?<!\w)turn\d+(?:block|file|url)\d+(?!\w)")
# Some providers emit a textual citation wrapper instead of the private marker.
# It is never trusted as a citation; the whole wrapper is consumed atomically so
# raw source IDs cannot leak out as ``(cite: )`` after the ID scrubber runs.
MALFORMED_PAREN_CITATION_RE = re.compile(
    r"[\(\uff08]\s*cite\s*:\s*"
    r"(?:turn\d+(?:block|file|url)\d+(?:\s*,\s*turn\d+(?:block|file|url)\d+)*\s*)?"
    r"[\)\uff09]",
    re.IGNORECASE,
)
BARE_CITATION_PLACEHOLDER_RE = re.compile(r"(?<![A-Za-z0-9_])cite(?![A-Za-z0-9_])")
# These are not citation data. They are malformed render placeholders that must
# be consumed at the same protocol boundary as private markers.
MALFORMED_PLACEHOLDER_TOKENS = ("[]", "[cite]", "[()]", "(cite: )", "（cite: ）")
MALFORMED_PLACEHOLDER_PREFIXES = tuple(
    sorted(
        {
            token[:index]
            for token in MALFORMED_PLACEHOLDER_TOKENS
            for index in range(1, len(token))
        },
        key=len,
        reverse=True,
    )
)
RAW_SOURCE_PREFIX_RE = re.compile(r"(?<!\w)(?:t|tu|tur|turn[A-Za-z0-9_-]*)$")
# Some model prompts or providers use an XML-like citation tag. It is not the
# OpenAI citation-marker protocol, so never turn it into a citation implicitly;
# consume it at this same boundary to prevent protocol text leaking to the UI.
MALFORMED_XML_CITATION_RE = re.compile(
    r"<cite\b[^<>]*\bsource\s*=\s*(?:\"[^\"]*\"|'[^']*')[^<>]*>",
    re.IGNORECASE | re.DOTALL,
)
MALFORMED_XML_CITATION_CLOSE_RE = re.compile(r"</cite\s*>", re.IGNORECASE)
XML_CITATION_PREFIX_RE = re.compile(
    r"<cite\b[^<>]*$", re.IGNORECASE | re.DOTALL
)

@dataclass(frozen=True, slots=True)
class CitationSource:
    source_id: str
    evidence: Evidence


@dataclass(frozen=True, slots=True)
class ParsedCitation:
    raw: str
    source_ids: tuple[str, ...]
    locator: str | None
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class ResolvedCitation:
    source_ids: tuple[str, ...]
    locator: str | None
    claim: str
    start_index: int
    end_index: int


@dataclass(frozen=True, slots=True)
class VisibleTextDelta:
    text: str


@dataclass(frozen=True, slots=True)
class CitationAnnotationAdded:
    annotation_index: int
    annotation: UrlCitationAnnotation


CitationStreamOperation = VisibleTextDelta | CitationAnnotationAdded


@dataclass(slots=True)
class CompiledCitations:
    output_text: OutputText
    citations: list[Citation]
    validation: CitationValidation


@dataclass(slots=True)
class _ProtocolIssues:
    invalid_source_ids: list[str] = field(default_factory=list)
    malformed_markers: list[str] = field(default_factory=list)
    raw_source_mentions: list[str] = field(default_factory=list)
    unsafe_source_ids: list[str] = field(default_factory=list)

    def add_malformed(self, reason: str) -> None:
        if reason not in self.malformed_markers:
            self.malformed_markers.append(reason)


def citation_marker(*source_ids: str, locator: str | None = None) -> str:
    """Encode one canonical OpenAI private citation marker."""
    if not source_ids:
        raise ValueError("a citation marker requires at least one source ID")
    if any(not SOURCE_ID_RE.fullmatch(source_id) for source_id in source_ids):
        raise ValueError("citation source IDs may contain only letters, digits, '_' and '-'")
    if locator is not None and not LINE_LOCATOR_RE.fullmatch(locator):
        raise ValueError("citation locator must use Lx or Lx-Ly syntax")
    fields = ["cite", *source_ids]
    if locator is not None:
        fields.append(locator)
    return CITATION_START + CITATION_DELIMITER.join(fields) + CITATION_STOP


def citation_instructions() -> str:
    """Prompt contract from OpenAI's custom-retrieval citation format."""
    one = citation_marker("turn0block0")
    many = citation_marker("turn0block0", "turn0block1")
    return f"""## Citations

Retrieved blocks expose a private `Citation Marker`. When a retrieved block supports
an answer claim, copy its marker exactly after the supported claim.

- One source: `{one}`
- Multiple sources in one citation: `{many}`
- Place citations after the claim's punctuation.
- Use only source IDs returned by tools in this run.
- Never expose source IDs as ordinary text.
- Never use Markdown links, raw source URLs, footnotes, `[cite]`, `cite`, empty `[]`,
  or textual `(cite: turn0block0)` / `（cite: turn0block0）` placeholders as citations.
  Only the private marker grammar above is valid; the source ID alone is invalid.
- If no retrieved block supports a claim, omit the claim or explicitly say that the
  retrieved evidence is insufficient.
- Keep citation markers outside Markdown emphasis, links, and code fences.
"""


def _parse_marker(raw: str, start: int = 0) -> ParsedCitation | None:
    if not raw.startswith(CITATION_START) or not raw.endswith(CITATION_STOP):
        return None
    body = raw[len(CITATION_START) : -len(CITATION_STOP)]
    fields = body.split(CITATION_DELIMITER)
    if len(fields) < 2 or fields[0] != "cite":
        return None
    values = fields[1:]
    locator = values[-1] if values and LINE_LOCATOR_RE.fullmatch(values[-1]) else None
    source_ids = values[:-1] if locator is not None else values
    if not source_ids or any(not SOURCE_ID_RE.fullmatch(value) for value in source_ids):
        return None
    deduped = tuple(dict.fromkeys(source_ids))
    return ParsedCitation(
        raw=raw,
        source_ids=deduped,
        locator=locator,
        start=start,
        end=start + len(raw),
    )


def extract_citations(text: str) -> list[ParsedCitation]:
    """Extract only complete canonical private citation markers."""
    parsed: list[ParsedCitation] = []
    cursor = 0
    while True:
        start = text.find(CITATION_START, cursor)
        if start < 0:
            break
        stop = text.find(CITATION_STOP, start + 1)
        if stop < 0:
            break
        raw = text[start : stop + 1]
        marker = _parse_marker(raw, start)
        if marker is not None:
            parsed.append(marker)
        cursor = stop + 1
    return parsed


def _safe_http_url(url: str | None) -> bool:
    if not url:
        return False
    parsed = urlparse(url)
    return parsed.scheme.lower() in {"http", "https"} and bool(parsed.netloc)


def _preceding_claim(text: str) -> tuple[str, int, int]:
    end = len(text.rstrip())
    if end == 0:
        return "", 0, 0
    candidates = [text.rfind("\n", 0, end)]
    for punctuation in ("。", "！", "？"):
        candidates.append(text.rfind(punctuation, 0, max(0, end - 1)))
    for punctuation in (". ", "! ", "? "):
        candidates.append(text.rfind(punctuation, 0, max(0, end - 1)))
    start = max(candidates) + 1
    while start < end and text[start].isspace():
        start += 1
    markdown_prefix = re.match(r"[#>*\-\d.\s]+", text[start:end])
    if markdown_prefix:
        start += markdown_prefix.end()
    return re.sub(r"\s+", " ", text[start:end]).strip()[-500:], start, end


class CitationStreamDecoder:
    """Decode OpenAI private citation markers into visible text and annotations.

    The decoder is the single protocol boundary for both live streaming and final
    compilation. Private markers, raw source IDs, malformed private characters, and
    empty citation placeholders never become user-visible output.
    """

    def __init__(self, sources: dict[str, CitationSource]):
        self.sources = sources
        self._pending = ""
        self._raw_parts: list[str] = []
        self._visible_parts: list[str] = []
        self._visible_length = 0
        self._annotations: list[UrlCitationAnnotation] = []
        self._resolved: list[ResolvedCitation] = []
        self._cited_source_ids: list[str] = []
        self._issues = _ProtocolIssues()
        self._finished = False

    @property
    def raw_text(self) -> str:
        return "".join(self._raw_parts)

    @property
    def text(self) -> str:
        return "".join(self._visible_parts)

    @property
    def annotations(self) -> list[UrlCitationAnnotation]:
        return list(self._annotations)

    @property
    def resolved_citations(self) -> list[ResolvedCitation]:
        return list(self._resolved)

    @property
    def cited_source_ids(self) -> list[str]:
        return list(dict.fromkeys(self._cited_source_ids))

    @property
    def invalid_source_ids(self) -> list[str]:
        return list(dict.fromkeys(self._issues.invalid_source_ids))

    @property
    def malformed_markers(self) -> list[str]:
        return list(self._issues.malformed_markers)

    @property
    def raw_source_mentions(self) -> list[str]:
        return list(dict.fromkeys(self._issues.raw_source_mentions))

    @property
    def unsafe_source_ids(self) -> list[str]:
        return list(dict.fromkeys(self._issues.unsafe_source_ids))

    def feed(self, chunk: str) -> list[CitationStreamOperation]:
        if self._finished:
            raise RuntimeError("citation stream decoder is already finished")
        if not chunk:
            return []
        self._raw_parts.append(chunk)
        self._pending += chunk
        return self._drain(final=False)

    def finish(self) -> list[CitationStreamOperation]:
        if self._finished:
            return []
        self._finished = True
        return self._drain(final=True)

    def _append_text(
        self, value: str, operations: list[CitationStreamOperation]
    ) -> None:
        if not value:
            return
        self._visible_parts.append(value)
        self._visible_length += len(value)
        operations.append(VisibleTextDelta(value))

    def _visible_text(self) -> str:
        return "".join(self._visible_parts)

    @staticmethod
    def _possible_xml_citation_prefix(value: str) -> tuple[int, str] | None:
        position = value.lower().rfind("<cite")
        if position < 0:
            return None
        suffix = value[position:]
        if ">" in suffix or not XML_CITATION_PREFIX_RE.fullmatch(suffix):
            return None
        return position, suffix

    @staticmethod
    def _possible_parenthetical_prefix(value: str) -> tuple[int, str] | None:
        """Return the start of an unfinished textual citation wrapper.

        A provider may split ``(cite: turn0block0)`` across arbitrary stream
        chunks.  The prefix must stay buffered; otherwise the generic ``cite``
        and raw-source scrubbers would emit a visible fragment before the
        closing parenthesis arrives.
        """
        starts = [position for position in (value.rfind("("), value.rfind("（")) if position >= 0]
        if not starts:
            return None
        position = max(starts)
        suffix = value[position:]
        if ")" in suffix or "）" in suffix:
            return None
        if re.fullmatch(r"[\(\uff08]\s*c(?:i(?:t(?:e(?:\s*:\s*)?)?)?)?", suffix, re.IGNORECASE):
            return position, suffix
        source_prefix = r"t(?:u(?:r(?:n[0-9A-Za-z_-]*)?)?)?"
        if re.fullmatch(
            rf"[\(\uff08]\s*cite\s*:\s*"
            rf"(?:{source_prefix}(?:\s*,\s*(?:{source_prefix})?)*)?",
            suffix,
            re.IGNORECASE,
        ):
            return position, suffix
        return None

    @classmethod
    def _incomplete_plain_start(cls, value: str) -> int:
        hold = len(value)
        trailing_whitespace = re.search(r"\s+$", value)
        if trailing_whitespace is not None:
            hold = min(hold, trailing_whitespace.start())
        for prefix in MALFORMED_PLACEHOLDER_PREFIXES + ("<", "<c", "<ci", "<cit", "<cite", "c", "ci", "cit"):
            if value.endswith(prefix):
                prefix_start = len(value) - len(prefix)
                # Hold the whole candidate, including the whitespace before it,
                # until the next chunk tells us whether it is a malformed
                # citation placeholder or ordinary prose.
                while prefix_start > 0 and value[prefix_start - 1].isspace():
                    prefix_start -= 1
                hold = min(hold, prefix_start)
        xml_prefix = cls._possible_xml_citation_prefix(value)
        if xml_prefix is not None:
            hold = min(hold, xml_prefix[0])
        paren_prefix = cls._possible_parenthetical_prefix(value)
        if paren_prefix is not None:
            hold = min(hold, paren_prefix[0])
        raw_prefix = RAW_SOURCE_PREFIX_RE.search(value)
        if raw_prefix is not None:
            hold = min(hold, raw_prefix.start())
        return hold

    def _next_special(self, value: str) -> tuple[int, str, re.Match[str] | None] | None:
        candidates: list[tuple[int, str, re.Match[str] | None]] = []
        for token, kind in (
            (CITATION_START, "marker"),
            (CITATION_DELIMITER, "private"),
            (CITATION_STOP, "private"),
            ("[]", "empty"),
            ("[cite]", "bracket-cite"),
            ("[()]", "bracket-empty"),
        ):
            position = value.find(token)
            if position >= 0:
                candidates.append((position, kind, None))
        xml_match = MALFORMED_XML_CITATION_RE.search(value)
        if xml_match is not None:
            candidates.append((xml_match.start(), "xml-cite", xml_match))
        xml_close_match = MALFORMED_XML_CITATION_CLOSE_RE.search(value)
        if xml_close_match is not None:
            candidates.append((xml_close_match.start(), "xml-cite-close", xml_close_match))
        xml_prefix = self._possible_xml_citation_prefix(value)
        if xml_prefix is not None:
            candidates.append((xml_prefix[0], "incomplete-xml-cite", None))
        paren_match = MALFORMED_PAREN_CITATION_RE.search(value)
        if paren_match is not None:
            candidates.append((paren_match.start(), "paren-cite", paren_match))
        incomplete_paren = self._possible_parenthetical_prefix(value)
        if incomplete_paren is not None:
            candidates.append((incomplete_paren[0], "incomplete-paren-cite", None))
        raw_match = RAW_SOURCE_ID_RE.search(value)
        if raw_match is not None:
            candidates.append((raw_match.start(), "raw-source", raw_match))
        bare_cite = BARE_CITATION_PLACEHOLDER_RE.search(value)
        if bare_cite is not None:
            # Keep ``[cite`` atomic when the closing bracket is in a later
            # chunk. Otherwise the bare-word matcher would emit ``cite`` and
            # make streaming text differ from final compilation.
            bracket_start = value.rfind("[", 0, bare_cite.start())
            bracket_prefix = value[bracket_start : bare_cite.end()] if bracket_start >= 0 else ""
            xml_start = value.lower().rfind("<cite", 0, bare_cite.start() + 1)
            inside_xml_tag = xml_start >= 0 and ">" not in value[xml_start : bare_cite.end()]
            if (
                bracket_prefix not in MALFORMED_PLACEHOLDER_PREFIXES
                and bracket_prefix != "[cite]"
                and not inside_xml_tag
            ):
                candidates.append((bare_cite.start(), "bare-cite", bare_cite))
        return min(candidates, key=lambda item: item[0]) if candidates else None

    def _drain(self, *, final: bool) -> list[CitationStreamOperation]:
        operations: list[CitationStreamOperation] = []
        while self._pending:
            special = self._next_special(self._pending)
            if special is None:
                cutoff = len(self._pending) if final else self._incomplete_plain_start(self._pending)
                self._append_text(self._pending[:cutoff], operations)
                self._pending = self._pending[cutoff:]
                if cutoff == 0 or not final:
                    break
                continue

            position, kind, match = special
            if position > 0:
                prefix = self._pending[:position]
                trim_before = kind in {
                    "marker",
                    "empty",
                    "bracket-cite",
                    "bracket-empty",
                    "paren-cite",
                    "incomplete-paren-cite",
                    "xml-cite",
                    "xml-cite-close",
                    "incomplete-xml-cite",
                }
                if kind == "bare-cite":
                    trim_before = (self._visible_text() + prefix).rstrip().endswith(
                        ("。", "！", "？", ".", "!", "?", ":", "：")
                    )
                self._append_text(prefix.rstrip() if trim_before else prefix, operations)
                self._pending = self._pending[position:]
                continue

            if kind == "empty":
                self._issues.add_malformed("empty citation placeholder was suppressed")
                self._pending = self._pending[2:]
                continue

            if kind in {"bracket-cite", "bracket-empty"}:
                self._issues.add_malformed("noncanonical citation placeholder was suppressed")
                token = "[cite]" if kind == "bracket-cite" else "[()]"
                self._pending = self._pending[len(token) :]
                continue

            if kind == "xml-cite":
                assert match is not None
                self._issues.add_malformed("noncanonical XML citation tag was suppressed")
                self._issues.raw_source_mentions.extend(RAW_SOURCE_ID_RE.findall(match.group(0)))
                self._pending = self._pending[match.end() :]
                continue

            if kind == "xml-cite-close":
                assert match is not None
                self._issues.add_malformed("noncanonical XML citation tag was suppressed")
                self._pending = self._pending[match.end() :]
                continue

            if kind == "incomplete-xml-cite":
                if not final:
                    break
                self._issues.add_malformed(
                    "incomplete noncanonical XML citation tag was suppressed"
                )
                self._issues.raw_source_mentions.extend(RAW_SOURCE_ID_RE.findall(self._pending))
                self._pending = ""
                continue

            if kind == "paren-cite":
                assert match is not None
                self._issues.add_malformed("noncanonical citation placeholder was suppressed")
                self._issues.raw_source_mentions.extend(RAW_SOURCE_ID_RE.findall(match.group(0)))
                self._pending = self._pending[match.end() :]
                continue

            if kind == "incomplete-paren-cite":
                if not final:
                    break
                self._issues.add_malformed("incomplete citation placeholder was suppressed")
                self._issues.raw_source_mentions.extend(RAW_SOURCE_ID_RE.findall(self._pending))
                self._pending = ""
                continue

            if kind == "bare-cite":
                assert match is not None
                if not final and match.end() == len(self._pending):
                    break
                prior = self._visible_text().rstrip()
                if prior.endswith(("。", "！", "？", ".", "!", "?", ":", "：")):
                    self._issues.add_malformed("noncanonical citation placeholder was suppressed")
                    self._pending = self._pending[len(match.group(0)) :]
                    continue
                self._append_text(match.group(0), operations)
                self._pending = self._pending[len(match.group(0)) :]
                continue

            if kind == "raw-source":
                assert match is not None
                source_id = match.group(0)
                self._issues.raw_source_mentions.append(source_id)
                self._pending = self._pending[len(source_id) :]
                continue

            if kind == "private":
                self._issues.add_malformed("stray private citation character was suppressed")
                self._pending = self._pending[1:]
                continue

            stop = self._pending.find(CITATION_STOP, 1)
            if stop < 0:
                if final:
                    self._issues.add_malformed("incomplete private citation marker was suppressed")
                    self._pending = ""
                break

            raw = self._pending[: stop + 1]
            self._pending = self._pending[stop + 1 :]
            marker = _parse_marker(raw)
            if marker is None:
                self._issues.add_malformed("invalid private citation marker was suppressed")
                continue

            missing = [source_id for source_id in marker.source_ids if source_id not in self.sources]
            if missing:
                self._issues.invalid_source_ids.extend(missing)
                continue

            claim, start_index, end_index = _preceding_claim(self._visible_text())
            if not claim or end_index <= start_index:
                self._issues.add_malformed("citation marker without a preceding claim was suppressed")
                continue

            self._resolved.append(
                ResolvedCitation(
                    source_ids=marker.source_ids,
                    locator=marker.locator,
                    claim=claim,
                    start_index=start_index,
                    end_index=end_index,
                )
            )
            self._cited_source_ids.extend(marker.source_ids)
            for source_id in marker.source_ids:
                evidence = self.sources[source_id].evidence
                if not _safe_http_url(evidence.uri):
                    self._issues.unsafe_source_ids.append(source_id)
                    continue
                annotation = UrlCitationAnnotation(
                    start_index=start_index,
                    end_index=end_index,
                    url=evidence.uri,
                    title=evidence.title,
                )
                annotation_index = len(self._annotations)
                self._annotations.append(annotation)
                operations.append(
                    CitationAnnotationAdded(
                        annotation_index=annotation_index,
                        annotation=annotation,
                    )
                )
        return operations


def citable_tool_result(
    result: ToolExecutionResult,
    *,
    tool_invocation_index: int,
) -> tuple[str, dict[str, CitationSource]]:
    """Serialize retrieval evidence as uniquely addressable citable blocks."""
    if not result.evidence:
        return result.content, {}

    source_map: dict[str, CitationSource] = {}
    blocks: list[str] = []
    for block_index, evidence in enumerate(result.evidence):
        source_id = f"turn{tool_invocation_index}block{block_index}"
        source_map[source_id] = CitationSource(source_id=source_id, evidence=evidence)
        lines = [
            f"[Block{block_index + 1}]",
            f"Citation Marker: {citation_marker(source_id)}",
            f"Title: {evidence.title}",
            f"Source type: {evidence.source_type}",
        ]
        if evidence.uri:
            lines.append(f"URL: {evidence.uri}")
        if evidence.published_at:
            lines.append(f"Published: {evidence.published_at}")
        if evidence.locator.label:
            lines.append(f"Locator: {evidence.locator.label}")
        lines.extend((f"Excerpt: {evidence.excerpt}", f"Summary: {evidence.summary}"))
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks), source_map


class CitationCompiler:
    """Compile canonical private markers into OpenAI-compatible output text."""

    def compile(
        self,
        answer: str,
        sources: dict[str, CitationSource],
    ) -> CompiledCitations:
        decoder = CitationStreamDecoder(sources)
        decoder.feed(answer)
        decoder.finish()

        citations: list[Citation] = []
        cited_evidence_ids: list[str] = []
        for index, resolved in enumerate(decoder.resolved_citations, start=1):
            items = [sources[source_id].evidence for source_id in resolved.source_ids]
            cited_evidence_ids.extend(item.id for item in items)
            primary = items[0]
            citations.append(
                Citation(
                    id=f"citation_{index}",
                    display_index=index,
                    claim=resolved.claim,
                    evidence_ids=[item.id for item in items],
                    support_summary=" ".join(item.summary for item in items[:2])[:700],
                    # Marker resolution proves reference integrity, not semantic entailment.
                    verification_status="partial",
                    source_title=primary.title if len(items) == 1 else f"{len(items)} sources",
                    source_type=primary.source_type if len(items) == 1 else "multiple",
                    locator_label=resolved.locator or primary.locator.label,
                    open_url=primary.uri,
                    source_ids=list(resolved.source_ids),
                    start_index=resolved.start_index,
                    end_index=resolved.end_index,
                )
            )

        warnings: list[str] = []
        if sources and not citations:
            warnings.append("Evidence was retrieved, but no valid citation marker was emitted.")
        if decoder.invalid_source_ids:
            warnings.append("One or more citation markers referenced unknown source IDs.")
        if decoder.malformed_markers:
            warnings.append("Malformed citation syntax was suppressed before display.")
        if decoder.raw_source_mentions:
            warnings.append("Raw source reference IDs were suppressed before display.")
        if decoder.unsafe_source_ids:
            warnings.append("One or more cited sources had no safe HTTP(S) URL annotation.")

        annotation_valid = not (
            decoder.invalid_source_ids
            or decoder.malformed_markers
            or decoder.raw_source_mentions
            or decoder.unsafe_source_ids
        )
        evidence_status = (
            "not_applicable"
            if not sources
            else "cited"
            if citations
            else "warning"
        )
        validation = CitationValidation(
            annotation_valid=annotation_valid,
            evidence_status=evidence_status,
            cited_source_ids=decoder.cited_source_ids,
            invalid_source_ids=decoder.invalid_source_ids,
            cited_evidence_ids=list(dict.fromkeys(cited_evidence_ids)),
            malformed_markers=decoder.malformed_markers,
            raw_source_mentions=decoder.raw_source_mentions,
            warnings=warnings,
        )
        return CompiledCitations(
            output_text=OutputText(text=decoder.text, annotations=decoder.annotations),
            citations=citations,
            validation=validation,
        )
