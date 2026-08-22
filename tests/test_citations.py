from app.harness.citations import (
    CITATION_DELIMITER,
    CITATION_START,
    CITATION_STOP,
    CitationCompiler,
    CitationSource,
    CitationStreamFilter,
    citable_tool_result,
    citation_marker,
    extract_citations,
)
from app.models import Evidence, SourceLocator, ToolExecutionResult


def sample_evidence(evidence_id: str = "ev_demo") -> Evidence:
    return Evidence(
        id=evidence_id,
        source_type="arxiv",
        source_object_id="2601.12345",
        title="Agentic Retrieval Systems",
        uri="https://arxiv.org/abs/2601.12345",
        locator=SourceLocator(section="Abstract", label="arXiv:2601.12345"),
        excerpt="The system improved retrieval accuracy by 18% on three benchmarks.",
        summary="The paper reports an 18% retrieval accuracy improvement.",
        content_hash="abc123",
    )


def sources(*items: Evidence) -> dict[str, CitationSource]:
    return {
        f"turn0block{index}": CitationSource(
            source_id=f"turn0block{index}", evidence=item
        )
        for index, item in enumerate(items)
    }


def test_citable_tool_result_uses_official_block_marker() -> None:
    evidence = sample_evidence()
    content, mapped = citable_tool_result(
        ToolExecutionResult(content="legacy raw output", evidence=[evidence]),
        tool_invocation_index=2,
    )

    assert f"Citation Marker: {citation_marker('turn2block0')}" in content
    assert "[Block1]" in content
    assert "EVIDENCE_ID" not in content
    assert mapped["turn2block0"].evidence.id == "ev_demo"


def test_extracts_official_marker_and_locator_with_raw_offsets() -> None:
    marker = citation_marker("turn0block0", locator="L8-L13")
    text = f"Supported claim. {marker}"
    parsed = extract_citations(text)

    assert parsed[0].source_ids == ["turn0block0"]
    assert parsed[0].locator == "L8-L13"
    assert text[parsed[0].start : parsed[0].end] == marker


def test_compiles_openai_output_text_and_url_annotation() -> None:
    evidence = sample_evidence()
    answer = f"The system improved retrieval accuracy by 18%. {citation_marker('turn0block0')}"
    result = CitationCompiler().compile(answer, sources(evidence))

    assert result.output_text.text == "The system improved retrieval accuracy by 18%."
    assert result.validation.valid
    assert result.validation.cited_source_ids == ["turn0block0"]
    assert result.validation.cited_evidence_ids == ["ev_demo"]
    assert result.citations[0].verification_status == "verified"
    assert result.citations[0].source_ids == ["turn0block0"]
    assert result.output_text.annotations[0].model_dump() == {
        "type": "url_citation",
        "start_index": 0,
        "end_index": len(result.output_text.text),
        "url": evidence.uri,
        "title": evidence.title,
    }


def test_normalizes_provider_citation_deviations_into_official_annotations() -> None:
    first = sample_evidence("ev_first")
    second = sample_evidence("ev_second")
    second.title = "Enterprise Knowledge Retrieval"
    second.uri = "https://example.test/enterprise-rag"
    answer = (
        "主智能体编排专门子智能体[cite]turn0block0[/cite]。"
        "企业知识库也会使用查询改写。[](cite turn0block1)"
    )

    result = CitationCompiler().compile(answer, sources(first, second))

    assert result.output_text.text == (
        "主智能体编排专门子智能体。企业知识库也会使用查询改写。"
    )
    assert "[cite]" not in result.output_text.text
    assert len(result.output_text.annotations) == 2
    assert result.output_text.annotations[0].end_index == len("主智能体编排专门子智能体。")
    assert result.output_text.annotations[1].end_index == len(result.output_text.text)
    assert result.validation.cited_source_ids == ["turn0block0", "turn0block1"]
    assert any("noncanonical" in warning for warning in result.validation.warnings)


def test_stream_filter_hides_split_canonical_and_provider_markers() -> None:
    stream_filter = CitationStreamFilter()
    chunks = [
        "First claim.[ci",
        "te]turn0block0[/cite] Second claim.[](",
        "cite turn0block1) Third claim.\ue200ci",
        "te\ue202turn0block2\ue201",
    ]

    visible = "".join(stream_filter.feed(chunk) for chunk in chunks)
    visible += stream_filter.finish()

    assert visible == "First claim. Second claim. Third claim."


def test_rejects_invented_source_id_without_rendering_private_marker() -> None:
    evidence = sample_evidence()
    answer = f"A claim. {citation_marker('turn9block9')}"
    result = CitationCompiler().compile(answer, sources(evidence))

    assert not result.validation.valid
    assert result.validation.invalid_source_ids == ["turn9block9"]
    assert result.citations == []
    assert result.output_text.annotations == []
    assert CITATION_START not in result.output_text.text


def test_does_not_accept_legacy_or_malformed_marker_protocols() -> None:
    evidence = sample_evidence()
    old = CitationCompiler().compile(
        "Claim. [[cite:ev_demo]] {{cite:cit_001}}", sources(evidence)
    )
    malformed = CitationCompiler().compile(
        f"Claim. {CITATION_START}other{CITATION_DELIMITER}turn0block0{CITATION_STOP}",
        sources(evidence),
    )

    assert old.citations == []
    assert "[[cite:ev_demo]]" in old.output_text.text
    assert malformed.citations == []
    assert CITATION_START not in malformed.output_text.text


def test_warns_about_uncited_number_claim() -> None:
    result = CitationCompiler().compile("The measured value was 91%.", {})
    assert result.validation.uncited_factual_claims == ["The measured value was 91%."]


def test_rejects_numeric_claim_that_conflicts_with_cited_evidence() -> None:
    evidence = sample_evidence()
    result = CitationCompiler().compile(
        f"The system improved retrieval accuracy by 81%. {citation_marker('turn0block0')}",
        sources(evidence),
    )

    assert not result.validation.valid
    assert result.citations[0].verification_status == "unsupported"
    assert any("conflict" in warning for warning in result.validation.warnings)


def test_publication_date_and_uri_are_valid_evidence_metadata() -> None:
    evidence = sample_evidence()
    evidence.published_at = "2020-05-22"
    evidence.uri = "https://example.test/papers/2005.11401"
    result = CitationCompiler().compile(
        "Published in 2020 at https://example.test/papers/2005.11401. "
        + citation_marker("turn0block0"),
        sources(evidence),
    )

    assert result.validation.valid
    assert result.citations[0].verification_status == "verified"


def test_multiple_markers_on_one_line_validate_independent_numbers() -> None:
    first = sample_evidence("ev_first")
    first.source_object_id = "19870951"
    first.uri = "https://pubmed.ncbi.nlm.nih.gov/19870951/"
    second = sample_evidence("ev_second")
    second.source_object_id = "19871080"
    second.uri = "https://pubmed.ncbi.nlm.nih.gov/19871080/"
    result = CitationCompiler().compile(
        f"PMID 19870951. {citation_marker('turn0block0')} "
        f"PMID 19871080. {citation_marker('turn0block1')}",
        sources(first, second),
    )

    assert result.validation.valid
    assert all(item.verification_status == "verified" for item in result.citations)
    assert len(result.output_text.annotations) == 2


def test_numeric_validation_normalizes_thousands_and_magnitude_words() -> None:
    evidence = sample_evidence()
    evidence.excerpt = "The system indexed 44 million records for 1600 users."
    result = CitationCompiler().compile(
        f"系统索引了 4,400 万条记录，服务超过 1,600 名用户。 {citation_marker('turn0block0')}",
        sources(evidence),
    )

    assert result.validation.valid


def test_multiple_sources_emit_multiple_url_annotations_for_one_claim() -> None:
    first = sample_evidence("ev_first")
    second = sample_evidence("ev_second")
    second.title = "Independent Replication"
    second.uri = "https://example.test/replication"
    marker = (
        CITATION_START
        + CITATION_DELIMITER.join(("cite", "turn0block0", "turn0block1"))
        + CITATION_STOP
    )
    result = CitationCompiler().compile(
        f"The result improved accuracy by 18%. {marker}", sources(first, second)
    )

    assert result.validation.valid
    assert result.citations[0].evidence_ids == ["ev_first", "ev_second"]
    assert len(result.output_text.annotations) == 2
    assert {
        (item.start_index, item.end_index) for item in result.output_text.annotations
    } == {(0, len(result.output_text.text))}


def test_source_ids_written_as_prose_are_removed_and_invalidate_answer() -> None:
    evidence = sample_evidence()
    result = CitationCompiler().compile(
        f"See turn0block0. {citation_marker('turn0block0')}", sources(evidence)
    )

    assert not result.validation.valid
    assert "turn0block0" not in result.output_text.text
    assert any("outside citation markers" in warning for warning in result.validation.warnings)


def test_model_identifier_is_not_treated_as_an_uncited_number() -> None:
    result = CitationCompiler().compile("BM25 is a lexical ranking model.", {})
    assert result.validation.uncited_factual_claims == []
