from app.harness.citations import CitationCompiler
from app.models import Evidence, SourceLocator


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


def test_compiles_server_owned_citation() -> None:
    evidence = sample_evidence()
    result = CitationCompiler().compile(
        "The system improved retrieval accuracy by 18%. [[cite:ev_demo]]",
        {evidence.id: evidence},
    )

    assert result.rendered_answer.endswith("{{cite:cit_001}}")
    assert result.validation.valid
    assert result.citations[0].evidence_ids == ["ev_demo"]
    assert result.citations[0].verification_status == "verified"


def test_rejects_invented_evidence_id() -> None:
    evidence = sample_evidence()
    result = CitationCompiler().compile(
        "A claim. [[cite:ev_invented]]", {evidence.id: evidence}
    )

    assert not result.validation.valid
    assert result.validation.invalid_evidence_ids == ["ev_invented"]
    assert result.citations == []


def test_warns_about_uncited_number_claim() -> None:
    result = CitationCompiler().compile("The measured value was 91%.", {})
    assert result.validation.uncited_factual_claims == ["The measured value was 91%."]


def test_rejects_numeric_claim_that_conflicts_with_cited_evidence() -> None:
    evidence = sample_evidence()
    result = CitationCompiler().compile(
        "The system improved retrieval accuracy by 81%. [[cite:ev_demo]]",
        {evidence.id: evidence},
    )

    assert not result.validation.valid
    assert result.citations[0].verification_status == "unsupported"
    assert any("conflict" in warning for warning in result.validation.warnings)


def test_publication_date_and_uri_are_valid_evidence_metadata() -> None:
    evidence = sample_evidence()
    evidence.published_at = "2020-05-22"
    evidence.uri = "https://example.test/papers/2005.11401"
    result = CitationCompiler().compile(
        "Published in 2020 at https://example.test/papers/2005.11401 "
        "[[cite:ev_demo]]",
        {evidence.id: evidence},
    )

    assert result.validation.valid
    assert result.citations[0].verification_status == "verified"


def test_cited_markdown_block_does_not_flag_year_heading() -> None:
    evidence = sample_evidence()
    evidence.published_at = "2020"
    result = CitationCompiler().compile(
        "## 2020 paper\nThe system improved retrieval accuracy by 18%. "
        "[[cite:ev_demo]]",
        {evidence.id: evidence},
    )

    assert result.validation.valid


def test_exact_source_title_and_uri_recover_omitted_tags() -> None:
    evidence = sample_evidence()
    evidence.published_at = "2020"
    result = CitationCompiler().compile(
        "## 2020 — Agentic Retrieval Systems\n"
        "Record: https://arxiv.org/abs/2601.12345",
        {evidence.id: evidence},
    )

    assert result.validation.valid
    assert len(result.citations) == 2
    assert result.rendered_answer.count("{{cite:") == 2


def test_multiple_citations_on_one_line_validate_independent_numbers() -> None:
    first = sample_evidence("ev_first")
    first.source_object_id = "19870951"
    first.uri = "https://pubmed.ncbi.nlm.nih.gov/19870951/"
    second = sample_evidence("ev_second")
    second.source_object_id = "19871080"
    second.uri = "https://pubmed.ncbi.nlm.nih.gov/19871080/"
    result = CitationCompiler().compile(
        "PMID 19870951 [[cite:ev_first]], PMID 19871080 [[cite:ev_second]]",
        {first.id: first, second.id: second},
    )

    assert result.validation.valid
    assert all(item.verification_status == "verified" for item in result.citations)


def test_numeric_validation_normalizes_thousands_and_magnitude_words() -> None:
    evidence = sample_evidence()
    evidence.excerpt = "The system indexed 44 million records for 1600 users."
    result = CitationCompiler().compile(
        "系统索引了 4,400 万条记录，服务超过 1,600 名用户。 [[cite:ev_demo]]",
        {evidence.id: evidence},
    )

    assert result.validation.valid
    assert result.citations[0].verification_status == "verified"


def test_raw_evidence_ids_are_removed_from_rendered_answer() -> None:
    evidence = sample_evidence()
    result = CitationCompiler().compile(
        "Agentic Retrieval Systems (ev_demo) [[cite:ev_demo]]",
        {evidence.id: evidence},
    )

    assert "ev_demo" not in result.rendered_answer
    assert "{{cite:cit_001}}" in result.rendered_answer


def test_compiles_brace_form_with_trailing_separators_without_leaking_marker() -> None:
    evidence = sample_evidence()
    result = CitationCompiler().compile(
        "A supported claim {{cite:ev_demo,,,,}}.", {evidence.id: evidence}
    )

    assert result.rendered_answer == "A supported claim {{cite:cit_001}}."
    assert result.citations[0].evidence_ids == ["ev_demo"]
    assert "ev_demo" not in result.rendered_answer


def test_valid_citation_numbers_remain_contiguous_after_invalid_marker() -> None:
    evidence = sample_evidence()
    result = CitationCompiler().compile(
        "Unknown [[cite:ev_missing]]. Supported [[cite:ev_demo]].",
        {evidence.id: evidence},
    )

    assert [item.id for item in result.citations] == ["cit_001"]
    assert [item.display_index for item in result.citations] == [1]
    assert "{{cite:cit_001}}" in result.rendered_answer


def test_number_words_and_following_bullet_share_nearby_citation() -> None:
    evidence = sample_evidence()
    evidence.excerpt = "Six models were evaluated and the work was cited 60 times."
    result = CitationCompiler().compile(
        "- Six models were evaluated. [[cite:ev_demo]]\n"
        "- The work was cited 60 times.",
        {evidence.id: evidence},
    )

    assert result.validation.valid


def test_model_identifier_is_not_treated_as_an_uncited_number() -> None:
    result = CitationCompiler().compile("BM25 is a lexical ranking model.", {})
    assert result.validation.uncited_factual_claims == []
