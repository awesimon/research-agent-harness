from app.harness.citations import (
    CITATION_START,
    CitationAnnotationAdded,
    CitationCompiler,
    CitationSource,
    CitationStreamDecoder,
    VisibleTextDelta,
    citable_tool_result,
    citation_marker,
    extract_citations,
)
from app.models import Evidence, SourceLocator, ToolExecutionResult


def sample_evidence(evidence_id: str = "ev_demo") -> Evidence:
    return Evidence(
        id=evidence_id,
        source_type="paper",
        source_object_id=evidence_id,
        title=f"Source {evidence_id}",
        uri=f"https://example.test/{evidence_id}",
        locator=SourceLocator(section="Results", label="Results"),
        excerpt="The system improved retrieval accuracy by 18%.",
        summary="The paper reports an 18% retrieval accuracy improvement.",
        content_hash=f"hash-{evidence_id}",
    )


def sources(*items: Evidence) -> dict[str, CitationSource]:
    return {
        f"turn0block{index}": CitationSource(
            source_id=f"turn0block{index}", evidence=item
        )
        for index, item in enumerate(items)
    }


def visible(operations) -> str:
    return "".join(
        operation.text
        for operation in operations
        if isinstance(operation, VisibleTextDelta)
    )


def test_citable_tool_result_uses_canonical_private_marker() -> None:
    content, mapped = citable_tool_result(
        ToolExecutionResult(content="raw", evidence=[sample_evidence()]),
        tool_invocation_index=2,
    )

    assert f"Citation Marker: {citation_marker('turn2block0')}" in content
    assert mapped["turn2block0"].evidence.id == "ev_demo"


def test_extracts_canonical_marker_and_optional_line_locator() -> None:
    marker = citation_marker("turn0block0", locator="L8-L13")
    text = f"Supported claim. {marker}"

    parsed = extract_citations(text)

    assert parsed[0].source_ids == ("turn0block0",)
    assert parsed[0].locator == "L8-L13"
    assert text[parsed[0].start : parsed[0].end] == marker


def test_compiler_emits_openai_output_text_and_url_annotation() -> None:
    evidence = sample_evidence()
    raw = f"The system improved retrieval accuracy by 18%. {citation_marker('turn0block0')}"

    result = CitationCompiler().compile(raw, sources(evidence))

    assert result.output_text.text == "The system improved retrieval accuracy by 18%."
    assert result.validation.annotation_valid
    assert result.validation.evidence_status == "cited"
    assert result.output_text.annotations[0].model_dump() == {
        "type": "url_citation",
        "start_index": 0,
        "end_index": len("The system improved retrieval accuracy by 18%."),
        "url": evidence.uri,
        "title": evidence.title,
    }
    assert result.citations[0].verification_status == "partial"


def test_multiple_source_marker_emits_one_annotation_per_url() -> None:
    first = sample_evidence("first")
    second = sample_evidence("second")
    raw = f"A replicated result. {citation_marker('turn0block0', 'turn0block1')}"

    result = CitationCompiler().compile(raw, sources(first, second))

    assert result.validation.annotation_valid
    assert result.citations[0].source_ids == ["turn0block0", "turn0block1"]
    assert [item.url for item in result.output_text.annotations] == [first.uri, second.uri]
    assert len({(item.start_index, item.end_index) for item in result.output_text.annotations}) == 1


def test_stream_decoder_handles_every_marker_chunk_boundary() -> None:
    evidence = sample_evidence()
    raw = f"Supported claim. {citation_marker('turn0block0')} Next."
    expected_text = "Supported claim. Next."

    for boundary in range(len(raw) + 1):
        decoder = CitationStreamDecoder(sources(evidence))
        operations = [
            *decoder.feed(raw[:boundary]),
            *decoder.feed(raw[boundary:]),
            *decoder.finish(),
        ]
        assert visible(operations) == expected_text
        annotations = [
            operation
            for operation in operations
            if isinstance(operation, CitationAnnotationAdded)
        ]
        assert len(annotations) == 1
        assert annotations[0].annotation_index == 0
        assert decoder.text == expected_text
        assert decoder.raw_text == raw


def test_annotation_operation_occurs_between_surrounding_text_operations() -> None:
    decoder = CitationStreamDecoder(sources(sample_evidence()))
    operations = decoder.feed(
        f"First claim. {citation_marker('turn0block0')} Second sentence."
    )

    assert [type(item) for item in operations] == [
        VisibleTextDelta,
        CitationAnnotationAdded,
        VisibleTextDelta,
    ]


def test_invalid_source_id_is_suppressed_without_exposing_private_data() -> None:
    raw = f"Claim. {citation_marker('turn9block9')}"
    result = CitationCompiler().compile(raw, sources(sample_evidence()))

    assert CITATION_START not in result.output_text.text
    assert "turn9block9" not in result.output_text.text
    assert result.output_text.annotations == []
    assert not result.validation.annotation_valid
    assert result.validation.invalid_source_ids == ["turn9block9"]


def test_incomplete_private_marker_is_suppressed_at_finish() -> None:
    decoder = CitationStreamDecoder(sources(sample_evidence()))
    operations = [
        *decoder.feed(f"Claim. {CITATION_START}cite"),
        *decoder.finish(),
    ]

    assert visible(operations) == "Claim."
    assert decoder.annotations == []
    assert decoder.malformed_markers == [
        "incomplete private citation marker was suppressed"
    ]


def test_empty_citation_placeholder_is_never_displayed() -> None:
    result = CitationCompiler().compile(
        f"Claim[]. {citation_marker('turn0block0')}", sources(sample_evidence())
    )

    assert "[]" not in result.output_text.text
    assert not result.validation.annotation_valid
    assert result.validation.malformed_markers == [
        "empty citation placeholder was suppressed"
    ]


def test_noncanonical_citation_placeholders_are_never_displayed() -> None:
    source_map = sources(sample_evidence())

    for placeholder in ("cite", "[cite]"):
        raw = f"Claim. {placeholder} {citation_marker('turn0block0')}"
        result = CitationCompiler().compile(raw, source_map)

        assert placeholder not in result.output_text.text
        assert result.output_text.text == "Claim."
        assert not result.validation.annotation_valid
        assert result.validation.malformed_markers == [
            "noncanonical citation placeholder was suppressed"
        ]


def test_bare_cite_detection_is_chunk_safe_and_preserves_normal_words() -> None:
    decoder = CitationStreamDecoder(sources(sample_evidence()))
    operations = [
        *decoder.feed("A frequently cit"),
        *decoder.feed("ed paper. ci"),
        *decoder.feed("te"),
        *decoder.finish(),
    ]

    assert visible(operations) == "A frequently cited paper."
    assert decoder.malformed_markers == [
        "noncanonical citation placeholder was suppressed"
    ]


def test_raw_source_id_is_suppressed_outside_marker() -> None:
    result = CitationCompiler().compile(
        f"Do not expose turn0block0. {citation_marker('turn0block0')}",
        sources(sample_evidence()),
    )

    assert "turn0block0" not in result.output_text.text
    assert not result.validation.annotation_valid
    assert result.validation.raw_source_mentions == ["turn0block0"]


def test_missing_or_unsafe_url_does_not_create_url_annotation() -> None:
    evidence = sample_evidence()
    evidence.uri = "javascript:alert(1)"
    result = CitationCompiler().compile(
        f"Claim. {citation_marker('turn0block0')}", sources(evidence)
    )

    assert result.citations
    assert result.output_text.annotations == []
    assert not result.validation.annotation_valid
    assert "safe HTTP(S)" in result.validation.warnings[-1]


def test_semantic_support_is_not_conflated_with_protocol_validity() -> None:
    evidence = sample_evidence()
    raw = f"The result improved by 81%. {citation_marker('turn0block0')}"

    result = CitationCompiler().compile(raw, sources(evidence))

    assert result.validation.annotation_valid
    assert result.validation.evidence_status == "cited"
    assert result.citations[0].verification_status == "partial"


def test_cordis_stream_contract_is_chunk_invariant_for_malformed_provider_placeholders() -> None:
    source_map = sources(sample_evidence())
    cases = (
        ("AI 重构细胞代谢通路：提出将逆合成规划与生物学约束结合的框架 [()]。", "AI 重构细胞代谢通路：提出将逆合成规划与生物学约束结合的框架。"),
        ("TGEV 刺突蛋白配体 [cite]...", "TGEV 刺突蛋白配体..."),
        ("Claim [].", "Claim."),
        ("Claim. turn0block0", "Claim. "),
    )
    for raw, expected in cases:
        compiled = CitationCompiler().compile(raw, source_map)
        assert compiled.output_text.text == expected
        for boundary in range(len(raw) + 1):
            decoder = CitationStreamDecoder(source_map)
            operations = [
                *decoder.feed(raw[:boundary]),
                *decoder.feed(raw[boundary:]),
                *decoder.finish(),
            ]
            assert visible(operations) == expected
            assert decoder.text == compiled.output_text.text


def test_pubmed_textual_citation_wrapper_is_suppressed_atomically() -> None:
    evidence = sample_evidence("pubmed-41082321")
    evidence.source_type = "pubmed"
    evidence.source_object_id = "41082321"
    evidence.uri = "https://pubmed.ncbi.nlm.nih.gov/41082321/"
    source_map = {
        "turn0block8": CitationSource(source_id="turn0block8", evidence=evidence)
    }
    claim = (
        "Accurate Generation of Conformational Ensembles for Intrinsically "
        "Disordered Proteins with IDPFold（2025，PMID 41082321）——用扩散模型"
        "直接从序列生成固有无序蛋白的构象系综，评估精度优于现有生成式深度学习方法。"
    )
    raw = f"{claim}（cite: turn0block8）"
    compiled = CitationCompiler().compile(raw, source_map)

    assert compiled.output_text.text == claim
    assert compiled.output_text.annotations == []
    assert compiled.citations == []
    assert compiled.validation.malformed_markers == [
        "noncanonical citation placeholder was suppressed"
    ]
    assert compiled.validation.raw_source_mentions == ["turn0block8"]

    for boundary in range(len(raw) + 1):
        decoder = CitationStreamDecoder(source_map)
        operations = [
            *decoder.feed(raw[:boundary]),
            *decoder.feed(raw[boundary:]),
            *decoder.finish(),
        ]
        assert visible(operations) == claim
        assert decoder.text == compiled.output_text.text
        assert decoder.annotations == []


def test_empty_and_multi_source_parenthetical_citation_placeholders_are_chunk_safe() -> None:
    source_map = sources(sample_evidence("first"), sample_evidence("second"))
    cases = (
        ("Claim. (cite: )", "Claim."),
        ("Claim. （cite: ）", "Claim."),
        ("Claim. (cite: turn0block0, turn0block1)", "Claim."),
    )

    for raw, expected in cases:
        compiled = CitationCompiler().compile(raw, source_map)
        assert compiled.output_text.text == expected
        assert compiled.output_text.annotations == []
        for boundary in range(len(raw) + 1):
            decoder = CitationStreamDecoder(source_map)
            operations = [
                *decoder.feed(raw[:boundary]),
                *decoder.feed(raw[boundary:]),
                *decoder.finish(),
            ]
            assert visible(operations) == expected
            assert decoder.text == expected


def test_noncanonical_xml_citation_tag_is_suppressed_without_implicit_citation() -> None:
    source_map = sources(sample_evidence())
    raw = 'Supported claim. <cite source="turn0block0">'
    compiled = CitationCompiler().compile(raw, source_map)

    assert compiled.output_text.text == "Supported claim."
    assert compiled.output_text.annotations == []
    assert compiled.citations == []
    assert compiled.validation.malformed_markers == [
        "noncanonical XML citation tag was suppressed"
    ]
    assert compiled.validation.raw_source_mentions == ["turn0block0"]

    for boundary in range(len(raw) + 1):
        decoder = CitationStreamDecoder(source_map)
        operations = [
            *decoder.feed(raw[:boundary]),
            *decoder.feed(raw[boundary:]),
            *decoder.finish(),
        ]
        assert visible(operations) == "Supported claim."
        assert decoder.text == compiled.output_text.text
        assert decoder.annotations == []
