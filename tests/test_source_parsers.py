import asyncio

import httpx

from app.tools.arxiv import ArxivSearchTool
from app.tools.ncbi import PubMedSearchTool
from app.tools.openalex import OpenAlexSearchInput, OpenAlexSearchTool


ARXIV_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>https://arxiv.org/abs/2601.01234v1</id>
    <updated>2026-01-03T00:00:00Z</updated>
    <published>2026-01-02T00:00:00Z</published>
    <title>  Reliable Agent Harnesses </title>
    <summary> We evaluate durable execution and citation quality. </summary>
    <author><name>Ada Researcher</name></author>
    <category term="cs.AI" />
    <arxiv:doi>10.1000/example</arxiv:doi>
  </entry>
</feed>
"""

ARXIV_HTML = """
<ol>
  <li class="arxiv-result">
    <p class="list-title is-inline-block"><a href="https://arxiv.org/abs/2005.11401v4">arXiv:2005.11401v4</a></p>
    <p class="title is-5 mathjax">Retrieval-Augmented Generation</p>
    <p class="authors"><a>Patrick Lewis</a><a>Ethan Perez</a></p>
    <span class="abstract-full has-text-grey-dark mathjax">A grounded generation method. △ Less</span>
    <p class="is-size-7"><span>Submitted</span> 22 May, 2020;</p>
  </li>
</ol>
"""


PUBMED_XML = """<?xml version="1.0"?>
<PubmedArticleSet>
  <PubmedArticle>
    <MedlineCitation>
      <PMID>12345678</PMID>
      <Article>
        <ArticleTitle>Clinical retrieval evaluation</ArticleTitle>
        <Abstract><AbstractText Label="RESULTS">Accuracy reached 91 percent.</AbstractText></Abstract>
        <AuthorList><Author><ForeName>Lin</ForeName><LastName>Chen</LastName></Author></AuthorList>
        <Journal><Title>Journal of Retrieval</Title><JournalIssue><PubDate><Year>2026</Year></PubDate></JournalIssue></Journal>
      </Article>
    </MedlineCitation>
    <PubmedData><ArticleIdList><ArticleId IdType="doi">10.1000/pubmed</ArticleId></ArticleIdList></PubmedData>
  </PubmedArticle>
</PubmedArticleSet>
"""


def test_arxiv_atom_parser() -> None:
    items = ArxivSearchTool._parse(ARXIV_XML)
    assert len(items) == 1
    assert items[0].title == "Reliable Agent Harnesses"
    assert items[0].metadata["authors"] == ["Ada Researcher"]
    assert items[0].id.startswith("ev_")


def test_arxiv_html_fallback_parser() -> None:
    items = ArxivSearchTool._parse_search_html(ARXIV_HTML)
    assert len(items) == 1
    assert items[0].source_object_id == "2005.11401v4"
    assert items[0].published_at == "2020-05-22"
    assert items[0].metadata["authors"] == ["Patrick Lewis", "Ethan Perez"]
    assert items[0].excerpt == "A grounded generation method."


def test_pubmed_xml_parser() -> None:
    items = PubMedSearchTool._parse(PUBMED_XML)
    assert len(items) == 1
    assert items[0].source_object_id == "12345678"
    assert items[0].published_at == "2026"
    assert items[0].metadata["doi"] == "10.1000/pubmed"


def test_pubmed_publication_key_orders_medline_years() -> None:
    early = PubMedSearchTool._parse(PUBMED_XML)[0]
    early.published_at = "1940 Feb"
    recent = early.model_copy(update={"published_at": "2026"})

    assert sorted([recent, early], key=PubMedSearchTool._publication_key) == [
        early,
        recent,
    ]


def test_openalex_parser_reconstructs_abstract() -> None:
    records = [
        {
            "id": "https://openalex.org/W123",
            "display_name": "Grounded Agents",
            "publication_date": "2025-03-04",
            "abstract_inverted_index": {
                "Agents": [1],
                "Grounded": [0],
                "retrieve": [2],
                "evidence.": [3],
            },
            "primary_location": {"landing_page_url": "https://example.test/paper"},
            "ids": {"doi": "https://doi.org/10.1000/grounded"},
            "authorships": [
                {
                    "author": {"display_name": "Ada Researcher"},
                    "institutions": [
                        {
                            "id": "https://openalex.org/I123",
                            "display_name": "Bloomage Biotechnology",
                            "ror": "https://ror.org/example",
                            "country_code": "CN",
                            "type": "company",
                        }
                    ],
                    "raw_affiliation_strings": [
                        "Department of R&D, Bloomage Biotechnology Co., Ltd., Jinan, China"
                    ],
                    "affiliations": [
                        {
                            "raw_affiliation_string": (
                                "Department of R&D, Bloomage Biotechnology Co., Ltd., Jinan, China"
                            )
                        }
                    ],
                }
            ],
            "cited_by_count": 42,
            "type": "article",
        }
    ]
    items = OpenAlexSearchTool._parse(
        records,
        affiliation_terms=["Bloomage Biotechnology"],
    )
    assert len(items) == 1
    assert items[0].excerpt == "Grounded Agents retrieve evidence."
    assert items[0].metadata["authors"] == ["Ada Researcher"]
    assert items[0].metadata["cited_by_count"] == 42
    assert items[0].metadata["institutions"] == ["Bloomage Biotechnology"]
    assert items[0].metadata["institution_ids"] == ["https://openalex.org/I123"]
    assert items[0].metadata["matched_affiliations"] == [
        "Department of R&D, Bloomage Biotechnology Co., Ltd., Jinan, China",
        "Bloomage Biotechnology",
    ]
    assert items[0].metadata["authorships"][0]["raw_affiliations"] == [
        "Department of R&D, Bloomage Biotechnology Co., Ltd., Jinan, China"
    ]


def test_openalex_company_search_uses_affiliation_filter_and_returns_metadata() -> None:
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/institutions":
            return httpx.Response(
                200,
                json={"meta": {"count": 0}, "results": []},
                request=request,
            )
        assert request.url.path == "/works"
        return httpx.Response(
            200,
            json={
                "meta": {"count": 164},
                "results": [
                    {
                        "id": "https://openalex.org/W4362506426",
                        "display_name": "Hyaluronic acid liposomes for skin penetration",
                        "publication_date": "2023-05-01",
                        "abstract_inverted_index": {
                            "Skin": [0],
                            "delivery": [1],
                            "study.": [2],
                        },
                        "primary_location": {
                            "landing_page_url": "https://example.test/bloomage-paper"
                        },
                        "ids": {"doi": "https://doi.org/10.1000/bloomage"},
                        "authorships": [
                            {
                                "author": {"display_name": "X. Guo"},
                                "institutions": [],
                                "raw_affiliation_strings": [
                                    "Bloomage Biotechnology Corporation Limited, Jinan, China"
                                ],
                            }
                        ],
                        "cited_by_count": 12,
                        "type": "article",
                    }
                ],
            },
            request=request,
        )

    async def scenario():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        tool = OpenAlexSearchTool("test@example.com", client=client)
        result = await tool(
            OpenAlexSearchInput(
                query="",
                institution="Bloomage Biotechnology",
                max_results=5,
            )
        )
        await client.aclose()
        return result

    result = asyncio.run(scenario())
    works_request = requests[-1]
    assert "search" not in works_request.url.params
    assert works_request.url.params["filter"] == (
        "raw_affiliation_strings.search:Bloomage Biotechnology"
    )
    assert result.metadata["affiliation_filter_type"] == "raw_affiliation"
    assert result.metadata["openalex_match_count"] == 164
    assert result.evidence[0].metadata["retrieval_match_count"] == 164
    assert result.evidence[0].metadata["matched_affiliations"] == [
        "Bloomage Biotechnology Corporation Limited, Jinan, China"
    ]
    assert "MATCHED_AFFILIATIONS: Bloomage Biotechnology Corporation Limited" in result.content
    assert "not a publisher-name keyword search" in result.content


def test_openalex_bilingual_affiliation_prefers_scholarly_latin_name() -> None:
    assert OpenAlexSearchTool._raw_affiliation_query(
        "Bloomage Biotechnology（华熙生物）"
    ) == "Bloomage Biotechnology"
    assert OpenAlexSearchTool._raw_affiliation_query(
        "华熙生物（Bloomage Biotechnology）"
    ) == "Bloomage Biotechnology"
