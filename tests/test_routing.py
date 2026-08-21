from app.harness.routing import RetrievalRouter


def test_router_forces_research_for_explicit_sources_and_freshness() -> None:
    router = RetrievalRouter()

    for message in (
        "检索并引用最近的 agentic RAG 论文",
        "请查一下 PubMed 里的相关证据",
        "What are the latest results? Cite sources.",
    ):
        decision = router.decide(message)
        assert decision.route == "research"
        assert decision.tools_enabled
        assert decision.retrieval_required


def test_router_disables_tools_for_high_confidence_direct_tasks() -> None:
    router = RetrievalRouter()

    for message in (
        "你好",
        "用一句话解释事件溯源是什么",
        "把下面这段话翻译成英文：今天开会",
        "写一个 Python 函数反转字符串",
    ):
        decision = router.decide(message)
        assert decision.route == "direct"
        assert not decision.tools_enabled
        assert not decision.retrieval_required


def test_router_leaves_ambiguous_questions_to_the_agent_and_honors_overrides() -> None:
    router = RetrievalRouter()

    assert router.decide("比较 agentic RAG 的主要架构").route == "auto"
    assert router.decide("解释目前主流的 agent harness").route == "research"
    assert router.decide("解释事件溯源", "always").route == "research"
    assert router.decide("检索最新论文", "never").route == "direct"
