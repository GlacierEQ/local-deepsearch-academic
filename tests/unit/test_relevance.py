from academic_deepsearch.filters.relevance import filter_by_relevance, is_relevant_answer
from academic_deepsearch.models import Paper
from tests.fakes import FailingLLM, FakeLLM


def test_is_relevant_answer_variants():
    assert is_relevant_answer("Yes")
    assert is_relevant_answer("yes.")
    assert is_relevant_answer("YES\nextra")
    assert not is_relevant_answer("No")
    assert not is_relevant_answer("Maybe")
    assert not is_relevant_answer("")


def test_filter_keeps_yes_and_discards_no():
    papers = [
        Paper(url="y", title="Y", snippet="keep me", publisher="IEEE"),
        Paper(url="n", title="N", snippet="drop me", publisher="ACM"),
    ]
    llm = FakeLLM(replies=["Yes", "No"])
    docs, discarded = filter_by_relevance(papers, "q", llm)
    assert len(docs) == 1
    assert docs[0].metadata["url"] == "y"
    assert discarded[0].reason == "Not relevant to query"
    assert discarded[0].url == "n"


def test_empty_abstract_is_skipped():
    papers = [Paper(url="e", title="E", snippet="", publisher="IEEE")]
    docs, discarded = filter_by_relevance(papers, "q", FakeLLM())
    assert docs == []
    assert discarded == []


def test_empty_input_returns_empty():
    docs, discarded = filter_by_relevance([], "q", FakeLLM())
    assert docs == []
    assert discarded == []


def test_llm_failure_is_logged():
    papers = [Paper(url="f", title="F", snippet="text", publisher="IEEE")]
    docs, discarded = filter_by_relevance(papers, "q", FailingLLM())
    assert docs == []
    assert discarded[0].reason == "LLM relevance check failed"
