from academic_deepsearch.filters.abstracts import filter_missing_abstracts
from academic_deepsearch.filters.publisher import filter_by_publisher
from academic_deepsearch.models import DEFAULT_PUBLISHERS
from academic_deepsearch.search.mock import MockSearcher, create_mock_data


def test_mock_corpus_has_seven_papers_and_one_missing_abstract():
    papers = create_mock_data()
    assert len(papers) == 7
    kept, discarded = filter_missing_abstracts(papers)
    assert len(kept) == 6
    assert discarded[0].title == "Novel Deep Learning Architectures"
    assert discarded[0].reason == "Missing abstract"


def test_mock_corpus_classifies_against_default_publishers():
    papers = create_mock_data()
    with_abs, _ = filter_missing_abstracts(papers)
    kept, discarded, counts = filter_by_publisher(with_abs, DEFAULT_PUBLISHERS)
    assert len(kept) == 6
    assert discarded == []
    assert counts["IEEE"] == 2
    assert counts["ACM"] == 2
    assert counts["Springer"] == 1
    assert counts["Elsevier"] == 1


def test_mock_searcher_empty_publishers_keeps_papers():
    outcome = MockSearcher().search("q", max_results=50, publishers=[])
    assert len(outcome.papers) == 6
    assert outcome.journal_counts == {"Uncategorized": 6}
    assert len(outcome.missing_abstract_discards) == 1


def test_mock_searcher_respects_max_results():
    outcome = MockSearcher().search("q", max_results=2, publishers=["IEEE", "ACM"])
    assert len(outcome.papers) == 2
