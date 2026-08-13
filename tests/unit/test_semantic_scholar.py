from types import SimpleNamespace

from academic_deepsearch.search.semantic_scholar import SemanticScholarSearcher


class FakeResults(list):
    total = 3


def _paper(url, title, abstract, journal=None):
    return SimpleNamespace(
        url=url,
        title=title,
        abstract=abstract,
        journal=SimpleNamespace(name=journal) if journal is not None else None,
    )


def test_searcher_filters_and_logs_missing_journal():
    results = FakeResults(
        [
            _paper("http://a", "A", "abs A", "IEEE Transactions"),
            _paper("http://b", "B", None, "IEEE"),
            _paper("http://c", "C", "abs C", None),
            _paper("http://a", "dup", "ignored", "IEEE"),
        ]
    )
    client = SimpleNamespace(search_paper=lambda query, bulk=True: results)
    outcome = SemanticScholarSearcher(client=client).search(
        "q", max_results=10, publishers=["IEEE"]
    )
    assert [p.url for p in outcome.papers] == ["http://a"]
    assert outcome.missing_abstract_discards[0].reason == "Missing abstract"
    assert outcome.publisher_discards[0].url == "http://c"
    assert outcome.publisher_discards[0].publisher == "Unknown"


def test_searcher_client_failure_returns_empty():
    class Boom:
        def search_paper(self, query, bulk=True):
            raise RuntimeError("api down")

    outcome = SemanticScholarSearcher(client=Boom()).search("q", 5, ["IEEE"])
    assert outcome.papers == []


def test_searcher_respects_max_results():
    papers = [_paper(f"http://{i}", f"T{i}", "abs", "IEEE") for i in range(20)]
    results = FakeResults(papers)
    results.total = 20
    client = SimpleNamespace(search_paper=lambda query, bulk=True: results)
    outcome = SemanticScholarSearcher(client=client).search("q", max_results=5, publishers=["IEEE"])
    assert len(outcome.papers) == 5
