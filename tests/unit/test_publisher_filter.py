from academic_deepsearch.filters.publisher import filter_by_publisher, match_publisher
from academic_deepsearch.models import Paper


def test_empty_filter_keeps_all_as_uncategorized():
    papers = [
        Paper(url="u1", title="A", snippet="x", publisher="IEEE Transactions"),
        Paper(url="u2", title="B", snippet="y", publisher="Unknown Venue"),
    ]
    kept, discarded, counts = filter_by_publisher(papers, [])
    assert len(kept) == 2
    assert discarded == []
    assert all(p.publisher == "Uncategorized" for p in kept)
    assert counts == {"Uncategorized": 2}


def test_case_insensitive_substring_match():
    passes, found = match_publisher("ieee transactions on nn", ["IEEE", "ACM"])
    assert passes is True
    assert found == "IEEE"


def test_mismatch_is_rejected():
    passes, found = match_publisher("Nature Communications", ["IEEE"])
    assert passes is False
    assert found == "Nature Communications"


def test_missing_journal_is_rejected_when_filter_set():
    passes, found = match_publisher(None, ["IEEE"])
    assert passes is False
    assert found == "Unknown"


def test_scholar_single_word_journal():
    passes, found = match_publisher("NeurIPS", ["IEEE", "Scholar"])
    assert passes is True
    assert found == "Scholar"


def test_scholar_does_not_apply_to_multi_word_journal():
    passes, found = match_publisher("Some Long Journal", ["Scholar"])
    assert passes is False


def test_filter_by_publisher_writes_discard_log():
    papers = [
        Paper(url="keep", title="K", snippet="a", publisher="ACM Transactions"),
        Paper(url="drop", title="D", snippet="b", publisher="Wiley"),
    ]
    kept, discarded, counts = filter_by_publisher(papers, ["ACM"])
    assert [p.url for p in kept] == ["keep"]
    assert counts == {"ACM": 1}
    assert len(discarded) == 1
    assert discarded[0].reason == "Publisher does not match filter"
    assert discarded[0].url == "drop"
