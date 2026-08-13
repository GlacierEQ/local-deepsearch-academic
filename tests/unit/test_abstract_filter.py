from academic_deepsearch.filters.abstracts import MISSING_ABSTRACT_REASON, filter_missing_abstracts
from academic_deepsearch.models import Paper


def test_missing_none_and_blank_snippets_are_discarded():
    papers = [
        Paper(url="ok", title="OK", snippet="An abstract.", publisher="IEEE"),
        Paper(url="none", title="None", snippet=None, publisher="ACM"),
        Paper(url="blank", title="Blank", snippet="   ", publisher="Springer"),
    ]
    kept, discarded = filter_missing_abstracts(papers)
    assert [p.url for p in kept] == ["ok"]
    assert {d.url for d in discarded} == {"none", "blank"}
    assert all(d.reason == MISSING_ABSTRACT_REASON for d in discarded)
