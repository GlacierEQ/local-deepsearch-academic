import pytest

from academic_deepsearch.models import ResearchConfig, ResearchResult


def test_max_results_must_be_positive():
    with pytest.raises(ValueError):
        ResearchConfig(max_results=0)


def test_embed_url_falls_back_to_llm_url():
    cfg = ResearchConfig(llm_base_url="http://127.0.0.1:8080/v1", embed_base_url=None)
    assert cfg.resolved_embed_url() == "http://127.0.0.1:8080/v1"
    cfg2 = ResearchConfig(embed_base_url="")
    assert cfg2.resolved_embed_url() == cfg2.llm_base_url


def test_summary_model_defaults_to_chat():
    cfg = ResearchConfig(chat_model="chat-a")
    assert cfg.resolved_summary_model() == "chat-a"
    cfg.summary_model = "sum-b"
    assert cfg.resolved_summary_model() == "sum-b"


def test_result_retrieve_without_index():
    assert ResearchResult().retrieve("q") == []


def test_result_as_state_roundtrip_logs():
    from academic_deepsearch.models import DiscardRecord

    result = ResearchResult(
        query="q",
        publishers=["IEEE"],
        publisher_discard_log=[DiscardRecord(url="u", title="t", reason="r")],
    )
    state = result.as_state()
    assert state["query"] == "q"
    assert state["publisher_discard_log"][0]["url"] == "u"
