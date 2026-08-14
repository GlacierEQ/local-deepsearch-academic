from langchain_core.documents import Document

from academic_deepsearch.qa.answer import answer_question, collect_source_urls
from tests.fakes import FailingLLM, FakeLLM


def test_answer_strips_think_and_uses_context():
    docs = [Document(page_content="LSTM is a recurrent net.", metadata={"url": "http://a"})]
    llm = FakeLLM(replies=["<think>scratch</think>An LSTM is a recurrent network."])
    answer = answer_question("what is lstm?", llm, docs)
    assert answer == "An LSTM is a recurrent network."
    assert "LSTM is a recurrent net." in str(llm.prompts[0])


def test_answer_error_path():
    assert "Error generating answer" in answer_question("q", FailingLLM(), [])


def test_collect_source_urls():
    docs = [
        Document(page_content="a", metadata={"url": "http://a"}),
        Document(page_content="b", metadata={"sources": ["http://b", "http://a"]}),
    ]
    assert collect_source_urls(docs) == ["http://a", "http://b"]
