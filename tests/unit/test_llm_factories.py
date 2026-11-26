from academic_deepsearch.llm import create_chat_model, create_embeddings
from academic_deepsearch.models import ResearchConfig
from academic_deepsearch.pipeline.runner import ResearchPipeline
from academic_deepsearch.search.mock import MockSearcher
from tests.fakes import FakeEmbeddings, FakeLLM


def test_create_chat_model_uses_kwargs(monkeypatch):
    captured = {}

    class Dummy:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("langchain_openai.ChatOpenAI", Dummy)
    create_chat_model(ResearchConfig(chat_model="local", llm_base_url="http://x/v1"))
    assert captured["model"] == "local"
    assert captured["base_url"] == "http://x/v1"


def test_create_embeddings_uses_kwargs(monkeypatch):
    captured = {}

    class Dummy:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr("langchain_openai.OpenAIEmbeddings", Dummy)
    create_embeddings(ResearchConfig(embedding_model="e", embed_base_url="http://e/v1"))
    assert captured["model"] == "e"
    assert captured["base_url"] == "http://e/v1"
    assert captured["check_embedding_ctx_length"] is False


def test_pipeline_debug_selects_mock_searcher(tmp_path):
    pipeline = ResearchPipeline(
        ResearchConfig(query="q", debug=True, checkpoint_dir=str(tmp_path)),
        llm=FakeLLM(),
        summarizer=FakeLLM(),
        embeddings=FakeEmbeddings(),
    )
    assert isinstance(pipeline.searcher, MockSearcher)
