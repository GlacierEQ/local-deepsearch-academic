from pathlib import Path

from academic_deepsearch.models import DEFAULT_PUBLISHERS, ResearchConfig
from academic_deepsearch.pipeline.runner import ResearchPipeline
from academic_deepsearch.search.mock import MockSearcher
from tests.fakes import FakeEmbeddings, FakeLLM


def test_full_pipeline_with_mock_searcher(tmp_path: Path):
    config = ResearchConfig(
        query="machine learning",
        publishers=DEFAULT_PUBLISHERS,
        max_results=50,
        checkpoint_dir=str(tmp_path),
        debug=True,
    )
    pipeline = ResearchPipeline(
        config,
        searcher=MockSearcher(),
        llm=FakeLLM(default="Yes"),
        summarizer=FakeLLM(default="cluster summary"),
        embeddings=FakeEmbeddings(),
    )
    result = pipeline.run()
    assert len(result.relevant_docs) == 6
    assert len(result.unreadable_discard_log) == 1
    assert result.unreadable_discard_log[0].reason == "Missing abstract"
    assert result.relevance_discard_log == []
    assert result.raptor_index is not None
    assert result.retrieve("LSTM")
    assert result.journal_counts["IEEE"] == 2
    assert set(result.final_papers_by_publisher) >= {"IEEE", "ACM"}


def test_pipeline_discards_irrelevant(tmp_path: Path):
    config = ResearchConfig(query="q", publishers=DEFAULT_PUBLISHERS, checkpoint_dir=str(tmp_path))
    pipeline = ResearchPipeline(
        config,
        searcher=MockSearcher(),
        llm=FakeLLM(default="No"),
        summarizer=FakeLLM(default="s"),
        embeddings=FakeEmbeddings(),
    )
    result = pipeline.run()
    assert result.relevant_docs == []
    assert result.raptor_index is None
    assert len(result.relevance_discard_log) == 6
