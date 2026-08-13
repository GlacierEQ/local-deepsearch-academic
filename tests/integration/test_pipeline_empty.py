from pathlib import Path

from academic_deepsearch.models import ResearchConfig, SearchOutcome
from academic_deepsearch.pipeline.runner import ResearchPipeline
from academic_deepsearch.progress import RecordingReporter
from tests.fakes import FakeEmbeddings, FakeLLM, FakeSearcher


def test_empty_search_does_not_crash(tmp_path: Path):
    reporter = RecordingReporter()
    pipeline = ResearchPipeline(
        ResearchConfig(query="nothing", checkpoint_dir=str(tmp_path)),
        searcher=FakeSearcher(outcome=SearchOutcome()),
        llm=FakeLLM(),
        summarizer=FakeLLM(),
        embeddings=FakeEmbeddings(),
        reporter=reporter,
    )
    result = pipeline.run()
    assert result.raptor_index is None
    assert result.relevant_docs == []
    assert any("No relevant documents" in msg for msg in reporter.errors)


def test_searcher_exception_is_not_swallowed_by_empty_searcher():
    """A searcher that raises is a programming error; the Semantic Scholar
    adapter catches API errors. FakeSearcher raising should surface."""
    pipeline = ResearchPipeline(
        ResearchConfig(query="q"),
        searcher=FakeSearcher(error=RuntimeError("down")),
        llm=FakeLLM(),
        summarizer=FakeLLM(),
        embeddings=FakeEmbeddings(),
    )
    try:
        pipeline.run()
        raised = False
    except RuntimeError:
        raised = True
    assert raised
