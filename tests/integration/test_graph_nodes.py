from pathlib import Path

from academic_deepsearch.models import Paper, ResearchConfig
from academic_deepsearch.pipeline.context import PipelineContext
from academic_deepsearch.pipeline.graph import compile_graph
from academic_deepsearch.progress import NullReporter
from tests.fakes import FakeEmbeddings, FakeLLM, FakeSearcher


def test_compiled_graph_invoke(tmp_path: Path):
    papers = [
        Paper(url="http://p", title="P", snippet="abstract about clustering", publisher="IEEE")
    ]
    ctx = PipelineContext(
        config=ResearchConfig(query="clustering", publishers=["IEEE"]),
        searcher=FakeSearcher(papers=papers),
        llm=FakeLLM(default="Yes"),
        summarizer=FakeLLM(default="summary"),
        embeddings=FakeEmbeddings(),
        reporter=NullReporter(),
        session_id="test",
        checkpoint_path=str(tmp_path / "c.json"),
    )
    graph = compile_graph(ctx)
    final = graph.invoke(
        {
            "query": "clustering",
            "publishers": ["IEEE"],
            "max_results": 10,
            "conversation_history": [],
        }
    )
    assert len(final["relevant_docs"]) == 1
    assert final["raptor_index"] is not None
