from pathlib import Path

from langchain_core.documents import Document

from academic_deepsearch.progress import RecordingReporter
from academic_deepsearch.raptor.checkpoint import load_checkpoint, save_checkpoint
from academic_deepsearch.raptor.index import RAPTORIndex
from tests.fakes import FakeEmbeddings, FakeLLM


def _docs(n: int) -> list[Document]:
    return [
        Document(
            page_content=f"Document number {i} discusses method {i} in detail.",
            metadata={"url": f"https://ex/{i}", "title": f"D{i}"},
        )
        for i in range(n)
    ]


def test_retrieve_empty_index():
    index = RAPTORIndex(FakeLLM(), FakeEmbeddings(), session_id="s", checkpoint_path="unused.json")
    assert index.retrieve("q") == []


def test_tree_build_six_docs_collapses_to_root(tmp_path: Path):
    checkpoint = tmp_path / "ck.json"
    index = RAPTORIndex(
        FakeLLM(default="summary text"),
        FakeEmbeddings(),
        session_id="s",
        checkpoint_path=str(checkpoint),
    )
    index.add_documents(_docs(6))
    assert str(0) in index.tree
    assert len(index.tree["0"]) == 6
    last = max(int(k) for k in index.tree)
    assert len(index.tree[str(last)]) == 1
    assert index.vector_store is not None
    assert not checkpoint.exists()
    hits = index.retrieve("method", k=3)
    assert 0 < len(hits) <= 3


def test_retriever_adapter(tmp_path: Path):
    index = RAPTORIndex(
        FakeLLM(default="summary"),
        FakeEmbeddings(),
        session_id="s",
        checkpoint_path=str(tmp_path / "c.json"),
    )
    index.add_documents(_docs(3))
    docs = index.as_retriever().invoke("Document")
    assert docs


def test_checkpoint_resume_does_not_duplicate_level0(tmp_path: Path):
    path = str(tmp_path / "c.json")
    docs = _docs(3)
    nodes = {f"0_{i}": docs[i] for i in range(3)}
    save_checkpoint(path, 0, {"0": ["0_0", "0_1", "0_2"]}, nodes)
    index = RAPTORIndex(
        FakeLLM(default="summary"),
        FakeEmbeddings(),
        session_id="s",
        checkpoint_path=path,
    )
    index.add_documents(_docs(3))
    assert index.tree["0"] == ["0_0", "0_1", "0_2"]


def test_corrupt_checkpoint_starts_over(tmp_path: Path):
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    reporter = RecordingReporter()
    level, tree, nodes = load_checkpoint(str(path), reporter)
    assert level == 0
    assert tree == {}
    assert nodes == {}
    assert reporter.warnings


def test_missing_checkpoint_starts_at_zero(tmp_path: Path):
    level, tree, nodes = load_checkpoint(str(tmp_path / "nope.json"))
    assert (level, tree, nodes) == (0, {}, {})
