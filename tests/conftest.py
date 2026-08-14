from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.documents import Document

from academic_deepsearch.models import DEFAULT_PUBLISHERS, Paper, ResearchConfig
from academic_deepsearch.search.mock import create_mock_data
from tests.fakes import FakeEmbeddings, FakeLLM


@pytest.fixture
def mock_papers() -> list[Paper]:
    return create_mock_data()


@pytest.fixture
def publishers() -> list[str]:
    return list(DEFAULT_PUBLISHERS)


@pytest.fixture
def sample_docs() -> list[Document]:
    return [
        Document(
            page_content=f"Abstract about topic {i} with unique tokens {'x' * i}.",
            metadata={
                "url": f"https://example.com/{i}",
                "title": f"Paper {i}",
                "publisher": "IEEE",
            },
        )
        for i in range(6)
    ]


@pytest.fixture
def fake_llm() -> FakeLLM:
    return FakeLLM(default="Yes")


@pytest.fixture
def fake_embeddings() -> FakeEmbeddings:
    return FakeEmbeddings()


@pytest.fixture
def research_config(tmp_path: Path) -> ResearchConfig:
    return ResearchConfig(
        query="machine learning",
        publishers=["IEEE", "ACM"],
        max_results=20,
        checkpoint_dir=str(tmp_path),
        debug=True,
    )
