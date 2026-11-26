from __future__ import annotations

import hashlib
from typing import Any, Iterable, List, Sequence

from langchain_core.embeddings import Embeddings
from langchain_core.runnables import Runnable

from academic_deepsearch.models import Paper, SearchOutcome
from academic_deepsearch.progress import ProgressReporter


class FakeMessage:
    def __init__(self, content: str) -> None:
        self.content = content


class FakeLLM(Runnable):
    def __init__(self, replies: Sequence[str] | None = None, default: str = "Yes") -> None:
        self.replies = list(replies or [])
        self.default = default
        self.prompts: list[Any] = []

    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> FakeMessage:
        self.prompts.append(input)
        if self.replies:
            return FakeMessage(self.replies.pop(0))
        return FakeMessage(self.default)


class FailingLLM(Runnable):
    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> FakeMessage:
        raise RuntimeError("boom")


class FakeEmbeddings(Embeddings):
    def __init__(self, dim: int = 16) -> None:
        self.dim = dim

    def _vec(self, text: str) -> List[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        values = []
        for i in range(self.dim):
            values.append((digest[i % len(digest)] / 255.0) + (i * 0.001))
        return values

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._vec(text) for text in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._vec(text)


class FakeSearcher:
    def __init__(
        self,
        papers: Iterable[Paper] | None = None,
        outcome: SearchOutcome | None = None,
        error: Exception | None = None,
    ) -> None:
        self.papers = list(papers or [])
        self.outcome = outcome
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def search(
        self,
        query: str,
        max_results: int,
        publishers: Sequence[str],
        reporter: ProgressReporter | None = None,
    ) -> SearchOutcome:
        self.calls.append(
            {
                "query": query,
                "max_results": max_results,
                "publishers": list(publishers),
            }
        )
        if self.error:
            raise self.error
        if self.outcome is not None:
            return self.outcome
        return SearchOutcome(papers=self.papers[:max_results])
