from __future__ import annotations

import os
from typing import Any, Optional
from uuid import uuid4

from academic_deepsearch.llm import create_chat_model, create_embeddings
from academic_deepsearch.models import DiscardRecord, ResearchConfig, ResearchResult
from academic_deepsearch.pipeline.context import PipelineContext
from academic_deepsearch.pipeline.graph import compile_graph
from academic_deepsearch.progress import NullReporter, ProgressReporter
from academic_deepsearch.search.mock import MockSearcher
from academic_deepsearch.search.semantic_scholar import SemanticScholarSearcher


def _records(raw: list | None) -> list[DiscardRecord]:
    result: list[DiscardRecord] = []
    for item in raw or []:
        if isinstance(item, DiscardRecord):
            result.append(item)
        elif isinstance(item, dict):
            result.append(DiscardRecord.model_validate(item))
    return result


class ResearchPipeline:
    def __init__(
        self,
        config: ResearchConfig,
        searcher: Any | None = None,
        llm: Any | None = None,
        embeddings: Any | None = None,
        summarizer: Any | None = None,
        reporter: ProgressReporter | None = None,
        session_id: Optional[str] = None,
    ) -> None:
        self.config = config
        self.reporter = reporter or NullReporter()
        self.session_id = session_id or config.session_id or str(uuid4())
        if searcher is not None:
            self.searcher = searcher
        elif config.debug:
            self.searcher = MockSearcher()
        else:
            self.searcher = SemanticScholarSearcher()
        self.llm = llm if llm is not None else create_chat_model(config)
        self.summarizer = (
            summarizer
            if summarizer is not None
            else create_chat_model(config, model_name=config.resolved_summary_model())
        )
        self.embeddings = embeddings if embeddings is not None else create_embeddings(config)
        checkpoint_dir = config.checkpoint_dir
        checkpoint_path = None
        if checkpoint_dir:
            os.makedirs(checkpoint_dir, exist_ok=True)
            checkpoint_path = os.path.join(checkpoint_dir, f"checkpoint_{self.session_id}.json")
        self._ctx = PipelineContext(
            config=config,
            searcher=self.searcher,
            llm=self.llm,
            summarizer=self.summarizer,
            embeddings=self.embeddings,
            reporter=self.reporter,
            session_id=self.session_id,
            checkpoint_path=checkpoint_path,
        )

    def run(self) -> ResearchResult:
        graph = compile_graph(self._ctx)
        final = graph.invoke(
            {
                "query": self.config.query,
                "publishers": self.config.publishers,
                "max_results": self.config.max_results,
                "conversation_history": [],
            }
        )
        return ResearchResult(
            query=final.get("query", self.config.query),
            publishers=final.get("publishers", self.config.publishers),
            relevant_docs=final.get("relevant_docs") or [],
            publisher_discard_log=_records(final.get("publisher_discard_log")),
            relevance_discard_log=_records(final.get("relevance_discard_log")),
            unreadable_discard_log=_records(final.get("unreadable_discard_log")),
            journal_counts=final.get("journal_counts") or {},
            raptor_index=final.get("raptor_index"),
            final_papers_by_publisher=final.get("final_papers_by_publisher") or {},
        )
