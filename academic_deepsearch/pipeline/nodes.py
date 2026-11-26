from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable, Dict
from uuid import uuid4

from academic_deepsearch.filters.relevance import filter_by_relevance
from academic_deepsearch.models import DiscardRecord, Paper
from academic_deepsearch.pipeline.context import PipelineContext
from academic_deepsearch.pipeline.state import ResearchState
from academic_deepsearch.raptor.index import RAPTORIndex


def _dump_records(records: list[DiscardRecord]) -> list[dict[str, str]]:
    return [record.model_dump() for record in records]


def _as_papers(raw_items: list[Any]) -> list[Paper]:
    papers: list[Paper] = []
    for item in raw_items:
        if isinstance(item, Paper):
            papers.append(item)
        elif isinstance(item, dict):
            papers.append(Paper.model_validate(item))
    return papers


def make_nodes(ctx: PipelineContext) -> Dict[str, Callable[[ResearchState], ResearchState]]:
    def start_search_node(state: ResearchState) -> ResearchState:
        ctx.reporter.write("Starting research process...")
        return {
            "publisher_discard_log": [],
            "relevance_discard_log": [],
            "unreadable_discard_log": [],
            "final_papers_by_publisher": {},
            "journal_counts": {},
        }

    def semantic_scholar_search_node(state: ResearchState) -> ResearchState:
        outcome = ctx.searcher.search(
            query=state.get("query", ctx.config.query),
            max_results=state.get("max_results", ctx.config.max_results),
            publishers=state.get("publishers", ctx.config.publishers),
            reporter=ctx.reporter,
        )
        return {
            "all_search_results": [paper.model_dump() for paper in outcome.papers],
            "journal_counts": outcome.journal_counts,
            "publisher_discard_log": _dump_records(outcome.publisher_discards),
            "unreadable_discard_log": _dump_records(outcome.missing_abstract_discards),
        }

    def filter_by_relevance_node(state: ResearchState) -> ResearchState:
        ctx.reporter.write("Stage 2: Filtering by content relevance using LLM...")
        papers = _as_papers(state.get("all_search_results") or [])
        docs, discarded = filter_by_relevance(
            papers,
            query=state.get("query", ctx.config.query),
            llm=ctx.llm,
            reporter=ctx.reporter,
        )
        ctx.reporter.info(f"Discarded {len(discarded)} papers based on LLM relevance check.")
        ctx.reporter.info(f"{len(docs)} papers deemed relevant and kept for indexing.")
        return {
            "relevant_docs": docs,
            "relevance_discard_log": _dump_records(discarded),
        }

    def build_raptor_index_node(state: ResearchState) -> ResearchState:
        ctx.reporter.write("Stage 3: Building RAPTOR index... This may take some time.")
        relevant_docs = state.get("relevant_docs") or []
        if not relevant_docs:
            ctx.reporter.error("No relevant documents found to build the index.")
            return {"raptor_index": None, "final_papers_by_publisher": {}}

        session_id = ctx.session_id or str(uuid4())
        raptor_index = RAPTORIndex(
            llm=ctx.summarizer,
            embeddings_model=ctx.embeddings,
            session_id=session_id,
            checkpoint_path=ctx.checkpoint_path,
            reporter=ctx.reporter,
        )
        raptor_index.add_documents(relevant_docs)

        final_papers_by_publisher: dict[str, list[str]] = defaultdict(list)
        kept_urls = {doc.metadata.get("url") for doc in relevant_docs if doc.metadata.get("url")}
        for url in kept_urls:
            publisher = next(
                (
                    doc.metadata.get("publisher", "Unknown")
                    for doc in relevant_docs
                    if doc.metadata.get("url") == url
                ),
                "Unknown",
            )
            final_papers_by_publisher[publisher].append(url)

        ctx.reporter.info("Research and indexing complete! You can now ask questions.")
        return {
            "raptor_index": raptor_index,
            "final_papers_by_publisher": dict(final_papers_by_publisher),
        }

    return {
        "start_search": start_search_node,
        "semantic_scholar_search": semantic_scholar_search_node,
        "filter_by_relevance": filter_by_relevance_node,
        "build_raptor_index": build_raptor_index_node,
    }
