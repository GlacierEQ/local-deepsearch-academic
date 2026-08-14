"""Standalone academic deep-search library (no Streamlit)."""

from academic_deepsearch.filters.abstracts import filter_missing_abstracts
from academic_deepsearch.filters.publisher import filter_by_publisher, match_publisher
from academic_deepsearch.filters.relevance import filter_by_relevance
from academic_deepsearch.llm import (
    chat_model_kwargs,
    create_chat_model,
    create_embeddings,
    embeddings_kwargs,
    health_check,
    list_models,
)
from academic_deepsearch.models import (
    DEFAULT_PUBLISHERS,
    DiscardRecord,
    Paper,
    ResearchConfig,
    ResearchResult,
    SearchOutcome,
)
from academic_deepsearch.pipeline.graph import compile_graph
from academic_deepsearch.pipeline.runner import ResearchPipeline
from academic_deepsearch.progress import NullReporter, ProgressReporter
from academic_deepsearch.qa.answer import answer_question, strip_think_tags
from academic_deepsearch.raptor.index import RAPTORIndex
from academic_deepsearch.reports.academic import format_chat_as_report
from academic_deepsearch.reports.mermaid import generate_mermaid_diagram, render_mermaid_to_image
from academic_deepsearch.reports.pdf import generate_bibliography_pdf, generate_pdf_report
from academic_deepsearch.search.mock import MockSearcher, create_mock_data
from academic_deepsearch.search.semantic_scholar import SemanticScholarSearcher

__version__ = "0.1.1"

__all__ = [
    "DEFAULT_PUBLISHERS",
    "DiscardRecord",
    "MockSearcher",
    "NullReporter",
    "Paper",
    "ProgressReporter",
    "RAPTORIndex",
    "ResearchConfig",
    "ResearchPipeline",
    "ResearchResult",
    "SearchOutcome",
    "SemanticScholarSearcher",
    "answer_question",
    "chat_model_kwargs",
    "compile_graph",
    "create_chat_model",
    "create_embeddings",
    "create_mock_data",
    "embeddings_kwargs",
    "filter_by_publisher",
    "filter_by_relevance",
    "filter_missing_abstracts",
    "format_chat_as_report",
    "generate_bibliography_pdf",
    "generate_mermaid_diagram",
    "generate_pdf_report",
    "health_check",
    "list_models",
    "match_publisher",
    "render_mermaid_to_image",
    "strip_think_tags",
]
