from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from langchain_core.documents import Document
from pydantic import BaseModel, Field, field_validator, model_validator

DEFAULT_PUBLISHERS = ["IEEE", "ACM", "Springer", "Elsevier", "Arxiv", "Scholar"]
DEFAULT_LLM_BASE_URL = "http://127.0.0.1:8080/v1"
DEFAULT_API_KEY = "sk-no-key"


class Paper(BaseModel):
    url: str
    title: str
    snippet: Optional[str] = None
    publisher: str = "Unknown"
    pdf_url: Optional[str] = None


class DiscardRecord(BaseModel):
    url: str
    title: str
    reason: str
    publisher: str = "Unknown"


class SearchOutcome(BaseModel):
    papers: List[Paper] = Field(default_factory=list)
    journal_counts: Dict[str, int] = Field(default_factory=dict)
    publisher_discards: List[DiscardRecord] = Field(default_factory=list)
    missing_abstract_discards: List[DiscardRecord] = Field(default_factory=list)


class ResearchConfig(BaseModel):
    query: str = ""
    publishers: List[str] = Field(default_factory=list)
    max_results: int = 100
    llm_base_url: str = Field(
        default_factory=lambda: os.environ.get("LLAMA_CPP_BASE_URL", DEFAULT_LLM_BASE_URL)
    )
    embed_base_url: Optional[str] = Field(
        default_factory=lambda: os.environ.get("LLAMA_CPP_EMBED_BASE_URL") or None
    )
    api_key: str = Field(
        default_factory=lambda: os.environ.get("LLAMA_CPP_API_KEY", DEFAULT_API_KEY)
    )
    chat_model: str = "local"
    summary_model: Optional[str] = None
    embedding_model: str = "local"
    session_id: Optional[str] = None
    checkpoint_dir: Optional[str] = None
    debug: bool = False

    @field_validator("max_results")
    @classmethod
    def _max_results_positive(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("max_results must be greater than 0")
        return value

    @model_validator(mode="after")
    def _normalize_urls(self) -> "ResearchConfig":
        if self.embed_base_url == "":
            self.embed_base_url = None
        return self

    def resolved_embed_url(self) -> str:
        return self.embed_base_url or self.llm_base_url

    def resolved_summary_model(self) -> str:
        return self.summary_model or self.chat_model


class ResearchResult(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    query: str = ""
    publishers: List[str] = Field(default_factory=list)
    relevant_docs: List[Any] = Field(default_factory=list)
    publisher_discard_log: List[DiscardRecord] = Field(default_factory=list)
    relevance_discard_log: List[DiscardRecord] = Field(default_factory=list)
    unreadable_discard_log: List[DiscardRecord] = Field(default_factory=list)
    journal_counts: Dict[str, int] = Field(default_factory=dict)
    raptor_index: Any = None
    final_papers_by_publisher: Dict[str, List[str]] = Field(default_factory=dict)

    def retrieve(self, query: str, k: int = 5) -> List[Document]:
        if self.raptor_index is None:
            return []
        return self.raptor_index.retrieve(query, k=k)

    def as_state(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "publishers": self.publishers,
            "relevant_docs": self.relevant_docs,
            "publisher_discard_log": [r.model_dump() for r in self.publisher_discard_log],
            "relevance_discard_log": [r.model_dump() for r in self.relevance_discard_log],
            "unreadable_discard_log": [r.model_dump() for r in self.unreadable_discard_log],
            "journal_counts": self.journal_counts,
            "raptor_index": self.raptor_index,
            "final_papers_by_publisher": self.final_papers_by_publisher,
        }
