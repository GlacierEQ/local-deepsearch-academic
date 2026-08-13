from __future__ import annotations

import operator
from typing import Annotated, Any, Dict, List, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import BaseMessage


class ResearchState(TypedDict, total=False):
    query: str
    publishers: List[str]
    max_results: int
    final_papers_by_publisher: Dict[str, List[str]]
    journal_counts: Dict[str, int]
    all_search_results: List[Any]
    relevant_docs: List[Document]
    publisher_discard_log: List[Dict[str, str]]
    relevance_discard_log: List[Dict[str, str]]
    unreadable_discard_log: List[Dict[str, str]]
    raptor_index: Any
    conversation_history: Annotated[List[BaseMessage], operator.add]
