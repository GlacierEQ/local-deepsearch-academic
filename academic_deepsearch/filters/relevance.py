from __future__ import annotations

from typing import Any, Callable, List, Sequence, Tuple

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from academic_deepsearch.llm import llm_text
from academic_deepsearch.models import DiscardRecord, Paper
from academic_deepsearch.progress import NullReporter, ProgressReporter

RELEVANCE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Analyze the abstract of the provided academic paper. Based SOLELY on this text, "
            "determine if the paper's primary focus is relevant to the query: '{query}'. "
            "Respond with only 'Yes' or 'No'.",
        ),
        ("human", "Paper abstract:\n\n{content}"),
    ]
)


def is_relevant_answer(answer: str) -> bool:
    return answer.strip().lower().startswith("yes")


def filter_by_relevance(
    papers: Sequence[Paper],
    query: str,
    llm: Any,
    reporter: ProgressReporter | None = None,
    invoke: Callable[..., Any] | None = None,
) -> Tuple[List[Document], List[DiscardRecord]]:
    reporter = reporter or NullReporter()
    relevant_docs: List[Document] = []
    discarded: List[DiscardRecord] = []
    if not papers:
        reporter.warn("No documents to check for relevance.")
        return relevant_docs, discarded

    chain = invoke or (RELEVANCE_PROMPT | llm)
    total = len(papers)
    for i, paper in enumerate(papers):
        reporter.progress((i + 1) / total, f"Checking paper {i + 1}/{total} for relevance...")
        abstract = (paper.snippet or "").strip()
        if not abstract:
            continue
        try:
            response = chain.invoke({"query": query, "content": abstract})
            answer_text = llm_text(response)
            if is_relevant_answer(answer_text):
                relevant_docs.append(
                    Document(
                        page_content=abstract,
                        metadata={
                            "url": paper.url,
                            "title": paper.title,
                            "publisher": paper.publisher or "N/A",
                        },
                    )
                )
            else:
                discarded.append(
                    DiscardRecord(
                        url=paper.url,
                        title=paper.title or "N/A",
                        reason="Not relevant to query",
                        publisher=paper.publisher or "N/A",
                    )
                )
        except Exception:
            discarded.append(
                DiscardRecord(
                    url=paper.url,
                    title=paper.title or "N/A",
                    reason="LLM relevance check failed",
                    publisher=paper.publisher or "N/A",
                )
            )
    return relevant_docs, discarded
