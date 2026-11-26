from __future__ import annotations

import re
from typing import Any, Iterable, List, Sequence

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from academic_deepsearch.llm import llm_text

THINK_TAG_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)

QA_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an AI research assistant. Answer the user's question based *only* "
            "on the following context from academic papers:\n\n{context}\n\n"
            "If the answer is not found in the context, clearly state that. "
            "Do not use any outside knowledge.",
        ),
        ("human", "{question}"),
    ]
)


def strip_think_tags(text: str) -> str:
    return THINK_TAG_RE.sub("", text).strip()


def collect_source_urls(docs: Iterable[Document]) -> List[str]:
    urls: set[str] = set()
    for doc in docs:
        if "url" in doc.metadata:
            urls.add(doc.metadata["url"])
        for source in doc.metadata.get("sources", []):
            urls.add(source)
    return sorted(urls)


def answer_question(
    question: str,
    llm: Any,
    retrieved_docs: Sequence[Document],
) -> str:
    context = "\n\n---\n\n".join(doc.page_content for doc in retrieved_docs)
    chain = QA_PROMPT | llm
    try:
        response = chain.invoke({"context": context, "question": question})
        return strip_think_tags(llm_text(response))
    except Exception as exc:
        return f"Error generating answer: {exc}"
