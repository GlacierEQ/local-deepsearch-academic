from __future__ import annotations

from typing import Any, Dict, List

from langchain_core.prompts import ChatPromptTemplate

from academic_deepsearch.llm import llm_text
from academic_deepsearch.qa.answer import strip_think_tags

REPORT_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are an expert academic writer. Your task is to transform a raw question-and-answer chat log into a formal academic report.
Follow these instructions precisely:
1.  For each 'Question' from the user, rephrase it into a formal, academic-style section heading or a research question. For example, 'what is lstm?' could become 'An Inquiry into Long Short-Term Memory Networks'.
2.  For each 'Answer' from the assistant, rewrite it in a formal, objective, and academic tone, suitable for a research paper. Remove any conversational filler.
3.  Structure the final output as a series of these formal questions and answers. Each question should serve as a subtitle for the answer that follows.
4.  Do not invent any information. Your response must be based *only* on the provided chat log content.
5.  The final output should read like a structured academic document, not a casual conversation.""",
        ),
        (
            "human",
            "Please convert the following chat log into a formal, academic-style Q&A report:\n\n---\n\n{chat_log}",
        ),
    ]
)


def format_chat_as_report(chat_history: List[Dict[str, str]], llm: Any) -> str:
    if not chat_history:
        return "No conversation to report."

    chat_log_string = ""
    for message in chat_history:
        role = "Question" if message.get("role") == "user" else "Answer"
        chat_log_string += f"{role}: {message.get('content')}\n\n---\n\n"

    chain = REPORT_PROMPT | llm
    try:
        response = chain.invoke({"chat_log": chat_log_string})
        return strip_think_tags(llm_text(response))
    except Exception:
        return "Error: Could not format the chat log into a report."
