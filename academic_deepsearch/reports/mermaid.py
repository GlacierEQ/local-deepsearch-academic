from __future__ import annotations

import base64
from typing import Any, Mapping, Optional

import requests


def generate_mermaid_diagram(state: Mapping[str, Any]) -> str:
    publisher_discards = len(state.get("publisher_discard_log", []))
    no_abstract_discards = len(state.get("unreadable_discard_log", []))
    relevance_discards = len(state.get("relevance_discard_log", []))

    after_relevance = len(state.get("relevant_docs", []))
    after_search_and_filter = after_relevance + relevance_discards
    initial_items_inspected = after_search_and_filter + publisher_discards + no_abstract_discards

    query = str(state.get("query", "N/A")).replace('"', "'")
    journal_counts = state.get("journal_counts", {}) or {}
    publishers = state.get("publishers", [])
    publishers_str = ", ".join(publishers) if publishers else "All"
    journal_counts_str = (
        "\\n".join(f"{journal}: {count}" for journal, count in journal_counts.items())
        if journal_counts
        else "N/A"
    )

    return f"""graph TD;
    A[Start: User Input] --> B(1. Search & Pre-Filter: Inspected {initial_items_inspected} papers);
    B -- Discard (No Abstract): {no_abstract_discards} --> F_abs(Discarded);
    B -- Discard (Publisher Mismatch): {publisher_discards} --> F_pub(Discarded);
    B -- Pass: {after_search_and_filter} --> H[2. Filter by Relevance];

    H -- Pass: {after_relevance} --> I[3. Ready for Analysis];
    H -- Discard (Not Relevant): {relevance_discards} --> F_rel(Discarded);

    subgraph Parameters;
        P1("Query: {query}");
        P2("Publishers Filter: {publishers_str}");
        P3("Final Article Counts by Publisher:\\n{journal_counts_str}");
    end;
    """


def render_mermaid_to_image(mermaid_code: str, timeout: float = 20.0) -> Optional[bytes]:
    try:
        encoded = base64.b64encode(mermaid_code.encode("utf8")).decode("ascii")
        url = f"https://mermaid.ink/img/{encoded}"
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
        return response.content
    except requests.RequestException:
        return None
