from academic_deepsearch.reports.mermaid import generate_mermaid_diagram


def test_mermaid_counts_and_sanitization():
    state = {
        "query": 'air "quality"',
        "publishers": ["IEEE"],
        "relevant_docs": [1, 2],
        "relevance_discard_log": [1],
        "publisher_discard_log": [1, 2, 3],
        "unreadable_discard_log": [1],
        "journal_counts": {"IEEE": 2},
    }
    diagram = generate_mermaid_diagram(state)
    assert "Inspected 7 papers" in diagram
    assert "Discard (No Abstract): 1" in diagram
    assert "Discard (Publisher Mismatch): 3" in diagram
    assert "Pass: 3" in diagram
    assert "Pass: 2" in diagram
    assert "Discard (Not Relevant): 1" in diagram
    assert "air 'quality'" in diagram
    assert "IEEE: 2" in diagram


def test_empty_publishers_is_all():
    diagram = generate_mermaid_diagram({"query": "q", "publishers": []})
    assert "Publishers Filter: All" in diagram
    assert "Inspected 0 papers" in diagram
