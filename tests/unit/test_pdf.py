from langchain_core.documents import Document

from academic_deepsearch.models import DiscardRecord
from academic_deepsearch.reports.pdf import generate_bibliography_pdf, generate_pdf_report


def test_pdf_without_diagram_does_not_raise():
    data = generate_pdf_report("Findings about LSTM networks.", ["https://example.com/p"])
    assert data.startswith(b"%PDF")


def test_pdf_with_invalid_image_still_returns_pdf():
    data = generate_pdf_report("Text", [], mermaid_image_bytes=b"not-a-png")
    assert data.startswith(b"%PDF")


def test_bibliography_empty_and_unicode():
    docs = [
        Document(
            page_content="x",
            metadata={"title": "Über Netzwerke", "url": "https://ex/ü", "publisher": "IEEE"},
        )
    ]
    discards = [DiscardRecord(url="https://ex/d", title="Dropped", reason="x", publisher="ACM")]
    data = generate_bibliography_pdf(docs, discards, [], [])
    assert data.startswith(b"%PDF")
    empty = generate_bibliography_pdf([], [], [], [])
    assert empty.startswith(b"%PDF")
