from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Union

from langchain_core.documents import Document


def default_font_dir() -> Path:
    here = Path(__file__).resolve()
    candidates = [
        here.parents[2] / "fonts",
        Path.cwd() / "fonts",
    ]
    for candidate in candidates:
        if (candidate / "DejaVuSans.ttf").exists():
            return candidate
    return candidates[0]


def _add_fonts(pdf: Any, font_dir: Path) -> None:
    regular = str(font_dir / "DejaVuSans.ttf")
    bold = str(font_dir / "DejaVuSans-Bold.ttf")
    pdf.add_font("DejaVu", "", regular)
    pdf.add_font("DejaVu", "B", bold)


def generate_pdf_report(
    report_content: str,
    used_sources: Sequence[str],
    mermaid_image_bytes: Optional[bytes] = None,
    font_dir: Optional[Union[str, Path]] = None,
) -> bytes:
    from fpdf import FPDF

    fonts = Path(font_dir) if font_dir else default_font_dir()
    pdf = FPDF()
    _add_fonts(pdf, fonts)
    pdf.add_page()
    pdf.set_font("DejaVu", "B", size=16)
    pdf.cell(0, 10, txt="Research Findings Report", new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.ln(10)

    pdf.set_font("DejaVu", "", 12)
    pdf.set_text_color(0, 0, 0)
    pdf.multi_cell(0, 8, report_content)
    pdf.ln(5)

    tmpfile_path: Optional[str] = None
    if mermaid_image_bytes:
        pdf.add_page()
        pdf.set_font("DejaVu", "B", size=16)
        pdf.cell(0, 10, txt="Pipeline Execution Diagram", new_x="LMARGIN", new_y="NEXT", align="C")
        pdf.ln(5)
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmpfile:
                tmpfile.write(mermaid_image_bytes)
                tmpfile_path = tmpfile.name
            pdf.image(tmpfile_path, x=10, y=30, w=190)
        except Exception as exc:
            pdf.set_font("DejaVu", size=12)
            pdf.set_text_color(255, 0, 0)
            pdf.multi_cell(0, 10, f"Error rendering diagram: {exc}")

    if used_sources:
        pdf.add_page()
        pdf.set_font("DejaVu", "B", size=16)
        pdf.cell(0, 10, txt="References", new_x="LMARGIN", new_y="NEXT", align="L")
        pdf.ln(5)
        pdf.set_font("DejaVu", size=10)
        for i, source in enumerate(sorted(used_sources)):
            pdf.write(h=8, text=f"{i + 1}. {source}")
            pdf.ln(8)

    pdf_bytes = bytes(pdf.output(dest="S"))
    if tmpfile_path:
        try:
            os.remove(tmpfile_path)
        except OSError:
            pass
    return pdf_bytes


def generate_bibliography_pdf(
    final_papers: Sequence[Union[Document, Dict[str, str]]],
    publisher_discards: Sequence[Union[Document, Dict[str, Any]]],
    relevance_discards: Sequence[Union[Document, Dict[str, Any]]],
    unreadable_discards: Sequence[Union[Document, Dict[str, Any]]],
    font_dir: Optional[Union[str, Path]] = None,
) -> bytes:
    from fpdf import FPDF

    fonts = Path(font_dir) if font_dir else default_font_dir()
    pdf = FPDF()
    _add_fonts(pdf, fonts)

    def write_section(title: str, papers_list: Sequence[Any]) -> None:
        pdf.add_page()
        pdf.set_font("DejaVu", "B", size=16)
        pdf.cell(0, 10, txt=title, new_x="LMARGIN", new_y="NEXT", align="C")
        pdf.ln(10)
        if not papers_list:
            pdf.set_font("DejaVu", "", size=12)
            pdf.cell(0, 10, txt="No articles in this category.", new_x="LMARGIN", new_y="NEXT")
            return
        for i, paper in enumerate(papers_list):
            if isinstance(paper, Document):
                title_text = paper.metadata.get("title", "N/A")
                url_text = paper.metadata.get("url", "N/A")
                publisher_text = paper.metadata.get("publisher", "N/A")
            elif hasattr(paper, "title"):
                title_text = getattr(paper, "title", "N/A")
                url_text = getattr(paper, "url", "N/A")
                publisher_text = getattr(paper, "publisher", "N/A")
            else:
                title_text = paper.get("title", "N/A")
                url_text = paper.get("url", "N/A")
                publisher_text = paper.get("publisher", "N/A")
            pdf.set_font("DejaVu", "B", size=12)
            pdf.write(8, f"{i + 1}. {title_text}\n")
            pdf.set_font("DejaVu", "", size=10)
            pdf.write(8, f"   Publisher: {publisher_text}\n")
            pdf.write(8, f"   URL: {url_text}\n")
            pdf.ln(5)

    write_section("Final Indexed Articles", final_papers)
    write_section("Discarded by Publisher Filter", publisher_discards)
    write_section("Discarded by Relevance Filter", relevance_discards)
    write_section("Discarded for Missing Abstract", unreadable_discards)
    return bytes(pdf.output(dest="S"))
