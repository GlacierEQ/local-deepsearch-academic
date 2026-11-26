import requests

from academic_deepsearch.reports.mermaid import render_mermaid_to_image


def test_render_success(monkeypatch):
    class Resp:
        content = b"png-bytes"

        def raise_for_status(self):
            return None

    monkeypatch.setattr(
        "academic_deepsearch.reports.mermaid.requests.get", lambda url, timeout=20.0: Resp()
    )
    assert render_mermaid_to_image("graph TD; A-->B;") == b"png-bytes"


def test_render_failure(monkeypatch):
    def boom(url, timeout=20.0):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr("academic_deepsearch.reports.mermaid.requests.get", boom)
    assert render_mermaid_to_image("graph TD; A-->B;") is None
