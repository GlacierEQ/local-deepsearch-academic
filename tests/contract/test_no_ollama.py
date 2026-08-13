from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FORBIDDEN = ("ollama", "Ollama", "11434", "langchain-ollama", "OLLAMA")
SCAN_PATHS = [
    ROOT / "academic_deepsearch",
    ROOT / "app.py",
    ROOT / "pyproject.toml",
    ROOT / "requirements.txt",
    ROOT / "Dockerfile",
    ROOT / "docker-compose.yml",
    ROOT / "README.md",
    ROOT / ".github",
]


def _iter_files():
    for root in SCAN_PATHS:
        if root.is_file():
            yield root
        elif root.is_dir():
            for path in root.rglob("*"):
                if path.is_file() and path.suffix in {
                    ".py",
                    ".toml",
                    ".txt",
                    ".yml",
                    ".yaml",
                    ".md",
                }:
                    yield path


def test_runtime_tree_has_no_legacy_backend_references():
    offenders: list[str] = []
    for path in _iter_files():
        text = path.read_text(encoding="utf-8")
        for token in FORBIDDEN:
            if token in text:
                offenders.append(f"{path.relative_to(ROOT)}: {token}")
    assert offenders == []
