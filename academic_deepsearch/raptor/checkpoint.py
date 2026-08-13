from __future__ import annotations

import json
import os
from typing import Any, Dict, Tuple

from langchain_core.documents import Document
from langchain_core.load import load

from academic_deepsearch.progress import NullReporter, ProgressReporter


def save_checkpoint(
    path: str,
    level: int,
    tree: Dict[str, Any],
    all_nodes: Dict[str, Document],
    reporter: ProgressReporter | None = None,
) -> None:
    reporter = reporter or NullReporter()
    state = {
        "level": level,
        "tree": {str(k): list(v) for k, v in tree.items()},
        "all_nodes": {node_id: doc.to_json() for node_id, doc in all_nodes.items()},
    }
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(state, handle)
    reporter.write(f"Checkpoint saved for level {level}.")


def load_checkpoint(
    path: str,
    reporter: ProgressReporter | None = None,
) -> Tuple[int, Dict[str, Any], Dict[str, Document]]:
    reporter = reporter or NullReporter()
    if not os.path.exists(path):
        return 0, {}, {}
    try:
        with open(path, encoding="utf-8") as handle:
            state = json.load(handle)
        all_nodes = {node_id: load(doc) for node_id, doc in state["all_nodes"].items()}
        tree = state["tree"]
        start_level = int(state["level"])
        reporter.info(f"Resuming from checkpoint at level {start_level}.")
        return start_level, tree, all_nodes
    except Exception as exc:
        reporter.warn(f"Could not load checkpoint file due to error: {exc}. Starting from scratch.")
        return 0, {}, {}


def delete_checkpoint(path: str) -> None:
    if os.path.exists(path):
        os.remove(path)
