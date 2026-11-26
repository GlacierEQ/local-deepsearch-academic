from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

from academic_deepsearch.llm import llm_text
from academic_deepsearch.progress import NullReporter, ProgressReporter
from academic_deepsearch.raptor.checkpoint import (
    delete_checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from academic_deepsearch.raptor.clustering import cluster_nodes
from academic_deepsearch.raptor.retriever import RAPTORRetriever

SUMMARY_PROMPT = ChatPromptTemplate.from_messages(
    [
        SystemMessage(
            content=(
                "You are an AI assistant that summarizes academic texts. "
                "Create a concise, abstractive summary of the following content, "
                "synthesizing the key information."
            )
        ),
        HumanMessage(content="Please summarize the following content:\n\n{context}"),
    ]
)


class RAPTORIndex:
    def __init__(
        self,
        llm: Any,
        embeddings_model: Any,
        session_id: str,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        checkpoint_path: Optional[str] = None,
        reporter: ProgressReporter | None = None,
    ) -> None:
        self.llm = llm
        self.embeddings_model = embeddings_model
        self.session_id = session_id
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        self.tree: Dict[str, List[str]] = {}
        self.all_nodes: Dict[str, Document] = {}
        self.vector_store = None
        self.checkpoint_path = checkpoint_path or f"checkpoint_{session_id}.json"
        self.reporter = reporter or NullReporter()

    def add_documents(self, documents: List[Document]) -> None:
        start_level, tree, nodes = load_checkpoint(self.checkpoint_path, self.reporter)
        if tree:
            self.tree = tree
            self.all_nodes = nodes

        if start_level == 0 and not self.tree:
            self.reporter.write("Step 1: Assigning IDs to initial chunks (Level 0)...")
            level_0_node_ids = []
            for i, doc in enumerate(documents):
                node_id = f"0_{i}"
                self.all_nodes[node_id] = doc
                level_0_node_ids.append(node_id)
            self.tree[str(0)] = level_0_node_ids
            save_checkpoint(self.checkpoint_path, 0, self.tree, self.all_nodes, self.reporter)

        if str(start_level) not in self.tree:
            self.reporter.warn("Checkpoint tree missing current level; starting from scratch.")
            start_level = 0
            if str(0) not in self.tree:
                return

        current_level = start_level
        while len(self.tree[str(current_level)]) > 1:
            next_level = current_level + 1
            self.reporter.write(f"Step 2: Building Level {next_level} of the tree...")
            current_level_node_ids = self.tree[str(current_level)]
            current_level_docs = [self.all_nodes[nid] for nid in current_level_node_ids]
            clustered_indices = self._cluster_nodes(current_level_docs)

            next_level_node_ids = []
            num_clusters = len(clustered_indices)
            for i, indices in enumerate(clustered_indices):
                cluster_docs = [current_level_docs[j] for j in indices]
                summary, combined_metadata = self._summarize_cluster(cluster_docs)
                summary_doc = Document(page_content=summary, metadata=combined_metadata)
                node_id = f"{next_level}_{i}"
                self.all_nodes[node_id] = summary_doc
                next_level_node_ids.append(node_id)
                self.reporter.progress(
                    (i + 1) / num_clusters,
                    f"Summarizing cluster {i + 1}/{num_clusters} for Level {next_level}...",
                )

            self.tree[str(next_level)] = next_level_node_ids
            save_checkpoint(
                self.checkpoint_path,
                next_level,
                self.tree,
                self.all_nodes,
                self.reporter,
            )
            current_level = next_level

        self.reporter.write("Step 3: Creating final vector store from all nodes...")
        final_docs = list(self.all_nodes.values())
        if final_docs:
            from langchain_community.vectorstores import FAISS

            self.vector_store = FAISS.from_documents(
                documents=final_docs, embedding=self.embeddings_model
            )
        self.reporter.write("RAPTOR index built successfully!")
        delete_checkpoint(self.checkpoint_path)

    def _cluster_nodes(self, docs: List[Document]) -> List[List[int]]:
        num_docs = len(docs)
        if num_docs <= 5:
            self.reporter.write(
                f"Grouping {num_docs} remaining nodes into a single summary to finalize the tree."
            )
            return [list(range(num_docs))]

        self.reporter.write(f"Embedding {num_docs} nodes for clustering...")
        embeddings = self.embeddings_model.embed_documents([doc.page_content for doc in docs])
        n_clusters = max(2, num_docs // 5)
        if n_clusters >= num_docs:
            n_clusters = num_docs - 1
        self.reporter.write(f"Clustering {num_docs} nodes into {n_clusters} groups...")
        return cluster_nodes(embeddings)

    def _summarize_cluster(self, cluster_docs: List[Document]) -> Tuple[str, dict]:
        context = "\n\n---\n\n".join(doc.page_content for doc in cluster_docs)
        chain = SUMMARY_PROMPT | self.llm
        response = chain.invoke({"context": context})
        summary = llm_text(response)
        aggregated_sources: set[str] = set()
        for doc in cluster_docs:
            if doc.metadata.get("url"):
                aggregated_sources.add(doc.metadata["url"])
            for source in doc.metadata.get("sources", []):
                aggregated_sources.add(source)
        if not aggregated_sources:
            aggregated_sources.add("Unknown Source")
        return summary, {"sources": list(aggregated_sources)}

    def retrieve(self, query: str, k: int = 5) -> List[Document]:
        if not self.vector_store:
            return []
        return self.vector_store.similarity_search(query, k=k)

    def as_retriever(self) -> RAPTORRetriever:
        return RAPTORRetriever(raptor_index=self)
