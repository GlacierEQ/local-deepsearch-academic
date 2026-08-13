from __future__ import annotations

from typing import List, Sequence

from sklearn.cluster import KMeans


def cluster_count(num_docs: int) -> int:
    """Number of KMeans clusters for a RAPTOR level."""
    if num_docs <= 5:
        return 1
    n_clusters = max(2, num_docs // 5)
    if n_clusters >= num_docs:
        n_clusters = num_docs - 1
    return max(1, n_clusters)


def cluster_nodes(embeddings: Sequence[Sequence[float]]) -> List[List[int]]:
    """Group embedding indices the same way the original RAPTOR implementation did."""
    num_docs = len(embeddings)
    if num_docs == 0:
        return []
    n_clusters = cluster_count(num_docs)
    if n_clusters == 1:
        return [list(range(num_docs))]

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init="auto").fit(embeddings)
    clusters: List[List[int]] = [[] for _ in range(n_clusters)]
    for i, label in enumerate(kmeans.labels_):
        clusters[int(label)].append(i)
    return [c for c in clusters if c]
