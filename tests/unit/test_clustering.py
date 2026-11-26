import numpy as np

from academic_deepsearch.raptor.clustering import cluster_count, cluster_nodes


def test_cluster_count_small_groups_collapse():
    assert cluster_count(0) == 1
    assert cluster_count(1) == 1
    assert cluster_count(5) == 1


def test_cluster_count_six_and_twenty():
    assert cluster_count(6) == 2
    assert cluster_count(20) == 4


def test_cluster_count_clamps_when_too_large():
    # n//5 can theoretically exceed n-1 only for tiny n, which is already collapsed
    assert cluster_count(6) < 6
    assert cluster_count(7) == 2


def test_cluster_nodes_empty():
    assert cluster_nodes([]) == []


def test_cluster_nodes_small_is_single_cluster():
    embeddings = np.eye(4).tolist()
    assert cluster_nodes(embeddings) == [[0, 1, 2, 3]]


def test_cluster_nodes_six_returns_two_nonempty_clusters():
    rng = np.random.default_rng(0)
    embeddings = rng.normal(size=(6, 8)).tolist()
    clusters = cluster_nodes(embeddings)
    assert len(clusters) == 2
    flat = sorted(i for cluster in clusters for i in cluster)
    assert flat == list(range(6))
