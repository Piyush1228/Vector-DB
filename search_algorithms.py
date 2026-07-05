"""
Nearest-neighbor search algorithm implementations.

Contains three independent search strategies used by VectorDB:
- BruteForceSearch: exact, O(N) linear scan.
- KDTreeSearch: O(log N) average case using scipy's KDTree.
- HNSWSearch: approximate O(log N) using the usearch HNSW index.
"""

import numpy as np
from scipy.spatial import KDTree
from usearch.index import Index


# ─────────────────────────────────────────────────────────────────
# BRUTE FORCE
# ─────────────────────────────────────────────────────────────────
class BruteForceSearch:
    """Exact nearest-neighbor search by scanning every stored vector."""

    def __init__(self):
        self.vectors = []
        self.metadata = []

    def add(self, vector: list[float], meta: dict):
        """Store a vector and its associated metadata."""
        self.vectors.append(np.array(vector, dtype=np.float32))
        self.metadata.append(meta)

    def _cosine_distance(self, a, b):
        dot = np.dot(a, b)
        n = np.linalg.norm(a) * np.linalg.norm(b)
        return float(1.0 - dot / n) if n > 0 else 1.0

    def _euclidean_distance(self, a, b):
        return float(np.linalg.norm(a - b))

    def _manhattan_distance(self, a, b):
        return float(np.sum(np.abs(a - b)))

    def search(self, query: list[float], k: int = 5, metric: str = "cosine") -> list[dict]:
        """Return the top-k closest vectors to the query using the given metric."""
        if not self.vectors:
            return []
        q = np.array(query, dtype=np.float32)
        fn = {"cosine": self._cosine_distance,
              "euclidean": self._euclidean_distance,
              "manhattan": self._manhattan_distance}[metric]
        dists = sorted([(fn(q, v), i) for i, v in enumerate(self.vectors)])
        return [{"id": i, "distance": round(d, 6), "metadata": self.metadata[i]}
                for d, i in dists[:k]]


# ─────────────────────────────────────────────────────────────────
# KD-TREE
# ─────────────────────────────────────────────────────────────────
class KDTreeSearch:
    """Nearest-neighbor search backed by scipy's KDTree."""

    def __init__(self):
        self.vectors = []
        self.normed = []
        self.metadata = []
        self.tree_raw = None
        self.tree_cos = None

    def _normalize(self, v):
        n = np.linalg.norm(v)
        return v / n if n > 0 else v

    def add(self, vector: list[float], meta: dict):
        """Store a vector, rebuilding both the raw and normalized KD-trees."""
        v = np.array(vector, dtype=np.float32)
        self.vectors.append(v)
        self.normed.append(self._normalize(v))
        self.metadata.append(meta)
        self.tree_cos = KDTree(np.array(self.normed))
        self.tree_raw = KDTree(np.array(self.vectors))

    def search(self, query: list[float], k: int = 5, metric: str = "cosine") -> list[dict]:
        """Return the top-k closest vectors to the query using the given metric."""
        if not self.vectors:
            return []
        k = min(k, len(self.vectors))
        q = np.array(query, dtype=np.float32)
        if metric == "cosine":
            dists, idxs = self.tree_cos.query(self._normalize(q), k=k)
        elif metric == "euclidean":
            dists, idxs = self.tree_raw.query(q, k=k)
        else:
            dists, idxs = self.tree_raw.query(q, k=k, p=1)
        if k == 1:
            dists, idxs = [dists], [idxs]
        return [{"id": int(i), "distance": round(float(d), 6), "metadata": self.metadata[i]}
                for d, i in zip(dists, idxs)]


# ─────────────────────────────────────────────────────────────────
# HNSW
# ─────────────────────────────────────────────────────────────────
class HNSWSearch:
    """Approximate nearest-neighbor search using an HNSW graph index."""

    def __init__(self, dims: int = 768):
        self.dims = dims
        self.metadata = []
        self.count = 0
        self.index = Index(ndim=dims, metric="cos", dtype="f32",
                            connectivity=16, expansion_add=128,
                            expansion_search=64)

    def add(self, vector: list[float], meta: dict):
        """Store a vector and its associated metadata in the HNSW index."""
        self.index.add(self.count, np.array(vector, dtype=np.float32))
        self.metadata.append(meta)
        self.count += 1

    def search(self, query: list[float], k: int = 5, metric: str = "cosine") -> list[dict]:
        """Return the top-k approximate nearest neighbors to the query."""
        if self.count == 0:
            return []
        k = min(k, self.count)
        matches = self.index.search(np.array(query, dtype=np.float32), k)
        return [{"id": int(key), "distance": round(float(d), 6),
                 "metadata": self.metadata[int(key)]}
                for key, d in zip(matches.keys, matches.distances)]
