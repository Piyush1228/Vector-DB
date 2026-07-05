"""
Unified vector database combining all three search algorithms.
"""

import time

import numpy as np
from sklearn.decomposition import PCA

from search_algorithms import BruteForceSearch, KDTreeSearch, HNSWSearch


# ─────────────────────────────────────────────────────────────────
# UNIFIED VECTOR DATABASE
# ─────────────────────────────────────────────────────────────────
class VectorDB:
    """
    Stores vectors once and keeps them mirrored across all three
    search backends (brute force, KD-tree, HNSW) so any algorithm
    can be selected at query time.
    """

    def __init__(self, dims: int = 768):
        self.dims = dims
        self.raw_vectors = []
        self.labels = []
        self.bf = BruteForceSearch()
        self.kd = KDTreeSearch()
        self.hnsw = HNSWSearch(dims=dims)

    def add(self, vector: list[float], label: str):
        """Add a vector with a label to every search backend."""
        meta = {"label": label}
        self.raw_vectors.append(np.array(vector, dtype=np.float32))
        self.labels.append(label)
        self.bf.add(vector, meta)
        self.kd.add(vector, meta)
        self.hnsw.add(vector, meta)

    def search(self, query: list[float], k: int = 5,
               algorithm: str = "hnsw", metric: str = "cosine") -> dict:
        """Run a nearest-neighbor search using the chosen algorithm and metric."""
        t0 = time.perf_counter()
        if algorithm == "brute_force":
            results = self.bf.search(query, k=k, metric=metric)
        elif algorithm == "kdtree":
            results = self.kd.search(query, k=k, metric=metric)
        elif algorithm == "hnsw":
            results = self.hnsw.search(query, k=k, metric=metric)
        else:
            raise ValueError(f"Unknown algorithm: {algorithm}")

        return {
            "results": results,
            "algorithm": algorithm,
            "metric": metric,
            "time_ms": round((time.perf_counter() - t0) * 1000, 3),
            "total_stored": len(self.raw_vectors)
        }

    def get_pca_points(self) -> list[dict]:
        """Project stored vectors to 2D using PCA for visualization."""
        if len(self.raw_vectors) < 2:
            return []
        coords = PCA(n_components=2).fit_transform(np.array(self.raw_vectors))
        return [{"x": round(float(coords[i, 0]), 4),
                 "y": round(float(coords[i, 1]), 4),
                 "label": self.labels[i]}
                for i in range(len(self.labels))]

    def count(self) -> int:
        """Return the number of vectors currently stored."""
        return len(self.raw_vectors)

    def clear(self):
        """Remove all stored vectors and reset every search backend."""
        self.__init__(self.dims)
