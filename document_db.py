"""
Document database for the RAG pipeline.

Stores multiple documents, each split into overlapping chunks that are
embedded and indexed in a single shared HNSW index. Supports per-source
filtering at query time and full re-indexing when a document is deleted.
"""

from collections import Counter
from typing import Optional

import numpy as np
from usearch.index import Index

from ollama_client import OllamaClient, clean_text


# ─────────────────────────────────────────────────────────────────
# DOCUMENT DATABASE — multi-document with source filtering
#
# Design:
# - self.chunks / self.sources / self.vectors are master lists where
#   index i describes ONE chunk.
# - self.documents maps source_name -> {chunk_count, char_count}.
# - A single HNSW index covers all chunks from all documents; each
#   chunk carries its source name as metadata. Filtering by source is
#   done POST-search: we over-fetch candidates, then keep only the
#   ones matching the requested sources.
# - Deleting a document rebuilds the HNSW index from scratch after
#   removing its chunks — simple and correct, since deletion is rare.
# ─────────────────────────────────────────────────────────────────
class DocumentDB:
    """Stores documents as embedded chunks and supports RAG-style search."""

    def __init__(self, dims: int = 768):
        self.dims = dims
        self._reset()

    def _reset(self):
        """Full reset — called on init and after deletions."""
        self.dims = getattr(self, "dims", 768)

        # Master lists — index i covers ONE chunk
        self.chunks = []   # str: raw chunk text
        self.sources = []  # str: source name for chunk i
        self.vectors = []  # np.array: embedding for chunk i

        # Per-document metadata: {"source_name": {"chunk_count": N, "char_count": M}}
        self.documents: dict = {}

        # HNSW index (rebuilt when documents are deleted)
        self.index = Index(ndim=self.dims, metric="cos", dtype="f32",
                            connectivity=16, expansion_add=128,
                            expansion_search=64)

    @property
    def count(self) -> int:
        """Total number of chunks stored across all documents."""
        return len(self.chunks)

    def add_document(self, text: str, source: str,
                      ollama: OllamaClient, chunk_size: int = 150) -> int:
        """
        Chunk, embed, and store a document.

        If source already exists it is REPLACED (re-upload flow).
        Returns the number of chunks created.
        """
        # If source exists already, remove it first
        if source in self.documents:
            print(f"[DocDB] '{source}' already exists — replacing it.")
            self._delete_source(source)

        text = clean_text(text)
        words = text.split()
        overlap = 20
        step = chunk_size - overlap

        new_chunks = []
        new_vectors = []
        for start in range(0, len(words), step):
            chunk_words = words[start:start + chunk_size]
            if len(chunk_words) < 10:
                break
            chunk_text = " ".join(chunk_words)
            vec = ollama.embed(chunk_text)
            new_chunks.append(chunk_text)
            new_vectors.append(np.array(vec, dtype=np.float32))
            print(f"  [DocDB] '{source}' chunk {len(new_chunks)} embedded")

        # Append to master lists
        for chunk_text, vec in zip(new_chunks, new_vectors):
            idx = len(self.chunks)  # position in master list
            self.index.add(idx, vec)
            self.chunks.append(chunk_text)
            self.sources.append(source)
            self.vectors.append(vec)

        # Record document metadata
        self.documents[source] = {
            "chunk_count": len(new_chunks),
            "char_count": len(text)
        }
        print(f"[DocDB] '{source}' stored: {len(new_chunks)} chunks")
        return len(new_chunks)

    def _delete_source(self, source: str):
        """
        Remove all chunks belonging to source and rebuild the HNSW index.

        Rebuilding is O(N) but deletion is rare — correctness over speed.
        """
        # Keep only chunks NOT from this source
        keep = [(c, s, v) for c, s, v in
                zip(self.chunks, self.sources, self.vectors)
                if s != source]

        # Reset everything
        old_dims = self.dims
        self._reset()
        self.dims = old_dims
        self.index = Index(ndim=self.dims, metric="cos", dtype="f32",
                            connectivity=16, expansion_add=128,
                            expansion_search=64)

        # Re-insert surviving chunks
        for i, (chunk_text, src, vec) in enumerate(keep):
            self.index.add(i, vec)
            self.chunks.append(chunk_text)
            self.sources.append(src)
            self.vectors.append(vec)

        # Rebuild documents dict from surviving sources
        counts = Counter(self.sources)
        self.documents = {
            s: {"chunk_count": counts[s], "char_count": 0}
            for s in counts
        }

    def delete_document(self, source: str) -> bool:
        """Public delete — returns True if source existed."""
        if source not in self.documents:
            return False
        self._delete_source(source)
        return True

    def search(self, query_vec: list[float], k: int = 3,
               sources: Optional[list[str]] = None) -> list[dict]:
        """
        Find top-k chunks most similar to query_vec.

        sources: if provided, only return chunks from those sources.
        We over-fetch (k * 5) from HNSW then filter down.
        """
        if self.count == 0:
            return []

        # If filtering, over-fetch so we have enough after filtering
        fetch_k = min(self.count, k * 5 if sources else k)
        matches = self.index.search(
            np.array(query_vec, dtype=np.float32), fetch_k
        )

        results = []
        for key, dist in zip(matches.keys, matches.distances):
            idx = int(key)
            source = self.sources[idx]

            # Apply source filter
            if sources and source not in sources:
                continue

            results.append({
                "chunk": self.chunks[idx],
                "source": source,
                "distance": round(float(dist), 6)
            })
            if len(results) >= k:
                break

        return results

    def list_documents(self) -> list[dict]:
        """Return metadata for every stored document."""
        return [
            {"source": src, **meta}
            for src, meta in self.documents.items()
        ]

    def clear(self):
        """Remove all documents and chunks."""
        self._reset()
