import requests
import numpy as np
import time
import unicodedata
from scipy.spatial import KDTree
from usearch.index import Index
from sklearn.decomposition import PCA
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import uvicorn

# ─────────────────────────────────────────────────────────────────
#  OLLAMA CLIENT
# ─────────────────────────────────────────────────────────────────

class OllamaClient:
    def __init__(self):
        self.base_url    = "http://localhost:11434"
        self.embed_model = "nomic-embed-text"
        self.gen_model   = "llama3.2"

    def embed(self, text: str) -> list[float]:
        response = requests.post(
            f"{self.base_url}/api/embeddings",
            json={"model": self.embed_model, "prompt": text},
            timeout=30
        )
        response.raise_for_status()
        return response.json()["embedding"]

    def generate(self, prompt: str) -> str:
        response = requests.post(
            f"{self.base_url}/api/generate",
            json={"model": self.gen_model, "prompt": prompt, "stream": False},
            timeout=120
        )
        if not response.ok:
            print(f"[Ollama ERROR] Status: {response.status_code}")
            print(f"[Ollama ERROR] Body: {response.text}")
        response.raise_for_status()
        return response.json()["response"]

    def is_online(self) -> bool:
        try:
            requests.get(self.base_url, timeout=2)
            return True
        except:
            return False


# ─────────────────────────────────────────────────────────────────
#  TEXT CLEANER
# ─────────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    replacements = {
        "\u2018": "'", "\u2019": "'",
        "\u201c": '"', "\u201d": '"',
        "\u2013": "-", "\u2014": "-",
        "\u2026": "...",
        "\u00a0": " ",
    }
    for char, replacement in replacements.items():
        text = text.replace(char, replacement)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = " ".join(text.split())
    return text


# ─────────────────────────────────────────────────────────────────
#  BRUTE FORCE
# ─────────────────────────────────────────────────────────────────

class BruteForceSearch:
    def __init__(self):
        self.vectors  = []
        self.metadata = []

    def add(self, vector: list[float], meta: dict):
        self.vectors.append(np.array(vector, dtype=np.float32))
        self.metadata.append(meta)

    def _cosine_distance(self, a, b):
        dot = np.dot(a, b)
        n   = np.linalg.norm(a) * np.linalg.norm(b)
        return float(1.0 - dot / n) if n > 0 else 1.0

    def _euclidean_distance(self, a, b):
        return float(np.linalg.norm(a - b))

    def _manhattan_distance(self, a, b):
        return float(np.sum(np.abs(a - b)))

    def search(self, query: list[float], k: int = 5, metric: str = "cosine") -> list[dict]:
        if not self.vectors:
            return []
        q  = np.array(query, dtype=np.float32)
        fn = {"cosine": self._cosine_distance,
              "euclidean": self._euclidean_distance,
              "manhattan": self._manhattan_distance}[metric]
        dists = sorted([(fn(q, v), i) for i, v in enumerate(self.vectors)])
        return [{"id": i, "distance": round(d, 6), "metadata": self.metadata[i]}
                for d, i in dists[:k]]


# ─────────────────────────────────────────────────────────────────
#  KD-TREE
# ─────────────────────────────────────────────────────────────────

class KDTreeSearch:
    def __init__(self):
        self.vectors  = []
        self.normed   = []
        self.metadata = []
        self.tree_raw = None
        self.tree_cos = None

    def _normalize(self, v):
        n = np.linalg.norm(v)
        return v / n if n > 0 else v

    def add(self, vector: list[float], meta: dict):
        v = np.array(vector, dtype=np.float32)
        self.vectors.append(v)
        self.normed.append(self._normalize(v))
        self.metadata.append(meta)
        self.tree_cos = KDTree(np.array(self.normed))
        self.tree_raw = KDTree(np.array(self.vectors))

    def search(self, query: list[float], k: int = 5, metric: str = "cosine") -> list[dict]:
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
#  HNSW
# ─────────────────────────────────────────────────────────────────

class HNSWSearch:
    def __init__(self, dims: int = 768):
        self.dims     = dims
        self.metadata = []
        self.count    = 0
        self.index    = Index(ndim=dims, metric="cos", dtype="f32",
                              connectivity=16, expansion_add=128,
                              expansion_search=64)

    def add(self, vector: list[float], meta: dict):
        self.index.add(self.count, np.array(vector, dtype=np.float32))
        self.metadata.append(meta)
        self.count += 1

    def search(self, query: list[float], k: int = 5, metric: str = "cosine") -> list[dict]:
        if self.count == 0:
            return []
        k       = min(k, self.count)
        matches = self.index.search(np.array(query, dtype=np.float32), k)
        return [{"id": int(key), "distance": round(float(d), 6),
                 "metadata": self.metadata[int(key)]}
                for key, d in zip(matches.keys, matches.distances)]


# ─────────────────────────────────────────────────────────────────
#  UNIFIED VECTOR DATABASE
# ─────────────────────────────────────────────────────────────────

class VectorDB:
    def __init__(self, dims: int = 768):
        self.dims        = dims
        self.raw_vectors = []
        self.labels      = []
        self.bf          = BruteForceSearch()
        self.kd          = KDTreeSearch()
        self.hnsw        = HNSWSearch(dims=dims)

    def add(self, vector: list[float], label: str):
        meta = {"label": label}
        self.raw_vectors.append(np.array(vector, dtype=np.float32))
        self.labels.append(label)
        self.bf.add(vector, meta)
        self.kd.add(vector, meta)
        self.hnsw.add(vector, meta)

    def search(self, query: list[float], k: int = 5,
               algorithm: str = "hnsw", metric: str = "cosine") -> dict:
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
            "results":      results,
            "algorithm":    algorithm,
            "metric":       metric,
            "time_ms":      round((time.perf_counter() - t0) * 1000, 3),
            "total_stored": len(self.raw_vectors)
        }

    def get_pca_points(self) -> list[dict]:
        if len(self.raw_vectors) < 2:
            return []
        coords = PCA(n_components=2).fit_transform(np.array(self.raw_vectors))
        return [{"x": round(float(coords[i, 0]), 4),
                 "y": round(float(coords[i, 1]), 4),
                 "label": self.labels[i]}
                for i in range(len(self.labels))]

    def count(self) -> int:
        return len(self.raw_vectors)

    def clear(self):
        self.__init__(self.dims)


# ─────────────────────────────────────────────────────────────────
#  DOCUMENT DATABASE  — multi-document with source filtering
#
#  New design:
#    self.documents  → dict mapping source_name → DocumentEntry
#    DocumentEntry   → { chunks: [...], vectors: [...] }
#
#  For HNSW search we maintain ONE big index over all chunks,
#  but each chunk carries its source name as metadata.
#  Filtering is done POST-search: we retrieve extra candidates
#  then keep only the ones matching the requested sources.
#
#  For deletion we rebuild the HNSW index from scratch after
#  removing the source's chunks — simple and correct.
# ─────────────────────────────────────────────────────────────────

class DocumentDB:
    def __init__(self, dims: int = 768):
        self.dims = dims
        self._reset()

    def _reset(self):
        """Full reset — called on init and after deletions."""
        self.dims = getattr(self, "dims", 768)
        # Master lists — index i covers ONE chunk
        self.chunks  = []   # str: raw chunk text
        self.sources = []   # str: source name for chunk i
        self.vectors = []   # np.array: embedding for chunk i

        # Per-document metadata
        # { "source_name": {"chunk_count": N, "char_count": M} }
        self.documents: dict = {}

        # HNSW index (rebuilt when documents are deleted)
        self.index = Index(ndim=self.dims, metric="cos", dtype="f32",
                           connectivity=16, expansion_add=128,
                           expansion_search=64)

    @property
    def count(self) -> int:
        return len(self.chunks)

    def add_document(self, text: str, source: str,
                     ollama: OllamaClient, chunk_size: int = 150) -> int:
        """
        Chunk, embed, and store a document.
        If source already exists it is REPLACED (re-upload flow).
        Returns number of chunks created.
        """
        # If source exists already, remove it first
        if source in self.documents:
            print(f"[DocDB] '{source}' already exists — replacing it.")
            self._delete_source(source)

        text  = clean_text(text)
        words = text.split()
        overlap      = 20
        step         = chunk_size - overlap
        new_chunks   = []
        new_vectors  = []

        for start in range(0, len(words), step):
            chunk_words = words[start : start + chunk_size]
            if len(chunk_words) < 10:
                break
            chunk_text = " ".join(chunk_words)
            vec        = ollama.embed(chunk_text)
            new_chunks.append(chunk_text)
            new_vectors.append(np.array(vec, dtype=np.float32))
            print(f"  [DocDB] '{source}' chunk {len(new_chunks)} embedded")

        # Append to master lists
        for chunk_text, vec in zip(new_chunks, new_vectors):
            idx = len(self.chunks)           # position in master list
            self.index.add(idx, vec)
            self.chunks.append(chunk_text)
            self.sources.append(source)
            self.vectors.append(vec)

        # Record document metadata
        self.documents[source] = {
            "chunk_count": len(new_chunks),
            "char_count":  len(text)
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
        old_dims     = self.dims
        self._reset()
        self.dims    = old_dims
        self.index   = Index(ndim=self.dims, metric="cos", dtype="f32",
                             connectivity=16, expansion_add=128,
                             expansion_search=64)

        # Re-insert surviving chunks
        for i, (chunk_text, src, vec) in enumerate(keep):
            self.index.add(i, vec)
            self.chunks.append(chunk_text)
            self.sources.append(src)
            self.vectors.append(vec)

        # Rebuild documents dict from surviving sources
        from collections import Counter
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
            idx    = int(key)
            source = self.sources[idx]

            # Apply source filter
            if sources and source not in sources:
                continue

            results.append({
                "chunk":    self.chunks[idx],
                "source":   source,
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
        self._reset()


# ─────────────────────────────────────────────────────────────────
#  PYDANTIC MODELS
# ─────────────────────────────────────────────────────────────────

class AddVectorRequest(BaseModel):
    text:  str
    label: str

class SearchRequest(BaseModel):
    query:     str
    k:         int = 5
    algorithm: str = "hnsw"
    metric:    str = "cosine"

class AddDocumentRequest(BaseModel):
    text:   str
    source: str = "unknown"

class QueryDocumentRequest(BaseModel):
    question: str
    k:        int = 3
    # NEW: optional list of source names to filter by
    # null / missing = search ALL documents
    sources: Optional[list[str]] = None


# ─────────────────────────────────────────────────────────────────
#  FASTAPI APP
# ─────────────────────────────────────────────────────────────────

app    = FastAPI(title="VectorDB", version="2.0")
ollama = OllamaClient()
db     = VectorDB(dims=768)
docdb  = DocumentDB(dims=768)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Health ───────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {
        "server":          "ok",
        "ollama":          ollama.is_online(),
        "vectors_stored":  db.count(),
        "chunks_stored":   docdb.count,
        "documents_stored": len(docdb.documents)
    }


# ── Vector DB ────────────────────────────────────────────────────

@app.post("/vectors/add")
def add_vector(req: AddVectorRequest):
    try:
        vec = ollama.embed(req.text)
        db.add(vec, label=req.label)
        return {"status": "added", "id": db.count()-1,
                "label": req.label, "dims": len(vec)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/vectors/search")
def search_vectors(req: SearchRequest):
    if db.count() == 0:
        raise HTTPException(status_code=400, detail="No vectors stored yet.")
    try:
        vec = ollama.embed(req.query)
        return db.search(vec, k=req.k, algorithm=req.algorithm, metric=req.metric)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/vectors/visualize")
def visualize():
    return {"points": db.get_pca_points(), "total": db.count()}

@app.delete("/vectors/clear")
def clear_vectors():
    db.clear()
    return {"status": "cleared"}


# ── Document DB ──────────────────────────────────────────────────

@app.get("/documents/list")
def list_documents():
    """Return all stored documents with chunk counts."""
    return {
        "documents":   docdb.list_documents(),
        "total_docs":  len(docdb.documents),
        "total_chunks": docdb.count
    }

@app.post("/documents/add")
def add_document(req: AddDocumentRequest):
    try:
        n = docdb.add_document(req.text, source=req.source, ollama=ollama)
        return {"status": "added", "chunks": n, "source": req.source,
                "total_docs": len(docdb.documents)}
    except Exception as e:
        import traceback; traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/documents/{source}")
def delete_document(source: str):
    """
    Delete a single document by source name.
    The HNSW index is rebuilt automatically.
    URL-encoded source names are handled by FastAPI automatically.
    """
    success = docdb.delete_document(source)
    if not success:
        raise HTTPException(status_code=404, detail=f"Document '{source}' not found.")
    return {
        "status":       "deleted",
        "source":       source,
        "remaining_docs": len(docdb.documents),
        "remaining_chunks": docdb.count
    }

@app.delete("/documents")
def clear_documents():
    """Wipe ALL documents."""
    docdb.clear()
    return {"status": "cleared"}

@app.post("/documents/query")
def query_documents(req: QueryDocumentRequest):
    if docdb.count == 0:
        raise HTTPException(status_code=400, detail="No documents stored yet.")
    try:
        question_clean = clean_text(req.question)
        q_vec  = ollama.embed(question_clean)

        # Pass source filter to search
        chunks = docdb.search(q_vec, k=req.k, sources=req.sources)

        if not chunks:
            # This happens if filter is too strict and no chunks match
            raise HTTPException(
                status_code=404,
                detail="No relevant chunks found for the selected sources."
            )

        context = "\n\n".join(
            f"[Source: {c['source']}]\n{c['chunk']}"
            for c in chunks
        )

        # Show which sources were actually used
        used_sources = list({c["source"] for c in chunks})
        filter_note  = (f"Searching in: {req.sources}"
                        if req.sources else "Searching all documents")

        prompt = (
            "You are a helpful assistant. "
            "Answer the question using ONLY the context below.\n"
            "If the answer is not in the context, say: "
            "I don't know based on the provided documents.\n\n"
            "CONTEXT:\n"
            f"{context}\n\n"
            "QUESTION: "
            f"{question_clean}\n\n"
            "ANSWER:"
        )

        print(f"\n[RAG] {filter_note}")
        print(f"[RAG] Question  : {question_clean}")
        print(f"[RAG] Chunks    : {len(chunks)} from {used_sources}")
        print(f"[RAG] Prompt len: {len(prompt)} chars")
        print(f"[RAG] Calling llama3.2 ...")

        answer = ollama.generate(prompt)
        print(f"[RAG] Done. Preview: {answer[:100]}...")

        return {
            "answer":        answer,
            "sources":       chunks,
            "question":      req.question,
            "sources_used":  used_sources,
            "sources_filter": req.sources
        }
    except HTTPException:
        raise
    except Exception as e:
        import traceback; traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


# ── Frontend ─────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def serve_frontend():
    try:
        with open("index.html", "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return "<h1>VectorDB running!</h1><p>Put index.html in the same folder.</p>"


# ─────────────────────────────────────────────────────────────────
#  START
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Starting VectorDB server v2.0...")
    print("API docs : http://localhost:8000/docs")
    print("Frontend : http://localhost:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)