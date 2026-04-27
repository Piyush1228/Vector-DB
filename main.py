import requests
import numpy as np
import time
from scipy.spatial import KDTree
from usearch.index import Index
from sklearn.decomposition import PCA
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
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
            json={"model": self.embed_model, "prompt": text}
        )
        response.raise_for_status()
        return response.json()["embedding"]

    def generate(self, prompt: str) -> str:
        response = requests.post(
            f"{self.base_url}/api/generate",
            json={"model": self.gen_model, "prompt": prompt, "stream": False}
        )
        response.raise_for_status()
        return response.json()["response"]

    def is_online(self) -> bool:
        try:
            requests.get(self.base_url, timeout=2)
            return True
        except:
            return False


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
#  DOCUMENT DATABASE  (for RAG pipeline)
#
#  Different from VectorDB — this stores DOCUMENT CHUNKS, not
#  single labels. Each chunk is a paragraph from a document.
#
#  When the user uploads a document we:
#    1. Split it into ~200 word chunks (chunking)
#    2. Embed each chunk → vector
#    3. Store vector + original text in DocumentDB
#
#  When the user asks a question:
#    1. Embed the question
#    2. Search DocumentDB for top-k most similar chunks
#    3. Feed those chunks to llama3.2 as context
#    4. Get a grounded answer back
#
#  We only use HNSW here (fastest, best for production use).
# ─────────────────────────────────────────────────────────────────

def add_document(self, text: str, source: str, ollama: OllamaClient,
                 chunk_size: int = 150) -> int:
    # Clean special characters that can confuse the model
    import unicodedata
    text = unicodedata.normalize("NFKD", text)           # normalize unicode
    text = text.encode("ascii", "ignore").decode("ascii") # strip non-ascii
    text = " ".join(text.split())                         # clean whitespace

    words    = text.split()
    overlap  = 20
    step     = chunk_size - overlap
    chunks_added = 0
    for start in range(0, len(words), step):
        chunk_words = words[start : start + chunk_size]
        if len(chunk_words) < 10:
            break
        chunk_text = " ".join(chunk_words)
        vec        = ollama.embed(chunk_text)
        self.index.add(self.count, np.array(vec, dtype=np.float32))
        self.chunks.append(chunk_text)
        self.sources.append(source)
        self.count      += 1
        chunks_added    += 1
    return chunks_added

    def search(self, query_vec: list[float], k: int = 3) -> list[dict]:
        """Find the k most relevant chunks for a query vector."""
        if self.count == 0:
            return []
        k       = min(k, self.count)
        matches = self.index.search(np.array(query_vec, dtype=np.float32), k)
        return [{"chunk":    self.chunks[int(key)],
                 "source":   self.sources[int(key)],
                 "distance": round(float(d), 6)}
                for key, d in zip(matches.keys, matches.distances)]

    def clear(self):
        self.__init__(self.dims)


# ─────────────────────────────────────────────────────────────────
#  PYDANTIC MODELS  (request body shapes for FastAPI)
#
#  FastAPI uses these to validate incoming JSON automatically.
#  If a required field is missing → FastAPI returns 422 error.
# ─────────────────────────────────────────────────────────────────

class AddVectorRequest(BaseModel):
    text:  str                      # text to embed
    label: str                      # human-readable label

class SearchRequest(BaseModel):
    query:     str                  # text to search for
    k:         int   = 5            # number of results
    algorithm: str   = "hnsw"       # brute_force | kdtree | hnsw
    metric:    str   = "cosine"     # cosine | euclidean | manhattan

class AddDocumentRequest(BaseModel):
    text:   str                     # full document text
    source: str = "unknown"         # filename or title

class QueryDocumentRequest(BaseModel):
    question:   str                 # the user's question
    k:          int = 3             # how many chunks to retrieve


# ─────────────────────────────────────────────────────────────────
#  FASTAPI APP
# ─────────────────────────────────────────────────────────────────

app    = FastAPI(title="VectorDB", version="1.0")
ollama = OllamaClient()
db     = VectorDB(dims=768)
docdb  = DocumentDB(dims=768)

# Allow the browser to call our API (CORS)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Health check ────────────────────────────────────────────────

@app.get("/health")
def health():
    """Check if server and Ollama are running."""
    return {
        "server":        "ok",
        "ollama":        ollama.is_online(),
        "vectors_stored": db.count(),
        "chunks_stored":  docdb.count
    }


# ── Vector DB endpoints ─────────────────────────────────────────

@app.post("/vectors/add")
def add_vector(req: AddVectorRequest):
    """
    Embed req.text and store the vector with req.label.
    Returns the vector's position and its PCA coordinates.
    """
    try:
        vec = ollama.embed(req.text)
        db.add(vec, label=req.label)
        return {
            "status":  "added",
            "id":      db.count() - 1,
            "label":   req.label,
            "dims":    len(vec)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/vectors/search")
def search_vectors(req: SearchRequest):
    """
    Embed req.query and search the VectorDB.
    Returns ranked results + search metadata.
    """
    if db.count() == 0:
        raise HTTPException(status_code=400, detail="No vectors stored yet.")
    try:
        vec    = ollama.embed(req.query)
        result = db.search(vec, k=req.k, algorithm=req.algorithm, metric=req.metric)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/vectors/visualize")
def visualize():
    """Return PCA 2D coordinates for all stored vectors."""
    return {"points": db.get_pca_points(), "total": db.count()}


@app.delete("/vectors/clear")
def clear_vectors():
    """Wipe the vector database."""
    db.clear()
    return {"status": "cleared"}


# ── Document DB endpoints (RAG) ──────────────────────────────────

@app.post("/documents/add")
def add_document(req: AddDocumentRequest):
    """
    Chunk the document, embed each chunk, store in DocumentDB.
    Returns how many chunks were created.
    """
    try:
        n = docdb.add_document(req.text, source=req.source, ollama=ollama)
        return {"status": "added", "chunks": n, "source": req.source}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/documents/query")
def query_documents(req: QueryDocumentRequest):
    if docdb.count == 0:
        raise HTTPException(status_code=400, detail="No documents stored yet.")
    try:
        # Step 1: embed question
        q_vec = ollama.embed(req.question)

        # Step 2: retrieve relevant chunks
        chunks = docdb.search(q_vec, k=req.k)

        # Step 3: build context string
        context = "\n\n".join(
            f"[Source: {c['source']}]\n{c['chunk']}"
            for c in chunks
        )

        # Step 4: build RAG prompt
        prompt = f"""You are a helpful assistant. Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't know based on the provided documents."

CONTEXT:
{context}

QUESTION: {req.question}

ANSWER:"""

        # Step 5: generate answer
        print(f"\n[RAG] Question: {req.question}")
        print(f"[RAG] Chunks retrieved: {len(chunks)}")
        print(f"[RAG] Prompt length: {len(prompt)} chars")
        print(f"[RAG] Calling llama3.2...")

        answer = ollama.generate(prompt)

        print(f"[RAG] Answer received: {answer[:100]}...")
        return {
            "answer":   answer,
            "sources":  chunks,
            "question": req.question
        }
    except Exception as e:
        import traceback
        traceback.print_exc()          # prints FULL error to terminal
        raise HTTPException(status_code=500, detail=str(e))


# ── Serve frontend ───────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def serve_frontend():
    """Serve index.html when browser opens http://localhost:8000"""
    try:
        with open("index.html", "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return "<h1>VectorDB API is running!</h1><p>Place index.html in the same folder.</p>"


# ─────────────────────────────────────────────────────────────────
#  START SERVER
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Starting VectorDB server...")
    print("API docs: http://localhost:8000/docs")
    print("Frontend: http://localhost:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)