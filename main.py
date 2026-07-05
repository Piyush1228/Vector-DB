"""
VectorDB FastAPI application.

Wires together the OllamaClient, VectorDB, and DocumentDB into a REST
API, and serves the static index.html frontend at "/".
"""

import traceback

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse

from document_db import DocumentDB
from models import (
    AddDocumentRequest,
    AddVectorRequest,
    QueryDocumentRequest,
    SearchRequest,
)
from ollama_client import OllamaClient, clean_text
from vector_db import VectorDB

# ─────────────────────────────────────────────────────────────────
# FASTAPI APP
# ─────────────────────────────────────────────────────────────────
app = FastAPI(title="VectorDB", version="2.0")

ollama = OllamaClient()
db = VectorDB(dims=768)
docdb = DocumentDB(dims=768)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Health ───────────────────────────────────────────────────────
@app.get("/health")
def health():
    """Report server, Ollama, and storage status."""
    return {
        "server": "ok",
        "ollama": ollama.is_online(),
        "vectors_stored": db.count(),
        "chunks_stored": docdb.count,
        "documents_stored": len(docdb.documents)
    }


# ── Vector DB ────────────────────────────────────────────────────
@app.post("/vectors/add")
def add_vector(req: AddVectorRequest):
    """Embed and store a single labeled vector."""
    try:
        vec = ollama.embed(req.text)
        db.add(vec, label=req.label)
        return {"status": "added", "id": db.count() - 1,
                "label": req.label, "dims": len(vec)}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/vectors/search")
def search_vectors(req: SearchRequest):
    """Search stored vectors using the requested algorithm and metric."""
    if db.count() == 0:
        raise HTTPException(status_code=400, detail="No vectors stored yet.")
    try:
        vec = ollama.embed(req.query)
        return db.search(vec, k=req.k, algorithm=req.algorithm, metric=req.metric)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/vectors/visualize")
def visualize():
    """Return 2D PCA points for all stored vectors."""
    return {"points": db.get_pca_points(), "total": db.count()}


@app.delete("/vectors/clear")
def clear_vectors():
    """Remove all stored vectors."""
    db.clear()
    return {"status": "cleared"}


# ── Document DB ──────────────────────────────────────────────────
@app.get("/documents/list")
def list_documents():
    """Return all stored documents with chunk counts."""
    return {
        "documents": docdb.list_documents(),
        "total_docs": len(docdb.documents),
        "total_chunks": docdb.count
    }


@app.post("/documents/add")
def add_document(req: AddDocumentRequest):
    """Chunk, embed, and store a document for RAG search."""
    try:
        n = docdb.add_document(req.text, source=req.source, ollama=ollama)
        return {"status": "added", "chunks": n, "source": req.source,
                "total_docs": len(docdb.documents)}
    except Exception as e:
        traceback.print_exc()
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
        "status": "deleted",
        "source": source,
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
    """Answer a question using RAG over the stored documents."""
    if docdb.count == 0:
        raise HTTPException(status_code=400, detail="No documents stored yet.")
    try:
        question_clean = clean_text(req.question)
        q_vec = ollama.embed(question_clean)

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
        filter_note = (f"Searching in: {req.sources}"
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
        print(f"[RAG] Question : {question_clean}")
        print(f"[RAG] Chunks : {len(chunks)} from {used_sources}")
        print(f"[RAG] Prompt len: {len(prompt)} chars")
        print("[RAG] Calling llama3.2 ...")

        answer = ollama.generate(prompt)
        print(f"[RAG] Done. Preview: {answer[:100]}...")

        return {
            "answer": answer,
            "sources": chunks,
            "question": req.question,
            "sources_used": used_sources,
            "sources_filter": req.sources
        }
    except HTTPException:
        raise
    except Exception as e:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


# ── Frontend ─────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
def serve_frontend():
    """Serve the static HTML frontend."""
    try:
        with open("index.html", "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return "<h1>VectorDB running!</h1><p>Put index.html in the same folder.</p>"


# ─────────────────────────────────────────────────────────────────
# START
# ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Starting VectorDB server v2.0...")
    print("API docs : http://localhost:8000/docs")
    print("Frontend : http://localhost:8000")
    uvicorn.run(app, host="0.0.0.0", port=8000)