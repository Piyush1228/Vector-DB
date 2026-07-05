"""
Pydantic request models used by the FastAPI endpoints.
"""

from typing import Optional

from pydantic import BaseModel


class AddVectorRequest(BaseModel):
    """Payload for POST /vectors/add."""
    text: str
    label: str


class SearchRequest(BaseModel):
    """Payload for POST /vectors/search."""
    query: str
    k: int = 5
    algorithm: str = "hnsw"
    metric: str = "cosine"


class AddDocumentRequest(BaseModel):
    """Payload for POST /documents/add."""
    text: str
    source: str = "unknown"


class QueryDocumentRequest(BaseModel):
    """Payload for POST /documents/query."""
    question: str
    k: int = 3
    # Optional list of source names to filter by.
    # null / missing = search ALL documents.
    sources: Optional[list[str]] = None
