from typing import List, Optional

from pydantic import BaseModel, Field


class RagQueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: Optional[int] = Field(default=3, ge=1, le=10)
    # A model name pins generation to it; None lets llm-service route.
    model: Optional[str] = Field(default=None, max_length=100)


class RetrievedSource(BaseModel):
    document_id: str
    chunk_id: str
    score: float
    text: str


class RoutingInfo(BaseModel):
    decision: str
    difficulty: Optional[float] = None
    fallback_used: bool = False
    fallback_reason: Optional[str] = None


class CacheMatch(BaseModel):
    query: str
    similarity: float


class RagQueryResponse(BaseModel):
    answer: str
    query: str
    top_k: int
    sources: List[RetrievedSource]
    model: Optional[str] = None
    routing: Optional[RoutingInfo] = None
    cost_usd: Optional[float] = None
    key_source: Optional[str] = None
    cached: bool = False
    cache_match: Optional[CacheMatch] = None


class RetrieveResponse(BaseModel):
    query: str
    top_k: int
    sources: List[RetrievedSource]
