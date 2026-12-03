from typing import List, Optional

from pydantic import BaseModel, Field


class RagQueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: Optional[int] = Field(default=3, ge=1, le=10)


class RetrievedSource(BaseModel):
    document_id: str
    chunk_id: str
    score: float
    text: str


class RoutingInfo(BaseModel):
    decision: str
    difficulty: Optional[float] = None
    fallback_used: bool = False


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
    cached: bool = False
    cache_match: Optional[CacheMatch] = None


class RetrieveResponse(BaseModel):
    query: str
    top_k: int
    sources: List[RetrievedSource]
