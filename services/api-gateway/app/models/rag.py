from typing import Optional

from pydantic import BaseModel, Field


class RagQueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=3, ge=1, le=10)
    # A model name pins generation to it; omitted lets the router decide.
    model: Optional[str] = Field(default=None, max_length=100)
