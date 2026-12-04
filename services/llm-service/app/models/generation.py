from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class GenerationRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    prompt: str = Field(..., min_length=1)
    max_new_tokens: int = Field(default=128, ge=1, le=512)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    model: Optional[str] = Field(
        default=None,
        description="Explicit model name, or 'auto'/None to let the router decide",
    )


class TokenUsage(BaseModel):
    input_tokens: int
    output_tokens: int
    total_tokens: int


class RoutingInfo(BaseModel):
    decision: str
    difficulty: Optional[float] = None
    fallback_used: bool = False
    fallback_reason: Optional[str] = None


class GenerationResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    generated_text: str
    model_name: str
    provider: str
    # Whose key paid for a hosted model: "user" or "server"; None for local models.
    key_source: Optional[str] = None
    usage: TokenUsage
    # 0 for local models, None when a hosted model has no known price.
    cost_usd: Optional[float] = None
    routing: Optional[RoutingInfo] = None
