from fastapi import APIRouter, Depends, Request

from app.config import settings
from app.middleware.auth import verify_api_key
from app.models.embeddings import EmbeddingRequest
from app.services.cache import gateway_cache
from app.services.downstream_client import post

router = APIRouter(prefix="/v1", tags=["embeddings"])


@router.post("/embeddings", dependencies=[Depends(verify_api_key)])
async def create_embeddings(payload: EmbeddingRequest, request: Request):
    downstream_payload = {"input": payload.input}

    cache_key = gateway_cache.make_key("embeddings", downstream_payload)
    if settings.CACHE_ENABLED and (cached := gateway_cache.get(cache_key)) is not None:
        return cached

    result = await post(
        f"{settings.EMBEDDING_SERVICE_URL}/embed",
        service="Embedding service",
        request_id=request.state.request_id,
        json=downstream_payload,
    )

    response_payload = {
        "object": "list",
        "model": result["model_name"],
        "data": [
            {"object": "embedding", "index": item["index"], "embedding": item["embedding"]}
            for item in result["data"]
        ],
        "usage": result["usage"],
    }

    if settings.CACHE_ENABLED:
        gateway_cache.set(cache_key, response_payload, settings.CACHE_TTL_SECONDS)
    return response_payload
