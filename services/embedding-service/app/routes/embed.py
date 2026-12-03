import logging

from fastapi import APIRouter, HTTPException, Request, status
from starlette.concurrency import run_in_threadpool

from app.config import settings
from app.models.embeddings import EmbeddingRequest, EmbeddingResponse
from app.services.embedding_registry import embedding_registry

logger = logging.getLogger(__name__)

router = APIRouter(tags=["embeddings"])


@router.post("/embed", response_model=EmbeddingResponse)
async def create_embeddings(payload: EmbeddingRequest, request: Request):
    texts = payload.input if isinstance(payload.input, list) else [payload.input]
    normalize = (
        payload.normalize if payload.normalize is not None else settings.NORMALIZE_EMBEDDINGS
    )

    try:
        # encode() is CPU-bound; running it on the event loop would stall
        # every other request, including health checks, until it finished.
        result = await run_in_threadpool(
            embedding_registry.embed, texts=texts, normalize=normalize
        )
    except Exception as exc:
        logger.exception("embedding_failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Embedding failed. See embedding-service logs.",
        ) from exc

    request.state.embedding_usage = result["usage"]
    return result
