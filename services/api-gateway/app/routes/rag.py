from fastapi import APIRouter, Depends, Request

from app.config import settings
from app.middleware.auth import verify_api_key
from app.models.rag import RagQueryRequest
from app.services.downstream_client import post
from app.services.provider_keys import provider_keys

router = APIRouter(prefix="/v1/rag", tags=["rag"])


@router.post("/query", dependencies=[Depends(verify_api_key)])
async def rag_query(payload: RagQueryRequest, request: Request):
    return await post(
        f"{settings.RAG_SERVICE_URL}/query",
        service="RAG service",
        request_id=request.state.request_id,
        json=payload.model_dump(),
        extra_headers=provider_keys(request),
    )
