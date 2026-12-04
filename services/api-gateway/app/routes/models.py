from fastapi import APIRouter, Depends, Request

from app.config import settings
from app.middleware.auth import verify_api_key
from app.services.downstream_client import get
from app.services.provider_keys import provider_keys

router = APIRouter(prefix="/v1", tags=["models"])


@router.get("/models", dependencies=[Depends(verify_api_key)])
async def list_models(request: Request):
    """OpenAI-shaped model list. `usable` says whether a hosted model has a key
    (the caller's or the server's) right now."""
    result = await get(
        f"{settings.LLM_SERVICE_URL}/models",
        service="LLM service",
        request_id=request.state.request_id,
        extra_headers=provider_keys(request),
    )
    return {
        "object": "list",
        "data": [
            {
                "id": model["id"],
                "object": "model",
                "created": 0,
                "owned_by": model["provider"],
                "tier": model["tier"],
                "usable": model["usable"],
            }
            for model in result["models"]
        ],
    }
