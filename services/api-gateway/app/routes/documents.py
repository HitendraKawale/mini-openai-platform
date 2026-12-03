from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status

from app.config import settings
from app.middleware.auth import verify_api_key
from app.services.downstream_client import post

router = APIRouter(prefix="/v1/documents", tags=["documents"])


@router.post("/upload", dependencies=[Depends(verify_api_key)])
async def upload_document(request: Request, file: UploadFile = File(...)):
    contents = await file.read(settings.MAX_UPLOAD_BYTES + 1)
    if len(contents) > settings.MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds the {settings.MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit.",
        )

    return await post(
        f"{settings.RAG_SERVICE_URL}/documents/upload",
        service="RAG service",
        request_id=request.state.request_id,
        files={
            "file": (file.filename, contents, file.content_type or "application/octet-stream")
        },
    )
