import logging

import httpx
from fastapi import APIRouter, File, HTTPException, Request, UploadFile, status
from starlette.concurrency import run_in_threadpool

from app.models.documents import DocumentUploadResponse
from app.services.chunking import chunk_text
from app.services.clients import downstream_error, embed_texts
from app.services.semantic_cache import semantic_cache
from app.services.store import new_document_id, vector_store
from app.services.text_extractor import TextExtractionError, extract_text

logger = logging.getLogger(__name__)

router = APIRouter(tags=["documents"])


@router.post("/documents/upload", response_model=DocumentUploadResponse)
async def upload_document(request: Request, file: UploadFile = File(...)):
    try:
        text = extract_text(file.filename, await file.read())
    except TextExtractionError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc

    chunks = chunk_text(text)
    try:
        embeddings = await embed_texts(chunks)
    except httpx.HTTPError as exc:
        logger.exception("embedding_service_failed")
        raise downstream_error(exc, "Embedding service") from exc

    document_id = new_document_id()
    try:
        await run_in_threadpool(
            vector_store.add_document_chunks,
            document_id=document_id,
            filename=file.filename,
            chunks=chunks,
            embeddings=embeddings,
        )
    except Exception as exc:
        logger.exception("vector_upsert_failed")
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Vector store (Qdrant) is unavailable."
        ) from exc

    # Cached answers may no longer reflect the corpus once it changes.
    await run_in_threadpool(semantic_cache.clear)

    request.state.document_upload_stats = {"chunk_count": len(chunks)}
    return {
        "document_id": document_id,
        "filename": file.filename,
        "chunk_count": len(chunks),
    }
