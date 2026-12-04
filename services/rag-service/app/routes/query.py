import logging
import time

import httpx
from fastapi import APIRouter, HTTPException, Request, status
from starlette.concurrency import run_in_threadpool

from app.config import settings
from app.models.query import RagQueryRequest, RagQueryResponse, RetrieveResponse
from app.services.clients import downstream_error, embed_texts, forwarded_keys, generate_answer
from app.services.prompt_builder import build_rag_prompt
from app.services.semantic_cache import semantic_cache
from app.services.store import vector_store

logger = logging.getLogger(__name__)

router = APIRouter(tags=["query"])

INSUFFICIENT_CONTEXT_MARKERS = (
    "not contain enough information",
    "does not contain enough",
    "not enough information",
)


def looks_insufficient(answer: str) -> bool:
    lowered = answer.lower()
    return any(marker in lowered for marker in INSUFFICIENT_CONTEXT_MARKERS)


async def embed_query(query: str) -> list[float]:
    try:
        return (await embed_texts([query]))[0]
    except httpx.HTTPError as exc:
        logger.exception("embedding_service_failed")
        raise downstream_error(exc, "Embedding service") from exc


async def retrieve(query_embedding: list[float], top_k: int) -> list[dict]:
    try:
        retrieved = await run_in_threadpool(vector_store.search, query_embedding, top_k)
    except Exception as exc:
        logger.exception("vector_search_failed")
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE, "Vector store (Qdrant) is unavailable."
        ) from exc
    if not retrieved:
        # Search has no score cutoff, so an empty result means an empty collection.
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST,
            "No documents have been indexed yet. Upload a .txt or .md file first.",
        )
    return retrieved


def as_sources(retrieved: list[dict]) -> list[dict]:
    return [
        {
            "document_id": item["document_id"],
            "chunk_id": item["chunk_id"],
            "score": item["score"],
            "text": item["text"],
        }
        for item in retrieved
    ]


@router.post("/query", response_model=RagQueryResponse)
async def rag_query(payload: RagQueryRequest, request: Request):
    top_k = payload.top_k or settings.DEFAULT_TOP_K
    query_embedding = await embed_query(payload.query)

    cached = await run_in_threadpool(
        semantic_cache.lookup, payload.query, query_embedding, top_k, payload.model
    )
    if cached is not None:
        logger.info(
            "semantic_cache_hit",
            extra={"similarity": cached["similarity"], "matched_query": cached["matched_query"]},
        )
        request.state.query_stats = {
            "cache_hit": True,
            "latency_saved_seconds": cached["generation_seconds"],
        }
        return {
            "answer": cached["answer"],
            "query": payload.query,
            "top_k": top_k,
            "sources": cached["sources"],
            "model": cached["model"],
            "cost_usd": 0.0,
            "cached": True,
            "cache_match": {
                "query": cached["matched_query"],
                "similarity": cached["similarity"],
            },
        }

    retrieved = await retrieve(query_embedding, top_k)
    prompt = build_rag_prompt(payload.query, [item["text"] for item in retrieved])

    generation_start = time.perf_counter()
    try:
        generation = await generate_answer(
            prompt, model=payload.model, key_headers=forwarded_keys(request.headers)
        )
    except httpx.HTTPError as exc:
        logger.exception("llm_service_failed")
        raise downstream_error(exc, "LLM service") from exc
    generation_seconds = time.perf_counter() - generation_start

    answer = generation["generated_text"]
    sources = as_sources(retrieved)
    await run_in_threadpool(
        semantic_cache.store,
        query=payload.query,
        query_embedding=query_embedding,
        top_k=top_k,
        requested_model=payload.model,
        answer=answer,
        sources=sources,
        model=generation["model_name"],
        generation_seconds=generation_seconds,
    )

    request.state.query_stats = {
        "cache_hit": False,
        "top_score": retrieved[0]["score"],
        "insufficient_context": looks_insufficient(answer),
    }
    return {
        "answer": answer,
        "query": payload.query,
        "top_k": top_k,
        "sources": sources,
        "model": generation["model_name"],
        "routing": generation.get("routing"),
        "cost_usd": generation.get("cost_usd"),
        "key_source": generation.get("key_source"),
        "cached": False,
    }


@router.post("/retrieve", response_model=RetrieveResponse)
async def retrieve_only(payload: RagQueryRequest, request: Request):
    """Retrieval without generation. The evaluation harness uses it to grade
    retrieval quality in CI, where no LLM is available."""
    top_k = payload.top_k or settings.DEFAULT_TOP_K
    query_embedding = await embed_query(payload.query)
    retrieved = await retrieve(query_embedding, top_k)

    request.state.retrieval_stats = {"top_score": retrieved[0]["score"]}
    return {"query": payload.query, "top_k": top_k, "sources": as_sources(retrieved)}
