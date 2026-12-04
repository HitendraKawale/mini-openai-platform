import logging
import re
import time
import uuid

from qdrant_client import QdrantClient, models

from app.config import settings

logger = logging.getLogger(__name__)

STOPWORDS = frozenset(
    """a an the is are was were be been being am do does did done to of in on
    for with at by from and or what which who whom whose how why when where can
    could should would will shall may might must i you he she it we they me us
    them my your his her its our their this that these those there here get
    gets got about please tell explain""".split()
)
NEGATIONS = frozenset({"not", "no", "never", "without", "nor", "none", "neither"})
CANDIDATES = 3


def content_words(text: str) -> frozenset[str]:
    text = text.lower().replace("n't", " not").replace("cannot", "can not")
    return frozenset(w for w in re.findall(r"[a-z0-9]+", text) if w not in STOPWORDS)


def same_question(query: str, cached_query: str) -> bool:
    """Lexical check applied after the embedding similarity check passes.

    MiniLM scores some questions with opposite meanings as near-identical:
    "chunks too large" vs "too small" is 0.974, and "why do chunks overlap"
    vs "why do chunks not overlap" is 0.990. Both clear the 0.95 threshold.
    A rewording may add or drop words. It may not swap a content word for
    another one, and it may not add or remove a negation.
    """
    a, b = content_words(query), content_words(cached_query)
    if (a ^ b) & NEGATIONS:
        return False
    return a <= b or b <= a


class SemanticCache:
    """Caches RAG answers keyed by query embedding.

    A new query with the same top_k and requested model is served a cached
    answer, skipping
    retrieval and generation, when two checks pass: its cosine similarity
    to a cached query is at or above the threshold, and same_question()
    accepts the pair. Entries expire after the TTL. Every document upload
    clears the cache.
    """

    def __init__(self) -> None:
        self.client: QdrantClient | None = None
        self.collection_name = settings.SEMANTIC_CACHE_COLLECTION_NAME
        self.vector_size = settings.VECTOR_SIZE
        self.similarity_threshold = settings.SEMANTIC_CACHE_SIMILARITY_THRESHOLD
        self.ttl_seconds = settings.SEMANTIC_CACHE_TTL_SECONDS

    @property
    def enabled(self) -> bool:
        return settings.SEMANTIC_CACHE_ENABLED

    def initialize(self) -> None:
        if not self.enabled:
            logger.info("semantic_cache_disabled")
            return

        self.client = QdrantClient(
            url=settings.QDRANT_URL,
            timeout=settings.QDRANT_TIMEOUT_SECONDS,
        )
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.vector_size,
                    distance=models.Distance.COSINE,
                ),
            )
            logger.info(
                "semantic_cache_collection_created",
                extra={"collection_name": self.collection_name},
            )

    def lookup(
        self, query: str, query_embedding: list[float], top_k: int, requested_model: str | None
    ) -> dict | None:
        if not self.enabled or self.client is None:
            return None

        try:
            results = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_embedding,
                limit=CANDIDATES,
                with_payload=True,
                score_threshold=self.similarity_threshold,
                query_filter=models.Filter(
                    must=[
                        models.FieldCondition(key="top_k", match=models.MatchValue(value=top_k)),
                        # An answer from one model is never served as another's.
                        models.FieldCondition(
                            key="requested_model",
                            match=models.MatchValue(value=requested_model or "auto"),
                        ),
                    ]
                ),
            )
        except Exception:
            logger.exception("semantic_cache_lookup_failed")
            return None

        now = time.time()
        expired = []
        hit = None
        for point in results:
            payload = point.payload or {}
            if now - float(payload.get("created_at", 0.0)) > self.ttl_seconds:
                expired.append(point.id)
                continue
            if not same_question(query, payload.get("query", "")):
                logger.info(
                    "semantic_cache_guard_rejected",
                    extra={"similarity": point.score, "matched_query": payload.get("query")},
                )
                continue
            hit = {
                "answer": payload.get("answer", ""),
                "sources": payload.get("sources", []),
                "model": payload.get("model"),
                "matched_query": payload.get("query", ""),
                "similarity": round(point.score, 4),
                "generation_seconds": float(payload.get("generation_seconds", 0.0)),
            }
            break

        if expired:
            try:
                self.client.delete(
                    collection_name=self.collection_name,
                    points_selector=models.PointIdsList(points=expired),
                )
            except Exception:
                logger.exception("semantic_cache_expiry_delete_failed")

        return hit

    def store(
        self,
        query: str,
        query_embedding: list[float],
        top_k: int,
        requested_model: str | None,
        answer: str,
        sources: list[dict],
        model: str | None,
        generation_seconds: float,
    ) -> None:
        if not self.enabled or self.client is None:
            return

        try:
            self.client.upsert(
                collection_name=self.collection_name,
                points=[
                    models.PointStruct(
                        id=str(uuid.uuid4()),
                        vector=query_embedding,
                        payload={
                            "query": query,
                            "top_k": top_k,
                            "requested_model": requested_model or "auto",
                            "answer": answer,
                            "sources": sources,
                            "model": model,
                            "generation_seconds": generation_seconds,
                            "created_at": time.time(),
                        },
                    )
                ],
                wait=False,
            )
        except Exception:
            logger.exception("semantic_cache_store_failed")

    def clear(self) -> None:
        """Drop all cached answers. Called when documents change, since
        previously generated answers may no longer reflect the corpus."""
        if not self.enabled or self.client is None:
            return

        try:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(filter=models.Filter()),
            )
            logger.info("semantic_cache_cleared")
        except Exception:
            logger.exception("semantic_cache_clear_failed")


semantic_cache = SemanticCache()
