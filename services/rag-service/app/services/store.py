import logging
import uuid

from qdrant_client import QdrantClient, models

from app.config import settings

logger = logging.getLogger(__name__)


class QdrantVectorStore:
    """Document chunks in one Qdrant collection.

    qdrant-client's QdrantClient is synchronous; async routes call these
    methods through run_in_threadpool so they do not block the event loop.
    """

    def __init__(self) -> None:
        self.client: QdrantClient | None = None
        self.collection_name = settings.QDRANT_COLLECTION_NAME
        self.vector_size = settings.VECTOR_SIZE

    def initialize(self) -> None:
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
                "qdrant_collection_created",
                extra={"collection_name": self.collection_name},
            )

    def add_document_chunks(
        self,
        document_id: str,
        filename: str,
        chunks: list[str],
        embeddings: list[list[float]],
    ) -> None:
        points = [
            models.PointStruct(
                id=str(uuid.uuid4()),
                vector=embedding,
                payload={
                    "document_id": document_id,
                    "filename": filename,
                    "chunk_id": f"{document_id}_chunk_{idx}",
                    "text": chunk,
                },
            )
            for idx, (chunk, embedding) in enumerate(zip(chunks, embeddings))
        ]
        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )

    def search(self, query_embedding: list[float], top_k: int) -> list[dict]:
        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_embedding,
            limit=top_k,
            with_payload=True,
        )
        return [
            {
                "document_id": (point.payload or {}).get("document_id"),
                "filename": (point.payload or {}).get("filename"),
                "chunk_id": (point.payload or {}).get("chunk_id"),
                "text": (point.payload or {}).get("text"),
                "score": point.score,
            }
            for point in results
        ]


vector_store = QdrantVectorStore()


def new_document_id() -> str:
    return f"doc_{uuid.uuid4().hex[:10]}"
