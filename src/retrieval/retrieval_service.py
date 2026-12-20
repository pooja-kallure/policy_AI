
from typing import Any

from src.app_logging.logger import get_logger
from src.embeddings.embedding_service import embedding_service
from src.vectorstore.vector_store_service import vector_store_service

logger = get_logger(__name__)


class RetrievalService:
    def retrieve(
        self,
        query: str,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        # Convert the user's question into an embedding.
        query_embedding = embedding_service.embed_query(query)

        # Find the most relevant document chunks in FAISS.
        results = vector_store_service.vector_store.search(
            query_embedding=query_embedding,
            top_k=top_k,
        )

        retrieved_documents = []

        for result in results:
            document = result["document"]

            retrieved_documents.append(
                {
                    "content": document["page_content"],
                    "metadata": document.get("metadata", {}),
                    "score": result["score"],
                }
            )

        logger.info(
            "Document retrieval completed | Results: %s",
            len(retrieved_documents),
        )

        return retrieved_documents


retrieval_service = RetrievalService()
