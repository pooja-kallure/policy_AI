from src.app_logging.logger import get_logger
from src.embeddings.embedding_provider import embedding_provider

logger = get_logger(__name__)


class EmbeddingService:
    """Provide embeddings for documents and search queries."""

    QUERY_INSTRUCTION = (
        "Represent this sentence for searching relevant passages: "
    )

    def embed_documents(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """Generate embeddings for document chunks."""

        if not texts:
            return []

        embeddings = embedding_provider.generate_embeddings(texts)

        logger.info(
            "Document embeddings generated | Count: %s",
            len(embeddings),
        )

        return embeddings

    def embed_query(self, query: str) -> list[float]:
        """Generate an embedding for a user search query."""

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        instructed_query = self.QUERY_INSTRUCTION + query.strip()

        embedding = embedding_provider.generate_embeddings(
            [instructed_query]
        )

        logger.info("Query embedding generated.")

        return embedding[0]


embedding_service = EmbeddingService()