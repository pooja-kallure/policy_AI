
from typing import Any

from src.app_logging.logger import get_logger
from src.embeddings.embedding_service import embedding_service
from src.ingestion.ingestion_service import document_ingestion_service
from src.vectorstore.faiss_store import FAISSVectorStore

logger = get_logger(__name__)


class VectorStoreService:
    """Coordinate document ingestion, embedding generation and storage."""

    def __init__(self) -> None:
        self.vector_store = FAISSVectorStore()

    def index_pdf(self, file_path: str) -> int:
        """Ingest a PDF, generate embeddings and store its chunks."""

        chunks = document_ingestion_service.ingest_pdf(file_path)

        if not chunks:
            logger.warning("No chunks available for indexing.")
            return 0

        texts = [
            chunk["page_content"]
            for chunk in chunks
        ]

        embeddings = embedding_service.embed_documents(texts)

        self.vector_store.add_documents(
            documents=chunks,
            embeddings=embeddings,
        )

        logger.info(
            "PDF indexed successfully | Chunks: %s",
            len(chunks),
        )

        return len(chunks)


vector_store_service = VectorStoreService()
