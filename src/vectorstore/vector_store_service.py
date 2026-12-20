
from pathlib import Path
from typing import Any

from src.app_logging.logger import get_logger
from src.embeddings.embedding_service import embedding_service
from src.ingestion.ingestion_service import document_ingestion_service
from src.vectorstore.faiss_store import FAISSVectorStore

logger = get_logger(__name__)
VECTOR_STORE_PATH = Path("data/vector_store")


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
    
    
    def save_index(self) -> None:
        """Persist the FAISS index and document metadata."""

        self.vector_store.save(VECTOR_STORE_PATH)

        logger.info("Vector store persistence completed.")

    def load_index(self) -> None:
        """Load the previously saved FAISS index and metadata."""

        self.vector_store.load(VECTOR_STORE_PATH)

        logger.info("Vector store restored successfully.")
        
    def load_index_if_available(self) -> bool:
        index_path = VECTOR_STORE_PATH / "faiss.index"
        metadata_path = VECTOR_STORE_PATH / "documents.json"

        if not index_path.exists() and not metadata_path.exists():
            logger.warning("No saved vector store found.")
            return False

        if not index_path.exists() or not metadata_path.exists():
            raise FileNotFoundError("Incomplete vector store.")

        self.load_index()
        return True
        
    

vector_store_service = VectorStoreService()
