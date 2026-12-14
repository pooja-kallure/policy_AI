
import hashlib
from pathlib import Path
from typing import Any

from src.app_logging.logger import get_logger
from src.ingestion.document_loader import load_pdf
from src.ingestion.document_validator import validate_documents
from src.chunking.text_chunker import document_chunker

logger = get_logger(__name__)


class DocumentIngestionService:
    """Coordinates PDF loading, validation and chunking."""

    def ingest_pdf(self, file_path: str | Path) -> list[dict[str, Any]]:
        """Process a PDF and return validated text chunks."""

        pdf_path = Path(file_path)

        logger.info("Starting document ingestion: %s", pdf_path.name)

        # Step 1: Extract text from the PDF.
        extracted_documents = load_pdf(pdf_path)

        # Step 2: Validate extracted documents.
        validated_documents = validate_documents(extracted_documents)

        # Step 3: Split validated documents into chunks.
        chunks = document_chunker.split_documents(validated_documents)

        # Step 4: Generate deterministic IDs for each chunk.
        for chunk in chunks:
            metadata = chunk["metadata"]

            unique_value = (
                f"{metadata['source']}:"
                f"{metadata['page_number']}:"
                f"{metadata['chunk_index']}:"
                f"{chunk['page_content']}"
            )

            chunk["metadata"]["chunk_id"] = hashlib.sha256(
                unique_value.encode("utf-8")
            ).hexdigest()

        logger.info(
            "Document ingestion completed | File: %s | Pages: %s | Chunks: %s",
            pdf_path.name,
            len(validated_documents),
            len(chunks),
        )

        return chunks


document_ingestion_service = DocumentIngestionService()
