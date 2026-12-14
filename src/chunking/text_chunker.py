
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.app_logging.logger import get_logger

logger = get_logger(__name__)


class DocumentChunker:
    """Split page-level documents into smaller text chunks."""

    def __init__(
        self,
        chunk_size: int = 2000,
        chunk_overlap: int = 400,
    ) -> None:

        if chunk_size <= 0:
            raise ValueError("Chunk size must be greater than zero.")

        if chunk_overlap < 0:
            raise ValueError("Chunk overlap cannot be negative.")

        if chunk_overlap >= chunk_size:
            raise ValueError(
                "Chunk overlap must be smaller than chunk size."
            )

        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
            keep_separator=True,
        )

        logger.info(
            "Document chunker initialized | Chunk size: %s | Overlap: %s",
            chunk_size,
            chunk_overlap,
        )

    def split_documents(
        self,
        documents: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Split documents and preserve their metadata."""

        if not documents:
            logger.warning("No documents received for chunking.")
            return []

        chunks = []

        for document in documents:
            page_content = document.get("page_content", "")
            metadata = document.get("metadata", {})

            if not isinstance(page_content, str) or not page_content.strip():
                logger.warning("Skipping empty or invalid document.")
                continue

            split_texts = self.splitter.split_text(page_content)

            for index, chunk_text in enumerate(split_texts, start=1):
                chunks.append(
                    {
                        "page_content": chunk_text,
                        "metadata": {
                            **metadata,
                            "chunk_index": index,
                        },
                    }
                )

        logger.info(
            "Chunking completed | Input pages: %s | Output chunks: %s",
            len(documents),
            len(chunks),
        )

        return chunks


document_chunker = DocumentChunker()
