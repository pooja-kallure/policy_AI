
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.app_logging.logger import get_logger
from src.embeddings.embedding_provider import embedding_provider

logger = get_logger(__name__)


class DocumentChunker:
    """Split documents into chunks within the embedding token limit."""

    def __init__(
        self,
        chunk_size: int = 400,
        chunk_overlap: int = 60,
    ) -> None:

        if chunk_size <= 0:
            raise ValueError("Chunk size must be greater than zero.")

        if chunk_overlap < 0:
            raise ValueError("Chunk overlap cannot be negative.")

        if chunk_overlap >= chunk_size:
            raise ValueError(
                "Chunk overlap must be smaller than chunk size."
            )

        tokenizer = embedding_provider.model.tokenizer

        # Reserve space for BGE special tokens.
        special_tokens = tokenizer.num_special_tokens_to_add(pair=False)
        effective_chunk_size = chunk_size - special_tokens

        if effective_chunk_size <= chunk_overlap:
            raise ValueError(
                "Chunk size must leave enough room after special tokens "
                "for the configured overlap."
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        self.splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
            tokenizer,
            chunk_size=effective_chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            keep_separator=True,
        )

        logger.info(
            "Document chunker initialized | Token limit: %s | "
            "Effective content limit: %s | Overlap: %s",
            chunk_size,
            effective_chunk_size,
            chunk_overlap,
        )

    def split_documents(
        self,
        documents: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:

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
