from sentence_transformers import SentenceTransformer

from src.core.config import settings
from src.app_logging.logger import get_logger

logger = get_logger(__name__)


class EmbeddingProvider:
    """Load the embedding model and generate text embeddings."""

    def __init__(self) -> None:
        self.model = SentenceTransformer(
            settings.EMBEDDING_MODEL_NAME,
            device=settings.EMBEDDING_DEVICE,
        )

        logger.info(
            "Embedding model loaded: %s",
            settings.EMBEDDING_MODEL_NAME,
        )
        
    
    def count_tokens(self, text: str) -> int:
        """Count tokens using the embedding model's tokenizer."""

        if not isinstance(text, str) or not text.strip():
            return 0

        tokens = self.model.tokenizer(
            text,
            add_special_tokens=True,
            truncation=False,
        )

        return len(tokens["input_ids"])


    def generate_embeddings(
        self,
        texts: list[str],
    ) -> list[list[float]]:
        """Convert multiple text inputs into embedding vectors."""

        if not texts:
            return []

        if not all(isinstance(text, str) and text.strip() for text in texts):
            raise ValueError(
                "All inputs must be non-empty strings."
            )

        embeddings = self.model.encode(
            texts,
            batch_size=settings.EMBEDDING_BATCH_SIZE,
            normalize_embeddings=settings.EMBEDDING_NORMALIZE,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        return embeddings.tolist()


embedding_provider = EmbeddingProvider()