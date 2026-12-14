from typing import Any

import faiss
import numpy as np

from src.app_logging.logger import get_logger

logger = get_logger(__name__)


class FAISSVectorStore:
    """Store document embeddings and their original documents."""

    def __init__(self) -> None:
        self.index = None
        self.documents: list[dict[str, Any]] = []

    def add_documents(
        self,
        documents: list[dict[str, Any]],
        embeddings: list[list[float]],
    ) -> None:
        """Add document embeddings and corresponding metadata to FAISS."""

        if not documents:
            raise ValueError("Documents cannot be empty.")

        if len(documents) != len(embeddings):
            raise ValueError(
                "Number of documents must match number of embeddings."
            )

        vectors = np.asarray(embeddings, dtype=np.float32)

        if vectors.ndim != 2:
            raise ValueError("Embeddings must be a two-dimensional array.")

        if not np.isfinite(vectors).all():
            raise ValueError("Embeddings contain invalid numerical values.")

        if vectors.shape[0] != len(documents):
            raise ValueError("Embedding count does not match document count.")

        if self.index is None:
            dimension = vectors.shape[1]
            self.index = faiss.IndexFlatIP(dimension)

        elif vectors.shape[1] != self.index.d:
            raise ValueError("Embedding dimensions do not match FAISS index.")

        self.index.add(vectors)
        self.documents.extend(documents)

        logger.info(
            "Documents added to FAISS | Count: %s | Total: %s",
            len(documents),
            self.index.ntotal,
        )
        
    
    def search(
        self,
        query_embedding: list[float],
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """Retrieve the most similar document chunks."""

        if self.index is None or self.index.ntotal == 0:
            return []

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        query_vector = np.asarray(
            [query_embedding],
            dtype=np.float32,
        )

        if query_vector.ndim != 2 or query_vector.shape[1] != self.index.d:
            raise ValueError(
                "Query embedding dimension does not match FAISS index."
            )

        if not np.isfinite(query_vector).all():
            raise ValueError("Query embedding contains invalid values.")

        scores, indices = self.index.search(
            query_vector,
            min(top_k, self.index.ntotal),
        )

        results = []

        for score, index in zip(scores[0], indices[0]):
            if index < 0:
                continue

            results.append(
                {
                    "document": self.documents[index],
                    "score": float(score),
                }
            )

        logger.info(
            "FAISS search completed | Results: %s",
            len(results),
        )

        return results    