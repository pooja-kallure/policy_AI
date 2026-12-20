
from typing import Any


class RetrievalEvaluator:
    """Evaluate retrieval quality using Precision@K, Recall@K, and MRR."""

    def precision_at_k(
        self,
        retrieved_pages: list[int],
        expected_pages: list[int],
        k: int = 3,
    ) -> float:
        if k <= 0:
            raise ValueError("k must be greater than zero.")

        if not expected_pages:
            raise ValueError("Expected pages cannot be empty.")

        top_k_pages = retrieved_pages[:k]
        relevant_count = sum(
            1 for page in top_k_pages if page in expected_pages
        )

        return relevant_count / k

    def recall_at_k(
        self,
        retrieved_pages: list[int],
        expected_pages: list[int],
        k: int = 3,
    ) -> float:
        if k <= 0:
            raise ValueError("k must be greater than zero.")

        if not expected_pages:
            raise ValueError("Expected pages cannot be empty.")

        top_k_pages = retrieved_pages[:k]
        relevant_count = len(set(top_k_pages) & set(expected_pages))

        return relevant_count / len(set(expected_pages))

    def mean_reciprocal_rank(
        self,
        retrieved_pages: list[int],
        expected_pages: list[int],
    ) -> float:
        if not expected_pages:
            raise ValueError("Expected pages cannot be empty.")

        expected_set = set(expected_pages)

        for rank, page in enumerate(retrieved_pages, start=1):
            if page in expected_set:
                return 1.0 / rank

        return 0.0

    def evaluate(
        self,
        retrieved_results: list[dict[str, Any]],
        expected_pages: list[int],
        k: int = 3,
    ) -> dict[str, float]:
        retrieved_pages = [
            result["metadata"]["page_number"]
            for result in retrieved_results
            if result.get("metadata", {}).get("page_number") is not None
        ]

        return {
            "precision_at_k": self.precision_at_k(
                retrieved_pages, expected_pages, k
            ),
            "recall_at_k": self.recall_at_k(
                retrieved_pages, expected_pages, k
            ),
            "mrr": self.mean_reciprocal_rank(
                retrieved_pages, expected_pages
            ),
        }


retrieval_evaluator = RetrievalEvaluator()
