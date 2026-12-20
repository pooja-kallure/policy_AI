
from unittest.mock import patch

import pytest

from src.retrieval.retrieval_service import RetrievalService


def test_retrieve_returns_formatted_results():
    service = RetrievalService()

    mock_embedding = [0.1, 0.2, 0.3]

    mock_results = [
        {
            "document": {
                "page_content": "Employees are entitled to annual leave.",
                "metadata": {
                    "source": "HR_policy.pdf",
                    "page_number": 5,
                },
            },
            "score": 0.92,
        }
    ]

    with (
        patch(
            "src.retrieval.retrieval_service.embedding_service.embed_query",
            return_value=mock_embedding,
        ),
        patch(
            "src.retrieval.retrieval_service.vector_store_service.vector_store.search",
            return_value=mock_results,
        ),
    ):
        results = service.retrieve("What is the annual leave policy?")

    assert len(results) == 1
    assert results[0]["content"] == "Employees are entitled to annual leave."
    assert results[0]["metadata"]["page_number"] == 5
    assert results[0]["score"] == 0.92


def test_retrieve_rejects_empty_query():
    service = RetrievalService()

    with pytest.raises(ValueError, match="non-empty string"):
        service.retrieve("")


def test_retrieve_rejects_invalid_top_k():
    service = RetrievalService()

    with pytest.raises(ValueError, match="top_k"):
        service.retrieve("What is the leave policy?", top_k=0)
