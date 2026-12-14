import pytest

from src.embeddings.embedding_service import embedding_service


def test_embed_documents():
    result = embedding_service.embed_documents(
        ["Employees are eligible for annual leave."]
    )

    assert len(result) == 1
    assert len(result[0]) == 384


def test_embed_query():
    result = embedding_service.embed_query(
        "How many annual leave days are available?"
    )

    assert isinstance(result, list)
    assert len(result) == 384


def test_embed_documents_with_empty_list():
    result = embedding_service.embed_documents([])

    assert result == []


def test_embed_query_rejects_empty_input():
    with pytest.raises(ValueError):
        embedding_service.embed_query("")


def test_embed_query_rejects_whitespace():
    with pytest.raises(ValueError):
        embedding_service.embed_query("   ")