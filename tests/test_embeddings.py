import pytest

from src.embeddings.embedding_provider import embedding_provider


def test_generate_embeddings_returns_384_dimensions():
    """Verify that valid text produces a 384-dimensional vector."""

    result = embedding_provider.generate_embeddings(
        ["What is the leave policy?"]
    )

    assert len(result) == 1
    assert len(result[0]) == 384


def test_generate_embeddings_with_empty_list():
    """Verify that empty input returns an empty list."""

    result = embedding_provider.generate_embeddings([])

    assert result == []


def test_generate_embeddings_rejects_invalid_text():
    """Verify that empty strings are rejected."""

    with pytest.raises(ValueError):
        embedding_provider.generate_embeddings([""])