import pytest

from src.vectorstore.faiss_store import FAISSVectorStore


# Document storage tests

def test_add_documents_successfully():
    store = FAISSVectorStore()

    documents = [
        {"page_content": "Annual leave policy.", "metadata": {"source": "HR_policy.pdf"}},
        {"page_content": "Sick leave policy.", "metadata": {"source": "HR_policy.pdf"}},
    ]

    embeddings = [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
    ]

    store.add_documents(documents, embeddings)

    assert store.index.ntotal == 2
    assert len(store.documents) == 2
    assert store.index.d == 3


def test_add_documents_rejects_empty_documents():
    store = FAISSVectorStore()

    with pytest.raises(ValueError):
        store.add_documents([], [])


def test_add_documents_rejects_mismatched_counts():
    store = FAISSVectorStore()

    documents = [{"page_content": "Test", "metadata": {}}]
    embeddings = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]

    with pytest.raises(ValueError):
        store.add_documents(documents, embeddings)


def test_add_documents_rejects_invalid_dimensions():
    store = FAISSVectorStore()

    documents = [{"page_content": "Test", "metadata": {}}]
    embeddings = [[0.1, 0.2], [0.3]]

    with pytest.raises(ValueError):
        store.add_documents(documents, embeddings)


# Similarity search tests

def test_search_returns_top_matching_documents():
    store = FAISSVectorStore()

    documents = [
        {"page_content": "Annual leave policy.", "metadata": {"page_number": 1}},
        {"page_content": "Sick leave policy.", "metadata": {"page_number": 2}},
    ]

    embeddings = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]

    store.add_documents(documents, embeddings)

    results = store.search([0.9, 0.1, 0.0], top_k=1)

    assert len(results) == 1
    assert results[0]["document"]["page_content"] == "Annual leave policy."
    assert results[0]["score"] > 0


def test_search_returns_empty_when_index_is_empty():
    store = FAISSVectorStore()

    results = store.search([0.1, 0.2, 0.3])

    assert results == []


def test_search_rejects_invalid_top_k():
    store = FAISSVectorStore()

    store.add_documents(
        [{"page_content": "Test", "metadata": {}}],
        [[0.1, 0.2, 0.3]],
    )

    with pytest.raises(ValueError):
        store.search([0.1, 0.2, 0.3], top_k=0)


def test_search_rejects_wrong_query_dimension():
    store = FAISSVectorStore()

    store.add_documents(
        [{"page_content": "Test", "metadata": {}}],
        [[0.1, 0.2, 0.3]],
    )

    with pytest.raises(ValueError):
        store.search([0.1, 0.2], top_k=1)