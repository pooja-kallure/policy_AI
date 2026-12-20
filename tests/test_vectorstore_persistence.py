
import pytest

from src.vectorstore.faiss_store import FAISSVectorStore


def test_save_and_load_faiss_index(tmp_path):
    documents = [
        {
            "page_content": "Annual leave policy.",
            "metadata": {"source": "HR_policy.pdf", "page_number": 1},
        },
        {
            "page_content": "Sick leave policy.",
            "metadata": {"source": "HR_policy.pdf", "page_number": 2},
        },
    ]

    embeddings = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]

    original_store = FAISSVectorStore()
    original_store.add_documents(documents, embeddings)

    original_store.save(tmp_path)

    restored_store = FAISSVectorStore()
    restored_store.load(tmp_path)

    assert restored_store.index.ntotal == 2
    assert restored_store.documents == documents


def test_search_after_loading_faiss_index(tmp_path):
    documents = [
        {
            "page_content": "Annual leave policy.",
            "metadata": {"source": "HR_policy.pdf", "page_number": 1},
        },
        {
            "page_content": "Sick leave policy.",
            "metadata": {"source": "HR_policy.pdf", "page_number": 2},
        },
    ]

    embeddings = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]

    original_store = FAISSVectorStore()
    original_store.add_documents(documents, embeddings)
    original_store.save(tmp_path)

    restored_store = FAISSVectorStore()
    restored_store.load(tmp_path)

    results = restored_store.search([1.0, 0.0, 0.0], top_k=1)

    assert len(results) == 1
    assert results[0]["document"]["page_content"] == "Annual leave policy."


def test_load_raises_error_when_files_are_missing(tmp_path):
    store = FAISSVectorStore()

    with pytest.raises(FileNotFoundError):
        store.load(tmp_path)


def test_save_rejects_empty_index(tmp_path):
    store = FAISSVectorStore()

    with pytest.raises(ValueError):
        store.save(tmp_path)
