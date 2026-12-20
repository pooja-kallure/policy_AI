
from unittest.mock import MagicMock, patch

from src.vectorstore.vector_store_service import VectorStoreService


def test_index_pdf_successfully():
    chunks = [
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
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6],
    ]

    service = VectorStoreService()

    with (
        patch(
            "src.vectorstore.vector_store_service.document_ingestion_service"
        ) as mock_ingestion,
        patch(
            "src.vectorstore.vector_store_service.embedding_service"
        ) as mock_embedding,
    ):
        mock_ingestion.ingest_pdf.return_value = chunks
        mock_embedding.embed_documents.return_value = embeddings

        indexed_count = service.index_pdf("HR_policy.pdf")

    assert indexed_count == 2
    assert service.vector_store.index.ntotal == 2
    assert len(service.vector_store.documents) == 2

    mock_ingestion.ingest_pdf.assert_called_once_with("HR_policy.pdf")
    mock_embedding.embed_documents.assert_called_once_with(
        ["Annual leave policy.", "Sick leave policy."]
    )


def test_index_pdf_with_no_chunks():
    service = VectorStoreService()

    with patch(
        "src.vectorstore.vector_store_service.document_ingestion_service"
    ) as mock_ingestion:
        mock_ingestion.ingest_pdf.return_value = []

        indexed_count = service.index_pdf("empty.pdf")

    assert indexed_count == 0
    assert service.vector_store.index is None


def test_index_pdf_propagates_embedding_error():
    chunks = [
        {
            "page_content": "Annual leave policy.",
            "metadata": {"source": "HR_policy.pdf", "page_number": 1},
        }
    ]

    service = VectorStoreService()

    with (
        patch(
            "src.vectorstore.vector_store_service.document_ingestion_service"
        ) as mock_ingestion,
        patch(
            "src.vectorstore.vector_store_service.embedding_service"
        ) as mock_embedding,
    ):
        mock_ingestion.ingest_pdf.return_value = chunks
        mock_embedding.embed_documents.side_effect = RuntimeError(
            "Embedding generation failed"
        )

        try:
            service.index_pdf("HR_policy.pdf")
            assert False, "Expected RuntimeError was not raised."
        except RuntimeError as exc:
            assert str(exc) == "Embedding generation failed"



def test_save_index_calls_vector_store_save(tmp_path):
    service = VectorStoreService()

    with patch(
        "src.vectorstore.vector_store_service.VECTOR_STORE_PATH",
        tmp_path,
    ):
        with patch.object(service.vector_store, "save") as mock_save:
            service.save_index()

    mock_save.assert_called_once_with(tmp_path)


def test_load_index_calls_vector_store_load(tmp_path):
    service = VectorStoreService()

    with patch(
        "src.vectorstore.vector_store_service.VECTOR_STORE_PATH",
        tmp_path,
    ):
        with patch.object(service.vector_store, "load") as mock_load:
            service.load_index()

    mock_load.assert_called_once_with(tmp_path)
