
import pytest

from src.embeddings.embedding_provider import embedding_provider
from src.chunking.text_chunker import DocumentChunker


@pytest.fixture
def chunker():
    return DocumentChunker(chunk_size=200, chunk_overlap=40)


def test_split_long_document(chunker):
    text = "Employee leave policy details. " * 100

    documents = [
        {
            "page_content": text,
            "metadata": {
                "source": "HR_policy.pdf",
                "page_number": 1,
            },
        }
    ]

    chunks = chunker.split_documents(documents)

    assert len(chunks) > 1

    token_counts = [
        embedding_provider.count_tokens(chunk["page_content"])
        for chunk in chunks
    ]

    print("Maximum token count:", max(token_counts))
    print(
        "Oversized chunks:",
        [count for count in token_counts if count > 200],
    )

    assert all(count <= 200 for count in token_counts)


def test_metadata_preservation(chunker):
    documents = [
        {
            "page_content": "Employee leave policy details.",
            "metadata": {
                "source": "HR_policy.pdf",
                "page_number": 5,
            },
        }
    ]

    chunks = chunker.split_documents(documents)

    assert chunks[0]["metadata"]["source"] == "HR_policy.pdf"
    assert chunks[0]["metadata"]["page_number"] == 5
    assert chunks[0]["metadata"]["chunk_index"] == 1


def test_empty_documents(chunker):
    assert chunker.split_documents([]) == []


def test_empty_page_is_skipped(chunker):
    documents = [
        {
            "page_content": "   ",
            "metadata": {
                "source": "HR_policy.pdf",
                "page_number": 1,
            },
        }
    ]

    assert chunker.split_documents(documents) == []


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        DocumentChunker(chunk_size=0)


def test_invalid_chunk_overlap():
    with pytest.raises(ValueError):
        DocumentChunker(chunk_size=200, chunk_overlap=200)
