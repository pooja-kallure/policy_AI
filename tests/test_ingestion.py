
import pymupdf
import pytest

from src.core.exceptions import AppException, ResourceNotFoundError
from src.ingestion.document_loader import load_pdf
from src.ingestion.document_validator import validate_documents


@pytest.fixture
def sample_pdf(tmp_path):
    """Create a temporary PDF for testing."""
    pdf_path = tmp_path / "sample.pdf"

    with pymupdf.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 72), "Employee leave policy")
        pdf.save(pdf_path)

    return pdf_path


def test_load_valid_pdf(sample_pdf):
    documents = load_pdf(sample_pdf)

    assert len(documents) == 1
    assert "Employee leave policy" in documents[0]["page_content"]
    assert documents[0]["metadata"]["source"] == "sample.pdf"
    assert documents[0]["metadata"]["page_number"] == 1


def test_load_missing_pdf():
    with pytest.raises(ResourceNotFoundError):
        load_pdf("missing.pdf")


def test_load_unsupported_file_type(tmp_path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("Sample content")

    with pytest.raises(AppException) as exc_info:
        load_pdf(file_path)

    assert exc_info.value.error_code == "UNSUPPORTED_FILE_TYPE"


def test_validate_documents():
    documents = [
        {
            "page_content": "Employee leave policy",
            "metadata": {
                "source": "sample.pdf",
                "page_number": 1,
            },
        },
        {
            "page_content": "",
            "metadata": {
                "source": "sample.pdf",
                "page_number": 2,
            },
        },
    ]

    valid_documents = validate_documents(documents)

    assert len(valid_documents) == 1
    assert valid_documents[0]["metadata"]["page_number"] == 1


def test_validate_empty_documents():
    with pytest.raises(AppException) as exc_info:
        validate_documents([])

    assert exc_info.value.error_code == "EMPTY_DOCUMENTS"


def test_validate_no_valid_documents():
    documents = [
        {
            "page_content": "   ",
            "metadata": {
                "source": "sample.pdf",
                "page_number": 1,
            },
        }
    ]

    with pytest.raises(AppException) as exc_info:
        validate_documents(documents)

    assert exc_info.value.error_code == "NO_VALID_DOCUMENTS"
