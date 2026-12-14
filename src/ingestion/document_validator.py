
from typing import Any

from src.app_logging.logger import get_logger
from src.core.exceptions import AppException

logger = get_logger(__name__)


def validate_documents(
    documents: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Validate extracted documents before passing them to chunking.
    """

    if not documents:
        raise AppException(
            message="No documents were provided for validation.",
            status_code=422,
            error_code="EMPTY_DOCUMENTS",
        )

    valid_documents = []
    empty_pages = 0

    for document in documents:

        page_content = document.get("page_content", "")
        metadata = document.get("metadata", {})

        if not isinstance(page_content, str):
            logger.warning("Invalid page content type. Skipping document.")
            continue

        if not page_content.strip():
            empty_pages += 1
            continue

        if not isinstance(metadata, dict):
            logger.warning("Invalid document metadata. Skipping document.")
            continue

        if not metadata.get("source") or not metadata.get("page_number"):
            logger.warning("Missing source or page number. Skipping document.")
            continue

        valid_documents.append(document)

    if not valid_documents:
        raise AppException(
            message="No valid text content found in the documents.",
            status_code=422,
            error_code="NO_VALID_DOCUMENTS",
        )

    logger.info(
        "Document validation completed | Valid pages: %s | Empty pages: %s",
        len(valid_documents),
        empty_pages,
    )

    return valid_documents
