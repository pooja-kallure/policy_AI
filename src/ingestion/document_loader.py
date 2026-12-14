
from pathlib import Path
from typing import Any

import pymupdf

from src.app_logging.logger import get_logger
from src.core.exceptions import AppException, ResourceNotFoundError

logger = get_logger(__name__)


def load_pdf(file_path: str | Path) -> list[dict[str, Any]]:
    """
    Extract text from a PDF page by page.

    Returns page content along with source and page metadata.
    """

    pdf_path = Path(file_path)

    if not pdf_path.exists() or not pdf_path.is_file():
        raise ResourceNotFoundError(
            f"PDF file not found: {pdf_path.name}"
        )

    if pdf_path.suffix.lower() != ".pdf":
        raise AppException(
            message="Only PDF files are supported.",
            status_code=415,
            error_code="UNSUPPORTED_FILE_TYPE",
        )

    documents: list[dict[str, Any]] = []

    try:
        with pymupdf.open(str(pdf_path)) as pdf:

            if len(pdf) == 0:
                raise AppException(
                    message="The PDF contains no pages.",
                    status_code=422,
                    error_code="EMPTY_PDF",
                )

            logger.info(
                "Starting PDF ingestion: %s | Pages: %s",
                pdf_path.name,
                len(pdf),
            )

            for page in pdf:
                text = page.get_text("text").strip()

                documents.append(
                    {
                        "page_content": text,
                        "metadata": {
                            "source": pdf_path.name,
                            "page_number": page.number + 1,
                            "extraction_method": "text_extraction",
                        },
                    }
                )

            logger.info(
                "PDF ingestion completed: %s | Pages processed: %s",
                pdf_path.name,
                len(documents),
            )

            return documents

    except AppException:
        raise

    except Exception as exc:
        logger.exception(
            "Failed to load PDF: %s",
            pdf_path.name,
        )

        raise AppException(
            message=f"Unable to read PDF: {pdf_path.name}",
            status_code=422,
            error_code="PDF_PROCESSING_ERROR",
        ) from exc
