from fastapi import APIRouter

from src.core.config import settings
from src.schemas.health import HealthResponse
from src.app_logging.logger import get_logger
from src.core.exceptions import (
    ResourceNotFoundError,
    ExternalServiceError,
)

router = APIRouter()
logger = get_logger(__name__)


@router.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    logger.info("Health check requested")

    return HealthResponse(
        status="healthy",
        environment=settings.APP_ENV,
    )


@router.get("/", tags=["General"])
async def root():
    logger.info("Root endpoint requested")

    return {
        "message": "Enterprise Policy RAG Chatbot API",
        "environment": settings.APP_ENV,
    }
    
