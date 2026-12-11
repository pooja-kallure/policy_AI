from fastapi import APIRouter

from src.schemas.chat import ChatRequest, ChatResponse
from src.app_logging.logger import get_logger

router = APIRouter()
logger = get_logger(__name__)


@router.post(
    "/chat",
    response_model=ChatResponse,
    tags=["Chat"],
)
async def chat(request: ChatRequest):
    logger.info("Chat request received")

    return ChatResponse(
        answer="Chat endpoint is working. RAG integration is pending.",
        sources=[],
    )
