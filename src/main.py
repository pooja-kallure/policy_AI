from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.core.config import settings
from src.app_logging.logger import setup_logging, get_logger
from src.api.router import api_router
from src.core.exception_handlers import register_exception_handlers
from src.vectorstore.vector_store_service import vector_store_service

setup_logging()
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Application starting")
    
    vector_store_service.load_index_if_available()

    yield
    logger.info("Application shutting down")


app = FastAPI(
    title=settings.APP_NAME,
    debug=settings.DEBUG,
    lifespan=lifespan,
)
register_exception_handlers(app)
app.include_router(api_router)