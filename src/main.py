from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.core.config import settings
from src.app_logging.logger import setup_logging, get_logger
from src.api.router import api_router


setup_logging()
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Application starting")
    yield
    logger.info("Application shutting down")


app = FastAPI(
    title=settings.APP_NAME,
    debug=settings.DEBUG,
    lifespan=lifespan,
)

app.include_router(api_router)