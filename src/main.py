
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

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


@app.middleware("http")
async def monitor_requests(request: Request, call_next):
    start_time = time.perf_counter()

    try:
        response = await call_next(request)

        duration_ms = (time.perf_counter() - start_time) * 1000

        logger.info(
            "API Request | Method: %s | Path: %s | Status: %s | Duration: %.2f ms",
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
        )

        return response

    except Exception:
        duration_ms = (time.perf_counter() - start_time) * 1000

        logger.exception(
            "API Request Failed | Method: %s | Path: %s | Duration: %.2f ms",
            request.method,
            request.url.path,
            duration_ms,
        )

        raise


register_exception_handlers(app)
app.include_router(api_router)
