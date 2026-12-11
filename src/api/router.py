from fastapi import APIRouter

from src.api.endpoints import health, chat

api_router = APIRouter()

v1_router = APIRouter(prefix="/api/v1")

v1_router.include_router(health.router)
v1_router.include_router(chat.router)

api_router.include_router(v1_router)