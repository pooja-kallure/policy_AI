from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Centralized application configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    APP_NAME: str = "Enterprise Policy RAG Chatbot"
    APP_ENV: Literal["development", "testing", "production"] = "development"
    DEBUG: bool = False

    API_V1_PREFIX: str = "/api/v1"

    LOG_LEVEL: str = "INFO"
    
        # Embedding model settings
    EMBEDDING_MODEL_NAME: str = "BAAI/bge-small-en-v1.5"
    EMBEDDING_DEVICE: str = "cpu"
    EMBEDDING_BATCH_SIZE: int = 32
    EMBEDDING_NORMALIZE: bool = True
    
        # Document ingestion and OCR settings
    OCR_ENABLED: bool = True
    OCR_MIN_TEXT_CHARS: int = 30
    TESSERACT_CMD: str = r"D:\ocr\tesseract.exe"
    TESSDATA_DIR: str = r"D:\ocr\tessdata"
    
        # Local LLM settings
    LLM_BASE_URL: str = "http://127.0.0.1:8080/v1"
    LLM_MODEL_NAME: str = "qwen2.5-1.5b-instruct"
    LLM_TIMEOUT_SECONDS: int = 120
    LLM_MAX_TOKENS: int = 512
    LLM_TEMPERATURE: float = 0.2


@lru_cache
def get_settings() -> Settings:
    """Return a cached application settings instance."""
    return Settings()


settings = get_settings()
