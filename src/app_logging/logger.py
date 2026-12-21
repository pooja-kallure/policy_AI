
import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from src.core.config import settings


LOG_DIR = Path("logs")
LOG_FILE = LOG_DIR / "app.log"

MAX_LOG_SIZE = 5 * 1024 * 1024  # 5 MB
BACKUP_COUNT = 3


def setup_logging() -> None:
    """Configure application-wide console and rotating file logging."""

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | "
        "%(name)s | %(message)s"
    )

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)

    file_handler = RotatingFileHandler(
        LOG_FILE,
        maxBytes=MAX_LOG_SIZE,
        backupCount=BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)

    logging.basicConfig(
        level=settings.LOG_LEVEL.upper(),
        handlers=[
            console_handler,
            file_handler,
        ],
        force=True,
    )


def get_logger(name: str) -> logging.Logger:
    """Return a named application logger."""
    return logging.getLogger(name)
