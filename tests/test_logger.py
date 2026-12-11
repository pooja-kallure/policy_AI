import logging

from src.app_logging.logger import setup_logging, get_logger

setup_logging()

logger = get_logger(__name__)

logger.info("Application started")
logger.warning("This is a warning")
logger.error("This is a test error")