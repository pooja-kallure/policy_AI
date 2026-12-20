import httpx

from src.core.config import settings
from src.app_logging.logger import get_logger

logger = get_logger(__name__)


class LLMClient:
    """Client for communicating with the local llama.cpp server."""

    def __init__(self) -> None:
        self.base_url = settings.LLM_BASE_URL
        self.model = settings.LLM_MODEL_NAME
        self.timeout = settings.LLM_TIMEOUT_SECONDS

    def generate(
        self,
        prompt: str,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        if not prompt or not prompt.strip():
            raise ValueError("Prompt must not be empty.")

        payload = {
            "model": self.model,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "temperature": (
                temperature if temperature is not None
                else settings.LLM_TEMPERATURE
            ),
            "max_tokens": (
                max_tokens if max_tokens is not None
                else settings.LLM_MAX_TOKENS
            ),
        }

        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(
                    f"{self.base_url}/chat/completions",
                    json=payload,
                )
                response.raise_for_status()

            result = response.json()
            answer = result["choices"][0]["message"]["content"]

            if not answer or not answer.strip():
                raise ValueError("LLM returned an empty response.")

            logger.info("LLM response generated successfully.")
            return answer.strip()

        except httpx.HTTPError:
            logger.exception("LLM server communication failed.")
            raise


llm_client = LLMClient()