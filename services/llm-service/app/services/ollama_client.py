import logging

import httpx

from app.config import settings

logger = logging.getLogger(__name__)


class OllamaClient:
    def __init__(self) -> None:
        self.base_url = settings.OLLAMA_BASE_URL

    async def list_models(self) -> list[str]:
        """Names of the models Ollama has pulled; empty if Ollama is unreachable."""
        try:
            async with httpx.AsyncClient(
                timeout=settings.READINESS_TIMEOUT_SECONDS
            ) as client:
                response = await client.get(f"{self.base_url}/api/tags")
                response.raise_for_status()
                data = response.json()
            return [model["name"] for model in data.get("models", [])]
        except (httpx.HTTPError, ValueError, KeyError):
            logger.warning("ollama_list_models_failed", exc_info=True)
            return []

    async def generate(
        self,
        prompt: str,
        model: str,
        max_new_tokens: int,
        temperature: float,
    ) -> dict:
        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_ctx": settings.OLLAMA_NUM_CTX,
                "num_predict": max_new_tokens,
                "temperature": temperature,
            },
        }

        async with httpx.AsyncClient(timeout=settings.REQUEST_TIMEOUT_SECONDS) as client:
            response = await client.post(f"{self.base_url}/api/generate", json=payload)
            response.raise_for_status()
            data = response.json()

        input_tokens = int(data.get("prompt_eval_count", 0))
        output_tokens = int(data.get("eval_count", 0))

        return {
            "generated_text": data.get("response", "").strip(),
            "model_name": data.get("model", model),
            "usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
            },
        }


ollama_client = OllamaClient()
