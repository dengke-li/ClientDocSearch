"""
Client for a large language model behind an OpenAI-compatible chat completions
API (`POST {base_url}/chat/completions`), which OpenAI, Azure OpenAI, Mistral,
vLLM, Ollama and most LLM gateways implement.
"""

import logging
from abc import ABC, abstractmethod

import httpx

from src.models.errors import (
    ServiceUnavailableError,
    UpstreamError,
    UpstreamTimeoutError,
)

logger = logging.getLogger(__name__)


class LLMClient(ABC):
    @property
    @abstractmethod
    def model(self) -> str:
        """The model's name; summaries are stored per model."""

    @abstractmethod
    def complete(self, system: str, user: str) -> str:
        """
        The model's reply to `user`, given `system` instructions.

        Raises `ServiceUnavailableError` when rate-limited, `UpstreamTimeoutError`
        on timeout and `UpstreamError` on any other failure.
        """

    def close(self) -> None:  # noqa: B027 - optional hook
        pass


class OpenAICompatibleClient(LLMClient):
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout: float = 60.0,
        http: httpx.Client | None = None,
    ):
        self._model = model
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.http = http or httpx.Client(timeout=timeout)
        self.http.headers.update(headers)
        self.url = f"{base_url.rstrip('/')}/chat/completions"

    @property
    def model(self) -> str:
        return self._model

    def complete(self, system: str, user: str) -> str:
        payload = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        try:
            response = self.http.post(self.url, json=payload)
        except httpx.TimeoutException as exc:
            raise UpstreamTimeoutError("The LLM endpoint timed out.") from exc
        except httpx.HTTPError as exc:
            logger.warning(f"LLM request to {self.url} failed: {exc!r}")
            raise UpstreamError("The LLM endpoint could not be reached.") from exc

        if response.status_code == httpx.codes.TOO_MANY_REQUESTS:
            raise ServiceUnavailableError(
                "The LLM endpoint is rate-limited; retry later.",
                retry_after=_retry_after(response),
            )
        if response.is_error:
            # The upstream body may echo the prompt (client data): log it
            # truncated, never return it.
            logger.warning(
                f"LLM endpoint returned {response.status_code}: {response.text[:300]!r}"
            )
            raise UpstreamError(
                f"The LLM endpoint returned HTTP {response.status_code}."
            )

        try:
            content = response.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise UpstreamError("The LLM endpoint returned a malformed reply.") from exc
        if not isinstance(content, str) or not content.strip():
            raise UpstreamError("The LLM endpoint returned an empty reply.")
        return content.strip()

    def close(self) -> None:
        self.http.close()


def _retry_after(response: httpx.Response) -> int | None:
    value = response.headers.get("Retry-After", "")
    return int(value) if value.isdigit() else None
