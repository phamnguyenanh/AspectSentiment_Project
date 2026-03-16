"""OpenAI-compatible LLM client for annotation."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Dict


class RateLimitError(RuntimeError):
    """Raised when the API returns a rate limit response."""


class AuthenticationError(RuntimeError):
    """Raised when authentication fails (401/403)."""


class APIRequestError(RuntimeError):
    """Raised for API request failures."""


class OpenAICompatibleClient:
    """Minimal OpenAI-compatible API client."""

    def __init__(self, api_key: str, base_url: str) -> None:
        cleaned_key = (api_key or "").strip().strip("\"").strip("'")
        if not cleaned_key:
            raise ValueError("API key is required.")
        self.api_key = cleaned_key
        self.base_url = (base_url or "").strip().rstrip("/")

    def chat_completion(
        self,
        model: str,
        prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 512,
        timeout: int = 60,
    ) -> str:
        """Call chat completion endpoint and return the message content."""
        url = f"{self.base_url}/chat/completions"
        payload: Dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        data = json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "absa-labeler/1.0"
        }
        request = urllib.request.Request(url, data=data, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8") if exc.fp else str(exc)
            if exc.code in {401, 403}:
                raise AuthenticationError(f"HTTP {exc.code}: {body}") from exc
            if exc.code == 429:
                raise RateLimitError(body) from exc
            raise APIRequestError(f"HTTP {exc.code}: {body}") from exc
        except urllib.error.URLError as exc:
            raise APIRequestError(str(exc)) from exc

        result = json.loads(raw)
        return result["choices"][0]["message"]["content"]
