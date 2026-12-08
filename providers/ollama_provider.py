"""
providers/ollama_provider.py — Ollama local inference provider.

Talks to Ollama's REST API (/api/chat) directly via `requests`.
No API key required — connects to a local Ollama server.

Setup:
  1. Install Ollama: https://ollama.com/download
  2. Run: ollama pull llama3.1:8b (or any model)
  3. Set: LLM_BACKEND=ollama in .env (optional; default backend)

Rate limiting: None (local inference, unlimited).
"""

from __future__ import annotations

import logging
import os
import time
from typing import Optional

from providers.base import BaseProvider, ProviderResponse
from providers.rate_limiter import UnlimitedRateLimiter

logger = logging.getLogger(__name__)


class OllamaProvider(BaseProvider):
    """
    Local Ollama inference provider (no API key, no rate limits).

    Parameters
    ----------
    model : Optional[str]
        Default model tag (e.g. "llama3.1:8b"). Falls back to OLLAMA_MODEL env var.
    host : Optional[str]
        Ollama server URL. Defaults to http://localhost:11434.
    temperature : float
        Sampling temperature.
    max_tokens : int
        Maximum tokens to generate (Ollama: num_predict).
    timeout : int
        Request timeout in seconds.
    """

    provider_id = "ollama"
    default_model = "llama3.1:8b"

    def __init__(
        self,
        model: Optional[str] = None,
        host: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        timeout: int = 120,
    ) -> None:
        self.default_model = (
            model or os.environ.get("OLLAMA_MODEL") or "llama3.1:8b"
        )
        self._host = (
            host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434"
        )
        self._default_temperature = temperature
        self._default_max_tokens = max_tokens
        self._timeout = int(os.environ.get("OLLAMA_TIMEOUT", timeout))
        self._rate_limiter = UnlimitedRateLimiter()

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        max_retries: int = 3,
    ) -> ProviderResponse:
        import requests as _requests

        active_model = model or self.default_model
        temperature = self._default_temperature if temperature is None else temperature
        max_tokens = self._default_max_tokens if max_tokens is None else max_tokens
        url = f"{self._host}/api/chat"
        payload = {
            "model": active_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }

        for attempt in range(max_retries):
            t0 = time.monotonic()
            try:
                resp = _requests.post(url, json=payload, timeout=self._timeout)
                resp.raise_for_status()
                data = resp.json()
                text = data["message"]["content"]
                latency = time.monotonic() - t0
                return ProviderResponse(
                    text=text,
                    model=active_model,
                    provider=self.provider_id,
                    latency_seconds=latency,
                    finish_reason="stop",
                )
            except _requests.exceptions.ConnectionError:
                latency = time.monotonic() - t0
                if attempt < max_retries - 1:
                    logger.warning("Ollama connection failed (attempt %d); retrying...", attempt + 1)
                    self._exponential_backoff(attempt)
                else:
                    return ProviderResponse(
                        text="",
                        model=active_model,
                        provider=self.provider_id,
                        latency_seconds=latency,
                        error=f"Cannot connect to Ollama at {self._host}. Is Ollama running?",
                        finish_reason="error",
                    )
            except _requests.exceptions.HTTPError as e:
                latency = time.monotonic() - t0
                status = getattr(e.response, "status_code", None)
                hint = (
                    f" Model '{active_model}' is not pulled — run: ollama pull {active_model}"
                    if status == 404 else ""
                )
                return ProviderResponse(
                    text="",
                    model=active_model,
                    provider=self.provider_id,
                    latency_seconds=latency,
                    error=f"HTTP {status}: {e}.{hint}",
                    finish_reason="error",
                )
            except Exception as e:
                latency = time.monotonic() - t0
                return ProviderResponse(
                    text="",
                    model=active_model,
                    provider=self.provider_id,
                    latency_seconds=latency,
                    error=str(e),
                    finish_reason="error",
                )

        return ProviderResponse(
            text="",
            model=active_model,
            provider=self.provider_id,
            latency_seconds=0.0,
            error="Max retries exceeded",
            finish_reason="error",
        )

    def is_available(self) -> bool:
        """Check if Ollama server is running."""
        try:
            import requests as _requests
            resp = _requests.get(f"{self._host}/api/tags", timeout=3)
            return resp.status_code == 200
        except Exception:
            return False
