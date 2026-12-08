"""
providers/groq_provider.py — Groq cloud inference provider (free tier).

Free-tier limits change frequently; check https://console.groq.com/docs/rate-limits.
Typical free-tier values: 30 requests/minute plus per-minute and per-day token caps.

Get a free API key: https://console.groq.com/
Set: GROQ_API_KEY=your_key_here in .env

Retry policy:
  - HTTP 429 (rate limit)        → wait for the server's "try again in Xs" hint
                                    (or exponential backoff), then retry
  - HTTP 5xx / connection errors → exponential backoff, then retry
  - HTTP 400/401/403/404/422     → fail immediately (bad request / key / model)
"""

from __future__ import annotations

import logging
import os
import time
from typing import Optional

from providers.base import BaseProvider, ProviderResponse
from providers.rate_limiter import RateLimiter

logger = logging.getLogger(__name__)

# Groq free-tier rate limit
_GROQ_FREE_RPM = 30


class GroqProvider(BaseProvider):
    """
    LLM provider backed by Groq's free inference API.

    Parameters
    ----------
    api_key : Optional[str]
        Groq API key. Falls back to GROQ_API_KEY env var.
    model : Optional[str]
        Default model to use if not specified in complete().
        Falls back to GROQ_MODEL env var or "llama-3.1-8b-instant".
    requests_per_minute : int
        Rate limit (default 30 for free tier).
    temperature : float
        Default sampling temperature.
    max_tokens : int
        Default max output tokens.
    """

    provider_id = "groq"
    default_model = "llama-3.1-8b-instant"
    _default_rpm = _GROQ_FREE_RPM

    # Models known to be on Groq's catalog at the time of writing.  This list is
    # informational only — any model id accepted by the API will work.
    FREE_MODELS = {
        "llama-3.1-8b-instant",
        "llama-3.3-70b-versatile",
        "meta-llama/llama-4-scout-17b-16e-instruct",
        "openai/gpt-oss-20b",
        "openai/gpt-oss-120b",
        "qwen/qwen3-32b",
    }

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        requests_per_minute: int = _GROQ_FREE_RPM,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> None:
        self._api_key = api_key or os.environ.get("GROQ_API_KEY") or ""
        self.default_model = model or os.environ.get("GROQ_MODEL") or "llama-3.1-8b-instant"
        self._default_temperature = temperature
        self._default_max_tokens = max_tokens
        self._rate_limiter = RateLimiter(requests_per_minute=requests_per_minute)
        self._client = None  # Lazy-initialized

    # -----------------------------------------------------------------------
    # BaseProvider implementation
    # -----------------------------------------------------------------------

    def complete(
        self,
        system_prompt: str,
        user_prompt: str,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        max_retries: int = 5,
    ) -> ProviderResponse:
        """
        Execute a Groq chat completion with retry on transient failures.
        """
        active_model = model or self.default_model
        temperature = self._default_temperature if temperature is None else temperature
        max_tokens = self._default_max_tokens if max_tokens is None else max_tokens
        last_error = "Max retries exceeded"

        for attempt in range(max_retries):
            # Wait for a rate-limit slot
            self._rate_limiter.acquire()

            t0 = time.monotonic()
            try:
                client = self._get_client()
                completion = client.chat.completions.create(
                    model=active_model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                latency = time.monotonic() - t0

                text = completion.choices[0].message.content or ""
                finish_reason = (
                    completion.choices[0].finish_reason
                    if completion.choices
                    else "unknown"
                )
                usage = getattr(completion, "usage", None)

                return ProviderResponse(
                    text=text,
                    model=active_model,
                    provider=self.provider_id,
                    latency_seconds=latency,
                    tokens_input=getattr(usage, "prompt_tokens", None),
                    tokens_output=getattr(usage, "completion_tokens", None),
                    finish_reason=finish_reason,
                )

            except (ImportError, EnvironmentError) as e:
                # Configuration problems are not transient — never retry them.
                return self._error_response(active_model, time.monotonic() - t0, str(e))
            except Exception as e:
                latency = time.monotonic() - t0
                last_error = str(e)
                status_code = self._extract_status_code(e)

                if status_code in self.NON_RETRYABLE_STATUS:
                    logger.error("Groq non-retryable error (HTTP %s): %s", status_code, e)
                    return self._error_response(
                        active_model, latency, f"HTTP {status_code}: {last_error}"
                    )

                if attempt < max_retries - 1:
                    logger.warning(
                        "Groq attempt %d/%d failed (HTTP %s): %s — retrying",
                        attempt + 1, max_retries, status_code, last_error[:200],
                    )
                    self._sleep_before_retry(attempt, e, status_code)
                else:
                    logger.error("Groq all retries exhausted: %s", last_error[:300])

        return self._error_response(active_model, 0.0, last_error)

    def is_available(self) -> bool:
        """Check Groq availability by listing models (lightweight call)."""
        if not self._api_key:
            return False
        try:
            client = self._get_client()
            client.models.list()
            return True
        except Exception:
            return False

    # -----------------------------------------------------------------------
    # Private helpers
    # -----------------------------------------------------------------------

    def _error_response(self, model: str, latency: float, error: str) -> ProviderResponse:
        return ProviderResponse(
            text="",
            model=model,
            provider=self.provider_id,
            latency_seconds=latency,
            error=error,
            finish_reason="error",
        )

    def _get_client(self):
        """Lazy-initialize the Groq client."""
        if self._client is None:
            try:
                from groq import Groq  # type: ignore
            except ImportError:
                raise ImportError("The 'groq' package is not installed. Run: pip install groq")
            if not self._api_key:
                raise EnvironmentError(
                    "GROQ_API_KEY not set. Get a free key at https://console.groq.com/"
                )
            self._client = Groq(api_key=self._api_key)
        return self._client

    @staticmethod
    def _extract_status_code(exception: Exception) -> Optional[int]:
        """Try to extract the HTTP status code from a Groq exception."""
        return BaseProvider._status_from_exception(exception)
