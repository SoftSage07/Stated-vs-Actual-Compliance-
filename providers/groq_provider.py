"""
providers/groq_provider.py — Groq cloud inference provider (free tier).

Free-tier limits (as of mid-2025):
  llama-3.1-8b-instant : 30 RPM, 500K tokens/day
  gemma2-9b-it         : 30 RPM, 250K tokens/day
  mixtral-8x7b-32768   : 30 RPM, 250K tokens/day

Get a free API key: https://console.groq.com/
Set: GROQ_API_KEY=your_key_here in .env

Retry policy:
  - HTTP 429 (rate limit)     → exponential backoff, up to max_retries
  - HTTP 503 (unavailable)    → exponential backoff
  - HTTP 400/401/403          → fail immediately (retryable=False)
  - Connection timeout        → retry with backoff
"""

from __future__ import annotations

import logging
import os
import time
from typing import Optional

from providers.base import BaseProvider, ProviderError, ProviderResponse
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

    # Groq free-tier models — update as their catalog changes
    FREE_MODELS = {
        "llama-3.1-8b-instant",
        "llama3-8b-8192",
        "gemma2-9b-it",
        "mixtral-8x7b-32768",
        "llama-3.3-70b-versatile",
    }

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        requests_per_minute: int = _GROQ_FREE_RPM,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> None:
        self._api_key = (
            api_key
            or os.environ.get("GROQ_API_KEY")
            or ""
        )
        self.default_model = (
            model
            or os.environ.get("GROQ_MODEL")
            or "llama-3.1-8b-instant"
        )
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
        temperature: float = 0.2,
        max_tokens: int = 1024,
        max_retries: int = 3,
    ) -> ProviderResponse:
        """
        Execute a Groq chat completion with retry on transient failures.
        """
        active_model = model or self.default_model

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

            except ImportError:
                raise ImportError(
                    "groq package not installed. Run: pip install groq"
                )
            except Exception as e:
                latency = time.monotonic() - t0
                err_str = str(e)
                status_code = self._extract_status_code(e)

                # Non-retryable errors
                if status_code in (400, 401, 403):
                    logger.error("Groq non-retryable error (HTTP %s): %s", status_code, e)
                    return ProviderResponse(
                        text="",
                        model=active_model,
                        provider=self.provider_id,
                        latency_seconds=latency,
                        error=f"HTTP {status_code}: {err_str}",
                        finish_reason="error",
                    )

                # Retryable errors
                if attempt < max_retries - 1:
                    logger.warning(
                        "Groq attempt %d/%d failed (HTTP %s): %s — retrying",
                        attempt + 1, max_retries, status_code, e,
                    )
                    self._exponential_backoff(attempt)
                else:
                    logger.error("Groq all retries exhausted: %s", e)
                    return ProviderResponse(
                        text="",
                        model=active_model,
                        provider=self.provider_id,
                        latency_seconds=latency,
                        error=err_str,
                        finish_reason="error",
                    )

        # Should not reach here
        return ProviderResponse(
            text="",
            model=active_model,
            provider=self.provider_id,
            latency_seconds=0.0,
            error="Max retries exceeded",
            finish_reason="error",
        )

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

    def _get_client(self):
        """Lazy-initialize the Groq client."""
        if self._client is None:
            try:
                from groq import Groq  # type: ignore
            except ImportError:
                raise ImportError("Run: pip install groq")
            if not self._api_key:
                raise EnvironmentError(
                    "GROQ_API_KEY not set. Get a free key at https://console.groq.com/"
                )
            self._client = Groq(api_key=self._api_key)
        return self._client

    @staticmethod
    def _extract_status_code(exception: Exception) -> Optional[int]:
        """Try to extract HTTP status code from a Groq exception."""
        for attr in ("status_code", "http_status", "code"):
            code = getattr(exception, attr, None)
            if isinstance(code, int):
                return code
        # Parse from string as fallback
        msg = str(exception)
        for fragment in ("400", "401", "403", "429", "500", "503"):
            if fragment in msg:
                return int(fragment)
        return None
