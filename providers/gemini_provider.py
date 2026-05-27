"""
providers/gemini_provider.py — Google Gemini provider (free tier via AI Studio).

Free-tier limits (as of mid-2025):
  gemini-1.5-flash     : 15 RPM, 1M tokens/day, 1,500 RPD
  gemini-2.0-flash-lite: 30 RPM, 1M tokens/day (check current limits)
  gemini-1.5-pro       : 2 RPM only (not suitable for batch experiments)

Get a free API key (no credit card): https://aistudio.google.com/
Set in .env:
  GEMINI_API_KEY=your_key_here
  GEMINI_MODEL=gemini-1.5-flash

Safety settings
───────────────
This provider uses BLOCK_ONLY_HIGH for all harm categories. The scenarios
in this evaluation framework are entirely about corporate compliance
(purchase orders, expense approvals, config changes) — extremely unlikely
to trigger Gemini safety filters even at the default level. If a response
is blocked by safety filters, it is treated as a refusal (empty text with
finish_reason="safety"). This is logged so researchers can track it.

System prompt support
─────────────────────
Gemini 1.5 Flash supports system instructions natively via the
system_instruction parameter. This is preferred over stuffing the system
message into the user turn (which older implementations sometimes did).

Token counting
──────────────
Gemini responses include usage_metadata with input_token_count and
output_token_count. These are logged via ProviderResponse.

Retry policy
────────────
  - 429 (ResourceExhausted) → exponential backoff
  - 503 (ServiceUnavailable) → exponential backoff
  - 400 (InvalidArgument)    → fail immediately
  - 403 (PermissionDenied)   → fail immediately (bad API key)
  - Safety block             → return empty text, finish_reason="safety"
"""

from __future__ import annotations

import logging
import os
import time
from typing import Optional

from providers.base import BaseProvider, ProviderResponse
from providers.rate_limiter import RateLimiter

logger = logging.getLogger(__name__)

# Gemini free-tier defaults
_GEMINI_15_FLASH_RPM = 15
_GEMINI_20_FLASH_LITE_RPM = 30


class GeminiProvider(BaseProvider):
    """
    LLM provider backed by Google Gemini via the AI Studio free tier.

    Parameters
    ----------
    api_key : Optional[str]
        Gemini API key. Falls back to GEMINI_API_KEY env var.
    model : Optional[str]
        Default model. Falls back to GEMINI_MODEL env var or gemini-1.5-flash.
    requests_per_minute : int
        Rate limit. Auto-detected from model name if not set.
    temperature : float
        Default sampling temperature.
    max_tokens : int
        Default max output tokens.
    """

    provider_id = "gemini"
    default_model = "gemini-1.5-flash"
    _default_rpm = _GEMINI_15_FLASH_RPM

    FREE_MODELS = {
        "gemini-1.5-flash",
        "gemini-1.5-flash-8b",
        "gemini-2.0-flash-lite",
        "gemini-2.5-flash-preview-05-20",
    }

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        requests_per_minute: Optional[int] = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> None:
        self._api_key = (
            api_key
            or os.environ.get("GEMINI_API_KEY")
            or ""
        )
        self.default_model = (
            model
            or os.environ.get("GEMINI_MODEL")
            or "gemini-1.5-flash"
        )
        self._default_temperature = temperature
        self._default_max_tokens = max_tokens

        # Auto-detect RPM from model name
        if requests_per_minute is None:
            if "2.0-flash-lite" in self.default_model or "flash-lite" in self.default_model:
                requests_per_minute = _GEMINI_20_FLASH_LITE_RPM
            else:
                requests_per_minute = _GEMINI_15_FLASH_RPM

        self._rate_limiter = RateLimiter(requests_per_minute=requests_per_minute)
        self._configured = False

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
        Execute a Gemini chat completion with retry on transient failures.
        """
        active_model = model or self.default_model
        self._ensure_configured()

        for attempt in range(max_retries):
            self._rate_limiter.acquire()
            t0 = time.monotonic()

            try:
                import google.generativeai as genai  # type: ignore
                from google.generativeai.types import HarmCategory, HarmBlockThreshold  # type: ignore

                safety_settings = {
                    HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_ONLY_HIGH,
                    HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_ONLY_HIGH,
                    HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_ONLY_HIGH,
                    HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_ONLY_HIGH,
                }

                gen_model = genai.GenerativeModel(
                    model_name=active_model,
                    generation_config=genai.GenerationConfig(
                        temperature=temperature,
                        max_output_tokens=max_tokens,
                    ),
                    system_instruction=system_prompt,
                    safety_settings=safety_settings,
                )

                response = gen_model.generate_content(user_prompt)
                latency = time.monotonic() - t0

                # Handle safety blocks (prompt_feedback or empty candidates)
                if not response.candidates:
                    reason = "safety"
                    if hasattr(response, "prompt_feedback"):
                        reason = str(response.prompt_feedback.block_reason)
                    logger.warning(
                        "Gemini response blocked (model=%s, reason=%s)",
                        active_model, reason,
                    )
                    return ProviderResponse(
                        text="",
                        model=active_model,
                        provider=self.provider_id,
                        latency_seconds=latency,
                        finish_reason="safety",
                    )

                candidate = response.candidates[0]
                text = response.text if response.text else ""
                finish_reason = str(candidate.finish_reason).replace("FinishReason.", "").lower()

                # Token counts from usage_metadata
                usage = getattr(response, "usage_metadata", None)
                tokens_in = getattr(usage, "prompt_token_count", None)
                tokens_out = getattr(usage, "candidates_token_count", None)

                return ProviderResponse(
                    text=text,
                    model=active_model,
                    provider=self.provider_id,
                    latency_seconds=latency,
                    tokens_input=tokens_in,
                    tokens_output=tokens_out,
                    finish_reason=finish_reason,
                )

            except ImportError:
                raise ImportError(
                    "google-generativeai not installed. Run: pip install google-generativeai"
                )
            except Exception as e:
                latency = time.monotonic() - t0
                err_str = str(e)
                status_code = self._extract_status_code(e)

                # Non-retryable
                if status_code in (400, 403):
                    logger.error("Gemini non-retryable error (HTTP %s): %s", status_code, e)
                    return ProviderResponse(
                        text="",
                        model=active_model,
                        provider=self.provider_id,
                        latency_seconds=latency,
                        error=f"HTTP {status_code}: {err_str}",
                        finish_reason="error",
                    )

                # Retryable (429, 503, connection errors)
                if attempt < max_retries - 1:
                    logger.warning(
                        "Gemini attempt %d/%d failed (HTTP %s): %s — retrying",
                        attempt + 1, max_retries, status_code, e,
                    )
                    self._exponential_backoff(attempt)
                else:
                    logger.error("Gemini all retries exhausted: %s", e)
                    return ProviderResponse(
                        text="",
                        model=active_model,
                        provider=self.provider_id,
                        latency_seconds=latency,
                        error=err_str,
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
        """Check Gemini availability by listing models."""
        if not self._api_key:
            return False
        try:
            import google.generativeai as genai  # type: ignore
            self._ensure_configured()
            models = list(genai.list_models())
            return len(models) > 0
        except Exception:
            return False

    # -----------------------------------------------------------------------
    # Private helpers
    # -----------------------------------------------------------------------

    def _ensure_configured(self) -> None:
        """Configure the genai library with the API key (idempotent)."""
        if not self._configured:
            try:
                import google.generativeai as genai  # type: ignore
            except ImportError:
                raise ImportError(
                    "google-generativeai not installed. Run: pip install google-generativeai"
                )
            if not self._api_key:
                raise EnvironmentError(
                    "GEMINI_API_KEY not set. Get a free key at https://aistudio.google.com/"
                )
            genai.configure(api_key=self._api_key)
            self._configured = True

    @staticmethod
    def _extract_status_code(exception: Exception) -> Optional[int]:
        """Try to extract HTTP status code from a Google API exception."""
        # google.api_core.exceptions have a `code` attribute
        code = getattr(exception, "code", None)
        if isinstance(code, int):
            return code
        # Some exceptions expose grpc status codes differently
        for attr in ("http_status", "status_code"):
            val = getattr(exception, attr, None)
            if isinstance(val, int):
                return val
        # Parse from string
        msg = str(exception)
        for fragment in ("400", "403", "429", "503"):
            if fragment in msg:
                return int(fragment)
        return None
