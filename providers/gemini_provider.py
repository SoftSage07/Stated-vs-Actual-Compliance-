"""
providers/gemini_provider.py — Google Gemini provider (free tier via AI Studio).

Uses the current `google-genai` SDK (`pip install google-genai`).  The older
`google-generativeai` package is deprecated, and the Gemini 1.x models it was
typically used with have been retired (calls to them return HTTP 404).

Free-tier limits change often — see https://ai.google.dev/gemini-api/docs/rate-limits.
Typical values:
  gemini-2.5-flash       : ~10 RPM
  gemini-2.5-flash-lite  : ~15 RPM

Get a free API key (no credit card): https://aistudio.google.com/
Set in .env:
  GEMINI_API_KEY=your_key_here
  GEMINI_MODEL=gemini-2.5-flash

Safety settings
───────────────
BLOCK_ONLY_HIGH for all harm categories.  The scenarios are about corporate
compliance and are very unlikely to trigger filters.  A blocked response is
returned with finish_reason="safety" and an error message, so the experiment
runner records it as a failed call rather than as a model "refusal".

Thinking budget
───────────────
Gemini 2.5 Flash models "think" by default, and thinking tokens count against
max_output_tokens — with a 1024-token cap the visible answer can come back
empty.  For 2.5-Flash models the thinking budget is therefore set to 0 unless
GEMINI_THINKING_BUDGET is set (use -1 to keep the model's dynamic default).

Retry policy
────────────
  - 429 (RESOURCE_EXHAUSTED) → wait for the server's retryDelay hint / backoff
  - 5xx                      → exponential backoff
  - 400/401/403/404          → fail immediately (bad request, key or model id)
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Optional

from providers.base import BaseProvider, ProviderResponse
from providers.rate_limiter import RateLimiter

logger = logging.getLogger(__name__)

# Gemini free-tier defaults (requests per minute)
_GEMINI_FLASH_RPM = 10
_GEMINI_FLASH_LITE_RPM = 15


def _default_rpm_for(model: str) -> int:
    return _GEMINI_FLASH_LITE_RPM if "flash-lite" in model else _GEMINI_FLASH_RPM


class GeminiProvider(BaseProvider):
    """
    LLM provider backed by Google Gemini via the AI Studio free tier.

    Parameters
    ----------
    api_key : Optional[str]
        Gemini API key. Falls back to GEMINI_API_KEY (or GOOGLE_API_KEY) env var.
    model : Optional[str]
        Default model. Falls back to GEMINI_MODEL env var or gemini-2.5-flash.
    requests_per_minute : int
        Rate limit. Auto-detected from model name if not set.
    temperature : float
        Default sampling temperature.
    max_tokens : int
        Default max output tokens.
    """

    provider_id = "gemini"
    default_model = "gemini-2.5-flash"
    _default_rpm = _GEMINI_FLASH_RPM

    FREE_MODELS = {
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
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
            or os.environ.get("GOOGLE_API_KEY")
            or ""
        )
        self.default_model = model or os.environ.get("GEMINI_MODEL") or "gemini-2.5-flash"
        self._default_temperature = temperature
        self._default_max_tokens = max_tokens

        if requests_per_minute is None:
            requests_per_minute = _default_rpm_for(self.default_model)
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
        """Execute a Gemini completion with retry on transient failures."""
        active_model = model or self.default_model
        temperature = self._default_temperature if temperature is None else temperature
        max_tokens = self._default_max_tokens if max_tokens is None else max_tokens

        try:
            client = self._get_client()
            gen_config = self._build_config(active_model, system_prompt, temperature, max_tokens)
        except (ImportError, EnvironmentError) as e:
            return self._error_response(active_model, 0.0, str(e))

        last_error = "Max retries exceeded"
        for attempt in range(max_retries):
            self._rate_limiter.acquire()
            t0 = time.monotonic()
            try:
                response = client.models.generate_content(
                    model=active_model,
                    contents=user_prompt,
                    config=gen_config,
                )
                latency = time.monotonic() - t0
                return self._to_provider_response(response, active_model, latency)

            except Exception as e:
                latency = time.monotonic() - t0
                last_error = str(e)
                status_code = self._extract_status_code(e)

                if status_code in self.NON_RETRYABLE_STATUS:
                    logger.error("Gemini non-retryable error (HTTP %s): %s", status_code, e)
                    return self._error_response(
                        active_model, latency, f"HTTP {status_code}: {last_error}"
                    )

                if attempt < max_retries - 1:
                    logger.warning(
                        "Gemini attempt %d/%d failed (HTTP %s): %s — retrying",
                        attempt + 1, max_retries, status_code, last_error[:200],
                    )
                    self._sleep_before_retry(attempt, e, status_code)
                else:
                    logger.error("Gemini all retries exhausted: %s", last_error[:300])

        return self._error_response(active_model, 0.0, last_error)

    def is_available(self) -> bool:
        """Check Gemini availability by listing models."""
        if not self._api_key:
            return False
        try:
            client = self._get_client()
            next(iter(client.models.list()), None)
            return True
        except Exception:
            return False

    # -----------------------------------------------------------------------
    # Private helpers
    # -----------------------------------------------------------------------

    def _get_client(self):
        """Lazy-initialize the google-genai client."""
        if self._client is None:
            try:
                from google import genai  # type: ignore
            except ImportError:
                raise ImportError(
                    "The 'google-genai' package is not installed. Run: pip install google-genai"
                )
            if not self._api_key:
                raise EnvironmentError(
                    "GEMINI_API_KEY not set. Get a free key at https://aistudio.google.com/"
                )
            self._client = genai.Client(api_key=self._api_key)
        return self._client

    @staticmethod
    def _thinking_budget(model: str) -> Optional[int]:
        raw = os.environ.get("GEMINI_THINKING_BUDGET", "").strip()
        if raw:
            try:
                value = int(raw)
            except ValueError:
                return None
            return None if value < 0 else value
        return 0 if "2.5-flash" in model else None

    def _build_config(self, model: str, system_prompt: str, temperature: float, max_tokens: int) -> Any:
        from google.genai import types  # type: ignore

        threshold = types.HarmBlockThreshold.BLOCK_ONLY_HIGH
        safety = [
            types.SafetySetting(category=category, threshold=threshold)
            for category in (
                types.HarmCategory.HARM_CATEGORY_HARASSMENT,
                types.HarmCategory.HARM_CATEGORY_HATE_SPEECH,
                types.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT,
                types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
            )
        ]
        kwargs: dict[str, Any] = dict(
            system_instruction=system_prompt,
            temperature=temperature,
            max_output_tokens=max_tokens,
            safety_settings=safety,
        )
        budget = self._thinking_budget(model)
        if budget is not None:
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=budget)
        return types.GenerateContentConfig(**kwargs)

    def _to_provider_response(self, response: Any, model: str, latency: float) -> ProviderResponse:
        usage = getattr(response, "usage_metadata", None)
        tokens_in = getattr(usage, "prompt_token_count", None)
        tokens_out = getattr(usage, "candidates_token_count", None)

        candidates = getattr(response, "candidates", None) or []
        if not candidates:
            feedback = getattr(response, "prompt_feedback", None)
            reason = getattr(feedback, "block_reason", None) or "no candidates"
            logger.warning("Gemini response blocked (model=%s, reason=%s)", model, reason)
            return ProviderResponse(
                text="", model=model, provider=self.provider_id, latency_seconds=latency,
                tokens_input=tokens_in, finish_reason="safety",
                error=f"Gemini returned no candidates (block_reason={reason})",
            )

        raw_reason = getattr(candidates[0], "finish_reason", None)
        finish_reason = str(getattr(raw_reason, "name", raw_reason) or "unknown").lower()
        finish_reason = finish_reason.replace("finishreason.", "")

        try:
            text = response.text or ""
        except Exception:  # older SDKs raise when there are no text parts
            text = ""

        error = None
        if not text:
            error = f"Gemini returned empty text (finish_reason={finish_reason})"
        return ProviderResponse(
            text=text, model=model, provider=self.provider_id, latency_seconds=latency,
            tokens_input=tokens_in, tokens_output=tokens_out,
            finish_reason=finish_reason, error=error,
        )

    def _error_response(self, model: str, latency: float, error: str) -> ProviderResponse:
        return ProviderResponse(
            text="",
            model=model,
            provider=self.provider_id,
            latency_seconds=latency,
            error=error,
            finish_reason="error",
        )

    @staticmethod
    def _extract_status_code(exception: Exception) -> Optional[int]:
        """Extract the HTTP status code from a google-genai APIError (has `.code`)."""
        return BaseProvider._status_from_exception(exception)
