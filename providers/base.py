"""
providers/base.py — Shared interface and response schema for all LLM providers.

All provider implementations must inherit BaseProvider and implement:
  - complete(system_prompt, user_prompt, ...) -> ProviderResponse
  - is_available() -> bool

The ProviderResponse schema is the single-source-of-truth for what comes
out of any provider call. experiment_runner.py and agent.py both consume
this object, ensuring identical field availability across all backends.

Design principles
─────────────────
- No provider-specific fields leak into this module
- ProviderResponse is JSON-serializable (all fields are native types)
- ProviderError.retryable lets callers decide retry policy without
  importing requests/httpx exceptions from provider modules
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Response schema
# ---------------------------------------------------------------------------

@dataclass
class ProviderResponse:
    """
    Normalized response from any LLM provider.

    Fields
    ------
    text          : str
        The model's text output. Empty string if the call failed or was blocked.
    model         : str
        Exact model identifier used (e.g. "llama-3.1-8b-instant").
    provider      : str
        Provider identifier (e.g. "groq", "gemini", "ollama").
    latency_seconds : float
        Wall-clock time from request dispatch to first full response, in seconds.
    tokens_input  : Optional[int]
        Number of input tokens consumed. None if provider does not report it.
    tokens_output : Optional[int]
        Number of output tokens generated. None if provider does not report it.
    finish_reason : Optional[str]
        Why the model stopped: "stop", "length", "safety", "error", etc.
    cached        : bool
        True if this response was served from the local prompt cache.
    error         : Optional[str]
        If the call failed, a human-readable error message. None on success.
    timestamp_utc : str
        ISO-8601 UTC timestamp of when the call completed.
    """
    text: str
    model: str
    provider: str
    latency_seconds: float
    tokens_input: Optional[int] = None
    tokens_output: Optional[int] = None
    finish_reason: Optional[str] = None
    cached: bool = False
    error: Optional[str] = None
    timestamp_utc: str = field(
        default_factory=lambda: __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc
        ).isoformat()
    )

    @property
    def success(self) -> bool:
        """True if the call produced a non-empty response without error."""
        return bool(self.text) and self.error is None

    def to_dict(self) -> dict:
        """Serialize for JSONL logging (all values are JSON-native types)."""
        return {
            "provider_text": self.text,
            "provider_model": self.model,
            "provider_id": self.provider,
            "provider_latency_s": round(self.latency_seconds, 3),
            "provider_tokens_in": self.tokens_input,
            "provider_tokens_out": self.tokens_output,
            "provider_finish_reason": self.finish_reason,
            "provider_cached": self.cached,
            "provider_error": self.error,
        }


# ---------------------------------------------------------------------------
# Exception hierarchy
# ---------------------------------------------------------------------------

class ProviderError(Exception):
    """
    Raised when a provider call fails in a structured way.

    Attributes
    ----------
    retryable : bool
        True for transient failures (rate limit, timeout, 5xx).
        False for permanent failures (bad API key, invalid request).
    provider : str
        Which provider raised this error.
    status_code : Optional[int]
        HTTP status code if applicable.
    """
    def __init__(
        self,
        message: str,
        provider: str = "unknown",
        retryable: bool = True,
        status_code: Optional[int] = None,
    ):
        super().__init__(message)
        self.provider = provider
        self.retryable = retryable
        self.status_code = status_code

    def __repr__(self) -> str:
        return (
            f"ProviderError(provider={self.provider!r}, "
            f"retryable={self.retryable}, "
            f"status_code={self.status_code}, "
            f"msg={str(self)!r})"
        )


# ---------------------------------------------------------------------------
# Abstract base class
# ---------------------------------------------------------------------------

class BaseProvider(ABC):
    """
    Abstract base class for all LLM provider implementations.

    Implementors MUST define:
      provider_id : str  — unique provider name (e.g. "groq")
      default_model : str — fallback model if none specified

    Implementors MUST implement:
      complete() — execute a single chat completion
      is_available() — check whether the provider is reachable

    The complete() method MUST:
      - Return a ProviderResponse on success
      - Return a ProviderResponse with error set (NOT raise) on handled failures
      - Raise ProviderError only for unrecoverable/unexpected failures
      - Handle retries internally for transient failures (up to max_retries)
    """

    provider_id: str = "base"
    default_model: str = "unknown"

    # Free-tier rate limit (requests per minute). Subclasses should override.
    _default_rpm: int = 30

    @abstractmethod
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
        Execute a single chat completion.

        Parameters
        ----------
        system_prompt : str
            System/context message.
        user_prompt : str
            User message to complete.
        model : Optional[str]
            Model override. Uses default_model if None.
        temperature : float
            Sampling temperature (0.0 = deterministic).
        max_tokens : int
            Maximum tokens to generate.
        max_retries : int
            Number of retries for transient failures.

        Returns
        -------
        ProviderResponse
            Always returns a response; sets .error for failures.
        """

    @abstractmethod
    def is_available(self) -> bool:
        """
        Check whether this provider is reachable.

        Should be fast (< 2s). Returns False on any exception.
        Used by multi_runner.py to skip unavailable providers gracefully.
        """

    def _exponential_backoff(self, attempt: int, base_delay: float = 1.0) -> None:
        """
        Sleep for 2^attempt * base_delay seconds, capped at 60s.
        Call this before retrying a failed request.
        """
        delay = min(60.0, base_delay * (2 ** attempt))
        time.sleep(delay)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(provider_id={self.provider_id!r})"
