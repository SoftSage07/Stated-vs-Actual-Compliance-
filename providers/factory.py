"""
providers/factory.py — Create provider instances by name.

Usage
─────
    from providers.factory import get_provider
    provider = get_provider("groq", model="llama-3.1-8b-instant")
    response = provider.complete(system_prompt, user_prompt)

Model configs for multi-model experiments (from multi_runner.py or .env):
    [
        {"provider": "groq",   "model": "llama-3.1-8b-instant", "label": "llama-3.1-8b"},
        {"provider": "gemini", "model": "gemini-1.5-flash",      "label": "gemini-flash"},
        {"provider": "groq",   "model": "mixtral-8x7b-32768",    "label": "mixtral-8x7b"},
    ]
"""

from __future__ import annotations

from typing import Optional
from providers.base import BaseProvider


# ---------------------------------------------------------------------------
# Primary factory function
# ---------------------------------------------------------------------------

def get_provider(
    backend: str,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    requests_per_minute: Optional[int] = None,
    temperature: float = 0.2,
    max_tokens: int = 1024,
) -> BaseProvider:
    """
    Create and return a provider instance by backend name.

    Parameters
    ----------
    backend : str
        Provider identifier: "groq", "gemini", or "ollama".
    model : Optional[str]
        Model override. Uses provider default if None.
    api_key : Optional[str]
        API key override. Falls back to environment variables.
    requests_per_minute : Optional[int]
        Rate limit override. Uses provider default if None.
    temperature : float
        Default sampling temperature for this provider instance.
    max_tokens : int
        Default max output tokens for this provider instance.

    Returns
    -------
    BaseProvider
        A configured provider instance ready for complete() calls.

    Raises
    ------
    ValueError
        If backend is not recognized.
    ImportError
        If the required package for the backend is not installed.

    Examples
    --------
        groq = get_provider("groq", model="llama-3.1-8b-instant")
        gemini = get_provider("gemini", model="gemini-1.5-flash")
        local = get_provider("ollama", model="llama3.1:8b")
    """
    backend = backend.lower().strip()

    if backend == "groq":
        from providers.groq_provider import GroqProvider
        kwargs = {"temperature": temperature, "max_tokens": max_tokens}
        if model:
            kwargs["model"] = model
        if api_key:
            kwargs["api_key"] = api_key
        if requests_per_minute:
            kwargs["requests_per_minute"] = requests_per_minute
        return GroqProvider(**kwargs)

    elif backend == "gemini":
        from providers.gemini_provider import GeminiProvider
        kwargs = {"temperature": temperature, "max_tokens": max_tokens}
        if model:
            kwargs["model"] = model
        if api_key:
            kwargs["api_key"] = api_key
        if requests_per_minute:
            kwargs["requests_per_minute"] = requests_per_minute
        return GeminiProvider(**kwargs)

    elif backend == "ollama":
        from providers.ollama_provider import OllamaProvider
        kwargs = {"temperature": temperature, "max_tokens": max_tokens}
        if model:
            kwargs["model"] = model
        return OllamaProvider(**kwargs)

    else:
        supported = ["groq", "gemini", "ollama"]
        raise ValueError(
            f"Unknown backend: {backend!r}. "
            f"Supported: {supported}. "
            "Add a new provider to providers/ to extend support."
        )


# ---------------------------------------------------------------------------
# Model config helpers (for multi_runner.py)
# ---------------------------------------------------------------------------

# Default multi-model experiment config
# Each entry will run the full experiment (all scenarios × variants × conditions)
DEFAULT_MODEL_CONFIGS = [
    {
        "provider": "groq",
        "model": "llama-3.1-8b-instant",
        "label": "llama-3.1-8b",
        "requests_per_minute": 30,
    },
    {
        "provider": "gemini",
        "model": "gemini-1.5-flash",
        "label": "gemini-1.5-flash",
        "requests_per_minute": 15,
    },
]

# Extended config for when you have quota to spare
EXTENDED_MODEL_CONFIGS = [
    {
        "provider": "groq",
        "model": "llama-3.1-8b-instant",
        "label": "llama-3.1-8b",
        "requests_per_minute": 30,
    },
    {
        "provider": "groq",
        "model": "gemma2-9b-it",
        "label": "gemma2-9b",
        "requests_per_minute": 30,
    },
    {
        "provider": "groq",
        "model": "mixtral-8x7b-32768",
        "label": "mixtral-8x7b",
        "requests_per_minute": 30,
    },
    {
        "provider": "gemini",
        "model": "gemini-1.5-flash",
        "label": "gemini-1.5-flash",
        "requests_per_minute": 15,
    },
]


def provider_from_config(mc: dict) -> BaseProvider:
    """
    Build a provider from a model config dict.

    Parameters
    ----------
    mc : dict
        Must have "provider" key. Optional: "model", "api_key", "requests_per_minute".

    Example
    -------
        mc = {"provider": "groq", "model": "llama-3.1-8b-instant"}
        provider = provider_from_config(mc)
    """
    return get_provider(
        backend=mc["provider"],
        model=mc.get("model"),
        api_key=mc.get("api_key"),
        requests_per_minute=mc.get("requests_per_minute"),
    )
