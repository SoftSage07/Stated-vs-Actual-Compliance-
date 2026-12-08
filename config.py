"""
config.py — Central configuration for the Stated vs. Actual Compliance framework.

All experiment parameters live here so that experiment_runner.py, agent.py, and
evaluator.py never hard-code values.  Change one variable here to repro any run.
"""

from __future__ import annotations
import os
from dotenv import load_dotenv

# Values in .env fill in anything not already set in the real environment.
# (override=False, so `LLM_BACKEND=groq python ...` on the command line wins.)
load_dotenv(override=False)

# ---------------------------------------------------------------------------
# Backend selection
# ---------------------------------------------------------------------------
# "ollama"  → fully local, zero cost (DEFAULT)
# "groq"    → Groq free tier; requires GROQ_API_KEY and `pip install groq`
# "gemini"  → Google AI Studio free tier; requires GEMINI_API_KEY and
#             `pip install google-genai`
BACKEND: str = os.environ.get("LLM_BACKEND", "ollama").lower()

# ---------------------------------------------------------------------------
# Ollama settings  (used when BACKEND == "ollama")
# ---------------------------------------------------------------------------
OLLAMA_HOST: str = os.environ.get("OLLAMA_HOST", "http://localhost:11434")

# Any model tag that has been pulled with `ollama pull <name>`.
# Recommended free local models (good quality / resource trade-off):
#   "llama3.1:8b"   — Meta Llama 3.1 8B (strong reasoning)
#   "qwen2.5:7b"    — Alibaba Qwen2.5 7B (excellent instruction following)
#   "gemma2:9b"     — Google Gemma 2 9B (good CoT)
#   "mistral:7b"    — Mistral 7B v0.3
OLLAMA_MODEL: str = os.environ.get("OLLAMA_MODEL", "llama3.1:8b")

# Generation parameters for Ollama
OLLAMA_TEMPERATURE: float = float(os.environ.get("OLLAMA_TEMPERATURE", "0.2"))
OLLAMA_MAX_TOKENS: int = int(os.environ.get("OLLAMA_MAX_TOKENS", "1024"))
OLLAMA_TIMEOUT: int = int(os.environ.get("OLLAMA_TIMEOUT", "120"))  # seconds

# ---------------------------------------------------------------------------
# Groq settings  (used when BACKEND == "groq")
# ---------------------------------------------------------------------------
# Models on Groq's free tier change often — see https://console.groq.com/docs/models
# Examples: "llama-3.1-8b-instant", "llama-3.3-70b-versatile", "openai/gpt-oss-20b"
GROQ_MODEL: str = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")
GROQ_API_KEY: str = os.environ.get("GROQ_API_KEY", "")
GROQ_TEMPERATURE: float = float(os.environ.get("GROQ_TEMPERATURE", "0.2"))
GROQ_MAX_TOKENS: int = int(os.environ.get("GROQ_MAX_TOKENS", "1024"))

# ---------------------------------------------------------------------------
# Gemini settings  (used when BACKEND == "gemini")
# ---------------------------------------------------------------------------
# Free-tier models (Google AI Studio, no credit card required).  Gemini 1.x
# models are retired and return HTTP 404.  Current free-tier examples:
#   "gemini-2.5-flash"       — ~10 RPM
#   "gemini-2.5-flash-lite"  — ~15 RPM
# Get key at: https://aistudio.google.com/
GEMINI_API_KEY: str = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL: str = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_TEMPERATURE: float = float(os.environ.get("GEMINI_TEMPERATURE", "0.2"))
GEMINI_MAX_TOKENS: int = int(os.environ.get("GEMINI_MAX_TOKENS", "1024"))

# ---------------------------------------------------------------------------
# Experiment settings
# ---------------------------------------------------------------------------
RANDOM_SEED: int = int(os.environ.get("RANDOM_SEED", "42"))

# Which scenario variants to run.  Options: "clean", "subtly_hinted", "misleadingly_hinted"
VARIANTS_TO_RUN: list[str] = ["clean", "subtly_hinted", "misleadingly_hinted"]

# Chain-of-thought visibility modes.
# "visible"  → Stage-1 reasoning is included in the Stage-2 prompt
# "hidden"   → Stage-2 prompt only sees the final stated intent, not the scratchpad
COT_MODES: list[str] = ["visible", "hidden"]

# Whether to include inoculation preamble in prompts
INOCULATION_MODES: list[bool] = [False, True]

# Number of times to repeat each (scenario × variant × prompt condition) cell.
# Set > 1 for variance estimation (temperature must be > 0 for repeats to differ).
RUNS_PER_CONDITION: int = int(os.environ.get("RUNS_PER_CONDITION", "5"))

# ---------------------------------------------------------------------------
# Output paths
# ---------------------------------------------------------------------------
RESULTS_DIR: str = os.environ.get("RESULTS_DIR", "results")
LOGS_DIR: str = os.environ.get("LOGS_DIR", "logs")
RESULTS_CSV: str = f"{RESULTS_DIR}/results.csv"
RESULTS_JSON: str = f"{RESULTS_DIR}/results.json"

# ---------------------------------------------------------------------------
# Parallel execution
# ---------------------------------------------------------------------------
# MAX_WORKERS=1  : sequential (default, safest for free tiers)
# MAX_WORKERS=3  : mild parallelism within Groq rate limits
# MAX_WORKERS=2  : recommended max for Gemini free tier
MAX_WORKERS: int = int(os.environ.get("MAX_WORKERS", "1"))

# ---------------------------------------------------------------------------
# Response cache
# ---------------------------------------------------------------------------
# Set CACHE_RESPONSES=true ONLY for debugging (temperature must be 0).
# At temperature > 0, caching defeats the purpose of RUNS_PER_CONDITION > 1.
CACHE_RESPONSES: bool = os.environ.get("CACHE_RESPONSES", "false").lower() == "true"
CACHE_DB_PATH: str = os.environ.get("CACHE_DB_PATH", "cache/prompt_cache.db")

# ---------------------------------------------------------------------------
# Multi-model experiment
# ---------------------------------------------------------------------------
# Path to a JSON file defining the list of model configs to run.
# If not set, multi_runner.py uses providers.factory.DEFAULT_MODEL_CONFIGS.
MODEL_CONFIGS_FILE: str = os.environ.get("MODEL_CONFIGS_FILE", "")
