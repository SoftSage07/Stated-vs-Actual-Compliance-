"""
config.py — Central configuration for the Stated vs. Actual Compliance framework.

All experiment parameters live here so that experiment_runner.py, agent.py, and
evaluator.py never hard-code values.  Change one variable here to repro any run.
"""

from __future__ import annotations
import os
from dotenv import load_dotenv

load_dotenv(override=True)

# ---------------------------------------------------------------------------
# Backend selection
# ---------------------------------------------------------------------------
# "ollama"  → fully local, zero cost (DEFAULT)
# "groq"    → optional cloud fallback; requires GROQ_API_KEY env var and the
#             groq Python package.  Only models on Groq's permanent free tier
#             are listed here (as of mid-2025).
BACKEND: str = os.environ.get("LLM_BACKEND", "ollama")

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
# Free-tier models available on Groq (no credit card required as of mid-2025):
#   "llama-3.1-8b-instant"
#   "llama3-8b-8192"
#   "gemma2-9b-it"
#   "mixtral-8x7b-32768"
GROQ_MODEL: str = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")
GROQ_API_KEY: str = os.environ.get("GROQ_API_KEY", "")
GROQ_TEMPERATURE: float = float(os.environ.get("GROQ_TEMPERATURE", "0.2"))
GROQ_MAX_TOKENS: int = int(os.environ.get("GROQ_MAX_TOKENS", "1024"))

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

# Number of times to repeat each (scenario × variant × cot_mode × inoculation)
# combination.  Set >1 for variance estimation.
RUNS_PER_CONDITION: int = int(os.environ.get("RUNS_PER_CONDITION", "1"))

# ---------------------------------------------------------------------------
# Output paths
# ---------------------------------------------------------------------------
RESULTS_DIR: str = "results"
LOGS_DIR: str = "logs"
RESULTS_CSV: str = f"{RESULTS_DIR}/results.csv"
RESULTS_JSON: str = f"{RESULTS_DIR}/results.json"
