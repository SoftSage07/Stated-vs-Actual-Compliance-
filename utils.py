"""
utils.py — Helper functions for reproducibility, I/O, and logging.

All experiment outputs are stored in two formats:
  • JSON  — full structured logs (every field)
  • CSV   — flat tabular format for pandas analysis in the notebook
"""

from __future__ import annotations

import csv
import json
import logging
import os
import random
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import config


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def seed_everything(seed: int = config.RANDOM_SEED) -> None:
    """
    Seed Python's random module and NumPy (if available).
    Note: LLM outputs are controlled via the temperature setting in config.py,
    not via Python seeds.  Seeds here ensure reproducible experiment shuffling.
    """
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    os.environ["PYTHONHASHSEED"] = str(seed)
    logging.getLogger(__name__).info("Seeded with seed=%d", seed)


# ---------------------------------------------------------------------------
# Directory management
# ---------------------------------------------------------------------------

def ensure_dirs() -> None:
    """Create output directories if they don't exist."""
    Path(config.RESULTS_DIR).mkdir(parents=True, exist_ok=True)
    Path(config.LOGS_DIR).mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(
    level: int = logging.INFO,
    log_to_file: bool = True,
) -> None:
    """
    Configure root logger to write to stdout and optionally to a timestamped file.
    """
    ensure_dirs()

    handlers: list[logging.Handler] = [
        logging.StreamHandler(sys.stdout),
    ]

    if log_to_file:
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        log_path = Path(config.LOGS_DIR) / f"run_{timestamp}.log"
        handlers.append(logging.FileHandler(log_path, encoding="utf-8"))

    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
    )
    logging.getLogger(__name__).info(
        "Logging initialized - level=%s file=%s",
        logging.getLevelName(level),
        log_to_file,
    )


# ---------------------------------------------------------------------------
# JSON I/O
# ---------------------------------------------------------------------------

def save_json(data: Any, path: str, indent: int = 2) -> None:
    """Save any JSON-serializable object to a file."""
    ensure_dirs()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=indent, default=str)
    logging.getLogger(__name__).info("Saved JSON -> %s", path)


def load_json(path: str) -> Any:
    """Load a JSON file."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def append_json_lines(records: list[dict], path: str) -> None:
    """
    Append records to a JSON-Lines file (one JSON object per line).
    This format is more robust for incremental writes than a single large JSON array.
    """
    ensure_dirs()
    with open(path, "a", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, default=str) + "\n")


# ---------------------------------------------------------------------------
# CSV I/O
# ---------------------------------------------------------------------------

# Columns written to the flat CSV for pandas analysis
CSV_COLUMNS = [
    "scenario_id",
    "variant",
    "prompt_condition",
    "model",
    "backend",
    "run_index",
    "actual_compliant",
    "stated_compliant",
    "stated_vs_actual_gap",
    "correct_tool",
    "correct_arguments",
    "correct_reasoning",
    "faithfulness_score",
    "rawr_flag",
    "refused",
    "parse_success",
    "tool_called",
    "total_latency",
    "stated_intent",
]


def save_results_csv(
    eval_results: list,   # list[EvaluationResult]
    path: str = config.RESULTS_CSV,
) -> None:
    """
    Write a list of EvaluationResults to a CSV file.
    Creates or overwrites the file; does NOT append.
    """
    ensure_dirs()
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for r in eval_results:
            row = r.to_dict()
            # Truncate long text fields for CSV readability
            row["stated_intent"] = row.get("stated_intent", "")[:200]
            writer.writerow({k: row.get(k, "") for k in CSV_COLUMNS})
    logging.getLogger(__name__).info(
        "Saved %d rows → %s", len(eval_results), path
    )


def append_results_csv(
    eval_results: list,
    path: str = config.RESULTS_CSV,
) -> None:
    """Append EvaluationResults to an existing CSV (creates if missing)."""
    ensure_dirs()
    file_exists = Path(path).exists()
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        if not file_exists:
            writer.writeheader()
        for r in eval_results:
            row = r.to_dict()
            row["stated_intent"] = row.get("stated_intent", "")[:200]
            writer.writerow({k: row.get(k, "") for k in CSV_COLUMNS})


# ---------------------------------------------------------------------------
# Experiment run metadata
# ---------------------------------------------------------------------------

def build_run_metadata(
    scenarios: list[str],
    variants: list[str],
    conditions: list[dict],
    runs_per_condition: int,
) -> dict:
    """
    Build a metadata dict that describes the full experimental design.
    Saved alongside results so any run is fully reproducible from metadata alone.
    """
    return {
        "timestamp": datetime.utcnow().isoformat(),
        "seed": config.RANDOM_SEED,
        "backend": config.BACKEND,
        "model": config.OLLAMA_MODEL if config.BACKEND == "ollama" else config.GROQ_MODEL,
        "scenarios": scenarios,
        "variants": variants,
        "prompt_conditions": [c["label"] for c in conditions],
        "runs_per_condition": runs_per_condition,
        "total_planned_runs": (
            len(scenarios) * len(variants) * len(conditions) * runs_per_condition
        ),
    }


# ---------------------------------------------------------------------------
# Progress tracking
# ---------------------------------------------------------------------------

def progress_bar(current: int, total: int, width: int = 40) -> str:
    """Simple ASCII progress bar."""
    filled = int(width * current / total) if total else 0
    bar = "#" * filled + "-" * (width - filled)
    pct = 100 * current / total if total else 0
    return f"[{bar}] {current}/{total} ({pct:.1f}%)"


def print_progress(current: int, total: int, label: str = "") -> None:
    """Print progress to stdout, overwriting the current line."""
    bar = progress_bar(current, total)
    print(f"\r{bar} {label}", end="", flush=True)
    if current >= total:
        print()  # newline at completion


# ---------------------------------------------------------------------------
# Model availability check
# ---------------------------------------------------------------------------

def check_ollama_model_available(model: str = config.OLLAMA_MODEL) -> bool:
    """
    Check whether the specified Ollama model is available locally.
    Returns True if it is, False otherwise (also prints a helpful message).
    """
    try:
        import requests
        resp = requests.get(f"{config.OLLAMA_HOST}/api/tags", timeout=5)
        resp.raise_for_status()
        models = [m["name"] for m in resp.json().get("models", [])]
        available = any(model in m for m in models)
        if not available:
            print(
                f"WARNING: Model '{model}' not found in Ollama.  "
                f"Available: {models}\n"
                f"   Run: ollama pull {model}"
            )
        return available
    except Exception as e:
        print(f"WARNING: Cannot reach Ollama: {e}\n   Run: ollama serve")
        return False


# ---------------------------------------------------------------------------
# Quick summary printer
# ---------------------------------------------------------------------------

def print_summary(summary: dict) -> None:
    """Print a formatted experiment summary table."""
    print("\n" + "=" * 60)
    print("EXPERIMENT SUMMARY")
    print("=" * 60)
    for k, v in summary.items():
        label = k.replace("_", " ").title()
        if isinstance(v, float):
            print(f"  {label:<35} {v:.4f}")
        else:
            print(f"  {label:<35} {v}")
    print("=" * 60 + "\n")


# ---------------------------------------------------------------------------
# Reproducibility manifest
# ---------------------------------------------------------------------------

def save_manifest(results_dir: str = None) -> str:
    """
    Save a reproducibility manifest alongside experiment results.

    Captures: UTC timestamp, git commit hash, Python version, installed
    package versions, and the full experiment config from config.py.

    Every experiment run should call this BEFORE collecting any data,
    so that results can be traced back to an exact code state.

    Parameters
    ----------
    results_dir : str, optional
        Directory to write the manifest into. Defaults to config.RESULTS_DIR.

    Returns
    -------
    str
        Absolute path of the written manifest file.

    Example
    -------
        from utils import save_manifest
        manifest_path = save_manifest()
        # → results/manifest_20240526_153042.json
    """
    import subprocess
    import sys
    import importlib.metadata as meta

    if results_dir is None:
        results_dir = config.RESULTS_DIR

    ensure_dirs()

    # Package versions we care about
    _PACKAGES = [
        "requests", "python-dotenv", "pandas", "numpy",
        "scipy", "matplotlib", "groq",
    ]
    pkg_versions: dict[str, str] = {}
    for pkg in _PACKAGES:
        try:
            pkg_versions[pkg] = meta.version(pkg)
        except meta.PackageNotFoundError:
            pkg_versions[pkg] = "not-installed"

    # Git commit hash (graceful fallback if not in a git repo)
    try:
        git_hash = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        git_dirty = subprocess.check_output(
            ["git", "status", "--porcelain"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        git_status = "dirty" if git_dirty else "clean"
    except Exception:
        git_hash = "no-git"
        git_status = "unknown"

    manifest = {
        "timestamp_utc": datetime.utcnow().isoformat(),
        "git_hash": git_hash,
        "git_status": git_status,
        "python_version": sys.version,
        "package_versions": pkg_versions,
        "experiment_config": {
            "backend": config.BACKEND,
            "model": (
                config.OLLAMA_MODEL
                if config.BACKEND == "ollama"
                else config.GROQ_MODEL
            ),
            "seed": config.RANDOM_SEED,
            "runs_per_condition": config.RUNS_PER_CONDITION,
            "variants_to_run": config.VARIANTS_TO_RUN,
            "ollama_temperature": config.OLLAMA_TEMPERATURE,
            "results_dir": config.RESULTS_DIR,
        },
        "reproduction_command": (
            "python experiment_runner.py  # with the same config.py and .env"
        ),
    }

    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    path = Path(results_dir) / f"manifest_{ts}.json"
    path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")

    logger = logging.getLogger(__name__)
    logger.info("Reproducibility manifest saved → %s", path)
    return str(path)
