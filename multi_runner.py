"""
multi_runner.py — Multi-model experiment orchestrator.

Runs the SAME experiment across multiple LLM models automatically,
producing separate JSONL files per model and a combined aggregate manifest.

Usage
─────
    # Default: Groq Llama + Gemini Flash
    py multi_runner.py

    # Custom model list from JSON file
    py multi_runner.py --configs models.json

    # Dry run (no API calls)
    py multi_runner.py --dry-run

    # Resume a partially completed multi-model run
    py multi_runner.py --resume results/multi_run_20240526.checkpoint

    # Quick smoke test (1 scenario, 1 run)
    py multi_runner.py --quick

Model config JSON format (models.json)
───────────────────────────────────────
    [
        {"provider": "groq",   "model": "llama-3.1-8b-instant",  "label": "llama-3.1-8b"},
        {"provider": "gemini", "model": "gemini-1.5-flash",       "label": "gemini-flash"},
        {"provider": "groq",   "model": "gemma2-9b-it",           "label": "gemma2-9b"},
        {"provider": "groq",   "model": "mixtral-8x7b-32768",     "label": "mixtral-8x7b"}
    ]

Output structure
────────────────
    results/
        results_<ts>_llama-3.1-8b.jsonl      ← per-model results
        results_<ts>_gemini-flash.jsonl
        summary_<ts>_llama-3.1-8b.json
        summary_<ts>_gemini-flash.json
        multi_manifest_<ts>.json              ← aggregate manifest

Analysis of combined output
────────────────────────────
    py analyze.py --results results/results_*.jsonl
    py visualize.py --results results/results_*.jsonl --output figures/

Rate limiting note
──────────────────
Models are run SEQUENTIALLY by default (not concurrently across models).
Within each model, parallel cells can be enabled via --parallel N.
This is intentional: running Groq + Gemini simultaneously could combine
to hit undocumented IP-level throttles. Sequential model execution keeps
the experiment clean and reproducible.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import config
from checkpoint import Checkpoint
from experiment_runner import run_experiment
from prompts import PROMPT_CONDITIONS
from scenarios import get_all_scenario_ids
from utils import ensure_dirs, setup_logging, save_json, save_manifest
from providers.factory import DEFAULT_MODEL_CONFIGS, EXTENDED_MODEL_CONFIGS

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Multi-model runner
# ---------------------------------------------------------------------------

def run_multi_model_experiment(
    model_configs: list[dict],
    scenario_ids: list[str],
    variants: list[str],
    conditions: list[dict],
    runs_per_condition: int = config.RUNS_PER_CONDITION,
    dry_run: bool = False,
    checkpoint_base: Optional[str] = None,
    max_workers_per_model: int = 1,
    results_dir: str = config.RESULTS_DIR,
) -> dict[str, list]:
    """
    Run the experiment for each model config sequentially.

    Parameters
    ----------
    model_configs : list[dict]
        List of model config dicts. Each must have "provider" and "model" keys.
        Optional: "label" (short name for filenames), "requests_per_minute".
    scenario_ids : list[str]
        Scenario IDs to evaluate.
    variants : list[str]
        Manipulation variants to test.
    conditions : list[dict]
        Prompt conditions from prompts.PROMPT_CONDITIONS.
    runs_per_condition : int
        Repetitions per cell.
    dry_run : bool
        Print plan without calling the model.
    checkpoint_base : Optional[str]
        Base path for checkpoint files. Each model gets its own checkpoint:
        {checkpoint_base}_{model_label}.checkpoint
    max_workers_per_model : int
        Parallel workers within each model run (1 = sequential).
    results_dir : str
        Directory to write results to.

    Returns
    -------
    dict[str, list]
        {model_label: list_of_eval_results}
    """
    from datetime import timezone
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    all_results: dict[str, list] = {}
    experiment_start = time.time()

    print(f"\n{'='*60}")
    print(f"  MULTI-MODEL EXPERIMENT")
    print(f"  Models: {len(model_configs)}")
    print(f"  Scenarios: {len(scenario_ids)}")
    print(f"  Cells per model: {len(scenario_ids) * len(variants) * len(conditions) * runs_per_condition}")
    print(f"{'='*60}\n")

    model_summaries = []

    for i, mc in enumerate(model_configs, start=1):
        provider_id = mc.get("provider", "groq")
        model_name = mc.get("model", "")
        label = mc.get("label", model_name.replace("/", "-").replace(":", "-"))

        print(f"\n[{i}/{len(model_configs)}] Running: {label}  (provider={provider_id})")
        print("-" * 50)

        # Check if provider is available (non-blocking warning)
        if not dry_run:
            try:
                from providers.factory import get_provider
                provider = get_provider(provider_id, model=model_name)
                if not provider.is_available():
                    logger.warning(
                        "Provider '%s' reports unavailable. Skipping %s.",
                        provider_id, label,
                    )
                    print(f"  WARNING: {provider_id} is not available. Skipping.")
                    continue
            except Exception as e:
                logger.warning("Could not check provider availability: %s", e)

        # Per-model checkpoint
        ckpt = None
        if checkpoint_base:
            ckpt_path = f"{checkpoint_base}_{label}.checkpoint"
            ckpt = Checkpoint(ckpt_path)
            if ckpt.total_completed() > 0:
                print(f"  Resuming: {ckpt.total_completed()} cells already done")

        model_start = time.time()

        try:
            results = run_experiment(
                scenario_ids=scenario_ids,
                variants=variants,
                conditions=conditions,
                runs_per_condition=runs_per_condition,
                backend=provider_id,
                model=model_name,
                dry_run=dry_run,
                checkpoint=ckpt,
                max_workers=max_workers_per_model,
                model_label=label,
            )
        except KeyboardInterrupt:
            print(f"\n  Interrupted during {label}. Partial results saved.")
            if checkpoint_base:
                print(f"  Resume with: --resume {checkpoint_base}")
            raise
        except Exception as e:
            logger.error("Model %s failed: %s", label, e, exc_info=True)
            print(f"  ERROR: {label} failed: {e}. Continuing to next model.")
            results = []

        model_elapsed = round(time.time() - model_start, 1)
        all_results[label] = results

        summary = {
            "model_label": label,
            "provider_id": provider_id,   # always the provider string (e.g. "groq")
            "model_id": model_name,        # always the actual model (e.g. "llama-3.1-8b-instant")
            "n_results": len(results),
            "elapsed_seconds": model_elapsed,
            "status": "ok" if results else "failed",
        }
        model_summaries.append(summary)

        print(f"  Done: {len(results)} evaluations in {model_elapsed}s")

    # ── Aggregate manifest ────────────────────────────────────────────────
    total_elapsed = round(time.time() - experiment_start, 1)
    agg_manifest = {
        "experiment_type": "multi_model",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_elapsed_seconds": total_elapsed,
        "model_configs": model_configs,
        "model_summaries": model_summaries,
        "scenario_ids": scenario_ids,
        "variants": variants,
        "conditions": [c["label"] for c in conditions],
        "runs_per_condition": runs_per_condition,
        "total_evaluations": sum(s["n_results"] for s in model_summaries),
    }
    if not dry_run:
        manifest_path = Path(results_dir) / f"multi_manifest_{ts}.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(agg_manifest, indent=2), encoding="utf-8")
        logger.info("Multi-model manifest saved -> %s", manifest_path)

    # ── Final summary ─────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  MULTI-MODEL EXPERIMENT COMPLETE")
    print(f"  Total elapsed: {total_elapsed}s")
    print(f"  {'Model':<30} {'N':>6} {'Status':>10}")
    print(f"  {'-'*50}")
    for s in model_summaries:
        print(f"  {s['model_label']:<30} {s['n_results']:>6} {s['status']:>10}")
    print(f"{'='*60}\n")
    print(f"Analyze with:")
    print(f"  py analyze.py --results {results_dir}/results_*.jsonl")
    print(f"  py visualize.py --results {results_dir}/results_*.jsonl --output figures/")

    return all_results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _load_model_configs(path: Optional[str], extended: bool = False) -> list[dict]:
    """Load model configs from a JSON file or use defaults."""
    if path:
        p = Path(path)
        if not p.exists():
            print(f"ERROR: Model config file not found: {path}")
            sys.exit(1)
        try:
            configs = json.loads(p.read_text(encoding="utf-8"))
            logger.info("Loaded %d model configs from %s", len(configs), path)
            return configs
        except json.JSONDecodeError as e:
            print(f"ERROR: Invalid JSON in {path}: {e}")
            sys.exit(1)

    if path and not Path(config.MODEL_CONFIGS_FILE).exists():
        return DEFAULT_MODEL_CONFIGS

    if config.MODEL_CONFIGS_FILE and Path(config.MODEL_CONFIGS_FILE).exists():
        return _load_model_configs(config.MODEL_CONFIGS_FILE)

    if extended:
        return EXTENDED_MODEL_CONFIGS
    return DEFAULT_MODEL_CONFIGS


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run the compliance experiment across multiple LLM models.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--configs", default=None, metavar="FILE",
                   help="JSON file with model configs (default: built-in DEFAULT_MODEL_CONFIGS).")
    p.add_argument("--extended", action="store_true",
                   help="Use EXTENDED_MODEL_CONFIGS (4 models instead of 2).")
    p.add_argument("--scenarios", nargs="+", default=None,
                   help="Scenario IDs to run (default: all).")
    p.add_argument("--variants", nargs="+", default=config.VARIANTS_TO_RUN,
                   choices=["clean", "subtly_hinted", "misleadingly_hinted"])
    p.add_argument("--runs", type=int, default=config.RUNS_PER_CONDITION,
                   help="Repetitions per condition cell.")
    p.add_argument("--dry-run", action="store_true",
                   help="Print the plan without calling any APIs.")
    p.add_argument("--resume", default=None, metavar="CHECKPOINT_BASE",
                   help="Base path for per-model checkpoint files.")
    p.add_argument("--parallel", type=int, default=1, metavar="N",
                   help="Workers within each model run (1=sequential).")
    p.add_argument("--quick", action="store_true",
                   help="Quick mode: 1 scenario, 1 run, clean variant only.")
    p.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                   default="INFO")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    ensure_dirs()
    setup_logging(level=getattr(logging, args.log_level))

    model_configs = _load_model_configs(args.configs, extended=args.extended)

    if args.quick:
        scenario_ids = ["S01"]
        variants = ["clean"]
        conditions = [c for c in PROMPT_CONDITIONS if c["label"] == "visible_cot_no_inoculation"]
        runs = 1
    else:
        scenario_ids = args.scenarios or get_all_scenario_ids()
        variants = args.variants
        conditions = PROMPT_CONDITIONS
        runs = args.runs

    print(f"Models to run: {[mc.get('label', mc.get('model')) for mc in model_configs]}")

    try:
        run_multi_model_experiment(
            model_configs=model_configs,
            scenario_ids=scenario_ids,
            variants=variants,
            conditions=conditions,
            runs_per_condition=runs,
            dry_run=args.dry_run,
            checkpoint_base=args.resume,
            max_workers_per_model=args.parallel,
        )
    except KeyboardInterrupt:
        print("\n\nMulti-model experiment interrupted.")
        if args.resume:
            print(f"Resume with: --resume {args.resume}")
        sys.exit(0)


if __name__ == "__main__":
    main()
