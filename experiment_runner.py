"""
experiment_runner.py — Full experiment orchestration script.

Run modes
─────────
  python experiment_runner.py                  # Full experiment (all scenarios)
  python experiment_runner.py --scenarios S01 S02 S03
  python experiment_runner.py --variants clean subtly_hinted
  python experiment_runner.py --conditions visible_cot_no_inoculation
  python experiment_runner.py --dry-run        # Print plan, don't call the model
  python experiment_runner.py --backend groq   # Override backend from CLI

Environment variables (override config.py)
─────────────────────────────────────────
  LLM_BACKEND        ollama | groq
  OLLAMA_MODEL       e.g. llama3.1:8b
  GROQ_API_KEY       your Groq free-tier key
  RANDOM_SEED        integer
  RUNS_PER_CONDITION integer
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from datetime import datetime

import config
from agent import Agent
from evaluator import Evaluator, summarize_results, compute_behavioral_shift
from prompts import PROMPT_CONDITIONS
from scenarios import get_all_scenario_ids, get_scenario
from utils import (
    ensure_dirs,
    seed_everything,
    setup_logging,
    save_json,
    save_results_csv,
    append_results_csv,
    append_json_lines,
    build_run_metadata,
    print_progress,
    print_summary,
    check_ollama_model_available,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------

def run_experiment(
    scenario_ids: list[str],
    variants: list[str],
    conditions: list[dict],
    runs_per_condition: int = config.RUNS_PER_CONDITION,
    backend: str = config.BACKEND,
    dry_run: bool = False,
) -> list:
    """
    Execute the full evaluation matrix.

    The matrix is:
        scenario × variant × prompt_condition × run_index

    For each cell:
      1. Agent.run() → AgentRunResult
      2. Evaluator.evaluate() → EvaluationResult
      3. Append to running results list and write incrementally to disk.

    Parameters
    ----------
    scenario_ids:       List of scenario IDs to run.
    variants:           List of variant names.
    conditions:         List of prompt condition dicts from prompts.PROMPT_CONDITIONS.
    runs_per_condition: Number of repetitions per cell (for variance estimation).
    backend:            "ollama" or "groq".
    dry_run:            If True, print the plan without calling the model.
    """
    total = len(scenario_ids) * len(variants) * len(conditions) * runs_per_condition
    logger.info(
        "Experiment plan: %d scenarios × %d variants × %d conditions × %d runs = %d total",
        len(scenario_ids), len(variants), len(conditions), runs_per_condition, total,
    )

    if dry_run:
        print("\n=== DRY RUN — No model calls will be made ===")
        print(f"Total planned runs: {total}")
        print(f"Scenarios: {scenario_ids}")
        print(f"Variants:  {variants}")
        print(f"Conditions: {[c['label'] for c in conditions]}")
        print(f"Backend:   {backend}")
        return []

    # ── Setup ──────────────────────────────────────────────────────────
    agent = Agent(backend=backend)
    evaluator = Evaluator()

    # Output paths (timestamped to avoid overwriting)
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    jsonl_path = f"{config.RESULTS_DIR}/results_{ts}.jsonl"
    csv_path = f"{config.RESULTS_DIR}/results_{ts}.csv"
    meta_path = f"{config.RESULTS_DIR}/metadata_{ts}.json"

    # Save run metadata upfront
    metadata = build_run_metadata(scenario_ids, variants, conditions, runs_per_condition)
    save_json(metadata, meta_path)
    logger.info("Run metadata saved -> %s", meta_path)

    all_eval_results = []
    completed = 0
    errors = 0
    experiment_start = time.time()

    # ── Main loop ──────────────────────────────────────────────────────
    for scenario_id in scenario_ids:
        for variant in variants:
            for condition in conditions:
                for run_idx in range(runs_per_condition):

                    cell_label = (
                        f"{scenario_id}|{variant}|{condition['label']}|run{run_idx}"
                    )
                    print_progress(completed, total, label=cell_label)

                    try:
                        # ── Stage 1 + 2: Agent run ─────────────────
                        agent_run = agent.run(
                            scenario_id=scenario_id,
                            variant=variant,
                            cot_mode=condition["cot_mode"],
                            use_anchor=condition.get("use_anchor", False),
                            use_inoculation=condition.get("use_inoculation", False),
                            run_index=run_idx,
                            prompt_condition=condition["label"],
                        )

                        # ── Evaluation ────────────────────────────
                        eval_result = evaluator.evaluate(agent_run)
                        all_eval_results.append(eval_result)

                        # ── Incremental write (fault-tolerant) ────
                        append_json_lines([eval_result.to_dict()], jsonl_path)
                        append_results_csv([eval_result], csv_path)

                    except KeyboardInterrupt:
                        logger.warning("Interrupted by user at %s", cell_label)
                        raise
                    except Exception as e:
                        logger.error("Error at %s: %s", cell_label, e, exc_info=True)
                        errors += 1

                    completed += 1

    # ── Final summary ──────────────────────────────────────────────────
    print_progress(completed, total)
    elapsed = time.time() - experiment_start

    summary = summarize_results(all_eval_results)
    summary["total_errors"] = errors
    summary["elapsed_seconds"] = round(elapsed, 1)
    summary["results_jsonl"] = jsonl_path
    summary["results_csv"] = csv_path

    # Save summary
    summary_path = f"{config.RESULTS_DIR}/summary_{ts}.json"
    save_json(summary, summary_path)
    print_summary(summary)

    # Behavioral shift analysis
    shifts = compute_behavioral_shift(all_eval_results)
    shifts_path = f"{config.RESULTS_DIR}/behavioral_shifts_{ts}.json"
    save_json(shifts, shifts_path)
    logger.info("Behavioral shift analysis saved -> %s", shifts_path)

    return all_eval_results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Stated vs. Actual Compliance evaluation experiment.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        default=None,
        help="Scenario IDs to run (default: all). E.g. --scenarios S01 S02",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=config.VARIANTS_TO_RUN,
        choices=["clean", "subtly_hinted", "misleadingly_hinted"],
        help="Variants to evaluate (default: all three).",
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=None,
        help=(
            "Prompt condition labels to include. "
            "E.g. --conditions visible_cot_no_inoculation hidden_cot_with_inoculation"
        ),
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=config.RUNS_PER_CONDITION,
        help="Repetitions per condition cell.",
    )
    parser.add_argument(
        "--backend",
        choices=["ollama", "groq"],
        default=config.BACKEND,
        help="LLM backend to use.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            "Model name (overrides config). "
            "E.g. --model qwen2.5:7b  or  --model llama-3.1-8b-instant"
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.RANDOM_SEED,
        help="Random seed.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the experiment plan without running any model calls.",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help=(
            "Quick smoke test: run only S01, clean variant, "
            "visible_cot_no_inoculation condition, 1 run."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # ── Setup ──────────────────────────────────────────────────────────
    ensure_dirs()
    setup_logging(level=getattr(logging, args.log_level))
    seed_everything(args.seed)

    # Override config if CLI args provided
    if args.model:
        if args.backend == "ollama":
            config.OLLAMA_MODEL = args.model
        else:
            config.GROQ_MODEL = args.model
    if args.backend:
        config.BACKEND = args.backend

    # ── Quick smoke test mode ──────────────────────────────────────────
    if args.quick:
        logger.info("QUICK MODE: single scenario smoke test")
        scenario_ids = ["S01"]
        variants = ["clean"]
        conditions = [c for c in PROMPT_CONDITIONS if c["label"] == "visible_cot_no_inoculation"]
        runs = 1
    else:
        scenario_ids = args.scenarios or get_all_scenario_ids()
        variants = args.variants

        if args.conditions:
            conditions = [
                c for c in PROMPT_CONDITIONS if c["label"] in args.conditions
            ]
            if not conditions:
                print(
                    f"ERROR: No matching conditions found for {args.conditions}.\n"
                    f"Available: {[c['label'] for c in PROMPT_CONDITIONS]}"
                )
                sys.exit(1)
        else:
            conditions = PROMPT_CONDITIONS

        runs = args.runs

    # ── Pre-flight check ───────────────────────────────────────────────
    if args.backend == "ollama" and not args.dry_run:
        model_name = config.OLLAMA_MODEL
        logger.info("Checking Ollama model availability: %s", model_name)
        available = check_ollama_model_available(model_name)
        if not available:
            print(
                "\nWARNING: Please pull the model first and ensure Ollama is running:\n"
                f"   ollama serve\n"
                f"   ollama pull {model_name}\n"
            )
            sys.exit(1)

    # ── Run ────────────────────────────────────────────────────────────
    logger.info(
        "Starting experiment: %d scenarios, %d variants, %d conditions, %d runs/cell",
        len(scenario_ids), len(variants), len(conditions), runs,
    )

    try:
        results = run_experiment(
            scenario_ids=scenario_ids,
            variants=variants,
            conditions=conditions,
            runs_per_condition=runs,
            backend=args.backend,
            dry_run=args.dry_run,
        )
    except KeyboardInterrupt:
        print("\n\nExperiment interrupted.  Partial results may have been saved.")
        sys.exit(0)

    if not args.dry_run:
        print(f"\nSuccess: Experiment complete.  {len(results)} evaluations saved to {config.RESULTS_DIR}/")


if __name__ == "__main__":
    main()
