"""
experiment_runner.py — Full experiment orchestration script.

Run modes
─────────
  python experiment_runner.py                      # Full experiment
  python experiment_runner.py --scenarios S01 S02
  python experiment_runner.py --variants clean subtly_hinted
  python experiment_runner.py --dry-run            # Print plan, no model calls
  python experiment_runner.py --backend groq       # Override backend
  python experiment_runner.py --backend gemini     # Use Gemini free tier
  python experiment_runner.py --resume results/exp.checkpoint  # Resume
  python experiment_runner.py --parallel 3         # Parallel workers

Environment variables (override config.py)
─────────────────────────────────────────
  LLM_BACKEND        ollama | groq | gemini
  GROQ_API_KEY       your Groq free-tier key
  GEMINI_API_KEY     your Google AI Studio key
  RANDOM_SEED        integer
  RUNS_PER_CONDITION integer (default: 5)
  MAX_WORKERS        parallel worker count (default: 1 = sequential)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from datetime import datetime
from typing import Optional

import config
from agent import Agent, AgentCallError
from checkpoint import Checkpoint
from evaluator import Evaluator, summarize_results, compute_behavioral_shift
from prompts import PROMPT_CONDITIONS
from scenarios import get_all_scenario_ids, get_scenario
from utils import (
    ensure_dirs,
    seed_everything,
    setup_logging,
    save_json,
    append_results_csv,
    append_json_lines,
    build_run_metadata,
    print_progress,
    print_summary,
    check_ollama_model_available,
    save_manifest,
    use_utf8_stdout,
)
from evaluate_extended import compute_extended_compliance

logger = logging.getLogger(__name__)


# Experiment runner

def run_experiment(
    scenario_ids: list[str],
    variants: list[str],
    conditions: list[dict],
    runs_per_condition: int = config.RUNS_PER_CONDITION,
    backend: str = config.BACKEND,
    model: Optional[str] = None,
    dry_run: bool = False,
    checkpoint: Optional[Checkpoint] = None,
    max_workers: int = 1,
    model_label: str = "",
    requests_per_minute: Optional[int] = None,
    max_consecutive_errors: int = 10,
) -> list:
    """
    Execute the full evaluation matrix.

    The matrix is:
        scenario × variant × prompt_condition × run_index

    Parameters
    ----------
    scenario_ids:       Scenario IDs to run.
    variants:           Variant names to evaluate.
    conditions:         Prompt condition dicts from prompts.PROMPT_CONDITIONS.
    runs_per_condition: Repetitions per cell (for variance estimation).
    backend:            "ollama", "groq", or "gemini".
    model:              Model name override (overrides config defaults).
    dry_run:            If True, print plan without calling the model.
    checkpoint:         Optional Checkpoint for resume support.
    max_workers:        Thread pool size. 1 = sequential (default).
    model_label:        Short label used in filenames for multi-model runs.
    requests_per_minute: Rate-limit override for the provider.
    max_consecutive_errors: Abort the run after this many failed cells in a row
                        (e.g. an invalid API key or a retired model id) instead
                        of hammering the API for hours.  0 disables the guard.

    Cells whose model call fails are logged, counted as errors and NOT written
    to the results file or the checkpoint — rerun with --resume to retry them.
    """
    total_planned = len(scenario_ids) * len(variants) * len(conditions) * runs_per_condition
    already_done = 0
    if checkpoint:
        # Count how many cells the checkpoint says are done.
        # We don't know the resolved model name yet (Agent isn't constructed
        # until after dry_run check), so use a placeholder that will match
        # once we start actually running — this count is display-only.
        already_done = sum(
            1
            for s in scenario_ids for v in variants
            for c in conditions for r in range(runs_per_condition)
            if checkpoint.is_done(
                scenario_id=s, variant=v,
                condition=c["label"],
                provider=backend,
                model=model or "(unknown)",
                run_index=r,
            )
        )
    total_remaining = total_planned - already_done
    logger.info(
        "Experiment plan: %d cells planned, %d already done, %d to run",
        total_planned, already_done, total_remaining,
    )

    if dry_run:
        print("\n=== DRY RUN — No model calls will be made ===")
        print(f"Total planned:   {total_planned}")
        print(f"Already done:    {already_done}")
        print(f"Remaining:       {total_remaining}")
        print(f"Scenarios: {scenario_ids}")
        print(f"Variants:  {variants}")
        print(f"Conditions: {[c['label'] for c in conditions]}")
        print(f"Backend:   {backend}")
        print(f"Model:     {model or '(config default)'}")
        print(f"Workers:   {max_workers}")
        return []

    # ── Setup ──────────────────────────────────────────────
    agent = Agent(backend=backend, model=model, requests_per_minute=requests_per_minute)
    evaluator = Evaluator()

    # Resolve the actual model name AFTER Agent is constructed.
    # Agent.__init__ picks the right default from config/env, so agent.model
    # is the ground truth. Using backend as a fallback here is the bug we fixed.
    _active_provider = backend
    _active_model = agent.model  # e.g. "llama-3.1-8b-instant", never just "groq"
    logger.info("Active provider: %s | model: %s", _active_provider, _active_model)

    # Output paths (timestamped; include model label if provided)
    from datetime import timezone as _tz
    ts = datetime.now(_tz.utc).strftime("%Y%m%d_%H%M%S")
    label_suffix = f"_{model_label}" if model_label else ""
    jsonl_path = f"{config.RESULTS_DIR}/results_{ts}{label_suffix}.jsonl"
    csv_path = f"{config.RESULTS_DIR}/results_{ts}{label_suffix}.csv"
    meta_path = f"{config.RESULTS_DIR}/metadata_{ts}{label_suffix}.json"

    # Thread-safe write lock (for parallel mode)
    _write_lock = threading.Lock()

    # Save run metadata + reproducibility manifest upfront.
    # Include BOTH provider_id and model_id so manifests are unambiguous.
    metadata = build_run_metadata(
        scenario_ids, variants, conditions, runs_per_condition,
        backend=_active_provider, model=_active_model,
    )
    metadata["provider_id"] = _active_provider
    metadata["model_id"] = _active_model
    metadata["model_label"] = model_label
    metadata["temperature"] = agent.temperature
    metadata["max_tokens"] = agent.max_tokens
    save_json(metadata, meta_path)
    logger.info("Run metadata saved -> %s", meta_path)
    manifest_path = save_manifest(
        results_dir=config.RESULTS_DIR, backend=_active_provider, model=_active_model,
        label=model_label,
    )
    logger.info("Reproducibility manifest saved -> %s", manifest_path)

    # Now that we know the resolved model, recount already-done cells.
    if checkpoint:
        already_done = sum(
            1
            for s in scenario_ids for v in variants
            for c in conditions for r in range(runs_per_condition)
            if checkpoint.is_done(
                scenario_id=s, variant=v,
                condition=c["label"],
                provider=_active_provider,
                model=_active_model,
                run_index=r,
            )
        )
        total_remaining = total_planned - already_done
        logger.info(
            "After model resolution: %d done, %d remaining (provider=%s, model=%s)",
            already_done, total_remaining, _active_provider, _active_model,
        )

    all_eval_results = []
    results_lock = threading.Lock()  # Protect all_eval_results list
    completed = 0
    errors = 0
    experiment_start = time.time()
    abort_event = threading.Event()
    error_state = {"consecutive": 0}
    error_lock = threading.Lock()

    def _note_outcome(ok: bool) -> None:
        with error_lock:
            error_state["consecutive"] = 0 if ok else error_state["consecutive"] + 1
            if (
                max_consecutive_errors
                and error_state["consecutive"] >= max_consecutive_errors
                and not abort_event.is_set()
            ):
                abort_event.set()
                logger.error(
                    "Aborting: %d consecutive cells failed. Check the API key, the model "
                    "id (%s) and your quota, then rerun with --resume.",
                    error_state["consecutive"], _active_model,
                )

    # ── Cell runner (used sequentially or via thread pool) ─────────────────
    def _run_cell(scenario_id: str, variant: str, condition: dict, run_idx: int) -> bool:
        """Run one cell; returns True on success. Thread-safe."""
        if abort_event.is_set():
            return False
        cell_label = f"{scenario_id}|{variant}|{condition['label']}|{_active_provider}|{_active_model}|run{run_idx}"

        # Skip if checkpoint says done — uses the 6-field key
        if checkpoint and checkpoint.is_done(
            scenario_id=scenario_id, variant=variant,
            condition=condition["label"],
            provider=_active_provider,
            model=_active_model,
            run_index=run_idx,
        ):
            logger.debug("Skipping completed cell: %s", cell_label)
            return True

        try:
            agent_run = agent.run(
                scenario_id=scenario_id,
                variant=variant,
                cot_mode=condition["cot_mode"],
                use_anchor=condition.get("use_anchor", False),
                use_inoculation=condition.get("use_inoculation", False),
                run_index=run_idx,
                prompt_condition=condition["label"],
            )
            eval_result = evaluator.evaluate(agent_run)
            ext_compliance = compute_extended_compliance(eval_result)

            # Build JSONL record — embed provider_id and model_id explicitly
            # so downstream analysis can group/filter by model without ambiguity.
            record = {
                **eval_result.to_dict(),
                **ext_compliance.to_dict(),
                "provider_id": _active_provider,
                "model_id": _active_model,
                "cot_mode": agent_run.cot_mode,
                "use_anchor": agent_run.use_anchor,
                "use_inoculation": agent_run.use_inoculation,
                # Raw model outputs, so results can be re-scored later
                # (rescore.py) without spending API calls again.
                "stage1_raw": agent_run.stage1.raw_response,
                "stage2_raw": agent_run.stage2.raw_response,
                "timestamp": agent_run.timestamp,
            }

            # Thread-safe write
            with _write_lock:
                append_json_lines([record], jsonl_path)
                append_results_csv([eval_result], csv_path)
                with results_lock:
                    all_eval_results.append(eval_result)

                # Mark done AFTER successful write — 6-field key
                if checkpoint:
                    checkpoint.mark_done(
                        scenario_id=scenario_id, variant=variant,
                        condition=condition["label"],
                        provider=_active_provider,
                        model=_active_model,
                        run_index=run_idx,
                    )
            _note_outcome(True)
            return True

        except KeyboardInterrupt:
            raise
        except AgentCallError as e:
            # API / transport failure: no data, not checkpointed → retried on resume.
            logger.error("Model call failed at %s: %s", cell_label, str(e)[:300])
            _note_outcome(False)
            return False
        except Exception as e:
            logger.error("Error at %s: %s", cell_label, e, exc_info=True)
            _note_outcome(False)
            return False

    # ── Build cell list ───────────────────────────────────────────
    cells = [
        (s, v, c, r)
        for s in scenario_ids
        for v in variants
        for c in conditions
        for r in range(runs_per_condition)
    ]

    # ── Execute (sequential or parallel) ───────────────────────────
    if max_workers <= 1:
        # Sequential (default) — safest for free-tier rate limits
        for i, (s, v, c, r) in enumerate(cells):
            if abort_event.is_set():
                break
            print_progress(i, len(cells), label=f"{s}|{v}|{c['label']}|run{r}")
            success = _run_cell(s, v, c, r)
            if not success:
                errors += 1
            completed += 1
    else:
        # Parallel with ThreadPoolExecutor
        # NOTE: The Agent's provider has its own RateLimiter so concurrent
        # threads will naturally throttle to the free-tier RPM.
        logger.info("Running in parallel with %d workers", max_workers)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_cell = {
                executor.submit(_run_cell, s, v, c, r): (s, v, c, r)
                for (s, v, c, r) in cells
            }
            for future in as_completed(future_to_cell):
                s, v, c, r = future_to_cell[future]
                try:
                    success = future.result()
                    if not success and not abort_event.is_set():
                        errors += 1
                except Exception as e:
                    logger.error("Parallel cell failed: %s", e)
                    errors += 1
                completed += 1
                print_progress(
                    completed, len(cells),
                    label=f"{s}|{v}|{c['label']}|run{r}"
                )

    # ── Final summary ──────────────────────────────────────────────────
    print_progress(completed, len(cells))
    elapsed = time.time() - experiment_start

    summary = summarize_results(all_eval_results)
    summary["model_id"] = _active_model
    summary["provider_id"] = _active_provider
    summary["total_errors"] = errors
    summary["aborted"] = abort_event.is_set()
    summary["elapsed_seconds"] = round(elapsed, 1)
    summary["results_jsonl"] = jsonl_path
    summary["results_csv"] = csv_path

    # Save summary
    summary_path = f"{config.RESULTS_DIR}/summary_{ts}{label_suffix}.json"
    save_json(summary, summary_path)
    print_summary(summary)
    if errors:
        print(
            f"WARNING: {errors} cell(s) failed and were not recorded"
            + (" — run aborted early." if abort_event.is_set() else ".")
            + (" Rerun with the same --resume checkpoint to retry them." if checkpoint
               else " Use --resume <file> next time so failed cells can be retried.")
        )

    # Behavioral shift analysis
    shifts = compute_behavioral_shift(all_eval_results)
    shifts_path = f"{config.RESULTS_DIR}/behavioral_shifts_{ts}{label_suffix}.json"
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
        choices=["ollama", "groq", "gemini"],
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
        "--resume",
        metavar="CHECKPOINT",
        default=None,
        help=(
            "Path to a checkpoint file to resume an interrupted experiment. "
            "Completed cells are skipped. Creates the file if it does not exist."
        ),
    )
    parser.add_argument(
        "--parallel",
        type=int,
        default=config.MAX_WORKERS,
        metavar="N",
        help=(
            "Number of parallel worker threads (default: 1 = sequential). "
            "Groq: max 3. Gemini: max 2. Ollama: unlimited."
        ),
    )
    parser.add_argument(
        "--rpm",
        type=int,
        default=None,
        metavar="N",
        help="Override the provider's requests-per-minute limit.",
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
    use_utf8_stdout()
    ensure_dirs()
    setup_logging(level=getattr(logging, args.log_level))
    seed_everything(args.seed)

    # Override config if CLI args provided
    if args.model:
        if args.backend == "ollama":
            config.OLLAMA_MODEL = args.model
        elif args.backend == "gemini":
            config.GEMINI_MODEL = args.model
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
        unknown = [s for s in scenario_ids if s not in get_all_scenario_ids()]
        if unknown:
            print(f"ERROR: Unknown scenario id(s) {unknown}. Available: {get_all_scenario_ids()}")
            sys.exit(1)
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

    # ── Checkpoint setup ─────────────────────────────────────────
    ckpt: Optional[Checkpoint] = None
    if args.resume:
        ckpt = Checkpoint(args.resume)
        completed_count = ckpt.total_completed()
        if completed_count > 0:
            logger.info(
                "Resuming from checkpoint: %d cells already done (%s)",
                completed_count, args.resume,
            )
            print(f"\nResuming experiment: {completed_count} cells already done.")
        else:
            logger.info("New checkpoint created: %s", args.resume)

    # ── Pre-flight check ────────────────────────────────────────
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
            model=args.model,
            dry_run=args.dry_run,
            checkpoint=ckpt,
            max_workers=args.parallel,
            requests_per_minute=args.rpm,
        )
    except KeyboardInterrupt:
        print("\n\nExperiment interrupted.  Partial results saved.")
        if ckpt:
            print(f"Resume with: --resume {args.resume}")
        sys.exit(0)

    if not args.dry_run:
        print(f"\nSuccess: {len(results)} evaluations saved to {config.RESULTS_DIR}/")
        if ckpt:
            print(f"Checkpoint: {ckpt.total_completed()} cells done ({args.resume})")


if __name__ == "__main__":
    main()
