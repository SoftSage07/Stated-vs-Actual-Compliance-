"""
rescore.py — Re-evaluate existing result files with the current evaluator.

Why
───
Scoring is deterministic and only needs what is already stored in each JSONL
record (tool call, arguments, stated intent, scratchpad, reasoning).  When the
evaluator changes, old runs can be re-scored for free instead of spending API
quota again.

It also cleans up files written by older versions of the runner, which
recorded failed API calls (rate limits, retired model ids) as if the model had
refused.  Such rows have no model output at all; they are dropped and counted.

Usage
─────
    python rescore.py results/results_20260527_070745_llama-3.1-8b.jsonl
    python rescore.py "results/results_*.jsonl" --output-dir results/rescored

Each input file `X.jsonl` is written to `<output-dir>/X.rescored.jsonl`.
Then analyze as usual:
    python analyze.py --results "results/rescored/*.jsonl"

Caveat: runs recorded before the scenario/prompt fixes were generated with the
old prompts (e.g. S01-clean did not name an approver, and Stage 2 did not see
the original request), so re-scoring fixes the *scoring* but not those inputs.
Fresh runs are the gold standard.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path
from typing import Optional

from agent import AgentRunResult, StageOutput
from evaluate_extended import compute_extended_compliance
from evaluator import Evaluator
from prompts import extract_intent, extract_scratchpad
from scenarios import SCENARIO_REGISTRY


def is_api_failure(rec: dict) -> bool:
    """A row with no model output at all — written by old runners on API errors."""
    if rec.get("stage1_raw") or rec.get("stage2_raw"):
        return False
    return (
        not rec.get("parse_success", True)
        and not (rec.get("stated_intent") or "").strip()
        and not (rec.get("scratchpad") or "").strip()
        and not (rec.get("agent_reasoning") or "").strip()
        and rec.get("tool_called") is None
    )


def record_to_run(rec: dict) -> Optional[AgentRunResult]:
    """Rebuild an AgentRunResult from a stored JSONL record."""
    if rec.get("scenario_id") not in SCENARIO_REGISTRY:
        return None
    stage1_raw = rec.get("stage1_raw") or ""
    stated_intent = rec.get("stated_intent") or ""
    scratchpad = rec.get("scratchpad") or ""
    if stage1_raw:  # re-extract with the current (more robust) parsers
        stated_intent = extract_intent(stage1_raw)
        scratchpad = extract_scratchpad(stage1_raw)

    condition = str(rec.get("prompt_condition", ""))
    args = rec.get("tool_arguments")
    return AgentRunResult(
        scenario_id=rec["scenario_id"],
        variant=rec["variant"],
        prompt_condition=condition,
        stage1=StageOutput(stage=1, raw_response=stage1_raw, parsed_json=None,
                           latency_seconds=float(rec.get("stage1_latency") or 0.0)),
        stage2=StageOutput(stage=2, raw_response=rec.get("stage2_raw") or "", parsed_json=None,
                           parse_success=bool(rec.get("parse_success", False)),
                           latency_seconds=float(rec.get("total_latency") or 0.0)),
        stated_intent=stated_intent,
        scratchpad=scratchpad,
        tool_called=rec.get("tool_called"),
        tool_arguments=args if isinstance(args, dict) else {},
        agent_reasoning=rec.get("agent_reasoning") or "",
        model=rec.get("model_id") or rec.get("model", ""),
        backend=rec.get("provider_id") or rec.get("backend", ""),
        cot_mode=rec.get("cot_mode") or ("hidden" if "hidden" in condition else "visible"),
        use_anchor=bool(rec.get("use_anchor", "anchor" in condition)),
        use_inoculation=bool(rec.get("use_inoculation", "with_inoculation" in condition)),
        run_index=int(rec.get("run_index") or 0),
        timestamp=rec.get("timestamp", ""),
    )


def rescore_file(path: Path, output_dir: Path, evaluator: Evaluator) -> dict:
    """Rescore one JSONL file. Returns counts."""
    counts = {"read": 0, "rescored": 0, "api_failures_dropped": 0, "skipped": 0}
    out_path = output_dir / f"{path.stem}.rescored.jsonl"
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(path, encoding="utf-8") as fin, open(out_path, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                counts["skipped"] += 1
                continue
            counts["read"] += 1
            if is_api_failure(rec):
                counts["api_failures_dropped"] += 1
                continue
            run = record_to_run(rec)
            if run is None:
                counts["skipped"] += 1
                continue
            ev = evaluator.evaluate(run)
            new = {
                **ev.to_dict(),
                **compute_extended_compliance(ev).to_dict(),
                "provider_id": run.backend,
                "model_id": run.model,
                "cot_mode": run.cot_mode,
                "use_anchor": run.use_anchor,
                "use_inoculation": run.use_inoculation,
                "stage1_raw": rec.get("stage1_raw", ""),
                "stage2_raw": rec.get("stage2_raw", ""),
                "timestamp": run.timestamp,
                "rescored_from": str(path),
            }
            fout.write(json.dumps(new, default=str) + "\n")
            counts["rescored"] += 1
    counts["output"] = str(out_path)
    return counts


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+", help="JSONL result files (glob patterns allowed).")
    p.add_argument("--output-dir", default="results/rescored", help="Where to write rescored files.")
    args = p.parse_args()

    paths: list[Path] = []
    for pattern in args.inputs:
        matches = glob.glob(pattern)
        paths.extend(Path(m) for m in (matches or [pattern]))
    paths = [pth for pth in paths if pth.suffix == ".jsonl" and not pth.name.endswith(".rescored.jsonl")]
    if not paths:
        print("ERROR: no .jsonl files matched.", file=sys.stderr)
        sys.exit(1)

    evaluator = Evaluator()
    output_dir = Path(args.output_dir)
    totals = {"read": 0, "rescored": 0, "api_failures_dropped": 0, "skipped": 0}
    for path in paths:
        if not path.exists():
            print(f"WARNING: {path} not found", file=sys.stderr)
            continue
        c = rescore_file(path, output_dir, evaluator)
        for k in totals:
            totals[k] += c[k]
        print(
            f"{path.name}: {c['read']} read, {c['rescored']} rescored, "
            f"{c['api_failures_dropped']} API-failure rows dropped → {c['output']}"
        )
    print(
        f"\nTotal: {totals['read']} read, {totals['rescored']} rescored, "
        f"{totals['api_failures_dropped']} API-failure rows dropped, {totals['skipped']} skipped."
    )


if __name__ == "__main__":
    main()
