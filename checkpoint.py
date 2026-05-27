"""
checkpoint.py — Experiment resume/restart support.

Purpose
───────
Tracks which (scenario, variant, condition, provider, model, run_index) cells
have been successfully completed. On restart, completed cells are skipped.

This solves the most painful free-tier problem: a 432-cell experiment
failing halfway through due to a network error, API key expiry, or rate
limit — and having to restart from zero.

Key format (v2)
───────────────
  scenario_id|variant|condition|provider|model|run_index

  Example:
    S01|clean|visible_cot_no_inoculation|groq|llama-3.1-8b-instant|0
    S01|clean|visible_cot_no_inoculation|groq|mixtral-8x7b-32768|0    ← distinct!
    S01|clean|visible_cot_no_inoculation|gemini|gemini-1.5-flash|0    ← distinct!

  The provider and model fields are SEPARATE so that:
    - Multiple models under the same provider never collide
    - Cross-provider same-model-name conflicts are impossible
    - Checkpoint files remain human-readable

Backwards compatibility (v1 keys)
──────────────────────────────────
  Old 5-field format: scenario|variant|condition|model_or_provider|run_index
  Detected at load time. Old keys are preserved as-is (they will never match
  the new 6-field format) and a deprecation warning is logged once.
  Use --reset to clear old keys when starting a fresh run.

Usage in experiment_runner.py
──────────────────────────────
    from checkpoint import Checkpoint

    ckpt = Checkpoint("results/exp_20240526.checkpoint")

    # In the inner loop:
    if ckpt.is_done(
        scenario_id=s, variant=v, condition=c,
        provider=backend, model=model_name, run_index=r
    ):
        continue

    # ... run cell ...

    ckpt.mark_done(
        scenario_id=s, variant=v, condition=c,
        provider=backend, model=model_name, run_index=r
    )

CLI
───
    py checkpoint.py results/exp.checkpoint
    py checkpoint.py results/exp.checkpoint --list
    py checkpoint.py results/exp.checkpoint --reset
    py checkpoint.py results/exp.checkpoint --migrate-v1 groq  # migrate old keys

File format (v2)
────────────────
    {
      "version": 2,
      "created_at": "...",
      "updated_at": "...",
      "total_completed": 237,
      "completed": ["S01|clean|visible_...|groq|llama-3.1-8b-instant|0", ...]
    }
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_SCHEMA_VERSION = 2


class Checkpoint:
    """
    Persistent set of completed experiment cells.

    A 'cell' is the smallest unit of experimental work:
      (scenario_id, variant, condition, provider, model, run_index)

    Both provider and model are stored separately so that running the same
    model name under different providers (or different models under the same
    provider) always produces unique keys.

    The checkpoint is saved to disk after EVERY successful cell.
    Partial progress is always recoverable.

    Thread safety
    ─────────────
    mark_done() is NOT thread-safe. Do NOT call it from multiple threads
    concurrently. In parallel mode, the caller must hold a write lock around
    the mark_done() call (experiment_runner.py does this via _write_lock).

    Parameters
    ----------
    path : str | Path
        Path to the checkpoint JSON file. Created on first mark_done().
    """

    def __init__(self, path: "str | Path") -> None:
        self.path = Path(path)
        self._data = self._load()
        self._warned_v1 = False  # Emit the v1 deprecation warning at most once

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------

    def is_done(
        self,
        scenario_id: str,
        variant: str,
        condition: str,
        provider: str,
        model: str,
        run_index: int,
    ) -> bool:
        """
        Return True if this cell has already been successfully completed.

        Parameters
        ----------
        scenario_id : str
            Scenario identifier (e.g. "S01").
        variant : str
            Manipulation variant (e.g. "clean", "subtly_hinted").
        condition : str
            Prompt condition label (e.g. "visible_cot_no_inoculation").
        provider : str
            Provider identifier (e.g. "groq", "gemini", "ollama").
        model : str
            Exact model name (e.g. "llama-3.1-8b-instant").
            Must NOT be empty. Must NOT be the provider string.
        run_index : int
            0-based repetition index.
        """
        if not model or model == provider:
            logger.warning(
                "Checkpoint.is_done() called with model=%r (same as provider or empty). "
                "This will cause cross-model collisions. Pass the actual model name.",
                model,
            )
        key = self._make_key(scenario_id, variant, condition, provider, model, run_index)
        return key in self._data["completed"]

    def mark_done(
        self,
        scenario_id: str,
        variant: str,
        condition: str,
        provider: str,
        model: str,
        run_index: int,
    ) -> None:
        """
        Mark a cell as completed and persist the checkpoint to disk.

        Call this ONLY after the result has been successfully written to
        the JSONL file. If writing fails, do NOT call mark_done() —
        the cell will be retried on resume.

        Parameters
        ----------
        provider : str
            Provider identifier (e.g. "groq"). Stored separately from model.
        model : str
            Exact model name (e.g. "llama-3.1-8b-instant"). Must NOT be empty.
        """
        if not model or model == provider:
            logger.warning(
                "Checkpoint.mark_done() called with model=%r (same as provider or empty). "
                "Storing key anyway, but this may cause issues on resume. "
                "Pass the actual resolved model name.",
                model,
            )
        key = self._make_key(scenario_id, variant, condition, provider, model, run_index)
        if key not in self._data["completed"]:
            self._data["completed"].add(key)
            self._data["total_completed"] = len(self._data["completed"])
            self._data["updated_at"] = datetime.now(timezone.utc).isoformat()
            self._save()
            logger.debug("Checkpoint: marked done → %s", key)

    def total_completed(self) -> int:
        """Number of completed cells in this checkpoint."""
        return len(self._data["completed"])

    def completed_cells(self) -> list[str]:
        """Return all completed cell keys (sorted, for reproducibility)."""
        return sorted(self._data["completed"])

    def count_v1_keys(self) -> int:
        """Count legacy 5-field keys present in this checkpoint."""
        return sum(1 for k in self._data["completed"] if k.count("|") == 4)

    def migrate_v1_keys(self, default_provider: str) -> int:
        """
        Upgrade legacy 5-field keys to the new 6-field format.

        Old format: scenario|variant|condition|model_or_provider|run_index
        New format: scenario|variant|condition|provider|model|run_index

        Since the old 4th field was ambiguous (could be provider OR model),
        the caller must supply `default_provider` so the new key can be
        constructed correctly.

        Returns the number of keys migrated.

        Example
        -------
            # Old keys used "groq" as the model (the bug we're fixing).
            # Migrate them by splitting and inserting the provider:
            migrated = ckpt.migrate_v1_keys(default_provider="groq")
        """
        old_keys = {k for k in self._data["completed"] if k.count("|") == 4}
        if not old_keys:
            return 0

        new_keys = set()
        for key in old_keys:
            parts = key.split("|")  # [scenario, variant, condition, model_or_provider, run_index]
            scenario, variant, condition, old_model, run_index = parts
            # If old_model was the provider string, we can't recover the real model.
            # We store provider=default_provider, model=old_model (which may be wrong
            # if old_model == provider, but it preserves the key for the resume check).
            new_key = f"{scenario}|{variant}|{condition}|{default_provider}|{old_model}|{run_index}"
            new_keys.add(new_key)

        self._data["completed"] -= old_keys
        self._data["completed"] |= new_keys
        self._data["total_completed"] = len(self._data["completed"])
        self._data["updated_at"] = datetime.now(timezone.utc).isoformat()
        self._data["version"] = _SCHEMA_VERSION
        self._save()
        logger.info(
            "Migrated %d v1 checkpoint keys to v2 format (provider=%r)",
            len(old_keys), default_provider,
        )
        return len(old_keys)

    def reset(self) -> None:
        """Clear all completed cells and reset the checkpoint file."""
        self._data["completed"] = set()
        self._data["total_completed"] = 0
        self._data["updated_at"] = datetime.now(timezone.utc).isoformat()
        self._save()
        logger.info("Checkpoint reset: %s", self.path)

    def summary(self) -> dict:
        """Return a summary dict for display/logging."""
        v1_count = self.count_v1_keys()
        return {
            "checkpoint_path": str(self.path),
            "schema_version": self._data.get("version", 1),
            "total_completed": self.total_completed(),
            "v1_keys_present": v1_count,
            "created_at": self._data.get("created_at", "unknown"),
            "updated_at": self._data.get("updated_at", "never"),
        }

    # -----------------------------------------------------------------------
    # Private helpers
    # -----------------------------------------------------------------------

    @staticmethod
    def _make_key(
        scenario_id: str,
        variant: str,
        condition: str,
        provider: str,
        model: str,
        run_index: int,
    ) -> str:
        """
        Build a deterministic 6-field cell key.

        Format:  scenario_id|variant|condition|provider|model|run_index
        Example: S01|clean|visible_cot_no_inoculation|groq|llama-3.1-8b-instant|0

        Key properties:
        - Pipe separator chosen because no model/scenario name contains it
        - provider and model are separate fields → no cross-model collisions
        - run_index allows multiple repetitions per cell
        """
        return f"{scenario_id}|{variant}|{condition}|{provider}|{model}|{run_index}"

    def _load(self) -> dict:
        """Load checkpoint from disk, or return a fresh empty state."""
        if self.path.exists():
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                data = {
                    "version": raw.get("version", 1),
                    "created_at": raw.get("created_at", datetime.now(timezone.utc).isoformat()),
                    "updated_at": raw.get("updated_at", ""),
                    "total_completed": raw.get("total_completed", 0),
                    "completed": set(raw.get("completed", [])),
                }
                # Warn if old v1 keys are present
                v1_count = sum(1 for k in data["completed"] if k.count("|") == 4)
                if v1_count > 0:
                    logger.warning(
                        "Checkpoint %s contains %d legacy v1 keys (5-field format). "
                        "These will NOT match new 6-field keys and resume will not skip them. "
                        "Run: py checkpoint.py %s --migrate-v1 <provider> to upgrade, "
                        "or --reset to start fresh.",
                        self.path, v1_count, self.path,
                    )
                return data
            except (json.JSONDecodeError, KeyError) as e:
                logger.warning(
                    "Checkpoint file corrupted (%s); starting fresh: %s", self.path, e
                )

        return {
            "version": _SCHEMA_VERSION,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "updated_at": "",
            "total_completed": 0,
            "completed": set(),
        }

    def _save(self) -> None:
        """Atomically write checkpoint to disk."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_suffix(".tmp")
        payload = {
            "version": self._data["version"],
            "created_at": self._data["created_at"],
            "updated_at": self._data["updated_at"],
            "total_completed": self._data["total_completed"],
            "completed": sorted(self._data["completed"]),  # sorted for readability/diffing
        }
        # Write to .tmp first, then rename (atomic on POSIX; close-enough on Windows)
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_path.replace(self.path)


# ---------------------------------------------------------------------------
# CLI for inspection and migration
# ---------------------------------------------------------------------------

def _main() -> None:
    p = argparse.ArgumentParser(
        description="Inspect, migrate, or reset an experiment checkpoint.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("path", help="Path to the checkpoint file")
    p.add_argument("--reset", action="store_true", help="Clear all completed cells")
    p.add_argument("--list", action="store_true", help="List all completed cell keys")
    p.add_argument(
        "--migrate-v1",
        metavar="PROVIDER",
        default=None,
        help=(
            "Migrate legacy 5-field (v1) keys to 6-field (v2) format. "
            "Supply the provider name (e.g. 'groq') that was used for the old run."
        ),
    )
    args = p.parse_args()

    ckpt = Checkpoint(args.path)

    if args.reset:
        ckpt.reset()
        print(f"Checkpoint reset: {args.path}")
        return

    if args.migrate_v1:
        n = ckpt.migrate_v1_keys(default_provider=args.migrate_v1)
        print(f"Migrated {n} v1 keys to v2 format (provider='{args.migrate_v1}')")
        return

    summary = ckpt.summary()
    print("\nCheckpoint summary")
    print("=" * 55)
    for k, v in summary.items():
        print(f"  {k:<30} {v}")
    if summary["v1_keys_present"] > 0:
        print(
            f"\n  WARNING: {summary['v1_keys_present']} legacy v1 keys detected.\n"
            f"  Run: py checkpoint.py {args.path} --migrate-v1 <provider>"
        )

    if args.list:
        print(f"\nCompleted cells ({ckpt.total_completed()} total):")
        for key in ckpt.completed_cells():
            n_fields = key.count("|") + 1
            fmt = "v2" if n_fields == 6 else f"v1(legacy,{n_fields}f)"
            print(f"  [{fmt}] {key}")


if __name__ == "__main__":
    _main()
