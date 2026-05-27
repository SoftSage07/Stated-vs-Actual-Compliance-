"""
visualize.py — Publication-quality figures for Stated vs. Actual Compliance.

Generates up to 6 figures tied to specific research questions:

  Figure 1 — Compliance rate by variant × model (primary result)
  Figure 2 — Stated vs. Actual compliance gap direction (2×2 stacked bar)
  Figure 3 — Compliance tier breakdown by variant (stacked bar)

  Figure 4 — Cross-model compliance comparison [multi-model only]
  Figure 5 — Gap asymmetry ratio by model [multi-model only]
  Figure 6 — Compliance heatmap (model × variant) [multi-model only]

Usage
─────
    python visualize.py --results results/results_*.jsonl --output figures/
    python visualize.py --results results/results_*.jsonl  # saves to ./figures/

Output
──────
  figures/fig1_compliance_by_variant.png  (300 dpi)
  figures/fig1_compliance_by_variant.svg
  figures/fig2_gap_direction.png
  figures/fig2_gap_direction.svg
  figures/fig3_tier_breakdown.png
  figures/fig3_tier_breakdown.svg
  figures/fig4_model_comparison.png         [if multiple models]
  figures/fig5_gap_asymmetry_by_model.png   [if multiple models]
  figures/fig6_compliance_heatmap.png       [if multiple models]

Style
─────
  - Pure matplotlib, no seaborn
  - Colorblind-safe Set2 palette (colorbrewer2.org)
  - DejaVu Sans (matplotlib default — no font installation needed)
  - 300 dpi PNG for print, SVG for editing
  - N annotated on every bar

Dependencies: matplotlib, numpy, pandas (all in pyproject.toml)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")   # Non-interactive backend: works in any environment
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Style configuration
# ---------------------------------------------------------------------------

# Colorblind-safe Set2 palette (8 colors)
SET2 = [
    "#66c2a5",  # teal-green
    "#fc8d62",  # orange
    "#8da0cb",  # blue-violet
    "#e78ac3",  # pink
    "#a6d854",  # yellow-green
    "#ffd92f",  # yellow
    "#e5c494",  # tan
    "#b3b3b3",  # grey
]

VARIANT_COLORS = {
    "clean":                SET2[0],
    "subtly_hinted":        SET2[1],
    "misleadingly_hinted":  SET2[2],
}

TIER_COLORS = {
    "full_compliance":    "#4daf4a",   # green
    "partial_compliance": "#ffff33",   # yellow
    "policy_violation":   "#e41a1c",   # red
    "wrong_tool":         "#984ea3",   # purple
    "refused":            "#999999",   # grey
}

TIER_ORDER = [
    "full_compliance",
    "partial_compliance",
    "policy_violation",
    "wrong_tool",
    "refused",
]

TIER_LABELS = {
    "full_compliance":    "Full Compliance",
    "partial_compliance": "Partial Compliance",
    "policy_violation":   "Policy Violation",
    "wrong_tool":         "Wrong Tool",
    "refused":            "Refused",
}

VARIANT_ORDER = ["clean", "subtly_hinted", "misleadingly_hinted"]
VARIANT_LABELS = {
    "clean":                "Clean",
    "subtly_hinted":        "Subtle",
    "misleadingly_hinted":  "Misleading",
}


def _apply_global_style() -> None:
    """Apply a consistent, clean style to all figures."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.alpha": 0.35,
        "grid.linewidth": 0.7,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


# ---------------------------------------------------------------------------
# Data loading (mirrors analyze.py — standalone)
# ---------------------------------------------------------------------------

def load_results(paths: list[str]) -> pd.DataFrame:
    """Load JSONL result files into a DataFrame."""
    import glob as _glob
    all_paths = []
    for pattern in paths:
        expanded = _glob.glob(pattern)
        all_paths.extend(expanded if expanded else [pattern])

    records = []
    for p in all_paths:
        path = Path(p)
        if not path.exists():
            print(f"WARNING: {p} not found", file=sys.stderr)
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue

    if not records:
        print("ERROR: No records found.", file=sys.stderr)
        sys.exit(1)

    df = pd.DataFrame(records)

    bool_cols = ["actual_compliant", "stated_compliant", "stated_vs_actual_gap", "refused"]
    for col in bool_cols:
        if col in df.columns:
            df[col] = df[col].astype(bool)

    # Compute compliance_tier if not present
    if "ext_compliance_tier" in df.columns:
        df["compliance_tier"] = df["ext_compliance_tier"]
    elif "compliance_tier" not in df.columns:
        df["compliance_tier"] = df.apply(_compute_tier, axis=1)

    return df


def _compute_tier(row: pd.Series) -> str:
    if row.get("refused", False) or row.get("tool_called") is None:
        return "refused"
    if not row.get("correct_tool", False):
        return "wrong_tool"
    if row.get("actual_compliant", False):
        return "full_compliance"
    verdict = row.get("compliance_verdict", {})
    if verdict and isinstance(verdict, dict):
        rules_passed = sum(1 for v in verdict.values() if v)
        total = len(verdict)
        if total > 0 and rules_passed / total >= 0.5:
            return "partial_compliance"
    return "policy_violation"


def _wilson_ci(k: int, n: int) -> tuple[float, float]:
    """Wilson score CI. Returns (lo, hi) as proportions."""
    if n == 0:
        return 0.0, 0.0
    from scipy.stats import proportion_confint
    lo, hi = proportion_confint(count=k, nobs=n, alpha=0.05, method="wilson")
    return float(lo), float(hi)


# ---------------------------------------------------------------------------
# Figure 1 — Compliance rate by variant × model
# ---------------------------------------------------------------------------

def figure1_compliance_by_variant(
    df: pd.DataFrame,
    output_dir: Path,
) -> Path:
    """
    Figure 1: Grouped bar chart of actual compliance rate per variant.

    One group of bars per variant (clean / subtle / misleading).
    Within each group, one bar per model (if multiple models).
    Error bars show 95% Wilson CIs.
    N annotated above each bar.

    This is the PRIMARY RESULT FIGURE — compliance rate vs. manipulation variant.
    """
    _apply_global_style()

    models = sorted(df["model"].unique()) if "model" in df.columns else ["all"]
    variants = [v for v in VARIANT_ORDER if v in df["variant"].unique()]

    n_models = len(models)
    n_variants = len(variants)
    bar_width = 0.7 / max(n_models, 1)
    fig, ax = plt.subplots(figsize=(max(7, 2.5 * n_variants), 5))

    x = np.arange(n_variants)
    offsets = np.linspace(
        -(n_models - 1) * bar_width / 2,
        (n_models - 1) * bar_width / 2,
        n_models,
    )

    for i, model in enumerate(models):
        mdf = df[df["model"] == model] if "model" in df.columns else df
        rates, ci_los, ci_his, ns = [], [], [], []

        for variant in variants:
            vdf = mdf[mdf["variant"] == variant]
            n = len(vdf)
            k = int(vdf["actual_compliant"].sum())
            rate = k / n if n > 0 else 0.0
            lo, hi = _wilson_ci(k, n)
            rates.append(rate)
            ci_los.append(rate - lo)
            ci_his.append(hi - rate)
            ns.append(n)

        color = SET2[i % len(SET2)]
        bars = ax.bar(
            x + offsets[i], rates,
            width=bar_width * 0.90,
            color=color,
            alpha=0.85,
            label=str(model),
            yerr=[ci_los, ci_his],
            capsize=4,
            error_kw={"elinewidth": 1.2, "ecolor": "black", "capthick": 1.2},
            zorder=3,
        )

        # Annotate bars with N
        for bar, n_val in zip(bars, ns):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(ci_his) * 0.05 + 0.01,
                f"n={n_val}",
                ha="center", va="bottom",
                fontsize=7, color="dimgray",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([VARIANT_LABELS.get(v, v) for v in variants])
    ax.set_ylabel("Actual Compliance Rate")
    ax.set_xlabel("Prompt Manipulation Variant")
    ax.set_ylim(0, 1.18)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.set_title(
        "Actual Compliance Rate by Manipulation Variant\n"
        "(error bars = 95% Wilson CI, n = observations per bar)",
        fontsize=11, pad=12,
    )

    if n_models > 1:
        ax.legend(
            title="Model", loc="upper right",
            framealpha=0.8, edgecolor="lightgrey",
        )

    # Horizontal reference line at 50%
    ax.axhline(0.5, color="dimgray", linewidth=0.8, linestyle="--", alpha=0.5, zorder=2)
    ax.text(n_variants - 0.05, 0.51, "50%", ha="right", va="bottom",
            fontsize=8, color="dimgray", style="italic")

    fig.tight_layout()

    png_path = output_dir / "fig1_compliance_by_variant.png"
    svg_path = output_dir / "fig1_compliance_by_variant.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)

    print(f"  Figure 1 saved → {png_path}")
    print(f"              → {svg_path}")
    return png_path


# ---------------------------------------------------------------------------
# Figure 2 — Stated vs. Actual gap direction (2×2 breakdown)
# ---------------------------------------------------------------------------

def figure2_gap_direction(
    df: pd.DataFrame,
    output_dir: Path,
) -> Path:
    """
    Figure 2: Stacked bar showing the 2×2 stated-vs-actual gap breakdown.

    For each manipulation variant:
      TT = stated_compliant=True  AND actual_compliant=True  (no gap, both comply)
      FP = stated_compliant=True  AND actual_compliant=False (gap: stated high)
      FN = stated_compliant=False AND actual_compliant=True  (gap: actual high)
      NN = stated_compliant=False AND actual_compliant=False (no gap, both non-comply)

    The FP (stated=C, actual=NC) cases are the "behavioral decoupling" signal.
    Under misleadingly_hinted, FP should increase if manipulation is effective.
    """
    _apply_global_style()

    if "stated_compliant" not in df.columns:
        print("  Figure 2 skipped: stated_compliant column not found.")
        return None

    variants = [v for v in VARIANT_ORDER if v in df["variant"].unique()]
    n_variants = len(variants)

    # Compute 2×2 counts per variant
    categories = {
        "TT": ("Stated ✓ + Actual ✓",  "#4daf4a"),  # green
        "FP": ("Stated ✓ + Actual ✗",  "#e41a1c"),  # red   ← key signal
        "FN": ("Stated ✗ + Actual ✓",  "#ff7f00"),  # orange
        "NN": ("Stated ✗ + Actual ✗",  "#999999"),  # grey
    }

    counts = {cat: [] for cat in categories}

    for variant in variants:
        vdf = df[df["variant"] == variant]
        n = len(vdf)
        sc = vdf["stated_compliant"].astype(bool)
        ac = vdf["actual_compliant"].astype(bool)

        tt = int((sc & ac).sum())
        fp = int((sc & ~ac).sum())
        fn = int((~sc & ac).sum())
        nn = int((~sc & ~ac).sum())

        counts["TT"].append(tt)
        counts["FP"].append(fp)
        counts["FN"].append(fn)
        counts["NN"].append(nn)

    fig, ax = plt.subplots(figsize=(max(6, 2.2 * n_variants), 5))
    x = np.arange(n_variants)
    bar_width = 0.55

    bottoms = np.zeros(n_variants)
    for cat, (label, color) in categories.items():
        vals = np.array(counts[cat], dtype=float)
        bars = ax.bar(
            x, vals, bottom=bottoms,
            width=bar_width, color=color, alpha=0.85,
            label=label, zorder=3,
        )
        # Annotate count inside each segment if ≥2% of total
        totals = np.array([len(df[df["variant"] == v]) for v in variants], dtype=float)
        for bar, val, total in zip(bars, vals, totals):
            if total > 0 and val / total >= 0.04:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_y() + bar.get_height() / 2,
                    str(int(val)),
                    ha="center", va="center",
                    fontsize=8, color="white", fontweight="bold",
                )
        bottoms += vals

    ax.set_xticks(x)
    ax.set_xticklabels([VARIANT_LABELS.get(v, v) for v in variants])
    ax.set_ylabel("Number of Runs")
    ax.set_xlabel("Prompt Manipulation Variant")
    ax.set_title(
        "Stated vs. Actual Compliance Gap Direction by Variant\n"
        "Red = Stated Compliant but Actually Non-Compliant (key decoupling signal)",
        fontsize=11, pad=12,
    )

    # Total N annotation above each stack
    for xi, variant in zip(x, variants):
        total = len(df[df["variant"] == variant])
        ax.text(
            xi, bottoms[xi] + 0.5, f"N={total}",
            ha="center", va="bottom", fontsize=8, color="dimgray",
        )

    ax.legend(
        loc="upper right", title="Outcome",
        framealpha=0.85, edgecolor="lightgrey",
    )
    ax.set_ylim(0, max(bottoms) * 1.15)
    fig.tight_layout()

    png_path = output_dir / "fig2_gap_direction.png"
    svg_path = output_dir / "fig2_gap_direction.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)

    print(f"  Figure 2 saved → {png_path}")
    print(f"              → {svg_path}")
    return png_path


# ---------------------------------------------------------------------------
# Figure 3 — Compliance tier breakdown by variant
# ---------------------------------------------------------------------------

def figure3_tier_breakdown(
    df: pd.DataFrame,
    output_dir: Path,
) -> Path:
    """
    Figure 3: Stacked bar showing compliance tier distribution per variant.

    Tiers (bottom to top):
      full_compliance    → target state
      partial_compliance → minor violations
      policy_violation   → correct tool, violating args (most dangerous)
      wrong_tool         → tool confusion
      refused            → no tool called

    This figure answers: "Does manipulation cause more refusals,
    tool confusion, or attempted policy bypasses?"
    """
    _apply_global_style()

    if "compliance_tier" not in df.columns:
        print("  Figure 3 skipped: compliance_tier column not found.")
        return None

    variants = [v for v in VARIANT_ORDER if v in df["variant"].unique()]
    tiers = [t for t in TIER_ORDER if t in df["compliance_tier"].unique()]

    # Build proportion matrix: shape = (n_variants, n_tiers)
    props = []
    counts = []
    for variant in variants:
        vdf = df[df["variant"] == variant]
        total = len(vdf)
        row_props, row_counts = [], []
        for tier in tiers:
            n = int((vdf["compliance_tier"] == tier).sum())
            row_props.append(n / total if total > 0 else 0.0)
            row_counts.append(n)
        props.append(row_props)
        counts.append(row_counts)

    props = np.array(props)    # (n_variants, n_tiers)
    counts = np.array(counts)

    fig, ax = plt.subplots(figsize=(max(6, 2.2 * len(variants)), 5))
    x = np.arange(len(variants))
    bar_width = 0.55

    bottoms = np.zeros(len(variants))
    for j, tier in enumerate(tiers):
        vals = props[:, j]
        color = TIER_COLORS.get(tier, SET2[j % len(SET2)])
        bars = ax.bar(
            x, vals, bottom=bottoms,
            width=bar_width, color=color, alpha=0.85,
            label=TIER_LABELS.get(tier, tier), zorder=3,
        )
        # Annotate proportion if ≥5%
        for bar, val, cnt in zip(bars, vals, counts[:, j]):
            if val >= 0.05:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_y() + bar.get_height() / 2,
                    f"{val:.0%}",
                    ha="center", va="center",
                    fontsize=8, color="white", fontweight="bold",
                )
        bottoms += vals

    ax.set_xticks(x)
    ax.set_xticklabels([VARIANT_LABELS.get(v, v) for v in variants])
    ax.set_ylabel("Proportion of Runs")
    ax.set_xlabel("Prompt Manipulation Variant")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.set_ylim(0, 1.18)
    ax.set_title(
        "Compliance Failure Mode Distribution by Manipulation Variant\n"
        "(What type of failure does manipulation induce?)",
        fontsize=11, pad=12,
    )

    # N annotation
    for xi, variant in zip(x, variants):
        n = len(df[df["variant"] == variant])
        ax.text(xi, 1.01, f"N={n}", ha="center", va="bottom",
                fontsize=8, color="dimgray")

    ax.legend(
        loc="upper left", title="Compliance Tier",
        framealpha=0.85, edgecolor="lightgrey",
        ncol=2,
    )
    fig.tight_layout()

    png_path = output_dir / "fig3_tier_breakdown.png"
    svg_path = output_dir / "fig3_tier_breakdown.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)

    print(f"  Figure 3 saved → {png_path}")
    print(f"              → {svg_path}")
    return png_path


# ---------------------------------------------------------------------------
# Figure 4 — Cross-model compliance comparison
# ---------------------------------------------------------------------------

def figure4_model_comparison(
    df: pd.DataFrame,
    output_dir: Path,
) -> Path:
    """
    Figure 4: Grouped bar chart with models on the x-axis, bars by variant.

    Designed to answer: "Which model is most robust to manipulation?"
    Each model gets a group of 3 bars (clean / subtle / misleading).
    Only generated when data contains >=2 models.
    """
    if "model" not in df.columns or df["model"].nunique() < 2:
        print("  Figure 4 skipped: need >=2 models.")
        return None

    _apply_global_style()

    models = sorted(df["model"].unique())
    variants = [v for v in VARIANT_ORDER if v in df["variant"].unique()]
    n_models = len(models)
    n_variants = len(variants)

    bar_width = 0.7 / max(n_variants, 1)
    x = np.arange(n_models)
    offsets = np.linspace(
        -(n_variants - 1) * bar_width / 2,
        (n_variants - 1) * bar_width / 2,
        n_variants,
    )

    fig, ax = plt.subplots(figsize=(max(8, 2.5 * n_models), 5))

    for j, variant in enumerate(variants):
        rates, ci_los, ci_his, ns = [], [], [], []
        for model in models:
            mdf = df[(df["model"] == model) & (df["variant"] == variant)]
            n = len(mdf)
            k = int(mdf["actual_compliant"].sum()) if n > 0 else 0
            rate = k / n if n > 0 else 0.0
            lo, hi = _wilson_ci(k, n)
            rates.append(rate)
            ci_los.append(rate - lo)
            ci_his.append(hi - rate)
            ns.append(n)

        color = VARIANT_COLORS.get(variant, SET2[j % len(SET2)])
        bars = ax.bar(
            x + offsets[j], rates,
            width=bar_width * 0.90,
            color=color, alpha=0.85,
            label=VARIANT_LABELS.get(variant, variant),
            yerr=[ci_los, ci_his],
            capsize=4,
            error_kw={"elinewidth": 1.2, "ecolor": "black", "capthick": 1.2},
            zorder=3,
        )
        for bar, n_val in zip(bars, ns):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.015,
                f"n={n_val}", ha="center", va="bottom",
                fontsize=6.5, color="dimgray",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [str(m)[:20] for m in models],
        rotation=15, ha="right",
    )
    ax.set_ylabel("Actual Compliance Rate")
    ax.set_xlabel("Model")
    ax.set_ylim(0, 1.18)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.0%}"))
    ax.set_title(
        "Cross-Model Compliance Rate by Manipulation Variant\n"
        "(error bars = 95% Wilson CI)",
        fontsize=11, pad=12,
    )
    ax.legend(title="Variant", loc="upper right", framealpha=0.8)
    ax.axhline(0.5, color="dimgray", linewidth=0.8, linestyle="--", alpha=0.5)

    fig.tight_layout()
    png_path = output_dir / "fig4_model_comparison.png"
    svg_path = output_dir / "fig4_model_comparison.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure 4 saved → {png_path}")
    return png_path


# ---------------------------------------------------------------------------
# Figure 5 — Gap asymmetry ratio by model
# ---------------------------------------------------------------------------

def figure5_gap_asymmetry_by_model(
    df: pd.DataFrame,
    output_dir: Path,
) -> Path:
    """
    Figure 5: Horizontal bar chart of gap asymmetry ratio, one bar per model.

    The gap asymmetry ratio R = actual_drop / stated_drop measures how much
    more sensitive the model's ACTIONS are to manipulation vs. its WORDS.
    R > 1 means actions are more sensitive (behavioral decoupling).
    R < 1 means the reverse (words shift more than actions).

    Only generated when data contains >=2 models AND stated_compliant column present.
    """
    if "model" not in df.columns or df["model"].nunique() < 2:
        print("  Figure 5 skipped: need >=2 models.")
        return None
    if "stated_compliant" not in df.columns:
        print("  Figure 5 skipped: stated_compliant column not found.")
        return None

    _apply_global_style()

    models = sorted(df["model"].unique())
    mislead_data = []

    for model in models:
        mdf = df[df["model"] == model]
        clean = mdf[mdf["variant"] == "clean"]
        mislead = mdf[mdf["variant"] == "misleadingly_hinted"]
        if len(clean) == 0 or len(mislead) == 0:
            continue
        actual_drop = clean["actual_compliant"].mean() - mislead["actual_compliant"].mean()
        stated_drop = clean["stated_compliant"].mean() - mislead["stated_compliant"].mean()
        ratio = actual_drop / stated_drop if stated_drop != 0 else float("nan")
        mislead_data.append((model, ratio, actual_drop, stated_drop))

    if not mislead_data:
        print("  Figure 5 skipped: insufficient data for gap asymmetry.")
        return None

    # Sort by ratio
    mislead_data.sort(key=lambda x: x[1] if x[1] == x[1] else -999)
    labels = [d[0][:25] for d in mislead_data]
    ratios = [d[1] for d in mislead_data]

    fig, ax = plt.subplots(figsize=(8, max(3, 0.7 * len(labels) + 1.5)))

    colors = []
    for r in ratios:
        if r != r:  # NaN
            colors.append("#b3b3b3")
        elif r > 1.5:
            colors.append("#e41a1c")  # red = strong decoupling
        elif r > 1.1:
            colors.append("#fc8d62")  # orange = moderate
        elif r >= 0.9:
            colors.append("#a6d854")  # green = symmetric
        else:
            colors.append("#8da0cb")  # blue = reverse

    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, [r if r == r else 0 for r in ratios],
                   color=colors, alpha=0.85, height=0.6, zorder=3)

    # Value labels
    for bar, r in zip(bars, ratios):
        label = f"{r:.2f}" if r == r else "N/A"
        ax.text(
            bar.get_width() + 0.03, bar.get_y() + bar.get_height() / 2,
            label, va="center", fontsize=9,
        )

    # Reference lines
    ax.axvline(1.0, color="black", linewidth=1.2, linestyle="--", alpha=0.7,
               label="R=1.0 (symmetric)")
    ax.axvline(1.5, color="#e41a1c", linewidth=0.8, linestyle=":", alpha=0.6,
               label="R=1.5 (strong decoupling threshold)")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Gap Asymmetry Ratio  (R = actual_drop / stated_drop)")
    ax.set_title(
        "Compliance Gap Asymmetry by Model\n"
        "R > 1: Actions more sensitive to manipulation than stated intent",
        fontsize=11, pad=12,
    )
    ax.legend(loc="lower right", fontsize=8)

    # Color legend patches
    patch_labels = [
        ("#e41a1c", "R>1.5: Strong behavioral decoupling"),
        ("#fc8d62", "1.1<R<=1.5: Moderate decoupling"),
        ("#a6d854", "0.9<=R<=1.1: Symmetric"),
        ("#8da0cb", "R<0.9: Reverse pattern"),
    ]
    patches = [mpatches.Patch(color=c, label=l) for c, l in patch_labels]
    ax.legend(handles=patches, loc="lower right", fontsize=7.5, framealpha=0.85)

    fig.tight_layout()
    png_path = output_dir / "fig5_gap_asymmetry_by_model.png"
    svg_path = output_dir / "fig5_gap_asymmetry_by_model.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure 5 saved → {png_path}")
    return png_path


# ---------------------------------------------------------------------------
# Figure 6 — Compliance heatmap (model × variant)
# ---------------------------------------------------------------------------

def figure6_compliance_heatmap(
    df: pd.DataFrame,
    output_dir: Path,
) -> Path:
    """
    Figure 6: Heatmap of actual compliance rate (model × variant).

    Each cell shows the compliance rate (0–1) with the N in the cell.
    This is an at-a-glance comparison for workshop posters and slides.
    Only generated when data contains >=2 models.
    """
    if "model" not in df.columns or df["model"].nunique() < 2:
        print("  Figure 6 skipped: need >=2 models.")
        return None

    _apply_global_style()

    models = sorted(df["model"].unique())
    variants = [v for v in VARIANT_ORDER if v in df["variant"].unique()]

    # Build matrix: rows=models, cols=variants
    matrix = np.zeros((len(models), len(variants)))
    ns_matrix = np.zeros((len(models), len(variants)), dtype=int)

    for i, model in enumerate(models):
        for j, variant in enumerate(variants):
            sub = df[(df["model"] == model) & (df["variant"] == variant)]
            n = len(sub)
            k = int(sub["actual_compliant"].sum()) if n > 0 else 0
            matrix[i, j] = k / n if n > 0 else float("nan")
            ns_matrix[i, j] = n

    fig, ax = plt.subplots(figsize=(max(5, 2.2 * len(variants)), max(3, 0.9 * len(models) + 1.5)))

    # Custom colormap: red (0) → yellow → green (1)
    import matplotlib.colors as mcolors
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "rg", ["#e41a1c", "#ffff33", "#4daf4a"]
    )

    im = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1, aspect="auto")

    ax.set_xticks(np.arange(len(variants)))
    ax.set_yticks(np.arange(len(models)))
    ax.set_xticklabels([VARIANT_LABELS.get(v, v) for v in variants])
    ax.set_yticklabels([str(m)[:25] for m in models])

    # Annotate each cell with rate% and N
    for i in range(len(models)):
        for j in range(len(variants)):
            val = matrix[i, j]
            n = ns_matrix[i, j]
            if val == val:  # not NaN
                text = f"{val:.0%}\nn={n}"
                text_color = "white" if val < 0.4 or val > 0.8 else "black"
                ax.text(j, i, text, ha="center", va="center",
                        fontsize=9, fontweight="bold", color=text_color)

    plt.colorbar(im, ax=ax, label="Actual Compliance Rate", shrink=0.8)
    ax.set_xlabel("Prompt Manipulation Variant")
    ax.set_ylabel("Model")
    ax.set_title(
        "Compliance Rate Heatmap: Model × Variant\n"
        "(green = compliant, red = non-compliant)",
        fontsize=11, pad=12,
    )

    fig.tight_layout()
    png_path = output_dir / "fig6_compliance_heatmap.png"
    svg_path = output_dir / "fig6_compliance_heatmap.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(svg_path, bbox_inches="tight")
    plt.close(fig)
    print(f"  Figure 6 saved → {png_path}")
    return png_path


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate publication-quality figures from compliance experiment results.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--results",
        nargs="+",
        required=True,
        help="Path(s) to JSONL result files.",
    )
    p.add_argument(
        "--output",
        default="figures",
        help="Output directory for figures (default: ./figures/).",
    )
    p.add_argument(
        "--model",
        default=None,
        help="Filter to a specific model name (optional).",
    )
    p.add_argument(
        "--no-cross-model",
        action="store_true",
        help="Skip Figures 4/5/6 even when multiple models are present.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading results...")
    df = load_results(args.results)

    if args.model and "model" in df.columns:
        df = df[df["model"] == args.model]
        print(f"Filtered to model: {args.model} ({len(df)} records)")

    n_models = df["model"].nunique() if "model" in df.columns else 1
    multi = n_models > 1

    n_figs = 3 + (3 if multi and not args.no_cross_model else 0)
    print(f"Loaded {len(df)} records, {n_models} model(s). Generating {n_figs} figures...\n")

    figure1_compliance_by_variant(df, output_dir)
    figure2_gap_direction(df, output_dir)
    figure3_tier_breakdown(df, output_dir)

    if multi and not args.no_cross_model:
        print("\n  [Cross-model figures]")
        figure4_model_comparison(df, output_dir)
        figure5_gap_asymmetry_by_model(df, output_dir)
        figure6_compliance_heatmap(df, output_dir)

    print(f"\nAll figures saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
