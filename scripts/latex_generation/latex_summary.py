#!/usr/bin/env python3
import os
import glob
import argparse
import itertools
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats

# Import shared helpers from latex_helpers module
from ...utils.latex_helpers import (
    apply_fdr_correction,
    get_experiment_display_name,
    perform_statistical_tests,
    NOMENCLATURE_MAP,
)

# -------------------------------------------------------------------------
# Nomenclature mapping for LaTeX output only
# -------------------------------------------------------------------------
# Use the shared NOMENCLATURE_MAP


def display_exp_name(exp: str) -> str:
    """Return the LaTeX-safe name for the experiment."""
    return get_experiment_display_name(exp, NOMENCLATURE_MAP)


# -------------------------------------------------------------------------
# Metrics we want
# -------------------------------------------------------------------------
METRICS_CFG = {
    "dice": {
        "direction": "max",
        "summary_mean": "dice_mean",
        "summary_std": "dice_std",
        "latex_label": "Dice $\\uparrow$",
    },
    "ece": {
        "direction": "min",
        "summary_mean": "ece_mean",
        "summary_std": "ece_std",
        "latex_label": "ECE $\\downarrow$",
    },
    "brier_score": {
        "direction": "min",
        "summary_mean": "brier_score_mean",
        "summary_std": "brier_score_std",
        "latex_label": "Brier score $\\downarrow$",
    },
}


# -------------------------------------------------------------------------
# Statistica "come la tua"
# -------------------------------------------------------------------------
def analyze_metric_df(work: pd.DataFrame, metric_col: str, alpha: float = 0.05) -> Dict:
    """Wrapper around perform_statistical_tests from latex_helpers."""
    return perform_statistical_tests(work, metric_col, alpha)


# -------------------------------------------------------------------------
# Load per-patient from <experiment>_*.csv
# -------------------------------------------------------------------------
def load_per_patient_metrics(metrics_dir: str, experiments: List[str], metric: str) -> pd.DataFrame:
    all_frames = []
    for exp in experiments:
        pattern = os.path.join(metrics_dir, f"{exp}_*.csv")
        files = glob.glob(pattern)
        for f in files:
            df = pd.read_csv(f)
            if "patient" not in df.columns:
                continue
            if "experiment" not in df.columns:
                df["experiment"] = exp
            if metric not in df.columns:
                continue
            small = df[["experiment", "patient", metric]].copy()
            small = small.groupby(["experiment", "patient"])[metric].mean().reset_index()
            all_frames.append(small)

    if not all_frames:
        return pd.DataFrame(columns=["experiment", "patient", metric])

    big = pd.concat(all_frames, ignore_index=True)
    big = big.groupby(["experiment", "patient"])[metric].mean().reset_index().sort_values(
        ["experiment", "patient"]
    )
    return big


# -------------------------------------------------------------------------
# Build LaTeX
# -------------------------------------------------------------------------
def build_latex_table(
    summary_df: pd.DataFrame,
    metrics_dir: str,
    alpha: float = 0.05,
    caption: str = None,
    label: str = "tab:summary-metrics",
) -> str:
    experiments = summary_df["experiment"].tolist()

    # run stats per metric
    stats_per_metric: Dict[str, Dict] = {}
    for metric, cfg in METRICS_CFG.items():
        if cfg["summary_mean"] not in summary_df.columns:
            continue
        per_patient_df = load_per_patient_metrics(metrics_dir, experiments, metric)
        if per_patient_df.empty:
            stats_per_metric[metric] = None
        else:
            stats_per_metric[metric] = analyze_metric_df(per_patient_df, metric_col=metric, alpha=alpha)

    # best per metric
    best_per_metric: Dict[str, str] = {}
    for metric, cfg in METRICS_CFG.items():
        mean_col = cfg["summary_mean"]
        if mean_col not in summary_df.columns:
            continue
        if cfg["direction"] == "max":
            idx = summary_df[mean_col].idxmax()
        else:
            idx = summary_df[mean_col].idxmin()
        best_per_metric[metric] = summary_df.loc[idx, "experiment"]

    # header
    header = ["Experiment"]
    real_metrics = []
    for metric, cfg in METRICS_CFG.items():
        if cfg["summary_mean"] in summary_df.columns:
            header.append(cfg["latex_label"])
            real_metrics.append(metric)

    colspec = "l" + "c" * (len(header) - 1)

    lines = []
    lines.append("\\begin{table}[ht]")
    lines.append("\\centering")
    lines.append(f"\\begin{{tabular}}{{{colspec}}}")
    lines.append("\\toprule")
    lines.append(" & ".join(header) + " \\\\")
    lines.append("\\midrule")

    for _, row in summary_df.iterrows():
        exp = row["experiment"]
        exp_latex = display_exp_name(exp)
        cells = [exp_latex]

        for metric in real_metrics:
            cfg = METRICS_CFG[metric]
            mean_col = cfg["summary_mean"]
            std_col = cfg["summary_std"]
            mean = row[mean_col]
            std = row[std_col]

            is_best = exp == best_per_metric.get(metric, None)
            has_star = False

            metric_stats = stats_per_metric.get(metric, None)
            if (
                metric_stats is not None
                and not is_best
                and best_per_metric.get(metric, None) is not None
            ):
                best_exp = best_per_metric[metric]
                pairwise = metric_stats["pairwise"]
                cond = (
                    ((pairwise["exp_a"] == exp) & (pairwise["exp_b"] == best_exp))
                    | ((pairwise["exp_a"] == best_exp) & (pairwise["exp_b"] == exp))
                )
                hit = pairwise[cond]
                if not hit.empty and bool(hit["significant"].iloc[0]):
                    has_star = True

            cell = f"{mean:.3f} $\\pm$ {std:.3f}"
            if is_best:
                cell = f"\\textbf{{{cell}}}"
            if has_star:
                cell = f"{cell}$^*$"
            cells.append(cell)

        lines.append(" & ".join(cells) + " \\\\")

    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")

    if caption is None:
        caption = (
            "Summary of Dice, ECE, and Brier score (mean $\\pm$ std.). "
            "Bold indicates the best method per metric; $^*$ denotes results significantly "
            f"different from the best one after FDR correction ($\\alpha={alpha}$)."
        )
        # add global test info
        for metric, stats in stats_per_metric.items():
            if stats is None:
                continue
            gt = stats["global_test"]
            if gt["test"] is not None:
                caption += (
                    f" For {METRICS_CFG[metric]['latex_label']}, "
                    f"a global {gt['test']} test was performed across {gt['n_experiments']} methods "
                    f"on {gt['n_patients']} patients (p = {gt['p_value']:.4f})."
                )

    lines.append(f"\\caption{{{caption}}}")
    lines.append(f"\\label{{{label}}}")
    lines.append("\\end{table}")

    return "\n".join(lines)


# -------------------------------------------------------------------------
# main
# -------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Convert summary_metrics_*.csv to LaTeX table (Dice/ECE/Brier), with FDR tests and experiment name mapping."
    )
    parser.add_argument("--summary_csv", required=True, help="Path to summary_metrics_*.csv")
    parser.add_argument("--metrics_dir", required=True, help="Directory with <experiment>_*.csv per-patient metrics")
    parser.add_argument("--output_tex", required=True, help="Output .tex file")
    parser.add_argument("--alpha", type=float, default=0.05, help="Significance level (default 0.05)")
    parser.add_argument("--caption", type=str, default=None, help="Custom LaTeX caption in English")
    parser.add_argument("--label", type=str, default="tab:summary-metrics", help="LaTeX label")

    args = parser.parse_args()

    summary_df = pd.read_csv(args.summary_csv)

    latex = build_latex_table(
        summary_df,
        metrics_dir=args.metrics_dir,
        alpha=args.alpha,
        caption=args.caption,
        label=args.label,
    )

    with open(args.output_tex, "w") as f:
        f.write(latex)

    print(f"LaTeX table written to: {args.output_tex}")


if __name__ == "__main__":
    main()
