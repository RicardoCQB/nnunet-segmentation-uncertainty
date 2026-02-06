"""
Shared LaTeX table generation utilities.

This module consolidates helper functions used across multiple LaTeX generation scripts:
- Statistical testing (Friedman, Kruskal-Wallis, Wilcoxon, Mann-Whitney)
- FDR correction (Benjamini-Hochberg)
- Nomenclature mapping (experiment name display)
- LaTeX string escaping and formatting utilities

Usage:
    from scripts.utils.latex_helpers import (
        apply_fdr_correction,
        escape_latex,
        get_experiment_display_name,
        perform_statistical_tests,
        NOMENCLATURE_MAP
    )
"""

from typing import Dict, List, Tuple, Optional
import itertools

import numpy as np
import pandas as pd
from scipy import stats


# =====================================================================
# Nomenclature Mapping
# =====================================================================

NOMENCLATURE_MAP = {
    "baseline_prediction": "BASE",
    "baseline_prediction_T3": "BASE+TS",
    "TTA_5": "BASE+TTA",
    "TTA_5_T3": "BASE+TS+TTA",
    "ensemble": "DE",
    "ensemble_T3": "DE+TS",
    "TTA_5_ensemble": "DE+TTA",
    "TTA_5_ensemble_T3": "DE+TS+TTA",
    "checkMMens": "CE",
    "checkMMens_T3": "CE+TS",
    "TTA_5_checkMMens": "CE+TTA",
    "TTA_5_checkMMens_T3": "CE+TS+TTA",
}


def get_experiment_display_name(exp: str, nomenclature_map: Optional[Dict[str, str]] = None) -> str:
    """
    Return the LaTeX-safe name for an experiment.

    Args:
        exp: Experiment key/name
        nomenclature_map: Optional custom mapping (defaults to NOMENCLATURE_MAP)

    Returns:
        LaTeX-safe experiment name with underscores escaped
    """
    if nomenclature_map is None:
        nomenclature_map = NOMENCLATURE_MAP

    shown = nomenclature_map.get(exp, exp)
    return shown.replace("_", "\\_")


# =====================================================================
# LaTeX String Escaping
# =====================================================================

def escape_latex(s: str) -> str:
    """
    Escape LaTeX special characters in a string.

    Args:
        s: Input string

    Returns:
        String with LaTeX special characters escaped
    """
    replace_map = {
        '\\': r'\textbackslash{}',
        '&': r'\&',
        '%': r'\%',
        '$': r'\$',
        '#': r'\#',
        '_': r'\_',
        '{': r'\{',
        '}': r'\}',
        '~': r'\textasciitilde{}',
        '^': r'\textasciicircum{}',
    }
    return ''.join(replace_map.get(ch, ch) for ch in str(s))


# =====================================================================
# FDR Correction
# =====================================================================

def apply_fdr_correction(pvalues: List[float]) -> List[float]:
    """
    Apply Benjamini-Hochberg FDR correction to p-values.

    Args:
        pvalues: List of p-values

    Returns:
        Adjusted p-values in original order, clipped to [0, 1]
    """
    pvalues = np.asarray(pvalues, dtype=float)
    n = len(pvalues)

    if n == 0:
        return []

    # Sort p-values and keep track of original indices
    order = np.argsort(pvalues)
    ranked = pvalues[order]

    # Compute adjusted p-values using cumulative minimum
    adj = np.empty(n, dtype=float)
    cumulative = 1.0
    for i in range(n - 1, -1, -1):
        rank = i + 1
        val = ranked[i] * n / rank
        if val < cumulative:
            cumulative = val
        adj[i] = cumulative

    # Clip to [0, 1] and restore original order
    adj = np.clip(adj, 0, 1)
    out = np.empty(n, dtype=float)
    out[order] = adj

    return out.tolist()


# =====================================================================
# Statistical Testing
# =====================================================================

def perform_statistical_tests(
    work: pd.DataFrame,
    metric_col: str,
    alpha: float = 0.05
) -> Dict:
    """
    Perform comprehensive statistical analysis on a metric across experiments.

    Includes:
    - Summary statistics (mean, std, n) per experiment
    - Global test (Friedman, Kruskal-Wallis, Wilcoxon, or none)
    - Pairwise tests with FDR correction

    Args:
        work: DataFrame with columns ['experiment', 'patient', metric_col]
        metric_col: Name of the metric column to analyze
        alpha: Significance level for hypothesis tests (default 0.05)

    Returns:
        Dictionary with keys:
            - metric: metric_col
            - summary: DataFrame with columns [experiment, mean, std, n]
            - global_test: dict {test, statistic, p_value, n_patients, n_experiments}
            - pairwise: DataFrame with columns [exp_a, exp_b, test, n_pairs, statistic, p_raw, p_adj, significant]
            - pivot: DataFrame (patients x experiments) with metric values for paired tests

    Raises:
        ValueError: If required columns are missing or data is empty
    """
    # Validate and clean data
    required_cols = {"experiment", "patient", metric_col}
    missing = required_cols - set(work.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    work = work[["experiment", "patient", metric_col]].copy()
    work = work.dropna(subset=[metric_col])

    if work.empty:
        raise ValueError("No valid data found after removing NaN values")

    # Summary statistics per experiment
    summary = (
        work.groupby("experiment")[metric_col]
        .agg(mean="mean", std="std", n="count")
        .reset_index()
        .sort_values("experiment")
    )

    # Pivot for paired tests
    pivot = work.pivot_table(
        index="patient", columns="experiment", values=metric_col, aggfunc="mean"
    )

    experiments = list(pivot.columns)
    n_experiments = len(experiments)

    # --- Global test ---
    global_test = {
        "test": None,
        "statistic": np.nan,
        "p_value": np.nan,
        "n_patients": int(pivot.dropna(how="any", axis=0).shape[0]),
        "n_experiments": n_experiments,
    }

    if n_experiments >= 3:
        paired = pivot.dropna(how="any", axis=0)
        if paired.shape[0] >= 2:
            # Friedman test (paired)
            args = [paired[col].values for col in paired.columns]
            stat, p = stats.friedmanchisquare(*args)
            global_test.update({
                "test": "friedman",
                "statistic": float(stat),
                "p_value": float(p)
            })
        else:
            # Kruskal-Wallis test (unpaired fallback)
            groups = [work.loc[work["experiment"] == e, metric_col].values for e in experiments]
            stat, p = stats.kruskal(*groups)
            global_test.update({
                "test": "kruskal",
                "statistic": float(stat),
                "p_value": float(p)
            })
    elif n_experiments == 2:
        a, b = experiments
        paired = pivot[[a, b]].dropna(how="any", axis=0)

        if paired.shape[0] >= 1:
            # Wilcoxon signed-rank test (paired)
            try:
                stat, p = stats.wilcoxon(
                    paired[a], paired[b],
                    zero_method="wilcox",
                    alternative="two-sided",
                    method="auto"
                )
                global_test.update({
                    "test": "wilcoxon",
                    "statistic": float(stat),
                    "p_value": float(p)
                })
            except ValueError:
                # Fallback to Mann-Whitney if Wilcoxon fails
                ua = work.loc[work["experiment"] == a, metric_col].values
                ub = work.loc[work["experiment"] == b, metric_col].values
                stat, p = stats.mannwhitneyu(ua, ub, alternative="two-sided")
                global_test.update({
                    "test": "mannwhitney",
                    "statistic": float(stat),
                    "p_value": float(p)
                })
        else:
            # Unpaired fallback
            ua = work.loc[work["experiment"] == a, metric_col].values
            ub = work.loc[work["experiment"] == b, metric_col].values
            stat, p = stats.mannwhitneyu(ua, ub, alternative="two-sided")
            global_test.update({
                "test": "mannwhitney",
                "statistic": float(stat),
                "p_value": float(p)
            })
    else:
        # Only 1 experiment: no global test
        global_test.update({
            "test": "none",
            "statistic": float("nan"),
            "p_value": float("nan")
        })

    # --- Pairwise tests with FDR correction ---
    pairs = list(itertools.combinations(experiments, 2))
    pair_rows = []
    pvals = []

    for (ea, eb) in pairs:
        sub = pivot[[ea, eb]].dropna(how="any", axis=0)

        if sub.shape[0] >= 1:
            # Wilcoxon (paired) preferred
            test_name = "wilcoxon"
            try:
                stat, p = stats.wilcoxon(
                    sub[ea], sub[eb],
                    zero_method="wilcox",
                    alternative="two-sided",
                    method="auto"
                )
            except ValueError:
                # Fallback to Mann-Whitney
                test_name = "mannwhitney"
                ua = work.loc[work["experiment"] == ea, metric_col].values
                ub = work.loc[work["experiment"] == eb, metric_col].values
                stat, p = stats.mannwhitneyu(ua, ub, alternative="two-sided")
            n_pairs = int(sub.shape[0])
        else:
            # Unpaired
            test_name = "mannwhitney"
            ua = work.loc[work["experiment"] == ea, metric_col].values
            ub = work.loc[work["experiment"] == eb, metric_col].values
            stat, p = stats.mannwhitneyu(ua, ub, alternative="two-sided")
            n_pairs = 0

        pair_rows.append({
            "exp_a": ea,
            "exp_b": eb,
            "test": test_name,
            "n_pairs": n_pairs,
            "statistic": float(stat),
            "p_raw": float(p),
        })
        pvals.append(float(p))

    # Apply FDR correction
    if pvals:
        padj = apply_fdr_correction(pvals)
        for row, pa in zip(pair_rows, padj):
            row["p_adj"] = float(pa)
            row["significant"] = bool(pa < alpha)

    pairwise = pd.DataFrame(
        pair_rows,
        columns=["exp_a", "exp_b", "test", "n_pairs", "statistic", "p_raw", "p_adj", "significant"],
    )

    return {
        "metric": metric_col,
        "summary": summary,
        "global_test": global_test,
        "pairwise": pairwise,
        "pivot": pivot,
    }

