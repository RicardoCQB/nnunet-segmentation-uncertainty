# The two functions:
# 1) analyze_metric(csv_path, metric_col, alpha=0.05) -> dict
#    - Returns summary stats per experiment and performs global and pairwise tests.
# 2) generate_latex_table(results_list, exp_label_map, tex_path, significance_info=None, caption=None, label=None)
#    - Builds a LaTeX table with mean±std for each experiment across multiple metrics and
#      annotates cells with a '*' if significantly different from the best experiment
#      (based on pairwise tests vs the best).

from typing import Dict, List, Tuple, Optional
import itertools
import math
import os
import re

import numpy as np
import pandas as pd
from scipy import stats

# ----------------------
# Utility helpers
# ----------------------

def _bh_fdr(pvals: List[float]) -> List[float]:
    """Benjamini-Hochberg FDR correction. Returns adjusted p-values in original order."""
    m = len(pvals)
    if m == 0:
        return []
    # sort pvals with indices
    sorted_idx = np.argsort(pvals)
    sorted_p = np.array(pvals)[sorted_idx]
    # compute adjusted
    adj = np.empty(m, dtype=float)
    cummin = 1.0
    for i in range(m - 1, -1, -1):
        rank = i + 1
        val = (m / rank) * sorted_p[i]
        cummin = min(cummin, val)
        adj[i] = cummin
    # clip to [0,1]
    adj = np.clip(adj, 0, 1)
    # re-order
    out = np.empty(m, dtype=float)
    out[sorted_idx] = adj
    return out.tolist()


def _escape_latex(s: str) -> str:
    """Escape LaTeX special characters in a string."""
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


# ----------------------
# Function 1
# ----------------------

def analyze_metric(csv_path: str, metric_col: str, alpha: float = 0.05, allowed_experiments: Optional[List[str]] = None) -> Dict:
    """
    Reads a CSV and analyzes a single metric across experiments.
    
    Returns a dict with:
      - metric: str
      - summary: DataFrame with columns [experiment, mean, std, n]
      - global_test: dict {test, statistic, p_value, n_patients, n_experiments}
      - pairwise: DataFrame with columns [exp_a, exp_b, test, n_pairs, p_raw, p_adj, significant]
      - pivot: DataFrame patients x experiments with metric values (paired matrix used for tests)
    """
    df = pd.read_csv(csv_path)
    required_cols = {"experiment", "patient", metric_col}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in CSV: {missing}")
    
    # Keep required columns
    work = df[["experiment", "patient", metric_col]].copy()
    if allowed_experiments is not None:
        allowed_set = set(allowed_experiments)
        before = len(work)
        work = work[work["experiment"].isin(allowed_set)]
        if work.empty:
            raise ValueError("No rows left after filtering by allowed_experiments; check your inputs.")
        if len(work) < before:
            print(f"Filtered {before - len(work)} rows not in allowed experiments; remaining {len(work)} rows.")
    work = work.dropna(subset=[metric_col])
    
    # Summary stats per experiment
    summary = (work
               .groupby("experiment")[metric_col]
               .agg(mean="mean", std="std", n="count")
               .reset_index()
               .sort_values("experiment"))
    
    # Pivot for paired tests: patients x experiments
    pivot = work.pivot_table(index="patient", columns="experiment", values=metric_col, aggfunc="mean")
    
    # Decide global test: Friedman if we have at least 3 experiments and enough paired rows, 
    # Wilcoxon if exactly 2 experiments (paired), else nonparametric fallback (Kruskal).
    experiments = list(pivot.columns)
    n_experiments = len(experiments)
    global_test = {"test": None, "statistic": np.nan, "p_value": np.nan, 
                   "n_patients": int(pivot.dropna(how='any', axis=0).shape[0]),
                   "n_experiments": n_experiments}
    
    if n_experiments >= 3:
        paired = pivot.dropna(how="any", axis=0)
        if paired.shape[0] >= 2:  # need at least a couple of patients fully observed
            # Friedman
            args = [paired[col].values for col in paired.columns]
            stat, p = stats.friedmanchisquare(*args)
            global_test.update({"test": "friedman", "statistic": float(stat), "p_value": float(p)})
        else:
            # Fallback Kruskal on unpaired groups
            groups = [work.loc[work["experiment"] == e, metric_col].values for e in experiments]
            stat, p = stats.kruskal(*groups)
            global_test.update({"test": "kruskal", "statistic": float(stat), "p_value": float(p)})
    elif n_experiments == 2:
        a, b = experiments
        paired = pivot[[a, b]].dropna(how="any", axis=0)
        if paired.shape[0] >= 1:
            # Wilcoxon signed-rank (paired)
            try:
                stat, p = stats.wilcoxon(paired[a], paired[b], zero_method="wilcox", alternative="two-sided", method="auto")
                global_test.update({"test": "wilcoxon", "statistic": float(stat), "p_value": float(p)})
            except ValueError:
                # If all differences are zero or test fails, fall back to Mann-Whitney
                ua = work.loc[work["experiment"] == a, metric_col].values
                ub = work.loc[work["experiment"] == b, metric_col].values
                stat, p = stats.mannwhitneyu(ua, ub, alternative="two-sided", method="asymptotic")
                global_test.update({"test": "mannwhitney", "statistic": float(stat), "p_value": float(p)})
        else:
            # Unpaired fallback
            ua = work.loc[work["experiment"] == a, metric_col].values
            ub = work.loc[work["experiment"] == b, metric_col].values
            stat, p = stats.mannwhitneyu(ua, ub, alternative="two-sided", method="asymptotic")
            global_test.update({"test": "mannwhitney", "statistic": float(stat), "p_value": float(p)})
    else:
        # Only 1 experiment: no test
        global_test.update({"test": "none", "statistic": float("nan"), "p_value": float("nan")})
    
    # Pairwise tests between all experiments with FDR correction
    pairs = list(itertools.combinations(experiments, 2))
    pair_rows = []
    pvals = []
    
    for (ea, eb) in pairs:
        sub = pivot[[ea, eb]].dropna(how="any", axis=0)
        if sub.shape[0] >= 1:
            # Wilcoxon (paired) preferred
            test_name = "wilcoxon"
            try:
                stat, p = stats.wilcoxon(sub[ea], sub[eb], zero_method="wilcox", alternative="two-sided", method="auto")
            except ValueError:
                # fallback if unsuitable (e.g., zero diffs)
                test_name = "mannwhitney"
                ua = work.loc[work["experiment"] == ea, metric_col].values
                ub = work.loc[work["experiment"] == eb, metric_col].values
                stat, p = stats.mannwhitneyu(ua, ub, alternative="two-sided", method="asymptotic")
            n_pairs = int(sub.shape[0])
        else:
            # Unpaired
            test_name = "mannwhitney"
            ua = work.loc[work["experiment"] == ea, metric_col].values
            ub = work.loc[work["experiment"] == eb, metric_col].values
            stat, p = stats.mannwhitneyu(ua, ub, alternative="two-sided", method="asymptotic")
            n_pairs = 0  # indicates unpaired
        
        pair_rows.append({"exp_a": ea, "exp_b": eb, "test": test_name, "n_pairs": n_pairs, "statistic": float(stat), "p_raw": float(p)})
        pvals.append(float(p))
    
    if pvals:
        padj = _bh_fdr(pvals)
        for row, pa in zip(pair_rows, padj):
            row["p_adj"] = float(pa)
            row["significant"] = bool(pa < alpha)
    pairwise = pd.DataFrame(pair_rows, columns=["exp_a","exp_b","test","n_pairs","statistic","p_raw","p_adj","significant"])
    
    return {
        "metric": metric_col,
        "summary": summary,
        "global_test": global_test,
        "pairwise": pairwise,
        "pivot": pivot
    }


# ----------------------
# Function 2
# ----------------------

def generate_latex_table(
    results_list: List[Dict],
    exp_label_map: Dict[str, str],
    tex_path: str,
    significance_info: Optional[Dict[str, Dict[Tuple[str, str], bool]]] = None,
    caption: Optional[str] = None,
    label: Optional[str] = None,
    float_fmt: str = ".3f"
) -> str:
    """
    Build a LaTeX table combining mean±std across metrics for each experiment.
    
    - results_list: list of results dicts returned by analyze_metric()
    - exp_label_map: mapping from experiment key -> printable label for the table rows
    - tex_path: where to write the .tex file
    - significance_info: optional dict: metric -> {(best_exp, other_exp): is_significant}
      If None, it will be derived from 'pairwise' in each result.
    - caption, label: LaTeX caption and label
    - float_fmt: formatting for numbers, e.g., ".3f"
    
    Conventions:
      - The "best" experiment for a metric is the one with highest mean.
      - If (best, other) is significant, the other's cell will be annotated with a superscript "*".
    """
    # Collect experiments present across metrics
    all_exps = set()
    metric_to_summary = {}
    for res in results_list:
        summ = res["summary"].copy()
        summ = summ.set_index("experiment")[["mean","std"]]
        metric_to_summary[res["metric"]] = summ
        all_exps.update(list(summ.index))
    all_exps = sorted(all_exps)
    
    # Build table matrix
    # rows: experiments (with label mapping), columns: metrics
    metrics = [res["metric"] for res in results_list]
    
    fmt = "{:" + float_fmt + "}"
    
    def annotate_cell(metric: str, exp: str, value_str: str) -> str:
        # Determine best experiment for this metric
        summ = metric_to_summary[metric]
        best_exp = summ["mean"].idxmax()
        if exp == best_exp:
            return r"\textbf{" + value_str + "}"
        # determine significance for (best_exp, exp)
        sig = False
        if significance_info and metric in significance_info:
            # accept both orders
            key1 = (best_exp, exp)
            key2 = (exp, best_exp)
            sig = significance_info[metric].get(key1, significance_info[metric].get(key2, False))
        else:
            # derive from results_list pairwise
            # find result for this metric
            res = next(r for r in results_list if r["metric"] == metric)
            pw = res["pairwise"]
            # search the pair
            mask = ((pw["exp_a"] == best_exp) & (pw["exp_b"] == exp)) | ((pw["exp_a"] == exp) & (pw["exp_b"] == best_exp))
            if mask.any():
                sig = bool(pw.loc[mask, "significant"].values[0])
        if sig:
            return value_str + r"$^{*}$"
        else:
            return value_str
    
    # Construct LaTeX
    header_cols = ["Experiment"] + metrics
    # use booktabs style
    lines = []
    lines.append(r"\begin{table}[!ht]")
    lines.append(r"\centering")
    colspec = "l" + "c"*len(metrics)
    lines.append(r"\begin{tabular}{" + colspec + "}")
    lines.append(r"\toprule")
    # Header
    header_escaped = " & ".join(_escape_latex(h) for h in header_cols) + r" \\"
    lines.append(header_escaped)
    lines.append(r"\midrule")
    
    for exp in all_exps:
        row_label = exp_label_map.get(exp, exp)
        row = [_escape_latex(row_label)]
        for metric in metrics:
            summ = metric_to_summary[metric]
            if exp in summ.index:
                mean = summ.loc[exp, "mean"]
                std = summ.loc[exp, "std"]
                cell = f"{fmt.format(mean)} $\pm$ {fmt.format(std)}"
                cell = annotate_cell(metric, exp, cell)
            else:
                cell = "--"
            row.append(cell)
        lines.append(" & ".join(row) + r" \\")
    
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    if caption:
        lines.append(r"\caption{" + _escape_latex(caption) + r"}")
    if label:
        lines.append(r"\label{" + _escape_latex(label) + r"}")
    # footnote about significance
    lines.append(r"\vspace{0.5ex}")
    lines.append(r"\parbox{0.9\linewidth}{\footnotesize \textbf{Note:} Values are mean $\pm$ std across patients. "
                 r"\textbf{Bold} indicates the best mean for each metric. "
                 r"$^{*}$ denotes a statistically significant difference versus the best experiment "
                 r"(pairwise tests with Benjamini--Hochberg FDR, $\alpha=0.05$).}")
    lines.append(r"\end{table}")
    
    table_tex = "\n".join(lines)
    
    # Write to file
    os.makedirs(os.path.dirname(tex_path), exist_ok=True)
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(table_tex)
    
    return table_tex


# Main function
def main():

    NOMENCLATURE_MAP = {
    # "baseline_prediction": "T1 (baseline)",
    # "baseline_prediction_T1_5": "T1.5",
    # "baseline_prediction_T3": "T3",
    # "ensemble": "T1-DE",
    # "ensemble_T1_5": "T1.5-DE",
    # "ensemble_T3": "T3-DE",
    # "checkMMens": "T1-CE",
    # "checkMMens_T1_5": "T1.5-CE",
    # "checkMMens_T3": "T3-CE",
    # "TTA_5": "T1-TTA5",
    # "TTA_5_T1_5": "T1.5-TTA5",
    # "TTA_5_T3": "T3-TTA5",
    # "TTA_5_ensemble": "T1-DE-TTA5",
    # "TTA_5_ensemble_T1_5": "T1.5-DE-TTA5",
    # "TTA_5_ensemble_T3": "T3-DE-TTA5",
    # "TTA_5_checkMMens": "T1-CE-TTA5",
    # "TTA_5_checkMMens_T1_5": "T1.5-CE-TTA5",
    # "TTA_5_checkMMens_T3": "T3-CE-TTA5",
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

    try:
        
        allowed_experiments = list(NOMENCLATURE_MAP.keys())

        res = analyze_metric("./normal_test_set_results_2/threshold_curves/ueo_auc.csv", "ueo_dice_auc_norm", alpha=0.05, allowed_experiments=allowed_experiments)
        results = [res]
        #res = analyze_metric("pos_auc.csv", "fp_coverage_auc_norm", alpha=0.05)
        #results.append(res)
        #res = analyze_metric("neg_auc.csv", "fn_coverage_auc_norm", alpha=0.05)
        #results.append(res)
        res = analyze_metric("./normal_test_set_results_2/threshold_curves/pos_auc.csv", "fp_coverage_minus_tp_coverage_auc_norm", alpha=0.05, allowed_experiments=allowed_experiments)
        results.append(res)
        res = analyze_metric("./normal_test_set_results_2/threshold_curves/neg_auc.csv", "fn_coverage_minus_tn_coverage_auc_norm", alpha=0.05, allowed_experiments=allowed_experiments)
        results.append(res)

        # Generate LaTeX table
        tex_path = "normal_test_set_results_2/threshold_curves/normal_summary_table_12.tex"
        caption = "Summary of AUC metrics." 
        #Enrich caption with p-value of Friedman test if applicable
        for r in results:
            gt = r["global_test"]
            if gt["test"] == "friedman":
                caption += f" For metric {r['metric']}, Friedman test p-value: {gt['p_value']:.3e}."

        label = "tab:metrics_summary"
        table_tex = generate_latex_table(results, NOMENCLATURE_MAP, tex_path, caption=caption, label=label)
        
        # Show a compact preview of summaries
        summaries_preview = {r["metric"]: r["summary"] for r in results}
        # Display as separate sheets style by printing
        summaries_preview
        for metric, summary in summaries_preview.items():
            print(f"=== {metric} ===")
            print(summary)
            print()
    except Exception as e:
        print("Demo skipped due to error:", repr(e))

if __name__ == "__main__":
    main()