# plot_threshold_curves.py
# (Keep imports, NOMENCLATURE_MAP, get_display_name, aggregate_patient_data,
#  plot_ueo_curve_vs_threshold, plot_coverage_curves_vs_threshold the same)

import argparse
from pathlib import Path
import traceback
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns # For better color palettes
from tqdm import tqdm
from sklearn.metrics import auc # For AUC calculation

# --- Nomenclature Mapping ---
NOMENCLATURE_MAP = {
    "baseline_prediction": "T1 (baseline)",
    "baseline_prediction_T1_5": "T1.5",
    "baseline_prediction_T3": "T3",
    "ensemble": "T1-DE",
    "ensemble_T1_5": "T1.5-DE",
    "ensemble_T3": "T3-DE",
    "checkMMens": "T1-CE",
    "checkMMens_T1_5": "T1.5-CE",
    "checkMMens_T3": "T3-CE",
    "TTA_5": "T1-TTA5",
    "TTA_5_T1_5": "T1.5-TTA5",
    "TTA_5_T3": "T3-TTA5",
    "TTA_5_ensemble": "T1-DE-TTA5",
    "TTA_5_ensemble_T1_5": "T1.5-DE-TTA5",
    "TTA_5_ensemble_T3": "T3-DE-TTA5",
}

def get_display_name(exp_name):
    """Returns the formatted name for legends based on the map."""
    return NOMENCLATURE_MAP.get(exp_name, exp_name)

# --- Data Aggregation Function ---
def aggregate_patient_data(experiment_dir: Path) -> pd.DataFrame | None:
    """Loads and aggregates patient curve CSVs."""
    # ... (Keep this function exactly as in the previous version) ...
    patient_dfs = []
    csv_files = list(experiment_dir.glob("*_curves.csv"))
    if not csv_files: return None
    required_cols = {'thresholds', 'ueo_dice', 'tp_coverage', 'fp_coverage', 'fn_coverage', 'tn_coverage'}
    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            if not required_cols.issubset(df.columns): continue
            patient_dfs.append(df)
        except Exception as e: print(f"  [Error] Load/validate {csv_file.name}: {e}")
    if not patient_dfs: return None
    try:
        thresholds = patient_dfs[0]['thresholds'].values
        metrics_to_agg = ['ueo_dice', 'tp_coverage', 'fp_coverage', 'fn_coverage', 'tn_coverage']
        stacked_data = {}
        for metric in metrics_to_agg:
            stacked_data[metric] = np.stack([df[metric].values for df in patient_dfs], axis=1)
        agg_results = {'thresholds': thresholds}
        for metric in metrics_to_agg:
             with warnings.catch_warnings():
                 warnings.simplefilter("ignore", category=RuntimeWarning)
                 agg_results[f'{metric}_mean'] = np.nanmean(stacked_data[metric], axis=1)
                 agg_results[f'{metric}_std'] = np.nanstd(stacked_data[metric], axis=1)
        return pd.DataFrame(agg_results)
    except Exception as e: print(f"  [Error] Aggregation {experiment_dir.name}: {e}"); traceback.print_exc(); return None


# --- Plotting Functions ---

def plot_ueo_curve_vs_threshold(exp_name: str, agg_data: pd.DataFrame, output_dir: Path):
    """Plots Mean UEO-Dice vs. Threshold curve with std deviation."""
    # ... (Keep this function exactly as in the previous version) ...
    thresholds = agg_data['thresholds'].values
    mean_ueo = agg_data['ueo_dice_mean'].values
    std_ueo = agg_data['ueo_dice_std'].values
    valid_mask = ~np.isnan(mean_ueo) & ~np.isnan(std_ueo)
    if not np.any(valid_mask): return
    thresholds_valid = thresholds[valid_mask]
    mean_ueo_valid = mean_ueo[valid_mask]
    std_ueo_valid = std_ueo[valid_mask]
    max_ueo = np.max(mean_ueo_valid) if len(mean_ueo_valid) > 0 else np.nan
    auc_ueo = auc(thresholds_valid, mean_ueo_valid) if len(thresholds_valid) > 1 else np.nan
    plt.figure(figsize=(10, 7))
    plt.plot(thresholds_valid, mean_ueo_valid, label=f'Mean UEO (Max={max_ueo:.4f}, AUC={auc_ueo:.4f})', color='purple')
    plt.fill_between(thresholds_valid, mean_ueo_valid - std_ueo_valid, mean_ueo_valid + std_ueo_valid, color='purple', alpha=0.2, label='Mean ± Std Dev')
    plt.xlabel("Uncertainty (Entropy) Threshold")
    plt.ylabel("Mean UEO-Dice Score")
    plt.title(f"UEO-Dice vs. Threshold - {get_display_name(exp_name)}")
    plt.grid(True, linestyle='--', alpha=0.6); plt.legend(loc='best'); plt.ylim(bottom=0); plt.xlim(0, 1); plt.tight_layout()
    try: plt.savefig(output_dir / f"{exp_name}_UEO_vs_threshold_curve.png", dpi=150)
    except Exception as e: print(f"  [Error] Save UEO plot {exp_name}: {e}")
    plt.close()

def plot_coverage_curves_vs_threshold(exp_name: str, agg_data: pd.DataFrame, output_dir: Path):
    """Plots Mean Error/Correct Coverage vs. Threshold curves."""
    # ... (Keep this function exactly as in the previous version) ...
    thresholds = agg_data['thresholds'].values
    mean_tp_cov = agg_data['tp_coverage_mean'].values
    mean_fp_cov = agg_data['fp_coverage_mean'].values
    mean_fn_cov = agg_data['fn_coverage_mean'].values
    mean_tn_cov = agg_data['tn_coverage_mean'].values
    valid_mask = ~np.isnan(mean_tp_cov) & ~np.isnan(mean_fp_cov) & ~np.isnan(mean_fn_cov) & ~np.isnan(mean_tn_cov)
    if not np.any(valid_mask): return
    thresholds_valid = thresholds[valid_mask]
    mean_tp_valid = mean_tp_cov[valid_mask]
    mean_fp_valid = mean_fp_cov[valid_mask]
    mean_fn_valid = mean_fn_cov[valid_mask]
    mean_tn_valid = mean_tn_cov[valid_mask]
    plt.figure(figsize=(10, 7))
    plt.plot(thresholds_valid, mean_fp_valid, label='FP Coverage', color='red')
    plt.plot(thresholds_valid, mean_fn_valid, label='FN Coverage', color='orange')
    plt.plot(thresholds_valid, mean_tp_valid, label='TP Coverage', color='green')
    plt.plot(thresholds_valid, mean_tn_valid, label='TN Coverage', color='blue')
    plt.xlabel("Uncertainty (Entropy) Threshold"); plt.ylabel("Mean Coverage Fraction"); plt.title(f"Coverage vs. Threshold - {get_display_name(exp_name)}")
    plt.grid(True, linestyle='--', alpha=0.6); plt.legend(loc='best'); plt.ylim(-0.05, 1.05); plt.xlim(0, 1); plt.tight_layout()
    try: plt.savefig(output_dir / f"{exp_name}_Coverage_vs_threshold_curves.png", dpi=150)
    except Exception as e: print(f"  [Error] Save Coverage plot {exp_name}: {e}")
    plt.close()

# --- MODIFIED: Combined Plot Function ---
def plot_combined_ueo_vs_threshold(all_agg_data: dict, output_dir: Path):
    """
    Plots Mean UEO-Dice vs. Entropy Threshold for ALL experiments.
    Includes AUC in the legend.
    """
    plt.figure(figsize=(12, 8))
    palette = sns.color_palette("tab10", len(all_agg_data))
    markers = ['o', 's', '^', 'D', 'v', '>', '<', 'p', '*', 'h', '+', 'x', '1', '2']
    # Sort experiments for consistent plotting order (optional)
    sorted_exp_names = sorted(all_agg_data.keys())

    for i, exp_name in enumerate(sorted_exp_names):
        agg_data = all_agg_data[exp_name]
        display_name = get_display_name(exp_name) # Get mapped name

        thresholds = agg_data['thresholds'].values
        mean_ueo = agg_data['ueo_dice_mean'].values

        valid_mask = ~np.isnan(mean_ueo)
        if not np.any(valid_mask): continue # Skip if no valid data

        thresholds_valid = thresholds[valid_mask]
        mean_ueo_valid = mean_ueo[valid_mask]

        # Calculate AUC (UEO-Dice vs Threshold)
        auc_val = auc(thresholds_valid, mean_ueo_valid) if len(thresholds_valid) > 1 else np.nan

        # --- MODIFICATION: Format label to include AUC ---
        legend_label = f"{display_name} (AUC={auc_val:.4f})" if not np.isnan(auc_val) else display_name
        # --- END MODIFICATION ---

        # Plot the curve with the new label
        plt.plot(
            thresholds_valid,
            mean_ueo_valid,
            marker=markers[i % len(markers)],
            linestyle='-',
            color=palette[i % len(palette)],
            label=legend_label # Use the formatted label
        )

    plt.xlabel("Uncertainty (Entropy) Threshold")
    plt.ylabel("Mean UEO-Dice")
    plt.title("Comparison: Mean UEO-Dice vs. Uncertainty Threshold")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.ylim(bottom=0)
    plt.xlim(0, 1)

    # --- REMOVED Caption Code ---
    # caption_lines = ["AUC (UEO-Dice vs. Threshold):"]
    # ... (code to build caption_lines) ...
    # plt.figtext(0.5, -0.1, fig_caption, ...)
    # --- END REMOVAL ---

    # Place legend outside plot area
    plt.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize='small')
    # Adjust layout - less bottom padding needed now
    plt.tight_layout(rect=[0, 0, 0.85, 1])

    # Save plot
    try:
        plot_filename = output_dir / "combined_UEO_vs_threshold.png"
        plt.savefig(plot_filename, dpi=150, bbox_inches='tight')
        print(f"\n✅ Saved Combined UEO plot: {plot_filename.name}")
    except Exception as e:
        print(f"\n❌ Error saving combined UEO plot: {e}")
    plt.close()


# --- Main Execution ---
def main():
    parser = argparse.ArgumentParser(
        description="Plot UEO/Coverage vs. Entropy Threshold from aggregated patient curve data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    # ... (Arguments remain the same) ...
    parser.add_argument( "-i", "--input_dir", type=str, required=True, help="Base directory containing experiment subfolders with patient '*_curves.csv' files.")
    parser.add_argument( "-o", "--output_dir", type=str, required=True, help="Directory to save the generated plot PNG files.")
    args = parser.parse_args()

    input_root = Path(args.input_dir)
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    print(f"Reading data from experiment folders in: {input_root}")
    print(f"Saving plots to: {output_root}")

    experiment_dirs = [d for d in sorted(input_root.iterdir()) if d.is_dir() and not d.name.startswith('.')]
    if not experiment_dirs:
        # Check one level deeper logic remains the same
        print("No experiment folders found directly in input_dir. Checking one level deeper...")
        potential_sub_dirs = [d for d in sorted(input_root.iterdir()) if d.is_dir()]
        for sub_dir in potential_sub_dirs:
            exp_in_sub = [d for d in sorted(sub_dir.iterdir()) if d.is_dir()]
            if exp_in_sub:
                print(f"Found experiments under subfolder: {sub_dir.name}")
                experiment_dirs.extend(exp_in_sub)

    if not experiment_dirs:
        print(f"Error: No experiment subdirectories containing patient CSVs found within {input_root} or its direct subfolders.")
        return

    all_aggregated_data = {} # Store aggregated data for combined plot

    # Process each experiment directory
    for exp_dir in tqdm(experiment_dirs, desc="Processing Experiments"):
        # Display name logic depends on structure (exp_dir might be nested)
        relative_path_parts = exp_dir.relative_to(input_root).parts
        display_exp_name = "/".join(relative_path_parts) # e.g., "roi_setting/exp_name" or just "exp_name"
        print(f"\n--- Aggregating & Plotting: {display_exp_name} ---")

        agg_data = aggregate_patient_data(exp_dir)

        if agg_data is not None:
            # Store using the simple experiment name (last part of path) as key
            all_aggregated_data[exp_dir.name] = agg_data

            # Create output subdirectory reflecting potential nesting
            plot_output_dir = output_root.joinpath(*relative_path_parts)
            plot_output_dir.mkdir(parents=True, exist_ok=True)

            # Generate individual plots
            plot_ueo_curve_vs_threshold(exp_dir.name, agg_data, plot_output_dir)
            plot_coverage_curves_vs_threshold(exp_dir.name, agg_data, plot_output_dir)
        else:
            print(f"  Skipping plots for {display_exp_name} due to aggregation errors.")

    # Generate combined plot if data was aggregated
    if all_aggregated_data:
        plot_combined_ueo_vs_threshold(all_aggregated_data, output_root)
    else:
        print("\nNo data aggregated, cannot generate combined plot.")

    print("\n🏁 Plotting complete.")

if __name__ == '__main__':
    main()