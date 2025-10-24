# plot_threshold_curves.py

import argparse
from pathlib import Path
import traceback
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.metrics import auc # For AUC calculation

# Suppress specific warnings for cleaner output if needed
# warnings.filterwarnings("ignore", category=RuntimeWarning, message="Mean of empty slice")

def aggregate_patient_data(experiment_dir: Path) -> pd.DataFrame | None:
    """
    Loads all patient curve CSVs in an experiment directory and aggregates them.

    Args:
        experiment_dir: Path to the specific experiment directory containing patient CSVs.

    Returns:
        A pandas DataFrame with mean and std deviation for metrics at each threshold,
        or None if no valid data is found.
    """
    patient_dfs = []
    csv_files = list(experiment_dir.glob("*_curves.csv"))

    if not csv_files:
        print(f"  [Warning] No patient curve CSV files found in {experiment_dir.name}")
        return None

    for csv_file in csv_files:
        try:
            df = pd.read_csv(csv_file)
            # Basic validation
            if not {'thresholds', 'ueo_dice', 'tp_coverage', 'fp_coverage', 'fn_coverage', 'tn_coverage'}.issubset(df.columns):
                 print(f"  [Warning] Skipping {csv_file.name}: Missing required columns.")
                 continue
            patient_dfs.append(df)
        except Exception as e:
            print(f"  [Error] Failed to load or validate {csv_file.name}: {e}")

    if not patient_dfs:
        print(f"  [Error] No valid patient data loaded for {experiment_dir.name}.")
        return None

    # Concatenate all patient dataframes along a new axis (requires panel or multiindex)
    # Or, stack columns and calculate mean/std - simpler approach:
    try:
        # Assuming all CSVs have the same thresholds in the same order
        thresholds = patient_dfs[0]['thresholds'].values
        metrics_to_agg = ['ueo_dice', 'tp_coverage', 'fp_coverage', 'fn_coverage', 'tn_coverage']

        # Stack the metric columns from all dataframes for efficient calculation
        stacked_data = {}
        for metric in metrics_to_agg:
            # Create a 2D numpy array: rows=thresholds, cols=patients
             stacked_data[metric] = np.stack([df[metric].values for df in patient_dfs], axis=1)

        # Calculate mean and std across patients (axis=1)
        agg_results = {'thresholds': thresholds}
        for metric in metrics_to_agg:
             with warnings.catch_warnings(): # Suppress mean of empty slice warning if NaNs present
                 warnings.simplefilter("ignore", category=RuntimeWarning)
                 agg_results[f'{metric}_mean'] = np.nanmean(stacked_data[metric], axis=1)
                 agg_results[f'{metric}_std'] = np.nanstd(stacked_data[metric], axis=1)

        return pd.DataFrame(agg_results)

    except Exception as e:
        print(f"  [Error] Failed during aggregation for {experiment_dir.name}: {e}")
        traceback.print_exc()
        return None


def plot_ueo_curve(exp_name: str, agg_data: pd.DataFrame, output_dir: Path):
    """Plots and saves the Mean UEO-Dice vs. Threshold curve with std deviation."""
    thresholds = agg_data['thresholds'].values
    mean_ueo = agg_data['ueo_dice_mean'].values
    std_ueo = agg_data['ueo_dice_std'].values

    # Handle potential NaNs before calculations
    valid_mask = ~np.isnan(mean_ueo) & ~np.isnan(std_ueo)
    if not np.any(valid_mask):
        print(f"  [Warning] No valid UEO data to plot for {exp_name}")
        return

    thresholds_valid = thresholds[valid_mask]
    mean_ueo_valid = mean_ueo[valid_mask]
    std_ueo_valid = std_ueo[valid_mask]

    # Calculate metrics for legend
    max_ueo = np.max(mean_ueo_valid)
    # AUC requires ordered x-values, thresholds should already be ordered
    auc_ueo = auc(thresholds_valid, mean_ueo_valid)

    plt.figure(figsize=(10, 7))
    plt.plot(thresholds_valid, mean_ueo_valid,
             label=f'Mean UEO (Max={max_ueo:.4f}, AUC={auc_ueo:.4f})',
             color='purple')
    plt.fill_between(thresholds_valid,
                     mean_ueo_valid - std_ueo_valid,
                     mean_ueo_valid + std_ueo_valid,
                     color='purple', alpha=0.2, label='Mean ± Std Dev')

    plt.xlabel("Uncertainty (Entropy) Threshold")
    plt.ylabel("Mean UEO-Dice Score")
    plt.title(f"UEO-Dice vs. Threshold - {exp_name}")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(loc='best')
    plt.ylim(0, max(0.6, max_ueo * 1.1)) # Adjust y-limit dynamically but keep reasonable min
    plt.xlim(0, 1) # Entropy thresholds range from 0 to 1
    plt.tight_layout()

    try:
        output_path = output_dir / f"{exp_name}_UEO_curve.png"
        plt.savefig(output_path, dpi=150)
        # print(f"    -> UEO plot saved: {output_path.name}") # Verbose
    except Exception as e:
        print(f"  [Error] Failed to save UEO plot for {exp_name}: {e}")
    plt.close()


def plot_coverage_curves(exp_name: str, agg_data: pd.DataFrame, output_dir: Path):
    """Plots and saves Mean Error/Correct Coverage vs. Threshold curves."""
    thresholds = agg_data['thresholds'].values
    mean_tp_cov = agg_data['tp_coverage_mean'].values
    mean_fp_cov = agg_data['fp_coverage_mean'].values
    mean_fn_cov = agg_data['fn_coverage_mean'].values
    mean_tn_cov = agg_data['tn_coverage_mean'].values

    # Handle potential NaNs before calculations
    valid_mask = ~np.isnan(mean_tp_cov) & ~np.isnan(mean_fp_cov) & \
                 ~np.isnan(mean_fn_cov) & ~np.isnan(mean_tn_cov)
    if not np.any(valid_mask):
        print(f"  [Warning] No valid coverage data to plot for {exp_name}")
        return

    thresholds_valid = thresholds[valid_mask]
    mean_tp_valid = mean_tp_cov[valid_mask]
    mean_fp_valid = mean_fp_cov[valid_mask]
    mean_fn_valid = mean_fn_cov[valid_mask]
    mean_tn_valid = mean_tn_cov[valid_mask]

    # Calculate combined curves
    error_coverage = mean_fp_valid + mean_fn_valid
    correct_coverage = mean_tp_valid + mean_tn_valid
    score_curve = error_coverage - correct_coverage # A = (FP+FN) - (TP+TN)

    # Find peak of the score curve
    max_score_idx = np.argmax(score_curve)
    max_score_thresh = thresholds_valid[max_score_idx]
    max_score_val = score_curve[max_score_idx]


    plt.figure(figsize=(10, 7))
    plt.plot(thresholds_valid, error_coverage,
             label='Mean Error Coverage (FP+FN)', color='red')
    plt.plot(thresholds_valid, correct_coverage,
             label='Mean Correct Coverage (TP+TN)', color='green')
    plt.plot(thresholds_valid, score_curve,
             label=f'Score (Error - Correct)\nMax={max_score_val:.3f} at T={max_score_thresh:.3f}',
             color='blue', linestyle='--')
    plt.axvline(max_score_thresh, color='blue', linestyle=':', alpha=0.7, label=f'Max Score Threshold')

    plt.xlabel("Uncertainty (Entropy) Threshold")
    plt.ylabel("Mean Coverage Fraction")
    plt.title(f"Coverage vs. Threshold - {exp_name}")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(loc='best')
    plt.ylim(min(np.min(score_curve)-0.1, 0), max(np.max(error_coverage), np.max(correct_coverage)) * 1.1)
    plt.xlim(0, 1)
    plt.tight_layout()

    try:
        output_path = output_dir / f"{exp_name}_Coverage_curves.png"
        plt.savefig(output_path, dpi=150)
        # print(f"    -> Coverage plot saved: {output_path.name}") # Verbose
    except Exception as e:
        print(f"  [Error] Failed to save Coverage plot for {exp_name}: {e}")
    plt.close()


# --- Main Execution ---
def main():
    parser = argparse.ArgumentParser(
        description="Plot UEO and Coverage curves from per-patient threshold data.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "-i", "--input_dir", type=str, required=True,
        help="Base directory containing the ROI/Experiment subfolders with patient CSVs (e.g., output from compute_thresholds.py)."
    )
    parser.add_argument(
        "-o", "--output_dir", type=str, required=True,
        help="Directory to save the generated plot PNG files."
    )
    args = parser.parse_args()

    input_root = Path(args.input_dir)
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    print(f"Reading data from subfolders in: {input_root}")
    print(f"Saving plots to: {output_root}")

    # Find experiment directories (assuming they are one level down)
    experiment_dirs = [d for d in sorted(input_root.iterdir()) if d.is_dir()]
    if not experiment_dirs:
         # Maybe the structure is input_dir / roi_setting / experiment ?
         print("No experiment folders found directly in input_dir. Checking one level deeper for ROI settings...")
         potential_roi_dirs = [d for d in sorted(input_root.iterdir()) if d.is_dir()]
         experiment_dirs = []
         for roi_dir in potential_roi_dirs:
             exp_in_roi = [d for d in sorted(roi_dir.iterdir()) if d.is_dir()]
             if exp_in_roi:
                  print(f"Found experiments under ROI setting: {roi_dir.name}")
                  experiment_dirs.extend(exp_in_roi) # Add experiment dirs to the list to process


    if not experiment_dirs:
        print(f"Error: No experiment subdirectories containing patient CSVs found within {input_root} or its direct subfolders.")
        return

    # Process each experiment directory
    for exp_dir in tqdm(experiment_dirs, desc="Processing Experiments"):
        print(f"\n--- Processing: {exp_dir.parent.name}/{exp_dir.name} ---") # Show ROI setting too
        agg_data = aggregate_patient_data(exp_dir)

        if agg_data is not None:
            # Create a subdirectory in the output for plots from this experiment/ROI
            plot_output_dir = output_root / exp_dir.parent.name / exp_dir.name # Include ROI setting
            plot_output_dir.mkdir(parents=True, exist_ok=True)

            plot_ueo_curve(exp_dir.name, agg_data, plot_output_dir)
            plot_coverage_curves(exp_dir.name, agg_data, plot_output_dir)
        else:
            print(f"  Skipping plots for {exp_dir.name} due to aggregation errors.")

    print("\n✅ Plotting complete.")

if __name__ == '__main__':
    main()