# analyze_metrics_by_uncertain_volume_percent.py

import os
import argparse
from pathlib import Path
import traceback
import gc

import numpy as np
import pandas as pd
import nibabel as nib
# from scipy.ndimage import distance_transform_edt # Not needed
from tqdm import tqdm

# --- Constants ---
EPSILON = 1e-8


# --- Utility Functions ---

def load_and_align(pred_path: Path, gt_path: Path) -> tuple[np.ndarray, np.ndarray, tuple]:
    """Loads prediction and ground truth NIfTI images, ensures alignment, uses float32."""
    pred_nii = nib.load(str(pred_path))
    gt_nii = nib.load(str(gt_path))
    pred = pred_nii.get_fdata().astype(np.float32)
    gt = gt_nii.get_fdata().astype(np.float32)
    if pred.ndim == 4:
        pred = pred[1] if pred.shape[0] == 2 else pred[0]
    if pred.shape != gt.shape:
        if pred.shape[::-1] == gt.shape:
            pred = np.transpose(pred, (2, 1, 0))
        else:
            raise ValueError(f"Shape mismatch: pred {pred.shape}, gt {gt.shape}")
    return pred, gt, pred_nii.header.get_zooms()[:3]


# --- Core Calculation Function for a Single Patient ---

def calculate_metrics_for_volume_percentiles(
        pred_prob: np.ndarray,
        gt_binary: np.ndarray,
        top_uncertain_percentages: list
) -> list[dict]:
    """
    Calculates thresholds and metrics for specified top uncertain volume percentages.

    Args:
        pred_prob: The model's probabilistic prediction volume.
        gt_binary: The ground truth binary volume (0 or 1).
        top_uncertain_percentages: List of percentages (e.g., [1, 5, 10]).

    Returns:
        A list of dictionaries, each containing results for one percentage level.
    """
    patient_results = []

    try:
        # 1. Calculate Full Entropy Map
        p = np.clip(pred_prob, EPSILON, 1.0 - EPSILON)
        entropy_map = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
        entropy_map = np.nan_to_num(entropy_map)

        # Flatten entropy values for percentile calculation
        all_entropy_values = entropy_map.flatten()
        total_voxels = all_entropy_values.size

        # 2. Define TP/FP/FN/TN masks for the whole image
        pred_binary = (pred_prob >= 0.5).astype(bool)
        gt_binary_bool = (gt_binary >= 0.5).astype(bool)

        tp_mask = (pred_binary == 1) & (gt_binary_bool == 1)
        fp_mask = (pred_binary == 1) & (gt_binary_bool == 0)
        fn_mask = (pred_binary == 0) & (gt_binary_bool == 1)
        tn_mask = (pred_binary == 0) & (gt_binary_bool == 0)
        error_mask = fp_mask | fn_mask  # E = FP U FN

        size_E = np.sum(error_mask)
        size_TP = np.sum(tp_mask)
        size_TN = np.sum(tn_mask)
        size_FP = np.sum(fp_mask)
        size_FN = np.sum(fn_mask)

        # 3. Iterate through target percentages
        for top_perc in top_uncertain_percentages:
            if not (0 < top_perc <= 100):
                print(f"  [Warning] Skipping invalid percentage: {top_perc}")
                continue

            results = {
                "top_percent_uncertain": top_perc,
                "entropy_threshold": np.nan,
                "ueo_dice": 0.0,
                "tp_coverage": 0.0,
                "tn_coverage": 0.0,
                "fp_coverage": 0.0,
                "fn_coverage": 0.0,
                "size_U_voxels": 0,
                "intersection_UnE_voxels": 0,
            }

            # Calculate the percentile level needed to find the threshold
            percentile_level = 100.0 - top_perc
            entropy_threshold = np.percentile(all_entropy_values, percentile_level)
            results["entropy_threshold"] = entropy_threshold

            # Create uncertain mask U_tau based on this threshold
            uncertain_mask = entropy_map > entropy_threshold
            size_U = np.sum(uncertain_mask)
            results["size_U_voxels"] = size_U

            # Check actual percentage (due to discrete nature/ties in entropy values)
            actual_percent_uncertain = (size_U / total_voxels) * 100.0
            results["actual_percent_uncertain"] = actual_percent_uncertain

            # Calculate Intersection (Uncertain AND Error)
            intersection_UnE = np.sum(uncertain_mask & error_mask)
            results["intersection_UnE_voxels"] = intersection_UnE

            # Calculate UEO-Dice
            denominator_dice = size_U + size_E
            results["ueo_dice"] = (2.0 * intersection_UnE) / denominator_dice if denominator_dice > 0 else 0.0

            # Calculate Coverage for each category
            results["tp_coverage"] = np.sum(uncertain_mask & tp_mask) / size_TP if size_TP > 0 else 0.0
            results["tn_coverage"] = np.sum(uncertain_mask & tn_mask) / size_TN if size_TN > 0 else 0.0
            results["fp_coverage"] = np.sum(uncertain_mask & fp_mask) / size_FP if size_FP > 0 else 0.0
            results["fn_coverage"] = np.sum(uncertain_mask & fn_mask) / size_FN if size_FN > 0 else 0.0

            patient_results.append(results)

    except Exception as e:
        print(f"  [ERROR] during metric calculation for percentiles: {e}")
        traceback.print_exc(limit=1)
        # Append NaNs for this patient if calculation failed mid-way
        for top_perc in top_uncertain_percentages:
            if not any(pr['top_percent_uncertain'] == top_perc for pr in patient_results):
                patient_results.append({"top_percent_uncertain": top_perc})  # Add dict with at least the percent

    return patient_results


# --- MAIN ANALYSIS PIPELINE ---

def analyze_all_experiments(root_dir: Path, output_dir: Path, top_percentages: list):
    """
    Analyzes all experiments, calculating metrics at specified uncertainty volume percentiles.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    output_csv = output_dir / f"metrics_by_uncertain_volume_percent.csv"

    all_results = []
    # Could add resumability here if needed

    experiment_dirs = [d for d in sorted(root_dir.iterdir()) if d.is_dir() and not d.name.startswith(".")]

    for exp_dir in tqdm(experiment_dirs, desc="Experiments"):
        exp_name = exp_dir.name

        case_dirs = sorted(exp_dir.glob("AUTOMI_*"))
        if not case_dirs: continue

        for case_dir in tqdm(case_dirs, desc=f"Cases in {exp_name}", leave=False):
            case_name = case_dir.name
            try:
                pred_path = case_dir / "results_folder" / "mask_img.nii.gz"
                gt_path = case_dir / "results_folder" / "gt_img.nii.gz"

                if not (pred_path.exists() and gt_path.exists()): continue

                pred_data, gt_data, _ = load_and_align(pred_path, gt_path)

                # Calculate metrics for all percentiles for this patient
                percentile_metrics = calculate_metrics_for_volume_percentiles(
                    pred_prob=pred_data,
                    gt_binary=gt_data,
                    top_uncertain_percentages=top_percentages
                )

                # Add experiment/patient info to each result dict
                for metrics in percentile_metrics:
                    metrics["experiment"] = exp_name
                    metrics["patient"] = case_name
                    all_results.append(metrics)

                del pred_data, gt_data
                gc.collect()

            except Exception:
                print(f"\n     ❌ Error processing {exp_name}/{case_name}:")
                traceback.print_exc(limit=1)
                gc.collect()

    # Save all results to CSV
    if all_results:
        results_df = pd.DataFrame(all_results)
        # Reorder columns
        cols_order = ["experiment", "patient", "top_percent_uncertain", "actual_percent_uncertain",
                      "entropy_threshold", "ueo_dice",
                      "fp_coverage", "fn_coverage", "tp_coverage", "tn_coverage",
                      "intersection_UnE_voxels", "size_U_voxels", "size_E_voxels"]
        results_df = results_df[[col for col in cols_order if col in results_df.columns]]
        results_df.to_csv(output_csv, index=False, float_format='%.6f')
        print(f"\n📊 Analysis complete. Results saved to: {output_csv.resolve()}")
    else:
        print("\nℹ️ No results generated.")


# --- MAIN EXECUTION BLOCK ---

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Analyze UEO-Dice and coverage metrics based on top X% uncertain volume (using entropy)."
    )
    parser.add_argument(
        "-i", "--input_dir", type=str, required=True,
        help="Root directory containing all experiment folders."
    )
    parser.add_argument(
        "-o", "--output_dir", type=str, required=True,
        help="Directory to save the resulting analysis CSV file."
    )
    parser.add_argument(
        "--top_percentages", type=float, nargs='+', default=[1.0, 5.0, 10.0, 20.0, 30.0, 50.0],
        help="Space-separated list of top uncertainty percentages (of total volume) to analyze (e.g., 1 5 10 20)."
    )
    args = parser.parse_args()

    # Make sure percentages are valid
    valid_percentages = [p for p in args.top_percentages if 0 < p <= 100]
    if len(valid_percentages) != len(args.top_percentages):
        print(f"Warning: Invalid percentages removed. Using: {valid_percentages}")

    if not valid_percentages:
        print("Error: No valid percentages provided.")
        exit(1)

    analyze_all_experiments(
        root_dir=Path(args.input_dir),
        output_dir=Path(args.output_dir),
        top_percentages=valid_percentages
    )