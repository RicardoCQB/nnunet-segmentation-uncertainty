# compute_thresholds.py

import os
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import nibabel as nib
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.ndimage import distance_transform_edt
from tqdm import tqdm # <--- Import tqdm

# --- Constants ---
EPSILON = 1e-8  # Small value to prevent log(0) errors


# --- Utility Functions ---

def load_and_align(pred_path, gt_path):
    """
    Load prediction and ground truth NIfTI images and ensure they are aligned.
    """
    pred_nii = nib.load(pred_path)
    gt_nii = nib.load(gt_path)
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


def collect_uncertainty_histograms(experiments_root, max_distance_mm=15, n_bins=200):
    """
    Iterate through all experiments and patients to collect uncertainty histograms for TP, FP, FN, and TN voxels.
    This is the main data collection function.
    """
    experiments_root = Path(experiments_root)
    bins = np.linspace(0, 1, n_bins + 1)
    all_hists = {}

    for exp_dir in sorted(experiments_root.iterdir()):
        if not exp_dir.is_dir() or exp_dir.name.startswith("."):
            continue

        print(f"\n--- Processing Experiment: {exp_dir.name} ---")
        all_hists[exp_dir.name] = {}

        for case_dir in sorted(exp_dir.glob("AUTOMI_*")):
            try:
                pred_path = case_dir / "results_folder" / "mask_img.nii.gz"
                gt_path = case_dir / "results_folder" / "gt_img.nii.gz"

                if not (pred_path.exists() and gt_path.exists()):
                    continue

                print(f"  -> Processing Patient: {case_dir.name}")
                pred, gt, voxel_size = load_and_align(pred_path, gt_path)

                pred_bin = (pred >= 0.5).astype(np.uint8)
                gt_bin = (gt >= 0.5).astype(np.uint8)

                uncertainty = -(pred * np.log2(pred + EPSILON) + (1 - pred) * np.log2(1 - pred + EPSILON))
                uncertainty = np.nan_to_num(uncertainty)

                dist_map_mm = distance_transform_edt(gt_bin == 0, sampling=voxel_size)
                roi_mask = dist_map_mm <= max_distance_mm

                masks = {
                    "TP": (pred_bin == 1) & (gt_bin == 1) & roi_mask,
                    "FP": (pred_bin == 1) & (gt_bin == 0) & roi_mask,
                    "FN": (pred_bin == 0) & (gt_bin == 1) & roi_mask,
                    "TN": (pred_bin == 0) & (gt_bin == 0) & roi_mask,
                }

                patient_hists = {}
                for key, mask in masks.items():
                    hist, _ = np.histogram(uncertainty[mask], bins=bins)
                    patient_hists[key] = hist

                all_hists[exp_dir.name][case_dir.name] = patient_hists

            except Exception as e:
                print(f"  [ERROR] Failed to process {case_dir.name}: {e}")

    return all_hists


# --- Scoring and Optimization Functions ---

def find_optimal_threshold_by_score(histograms, thresholds):
    """
    Finds the optimal threshold by maximizing the score: (FP+FN) - (TP+TN).
    """
    curves = {}
    for key, hist in histograms.items():
        cum_counts = np.cumsum(hist[::-1])[::-1]
        total_voxels = cum_counts[0] if cum_counts.size > 0 and cum_counts[0] > 0 else 1
        curves[key] = cum_counts / total_voxels

    score = (curves.get("FP", 0) + curves.get("FN", 0)) - \
            (curves.get("TP", 0) + curves.get("TN", 0))

    best_idx = np.argmax(score)
    return thresholds[best_idx], score[best_idx], curves


def find_optimal_threshold_by_ueo(histograms, thresholds):
    """
    Finds the optimal threshold by maximizing the Dice-based Uncertainty-Error Overlap (UEO).
    UEO_Dice = 2 * |Uncertain & Error| / (|Uncertain| + |Error|)
    """
    # Get histograms for all categories, defaulting to zero if a category is missing
    tp_hist = histograms.get("TP", np.zeros_like(thresholds, dtype=np.int64))
    fp_hist = histograms.get("FP", np.zeros_like(thresholds, dtype=np.int64))
    fn_hist = histograms.get("FN", np.zeros_like(thresholds, dtype=np.int64))
    tn_hist = histograms.get("TN", np.zeros_like(thresholds, dtype=np.int64))

    # Calculate total number of errors (constant across thresholds)
    total_errors_E = np.sum(fp_hist) + np.sum(fn_hist)

    # If there are no errors, UEO is undefined or trivially 0. Return early.
    if total_errors_E == 0:
        # print("  [Info] No error voxels found. UEO score is 0.")
        return thresholds[0], 0.0, {"UEO_Dice": np.zeros_like(thresholds)}

    # Calculate cumulative counts for each category (from right-to-left)
    # This gives the count of voxels in each category with uncertainty > threshold
    tp_above_thresh = np.cumsum(tp_hist[::-1])[::-1]
    fp_above_thresh = np.cumsum(fp_hist[::-1])[::-1]
    fn_above_thresh = np.cumsum(fn_hist[::-1])[::-1]
    tn_above_thresh = np.cumsum(tn_hist[::-1])[::-1]

    # Calculate the components for Dice-based UEO for each threshold
    intersection_UnE = fp_above_thresh + fn_above_thresh # |U_tau intersect E|
    size_U = tp_above_thresh + fp_above_thresh + fn_above_thresh + tn_above_thresh # |U_tau|
    size_E = total_errors_E # |E| (constant)

    # Calculate UEO_Dice curve - handle division by zero if |U|+|E| is zero
    denominator = size_U + size_E
    ueo_dice_curve = np.zeros_like(thresholds, dtype=float)
    valid_denom = denominator > 0
    ueo_dice_curve[valid_denom] = (2.0 * intersection_UnE[valid_denom]) / denominator[valid_denom]

    # Find the threshold that maximizes the UEO_Dice score
    best_idx = np.argmax(ueo_dice_curve)
    best_threshold = thresholds[best_idx]
    max_ueo_dice_score = ueo_dice_curve[best_idx]

    # Return the best threshold, max score, and the calculated curve
    # Note: Returning the curve itself might be useful for plotting/analysis
    return best_threshold, max_ueo_dice_score, {"UEO_Dice": ueo_dice_curve}

# --- Analysis Orchestration ---

def analyze_experiment_level_thresholds(all_hists, output_dir, score_type='score', n_bins=200):
    """
    Analyzes histograms, finds optimal threshold per experiment, saves plots incrementally.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    bins = np.linspace(0, 1, n_bins + 1)
    thresholds = (bins[:-1] + bins[1:]) / 2
    results = []
    csv_path = output_dir / f"optimal_experiment_thresholds_{score_type}.csv"
    scoring_function = find_optimal_threshold_by_ueo if score_type == 'ueo' else find_optimal_threshold_by_score

    # --- WRAP LOOP WITH TQDM ---
    # The items() method gives (key, value) pairs to iterate over
    # desc provides a label for the progress bar
    experiment_items = list(all_hists.items()) # Convert to list for tqdm to know the total
    for exp_name, patient_data in tqdm(experiment_items, desc="Analyzing Experiments"):
    # --- END WRAP ---
        # print(f"-> Analyzing experiment: {exp_name}") # tqdm provides progress

        # Check if patient_data is empty (no valid cases found during collection)
        if not patient_data:
            print(f"\n[Warning] No patient data collected for {exp_name}. Skipping analysis.")
            continue

        exp_hists = {"TP": np.zeros(n_bins, dtype=np.int64), "FP": np.zeros(n_bins, dtype=np.int64),
                     "FN": np.zeros(n_bins, dtype=np.int64), "TN": np.zeros(n_bins, dtype=np.int64)}
        for patient_hists in patient_data.values():
            for key in exp_hists:
                # Ensure patient_hists exists and is not empty before accessing
                if patient_hists and key in patient_hists:
                    exp_hists[key] += patient_hists[key]

        # Check if all histograms summed to zero (e.g., no voxels in ROI)
        if all(np.sum(h) == 0 for h in exp_hists.values()):
             print(f"\n[Warning] All histograms are zero for {exp_name}. Skipping threshold calculation.")
             results.append({
                 "experiment": exp_name,
                 "optimal_threshold": np.nan, # Indicate failure
                 f"max_{score_type}_score": np.nan,
             })
             # Save intermediate result even on failure
             df = pd.DataFrame(results)
             df.to_csv(csv_path, index=False)
             continue # Skip plotting


        best_threshold, best_score, curves = scoring_function(exp_hists, thresholds)
        results.append({
            "experiment": exp_name,
            "optimal_threshold": best_threshold,
            f"max_{score_type}_score": best_score,
        })

        # --- Plotting (Already Incremental) ---
        plt.figure(figsize=(12, 7))
        plot_key = 'UEO_Dice' if score_type == 'ueo' else 'TP' # Key to check if curves exist
        if plot_key in curves: # Check if curves were successfully calculated
            if score_type == 'ueo':
                plt.plot(thresholds, curves['UEO_Dice'], label='UEO Score (Dice)', color='purple')
                plt.title(f"UEO-Dice vs. Uncertainty Threshold - {exp_name}")
                plt.ylabel("Uncertainty-Error Overlap (UEO-Dice)")
            else: # score_type == 'score'
                plt.plot(thresholds, curves.get('TP', np.zeros_like(thresholds)), label='True Positives (TP)', color='green')
                plt.plot(thresholds, curves.get('FP', np.zeros_like(thresholds)), label='False Positives (FP)', color='red')
                plt.plot(thresholds, curves.get('FN', np.zeros_like(thresholds)), label='False Negatives (FN)', color='orange')
                plt.plot(thresholds, curves.get('TN', np.zeros_like(thresholds)), label='True Negatives (TN)', color='blue')
                plt.title(f"Uncertainty Coverage Curves (Score Method) - {exp_name}")
                plt.ylabel("Fraction of Voxels Above Threshold")

            plt.axvline(best_threshold, color='black', linestyle='--', label=f'Optimal Threshold: {best_threshold:.3f}')
            plt.xlabel("Uncertainty (Entropy) Threshold")
            plt.grid(True, linestyle='--', alpha=0.6)
            plt.legend()
            plt.tight_layout()
            plot_path = output_dir / f"{exp_name}_threshold_plot_{score_type}.png"
            plt.savefig(plot_path)
            plt.close()
            # print(f"   Plot saved to: {plot_path}") # Optional verbose output
        else:
             print(f"\n[Warning] Could not generate plot for {exp_name} due to missing curve data.")


        # Incremental Save to CSV (Already Incremental)
        df = pd.DataFrame(results)
        df.to_csv(csv_path, index=False)
        # print(f"   Results for {len(results)} experiment(s) saved to {csv_path.name}") # Optional verbose output

    print(f"\n✅ Per-experiment analysis complete. Final results saved in {output_dir}")
    return df


# --- Main Execution ---
# (main function remains the same, calls the modified analyze function)
def main():
    parser = argparse.ArgumentParser(
        description="Compute optimal uncertainty thresholds from nnU-Net experiment results.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    # ... (arguments remain the same) ...
    parser.add_argument("-i", "--input_dir", type=str, required=True, help="Root directory for experiment folders.")
    parser.add_argument("-o", "--output_dir", type=str, required=True, help="Directory to save analysis results.")
    parser.add_argument("--dist", type=int, default=15, help="Max distance in mm from GT for voxel analysis.")
    parser.add_argument( "--score_type", type=str, default='score', choices=['score', 'ueo'], help="The scoring method.")
    args = parser.parse_args()

    # Data collection
    all_histograms = collect_uncertainty_histograms(
        experiments_root=args.input_dir,
        max_distance_mm=args.dist
    )
    if not all_histograms:
        print("\nNo histograms collected. Exiting.")
        return

    # Analysis with progress bar
    analysis_output_dir = Path(args.output_dir) / args.score_type
    analyze_experiment_level_thresholds(
        all_hists=all_histograms,
        output_dir=analysis_output_dir,
        score_type=args.score_type
    )

if __name__ == '__main__':
    main()