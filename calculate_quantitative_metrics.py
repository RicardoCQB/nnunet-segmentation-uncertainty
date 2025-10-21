# calculate_quantitative_metrics.py

import os
import argparse
from pathlib import Path
import traceback

import numpy as np
import pandas as pd
import nibabel as nib
from scipy.ndimage import distance_transform_edt
import matplotlib.pyplot as plt


# --- HELPER FUNCTIONS ---

def load_and_align(pred_path: Path, gt_path: Path) -> tuple[np.ndarray, np.ndarray, tuple]:
    """
    Loads prediction and ground truth NIfTI images and ensures they are aligned.

    Args:
        pred_path: Path to the predicted NIfTI file.
        gt_path: Path to the ground truth NIfTI file.

    Returns:
        A tuple containing: (prediction_array, ground_truth_array, voxel_spacing).
    """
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


# --- METRIC CALCULATION FUNCTIONS ---

def calculate_dice_score(pred: np.ndarray, gt: np.ndarray, threshold: float = 0.5) -> float:
    """Computes the Dice Similarity Coefficient."""
    pred_bin = (pred >= threshold).astype(np.uint8)
    gt_bin = (gt >= 0.5).astype(np.uint8)
    intersection = np.sum(pred_bin * gt_bin)
    union = np.sum(pred_bin) + np.sum(gt_bin)
    return 2.0 * intersection / union if union > 0 else 0.0


def calculate_brier_score(pred: np.ndarray, gt: np.ndarray, voxel_sizes: tuple, dist_max_mm: float = 30) -> float:
    """Computes the Brier Score within a specified distance from the ground truth."""
    pred = np.clip(pred, 0.0, 1.0)
    gt_bin = (gt >= 0.5).astype(np.float32)

    dist_map_mm = distance_transform_edt(gt_bin == 0, sampling=voxel_sizes)
    mask = dist_map_mm <= dist_max_mm

    return np.mean((pred[mask] - gt_bin[mask]) ** 2)


def calculate_ece(pred: np.ndarray, gt: np.ndarray, voxel_sizes: tuple, dist_max_mm: float = 30,
                  n_bins: int = 20) -> float:
    """Computes the Expected Calibration Error within a specified distance from the GT."""
    gt_bin = (gt >= 0.5).astype(np.float32)
    dist_map_mm = distance_transform_edt(gt_bin == 0, sampling=voxel_sizes)
    roi_mask = dist_map_mm <= dist_max_mm

    probs = pred[roi_mask]
    gts = gt_bin[roi_mask]

    if probs.size == 0:
        return 0.0

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        in_bin = (probs > bin_edges[i]) & (probs <= bin_edges[i + 1])
        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(gts[in_bin])
            confidence_in_bin = np.mean(probs[in_bin])
            ece += np.abs(accuracy_in_bin - confidence_in_bin) * prop_in_bin

    return ece


def calculate_ueo(pred: np.ndarray, gt: np.ndarray, uncertainty_threshold: float = 0.3) -> float:
    """
    Compute the Uncertainty-Error Overlap (UEO) score using the Dice coefficient.
    """
    uncertainty_map = 1.0 - pred
    error_mask = (np.round(pred) != np.round(gt)).astype(bool)
    uncertain_mask = uncertainty_map > uncertainty_threshold

    intersection = np.sum(uncertain_mask & error_mask)
    size_U = np.sum(uncertain_mask)
    size_E = np.sum(error_mask)

    denominator = size_U + size_E
    return (2.0 * intersection) / denominator if denominator > 0 else 0.0


# --- MAIN ANALYSIS PIPELINE ---

def evaluate_all_experiments(root_dir: Path, output_dir: Path, thresholds: dict, ece_dist: float):
    """
    Evaluates all experiments in a root directory using per-experiment thresholds for UEO,
    saving results to CSV files. Resumes if summary file exists.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_file = output_dir / "summary_metrics.csv"

    if summary_file.exists():
        try:
            summary_df = pd.read_csv(summary_file)
            already_evaluated = set(summary_df["experiment"].dropna())
            print(f"📄 Resuming analysis. Found existing summary file with {len(already_evaluated)} experiments.")
        except pd.errors.EmptyDataError:
            print(f"⚠️ Found empty summary file at {summary_file}. Starting fresh.")
            summary_df = pd.DataFrame()
            already_evaluated = set()
        except Exception as e:
            print(f"❌ Error loading summary file {summary_file}: {e}. Starting fresh.")
            summary_df = pd.DataFrame()
            already_evaluated = set()
    else:
        summary_df = pd.DataFrame()
        already_evaluated = set()

    new_results = []
    for exp_dir in sorted(root_dir.iterdir()):
        if not exp_dir.is_dir() or exp_dir.name.startswith(".") or exp_dir.name in already_evaluated:
            if exp_dir.name in already_evaluated:
                 print(f"✅ Skipping experiment '{exp_dir.name}' (already in summary).")
            continue

        print(f"\n📂 Evaluating experiment: {exp_dir.name}")

        ueo_threshold_for_exp = thresholds.get(exp_dir.name)
        if ueo_threshold_for_exp is None:
            print(f"  [WARNING] No optimal threshold found for '{exp_dir.name}'. Using default of 0.3.")
            ueo_threshold_for_exp = 0.3
        else:
            print(f"  -> Using optimal UEO threshold for '{exp_dir.name}': {ueo_threshold_for_exp:.4f}")

        patient_metrics = []
        for case_dir in sorted(exp_dir.glob("AUTOMI_*")):
            print(f"  -> Case: {case_dir.name}") # Optional: uncomment for more verbose output
            try:
                pred_path = case_dir / "results_folder" / "mask_img.nii.gz"
                gt_path = case_dir / "results_folder" / "gt_img.nii.gz"

                if not (pred_path.exists() and gt_path.exists()):
                    print(f"     [SKIP] Missing prediction or ground truth file.")
                    continue

                pred, gt, voxel_sizes = load_and_align(pred_path, gt_path)

                patient_metrics.append({
                    "patient": case_dir.name,
                    "dice": calculate_dice_score(pred, gt),
                    "ece": calculate_ece(pred, gt, voxel_sizes, dist_max_mm=ece_dist),
                    "brier_score": calculate_brier_score(pred, gt, voxel_sizes, dist_max_mm=ece_dist),
                    "ueo": calculate_ueo(pred, gt, uncertainty_threshold=ueo_threshold_for_exp),
                })
            except Exception:
                print(f"     ❌ Error processing {case_dir.name}:")
                traceback.print_exc(limit=1)

        if not patient_metrics:
            print(f"  [INFO] No valid cases found or processed for experiment '{exp_dir.name}'.")
            continue

        df_exp = pd.DataFrame(patient_metrics)
        exp_csv_path = output_dir / f"{exp_dir.name}_metrics.csv"
        df_exp.to_csv(exp_csv_path, index=False)
        print(f"   -> Saved detailed metrics for '{exp_dir.name}' to {exp_csv_path.name}")

        new_results.append({
            "experiment": exp_dir.name,
            "dice_mean": df_exp["dice"].mean(), "dice_std": df_exp["dice"].std(),
            "ece_mean": df_exp["ece"].mean(), "ece_std": df_exp["ece"].std(),
            "brier_score_mean": df_exp["brier_score"].mean(), "brier_score_std": df_exp["brier_score"].std(),
            "ueo_mean": df_exp["ueo"].mean(), "ueo_std": df_exp["ueo"].std(),
        })

    if new_results:
        summary_df = pd.concat([summary_df, pd.DataFrame(new_results)], ignore_index=True)
        summary_df.to_csv(summary_file, index=False)
        print(f"\n📊 Updated summary file saved to: {summary_file.resolve()}")
    else:
        print("\nℹ️ No new experiments were evaluated.")

    return summary_df

# --- MAIN EXECUTION BLOCK ---

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run quantitative evaluation for segmentation uncertainty experiments."
    )
    parser.add_argument(
        "-i", "--input_dir", type=str, required=True,
        help="Root directory containing all experiment folders."
    )
    parser.add_argument(
        "-o", "--output_dir", type=str, required=True,
        help="Directory to save the resulting summary metrics files."
    )
    # --- MODIFICATION: Add argument for the thresholds CSV file ---
    parser.add_argument(
        "--thresholds_csv", type=str, required=True,
        help="Path to the CSV file containing optimal thresholds for each experiment."
    )
    parser.add_argument(
        "--distance_limit", type=int, default=30,
        help="Max distance in mm from GT for ECE and Brier score calculation."
    )
    args = parser.parse_args()

    # --- MODIFICATION: Load the thresholds from the specified CSV file ---
    try:
        thresholds_df = pd.read_csv(args.thresholds_csv)
        threshold_dict = pd.Series(thresholds_df.optimal_threshold.values, index=thresholds_df.experiment).to_dict()
        print(f"✅ Successfully loaded thresholds for {len(threshold_dict)} experiments from '{args.thresholds_csv}'.")
    except FileNotFoundError:
        print(f"❌ ERROR: Thresholds file not found at '{args.thresholds_csv}'. Please provide a valid path.")
        exit()

    evaluate_all_experiments(
        root_dir=Path(args.input_dir),
        output_dir=Path(args.output_dir),
        thresholds=threshold_dict,
        ece_dist=args.distance_limit
    )