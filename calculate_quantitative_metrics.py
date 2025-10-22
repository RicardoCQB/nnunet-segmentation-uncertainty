# calculate_quantitative_metrics.py

import os
import argparse
from pathlib import Path
import traceback

import numpy as np
import pandas as pd
import nibabel as nib
from scipy.ndimage import distance_transform_edt
# import matplotlib.pyplot as plt # Not needed for calculations
EPSILON = 1e-8
# --- HELPER FUNCTIONS ---

def load_and_align(pred_path: Path, gt_path: Path) -> tuple[np.ndarray, np.ndarray, tuple]:
    """Loads prediction and ground truth NIfTI images and ensures they are aligned."""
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
    if not np.any(mask): return np.nan
    return np.mean((pred[mask] - gt_bin[mask]) ** 2)

def calculate_ece(pred: np.ndarray, gt: np.ndarray, voxel_sizes: tuple, dist_max_mm: float = 30, n_bins: int = 20) -> float:
    """Computes the Expected Calibration Error within a specified distance from the GT."""
    gt_bin = (gt >= 0.5).astype(np.float32)
    dist_map_mm = distance_transform_edt(gt_bin == 0, sampling=voxel_sizes)
    roi_mask = dist_map_mm <= dist_max_mm
    probs = pred[roi_mask]
    gts = gt_bin[roi_mask]
    if probs.size == 0: return 0.0
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        in_bin = (probs > bin_edges[i]) & (probs <= bin_edges[i+1])
        if i == n_bins - 1: in_bin = (probs > bin_edges[i]) & (probs <= bin_edges[i+1] + 1e-8)
        prop_in_bin = np.mean(in_bin)
        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(gts[in_bin])
            confidence_in_bin = np.mean(probs[in_bin])
            ece += np.abs(accuracy_in_bin - confidence_in_bin) * prop_in_bin
    return ece

def calculate_ueo_dice(pred: np.ndarray, gt: np.ndarray, uncertainty_threshold: float = 0.3) -> float:
    """Compute the Uncertainty-Error Overlap (UEO) score using Dice, based on entropy."""
    p = np.clip(pred, EPSILON, 1.0 - EPSILON) # Clip to avoid log(0) issues
    entropy_map = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    entropy_map = np.nan_to_num(entropy_map) # Handle any potential NaNs

    error_mask = (np.round(pred) != np.round(gt)).astype(bool)
    uncertain_mask = entropy_map > uncertainty_threshold

    intersection = np.sum(uncertain_mask & error_mask)
    size_U = np.sum(uncertain_mask)
    size_E = np.sum(error_mask)
    denominator = size_U + size_E
    return (2.0 * intersection) / denominator if denominator > 0 else 0.0

def calculate_ueo_recall(pred: np.ndarray, gt: np.ndarray, uncertainty_threshold: float = 0.3) -> float:
    """Compute the Uncertainty-Error Recall (UE-Recall), based on entropy."""
    p = np.clip(pred, EPSILON, 1.0 - EPSILON)
    entropy_map = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    entropy_map = np.nan_to_num(entropy_map)

    error_mask = (np.round(pred) != np.round(gt)).astype(bool)
    uncertain_mask = entropy_map > uncertainty_threshold

    intersection = np.sum(uncertain_mask & error_mask)
    total_errors = np.sum(error_mask)
    return intersection / total_errors if total_errors > 0 else 0.0

def evaluate_all_experiments(root_dir: Path, output_dir: Path, thresholds_input: [dict, float], ece_dist: float, threshold_mode: str):
    """
    Evaluates experiments using either experiment-specific or fixed thresholds,
    calculating both Dice-based UEO and Recall-based UE-Recall.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_filename = f"summary_metrics_{threshold_mode}"
    if isinstance(thresholds_input, float):
        summary_filename += f"_{thresholds_input:.2f}"
    summary_file = output_dir / f"{summary_filename}.csv"

    # Load existing summary file if it exists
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

        # Determine UEO threshold for this experiment
        if isinstance(thresholds_input, dict):
            ueo_threshold_for_exp = thresholds_input.get(exp_dir.name)
            if ueo_threshold_for_exp is None:
                print(f"  [WARNING] No optimal threshold found for '{exp_dir.name}' in CSV. Using default of 0.3.")
                ueo_threshold_for_exp = 0.3
            else:
                print(f"  -> Using optimal uncertainty threshold: {ueo_threshold_for_exp:.4f}")
        else:
            ueo_threshold_for_exp = thresholds_input
            print(f"  -> Using fixed uncertainty threshold: {ueo_threshold_for_exp:.4f}")

        patient_metrics = []
        for case_dir in sorted(exp_dir.glob("AUTOMI_*")):
            try:
                pred_path = case_dir / "results_folder" / "mask_img.nii.gz"
                gt_path = case_dir / "results_folder" / "gt_img.nii.gz"

                if not (pred_path.exists() and gt_path.exists()): continue

                pred, gt, voxel_sizes = load_and_align(pred_path, gt_path)

                # --- MODIFICATION: Calculate both UEO metrics ---
                ueo_d = calculate_ueo_dice(pred, gt, uncertainty_threshold=ueo_threshold_for_exp)
                ueo_r = calculate_ueo_recall(pred, gt, uncertainty_threshold=ueo_threshold_for_exp)

                patient_metrics.append({
                    "patient": case_dir.name,
                    "dice": calculate_dice_score(pred, gt),
                    "ece": calculate_ece(pred, gt, voxel_sizes, dist_max_mm=ece_dist),
                    "brier_score": calculate_brier_score(pred, gt, voxel_sizes, dist_max_mm=ece_dist),
                    "ueo_dice": ueo_d,
                    "ueo_recall": ueo_r,
                })
            except Exception:
                print(f"     ❌ Error processing {case_dir.name}:")
                traceback.print_exc(limit=1)

        if not patient_metrics:
            print(f"  [INFO] No valid cases found or processed for experiment '{exp_dir.name}'.")
            continue

        df_exp = pd.DataFrame(patient_metrics)
        exp_csv_filename = f"{exp_dir.name}_metrics_{threshold_mode}"
        if isinstance(thresholds_input, float):
             exp_csv_filename += f"_{thresholds_input:.2f}"
        exp_csv_path = output_dir / f"{exp_csv_filename}.csv"
        df_exp.to_csv(exp_csv_path, index=False)
        print(f"   -> Saved detailed metrics for '{exp_dir.name}' to {exp_csv_path.name}")

        # --- MODIFICATION: Aggregate stats for both UEO metrics ---
        new_results.append({
            "experiment": exp_dir.name,
            "dice_mean": df_exp["dice"].mean(), "dice_std": df_exp["dice"].std(),
            "ece_mean": df_exp["ece"].mean(), "ece_std": df_exp["ece"].std(),
            "brier_score_mean": df_exp["brier_score"].mean(), "brier_score_std": df_exp["brier_score"].std(),
            "ueo_dice_mean": df_exp["ueo_dice"].mean(), "ueo_dice_std": df_exp["ueo_dice"].std(),
            "ueo_recall_mean": df_exp["ueo_recall"].mean(), "ueo_recall_std": df_exp["ueo_recall"].std(),
        })

    if new_results:
        # Ensure consistent column order
        cols = ["experiment",
                "dice_mean", "dice_std",
                "ece_mean", "ece_std",
                "brier_score_mean", "brier_score_std",
                "ueo_dice_mean", "ueo_dice_std",
                "ueo_recall_mean", "ueo_recall_std"]
        new_df = pd.DataFrame(new_results)
        # Add missing columns if loading an old summary file
        for col in cols:
            if col not in summary_df.columns:
                 summary_df[col] = pd.NA
        summary_df = pd.concat([summary_df, new_df], ignore_index=True)
        # Reorder columns to the defined order
        summary_df = summary_df[cols]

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
    parser.add_argument(
        "--thresholds_csv", type=str, default=None,
        help="Optional: Path to CSV with optimal thresholds per experiment."
    )
    parser.add_argument(
        "--fixed_ueo_threshold", type=float, default=None,
        help="Optional: Use this fixed threshold for UEO/UE-Recall (overrides --thresholds_csv)."
    )
    parser.add_argument(
        "--distance_limit", type=int, default=30,
        help="Max distance in mm from GT for ECE and Brier score calculation."
    )
    args = parser.parse_args()

    thresholds_data = None
    threshold_mode_name = "unknown"

    if args.fixed_ueo_threshold is not None:
        thresholds_data = args.fixed_ueo_threshold
        threshold_mode_name = "fixed"
        print(f"🔧 Using fixed uncertainty threshold: {thresholds_data}")
        if args.thresholds_csv:
            print(f"   (Ignoring --thresholds_csv argument: {args.thresholds_csv})")
    elif args.thresholds_csv is not None:
        try:
            thresholds_df = pd.read_csv(args.thresholds_csv)
            if 'experiment' not in thresholds_df.columns or 'optimal_threshold' not in thresholds_df.columns:
                 raise ValueError("CSV file must contain 'experiment' and 'optimal_threshold' columns.")
            thresholds_data = pd.Series(thresholds_df.optimal_threshold.values, index=thresholds_df.experiment).to_dict()
            threshold_mode_name = "optimal"
            print(f"✅ Successfully loaded optimal thresholds for {len(thresholds_data)} experiments from '{args.thresholds_csv}'.")
        except FileNotFoundError:
            print(f"❌ ERROR: Thresholds file not found at '{args.thresholds_csv}'. Please provide a valid path or use --fixed_ueo_threshold.")
            exit(1)
        except ValueError as ve:
             print(f"❌ ERROR: Problem parsing thresholds file '{args.thresholds_csv}': {ve}")
             exit(1)
        except Exception as e:
            print(f"❌ ERROR: Could not load or parse thresholds file '{args.thresholds_csv}': {e}")
            exit(1)
    else:
        parser.error("You must provide either --thresholds_csv or --fixed_ueo_threshold.")

    evaluate_all_experiments(
        root_dir=Path(args.input_dir),
        output_dir=Path(args.output_dir),
        thresholds_input=thresholds_data,
        ece_dist=args.distance_limit,
        threshold_mode=threshold_mode_name
    )