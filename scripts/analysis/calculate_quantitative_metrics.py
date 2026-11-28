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

def calculate_brier_score(
    pred: np.ndarray,
    gt: np.ndarray,
    voxel_sizes: tuple,
    use_roi: bool = True, # New: Flag to enable/disable ROI
    dist_max_mm: float = 30,
    distance_reference: str = 'pred' # New: 'pred' or 'gt'
) -> float:
    """
    Computes the Brier Score. Can be calculated over the whole image or within an ROI
    defined by distance from either the prediction or ground truth.
    """
    pred = np.clip(pred, 0.0, 1.0)
    gt_bin = (gt >= 0.5).astype(np.float32)

    if use_roi:
        if distance_reference == 'pred':
            # Calculate distance from the prediction boundary
            pred_bin = (pred >= 0.5).astype(np.uint8)
            # Distance transform needs input where non-boundary is 0
            dist_map_mm = distance_transform_edt(pred_bin == 0, sampling=voxel_sizes)
        elif distance_reference == 'gt':
            # Calculate distance from the ground truth boundary
            dist_map_mm = distance_transform_edt(gt_bin == 0, sampling=voxel_sizes)
        elif distance_reference == 'both':
            # Calculate distance from both prediction and ground truth boundaries, take min
            pred_bin = (pred >= 0.5).astype(np.uint8)
            dist_map_pred = distance_transform_edt(pred_bin == 0, sampling=voxel_sizes)
            dist_map_gt = distance_transform_edt(gt_bin == 0, sampling=voxel_sizes)
            dist_map_mm = np.minimum(dist_map_pred, dist_map_gt)
        else:
            raise ValueError("distance_reference must be 'pred' or 'gt'")

        mask = dist_map_mm <= dist_max_mm
        if not np.any(mask):
            print("  [Warning] Brier score ROI is empty. Returning NaN.")
            return np.nan
        # Apply mask
        pred_masked = pred[mask]
        gt_masked = gt_bin[mask]
    else:
        # Use the whole image
        pred_masked = pred.flatten()
        gt_masked = gt_bin.flatten()
        if pred_masked.size == 0: # Should not happen with whole image unless input is empty
             print("  [Warning] Brier score input arrays are empty. Returning NaN.")
             return np.nan

    return np.mean((pred_masked - gt_masked) ** 2)


def calculate_ece(
    pred: np.ndarray,
    gt: np.ndarray,
    voxel_sizes: tuple,
    use_roi: bool = True, # New: Flag to enable/disable ROI
    dist_max_mm: float = 30,
    distance_reference: str = 'pred', # New: 'pred' or 'gt'
    n_bins: int = 20
) -> float:
    """
    Computes the Expected Calibration Error. Can be calculated over the whole image or within an ROI
    defined by distance from either the prediction or ground truth.
    """
    gt_bin = (gt >= 0.5).astype(np.float32)
    pred_bin = (pred >= 0.5).astype(np.uint8)

    if use_roi:
        if distance_reference == 'pred':
            dist_map_mm = distance_transform_edt(pred_bin == 0, sampling=voxel_sizes)
        elif distance_reference == 'gt':
            dist_map_mm = distance_transform_edt(gt_bin == 0, sampling=voxel_sizes)
        elif distance_reference == 'both':
            # Calculate distance from both prediction and ground truth boundaries, take min
            dist_map_pred = distance_transform_edt(pred_bin == 0, sampling=voxel_sizes)
            dist_map_gt = distance_transform_edt(gt_bin == 0, sampling=voxel_sizes)
            dist_map_mm = np.minimum(dist_map_pred, dist_map_gt)
        else:
            raise ValueError("distance_reference must be 'pred' or 'gt'")

        roi_mask = dist_map_mm <= dist_max_mm
        # Apply mask
        probs = pred[roi_mask]
        gts = gt_bin[roi_mask]
    else:
        # Use the whole image
        probs = pred.flatten()
        gts = gt_bin.flatten()

    if probs.size == 0:
        # print("  [Warning] ECE ROI/Image is empty. Returning 0.0.") # ECE is 0 if no samples
        return 0.0

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total_samples = probs.size

    for i in range(n_bins):
        # Define bin range correctly, making sure last bin includes 1.0
        bin_lower = bin_edges[i]
        bin_upper = bin_edges[i+1]
        in_bin = (probs > bin_lower) & (probs <= bin_upper)
        if i == n_bins - 1: # Last bin includes 1.0 exactly
             in_bin = (probs > bin_lower) & (probs <= bin_upper + 1e-8)

        bin_count = np.sum(in_bin)
        if bin_count > 0:
            accuracy_in_bin = np.mean(gts[in_bin])
            confidence_in_bin = np.mean(probs[in_bin])
            ece += np.abs(accuracy_in_bin - confidence_in_bin) * (bin_count / total_samples) # Use fraction of total samples directly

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

def evaluate_all_experiments(
    root_dir: Path,
    output_dir: Path,
    thresholds_input: [dict, float],
    distance_limit: float, # Renamed from ece_dist for clarity
    threshold_mode: str,
    use_roi: bool, # New
    distance_reference: str # New
):
    """
    Evaluates experiments, calculating ECE/Brier over whole image or ROI (pred/gt based).
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Update filename generation ---
    roi_str = f"roi_{distance_reference}_{distance_limit}mm" if use_roi else "whole_image"
    thresh_str = f"thresh_{threshold_mode}"
    if isinstance(thresholds_input, float):
        thresh_str += f"_{thresholds_input:.2f}"
    summary_filename = f"summary_metrics_{roi_str}_{thresh_str}.csv"
    summary_file = output_dir / summary_filename
    # --- End filename update ---


    # (Loading/Resuming logic remains the same)
    if summary_file.exists():
        try:
            summary_df = pd.read_csv(summary_file)
            already_evaluated = set(summary_df["experiment"].dropna())
            print(f"📄 Resuming analysis ({roi_str}, {thresh_str}). Found {len(already_evaluated)} experiments.")
        except pd.errors.EmptyDataError: print(f"⚠️ Found empty summary file at {summary_file}. Starting fresh."); summary_df = pd.DataFrame(); already_evaluated = set()
        except Exception as e: print(f"❌ Error loading summary file {summary_file}: {e}. Starting fresh."); summary_df = pd.DataFrame(); already_evaluated = set()
    else: summary_df = pd.DataFrame(); already_evaluated = set()

    new_results = []
    for exp_dir in sorted(root_dir.iterdir()):
        if not exp_dir.is_dir() or exp_dir.name.startswith(".") or exp_dir.name in already_evaluated:
            if exp_dir.name in already_evaluated: print(f"✅ Skipping '{exp_dir.name}' (already in summary).")
            continue

        print(f"\n📂 Evaluating experiment: {exp_dir.name}")

        # (Threshold lookup remains the same)
        if isinstance(thresholds_input, dict):
            ueo_threshold_for_exp = thresholds_input.get(exp_dir.name, 0.3) # Default to 0.3 if not found
            if thresholds_input.get(exp_dir.name) is None: print(f"  [WARNING] No optimal threshold found for '{exp_dir.name}'. Using default 0.3.")
            else: print(f"  -> Using optimal uncertainty threshold: {ueo_threshold_for_exp:.4f}")
        else: ueo_threshold_for_exp = thresholds_input; print(f"  -> Using fixed uncertainty threshold: {ueo_threshold_for_exp:.4f}")

        patient_metrics = []
        for case_dir in sorted(exp_dir.glob("AUTOMI_*")):
            print(f"   - Processing case: {case_dir.name}")
            try:
                pred_path = case_dir / "results_folder" / "mask_img.nii.gz"
                gt_path = case_dir / "results_folder" / "gt_img.nii.gz"
                if not (pred_path.exists() and gt_path.exists()): continue

                pred, gt, voxel_sizes = load_and_align(pred_path, gt_path)

                # --- Pass new args to metric functions ---
                ece_val = calculate_ece(pred, gt, voxel_sizes, use_roi=use_roi, dist_max_mm=distance_limit, distance_reference=distance_reference)
                brier_val = calculate_brier_score(pred, gt, voxel_sizes, use_roi=use_roi, dist_max_mm=distance_limit, distance_reference=distance_reference)
                # --- End passing new args ---

                #ueo_d = calculate_ueo_dice(pred, gt, uncertainty_threshold=ueo_threshold_for_exp)
                #ueo_r = calculate_ueo_recall(pred, gt, uncertainty_threshold=ueo_threshold_for_exp)
                ueo_d = 0.0  # Placeholder
                ueo_r = 0.0  # Placeholder


                patient_metrics.append({
                    "patient": case_dir.name,
                    "dice": calculate_dice_score(pred, gt),
                    "ece": ece_val,
                    "brier_score": brier_val,
                    "ueo_dice": ueo_d,
                    "ueo_recall": ueo_r,
                })
            except Exception: print(f"     ❌ Error processing {case_dir.name}:"); traceback.print_exc(limit=1)

        if not patient_metrics: print(f"  [INFO] No valid cases found for '{exp_dir.name}'."); continue

        df_exp = pd.DataFrame(patient_metrics)
        # --- Update detailed filename ---
        exp_csv_filename = f"{exp_dir.name}_metrics_{roi_str}_{thresh_str}.csv"
        exp_csv_path = output_dir / exp_csv_filename
        df_exp.to_csv(exp_csv_path, index=False)
        print(f"   -> Saved detailed metrics to {exp_csv_path.name}")

        # (Aggregation remains the same)
        new_results.append({ "experiment": exp_dir.name, "dice_mean": df_exp["dice"].mean(), "dice_std": df_exp["dice"].std(), "ece_mean": df_exp["ece"].mean(), "ece_std": df_exp["ece"].std(), "brier_score_mean": df_exp["brier_score"].mean(), "brier_score_std": df_exp["brier_score"].std(), "ueo_dice_mean": df_exp["ueo_dice"].mean(), "ueo_dice_std": df_exp["ueo_dice"].std(), "ueo_recall_mean": df_exp["ueo_recall"].mean(), "ueo_recall_std": df_exp["ueo_recall"].std()})

    # (Saving logic remains the same)
    if new_results:
        cols = ["experiment", "dice_mean", "dice_std", "ece_mean", "ece_std", "brier_score_mean", "brier_score_std", "ueo_dice_mean", "ueo_dice_std", "ueo_recall_mean", "ueo_recall_std"]
        new_df = pd.DataFrame(new_results); summary_df = pd.concat([summary_df, new_df], ignore_index=True)
        for col in cols: # Add missing columns if loading old file
             if col not in summary_df.columns: summary_df[col] = pd.NA
        summary_df = summary_df[cols] # Reorder
        summary_df.to_csv(summary_file, index=False); print(f"\n📊 Updated summary file saved to: {summary_file.resolve()}")
    else: print("\nℹ️ No new experiments evaluated.")
    return summary_df


# --- MAIN EXECUTION BLOCK ---

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run quantitative evaluation for segmentation uncertainty experiments."
    )
    parser.add_argument("-i", "--input_dir", type=str, required=True, help="Root directory containing all experiment folders.")
    parser.add_argument("-o", "--output_dir", type=str, required=True, help="Directory to save the resulting summary metrics files.")
    parser.add_argument("--thresholds_csv", type=str, default=None, help="Optional: Path to CSV with optimal thresholds per experiment.")
    parser.add_argument("--fixed_ueo_threshold", type=float, default=None, help="Optional: Use this fixed threshold for UEO/UE-Recall (overrides --thresholds_csv).")
    parser.add_argument(
        "--distance_limit", type=float, default=15.0, # Changed default type to float
        help="Max distance in mm for ROI calculation (ignored if --whole_image is used)."
    )
    parser.add_argument(
        "--whole_image", action='store_true',
        help="Calculate ECE and Brier score over the whole image instead of an ROI."
    )
    parser.add_argument(
        "--distance_reference", type=str, default='both', choices=['pred', 'gt', 'both'],
        help="Reference for ROI distance calculation ('pred' or 'gt', ignored if --whole_image is used)."
    )
    args = parser.parse_args()

    # (Threshold loading logic remains the same)
    thresholds_data = None; threshold_mode_name = "unknown"
    if args.fixed_ueo_threshold is not None:
        thresholds_data = args.fixed_ueo_threshold; threshold_mode_name = "fixed"; print(f"🔧 Using fixed uncertainty threshold: {thresholds_data}")
        if args.thresholds_csv: print(f"   (Ignoring --thresholds_csv: {args.thresholds_csv})")
    elif args.thresholds_csv is not None:
        try:
            thresholds_df = pd.read_csv(args.thresholds_csv)
            if 'experiment' not in thresholds_df.columns or 'optimal_threshold' not in thresholds_df.columns: raise ValueError("CSV must contain 'experiment' and 'optimal_threshold'.")
            thresholds_data = pd.Series(thresholds_df.optimal_threshold.values, index=thresholds_df.experiment).to_dict(); threshold_mode_name = "optimal"; print(f"✅ Loaded optimal thresholds from '{args.thresholds_csv}'.")
        except Exception as e: print(f"❌ ERROR loading thresholds file '{args.thresholds_csv}': {e}"); exit(1)
    else: parser.error("Must provide either --thresholds_csv or --fixed_ueo_threshold.")

    # Determine ROI usage
    use_roi_flag = not args.whole_image
    if use_roi_flag:
        print(f"🔧 Calculating ECE/Brier within ROI: {args.distance_limit}mm from '{args.distance_reference}' boundary.")
    else:
        print(f"🔧 Calculating ECE/Brier over the whole image.")

    # --- Call evaluate_all_experiments with new args ---
    evaluate_all_experiments(
        root_dir=Path(args.input_dir),
        output_dir=Path(args.output_dir),
        thresholds_input=thresholds_data,
        distance_limit=args.distance_limit, # Pass the limit value
        threshold_mode=threshold_mode_name,
        use_roi=use_roi_flag, # Pass the boolean flag
        distance_reference=args.distance_reference # Pass the reference string
    )