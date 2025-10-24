# compute_thresholds.py

import os
import argparse
from pathlib import Path
import traceback

import numpy as np
import pandas as pd
import nibabel as nib
from scipy.ndimage import distance_transform_edt
from tqdm import tqdm

# --- Constants ---
EPSILON = 1e-8

# --- Utility Functions ---

def load_and_align(pred_path, gt_path):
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

def collect_uncertainty_histograms(
    experiments_root: Path,
    n_bins: int = 100,
    use_roi: bool = True,
    max_distance_mm: float = 15.0,
    distance_reference: str = 'pred'
):
    """
    Iterate through experiments/patients to collect uncertainty histograms (TP, FP, FN, TN)
    within the specified ROI (or whole image).
    """
    bins = np.linspace(0, 1, n_bins + 1) # Define bin edges
    all_hists = {}
    experiment_dirs = [d for d in sorted(experiments_root.iterdir()) if d.is_dir() and not d.name.startswith(".")]
    print(f"Found {len(experiment_dirs)} potential experiment directories.")
    if use_roi:
        print(f"Calculating histograms within ROI: {max_distance_mm}mm from '{distance_reference}' boundary.")
    else:
        print("Calculating histograms over the whole image.")

    for exp_dir in tqdm(experiment_dirs, desc="Collecting Histograms"):
        all_hists[exp_dir.name] = {}
        case_dirs = sorted(exp_dir.glob("AUTOMI_*"))
        if not case_dirs: continue

        for case_dir in case_dirs:
            try:
                pred_path = case_dir / "results_folder" / "mask_img.nii.gz"
                gt_path = case_dir / "results_folder" / "gt_img.nii.gz"
                if not (pred_path.exists() and gt_path.exists()): continue

                pred, gt, voxel_size = load_and_align(pred_path, gt_path)
                pred_bin = (pred >= 0.5).astype(np.uint8)
                gt_bin = (gt >= 0.5).astype(np.uint8)

                # Calculate Entropy
                p = np.clip(pred, EPSILON, 1.0 - EPSILON)
                uncertainty = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
                uncertainty = np.nan_to_num(uncertainty)

                # --- ROI Mask Calculation ---
                if use_roi:
                    if distance_reference == 'pred':
                        dist_map_mm = distance_transform_edt(pred_bin == 0, sampling=voxel_size)
                    elif distance_reference == 'gt':
                        dist_map_mm = distance_transform_edt(gt_bin == 0, sampling=voxel_size)
                    else:
                        raise ValueError("distance_reference must be 'pred' or 'gt'")
                    roi_mask = dist_map_mm <= max_distance_mm
                else:
                    # Use all voxels if not using ROI
                    roi_mask = np.ones_like(pred_bin, dtype=bool)
                # --- End ROI Mask Calculation ---

                # Classify voxels within ROI
                masks = {
                    "TP": (pred_bin == 1) & (gt_bin == 1) & roi_mask,
                    "FP": (pred_bin == 1) & (gt_bin == 0) & roi_mask,
                    "FN": (pred_bin == 0) & (gt_bin == 1) & roi_mask,
                    "TN": (pred_bin == 0) & (gt_bin == 0) & roi_mask,
                }

                # Create histograms for this patient
                patient_hists = {}
                for key, mask in masks.items():
                    hist, _ = np.histogram(uncertainty[mask], bins=bins)
                    patient_hists[key] = hist

                all_hists[exp_dir.name][case_dir.name] = patient_hists

            except Exception as e:
                print(f"\n  [ERROR] Failed processing {case_dir.name} in {exp_dir.name}: {e}")
                # traceback.print_exc() # Uncomment for detailed error
    return all_hists


# --- Curve Calculation Function ---

def calculate_threshold_curves(histograms: dict, thresholds: np.ndarray) -> dict | None:
    """
    Calculates UEO-Dice, Error Recall and coverage curves for all thresholds.
    """
    n_bins = len(thresholds)
    curves_data = {
        'thresholds': thresholds,
        'ueo_dice': np.zeros(n_bins, dtype=float),
        'error_recall': np.zeros(n_bins, dtype=float), # <--- New column
        'tp_coverage': np.zeros(n_bins, dtype=float),
        'fp_coverage': np.zeros(n_bins, dtype=float),
        'fn_coverage': np.zeros(n_bins, dtype=float),
        'tn_coverage': np.zeros(n_bins, dtype=float)
    }

    tp_hist = histograms.get("TP", np.zeros(n_bins, dtype=np.int64))
    fp_hist = histograms.get("FP", np.zeros(n_bins, dtype=np.int64))
    fn_hist = histograms.get("FN", np.zeros(n_bins, dtype=np.int64))
    tn_hist = histograms.get("TN", np.zeros(n_bins, dtype=np.int64))

    if not all(len(h) == n_bins for h in [tp_hist, fp_hist, fn_hist, tn_hist]):
         print("[Error] Histogram length mismatch.")
         return None

    total_tp = np.sum(tp_hist); total_fp = np.sum(fp_hist)
    total_fn = np.sum(fn_hist); total_tn = np.sum(tn_hist)
    total_errors_E = total_fp + total_fn

    tp_above = np.cumsum(tp_hist[::-1])[::-1]
    fp_above = np.cumsum(fp_hist[::-1])[::-1]
    fn_above = np.cumsum(fn_hist[::-1])[::-1]
    tn_above = np.cumsum(tn_hist[::-1])[::-1]

    # Coverage Curves
    curves_data['tp_coverage'] = tp_above / total_tp if total_tp > 0 else np.zeros(n_bins)
    curves_data['fp_coverage'] = fp_above / total_fp if total_fp > 0 else np.zeros(n_bins)
    curves_data['fn_coverage'] = fn_above / total_fn if total_fn > 0 else np.zeros(n_bins)
    curves_data['tn_coverage'] = tn_above / total_tn if total_tn > 0 else np.zeros(n_bins)

    # UEO-Dice and Error Recall Curves
    intersection_UnE = fp_above + fn_above # |U_tau intersect E|
    size_U = tp_above + fp_above + fn_above + tn_above # |U_tau|
    size_E = total_errors_E # |E| (constant)

    # UEO Dice
    denominator_dice = size_U + size_E
    valid_dice = denominator_dice > 0
    curves_data['ueo_dice'][valid_dice] = (2.0 * intersection_UnE[valid_dice]) / denominator_dice[valid_dice]

    # Error Recall (UEO Recall)
    valid_recall = size_E > 0
    if valid_recall: # Avoid division by zero if no errors
        curves_data['error_recall'] = intersection_UnE / size_E
    # else: error_recall remains zero

    return curves_data


# --- Analysis and Saving Function ---

def process_and_save_patient_curves(all_hists: dict, output_dir: Path, n_bins: int, roi_setting_str: str):
    """
    Iterates through patients, calculates curves, and saves to CSV in structured folders.
    """
    output_dir = Path(output_dir)
    bin_edges = np.linspace(0, 1, n_bins + 1)
    thresholds = (bin_edges[:-1] + bin_edges[1:]) / 2

    print(f"\nProcessing {len(all_hists)} experiments to save patient curves...")

    for exp_name, patient_data in tqdm(all_hists.items(), desc="Saving Patient Curves"):
        # --- Create subdirectory based on ROI setting ---
        exp_output_dir = output_dir / roi_setting_str / exp_name
        exp_output_dir.mkdir(parents=True, exist_ok=True)
        # --- End subdirectory creation ---

        if not patient_data: continue

        for patient_name, patient_hists in patient_data.items():
            curves = calculate_threshold_curves(patient_hists, thresholds)
            if curves is not None:
                df_curves = pd.DataFrame(curves)
                # Save CSV in the ROI-specific subdirectory
                output_csv_path = exp_output_dir / f"{patient_name}_curves.csv"
                try:
                    df_curves.to_csv(output_csv_path, index=False, float_format='%.6f')
                except Exception as e:
                    print(f"\n  [ERROR] Failed to save CSV for {exp_name}/{patient_name}: {e}")
            else:
                 print(f"\n  [ERROR] Could not calculate curves for {exp_name}/{patient_name}.")

    print(f"\n✅ Patient curve CSV files saved in subdirectories under: {output_dir}")


# --- Main Execution ---
def main():
    parser = argparse.ArgumentParser(
        description="Compute uncertainty threshold curves (UEO-Dice, Recall, Coverage) per patient.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("-i", "--input_dir", type=str, required=True, help="Root directory containing experiment folders.")
    parser.add_argument("-o", "--output_dir", type=str, required=True, help="Base directory to save patient curve CSV files.")
    parser.add_argument("--num_thresholds", type=int, default=100, help="Number of thresholds to evaluate (defines histogram bins).")

    # --- New ROI Arguments ---
    parser.add_argument("--distance_limit", type=float, default=15.0, help="Max distance in mm for ROI calculation (ignored if --whole_image).")
    parser.add_argument("--whole_image", action='store_true', help="Calculate histograms over the whole image instead of an ROI.")
    parser.add_argument("--distance_reference", type=str, default='pred', choices=['pred', 'gt'], help="Reference for ROI distance ('pred' or 'gt', ignored if --whole_image).")
    # --- End New ROI Arguments ---

    args = parser.parse_args()

    if args.num_thresholds < 2:
        print("Error: --num_thresholds must be at least 2.")
        return

    # Determine ROI settings and create a string for directory naming
    use_roi_flag = not args.whole_image
    if use_roi_flag:
        roi_setting_name = f"roi_{args.distance_reference}_{args.distance_limit:.0f}mm" # Use integer mm for dir name
    else:
        roi_setting_name = "whole_image"

    # Data collection (histograms)
    all_histograms = collect_uncertainty_histograms(
        experiments_root=args.input_dir,
        n_bins=args.num_thresholds,
        use_roi=use_roi_flag,
        max_distance_mm=args.distance_limit,
        distance_reference=args.distance_reference
    )

    if not all_histograms:
        print("\nNo histograms were collected. Exiting.")
        return

    # Process histograms, calculate curves, and save per-patient CSVs
    process_and_save_patient_curves(
        all_hists=all_histograms,
        output_dir=args.output_dir,
        n_bins=args.num_thresholds,
        roi_setting_str=roi_setting_name # Pass the directory name string
    )

if __name__ == '__main__':
    main()