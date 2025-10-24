# compute_percentile_curves.py

import os
import argparse
from pathlib import Path
import traceback
import math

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

def collect_patient_data(
    experiments_root_str: str,
    use_roi: bool = True,
    max_distance_mm: float = 15.0,
    distance_reference: str = 'pred'
) -> dict:
    """
    Iterate through experiments/patients to collect relevant voxel data (entropy, classification).

    Returns:
        dict: {exp_name: {patient_name: {
                  'entropy_roi': np.ndarray, # Flat array of entropy values in ROI
                  'is_error_roi': np.ndarray, # Flat bool array: True if voxel is FP or FN in ROI
                  'is_tp_roi': np.ndarray, # Flat bool array for TP in ROI
                  'is_fp_roi': np.ndarray, # Flat bool array for FP in ROI
                  'is_fn_roi': np.ndarray, # Flat bool array for FN in ROI
                  'is_tn_roi': np.ndarray, # Flat bool array for TN in ROI
                  'n_roi_voxels': int,
                  'n_error_voxels': int,
                  'n_tp_voxels': int, # Store total counts for faster coverage calculation later
                  'n_fp_voxels': int,
                  'n_fn_voxels': int,
                  'n_tn_voxels': int
              }}}
    """
    experiments_root = Path(experiments_root_str)
    all_data = {}
    experiment_dirs = [d for d in sorted(experiments_root.iterdir()) if d.is_dir() and not d.name.startswith(".")]
    print(f"Found {len(experiment_dirs)} potential experiment directories.")
    if use_roi:
        print(f"Processing voxels within ROI: {max_distance_mm}mm from '{distance_reference}' boundary.")
    else:
        print("Processing voxels over the whole image.")

    for exp_dir in tqdm(experiment_dirs, desc="Collecting Patient Data"):
        all_data[exp_dir.name] = {}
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
                    else: raise ValueError("distance_reference must be 'pred' or 'gt'")
                    roi_mask = dist_map_mm <= max_distance_mm
                else:
                    roi_mask = np.ones_like(pred_bin, dtype=bool)

                # Get total number of voxels in ROI
                n_roi_voxels = np.sum(roi_mask)
                if n_roi_voxels == 0: continue # Skip if ROI is empty

                # Extract entropy values within ROI
                entropy_roi = uncertainty[roi_mask]

                # Create classification masks *within ROI*
                tp_mask_roi = (pred_bin[roi_mask] == 1) & (gt_bin[roi_mask] == 1)
                fp_mask_roi = (pred_bin[roi_mask] == 1) & (gt_bin[roi_mask] == 0)
                fn_mask_roi = (pred_bin[roi_mask] == 0) & (gt_bin[roi_mask] == 1)
                tn_mask_roi = (pred_bin[roi_mask] == 0) & (gt_bin[roi_mask] == 0)
                error_mask_roi = fp_mask_roi | fn_mask_roi

                # Store data for this patient
                all_data[exp_dir.name][case_dir.name] = {
                    'entropy_roi': entropy_roi,
                    'is_error_roi': error_mask_roi,
                    'is_tp_roi': tp_mask_roi,
                    'is_fp_roi': fp_mask_roi,
                    'is_fn_roi': fn_mask_roi,
                    'is_tn_roi': tn_mask_roi,
                    'n_roi_voxels': n_roi_voxels,
                    'n_error_voxels': np.sum(error_mask_roi),
                    'n_tp_voxels': np.sum(tp_mask_roi),
                    'n_fp_voxels': np.sum(fp_mask_roi),
                    'n_fn_voxels': np.sum(fn_mask_roi),
                    'n_tn_voxels': np.sum(tn_mask_roi)
                }

            except Exception as e:
                print(f"\n  [ERROR] Failed collecting data for {case_dir.name} in {exp_dir.name}: {e}")
    return all_data

# --- Curve Calculation Function ---

def calculate_percentile_curves(patient_data: dict) -> pd.DataFrame | None:
    """
    Calculates metrics (UEO-Dice, Coverage) corresponding to percentages
    of the most uncertain voxels (1% to 100%).

    Args:
        patient_data: The dictionary containing entropy and mask arrays for one patient.

    Returns:
        pd.DataFrame: DataFrame with columns for percent_uncertain, threshold,
                      ueo_dice, tp_coverage, fp_coverage, fn_coverage, tn_coverage.
                      Returns None if data is invalid.
    """
    entropy = patient_data['entropy_roi']
    n_roi = patient_data['n_roi_voxels']
    n_err = patient_data['n_error_voxels']
    n_tp = patient_data['n_tp_voxels']
    n_fp = patient_data['n_fp_voxels']
    n_fn = patient_data['n_fn_voxels']
    n_tn = patient_data['n_tn_voxels']
    is_error = patient_data['is_error_roi']
    is_tp = patient_data['is_tp_roi']
    is_fp = patient_data['is_fp_roi']
    is_fn = patient_data['is_fn_roi']
    is_tn = patient_data['is_tn_roi']

    if n_roi == 0: return None # No voxels in ROI

    # Sort entropy values and corresponding masks/classifications in descending order
    # Using argsort provides indices to sort other arrays consistently
    sorted_indices = np.argsort(entropy)[::-1]
    sorted_entropy = entropy[sorted_indices]
    sorted_is_error = is_error[sorted_indices]
    sorted_is_tp = is_tp[sorted_indices]
    sorted_is_fp = is_fp[sorted_indices]
    sorted_is_fn = is_fn[sorted_indices]
    sorted_is_tn = is_tn[sorted_indices]

    results = []
    # Calculate metrics for 1% to 100% uncertainty coverage
    for percent in range(1, 101):
        # Determine number of voxels for this percentage
        # Use ceil to ensure we get at least the percentage
        k = math.ceil(percent / 100.0 * n_roi)
        # Ensure k doesn't exceed the actual number of voxels
        k = min(k, n_roi)

        # The threshold is the entropy value of the k-th most uncertain voxel
        # If k=n_roi, threshold is the minimum entropy; otherwise, it's the k-th value
        # Handle edge case where k might be 0 (if n_roi is 0, though checked earlier)
        if k == 0:
             threshold = np.inf # No voxels are uncertain
        elif k >= n_roi:
             threshold = -np.inf # All voxels are uncertain (or effectively minimum entropy)
        else:
             threshold = sorted_entropy[k-1] # k-th largest value (0-indexed)
             # To handle duplicate entropy values correctly, adjust threshold slightly lower
             # Find the actual value at index k (k+1-th element)
             if k < n_roi:
                 next_val = sorted_entropy[k]
                 if threshold == next_val:
                     threshold -= EPSILON # Ensure all voxels >= this value are included


        # --- Calculate metrics using the top k voxels as the uncertain set ---
        # size_U is simply k
        size_U = k

        # Intersection is the count of errors among the top k uncertain voxels
        intersection_UnE = np.sum(sorted_is_error[:k])

        # UEO Dice
        denominator_dice = size_U + n_err
        ueo_dice = (2.0 * intersection_UnE) / denominator_dice if denominator_dice > 0 else 0.0

        # Coverages: count of TP/FP/FN/TN among the top k uncertain voxels / total TP/FP/FN/TN
        tp_covered = np.sum(sorted_is_tp[:k])
        fp_covered = np.sum(sorted_is_fp[:k])
        fn_covered = np.sum(sorted_is_fn[:k])
        tn_covered = np.sum(sorted_is_tn[:k])

        tp_coverage = tp_covered / n_tp if n_tp > 0 else 0.0
        fp_coverage = fp_covered / n_fp if n_fp > 0 else 0.0
        fn_coverage = fn_covered / n_fn if n_fn > 0 else 0.0
        tn_coverage = tn_covered / n_tn if n_tn > 0 else 0.0

        results.append({
            'percent_uncertain': percent,
            'threshold': threshold if k>0 else np.nan, # Store actual threshold, NaN if 0%
            'n_uncertain_voxels': k,
            'ueo_dice': ueo_dice,
            'tp_coverage': tp_coverage,
            'fp_coverage': fp_coverage,
            'fn_coverage': fn_coverage,
            'tn_coverage': tn_coverage
        })

    return pd.DataFrame(results)


# --- Analysis and Saving Function ---

def process_and_save_patient_curves(all_patient_data: dict, output_dir: Path, roi_setting_str: str):
    """
    Iterates through patients, calculates percentile curves, and saves to CSV.
    """
    output_dir = Path(output_dir)
    print(f"\nCalculating and saving percentile curves for {len(all_patient_data)} experiments...")

    for exp_name, patient_dict in tqdm(all_patient_data.items(), desc="Saving Percentile Curves"):
        exp_output_dir = output_dir / roi_setting_str / exp_name
        exp_output_dir.mkdir(parents=True, exist_ok=True)

        if not patient_dict: continue

        for patient_name, data in patient_dict.items():
            df_curves = calculate_percentile_curves(data)

            if df_curves is not None:
                output_csv_path = exp_output_dir / f"{patient_name}_percentile_curves.csv"
                try:
                    df_curves.to_csv(output_csv_path, index=False, float_format='%.6f')
                except Exception as e:
                    print(f"\n  [ERROR] Failed to save CSV for {exp_name}/{patient_name}: {e}")
            else:
                 print(f"\n  [ERROR] Could not calculate curves for {exp_name}/{patient_name}.")

    print(f"\n✅ Patient percentile curve CSV files saved in subdirectories under: {output_dir}")


# --- Main Execution ---
def main():
    parser = argparse.ArgumentParser(
        description="Compute uncertainty curves (UEO-Dice, Coverage) vs. uncertain voxel percentage.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("-i", "--input_dir", type=str, required=True, help="Root directory containing experiment folders.")
    parser.add_argument("-o", "--output_dir", type=str, required=True, help="Base directory to save patient curve CSV files.")
    parser.add_argument("--distance_limit", type=float, default=15.0, help="Max distance in mm for ROI calculation (ignored if --whole_image).")
    parser.add_argument("--whole_image", action='store_true', help="Calculate curves over the whole image instead of an ROI.")
    parser.add_argument("--distance_reference", type=str, default='pred', choices=['pred', 'gt'], help="Reference for ROI distance ('pred' or 'gt', ignored if --whole_image).")
    args = parser.parse_args()

    # Determine ROI settings
    use_roi_flag = not args.whole_image
    if use_roi_flag:
        roi_setting_name = f"roi_{args.distance_reference}_{args.distance_limit:.0f}mm"
    else:
        roi_setting_name = "whole_image"

    # Data collection (entropy values and masks per patient)
    all_patient_data = collect_patient_data(
        experiments_root_str=args.input_dir,
        use_roi=use_roi_flag,
        max_distance_mm=args.distance_limit,
        distance_reference=args.distance_reference
    )

    if not all_patient_data:
        print("\nNo patient data collected. Exiting.")
        return

    # Process data, calculate curves based on percentiles, and save
    process_and_save_patient_curves(
        all_patient_data=all_patient_data,
        output_dir=args.output_dir,
        roi_setting_str=roi_setting_name
    )

if __name__ == '__main__':
    main()