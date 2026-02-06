# analyze_voxel_counts.py

import os
import argparse
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm
import warnings
import gc

# --- Nomenclature Mapping ---
# Maps folder names to desired plot labels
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


# --- Helper Functions ---

def load_and_align(pred_path: Path, gt_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Loads and aligns prediction (float) and ground truth (binary)"""
    pred_nii = nib.load(str(pred_path))
    gt_nii = nib.load(str(gt_path))
    pred = pred_nii.get_fdata().astype(np.float32)
    gt = gt_nii.get_fdata().astype(np.uint8)  # Ground truth is integer/binary

    if pred.ndim == 4:
        pred = pred[1] if pred.shape[0] == 2 else pred[0]
    if gt.ndim == 4:
        gt = gt[1] if gt.shape[0] == 2 else gt[0]

    if pred.shape != gt.shape:
        if pred.shape[::-1] == gt.shape:
            pred = np.transpose(pred, (2, 1, 0))
        else:
            raise ValueError(f"Shape mismatch: pred {pred.shape}, gt {gt.shape}")

    return pred, gt


def calculate_voxel_counts(pred_prob: np.ndarray, gt_binary: np.ndarray) -> dict:
    """Calculates TP, FP, FN, TN counts from probability mask."""

    # Binarize the probability prediction
    pred_binary = (pred_prob >= 0.5).astype(np.uint8)
    gt_binary = (gt_binary >= 0.5).astype(np.uint8)  # Ensure GT is also 0/1

    # Calculate counts
    tp_count = np.sum((pred_binary == 1) & (gt_binary == 1))
    fp_count = np.sum((pred_binary == 1) & (gt_binary == 0))
    fn_count = np.sum((pred_binary == 0) & (gt_binary == 1))
    tn_count = np.sum((pred_binary == 0) & (gt_binary == 0))

    return {
        'TP': tp_count,
        'FP': fp_count,
        'FN': fn_count,
        'TN': tn_count
    }


# --- Main ---

def main():
    parser = argparse.ArgumentParser(
        description="Analyze voxel counts (TP, FP, FN, TN) for all experiments and generate boxplots.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "-i", "--input_dir", type=str, required=True,
        help="Root directory containing all experiment folders (e.g., 'predictions_external_test_set')."
    )
    parser.add_argument(
        "-o", "--output_file", type=str, required=True,
        help="Path to save the output boxplot PNG image (e.g., 'analysis_plots/voxel_counts.png')."
    )
    args = parser.parse_args()

    root_dir = Path(args.input_dir)
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not root_dir.is_dir():
        print(f"❌ Error: Input directory not found at {root_dir}")
        return

    all_results = []

    # Find experiment directories
    experiment_dirs = [d for d in sorted(root_dir.iterdir()) if d.is_dir() and not d.name.startswith('.')]
    if not experiment_dirs:
        print(f"❌ Error: No experiment subdirectories found in {root_dir}")
        return

    print(f"Found {len(experiment_dirs)} experiments. Starting voxel count analysis...")

    for exp_dir in tqdm(experiment_dirs, desc="Processing Experiments"):
        exp_name = exp_dir.name
        patient_folders = [d for d in exp_dir.glob("AUTOMI_*") if d.is_dir()]

        if not patient_folders:
            print(f"  [Warning] No patient folders found for experiment: {exp_name}")
            continue

        for case_dir in patient_folders:
            try:
                pred_path = case_dir / "results_folder" / "mask_img.nii.gz"
                gt_path = case_dir / "results_folder" / "gt_img.nii.gz"

                if not pred_path.exists() or not gt_path.exists():
                    # print(f"  [SKIP] Missing mask or GT for {case_dir.name}") # Verbose
                    continue

                pred_prob, gt_binary = load_and_align(pred_path, gt_path)
                counts = calculate_voxel_counts(pred_prob, gt_binary)

                counts['experiment'] = exp_name
                counts['patient'] = case_dir.name
                all_results.append(counts)

                del pred_prob, gt_binary, counts  # Free memory
                gc.collect()

            except Exception as e:
                print(f"  [ERROR] Failed to process {case_dir.name} in {exp_name}: {e}")

    if not all_results:
        print("❌ Error: No valid data was collected. Cannot generate plot.")
        return

    # --- Data Processing for Plotting ---
    print("\nAggregating data for plotting...")
    df_wide = pd.DataFrame(all_results)

    # Melt the DataFrame from wide format to long format for Seaborn
    df_long = df_wide.melt(
        id_vars=['experiment', 'patient'],
        value_vars=['TP', 'FP', 'FN', 'TN'],
        var_name='Voxel Category',
        value_name='Voxel Count'
    )

    # Add a small value to avoid log(0) issues for counts that are 0
    df_long['Voxel Count'] = df_long['Voxel Count'] + 1

    # Map to display names
    df_long['Experiment'] = df_long['experiment'].map(get_display_name)

    # --- Plotting ---
    print(f"Generating plot and saving to {output_path}...")
    plt.figure(figsize=(16, 12))  # Wide and tall figure

    with warnings.catch_warnings():
        # Suppress warnings if a category has no data
        warnings.simplefilter("ignore", category=UserWarning)
        sns.boxplot(
            data=df_long,
            y='Experiment',  # Experiments on the Y-axis (horizontal)
            x='Voxel Count',  # Counts on the X-axis
            hue='Voxel Category',  # Group by category (TP, FP, etc.)
            orient='h',  # Horizontal orientation
            showmeans=True,  # Show mean as a marker
            meanprops={"marker": "D", "markerfacecolor": "white",
                       "markeredgecolor": "black", "markersize": "8"},
            palette="Set2"
        )

    # --- CRITICAL: Use Log Scale ---
    plt.xscale('log')

    plt.title("Voxel Category Counts per Experiment (Log Scale)", fontsize=18)
    plt.xlabel("Voxel Count (Log Scale)", fontsize=14)
    plt.ylabel("Experiment", fontsize=14)
    plt.legend(loc='center left', bbox_to_anchor=(1, 0.5), title="Voxel Category")
    plt.grid(True, which='both', linestyle='--', linewidth=0.5, axis='x')
    plt.tight_layout(rect=[0, 0, 0.85, 1])  # Make room for legend

    try:
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"\n✅ Plot saved successfully to {output_path}")
    except Exception as e:
        print(f"\n❌ Error saving plot: {e}")


if __name__ == "__main__":
    main()