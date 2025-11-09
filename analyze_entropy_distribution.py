# analyze_entropy_distribution.py

import os
import argparse
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy.ndimage import distance_transform_edt
import warnings
import gc

# --- Constants ---
EPSILON = 1e-10
ROI_DISTANCE_MM = 15
MAX_VOXELS_PER_CATEGORY_SAMPLE = 500_000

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


# --- Helper Functions ---

def load_and_align_with_spacing(pred_path: Path, gt_path: Path) -> tuple[np.ndarray, np.ndarray, tuple]:
    # ... (This function is the same as before)
    pred_nii = nib.load(str(pred_path))
    gt_nii = nib.load(str(gt_path))
    pred = pred_nii.get_fdata().astype(np.float32)
    gt = gt_nii.get_fdata().astype(np.uint8)
    voxel_sizes = gt_nii.header.get_zooms()[:3]
    if pred.ndim == 4: pred = pred[1] if pred.shape[0] == 2 else pred[0]
    if gt.ndim == 4: gt = gt[1] if gt.shape[0] == 2 else gt[0]
    if pred.shape != gt.shape:
        if pred.shape[::-1] == gt.shape:
            pred = np.transpose(pred, (2, 1, 0))
        else:
            raise ValueError(f"Shape mismatch: pred {pred.shape}, gt {gt.shape}")
    return pred, gt, voxel_sizes


def get_entropy_in_categories(
        pred_prob: np.ndarray,
        gt_binary: np.ndarray,
        voxel_sizes: tuple,
        roi_type: str = 'dynamic',
        exclude_tn: bool = False
) -> dict:
    # ... (This function is the same as before)
    p = np.clip(pred_prob, EPSILON, 1.0 - EPSILON)
    entropy_map = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    entropy_map = np.nan_to_num(entropy_map)
    pred_bin = (pred_prob >= 0.5).astype(np.uint8)
    gt_bin = (gt_binary >= 0.5).astype(np.uint8)

    if roi_type == 'dynamic':
        dist_from_gt_mm = distance_transform_edt(gt_bin == 0, sampling=voxel_sizes)
        dist_from_pred_mm = distance_transform_edt(pred_bin == 0, sampling=voxel_sizes)
        roi_mask = (dist_from_gt_mm <= ROI_DISTANCE_MM) | (dist_from_pred_mm <= ROI_DISTANCE_MM)
    elif roi_type == 'whole_image':
        roi_mask = np.ones_like(gt_bin, dtype=bool)
    else:
        raise ValueError(f"Unknown roi_type: {roi_type}")

    masks = {
        'TP': (pred_bin == 1) & (gt_bin == 1) & roi_mask,
        'FP': (pred_bin == 1) & (gt_bin == 0) & roi_mask,
        'FN': (pred_bin == 0) & (gt_bin == 1) & roi_mask
    }
    if not exclude_tn:
        masks['TN'] = (pred_bin == 0) & (gt_bin == 0) & roi_mask

    category_entropies = {}
    for category, mask in masks.items():
        if np.any(mask):
            entropies = entropy_map[mask]
            if entropies.size > MAX_VOXELS_PER_CATEGORY_SAMPLE:
                entropies = np.random.choice(entropies, MAX_VOXELS_PER_CATEGORY_SAMPLE, replace=False)
            category_entropies[category] = entropies
        else:
            category_entropies[category] = np.array([], dtype=np.float32)
    return category_entropies


# --- NEW: Plotting function for a SINGLE experiment ---
def plot_single_experiment(df_exp_long: pd.DataFrame, exp_name: str, output_path: Path, args: argparse.Namespace):
    """Generates and saves a boxplot for a single experiment's data."""
    if df_exp_long.empty:
        print(f"  [Warning] No data to plot for {exp_name}")
        return

    display_name = get_display_name(exp_name)
    categories_present = df_exp_long['Category'].unique()
    palette_name = "Set2"
    if args.exclude_tn:
        palette_map = {'FP': 'red', 'FN': 'orange', 'TP': 'green'}
        palette_name = {c: palette_map[c] for c in categories_present if c in palette_map}
        if not palette_name: palette_name = "Set2"

    plt.figure(figsize=(12, 8))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        sns.boxplot(
            data=df_exp_long,
            y='Category',  # Flipped x/y for a single experiment
            x='Entropy',
            orient='h',
            showmeans=True,
            meanprops={"marker": "D", "markerfacecolor": "white",
                       "markeredgecolor": "black", "markersize": "8"},
            palette=palette_name,
            fliersize=1.0
        )

    title_roi = "Whole Image" if args.roi_type == 'whole_image' else "Dynamic ROI (15mm)"
    title_tn = "(Excl. TN)" if args.exclude_tn else "(Incl. TN)"
    plt.title(f"Entropy Distribution - {display_name}\n{title_roi} {title_tn}", fontsize=16)
    plt.xlabel("Uncertainty (Entropy)", fontsize=12)
    plt.ylabel("Voxel Category", fontsize=12)
    plt.grid(True, which='both', linestyle='--', linewidth=0.5, axis='x')
    plt.xlim(-0.05, 1.05)
    plt.tight_layout()

    try:
        plot_filename = output_path / f"plot_{exp_name}.png"
        plt.savefig(plot_filename, dpi=150)
        print(f"  -> Saved individual plot: {plot_filename.name}")
    except Exception as e:
        print(f"  [Error] Failed to save individual plot {exp_name}: {e}")
    plt.close()


# --- NEW: Plotting function for the FINAL combined plot ---
def plot_combined_experiments(df_long: pd.DataFrame, output_path: Path, args: argparse.Namespace):
    """Generates the final combined boxplot from all experiment data."""
    if df_long.empty:
        print("❌ Error: No combined data to plot.")
        return

    print("\nGenerating final combined plot...")

    # Map experiment names to display names for the plot
    df_long['Experiment'] = df_long['experiment'].map(get_display_name)

    plot_height = max(12, len(df_long['Experiment'].unique()) * 1.5)
    plt.figure(figsize=(16, plot_height))

    categories_present = df_long['Category'].unique()
    palette_name = "Set2"
    if args.exclude_tn:
        palette_map = {'FP': 'red', 'FN': 'orange', 'TP': 'green'}
        palette_name = {c: palette_map[c] for c in categories_present if c in palette_map}
        if not palette_name: palette_name = "Set2"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        g = sns.catplot(
            data=df_long,
            y='Experiment',
            x='Entropy',
            hue='Category',
            kind='box',
            orient='h',
            showmeans=True,
            meanprops={"marker": "D", "markerfacecolor": "white",
                       "markeredgecolor": "black", "markersize": "6"},
            palette=palette_name,
            height=plot_height * 0.8,
            aspect=16 / plot_height,
            legend_out=False,
            fliersize=0.5
        )

    title_roi = "Whole Image" if args.roi_type == 'whole_image' else "Dynamic ROI (15mm)"
    title_tn = "(Excluding TNs)" if args.exclude_tn else "(Including TNs)"
    g.fig.suptitle(f"Entropy Distribution by Voxel Category\n{title_roi} {title_tn}", y=1.03, fontsize=18)

    g.set_xlabels("Uncertainty (Entropy)", fontsize=14)
    g.set_ylabels("Experiment", fontsize=14)
    g.ax.grid(True, which='both', linestyle='--', linewidth=0.5, axis='x')
    g.ax.set_xlim(-0.05, 1.05)
    g.add_legend(loc='best', title="Voxel Category")

    try:
        g.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"\n✅ Plot saved successfully to {output_path}")
    except Exception as e:
        print(f"\n❌ Error saving plot: {e}")
    plt.close()


# --- MODIFIED: Main function ---
def main():
    parser = argparse.ArgumentParser(
        description="Analyze and plot entropy distributions (TP, FP, FN, TN) for all experiments.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "-i", "--input_dir", type=str, required=True,
        help="Root directory containing all experiment folders (e.g., 'predictions_external_test_set')."
    )
    parser.add_argument(
        "-o", "--output_dir", type=str, required=True,
        help="Base directory to save output plots and intermediate data."
    )
    parser.add_argument(
        "--roi_type", type=str, default='dynamic', choices=['dynamic', 'whole_image'],
        help="Region of Interest: 'dynamic' (15mm from GT or Pred) or 'whole_image'."
    )
    parser.add_argument(
        "--exclude_tn", action='store_true',
        help="Set this flag to exclude True Negatives (TNs) from the analysis (faster)."
    )
    args = parser.parse_args()

    root_dir = Path(args.input_dir)
    # Create separate directories for data and plots
    output_plot_dir = Path(args.output_dir) / "individual_plots"
    output_data_dir = Path(args.output_dir) / "intermediate_data"
    output_plot_dir.mkdir(parents=True, exist_ok=True)
    output_data_dir.mkdir(parents=True, exist_ok=True)

    if not root_dir.is_dir():
        print(f"❌ Error: Input directory not found at {root_dir}")
        return

    experiment_dirs = [d for d in sorted(root_dir.iterdir()) if d.is_dir() and not d.name.startswith('.')]
    if not experiment_dirs:
        print(f"❌ Error: No experiment subdirectories found in {root_dir}")
        return

    print(f"Found {len(experiment_dirs)} experiments. Starting entropy distribution analysis...")
    print(f"ROI Type: {args.roi_type}")
    if args.exclude_tn: print("Excluding True Negatives (TNs) from analysis.")

    # This list will hold paths to *all* data CSVs (new and old)
    all_experiment_data_paths = []

    for exp_dir in tqdm(experiment_dirs, desc="Experiments"):
        exp_name = exp_dir.name
        # Path for this experiment's intermediate data
        exp_data_path = output_data_dir / f"data_{exp_name}.csv"

        # --- THIS IS THE RESUME LOGIC ---
        if exp_data_path.exists():
            print(f"\n  [Resume] Found existing data for {exp_name}. Skipping processing.")
            all_experiment_data_paths.append(exp_data_path)
            continue  # Skip to the next experiment
        # --- END RESUME LOGIC ---

        # This list holds data for *only* the current experiment
        current_experiment_data_list = []

        patient_folders = [d for d in exp_dir.glob("AUTOMI_*") if d.is_dir()]
        if not patient_folders: continue

        for case_dir in tqdm(patient_folders, desc=f"Cases in {exp_name}", leave=False):
            try:
                pred_path = case_dir / "results_folder" / "mask_img.nii.gz"
                gt_path = case_dir / "results_folder" / "gt_img.nii.gz"
                if not pred_path.exists() or not gt_path.exists(): continue

                pred_prob, gt_binary, voxel_sizes = load_and_align_with_spacing(pred_path, gt_path)

                category_entropies = get_entropy_in_categories(
                    pred_prob, gt_binary, voxel_sizes,
                    roi_type=args.roi_type,
                    exclude_tn=args.exclude_tn
                )

                # Append dicts to the *current experiment's* list
                for category, entropies in category_entropies.items():
                    if entropies.size > 0:
                        for entropy_val in entropies:
                            current_experiment_data_list.append({
                                'Entropy': entropy_val,
                                'experiment': exp_name,
                                'patient': case_dir.name,
                                'Category': category
                            })

                del pred_prob, gt_binary, voxel_sizes, category_entropies
                gc.collect()
            except Exception as e:
                print(f"  [ERROR] Failed to process {case_dir.name} in {exp_name}: {e}")

        # --- After processing all patients for one experiment ---
        if not current_experiment_data_list:
            print(f"  [Warning] No data collected for {exp_name}. Skipping.")
            continue

        # 1. Create DataFrame for this experiment
        df_exp = pd.DataFrame(current_experiment_data_list)

        # 2. Save Progress (Data)
        try:
            df_exp.to_csv(exp_data_path, index=False)
            print(f"\n  -> Saved data for {exp_name} to {exp_data_path.name}")
            all_experiment_data_paths.append(exp_data_path)  # Add new path to list
        except Exception as e:
            print(f"\n  [Error] Failed to save data for {exp_name}: {e}")

        # 3. Plot Individual Experiment
        plot_single_experiment(df_exp, exp_name, output_plot_dir, args)

        # 4. Free memory
        del df_exp, current_experiment_data_list
        gc.collect()

    # --- After all experiments are done ---
    if not all_experiment_data_paths:
        print("❌ Error: No valid data CSVs found or created. Cannot generate combined plot.")
        return

    print(f"\nAll experiments processed. Loading {len(all_experiment_data_paths)} data files for combined plot...")

    # --- *** NEW MEMORY-EFFICIENT LOADING & SAMPLING *** ---

    # Define a total maximum number of points for the final plot
    # Let's keep it at 20 million total.
    TOTAL_MAX_PLOT_POINTS = 20_000_000

    # Calculate a *per-experiment* sample size.
    # If 15 experiments, this is ~1.33M points per experiment.
    # This ensures all experiments are represented, even if some are small.
    points_per_experiment = int(np.ceil(TOTAL_MAX_PLOT_POINTS / len(all_experiment_data_paths)))
    print(f"Sampling up to {points_per_experiment} rows from each of the {len(all_experiment_data_paths)} CSVs...")

    sampled_data_list = []
    for csv_path in tqdm(all_experiment_data_paths, desc="Loading and Sampling CSVs"):
        try:
            # Load one CSV at a time
            df_exp = pd.read_csv(csv_path)

            # If it's larger than our per-experiment quota, sample it
            if len(df_exp) > points_per_experiment:
                df_sampled = df_exp.sample(n=points_per_experiment, random_state=42)
                sampled_data_list.append(df_sampled)
            else:
                # It's small enough, just append the whole thing
                sampled_data_list.append(df_exp)

            # Immediately delete the large dataframe from memory
            del df_exp
            gc.collect()

        except Exception as e:
            print(f"  [Warning] Failed to read or sample {csv_path.name}: {e}")

    if not sampled_data_list:
        print("❌ Error: Failed to load any experiment data. Cannot generate combined plot.")
        return

    print("Concatenating sampled data...")
    # Concatenate the list of *small, sampled* DataFrames
    df_long_combined = pd.concat(sampled_data_list, ignore_index=True)

    print(f"Total points for plotting: {len(df_long_combined)}")
    # --- *** END OF NEW LOADING/SAMPLING LOGIC *** ---

    # Generate the final combined plot
    combined_plot_path = Path(args.output_dir) / "plot_combined_entropy_distribution.png"
    plot_combined_experiments(df_long_combined, combined_plot_path, args)

    del df_long_combined, sampled_data_list  # Final cleanup
    gc.collect()

    print("\n🏁 Script finished.")


if __name__ == "__main__":
    main()