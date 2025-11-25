# plot_volume_percent_curves.py

import argparse
from pathlib import Path
import traceback
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns  # For better color palettes
from tqdm import tqdm
from sklearn.metrics import auc  # For AUC calculation

# --- Nomenclature Mapping ---
# Maps CSV experiment names to desired legend labels
NOMENCLATURE_MAP = {
    "baseline_prediction": "T1 (baseline)",
    "baseline_prediction_T1_5": "T1.5",
    "baseline_prediction_T3": "T3",
    "TTA_5": "T1-TTA5",
    "TTA_5_T1_5": "T1.5-TTA5",
    "TTA_5_T3": "T3-TTA5",
    "ensemble": "T1-DE",
    "ensemble_T1_5": "T1.5-DE",
    "ensemble_T3": "T3-DE",
    "checkMMens": "T1-CE",  # Assuming checkMMens is Checkpoint Ensemble
    "checkMMens_T1_5": "T1.5-CE",
    "checkMMens_T3": "T3-CE",
    "TTA_5_ensemble": "T1-DE-TTA5",
    "TTA_5_ensemble_T1_5": "T1.5-DE-TTA5",
    "TTA_5_ensemble_T3": "T3-DE-TTA5",
    "TTA_5_checkMMens": "T1-CE-TTA5",
    "TTA_5_checkMMens_T1_5": "T1.5-CE-TTA5",
    "TTA_5_checkMMens_T3": "T3-CE-TTA5",
    # Add any other mappings needed
}


def get_display_name(exp_name):
    """Returns the formatted name for legends based on the map."""
    return NOMENCLATURE_MAP.get(exp_name, exp_name)  # Return original if no map found


# --- Plotting Functions ---

def plot_experiment_ueo_vs_volume(df_exp_agg, experiment_name, output_dir):
    """Plots Mean UEO-Dice with shaded std dev area vs. Actual Uncertain Volume % for one experiment."""
    df_plot = df_exp_agg.sort_values(by='actual_percent_uncertain_mean')

    plt.figure(figsize=(10, 6))

    x = df_plot['actual_percent_uncertain_mean']
    y = df_plot['ueo_dice_mean']
    y_std = df_plot['ueo_dice_std']

    # Plot mean line
    plt.plot(x, y, '-o', label=get_display_name(experiment_name))

    # Plot shaded area for std dev
    plt.fill_between(x, y - y_std, y + y_std, alpha=0.2)

    plt.xlabel("Uncertain Volume (% of Total volume)")
    plt.ylabel("Mean UEO")
    plt.title(f"{get_display_name(experiment_name)}")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.ylim(bottom=0)
    plt.xlim(0, 5)
    plt.tight_layout()

    plot_filename = output_dir / f"{experiment_name}_ueo_vs_volume_percent.png"
    plt.savefig(plot_filename, dpi=150)
    plt.close()


def plot_experiment_coverage_vs_volume(df_exp_agg, experiment_name, output_dir):
    """Plots Mean Coverage with shaded std dev areas vs. Actual Uncertain Volume % for one experiment."""
    df_plot = df_exp_agg.sort_values(by='actual_percent_uncertain_mean')

    plt.figure(figsize=(12, 7))
    metrics_to_plot = {
        'tp_coverage': 'True Positive',
        'tn_coverage': 'True Negative',
        'fp_coverage': 'False Positive',
        'fn_coverage': 'False Negative'
    }
    colors = plt.cm.tab10.colors

    x = df_plot['actual_percent_uncertain_mean']

    for i, (metric_col, label) in enumerate(metrics_to_plot.items()):
        mean_col = f"{metric_col}_mean"
        std_col = f"{metric_col}_std"

        if mean_col in df_plot.columns and std_col in df_plot.columns:
            y = df_plot[mean_col]
            y_std = df_plot[std_col]
            color = colors[i % len(colors)]

            # Plot mean line
            plt.plot(x, y, '-o', label=f"{label} Coverage", color=color)

            # Plot shaded area for std dev
            plt.fill_between(x, y - y_std, y + y_std, alpha=0.15, color=color)

    plt.xlabel("Uncertain Volume (% of Total volume)")
    plt.ylabel("Mean Coverage Fraction")
    plt.title(f"{get_display_name(experiment_name)}")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.ylim(-0.05, 1.05)
    plt.xlim(0, 5)
    plt.legend(loc='best')
    plt.tight_layout()

    plot_filename = output_dir / f"{experiment_name}_coverage_vs_volume_percent.png"
    plt.savefig(plot_filename, dpi=150)
    plt.close()


def plot_combined_ueo_vs_volume(df_agg_all, output_dir, experiment_order=None):
    """
    Plots Mean UEO-Dice vs. Actual Uncertain Volume % for specified experiments.
    Calculates AUC(UEO-Dice, Threshold) for the caption.

    Args:
        df_agg_all: DataFrame with aggregated data
        output_dir: Directory to save the plot
        experiment_order: List of experiment names to plot in the desired order.
                         If None, plots all experiments found in the data.
    """
    plt.figure(figsize=(12, 8))

    # Use specified order if provided, otherwise use all experiments
    if experiment_order is not None:
        # Filter to only include experiments that exist in the data
        available_experiments = df_agg_all['experiment'].unique()
        experiments = [exp for exp in experiment_order if exp in available_experiments]
        if len(experiments) == 0:
            print("  [Warning] None of the specified experiments found in data. Using all available.")
            experiments = available_experiments
        elif len(experiments) < len(experiment_order):
            missing = [exp for exp in experiment_order if exp not in available_experiments]
            print(f"  [Warning] Some specified experiments not found in data: {missing}")
    else:
        experiments = df_agg_all['experiment'].unique()

    palette = sns.color_palette("tab10", len(experiments))
    markers = ['o', 's', '^', 'D', 'v', '>', '<', 'p', '*', 'h', '+', 'x', '1', '2']
    auc_results = {}

    for i, exp_name in enumerate(experiments):
        # Get data for this specific experiment, sorted by threshold for AUC calculation
        df_exp = df_agg_all[df_agg_all['experiment'] == exp_name].sort_values(by='entropy_threshold_mean')

        # Plot mean UEO vs Actual Percent Uncertain
        df_plot = df_exp.sort_values(by='actual_percent_uncertain_mean')  # Sort for line plot x-axis
        plt.plot(
            df_plot['actual_percent_uncertain_mean'],
            df_plot['ueo_dice_mean'],
            marker=markers[i % len(markers)],
            linestyle='-',
            color=palette[i % len(palette)],
            label=get_display_name(exp_name)  # Use mapped name
        )

        # Calculate AUC (UEO-Dice vs Threshold) for caption
        # Ensure thresholds are unique and sorted for AUC
        unique_thresholds = df_exp['actual_percent_uncertain_mean'].unique()
        unique_thresholds.sort()
        if len(unique_thresholds) > 1 and not df_exp['ueo_dice_mean'].isnull().all():
            # Average UEO if multiple points have same threshold (unlikely but possible)
            mean_ueo_at_threshold = df_exp.groupby('actual_percent_uncertain_mean')['ueo_dice_mean'].mean()
            auc_val = auc(mean_ueo_at_threshold.index, mean_ueo_at_threshold.values)
            auc_results[exp_name] = auc_val
        else:
            auc_results[exp_name] = np.nan

    plt.xlabel("Uncertain Volume (% of Total volume)")
    plt.ylabel("Mean UEO")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.ylim(bottom=0)
    plt.xlim(0, 5)


    # Place legend outside plot area
    plt.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize='small')
    plt.tight_layout(rect=[0, 0.05, 0.85, 1])  # Adjust layout: leave space at bottom for caption, right for legend

    # Save plot
    plot_filename = output_dir / "combined_ueo_vs_volume_percent.png"
    plt.savefig(plot_filename, dpi=150, bbox_inches='tight')
    print(f"  -> Saved Combined UEO plot: {plot_filename.name}")
    plt.close()


# --- Main Execution Block ---

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Plot UEO/Coverage vs Uncertain Volume % from analysis CSV."
    )
    parser.add_argument(
        "-csv", "--input_csv", type=str, required=True,
        help="Path to CSV from analyze_metrics_by_uncertain_volume_percent.py."
    )
    parser.add_argument(
        "-o", "--output_dir", type=str, required=True,
        help="Directory to save the output PNG plots."
    )
    parser.add_argument(
        "-e", "--experiments", type=str, nargs='+', default=None,
        help="List of experiment names to include in combined plot (in order). "
             "Example: -e baseline_prediction TTA_5 ensemble. "
             "If not specified, all experiments will be plotted."
    )
    args = parser.parse_args()

    input_csv_path = Path(args.input_csv)
    output_plot_dir = Path(args.output_dir)
    output_plot_dir.mkdir(parents=True, exist_ok=True)

    # --- Load Data ---
    try:
        df_full = pd.read_csv(input_csv_path)
        print(f"✅ Loaded data from {input_csv_path}")
        # Ensure required columns are present
        required_cols = ['experiment', 'patient', 'top_percent_uncertain', 'actual_percent_uncertain',
                         'entropy_threshold', 'ueo_dice', 'tp_coverage', 'tn_coverage',
                         'fp_coverage', 'fn_coverage']
        if not all(col in df_full.columns for col in required_cols):
            missing = [col for col in required_cols if col not in df_full.columns]
            raise ValueError(f"Input CSV is missing required columns: {missing}")
    except FileNotFoundError:
        print(f"❌ Error: Input CSV file not found at {input_csv_path}")
        exit(1)
    except ValueError as ve:
        print(f"❌ Error: {ve}")
        exit(1)
    except Exception as e:
        print(f"❌ Error loading CSV file: {e}")
        exit(1)

    # --- Aggregate Data ---
    # Metrics to aggregate
    metrics_to_agg = [
        'actual_percent_uncertain',  # Need mean for x-axis
        'entropy_threshold',  # Need mean for AUC calculation
        'ueo_dice',
        'tp_coverage', 'tn_coverage', 'fp_coverage', 'fn_coverage'
    ]
    # Define aggregation functions (mean and std for metrics, just mean for threshold/percent)
    agg_funcs = {}
    for metric in metrics_to_agg:
        agg_funcs[metric] = ['mean', 'std'] if metric not in ['actual_percent_uncertain', 'entropy_threshold'] else [
            'mean']

    print("Aggregating data...")
    # Group by experiment and the *target* percentile level
    try:
        df_agg = df_full.groupby(['experiment', 'top_percent_uncertain']).agg(agg_funcs)
        # Flatten MultiIndex columns
        df_agg.columns = ['_'.join(col).strip() for col in df_agg.columns.values]
        # Calculate std columns where only mean was calculated (will be NaN, but keeps structure)
        for metric in ['actual_percent_uncertain', 'entropy_threshold']:
            if f'{metric}_std' not in df_agg.columns:
                df_agg[f'{metric}_std'] = np.nan
        df_agg = df_agg.reset_index()
    except Exception as e:
        print(f"❌ Error during data aggregation: {e}")
        traceback.print_exc()
        exit(1)

    # --- Generate Plots ---
    experiments = df_agg['experiment'].unique()
    print(f"\nGenerating plots for {len(experiments)} experiments...")

    # Plot 1 & 2: Per-experiment plots
    for exp_name in tqdm(experiments, desc="Generating Experiment Plots"):
        df_exp_agg = df_agg[df_agg['experiment'] == exp_name].copy()
        if df_exp_agg.empty:
            print(f"  [Warning] No aggregated data found for {exp_name}. Skipping plots.")
            continue

        # Plotting functions assume columns like 'ueo_dice_mean', 'ueo_dice_std' etc.
        plot_experiment_ueo_vs_volume(df_exp_agg, exp_name, output_plot_dir)
        plot_experiment_coverage_vs_volume(df_exp_agg, exp_name, output_plot_dir)

    # Plot 3: Combined UEO plot
    print("\nGenerating combined UEO plot...")
    if args.experiments:
        print(f"  Using specified experiment order: {args.experiments}")
    else:
        print(f"  Using all {len(df_agg['experiment'].unique())} experiments found in data")
    plot_combined_ueo_vs_volume(df_agg, output_plot_dir, experiment_order=args.experiments)

    print("\n🏁 Plotting script finished.")