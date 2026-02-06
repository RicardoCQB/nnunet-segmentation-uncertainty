#!/usr/bin/env python3
"""
Script to summarize metrics from metrics_by_uncertain_volume_percent.csv.

This script reads the detailed metrics CSV file and creates a summary table where:
- Each row represents one experiment
- For each experiment, it averages ueo_dice, fp_coverage, and fn_coverage
  across all patients at 1%, 2%, and 5% uncertain volume thresholds

The output CSV has the following columns:
- experiment: Name of the experiment
- UEO_1%, UEO_2%, UEO_5%: Average UEO Dice scores at each percentage
- FP_coverage_1%, FP_coverage_2%, FP_coverage_5%: Average FP coverage at each percentage
- FN_coverage_1%, FN_coverage_2%, FN_coverage_5%: Average FN coverage at each percentage

Usage:
    python scripts/utils/summarize_metrics_by_percent.py
    python scripts/utils/summarize_metrics_by_percent.py --input path/to/metrics.csv --output path/to/summary.csv
"""

import pandas as pd
import argparse
from pathlib import Path


def summarize_metrics(input_csv, output_csv):
    """
    Read the metrics CSV and create a summary with averaged metrics per experiment.

    Args:
        input_csv: Path to the input metrics_by_uncertain_volume_percent.csv file
        output_csv: Path to save the output summary CSV file
    """
    # Read the CSV file
    print(f"Reading data from: {input_csv}")
    df = pd.read_csv(input_csv)

    # Define the percentages we want to extract (stored as 1.0, 2.0, 5.0 in the CSV)
    target_percentages = [0.5, 1.0, 2.0, 5.0]

    # Filter for rows at 1%, 2%, and 5%
    # Using a tolerance for floating point comparison
    tolerance = 0.001
    filtered_rows = []
    available_percentages = []

    for pct in target_percentages:
        mask = (df['top_percent_uncertain'] >= pct - tolerance) & \
               (df['top_percent_uncertain'] <= pct + tolerance)
        pct_df = df[mask]
        if len(pct_df) > 0:
            filtered_rows.append(pct_df)
            available_percentages.append(pct)
        else:
            print(f"Warning: No data found for {int(pct * 100)}% threshold")

    if not filtered_rows:
        print("Error: No data found for any of the target percentages!")
        return None

    df_filtered = pd.concat(filtered_rows)

    print(f"Found {len(df_filtered)} rows at target percentages: {[f'{int(p)}%' for p in available_percentages]}")

    # Group by experiment and top_percent_uncertain, then calculate mean
    grouped = df_filtered.groupby(['experiment', 'top_percent_uncertain']).agg({
        'ueo_dice': 'mean',
        'fp_coverage': 'mean',
        'fn_coverage': 'mean'
    }).reset_index()

    # Create a dictionary to store the results
    results = {}

    for exp in grouped['experiment'].unique():
        exp_data = grouped[grouped['experiment'] == exp]

        result_row = {'experiment': exp}

        # Extract metrics for each percentage
        for pct in target_percentages:
            pct_data = exp_data[
                (exp_data['top_percent_uncertain'] >= pct - tolerance) &
                (exp_data['top_percent_uncertain'] <= pct + tolerance)
            ]

            if len(pct_data) > 0:
                pct_label = f"{int(pct)}%"
                result_row[f'UEO_{pct_label}'] = pct_data['ueo_dice'].values[0]
                result_row[f'FP_coverage_{pct_label}'] = pct_data['fp_coverage'].values[0]
                result_row[f'FN_coverage_{pct_label}'] = pct_data['fn_coverage'].values[0]
            else:
                pct_label = f"{int(pct)}%"
                result_row[f'UEO_{pct_label}'] = None
                result_row[f'FP_coverage_{pct_label}'] = None
                result_row[f'FN_coverage_{pct_label}'] = None

        results[exp] = result_row

    # Convert to DataFrame with proper column order
    # Build column order dynamically based on available percentages
    column_order = ['experiment']
    for pct in available_percentages:
        pct_label = f"{int(pct)}%"
        column_order.append(f'UEO_{pct_label}')
    for pct in available_percentages:
        pct_label = f"{int(pct)}%"
        column_order.append(f'FP_coverage_{pct_label}')
    for pct in available_percentages:
        pct_label = f"{int(pct)}%"
        column_order.append(f'FN_coverage_{pct_label}')

    results_df = pd.DataFrame.from_dict(results, orient='index')
    results_df = results_df.reset_index(drop=True)

    # Only include columns that exist
    column_order = [col for col in column_order if col in results_df.columns]
    results_df = results_df[column_order]

    # Save to CSV
    print(f"\nSaving summary to: {output_csv}")
    results_df.to_csv(output_csv, index=False, float_format='%.6f')

    print("\nSummary statistics:")
    print(f"  Number of experiments: {len(results_df)}")
    print(f"  Experiments: {', '.join(results_df['experiment'].tolist())}")

    print("\nPreview of results:")
    print(results_df.to_string(index=False))

    return results_df


def main():
    parser = argparse.ArgumentParser(
        description='Summarize metrics by experiment from metrics_by_uncertain_volume_percent.csv'
    )
    parser.add_argument(
        '--input',
        type=str,
        default='normal_test_set_results_2/threshold_curves/metrics_by_uncertain_volume_percent.csv',
        help='Path to input CSV file (default: normal_test_set_results_2/threshold_curves/metrics_by_uncertain_volume_percent.csv)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='normal_test_set_results_2/threshold_curves/metrics_summary_by_experiment_05_1_2_5.csv',
        help='Path to output CSV file (default: normal_test_set_results_2/threshold_curves/metrics_summary_by_experiment.csv)'
    )

    args = parser.parse_args()

    # Convert to Path objects
    input_path = Path(args.input)
    output_path = Path(args.output)

    # Check if input file exists
    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        return 1

    # Create output directory if it doesn't exist
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Process the data
    summarize_metrics(input_path, output_path)

    print("\nDone!")
    return 0


if __name__ == '__main__':
    exit(main())

