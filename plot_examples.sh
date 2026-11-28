#!/bin/bash
# Example usage scripts for scripts/visualization/plot_threshold_curves_uncertain_volumes.py
#
# This shows different ways to use the selective experiment plotting feature

# Set your paths
CSV_FILE="results/analysis.csv"
OUTPUT_BASE="output_plots"

# Example 1: Plot ALL experiments (default)
echo "=== Example 1: All experiments ==="
python scripts/visualization/plot_threshold_curves_uncertain_volumes.py \
    -csv "$CSV_FILE" \
    -o "${OUTPUT_BASE}/all_experiments/"

# Example 2: Compare baseline with different temperatures
echo -e "\n=== Example 2: Temperature comparison ==="
python scripts/visualization/plot_threshold_curves_uncertain_volumes.py \
    -csv "$CSV_FILE" \
    -o "${OUTPUT_BASE}/temperature_comparison/" \
    -e baseline_prediction baseline_prediction_T1_5 baseline_prediction_T3

# Example 3: Compare TTA methods at T1.5
echo -e "\n=== Example 3: TTA methods at T1.5 ==="
python scripts/visualization/plot_threshold_curves_uncertain_volumes.py \
    -csv "$CSV_FILE" \
    -o "${OUTPUT_BASE}/tta_t1_5/" \
    -e baseline_prediction_T1_5 TTA_5_T1_5

# Example 4: Compare ensemble methods
echo -e "\n=== Example 4: Ensemble comparison ==="
python scripts/visualization/plot_threshold_curves_uncertain_volumes.py \
    -csv "$CSV_FILE" \
    -o "${OUTPUT_BASE}/ensemble_comparison/" \
    -e baseline_prediction ensemble TTA_5_ensemble

# Example 5: Compare checkpoint ensembles
echo -e "\n=== Example 5: Checkpoint ensemble comparison ==="
python scripts/visualization/plot_threshold_curves_uncertain_volumes.py \
    -csv "$CSV_FILE" \
    -o "${OUTPUT_BASE}/checkpoint_ensemble/" \
    -e baseline_prediction checkMMens TTA_5_checkMMens

# Example 6: Best performing methods (custom selection)
echo -e "\n=== Example 6: Best methods ==="
python scripts/visualization/plot_threshold_curves_uncertain_volumes.py \
    -csv "$CSV_FILE" \
    -o "${OUTPUT_BASE}/best_methods/" \
    -e baseline_prediction \
       TTA_5_ensemble_T1_5 \
       TTA_5_checkMMens_T1_5

# Example 7: All T1.5 methods
echo -e "\n=== Example 7: All T1.5 methods ==="
python scripts/visualization/plot_threshold_curves_uncertain_volumes.py \
    -csv "$CSV_FILE" \
    -o "${OUTPUT_BASE}/all_t1_5/" \
    -e baseline_prediction_T1_5 \
       TTA_5_T1_5 \
       ensemble_T1_5 \
       TTA_5_ensemble_T1_5 \
       checkMMens_T1_5 \
       TTA_5_checkMMens_T1_5

# Example 8: Effect of TTA (with and without)
echo -e "\n=== Example 8: TTA effect ==="
python scripts/visualization/plot_threshold_curves_uncertain_volumes.py \
    -csv "$CSV_FILE" \
    -o "${OUTPUT_BASE}/tta_effect/" \
    -e baseline_prediction TTA_5 \
       ensemble TTA_5_ensemble \
       checkMMens TTA_5_checkMMens

echo -e "\n✅ All example plots generated!"
