# Analysis scripts

This directory contains evaluation and analysis scripts for experiments.

## Scripts

- `calculate_quantitative_metrics.py`: Compute per-patient and summary metrics.
- `calculate_threshold_curves.py`: Build threshold curves for uncertainty metrics.
- `calculate_threshold_curves_uncertain_volume.py`: Metrics at uncertain volume percentiles.
- `calculate_auc.py`: Compute normalized AUC from per-patient curves.
- `analyze_entropy_distribution.py`: Analyze entropy distributions across categories.
- `analyze_voxel_counts.py`: Compute TP/FP/FN/TN voxel counts.

## Example

```bash
python scripts/analysis/calculate_quantitative_metrics.py --help
```

