# Utility scripts

This directory contains helper scripts used by the analysis pipeline.

## Scripts

- `summarize_metrics_by_percent.py`: Summarize metrics by uncertain volume percent.
- `compute_thresholds.py`: Compute uncertainty thresholds from histograms.
- `fix_and_average_npz_files.py`: Repair and aggregate prediction archives.
- `test_zero_exclusion.py`: Validate zero-exclusion behavior.
- `verify_alignment.py`: Check image alignment between predictions and ground truth.

## Example

```bash
python scripts/utils/summarize_metrics_by_percent.py --help
```

