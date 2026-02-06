# nnunet-segmentation-uncertainty

This repository contains nnUNet-based segmentation experiments and uncertainty analysis utilities.

## Repository structure

- `scripts/latex_generation/`: LaTeX table generation utilities.
- `scripts/analysis/`: Metrics calculation and analysis pipelines.
- `scripts/visualization/`: Plotting and visualization tools.
- `scripts/utils/`: Helper scripts and small utilities.
- Core modules remain at the repository root (e.g., `inference.py`, `run_experiments.py`).

## Quick usage

Examples (run from the repository root):

```bash
python scripts/utils/summarize_metrics_by_percent.py --input path/to/metrics.csv --output path/to/summary.csv
python scripts/latex_generation/latex_summary_uncertain_volume.py --summary_csv path/to/summary.csv --metrics_csv path/to/metrics.csv --output_tex output.tex
python scripts/visualization/plot_threshold_curves_uncertain_volumes.py -csv path/to/metrics.csv -o output_dir/
```

See the README files in each `scripts/` subdirectory for more details.

