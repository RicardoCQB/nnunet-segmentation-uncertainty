# LaTeX generation scripts

This directory contains scripts that generate LaTeX tables from analysis outputs.

## Scripts

- `latex_summary.py`: Builds Dice/ECE/Brier summary tables with statistical tests.
- `latex_summary_uncertain_volume.py`: Builds uncertain-volume summary tables with statistical tests.
- `summarize_auc_table.py`: Generates mean±std AUC tables and LaTeX output. CSV ouput is saved to be used in the `latex_summary.py` script for statistical testing.

## Shared utilities

All LaTeX generation scripts use helper functions from `scripts/utils/latex_helpers.py`:

- `apply_fdr_correction()`: Benjamini-Hochberg FDR correction
- `escape_latex()`: LaTeX string escaping for special characters
- `get_experiment_display_name()`: Centralized nomenclature mapping
- `perform_statistical_tests()`: Unified statistical testing (Friedman, Kruskal-Wallis, Wilcoxon, Mann-Whitney)
- `NOMENCLATURE_MAP`: Shared experiment naming convention

## Example

```bash
python scripts/latex_generation/latex_summary_uncertain_volume.py --summary_csv path/to/summary.csv --metrics_csv path/to/metrics.csv --output_tex output.tex
```
