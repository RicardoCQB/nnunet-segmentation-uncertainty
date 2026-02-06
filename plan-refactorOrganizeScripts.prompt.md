# Plan: Refactor and Organize nnUNet Uncertainty Analysis Codebase

This repository contains multiple duplicate and similar scripts evolved from different Jupyter notebooks. The goal is to consolidate, organize, and archive unused scripts into a clean, maintainable structure with scripts organized by purpose (LaTeX table generation, analysis/evaluation, visualization, etc.).

## Steps

### 1. Identify and remove duplicate scripts

Compare `calculate_quantitative_metrics.py` vs `calculate_quantitative_metrics_daniele.py`, `calculate_threshold_curves_uncertain_volume.py` vs `calculate_threshold_curves_uncertain_volume_daniele.py`, and `plot_threshold_curves.py` vs `plot_threshold_curves2.py`. Keep the most recent/complete versions (non-daniele and version 2 files appear to be the latest) and commit removed scripts for version control backup.

**Duplicates to archive:**
- `calculate_quantitative_metrics_daniele.py` (keep `calculate_quantitative_metrics.py`)
- `calculate_threshold_curves_uncertain_volume_daniele.py` (keep `calculate_threshold_curves_uncertain_volume.py`)
- `plot_threshold_curves.py` (keep `plot_threshold_curves2.py`)
- `plot_threshold_curves_uncertain_volume.py` (keep `plot_threshold_curves_uncertain_volumes2.py`)
- `plot_threshold_curves_uncertain_volumes_daniele.py` (keep `plot_threshold_curves_uncertain_volumes2.py`)

### 2. Create organized folder structure

Establish the following directory structure:

```
scripts/
├── latex_generation/      # LaTeX table generation scripts
├── analysis/              # Metric calculation and evaluation scripts
├── visualization/         # Plotting and visualization scripts
└── utils/                 # Helper and summary scripts
```

**scripts/latex_generation/** - All LaTeX table generation scripts:
- `latex_summary_uncertain_volume.py` (from root)
- `summarize_auc_table.py` (from root)
- `latex_summary.py` (from `normal_test_set_results_2/quantitative_metrics/`)

**scripts/analysis/** - Metric calculation and evaluation scripts:
- `calculate_quantitative_metrics.py` (from root)
- `calculate_threshold_curves.py` (from root)
- `calculate_threshold_curves_uncertain_volume.py` (from root)
- `calculate_auc.py` (from root)
- `analyze_entropy_distribution.py` (from root)
- `analyze_voxel_counts.py` (from root)

**scripts/visualization/** - Plotting scripts:
- `plot_threshold_curves2.py` (from root, rename to `plot_threshold_curves.py`)
- `plot_threshold_curves_uncertain_volumes2.py` (from root, rename to `plot_threshold_curves_uncertain_volumes.py`)
- `visualize_uncertainty.py` (from root)
- `batch_visualize_uncertainty.py` (from root)

**scripts/utils/** - Helper/summary scripts:
- `summarize_metrics_by_percent.py` (from root)
- `compute_thresholds.py` (from root)
- `fix_and_average_npz_files.py` (from root)
- `test_zero_exclusion.py` (from root)
- `verify_alignment.py` (from root)

### 3. Preserve core pipeline modules

Keep core modules at root level:
- `inference.py` - Core inference functionality
- `uncertainty.py` - Uncertainty calculation utilities
- `utils.py` - General utilities for augmentation/transformation
- `nnunet.py` - nnUNet-specific functionality
- `predict_from_raw_data.py` - Prediction interface
- `run_experiments.py` - Main experiment runner
- `run_inference_pipeline.py` - Inference pipeline orchestration
- `python_api.py` - Python API interface
- `TotalSegmentator.py` - TotalSegmentator integration
- `metrics_utils.py` - Metrics calculation utilities
- `visualization_utils.py` - Visualization helper functions
- `app.py` - Streamlit application
- `plot_examples.sh` - Shell script for plotting examples

### 4. Consolidate redundant plotting scripts

Before archiving, verify that `plot_threshold_curves_uncertain_volumes2.py` contains all functionality from:
- `plot_threshold_curves_uncertain_volume.py`
- `plot_threshold_curves_uncertain_volumes_daniele.py`

If any unique functionality exists in the older versions, merge it into the version 2 script before archiving.

### 5. Update import paths and documentation

After reorganization:

1. **Update import statements** in moved scripts to reflect new locations
2. **Create README.md** in each `scripts/` subdirectory documenting:
   - Script purposes
   - Input/output formats
   - Usage examples
   - Dependencies between scripts
3. **Update root documentation** - Modify `ZERO_EXCLUSION_VERIFICATION.md` or create new `README.md` with:
   - New directory structure
   - Quick start guide
   - Script organization rationale

### 6. Create archive and commit changes

1. **Create archive directory**: `.archive/YYYY-MM-DD/` with timestamp
2. **Move duplicate/old versions** to archive with original directory structure preserved
3. **Commit the cleanup** with descriptive message:
   ```
   Refactor: Organize scripts into functional directories and archive duplicates
   
   - Move analysis scripts to scripts/analysis/
   - Move visualization scripts to scripts/visualization/
   - Move LaTeX generation scripts to scripts/latex_generation/
   - Move utility scripts to scripts/utils/
   - Archive duplicate versions (_daniele, version 1) to .archive/
   - Update import paths in moved scripts
   - Add README.md to each script directory
   ```
4. **Create git tag** (optional): `v2.0-refactor` for this major refactor milestone

## Further Considerations

### 1. Testing before removal

**Question:** Should we run a comparison test between duplicate scripts (e.g., `calculate_quantitative_metrics.py` vs `_daniele.py`) to verify they produce identical or near-identical outputs before archiving?

**Benefit:** Ensures no functionality loss during cleanup.

**Approach:** Run both versions on a small test dataset and compare outputs using diff or numerical comparison.

### 2. LaTeX script consolidation

**Issue:** The three LaTeX generation scripts share significant code:
- Statistical tests (Friedman, Kruskal-Wallis, Wilcoxon, Mann-Whitney)
- FDR correction (Benjamini-Hochberg)
- Nomenclature mapping (experiment name display)
- LaTeX escaping and formatting

**Proposal:** Refactor shared code into `scripts/utils/latex_helpers.py` containing:
- `perform_statistical_tests()` - Unified statistical testing
- `apply_fdr_correction()` - FDR correction utility
- `get_experiment_display_name()` - Centralized nomenclature mapping
- `escape_latex()` - LaTeX string escaping
- `format_latex_table()` - Common table formatting utilities

**Benefit:** Reduces code duplication (~200-300 lines per script), makes maintenance easier, ensures consistency across tables.

### 3. Results directory cleanup

**Issue:** The `normal_test_set_results*` and `corrections_test_set_results*` directories contain both:
- Data outputs (CSVs, plots)
- Analysis scripts (`latex_summary.py`)

**Questions:**
- Should analysis scripts be moved to `scripts/` directories?
- Should we establish a convention: `results/` for outputs only, `scripts/` for all code?
- Should we create a `notebooks/` directory for any exploratory analysis?

**Proposal:** Move `normal_test_set_results_2/quantitative_metrics/latex_summary.py` to `scripts/latex_generation/` and update any paths/scripts that reference it.

## Summary

This refactor will:
1. ✅ Remove 5 duplicate scripts (archived, not deleted)
2. ✅ Organize 20+ scripts into 4 logical categories
3. ✅ Keep 15 core modules at root level
4. ✅ Improve maintainability and discoverability
5. ✅ Preserve all functionality via git archive
6. ⚠️ Requires import path updates and testing
7. 💡 Enables future consolidation of shared code

**Estimated effort:** 2-3 hours for file moves, import updates, and documentation; +1-2 hours if implementing shared LaTeX helpers.

