from pathlib import Path
import pandas as pd
from metrics_utils import load_nifti_image, align_prediction, dice_score, brier_score, ueo_score

class SegmentationEvaluator:
    """Evaluate segmentation metrics for a single experiment."""
    def __init__(self, experiment_path: Path):
        self.experiment_path = Path(experiment_path)
        self.pred_path = self.experiment_path / "results_folder" / "mask_img.nii.gz"
        self.gt_path = self.experiment_path / "results_folder" / "gt_img.nii.gz"
        self.pred, self.voxel_sizes = load_nifti_image(self.pred_path)
        self.gt, _ = load_nifti_image(self.gt_path)
        self.pred = align_prediction(self.pred, self.gt)

    def dice(self, threshold: float = 0.5) -> float:
        return dice_score(self.pred, self.gt, threshold)

    def brier(self, foreground_only=False, dist_max_mm=30) -> float:
        return brier_score(self.pred, self.gt, self.voxel_sizes, foreground_only, dist_max_mm)

    def ueo(self, uncertainty_threshold=0.3) -> float:
        return ueo_score(self.pred, self.gt, uncertainty_threshold)

def evaluate_experiment_metrics(experiment_path: Path) -> dict:
    """Evaluate all metrics for a given experiment."""
    evaluator = SegmentationEvaluator(experiment_path)
    return {
        "experiment": experiment_path.name,
        "dice": evaluator.dice(),
        "brier_score": evaluator.brier(),
        "ueo": evaluator.ueo()
    }

def evaluate_all_experiments(root_dir: Path, output_excel: Path):
    """Evaluate all experiments in a directory and save results to Excel."""
    results = []
    for exp_dir in sorted(root_dir.iterdir()):
        if not exp_dir.is_dir() or exp_dir.name.startswith("."):
            continue
        try:
            metrics = evaluate_experiment_metrics(exp_dir)
            results.append(metrics)
        except Exception as e:
            print(f"Error in {exp_dir.name}: {e}")
            results.append({"experiment": exp_dir.name, "dice": None, "brier_score": None, "ueo": None})
    df = pd.DataFrame(results)
    df.to_excel(output_excel, index=False)
    print(f"Results saved to {output_excel.resolve()}")
    return df