import numpy as np
import nibabel as nib
from pathlib import Path
from scipy.ndimage import distance_transform_edt

def load_nifti_image(path: Path) -> tuple[np.ndarray, tuple]:
    """Load a NIfTI image and return data and voxel sizes."""
    nii = nib.load(str(path))
    data = nii.get_fdata().astype(np.float32)
    voxel_sizes = nii.header.get_zooms()[:3]
    return data, voxel_sizes

def align_prediction(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Align prediction to ground truth shape and orientation."""
    if pred.ndim == 4:
        pred = pred[1] if pred.shape[0] == 2 else pred[0]
    if pred.shape != gt.shape:
        if pred.shape[::-1] == gt.shape:
            pred = np.transpose(pred, (2, 1, 0))
        else:
            raise ValueError(f"Shape mismatch: pred {pred.shape}, gt {gt.shape}")
    return pred

def dice_score(pred: np.ndarray, gt: np.ndarray, threshold: float = 0.5) -> float:
    """Compute Dice coefficient between prediction and ground truth."""
    pred_bin = (pred >= threshold).astype(np.uint8)
    gt_bin = (gt >= 0.5).astype(np.uint8)
    intersection = np.sum(pred_bin * gt_bin)
    union = np.sum(pred_bin) + np.sum(gt_bin)
    return 2.0 * intersection / union if union > 0 else 0.0

def brier_score(pred: np.ndarray, gt: np.ndarray, voxel_sizes, foreground_only=False, dist_max_mm=30) -> float:
    """Compute Brier score for prediction and ground truth."""
    pred = np.clip(pred, 0.0, 1.0)
    gt_bin = (gt >= 0.5).astype(np.float32)
    if foreground_only:
        mask = gt_bin > 0
    elif dist_max_mm is not None:
        dist_map_voxel = distance_transform_edt(gt_bin == 0)
        dist_map_mm = dist_map_voxel * np.mean(voxel_sizes)
        mask = dist_map_mm <= dist_max_mm
    else:
        mask = np.ones_like(gt_bin, dtype=bool)
    return np.mean((pred[mask] - gt_bin[mask]) ** 2)

def ueo_score(pred: np.ndarray, gt: np.ndarray, uncertainty_threshold=0.3) -> float:
    """Compute Uncertainty-Error Overlap (UEO) score."""
    uncertainty_map = 1.0 - pred
    error_mask = (np.round(pred) != gt).astype(bool)
    uncertain_mask = uncertainty_map > uncertainty_threshold
    overlap = np.sum(uncertain_mask & error_mask)
    total_errors = np.sum(error_mask)
    return overlap / total_errors if total_errors > 0 else 0.0
