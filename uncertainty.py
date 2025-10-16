# in uncertainty.py
import numpy as np
import nibabel as nib
from pathlib import Path


def average_predictions(prediction_files: list[Path | nib.Nifti1Image]) -> nib.Nifti1Image:
    """Computes the voxel-wise mean of multiple prediction volumes."""
    if not prediction_files:
        raise ValueError("Prediction list cannot be empty.")

    arrays = []
    ref_img = None

    for pred in prediction_files:
        img = nib.load(pred) if isinstance(pred, (str, Path)) else pred
        if ref_img is None:
            ref_img = img
        arrays.append(img.get_fdata())

    stacked_data = np.stack(arrays, axis=0)
    avg_data = np.mean(stacked_data, axis=0)

    return nib.Nifti1Image(avg_data.astype(np.float32), ref_img.affine, ref_img.header)