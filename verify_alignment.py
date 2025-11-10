#!/usr/bin/env python3
"""
Quick test to verify the affine/header fix is working correctly.
This script checks if predictions are using the correct spatial transformations.
"""

import nibabel as nib
import numpy as np
from pathlib import Path

def verify_prediction_alignment(original_image_path, prediction_path):
    """
    Verify that a prediction has the same affine and header as the original image.

    Args:
        original_image_path: Path to the original input image
        prediction_path: Path to the prediction mask

    Returns:
        bool: True if aligned, False otherwise
    """
    print(f"\n{'='*60}")
    print("Verifying Prediction Alignment")
    print(f"{'='*60}")

    # Load images
    orig_img = nib.load(original_image_path)
    pred_img = nib.load(prediction_path)

    # Check shapes
    orig_shape = orig_img.shape
    pred_shape = pred_img.shape
    print(f"\nShape Check:")
    print(f"  Original: {orig_shape}")
    print(f"  Prediction: {pred_shape}")
    shapes_match = orig_shape == pred_shape
    print(f"  Match: {'✓ YES' if shapes_match else '✗ NO'}")

    # Check affine
    orig_affine = orig_img.affine
    pred_affine = pred_img.affine
    print(f"\nAffine Check:")
    affine_match = np.allclose(orig_affine, pred_affine, rtol=1e-5)
    print(f"  Match: {'✓ YES' if affine_match else '✗ NO'}")

    if not affine_match:
        print(f"\n  Original affine:\n{orig_affine}")
        print(f"\n  Prediction affine:\n{pred_affine}")
        print(f"\n  Difference:\n{orig_affine - pred_affine}")

    # Check voxel dimensions
    orig_pixdim = orig_img.header['pixdim'][1:4]
    pred_pixdim = pred_img.header['pixdim'][1:4]
    print(f"\nVoxel Dimensions:")
    print(f"  Original: {orig_pixdim}")
    print(f"  Prediction: {pred_pixdim}")
    pixdim_match = np.allclose(orig_pixdim, pred_pixdim, rtol=1e-5)
    print(f"  Match: {'✓ YES' if pixdim_match else '✗ NO'}")

    # Overall result
    all_match = shapes_match and affine_match and pixdim_match
    print(f"\n{'='*60}")
    if all_match:
        print("✓ PASSED: Prediction is correctly aligned with original image!")
    else:
        print("✗ FAILED: Prediction is NOT aligned with original image!")
        print("  This indicates the affine/header bug is still present.")
    print(f"{'='*60}\n")

    return all_match


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 3:
        print("Usage: python verify_alignment.py <original_image.nii.gz> <prediction.nii.gz>")
        print("\nExample:")
        print("  python verify_alignment.py dataset/nnUNet_raw/Dataset004_with_test_set/imagesTs/AUTOMI_00001_0000.nii.gz \\")
        print("                              results/baseline/AUTOMI_00001/results_folder/mask_img.nii.gz")
        sys.exit(1)

    original_path = sys.argv[1]
    prediction_path = sys.argv[2]

    if not Path(original_path).exists():
        print(f"Error: Original image not found: {original_path}")
        sys.exit(1)

    if not Path(prediction_path).exists():
        print(f"Error: Prediction not found: {prediction_path}")
        sys.exit(1)

    is_aligned = verify_prediction_alignment(original_path, prediction_path)
    sys.exit(0 if is_aligned else 1)

