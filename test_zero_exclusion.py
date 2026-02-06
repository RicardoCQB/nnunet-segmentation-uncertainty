#!/usr/bin/env python3
"""
Test script to verify that 0 values are properly excluded from entropy visualization.
"""

import numpy as np
import nibabel as nib
from pathlib import Path

EPSILON = 1e-8

# Load the data
input_dir = Path("/home/lmondo/Code/experiments_folder/final_experiments")
experiment = "TTA_5_checkMMens_T3"
patient = "AUTOMI_00007"
threshold = 0.208878
slice_idx = 154
axis = 2

# Load prediction
pred_path = input_dir / experiment / patient / "results_folder" / "mask_img.nii.gz"
pred_nii = nib.load(str(pred_path))
pred = pred_nii.get_fdata().astype(np.float32)
if pred.ndim == 4:
    pred = pred[1] if pred.shape[0] == 2 else pred[0]

# Calculate entropy
p = np.clip(pred, EPSILON, 1.0 - EPSILON)
entropy_map = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
entropy_map = np.nan_to_num(entropy_map)

# Extract slice
slicers = [slice(None)] * 3
slicers[axis] = slice_idx
entropy_slice = entropy_map[tuple(slicers)].T

print("=" * 70)
print("ENTROPY SLICE ANALYSIS")
print("=" * 70)
print(f"Experiment: {experiment}")
print(f"Patient: {patient}")
print(f"Slice: {slice_idx} (axis {axis})")
print(f"Threshold: {threshold:.6f}")
print()

# Original entropy statistics
print("Original Entropy Statistics:")
print(f"  Min: {entropy_slice.min():.6f}")
print(f"  Max: {entropy_slice.max():.6f}")
print(f"  Mean: {entropy_slice.mean():.6f}")
print(f"  Std: {entropy_slice.std():.6f}")
print()

# Values around threshold
values_at_threshold = np.sum(np.abs(entropy_slice - threshold) < EPSILON)
values_below_threshold = np.sum(entropy_slice <= threshold)
values_above_threshold = np.sum(entropy_slice > threshold)

print("Threshold Analysis:")
print(f"  Values exactly at threshold (within EPSILON): {values_at_threshold}")
print(f"  Values <= threshold: {values_below_threshold}")
print(f"  Values > threshold: {values_above_threshold}")
print()

# Simulate the masking and normalization
masked_entropy = np.ma.masked_where(entropy_slice <= threshold, entropy_slice)
print(f"After thresholding (values > {threshold:.6f}):")
print(f"  Unmasked pixels: {masked_entropy.count()}")
print()

if masked_entropy.count() > 0:
    # Normalize
    normalized_entropy = (masked_entropy - threshold) / (1.0 - threshold + EPSILON)

    print("After normalization:")
    print(f"  Min (of unmasked): {normalized_entropy.min():.10f}")
    print(f"  Max (of unmasked): {normalized_entropy.max():.10f}")
    print(f"  Mean (of unmasked): {normalized_entropy.mean():.10f}")
    print()

    # Check for near-zero values
    near_zero_count = np.sum(normalized_entropy.data <= EPSILON)
    exactly_zero_count = np.sum(normalized_entropy.data == 0.0)

    print(f"Values in normalized data:")
    print(f"  Exactly 0: {exactly_zero_count}")
    print(f"  <= EPSILON ({EPSILON}): {near_zero_count}")
    print()

    # Apply final mask (excluding near-zero values)
    final_mask = (entropy_slice <= threshold) | (normalized_entropy.data <= EPSILON)
    final_masked = np.ma.masked_where(final_mask, normalized_entropy.data)

    print("After excluding near-zero values:")
    print(f"  Remaining unmasked pixels: {final_masked.count()}")
    print(f"  Pixels excluded by zero-removal: {masked_entropy.count() - final_masked.count()}")

    if final_masked.count() > 0:
        print(f"  New min (of unmasked): {final_masked.min():.10f}")
        print(f"  New max (of unmasked): {final_masked.max():.10f}")
        print(f"  New mean (of unmasked): {final_masked.mean():.10f}")
    print()

    # Show some example values near the threshold
    print("Sample values near threshold:")
    near_threshold_mask = (entropy_slice > threshold) & (entropy_slice < threshold + 0.01)
    near_threshold_original = entropy_slice[near_threshold_mask][:10]
    near_threshold_indices = np.where(near_threshold_mask)

    if len(near_threshold_original) > 0:
        print(f"  Found {len(near_threshold_original)} values between {threshold:.6f} and {threshold+0.01:.6f}")
        for i in range(min(5, len(near_threshold_original))):
            orig_val = near_threshold_original[i]
            norm_val = (orig_val - threshold) / (1.0 - threshold + EPSILON)
            included = "✓ INCLUDED" if norm_val > EPSILON else "✗ EXCLUDED"
            print(f"    Original: {orig_val:.10f} → Normalized: {norm_val:.10f} {included}")

print()
print("=" * 70)
print("CONCLUSION")
print("=" * 70)
print("The masking is working correctly if:")
print("  1. Near-zero values (≤ EPSILON) are identified")
print("  2. They are excluded from the final visualization")
print("  3. The minimum displayed value is > EPSILON")
print("=" * 70)
