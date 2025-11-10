# Critical Bug Fix: Spatial Misalignment in Predictions

## Problem Identified

The inference code was producing **distorted predictions** that didn't align with the ground truth, causing poor quantitative metrics. The issue was in the `inference.py` file.

## Root Causes

### 1. **Wrong Affine/Header Used** ❌
The code was using the affine transformation and header from **nnUNet's output** instead of the **original input image**.

**What was happening:**
```python
# WRONG - Using nnUNet's resampled output
nii_ref = nib.load(output_nii_path)  # This is nnUNet's output
affine = nii_ref.affine
header = nii_ref.header
```

**Why this is wrong:**
- nnUNet preprocesses images (resampling, cropping, etc.)
- The output `.nii.gz` has a different affine transformation than the input
- Using this affine causes spatial misalignment with the original image space

**The fix:**
```python
# CORRECT - Using the original input's affine/header
original_input_img = nib.load(input_paths[0])  # Load original input
original_affine = original_input_img.affine
original_header = original_input_img.header
# ... later ...
prob_img = nib.Nifti1Image(prob_data, original_affine, original_header)
```

### 2. **Missing Transpose Operation** ❌
The probability data from nnUNet's `.npz` file was not being transposed to match NIfTI orientation.

**The fix:**
```python
# CRITICAL: Transpose the probability to match NIfTI orientation
# nnUNet outputs in (C, H, W, D) format, but NIfTI expects (D, W, H)
prob_data = np.transpose(prob_data, (2, 1, 0))
```

## What Was Changed

### File: `inference.py`

1. **Added loading of original input image** (line ~82-85):
   - Load the original input to preserve its affine and header
   - Store these before nnUNet preprocessing happens

2. **Added transpose operation** (line ~165):
   - Transpose probabilities from nnUNet format to NIfTI format
   - Added shape verification to catch mismatches

3. **Use original affine/header** (line ~150-151):
   - Replace nnUNet's affine/header with the original input's
   - This ensures predictions align with the original image space

### File: `run_experiments.py`

1. **Added missing import**:
   - Added `import copy` for the `copy.deepcopy()` function

## How This Matches the Notebook

The Jupyter notebook code was doing this correctly:

```python
# From the notebook's take_prob_masks function:
ref_img = nib.load(str(ref_nii_path))  # Load ORIGINAL input
prob = np.transpose(prob, (2, 1, 0))   # Transpose to NIfTI format
prob_img = nib.Nifti1Image(prob.astype(np.float32), 
                          affine=ref_img.affine,      # Use ORIGINAL affine
                          header=ref_img.header)      # Use ORIGINAL header
```

The adapted inference code was missing these critical steps.

## Expected Results

After this fix:
- ✅ Predictions will be in the same spatial coordinate system as the input
- ✅ Predictions will align correctly with ground truth
- ✅ Quantitative metrics (Dice, IoU, etc.) should improve dramatically
- ✅ Running the same model multiple times will produce consistent results

## Testing Recommendation

To verify the fix works:

1. **Visual inspection**: Overlay prediction on original image - they should align
2. **Quantitative check**: Metrics should be reasonable (not near-zero Dice scores)
3. **Consistency check**: Same input + same model = same output

## Files Modified

- `/home/aiart/nnunet-segmentation-uncertainty/inference.py` - **CRITICAL FIX**
- `/home/aiart/nnunet-segmentation-uncertainty/run_experiments.py` - Added missing import

---
**Date:** November 10, 2025

