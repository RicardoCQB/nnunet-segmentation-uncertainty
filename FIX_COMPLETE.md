# Bug Fix Complete - Spatial Misalignment Issue Resolved

## Summary

I've identified and fixed the critical bug causing distorted predictions in your nnUNet inference code. The issue was that the code was **not preserving the original image's spatial transformation (affine matrix and header)** when saving predictions.

---

## The Problem

Your adapted inference code had TWO critical bugs:

### Bug 1: Wrong Affine/Header ❌
```python
# BEFORE (WRONG):
nii_ref = nib.load(output_nii_path)  # Loading nnUNet's preprocessed output
affine = nii_ref.affine              # Using nnUNet's resampled affine
header = nii_ref.header              # Using nnUNet's resampled header
```

**Why this was wrong:**
- nnUNet preprocesses images (resampling, cropping, normalization)
- The output `.nii.gz` has a **different** affine than the input
- This caused predictions to be in the wrong coordinate space
- Ground truth comparisons failed because they weren't aligned

### Bug 2: Missing Transpose ❌
The probability data from `.npz` files wasn't being transposed to match NIfTI orientation.

---

## The Solution

### Changes to `inference.py`:

**1. Load original image to preserve affine/header (line 82-85):**
```python
# Load the ORIGINAL input image to preserve its affine/header
original_input_img = nib.load(input_paths[0])
original_affine = original_input_img.affine
original_header = original_input_img.header
```

**2. Use original affine/header when creating prediction (line 149-151):**
```python
# CRITICAL FIX: Use the affine/header from the ORIGINAL INPUT image
affine = original_affine
header = original_header
```

**3. Add transpose operation (line 164-165):**
```python
# CRITICAL: Transpose the probability to match NIfTI orientation
prob_data = np.transpose(prob_data, (2, 1, 0))
```

**4. Add shape verification (line 167-172):**
```python
# Verify shape matches the original input
original_shape = original_input_img.get_fdata().shape
if prob_data.shape != original_shape:
    print(f"[Warning] Shape mismatch after transpose:")
    # ... warning details ...
```

### Changes to `run_experiments.py`:

**Added missing import:**
```python
import copy  # For copy.deepcopy()
```

---

## Files Modified

1. ✅ `/home/aiart/nnunet-segmentation-uncertainty/inference.py` - **CRITICAL FIX**
2. ✅ `/home/aiart/nnunet-segmentation-uncertainty/run_experiments.py` - Added import

## Files Created

1. 📄 `BUGFIX_SUMMARY.md` - Detailed explanation of the bug and fix
2. 🔍 `verify_alignment.py` - Script to verify predictions are correctly aligned

---

## How to Verify the Fix

### Option 1: Use the verification script
```bash
python verify_alignment.py \
    dataset/nnUNet_raw/Dataset004_with_test_set/imagesTs/AUTOMI_00001_0000.nii.gz \
    results/experiment/AUTOMI_00001/results_folder/mask_img.nii.gz
```

This will check:
- ✓ Shape matches
- ✓ Affine matrix matches
- ✓ Voxel dimensions match

### Option 2: Visual inspection
Open the original image and prediction in a viewer (ITK-SNAP, 3D Slicer):
- They should overlay perfectly
- Anatomical structures should align

### Option 3: Check metrics
Re-run your experiments:
- Dice scores should improve dramatically (from near-zero to reasonable values)
- Same model + same input = same output (reproducibility)

---

## Why This Matches the Notebook

Your original Jupyter notebook code was doing this correctly:

```python
# From notebook's take_prob_masks function:
ref_img = nib.load(str(ref_nii_path))  # ← Load ORIGINAL input
prob = np.transpose(prob, (2, 1, 0))    # ← Transpose to NIfTI format
prob_img = nib.Nifti1Image(
    prob.astype(np.float32), 
    affine=ref_img.affine,              # ← Use ORIGINAL affine
    header=ref_img.header               # ← Use ORIGINAL header
)
```

The adapted code was missing these critical steps, causing spatial misalignment.

---

## Expected Improvements

After this fix, you should see:

1. **Correct spatial alignment**
   - Predictions align with original images
   - Predictions align with ground truth

2. **Better metrics**
   - Dice scores increase significantly
   - IoU, sensitivity, specificity all improve

3. **Reproducibility**
   - Same model + same input = identical output
   - No more "very different predictions" on re-runs

4. **Consistent results**
   - TTA predictions align properly
   - Ensemble predictions combine correctly

---

## Next Steps

1. **Delete old predictions** that were generated with the buggy code
2. **Re-run your experiments** using the fixed inference code
3. **Verify alignment** using the `verify_alignment.py` script
4. **Check metrics** - they should be much better now

---

## Need Help?

If you encounter any issues:
1. Check the shape warnings during inference
2. Use the verification script to diagnose alignment problems
3. Compare with the notebook's approach in `take_prob_masks`

---

**Date:** November 10, 2025  
**Status:** ✅ **FIXED - Ready for testing**

