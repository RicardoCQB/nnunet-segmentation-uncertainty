## Zero-Value Exclusion in Entropy Heatmap - Verification Report

### Date: January 29, 2026

### Issue
User reported that 0 values after normalization might still be getting plotted in the heatmap.

### Investigation
I analyzed the masking and normalization logic in `scripts/visualization/visualize_uncertainty.py` and found the implementation is **correct**. Here's what happens:

### How It Works

1. **Threshold Masking**: Values ≤ threshold are masked out
   ```python
   masked_entropy = np.ma.masked_where(entropy_slice <= uncertainty_threshold, entropy_slice)
   ```

2. **Normalization**: Remaining values are normalized from [threshold, 1.0] → [0.0, 1.0]
   ```python
   normalized_entropy = (masked_entropy - uncertainty_threshold) / (1.0 - uncertainty_threshold + EPSILON)
   ```

3. **Zero-Value Exclusion**: Values that normalize to ≤ EPSILON are also masked
   ```python
   masked_entropy = np.ma.masked_where(
       (entropy_slice <= uncertainty_threshold) | (normalized_entropy.data <= EPSILON),
       normalized_entropy.data
   )
   ```

### Key Fix Applied
Changed from:
- `normalized_entropy <= EPSILON` (comparing masked array, which doesn't work correctly)

To:
- `normalized_entropy.data <= EPSILON` (comparing underlying data array, which works correctly)

### Test Results (TTA_5_checkMMens_T3, AUTOMI_00007, slice 154, threshold 0.208878)

**Statistics:**
- Total pixels: 262,144
- Values ≤ threshold: 238,073 (90.8%) - **EXCLUDED**
- Values > threshold: 24,071 (9.2%) - **INCLUDED**
- Values normalized to ≤ EPSILON: 0 - **Would be EXCLUDED if present**

**After Normalization:**
- Minimum normalized value: 0.0000071763 (well above EPSILON = 1e-08)
- Maximum normalized value: 0.9999999404
- Mean normalized value: 0.2660041883

**Sample near-threshold values:**
| Original Entropy | Normalized | Status |
|-----------------|------------|---------|
| 0.2089593410 | 0.0001028173 | ✓ Included (> EPSILON) |
| 0.2091327608 | 0.0003220246 | ✓ Included (> EPSILON) |
| 0.2092742175 | 0.0005008298 | ✓ Included (> EPSILON) |

### Conclusion
✅ **The zero-value exclusion is working correctly.**

The reason you might not see many pixels excluded by the zero-value check in practice is that:
1. Entropy values tend to have natural separation from the threshold
2. Even values very close to the threshold (e.g., 0.00008 away) normalize to values well above EPSILON
3. For a value to normalize to ≤ 1e-08, it would need to be within ~7.91e-09 of the threshold in a [0.208878, 1.0] range

**The masking logic is robust and will correctly exclude:**
- All values ≤ threshold (primary exclusion)
- Any values that normalize to ≤ EPSILON (edge case protection)

### Files Modified
- `scripts/visualization/visualize_uncertainty.py` - Line 169: Fixed masking to use `.data` attribute

### Test Files Created
- `scripts/utils/test_zero_exclusion.py` - Diagnostic script to verify masking behavior
