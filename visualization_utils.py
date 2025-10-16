# visualization_utils.py

import os
import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt, binary_erosion


# --- Data Loading and Caching ---

def scan_experiments(base_path):
    """Scans a directory for experiment and image subdirectories."""
    exps = sorted(d for d in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, d)))
    imgs = {
        e: sorted(d for d in os.listdir(os.path.join(base_path, e)) if os.path.isdir(os.path.join(base_path, e, d)))
        for e in exps
    }
    return exps, imgs


def get_volume_shape(exp_path, exp, img_id):
    """Gets the shape of the original NIfTI volume for a given case."""
    orig_path = os.path.join(exp_path, exp, img_id, 'results_folder', 'original_img.nii.gz')
    return nib.load(orig_path).shape


def load_and_align(mask_path, gt_path):
    """Loads prediction and ground truth, aligning them if necessary."""
    pred_nii = nib.load(mask_path)
    gt_nii = nib.load(gt_path)
    pred = pred_nii.get_fdata()
    if pred.ndim == 4:
        pred = pred[1] if pred.shape[0] == 2 else pred[0]

    gt = gt_nii.get_fdata()
    if pred.shape != gt.shape and pred.shape[::-1] == gt.shape:
        pred = np.transpose(pred, (2, 1, 0))

    return (nib.Nifti1Image(pred, pred_nii.affine), nib.Nifti1Image(gt, gt_nii.affine))


def extract_treshold_from_exp(excel_path, sel_exp):
    """Extracts the optimal uncertainty threshold from the analysis Excel file."""
    df = pd.read_excel(excel_path)
    df_indexed = df.set_index("experiment")
    return df_indexed.loc[sel_exp, "optimal_threshold"]


# --- Image Processing and Layer Preparation ---

def best_crop(mask2d, h_vox, w_vox):
    """Finds the best crop window by maximizing the number of foreground pixels."""
    h, w = mask2d.shape
    h_vox, w_vox = min(h_vox, h), min(w_vox, w)

    # Find candidate windows with the most foreground pixels
    max_cnt, cands = -1, []
    for y0 in range(h - h_vox + 1):
        for x0 in range(w - w_vox + 1):
            cnt = np.count_nonzero(mask2d[y0:y0 + h_vox, x0:x0 + w_vox])
            if cnt > max_cnt:
                max_cnt, cands = cnt, [(x0, y0)]
            elif cnt == max_cnt:
                cands.append((x0, y0))

    if not cands or max_cnt <= 0:  # If no foreground or empty, return centered crop
        y0, x0 = (h - h_vox) // 2, (w - w_vox) // 2
    else:  # Choose the candidate closest to the center
        cx, cy = w / 2, h / 2
        best_cand, min_dist_sq = None, float('inf')
        for x_cand, y_cand in cands:
            dist_sq = (x_cand + w_vox / 2 - cx) ** 2 + (y_cand + h_vox / 2 - cy) ** 2
            if dist_sq < min_dist_sq:
                min_dist_sq = dist_sq
                best_cand = (x_cand, y_cand)
        x0, y0 = best_cand

    return x0, x0 + w_vox, y0, y0 + h_vox


def compute_uncertainty_map(prob_map_2d, rescale_thresh):
    """Calculates a rescaled entropy-based uncertainty map."""
    p = np.clip(prob_map_2d, 0, 1)
    entropy = -(p * np.log2(p + 1e-10) + (1 - p) * np.log2(1 - p + 1e-10))
    entropy[p < 1e-5] = 0
    entropy[p > 1 - 1e-5] = 0

    # Rescale entropy based on the optimal threshold
    max_entropy = entropy.max()
    if max_entropy > rescale_thresh:
        # Scale values above threshold to [0, 1]
        uncertainty = np.where(entropy >= rescale_thresh, (entropy - rescale_thresh) / (max_entropy - rescale_thresh),
                               0)
    else:
        uncertainty = np.zeros_like(entropy)

    return uncertainty.astype(np.float32)


def compute_border_weight_mask(seg2d, dr, dc, d_thresh_mm, eps=1e-3):
    """Computes a weight mask to suppress uncertainty at segmentation borders."""
    if not np.any(seg2d): return np.ones_like(seg2d, dtype=np.float32)

    eroded = binary_erosion(seg2d.astype(bool))
    border = seg2d.astype(bool) & ~eroded
    dist_mm = distance_transform_edt(~border, sampling=(dr, dc))

    denom = np.exp(d_thresh_mm) - 1 if d_thresh_mm > 0 else 1
    weight = np.where(
        dist_mm >= d_thresh_mm, 1.0, (np.exp(dist_mm) - 1) / denom
    )
    weight[border] = eps
    return weight.astype(np.float32)


def prepare_layers(path, exp, img, crop_mm, best_thr, viz_mode, border_dist_mm, view, slice_idx):
    """Main function to load, process, and prepare all data layers for plotting."""
    base = os.path.join(path, exp, img, 'results_folder')
    orig_nii = nib.load(os.path.join(base, 'original_img.nii.gz'))
    mask_nii, gt_nii = load_and_align(
        os.path.join(base, 'mask_img.nii.gz'),
        os.path.join(base, 'gt_img.nii.gz')
    )

    axis_map = {"Axial": (2, (orig_nii.header.get_zooms()[:2])),
                "Coronal": (1, (orig_nii.header.get_zooms()[0], orig_nii.header.get_zooms()[2])),
                "Sagittal": (0, (orig_nii.header.get_zooms()[1], orig_nii.header.get_zooms()[2]))}

    axis, (dr, dc) = axis_map[view]

    # Slice the data
    slicers = [slice(None)] * 3
    slicers[axis] = slice_idx
    orig_sl = np.asarray(orig_nii.dataobj[tuple(slicers)])
    gt_sl = np.asarray(gt_nii.dataobj[tuple(slicers)])
    ms_sl = np.asarray(mask_nii.dataobj[tuple(slicers)])

    # Crop to ROI
    h_vox, w_vox = int(crop_mm / dr), int(crop_mm / dc)
    x0, x1, y0, y1 = best_crop(gt_sl, h_vox, w_vox)
    orig_c, gt_c, ms_c = orig_sl[y0:y1, x0:x1], gt_sl[y0:y1, x0:x1], ms_sl[y0:y1, x0:x1]

    # Compute layers
    unc_c = compute_uncertainty_map(ms_c, best_thr)
    seg_c = (ms_c > 0.5).astype(np.uint8)
    if viz_mode == "No Borders":
        weight = compute_border_weight_mask(seg_c, dr, dc, border_dist_mm)
        unc_c *= weight

    # Transpose and get extent for plotting
    orig_t, gt_t, seg_t, unc_t = orig_c.T, gt_c.T, seg_c.T, unc_c.T
    extent = [0, orig_t.shape[1] * dc, 0, orig_t.shape[0] * dr]

    return {"orig": orig_t, "gt": gt_t, "seg": seg_t, "unc": unc_t, "extent": extent}