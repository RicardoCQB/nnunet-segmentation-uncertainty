# visualize_uncertainty.py
# (Keep imports and load_and_align the same)
import argparse
from pathlib import Path
import traceback
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap, to_rgba

EPSILON = 1e-8

# (Keep load_and_align function the same)
def load_and_align(pred_path: Path, gt_path: Path) -> tuple[np.ndarray, np.ndarray, tuple]:
    """Loads prediction and ground truth NIfTI images and ensures they are aligned."""
    pred_nii = nib.load(str(pred_path))
    gt_nii = nib.load(str(gt_path))
    pred = pred_nii.get_fdata().astype(np.float32)
    gt = gt_nii.get_fdata().astype(np.float32)
    if pred.ndim == 4:
        pred = pred[1] if pred.shape[0] == 2 else pred[0]
    if pred.shape != gt.shape:
        if pred.shape[::-1] == gt.shape:
            pred = np.transpose(pred, (2, 1, 0))
        else:
            raise ValueError(f"Shape mismatch: pred {pred.shape}, gt {gt.shape}")
    return pred, gt, pred_nii.header.get_zooms()[:3]


def plot_uncertainty_overlap_slice(
    original_img: np.ndarray,
    pred_prob: np.ndarray,
    gt_binary: np.ndarray,
    uncertainty_threshold: float, # This threshold is now applied to entropy
    slice_index: int,
    axis_view: int,
    output_path: Path
):
    """
    Generates and saves two 2D plots using ENTROPY for uncertainty:
    1. The overlap of entropy-based uncertainty and errors.
    2. The raw entropy map overlaid on the original image.
    """
    # --- MODIFICATION: Calculate Entropy ---
    p = np.clip(pred_prob, EPSILON, 1.0 - EPSILON)
    entropy_map = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    entropy_map = np.nan_to_num(entropy_map)
    # --- END MODIFICATION ---

    pred_binary = (pred_prob >= 0.5).astype(bool)
    gt_binary = (gt_binary >= 0.5).astype(bool)
    error_mask = pred_binary != gt_binary
    # --- MODIFICATION: Threshold Entropy Map ---
    uncertain_mask = entropy_map > uncertainty_threshold # Binary mask based on entropy threshold
    # --- END MODIFICATION ---
    overlap_mask = error_mask & uncertain_mask
    fp_mask = error_mask & pred_binary
    fn_mask = error_mask & (~pred_binary)

    # Prepare slicing
    slicers = [slice(None)] * 3
    slicers[axis_view] = slice_index

    # Extract 2D slices and transpose
    orig_slice = original_img[tuple(slicers)].T
    gt_slice = gt_binary[tuple(slicers)].T
    error_slice = error_mask[tuple(slicers)].T
    uncertain_slice_mask = uncertain_mask[tuple(slicers)].T # Thresholded binary entropy mask slice
    entropy_slice_map = entropy_map[tuple(slicers)].T      # Raw entropy score slice
    overlap_slice = overlap_mask[tuple(slicers)].T
    fp_slice = fp_mask[tuple(slicers)].T
    fn_slice = fn_mask[tuple(slicers)].T

    # Calculate UEO-Dice for this slice using the entropy-based uncertain mask
    intersection_slice = np.sum(overlap_slice)
    size_U_slice = np.sum(uncertain_slice_mask) # Size of the thresholded ENTROPY region
    size_E_slice = np.sum(error_slice)
    denominator_slice = size_U_slice + size_E_slice
    ueo_dice_slice = (2.0 * intersection_slice) / denominator_slice if denominator_slice > 0 else 0.0

    view_names = {0: "Sagittal", 1: "Coronal", 2: "Axial"}
    base_title = f"Slice {slice_index} ({view_names.get(axis_view, 'Unknown')}), Entropy Thresh={uncertainty_threshold:.3f}" # Updated label

    # --- Plot 1: Overlap Visualization (using entropy threshold) ---
    fig_overlap, ax_overlap = plt.subplots(figsize=(10, 10))
    # (Plotting code for background, GT, FP, FN remains the same)
    ax_overlap.imshow(orig_slice, cmap='gray', origin='lower')
    ax_overlap.contour(gt_slice, levels=[0.5], colors='lime', linewidths=0.8, alpha=0.9)
    fp_overlay = np.ma.masked_where(~fp_slice, fp_slice)
    fn_overlay = np.ma.masked_where(~fn_slice, fn_slice)
    ax_overlap.imshow(fp_overlay, cmap='Reds', alpha=0.5, origin='lower', vmin=0, vmax=1)
    ax_overlap.imshow(fn_overlay, cmap='Oranges', alpha=0.5, origin='lower', vmin=0, vmax=1)

    # Use the entropy-thresholded mask for cyan contour
    ax_overlap.contour(uncertain_slice_mask, levels=[0.5], colors='cyan', linewidths=0.7, linestyles='dashed', alpha=0.8)

    # Magenta overlap remains the same logic (Error & Uncertain)
    magenta_transparent = to_rgba('magenta', alpha=0.6)
    transparent = (0, 0, 0, 0)
    overlap_cmap = ListedColormap([transparent, magenta_transparent])
    overlap_int = overlap_slice.astype(int)
    ax_overlap.imshow(overlap_int, cmap=overlap_cmap, origin='lower', vmin=0, vmax=1)

    # Update legend label
    legend_elements = [
        mpatches.Patch(facecolor='red', alpha=0.5, label='False Positive (Error)'),
        mpatches.Patch(facecolor='orange', alpha=0.5, label='False Negative (Error)'),
        mpatches.Patch(facecolor='magenta', alpha=0.6, label='Uncertain Error (Overlap)'),
        plt.Line2D([0], [0], color='lime', lw=1, label='Ground Truth'),
        plt.Line2D([0], [0], color='cyan', lw=0.7, linestyle='dashed', label=f'Uncertain (Entropy > {uncertainty_threshold:.3f})') # Updated label
    ]
    ax_overlap.legend(handles=legend_elements, loc='upper right', fontsize='small')
    ax_overlap.set_title(f"Uncertainty-Error Overlap (Entropy Threshold)\n{base_title}, Slice UEO-Dice={ueo_dice_slice:.4f}") # Updated title
    ax_overlap.axis('off')
    plt.tight_layout()

    # Save overlap figure
    try:
        output_path_overlap = output_path
        output_path_overlap.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path_overlap, dpi=150, bbox_inches='tight')
        print(f"✅ Overlap visualization saved to: {output_path_overlap}")
    except Exception as e: print(f"❌ Failed to save overlap plot: {e}")
    plt.close(fig_overlap)


    # --- Plot 2: Entropy Map Visualization ---
    fig_unc, ax_unc = plt.subplots(figsize=(10, 10))
    ax_unc.imshow(orig_slice, cmap='gray', origin='lower')

    # Overlay the raw ENTROPY map
    unc_display_threshold = 0.01 # Show entropy slightly above 0
    masked_entropy = np.ma.masked_where(entropy_slice_map < unc_display_threshold, entropy_slice_map)
    # Entropy ranges from 0 to 1 (max at p=0.5)
    im_unc = ax_unc.imshow(masked_entropy, cmap='plasma', alpha=0.6, origin='lower', vmin=0.0, vmax=1.0)

    # Update colorbar label
    cbar = fig_unc.colorbar(im_unc, ax=ax_unc, fraction=0.046, pad=0.04)
    cbar.set_label('Uncertainty (Entropy)')

    # Update title
    ax_unc.set_title(f"Uncertainty Map (Entropy)\n{base_title}")
    ax_unc.axis('off')
    plt.tight_layout()

    # Save entropy map figure
    try:
        output_path_unc = output_path.with_name(f"{output_path.stem}_entropy_map.png") # Update filename
        plt.savefig(output_path_unc, dpi=150, bbox_inches='tight')
        print(f"✅ Entropy map visualization saved to: {output_path_unc}")
    except Exception as e: print(f"❌ Failed to save entropy map plot: {e}")
    plt.close(fig_unc)


# (Keep the __main__ block the same)
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Visualize uncertainty-error overlap for a specific patient slice."
    )
    # --- Arguments ---
    parser.add_argument( "-i", "--input_dir", type=str, required=True, help="Root directory containing all experiment folders.")
    parser.add_argument( "-e", "--experiment_name", type=str, required=True, help="Name of the specific experiment subfolder.")
    parser.add_argument( "-p", "--patient_id", type=str, required=True, help="ID of the patient subfolder (e.g., 'AUTOMI_001').")
    parser.add_argument( "-t", "--threshold", type=float, required=True, help="Uncertainty threshold to use for visualization (e.g., 0.3).")
    parser.add_argument( "-o", "--output_dir", type=str, required=True, help="Directory to save the output PNG image.")
    parser.add_argument( "-s", "--slice", type=int, default=None, help="Index of the slice to visualize (default: middle axial slice).")
    parser.add_argument( "-a", "--axis", type=int, default=2, choices=[0, 1, 2], help="Axis to slice along (0=Sagittal, 1=Coronal, 2=Axial, default: 2).")
    args = parser.parse_args()

    # Construct paths
    root = Path(args.input_dir)
    exp_dir = root / args.experiment_name
    case_dir = exp_dir / args.patient_id
    results_folder = case_dir / "results_folder"
    pred_path = results_folder / "mask_img.nii.gz"
    gt_path = results_folder / "gt_img.nii.gz"
    orig_path = results_folder / "original_img.nii.gz"
    output_filename = f"{args.experiment_name}_{args.patient_id}_thresh{args.threshold:.2f}_axis{args.axis}_slice{args.slice or 'mid'}.png"
    output_path_base = Path(args.output_dir) / output_filename # Base path

    # Basic checks & Data Loading
    if not pred_path.exists() or not gt_path.exists():
        print(f"❌ Error: Prediction or GT file not found in {results_folder}")
        exit(1)

    original_data = None
    if not orig_path.exists():
        print(f"⚠️ Warning: Original image file not found at {orig_path}. Using gray background.")
        try:
             # Get shape from prediction to create background
             temp_nii = nib.load(str(pred_path))
             original_data = np.full(temp_nii.shape, 128, dtype=np.uint8) # Use uint8 for gray
        except Exception as e:
             print(f"❌ Error: Could not load prediction NIfTI for shape info: {e}")
             exit(1)
    else:
         original_data = nib.load(str(orig_path)).get_fdata()

    print(f"Processing: {args.experiment_name}/{args.patient_id}")
    print(f"Threshold: {args.threshold:.2f}")

    try:
        pred_data, gt_data, _ = load_and_align(pred_path, gt_path)

        # Align original image if necessary
        if original_data is not None:
            if original_data.ndim == 4: original_data = original_data[..., 0]
            if original_data.shape != gt_data.shape:
                if original_data.shape[::-1] == gt_data.shape:
                    original_data = np.transpose(original_data, (2, 1, 0))
                else:
                     print(f"⚠️ Warning: Original image shape {original_data.shape} mismatch GT {gt_data.shape}.")
                     # Fallback to gray background if alignment fails
                     original_data = np.full(pred_data.shape, 128, dtype=np.uint8)


        # Determine slice index
        if args.slice is None:
            slice_idx = pred_data.shape[args.axis] // 2
        else:
            slice_idx = args.slice
            if not (0 <= slice_idx < pred_data.shape[args.axis]):
                print(f"❌ Error: Slice index {slice_idx} out of bounds for axis {args.axis} (size: {pred_data.shape[args.axis]})")
                exit(1)

        print(f"Visualizing slice {slice_idx} along axis {args.axis}")

        # Generate plots
        plot_uncertainty_overlap_slice(
            original_img=original_data,
            pred_prob=pred_data,
            gt_binary=gt_data,
            uncertainty_threshold=args.threshold,
            slice_index=slice_idx,
            axis_view=args.axis,
            output_path=output_path_base # Pass base path
        )

    except FileNotFoundError as e: print(f"❌ Error loading file: {e}")
    except ValueError as e: print(f"❌ Data loading/processing error: {e}")
    except Exception as e: print(f"❌ An unexpected error occurred:"); traceback.print_exc()