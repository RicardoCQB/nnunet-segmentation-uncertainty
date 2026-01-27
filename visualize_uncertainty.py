# visualize_uncertainty.py

import argparse
from pathlib import Path
import traceback
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap, to_rgba

EPSILON = 1e-8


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


def normalize_ct(img_data: np.ndarray, min_hu: float, max_hu: float) -> np.ndarray:
    """
    Clips the CT image to a specific Hounsfield Unit (HU) window
    and normalizes it to [0, 1] for display.
    """
    clipped = np.clip(img_data, min_hu, max_hu)
    norm_data = (clipped - min_hu) / (max_hu - min_hu)
    return norm_data


def plot_uncertainty_overlap_slice(
        original_img: np.ndarray,
        pred_prob: np.ndarray,
        gt_binary: np.ndarray,
        uncertainty_threshold: float,
        slice_index: int,
        axis_view: int,
        output_path: Path,
        patient_id: str,
        alpha: float = 0.6,
        clip_min: float = -150,
        clip_max: float = 250,
        prediction_render: str = "contour"
):
    """
    Generates a plot with windowed CT background and overlays.

    Args:
        prediction_render: 'contour' (default) draws dashed contour, 'fill' draws a semi-transparent mask,
                           'none' omits prediction overlay.
    """
    # 1. Calculate Entropy Map
    p = np.clip(pred_prob, EPSILON, 1.0 - EPSILON)
    entropy_map = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    entropy_map = np.nan_to_num(entropy_map)

    # 2. Prepare masks
    pred_binary = (pred_prob >= 0.5).astype(bool)
    gt_binary = (gt_binary >= 0.5).astype(bool)

    # 3. Prepare slicing
    slicers = [slice(None)] * 3
    slicers[axis_view] = slice_index

    # Extract 2D slices and transpose
    orig_slice = original_img[tuple(slicers)].T
    gt_slice = gt_binary[tuple(slicers)].T
    pred_slice = pred_binary[tuple(slicers)].T
    entropy_slice = entropy_map[tuple(slicers)].T

    # Window/Normalize the CT slice
    ct_slice_norm = normalize_ct(orig_slice, clip_min, clip_max)

    # 4. Threshold the entropy slice
    masked_entropy = np.ma.masked_where(entropy_slice <= uncertainty_threshold, entropy_slice)

    # --- Plotting ---
    fig, ax = plt.subplots(figsize=(12, 12))

    # 1. Base Image (Windowed CT)
    ax.imshow(ct_slice_norm, cmap='gray', origin='lower', zorder=1, vmin=0, vmax=1)

    # 2. Ground Truth (Green) -> THICKER
    if np.any(gt_slice):
        ax.contour(
            gt_slice,
            levels=[0.5],
            colors='lime',
            linewidths=2.5,  # <-- INCREASED from 2.0
            zorder=2
        )

    # 3. Prediction (Cyan) -> CYAN and THICKER or filled area
    if np.any(pred_slice):
        if prediction_render == "contour":
            ax.contour(
                pred_slice,
                levels=[0.5],
                colors='cyan',
                linewidths=2.5,
                linestyles='dashed',
                zorder=2
            )
        elif prediction_render == "fill":
            pred_mask = np.ma.masked_where(~pred_slice, pred_slice)
            ax.imshow(
                pred_mask,
                cmap=ListedColormap([to_rgba('cyan', 0.0), to_rgba('cyan', 0.35)]),
                origin='lower',
                zorder=2
            )

    # 4. Uncertainty Heatmap
    im_unc = ax.imshow(masked_entropy, cmap='plasma', alpha=alpha, origin='lower', vmin=0.0, vmax=1.0, zorder=3)

    # --- Legend & Colorbar ---
    legend_elements = [
        plt.Line2D([0], [0], color='lime', lw=2.5, label='Ground Truth'),
    ]

    if prediction_render == "contour" and np.any(pred_slice):
        legend_elements.append(
            plt.Line2D([0], [0], color='cyan', lw=2.5, linestyle='dashed', label='Prediction')
        )
    elif prediction_render == "fill" and np.any(pred_slice):
        legend_elements.append(
            mpatches.Patch(color=to_rgba('cyan', 0.35), label='Prediction')
        )

    legend_elements.append(mpatches.Patch(color='purple', alpha=alpha, label=f'tau = {uncertainty_threshold:.6f}'))

    ax.legend(handles=legend_elements, loc='upper right', fontsize=18, framealpha=0.9)

    cbar = fig.colorbar(im_unc, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=12)
    cbar.set_label('Uncertainty (Entropy)', fontsize=18)

    # Title
    view_names = {0: "Sagittal", 1: "Coronal", 2: "Axial"}
    axis_name = view_names.get(axis_view, 'Unknown')
    title_str = f"{patient_id} - Slice {slice_index} - {axis_name}"
    ax.set_title(title_str, fontsize=22, fontweight='bold')

    ax.axis('off')
    plt.tight_layout()

    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"✅ Visualization saved to: {output_path}")
    except Exception as e:
        print(f"❌ Failed to save plot: {e}")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize prediction, GT, and thresholded entropy map on CT slice.")
    parser.add_argument("-i", "--input_dir", type=str, required=True,
                        help="Root directory containing all experiment folders.")
    parser.add_argument("-e", "--experiment_name", type=str, required=True,
                        help="Name of the specific experiment subfolder.")
    parser.add_argument("-p", "--patient_id", type=str, required=True, help="ID of the patient subfolder.")
    parser.add_argument("-t", "--threshold", type=float, required=True, help="Entropy threshold (0.0 - 1.0).")
    parser.add_argument("-o", "--output_dir", type=str, required=True, help="Directory to save the output PNG image.")
    parser.add_argument("-s", "--slice", type=int, default=None, help="Index of the slice to visualize.")
    parser.add_argument("-a", "--axis", type=int, default=2, choices=[0, 1, 2], help="Axis (0=Sag, 1=Cor, 2=Ax).")
    parser.add_argument("--alpha", type=float, default=0.6, help="Transparency of overlay (0.0-1.0).")
    parser.add_argument("--clip_min", type=float, default=-150, help="Min HU value for CT windowing.")
    parser.add_argument("--clip_max", type=float, default=250, help="Max HU value for CT windowing.")

    args = parser.parse_args()

    # Construct paths
    root = Path(args.input_dir)
    exp_dir = root / args.experiment_name
    case_dir = exp_dir / args.patient_id
    results_folder = case_dir / "results_folder"
    pred_path = results_folder / "mask_img.nii.gz"
    gt_path = results_folder / "gt_img.nii.gz"
    orig_path = results_folder / "original_img.nii.gz"

    slice_label = args.slice if args.slice is not None else 'mid'
    output_base = f"{args.experiment_name}_{args.patient_id}_thresh{args.threshold:.2f}_axis{args.axis}_slice{slice_label}"
    pred_area_path = Path(args.output_dir) / f"{output_base}_predarea.png"
    no_pred_path = Path(args.output_dir) / f"{output_base}_no_pred.png"

    # Basic checks
    if not pred_path.exists():
        pred_path_alt = results_folder / "mask.nii.gz"
        if pred_path_alt.exists():
            pred_path = pred_path_alt
        else:
            print(f"❌ Error: Prediction file not found in {results_folder}")
            exit(1)

    if not gt_path.exists():
        print(f"❌ Error: GT file not found in {results_folder}")
        exit(1)

    original_data = None
    if not orig_path.exists():
        print(f"⚠️ Warning: Original image file not found at {orig_path}. Using gray background.")
        try:
            temp_nii = nib.load(str(pred_path))
            original_data = np.full(temp_nii.shape, 128, dtype=np.float32)
        except Exception as e:
            print(f"❌ Error: Could not load prediction NIfTI for shape info: {e}")
            exit(1)
    else:
        original_data = nib.load(str(orig_path)).get_fdata()

    print(f"Processing: {args.experiment_name}/{args.patient_id}")

    try:
        pred_data, gt_data, _ = load_and_align(pred_path, gt_path)

        if original_data is not None:
            if original_data.ndim == 4: original_data = original_data[..., 0]
            if original_data.shape != gt_data.shape:
                if original_data.shape[::-1] == gt_data.shape:
                    original_data = np.transpose(original_data, (2, 1, 0))
                else:
                    print(f"⚠️ Warning: Original image shape {original_data.shape} mismatch GT {gt_data.shape}.")
                    original_data = np.zeros(pred_data.shape, dtype=np.float32)

        if args.slice is None:
            slice_idx = pred_data.shape[args.axis] // 2
        else:
            slice_idx = args.slice
            if not (0 <= slice_idx < pred_data.shape[args.axis]):
                print(f"❌ Error: Slice index {slice_idx} out of bounds.")
                exit(1)

        print(f"Visualizing slice {slice_idx} along axis {args.axis}")

        plot_uncertainty_overlap_slice(
            original_img=original_data,
            pred_prob=pred_data,
            gt_binary=gt_data,
            uncertainty_threshold=args.threshold,
            slice_index=slice_idx,
            axis_view=args.axis,
            output_path=pred_area_path,
            patient_id=args.patient_id,
            alpha=args.alpha,
            clip_min=args.clip_min,
            clip_max=args.clip_max,
            prediction_render="fill"
        )

        plot_uncertainty_overlap_slice(
            original_img=original_data,
            pred_prob=pred_data,
            gt_binary=gt_data,
            uncertainty_threshold=args.threshold,
            slice_index=slice_idx,
            axis_view=args.axis,
            output_path=no_pred_path,
            patient_id=args.patient_id,
            alpha=args.alpha,
            clip_min=args.clip_min,
            clip_max=args.clip_max,
            prediction_render="none"
        )

    except Exception as e:
        print(f"❌ An unexpected error occurred:");
        traceback.print_exc()