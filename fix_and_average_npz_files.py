# fix_and_average_npz_folders.py

import os
import argparse
from pathlib import Path
import nibabel as nib
import numpy as np
import shutil
from tqdm import tqdm


def find_first_file(directory: Path, extension: str) -> Path | None:
    """Finds the first file with a given extension in a directory."""
    files = list(directory.glob(f"*{extension}"))
    if not files:
        return None

    # Filter out 'aug.nii.gz' if possible, to get the real case name
    filtered_nii = [p for p in files if p.name != "aug.nii.gz"]
    if filtered_nii:
        return filtered_nii[0]
    else:
        return files[0]  # Fallback to whatever is there (e.g., 'aug.nii.gz')


def fix_results_folder(patient_dir: Path):
    """
    Fixes a single patient's folder structure in-place.
    - Moves binary mask up.
    - Creates probabilistic mask from 'inference_base' .npz.
    - Deletes intermediate 'inference_*' folders.
    """
    results_folder = patient_dir / "results_folder"
    inference_base_dir = results_folder / "inference_base"

    # Target paths
    new_binary_mask_path = patient_dir / "original_mask.nii.gz"
    new_prob_mask_path = results_folder / "mask.nii.gz"
    old_binary_mask_path = results_folder / "mask.nii.gz"  # This is the 400KB one

    # 1. Check if 'inference_base' exists. If not, assume it's already fixed.
    if not inference_base_dir.is_dir():
        return  # Skip this patient

    # 2. Move the old binary mask up
    if old_binary_mask_path.exists() and old_binary_mask_path.stat().st_size < 1_000_000:  # Safety check for small file
        try:
            shutil.move(str(old_binary_mask_path), str(new_binary_mask_path))
        except Exception as e:
            print(f"  [ERROR] Failed to move binary mask for {patient_dir.name}: {e}")
            return
    elif new_binary_mask_path.exists():
        pass  # It's already been moved
    else:
        print(f"  [Warning] Could not find old binary mask to move in {results_folder}")

    # 3. Create new probabilistic mask from inference_base
    try:
        npz_path = find_first_file(inference_base_dir, ".npz")
        nii_ref_path = find_first_file(inference_base_dir, ".nii.gz")  # For affine/header

        if not npz_path or not nii_ref_path:
            print(f"  [ERROR] Missing .npz or .nii.gz ref in {inference_base_dir}")
            return

        # Load data
        npz_data = np.load(npz_path)
        ref_nii = nib.load(nii_ref_path)

        # Extract probabilities (channel 1 = foreground)
        if 'softmax_pred' in npz_data:
            prob_data = npz_data['softmax_pred'][1].astype(np.float32)
        elif 'probabilities' in npz_data:
            prob_data = npz_data['probabilities'][1].astype(np.float32)
        else:
            print(f"  [ERROR] No 'softmax_pred' or 'probabilities' key in {npz_path.name}")
            return

        # Create and save new NIfTI image
        prob_img = nib.Nifti1Image(prob_data, ref_nii.affine, ref_nii.header)
        nib.save(prob_img, new_prob_mask_path)

    except Exception as e:
        print(f"  [ERROR] Failed to create probabilistic mask for {patient_dir.name}: {e}")
        return

    # 4. Delete intermediate folders
    try:
        for dir_to_delete in results_folder.glob("inference_*"):
            if dir_to_delete.is_dir():
                shutil.rmtree(dir_to_delete)
    except Exception as e:
        print(f"  [ERROR] Failed to delete intermediate folders in {results_folder}: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="Clean up nnU-Net experiment folders by moving the baseline binary mask, "
                    "creating a new probabilistic mask from the baseline .npz, "
                    "and removing intermediate inference folders."
    )
    parser.add_argument(
        "-i", "--input_dir", type=str, required=True,
        help="The root prediction directory (e.g., 'predictions_external_test_set')."
    )
    # --- NEW ARGUMENT ---
    parser.add_argument(
        "-e", "--experiments", type=str, nargs='+', default=None,
        help="Optional: A space-separated list of specific experiment names to process. "
             "If not provided, all experiments will be processed."
    )
    # --- END NEW ARGUMENT ---
    args = parser.parse_args()
    root_dir = Path(args.input_dir)

    if not root_dir.is_dir():
        print(f"❌ Error: Input directory not found at {root_dir}")
        return

    print(f"Scanning for patient folders in: {root_dir}")

    # Find all patient directories
    all_patient_folders = [d for d in root_dir.glob("*/*") if d.is_dir() and d.name.startswith("AUTOMI_")]

    if not all_patient_folders:
        print("No patient folders (e.g., 'AUTOMI_*') found. Make sure your path is correct.")
        print("Expected structure: <input_dir>/<experiment_name>/<patient_id>")
        return

    # --- NEW FILTERING LOGIC ---
    if args.experiments:
        print(f"Filtering for {len(args.experiments)} specific experiment(s): {', '.join(args.experiments)}")
        exp_set_to_process = set(args.experiments)
        patient_folders_to_process = [
            d for d in all_patient_folders if d.parent.name in exp_set_to_process
        ]
    else:
        print("No specific experiments listed. Processing all found experiments.")
        patient_folders_to_process = all_patient_folders
    # --- END FILTERING LOGIC ---

    if not patient_folders_to_process:
        print("No patient folders match the criteria. Nothing to do.")
        return

    print(f"Found {len(patient_folders_to_process)} patient folders to process.")

    for patient_dir in tqdm(patient_folders_to_process, desc="Fixing Folders"):
        try:
            fix_results_folder(patient_dir)
        except Exception as e:
            print(f"  [FATAL ERROR] processing {patient_dir.name}: {e}")

    print("\n✅ Cleanup complete.")


if __name__ == "__main__":
    main()