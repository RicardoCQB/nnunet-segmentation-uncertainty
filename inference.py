# inference.py
# This script uses predict_from_files and then combines
# the resulting .npz (probabilities) and .nii.gz (affine/header).

import os
from pathlib import Path
from typing import List, Union, Tuple, Optional
import torch
import numpy as np
import nibabel as nib
import shutil
from predict_from_raw_data import nnUNetPredictor

global_predictor_cache = {}


def get_predictor(
        model_path: str,
        device: torch.device,
        ensemble: bool = False,
        ce_checkpoint_list: Optional[List[str]] = None,
        ce_fold: Optional[int] = None,
        de_checkpoint_name: str = 'checkpoint_final.pth'
) -> nnUNetPredictor:
    """
    Initializes and caches nnUNetPredictor objects.
    """
    if ce_checkpoint_list:
        cache_key = (model_path, f"fold_{ce_fold}", tuple(ce_checkpoint_list), str(device))
    else:
        folds_to_use = tuple(range(5)) if ensemble else (0,)
        cache_key = (model_path, folds_to_use, de_checkpoint_name, str(device))

    if cache_key not in global_predictor_cache:
        predictor = nnUNetPredictor(
            tile_step_size=0.5,
            use_gaussian=True,
            use_mirroring=True,
            perform_everything_on_device=True,
            device=device,
            verbose=False,
            verbose_preprocessing=False,
            allow_tqdm=False
        )
        if ce_checkpoint_list:
            print(f"Initializing Checkpoint Ensemble predictor for: {model_path}")
            predictor.initialize_for_checkpoint_ensemble(
                model_path, ce_fold, ce_checkpoint_list
            )
        else:
            print(f"Initializing Deep Ensemble/Baseline predictor for: {model_path}")
            predictor.initialize_from_trained_model_folder(
                model_path, folds_to_use, de_checkpoint_name
            )
        global_predictor_cache[cache_key] = predictor
    return global_predictor_cache[cache_key]


def run_nnunet_inference(
        input_paths: List[Path],
        output_dir: Path,
        config: dict,
        # We no longer need affine/header args
) -> List[Path]:
    """
    Runs nnU-Net prediction using the predict_from_files API.
    This saves a binary .nii.gz and a probabilistic .npz file.
    This function then combines them and overwrites the .nii.gz
    with the probabilistic data.
    """

    # 1. Pop all relevant keys from the config dict
    model_path = config.pop('model_path')
    gpu_id = config.pop('gpu_id')
    tta_level = config.pop('T', 1.0)
    ce_checkpoint_list = config.pop('ce_checkpoint_list', None)
    ce_fold = config.pop('ce_fold', None)
    ensemble = config.pop('ensemble', False)
    de_checkpoint_name = config.pop('de_checkpoint', 'checkpoint_final.pth')
    save_logits = config.pop('save_logits', False)

    # 1b. Load the ORIGINAL input image to preserve its affine/header
    original_input_img = nib.load(input_paths[0])
    original_affine = original_input_img.affine
    original_header = original_input_img.header

    # 2. Set up device and environment
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    device = torch.device('cuda')

    # 3. Get the initialized predictor
    try:
        predictor = get_predictor(
            model_path=model_path,
            device=device,
            ensemble=ensemble,
            ce_checkpoint_list=ce_checkpoint_list,
            ce_fold=ce_fold,
            de_checkpoint_name=de_checkpoint_name
        )
    except Exception as e:
        print(f"--- ERROR initializing predictor on GPU {gpu_id} ---")
        print(f"Error: {e}")
        print("--------------------------------------------------")
        raise e

    # 4. Set custom parameters
    predictor.temperature = tta_level
    predictor.save_logits = save_logits

    # 5. Format inputs/outputs for the API
    list_of_lists = [[str(p) for p in input_paths]]

    filename = input_paths[0].name
    if filename.endswith(".nii.gz"):
        prefix = filename[:-len(".nii.gz")]
    else:
        prefix = filename
    if prefix.endswith("_0000"): prefix = prefix[:-len("_0000")]

    output_filename_truncated = [str(output_dir / prefix)]
    output_dir.mkdir(parents=True, exist_ok=True)

    # 6. Run prediction (this saves binary .nii.gz and prob .npz)
    print(f"Running prediction for {prefix} on GPU {gpu_id} (T={tta_level})...")
    predictor.predict_from_files(
        list_of_lists_or_source_folder=list_of_lists,
        output_folder_or_list_of_truncated_output_files=output_filename_truncated,
        save_probabilities=True,  # MUST be True to save the .npz
        overwrite=True,
        num_processes_preprocessing=2,
        num_processes_segmentation_export=2,
        folder_with_segs_from_prev_stage=None,
        num_parts=1,
        part_id=0
    )

    # 7. --- FIX: Combine .npz and .nii.gz ---
    output_nii_path = Path(output_filename_truncated[0] + ".nii.gz")
    output_npz_path = Path(output_filename_truncated[0] + ".npz")

    if not output_nii_path.exists() or not output_npz_path.exists():
        print(f"[Error] Prediction finished but .nii.gz or .npz file is missing.")
        print(f"Looked for: {output_nii_path}")
        print(f"Looked for: {output_npz_path}")
        return []

    try:
        # CRITICAL FIX: Use the affine/header from the ORIGINAL INPUT image
        # NOT from nnUNet's output (which has been resampled/preprocessed)
        affine = original_affine
        header = original_header

        # Load the probabilities from the .npz
        npz_data = np.load(output_npz_path)
        if 'softmax_pred' in npz_data:
            prob_data = npz_data['softmax_pred'][1].astype(np.float32)
        elif 'probabilities' in npz_data:
            prob_data = npz_data['probabilities'][1].astype(np.float32)
        else:
            raise KeyError("Cannot find 'softmax_pred' or 'probabilities' in .npz file.")

        # CRITICAL: Transpose the probability to match NIfTI orientation
        # nnUNet outputs in (C, H, W, D) format, but NIfTI expects (D, W, H)
        prob_data = np.transpose(prob_data, (2, 1, 0))

        # Verify shape matches the original input
        original_shape = original_input_img.get_fdata().shape
        if prob_data.shape != original_shape:
            print(f"[Warning] Shape mismatch after transpose:")
            print(f"  Probability shape: {prob_data.shape}")
            print(f"  Original image shape: {original_shape}")
            print(f"  This may cause spatial misalignment!")

        # Create new NIfTI object with prob data + ORIGINAL affine/header
        prob_img = nib.Nifti1Image(prob_data, affine, header)

        # Overwrite the binary .nii.gz file with the probabilistic one
        nib.save(prob_img, output_nii_path)
        print(f"  -> Probabilistic mask saved to: {output_nii_path.name}")

        # Delete the .npz file to save space
        os.remove(output_npz_path)

        return [output_nii_path]  # Return the path to the probabilistic .nii.gz

    except Exception as e:
        print(f"--- ERROR during .npz/.nii.gz combination ---")
        print(f"Error: {e}")
        return []