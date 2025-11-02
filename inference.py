# inference.py
# This script now uses the nnUNetPredictor API (predict_single_npy_array)
# This avoids multiprocessing pool issues with 'properties' dictionaries.

import os
from pathlib import Path
from typing import List, Union, Tuple, Optional
import torch
import numpy as np
import nibabel as nib
from predict_from_raw_data import nnUNetPredictor

# Global cache to store initialized predictors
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
                model_path,
                ce_fold,
                ce_checkpoint_list
            )
        else:
            print(f"Initializing Deep Ensemble/Baseline predictor for: {model_path}")
            folds_to_use = tuple(range(5)) if ensemble else (0,)
            predictor.initialize_from_trained_model_folder(
                model_path,
                folds_to_use,
                de_checkpoint_name
            )

        global_predictor_cache[cache_key] = predictor

    return global_predictor_cache[cache_key]


def run_nnunet_inference(
        input_paths: List[Path],
        output_dir: Path,
        config: dict,
        # --- ADDED: Pass affine/header directly ---
        affine: np.ndarray,
        header
        # --- END ADDED ---
) -> List[Path]:
    """
    A unified function to run nnU-Net prediction using the Python API.
    'config' dict contains all necessary parameters.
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
        print(f"Config (pruned): {config}")
        print(f"Error: {e}")
        print("--------------------------------------------------")
        raise e

    # 4. Set custom parameters (Temperature, Save Logits)
    predictor.temperature = tta_level
    predictor.save_logits = save_logits  # Note: predict_single_npy_array may not support this

    # 5. Load image data and create properties
    input_image_data = nib.load(input_paths[0]).get_fdata().astype(np.float32)
    # nnU-Net requires (channels, x, y, z)
    if input_image_data.ndim == 3:
        input_image_data = input_image_data[None, ...]  # Add channel dimension

    # Get spacing from header
    spacing = header.get_zooms()[:3]

    # Create the properties dict nnU-Net expects
    properties = {
        'spacing': spacing,
        # We pass affine/header here for saving, not for preprocessing
        'nibabel_affine': affine,
        'nibabel_header': header
    }

    # 6. Run prediction (in-process, no multiprocessing pool)
    print(f"Running prediction for {input_paths[0].name} on GPU {gpu_id} (T={tta_level})...")

    # This method returns the segmentation/probabilities directly
    segmentation, probabilities = predictor.predict_single_npy_array(
        input_image=input_image_data,
        image_properties=properties,
        segmentation_previous_stage=None,
        output_file_truncated=None,  # We don't want it to save
        save_or_return_probabilities=True  # Request probabilities
    )

    # `probabilities` is our float32 (channels, x, y, z) array. We want channel 1.
    if probabilities.ndim == 4:
        foreground_probabilities = probabilities[1].astype(np.float32)
    else:
        # Fallback if it only returns one channel (less likely)
        foreground_probabilities = probabilities.astype(np.float32)

    # 7. Save the probabilistic mask
    output_dir.mkdir(parents=True, exist_ok=True)
    prefix = input_paths[0].name.replace("_0000.nii.gz", "").replace(".nii.gz", "")
    output_filepath = output_dir / f"{prefix}.nii.gz"

    prob_img = nib.Nifti1Image(foreground_probabilities, affine, header)
    nib.save(prob_img, output_filepath)

    print(f"  -> Probabilistic mask saved to: {output_filepath}")

    return [output_filepath]