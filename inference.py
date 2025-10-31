# inference.py
# This script now uses the nnUNetPredictor API directly, bypassing subprocess.

import os
from pathlib import Path
from typing import List, Union, Tuple, Optional
import torch
import numpy as np

# Import the nnUNetPredictor class from your modified file
# This assumes predict_from_raw_data.py is in the same directory
try:
    from predict_from_raw_data import nnUNetPredictor
except ImportError:
    print("\n--- ERROR ---")
    print("Could not import nnUNetPredictor from predict_from_raw_data.py.")
    print("Please ensure 'predict_from_raw_data.py' is in the same directory as 'inference.py'.")
    print("-------------")
    raise

# Global cache to store initialized predictors
# This prevents reloading the model for every single patient
global_predictor_cache = {}


def get_predictor(
        model_path: str,
        device: torch.device,
        ensemble: bool = False,
        ce_checkpoint_list: Optional[List[str]] = None,
        ce_fold: Optional[int] = None,
        # ce_trainer_name: Optional[str] = None, # <-- REMOVED
        de_checkpoint_name: str = 'checkpoint_final.pth'
) -> nnUNetPredictor:
    """
    Initializes and caches nnUNetPredictor objects.
    Trainer name for CE is inferred from the checkpoint.
    """

    if ce_checkpoint_list:
        # Key for Checkpoint Ensemble
        cache_key = (model_path, f"fold_{ce_fold}", tuple(ce_checkpoint_list), str(device))
    else:
        # Key for Deep Ensemble / baseline
        folds_to_use = tuple(range(5)) if ensemble else (0,)
        cache_key = (model_path, folds_to_use, de_checkpoint_name, str(device))

    # --- UNCOMMENTED the cache logic ---
    if cache_key not in global_predictor_cache:
        # os.environ['CUDA_VISIBLE_DEVICES'] = str(device.index) # This line is handled in run_nnunet_inference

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
            # Initialize for Checkpoint Ensemble
            print(f"Initializing Checkpoint Ensemble predictor for: {model_path}")
            predictor.initialize_for_checkpoint_ensemble(
                model_path,
                ce_fold,
                ce_checkpoint_list
            )
        else:
            # Initialize for Deep Ensemble or baseline
            print(f"Initializing Deep Ensemble/Baseline predictor for: {model_path}")
            folds_to_use = tuple(range(5)) if ensemble else (0,)
            predictor.initialize_from_trained_model_folder(
                model_path,
                folds_to_use,
                de_checkpoint_name
            )

        global_predictor_cache[cache_key] = predictor

    return global_predictor_cache[cache_key]


def run_nnunet_inference(input_paths: List[Path],
                         output_dir: Path,
                         config: dict) -> List[Path]:
    """
    A unified function to run nnU-Net prediction using the Python API.
    'config' dict contains all necessary parameters.
    """

    # 1. Pop all relevant keys from the config dict
    model_path = config.pop('model_path')
    gpu_id = config.pop('gpu_id')
    tta_level = config.pop('T', 1.0)

    # CE-specific args (will be None if not a CE)
    ce_checkpoint_list = config.pop('ce_checkpoint_list', None)
    ce_fold = config.pop('ce_fold', None)

    # DE-specific args
    ensemble = config.pop('ensemble', False)
    de_checkpoint_name = config.pop('de_checkpoint', 'checkpoint_final.pth')
    save_logits = config.pop('save_logits', False)

    # 2. Set up device and environment
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    device = torch.device('cuda')

    print("Checkpoint Ensemble Checkpoints:", ce_checkpoint_list)
    print(ce_checkpoint_list)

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
    # ... (rest of the function is the same) ...
    except Exception as e:
        print(f"--- ERROR initializing predictor on GPU {gpu_id} ---")
        print(f"Config (pruned): {config}")  # Print remaining config
        print(f"Error: {e}")
        print("--------------------------------------------------")
        raise e

    # 4. Set custom parameters (Temperature, Save Logits)
    predictor.temperature = tta_level
    predictor.save_logits = save_logits

    # ... (rest of the function is the same: formatting paths, run_nnunet_inference call, returning file paths) ...
    list_of_lists = [[str(p) for p in input_paths]]
    filename = input_paths[0].name
    if filename.endswith(".nii.gz"):
        prefix = filename[:-len(".nii.gz")]
    else:
        prefix = filename
    if prefix.endswith("_0000"): prefix = prefix[:-len("_0000")]
    output_filename_truncated = [str(output_dir / prefix)]
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Running prediction for {prefix} on GPU {gpu_id} (T={tta_level})...")
    predictor.predict_from_files(
        list_of_lists_or_source_folder=list_of_lists,
        output_folder_or_list_of_truncated_output_files=output_filename_truncated,
        save_probabilities=True,
        overwrite=True,
        num_processes_preprocessing=2,
        num_processes_segmentation_export=2,
        folder_with_segs_from_prev_stage=None,
        num_parts=1,
        part_id=0
    )
    expected_output_file = Path(output_filename_truncated[0] + ".nii.gz")
    if not expected_output_file.exists():
        print(f"[Warning] Expected output file not found: {expected_output_file}")
        fallback_files = list(output_dir.glob(f"{prefix}*.nii.gz"))
        if fallback_files:
            print(f"[Info] Found fallback file: {fallback_files[0]}")
            return fallback_files
        else:
            print(f"[Error] No output file found for prefix {prefix} in {output_dir}")
            return []
    return [expected_output_file]