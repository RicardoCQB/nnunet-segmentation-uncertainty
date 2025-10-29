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


def get_predictor(model_path: str,
                  use_folds: Union[Tuple[Union[int, str]], None],
                  checkpoint_name: str,
                  device: torch.device) -> nnUNetPredictor:
    """
    Initializes and caches nnUNetPredictor objects to avoid reloading models.
    """
    # Create a unique key for the cache based on model path, folds, checkpoint, and device
    cache_key = (model_path, tuple(use_folds) if use_folds else None, checkpoint_name, str(device))

    if cache_key not in global_predictor_cache:
        print(
            f"Initializing new predictor for: {model_path} (Folds: {use_folds}, Chk: {checkpoint_name}, Device: {device})")

        # --- IMPORTANT ---
        # Set CUDA_VISIBLE_DEVICES *before* initializing the predictor
        # This is crucial for nnU-Net to pick up the correct GPU
        #os.environ['CUDA_VISIBLE_DEVICES'] = str(device.index)

        predictor = nnUNetPredictor(
            tile_step_size=0.5,
            use_gaussian=True,
            use_mirroring=True,  # Note: This is hardcoded; was this in your config?
            perform_everything_on_device=True,
            device=device,
            verbose=False,  # Set to True for debugging
            verbose_preprocessing=False,
            allow_tqdm=False  # Disable tqdm for non-interactive use
        )

        predictor.initialize_from_trained_model_folder(
            model_path,
            use_folds,
            checkpoint_name
        )
        global_predictor_cache[cache_key] = predictor

    return global_predictor_cache[cache_key]


def run_nnunet_inference(input_paths: List[Path],
                         output_dir: Path,
                         model_path: str,
                         gpu_id: int,
                         ensemble: bool = False,
                         tta_level: float = 1.0,  # This is the Temperature
                         checkpoint_name: str = None,
                         save_logits: bool = False) -> List[Path]:
    """
    A unified function to run nnU-Net prediction using the Python API.

    Args:
        input_paths: A list of Paths to the input images (e.g., [Path('..._0000.nii.gz')])
        output_dir: The directory where results should be saved.
        ... (other args) ...

    Returns:
        A list of Paths to the saved segmentation files.
    """

    # 1. Set up device and environment
    # We must set this environment variable *before* torch.device() or any CUDA call
    # This ensures this process (and the nnU-Net code it calls) only sees the specified GPU
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    device = torch.device('cuda')  # Now 'cuda' will map to the correct GPU (e.g., original GPU 1 becomes 'cuda:0')

    # 2. Determine folds and checkpoint name
    folds_to_use = tuple(range(5)) if ensemble else (0,)  # nnU-Net expects a tuple
    chk_name = checkpoint_name if checkpoint_name else 'checkpoint_final.pth'

    # 3. Get the initialized predictor (from cache or create new)
    try:
        predictor = get_predictor(
            model_path=model_path,
            use_folds=folds_to_use,
            checkpoint_name=chk_name,
            device=device
        )
    except Exception as e:
        print(f"--- ERROR initializing predictor on GPU {gpu_id} ---")
        print(f"Model: {model_path}, Folds: {folds_to_use}, Checkpoint: {chk_name}")
        print(f"Error: {e}")
        print("This often happens if the model was trained on a different nnU-Net version or if CUDA is misconfigured.")
        print("--------------------------------------------------")
        raise e

    # 4. Set custom parameters (Temperature, Save Logits)
    # These attributes are in your custom nnUNetPredictor class
    predictor.temperature = tta_level
    predictor.save_logits = save_logits

    # 5. Format inputs/outputs for the API
    # The API expects a List[List[str]] for input and List[str] for output files

    # `input_paths` is a List[Path] for a single case, e.g., [Path('..._0000.nii.gz')]
    # We need to convert it to List[List[str]]: [['..._0000.nii.gz']]
    list_of_lists = [[str(p) for p in input_paths]]

    # Get the base case name, e.g., "AUTOMI_00045"
    file_suffix = "_0000.nii.gz"  # Assumes nnU-Net v2 convention
    prefix = input_paths[0].name.replace(file_suffix, "")

    # Create the full truncated output path, e.g., ".../results_folder/AUTOMI_00045"
    output_filename_truncated = [str(output_dir / prefix)]
    output_dir.mkdir(parents=True, exist_ok=True)  # Ensure output dir exists

    # 6. Run prediction
    print(f"Running prediction for {prefix} on GPU {gpu_id} (T={tta_level})...")
    predictor.predict_from_files(
        list_of_lists_or_source_folder=list_of_lists,
        output_folder_or_list_of_truncated_output_files=output_filename_truncated,
        save_probabilities=True,  # Hardcoded to True, as your script needs probabilities
        overwrite=True,  # Overwrite existing files
        num_processes_preprocessing=2,
        num_processes_segmentation_export=2,
        folder_with_segs_from_prev_stage=None,
        num_parts=1,
        part_id=0
    )

    # 7. Return the path to the expected output file
    # The API saves as ".../prefix.nii.gz" and ".../prefix.npz"
    expected_output_file = Path(output_filename_truncated[0] + ".nii.gz")

    if not expected_output_file.exists():
        print(f"[Warning] Prediction finished but expected output file not found: {expected_output_file}")
        # Fallback in case prediction returns something different
        return [p for p in output_dir.glob(f"{prefix}*.nii.gz")]

    return [expected_output_file]