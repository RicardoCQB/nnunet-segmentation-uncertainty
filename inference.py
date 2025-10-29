# in inference.py
import os
import subprocess
import tempfile
import nibabel as nib
import numpy as np
from pathlib import Path
from utils import parse_model_path  # Assuming you move parse_model_path to utils.py
import shutil


def run_nnunet_inference(input_paths: list[Path],
                         output_dir: Path,
                         model_path: str,
                         gpu_id: int,
                         ensemble: bool = False,
                         tta_level: int = 1,
                         checkpoint_name: str = None,
                         save_logits: bool = False) -> list[Path]:
    """
    A unified function to run nnUNetv2_predict.

    Handles standard, ensemble, and checkpoint-based inference.
    """
    dataset, trainer, plans, config = parse_model_path(model_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as temp_input_dir:
        # Prepare input files for nnU-Net
        for i, p in enumerate(input_paths):
            shutil.copy(p, Path(temp_input_dir) / f"case_{i:03d}_0000.nii.gz")

        # --- Build the command ---
        command = ["nnUNetv2_predict", "-d", dataset, "-i", temp_input_dir, "-o", str(output_dir)]

        if checkpoint_name:
            # Checkpoint Ensemble inference
            command.extend(
                ["-tr", "nnUNetTrainerMultiModalCycLR", "-c", "3d_fullres", "-f", "0", "-chk", checkpoint_name])
        else:
            # Standard or Deep Ensemble inference
            folds = ["0", "1", "2", "3", "4"] if ensemble else ["0"]
            command.extend(["-tr", trainer, "-p", plans, "-c", config, "-f", *folds])

        command.extend(["-T", str(tta_level), "--save_probabilities"])
        if save_logits:
            command.append("--save_logits")

        print("[INFO] Running nnU-Net command:", " ".join(command))
        env = {"CUDA_VISIBLE_DEVICES": str(gpu_id), **os.environ}
        subprocess.run(command, env=env, check=True)

        # --- Collect and return output paths ---
        # Logic to find the saved .nii.gz files in output_dir
        # and return their paths in the correct order.
        output_files = sorted(output_dir.glob("*.nii.gz"))
        return output_files