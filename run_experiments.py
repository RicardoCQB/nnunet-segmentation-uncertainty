import os
import yaml
import copy
from pathlib import Path
import nibabel as nib
from utils import augment_img, deaugment_mask, save_nii_volumes, parse_experiment_name
from inference import run_nnunet_inference  # We only need this one
from uncertainty import average_predictions
import tempfile
import shutil


def run_single_case(case_path: Path, gt_path: Path, output_dir: Path, config: dict, exp_name: str):
    """
    Processes a single test case, loads all predictions into memory,
    deletes intermediate files, then averages.
    """
    print(f"\n--- Experiment: {exp_name} | Case: {case_path.stem} ---")
    output_dir.mkdir(parents=True, exist_ok=True)

    final_prob_mask_path = output_dir / "mask_img.nii.gz"
    if final_prob_mask_path.exists():
        print(f"[SKIP] Already processed: {case_path.stem}")
        return

    original_img = nib.load(case_path)
    #original_affine = original_img.affine
    #original_header = original_img.header

    predictions_to_average = []  # This will hold NIfTI objects

    # --- Step 1: Get Predictions ---

    # --- MODIFIED BASE INFERENCE ---
    base_output_dir = output_dir / "inference_base"  # This is a temporary dir
    base_config = copy.deepcopy(config)

    base_pred_path = run_nnunet_inference(
        input_paths=[case_path],
        output_dir=base_output_dir,
        config=base_config#,
        #affine=original_affine,
        #header=original_header
    )[0]

    print(f"  -> Loading baseline prediction: {base_pred_path.name}")
    # 1. Load the proxy object
    temp_img = nib.load(base_pred_path)
    # 2. Extract all data into memory
    base_data = temp_img.get_fdata()
    base_affine = temp_img.affine
    base_header = temp_img.header

    # 3. Clean up the temp folder *immediately*
    try:
        shutil.rmtree(base_output_dir)
        print(f"  -> Deleted temp dir: {base_output_dir.name}")
    except OSError as e:
        print(f"  [Warning] Could not delete temp dir {base_output_dir}: {e}")

    # 4. Create a new, in-memory NIfTI object (not a proxy)
    base_pred_img = nib.Nifti1Image(base_data, base_affine, base_header)
    # 5. Add the in-memory object to the list
    predictions_to_average.append(base_pred_img)
    # --- END MODIFICATION ---

    # Run Test-Time Augmentation (TTA) if enabled
    if config.get('tta', False):
        num_aug = config.get('num_aug', 0)
        for i in range(num_aug):
            print(f"  -> TTA Iteration {i + 1}/{num_aug}")
            aug_img, info = augment_img(original_img)

            with tempfile.TemporaryDirectory() as tmp_tta_dir:
                tmp_aug_path = Path(tmp_tta_dir) / "aug_input.nii.gz"
                nib.save(aug_img, tmp_aug_path)

                tta_output_dir = Path(tmp_tta_dir) / "aug_output"
                tta_config = copy.deepcopy(config)

                aug_pred_path = run_nnunet_inference(
                    input_paths=[tmp_aug_path],
                    output_dir=tta_output_dir,
                    config=tta_config#,
                    #affine=aug_img.affine,
                    #header=aug_img.header
                )[0]

                # --- MODIFIED TTA LOADING ---
                # 1. Load TTA prediction proxy
                temp_tta_img = nib.load(aug_pred_path)
                # 2. Extract data into memory
                aug_data = temp_tta_img.get_fdata()
                aug_affine = temp_tta_img.affine
                aug_header = temp_tta_img.header
                # 3. Create in-memory object
                aug_pred_img = nib.Nifti1Image(aug_data, aug_affine, aug_header)
                # 4. De-augment the in-memory object
                deaug_pred_img = deaugment_mask(aug_pred_img, info, order=1)
                # 5. Append the final in-memory, de-augmented object
                predictions_to_average.append(deaug_pred_img)
                # --- END MODIFIED TTA LOADING ---

            # All temp TTA files are deleted here

    # --- Step 2: Average Predictions ---
    print(f"  -> Averaging {len(predictions_to_average)} prediction(s)...")
    final_mask = average_predictions(predictions_to_average)  # This list now contains only NIfTI objects

    # --- Step 3: Save final results ---
    print(f"  -> Saving final results to {output_dir.name}/")
    save_nii_volumes(
        [original_img, final_mask, nib.load(gt_path)],
        save_dir=str(output_dir),
        filenames=("original_img.nii.gz", "mask_img.nii.gz", "gt_img.nii.gz")
    )

def main(config_path: str):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    for dataset_name, dataset_config in config['datasets'].items():
        print(f"\n==================\nRunning on Dataset: {dataset_name}\n==================")

        for exp_name in dataset_config['experiments']:
            exp_config = parse_experiment_name(exp_name)
            exp_config.update(config.get('global', {}))
            exp_config.update(dataset_config)

            # --- MODIFIED SECTION ---
            ce_definitions = config.get('checkpoint_ensemble_definitions', {})
            found_ce_base = None

            for ce_base_name in ce_definitions.keys():
                if ce_base_name in exp_name:
                    found_ce_base = ce_base_name
                    break

            if found_ce_base:
                print(f"[Info] Detected Checkpoint Ensemble: {exp_name} (using base definition '{found_ce_base}')")

                # Add the specific CE definitions
                ce_config = ce_definitions[found_ce_base]
                exp_config.update(ce_config)

                if 'checkpoints' in exp_config:
                    exp_config['ce_checkpoint_list'] = exp_config.pop('checkpoints')
                if 'fold' in exp_config:
                    exp_config['ce_fold'] = exp_config.pop('fold')

                exp_config['ensemble'] = False

            prediction_folder = Path(exp_config['prediction_folder_base']) / exp_name
            test_folder = Path(exp_config['test_folder'])
            gt_folder = Path(exp_config['gt_folder'])

            if not gt_folder.exists():
                print(f"❌ ERROR: Ground truth folder not found at: {gt_folder}")
                continue

            for case_path in sorted(test_folder.glob("*_0000.nii.gz")):
                prefix = case_path.name.replace("_0000.nii.gz", "")
                gt_path = gt_folder / f"{prefix}.nii.gz"

                if not gt_path.exists():
                    print(f"  [SKIP] Case {prefix}: Missing ground truth file at {gt_path}")
                    continue

                output_dir = prediction_folder / prefix / "results_folder"

                # Pass a copy of the config dict (deepcopy is safer)
                run_single_case(case_path, gt_path, output_dir, copy.deepcopy(exp_config), exp_name)

if __name__ == "__main__":
    # ... (argparse code remains the same) ...
    import argparse
    import copy # <-- Make sure to import copy at the top of the file
    parser = argparse.ArgumentParser(description="Run nnU-Net experiments from a config file.")
    parser.add_argument(
        "--config", type=str, default="configs/experiments.yaml",
        help="Path to the YAML configuration file."
    )
    args = parser.parse_args()

    main(args.config)