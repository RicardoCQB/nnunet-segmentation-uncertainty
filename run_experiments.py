# in run_experiments.py
import os
import yaml
from pathlib import Path
import nibabel as nib
from utils import augment_img, deaugment_mask, save_nii_volumes, parse_experiment_name
from inference import run_nnunet_inference
from uncertainty import average_predictions
import tempfile


def run_single_case(case_path: Path, gt_path: Path, output_dir: Path, config: dict, exp_name: str):
    """Processes a single test case according to the experiment config."""
    print(f"\n--- Processing Case: {case_path.stem} ---")
    print(f"\n--- Experiment: {exp_name} | Case: {case_path.stem} ---")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Check if already processed
    final_mask_path = output_dir / "mask_img.nii.gz"
    if final_mask_path.exists():
        print(f"[SKIP] Already processed: {case_path.stem}")
        return

    original_img = nib.load(case_path)

    # --- Step 1: Get Predictions ---
    predictions_to_average = []

    # Run inference on original image
    base_output_dir = output_dir / "inference_base"
    base_pred_path = run_nnunet_inference(
        input_paths=[case_path],
        output_dir=base_output_dir,
        model_path=config['model_path'],
        gpu_id=config['gpu_id'],
        ensemble=config['ensemble'],
        tta_level=config['T']
    )[0]
    predictions_to_average.append(base_pred_path)

    # Run Test-Time Augmentation (TTA) if enabled
    if config['tta']:
        for i in range(config['num_aug']):
            print(f"  -> TTA Iteration {i + 1}/{config['num_aug']}")
            aug_img, info = augment_img(original_img)

            # Save augmented image temporarily
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_aug_path = Path(tmpdir) / "aug.nii.gz"
                nib.save(aug_img, tmp_aug_path)

                # Infer on augmented image
                tta_output_dir = output_dir / f"inference_tta_{i}"
                aug_pred_path = run_nnunet_inference(
                    input_paths=[tmp_aug_path],
                    output_dir=tta_output_dir,
                    model_path=config['model_path'],
                    gpu_id=config['gpu_id'],
                    ensemble=config['ensemble'],
                    tta_level=config['T']
                )[0]

                # De-augment the prediction mask
                aug_pred_img = nib.load(aug_pred_path)
                deaug_pred_img = deaugment_mask(aug_pred_img, info, order=1)
                predictions_to_average.append(deaug_pred_img)

    # --- Step 2: Average Predictions ---
    final_mask = average_predictions(predictions_to_average)

    # --- Step 3: Save final results ---
    save_nii_volumes(
        [original_img, final_mask, nib.load(gt_path)],  # <-- Volumes are now a list
        save_dir=str(output_dir),
        filenames=("original_img.nii.gz", "mask_img.nii.gz", "gt_img.nii.gz")
    )


def main(config_path: str):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Loop through each model/dataset defined in the config
    for dataset_name, dataset_config in config['datasets'].items():
        print(f"\n==================\nRunning on Dataset: {dataset_name}\n==================")

        # Loop through each experiment for this dataset
        for exp_name in dataset_config['experiments']:
            exp_config = parse_experiment_name(exp_name)
            exp_config.update(config['global'])  # Add global settings
            exp_config.update(dataset_config)  # Add dataset-specific settings

            prediction_folder = Path(exp_config['prediction_folder_base']) / exp_name
            test_folder = Path(exp_config['test_folder'])
            gt_folder = Path(exp_config['gt_folder'])

            # Loop through all test images
            for case_path in sorted(test_folder.glob("*_0000.nii.gz")):
                prefix = case_path.name.replace("_0000.nii.gz", "")
                gt_path = gt_folder / f"{prefix}.nii.gz"
                output_dir = prediction_folder / prefix / "results_folder"

                run_single_case(case_path, gt_path, output_dir, exp_config, exp_name)


if __name__ == "__main__":
    # Example: python run_experiments.py --config experiments.yaml
    main("configs/experiments.yaml")