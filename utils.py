import os
import re
import json
import shutil
import tempfile
import subprocess
from pathlib import Path

import numpy as np
import nibabel as nib
from scipy.ndimage import affine_transform


# --- Affine Transformation Matrices ---

def rot_x(theta):
    """Rotation matrix around the x-axis (theta in radians)."""
    return np.array([[1, 0, 0],
                     [0, np.cos(theta), -np.sin(theta)],
                     [0, np.sin(theta), np.cos(theta)]])


def rot_y(theta):
    """Rotation matrix around the y-axis (theta in radians)."""
    return np.array([[np.cos(theta), 0, np.sin(theta)],
                     [0, 1, 0],
                     [-np.sin(theta), 0, np.cos(theta)]])


def rot_z(theta):
    """Rotation matrix around the z-axis (theta in radians)."""
    return np.array([[np.cos(theta), -np.sin(theta), 0],
                     [np.sin(theta), np.cos(theta), 0],
                     [0, 0, 1]])


# --- Data Augmentation ---

def augment_img(nifti_img, rotation_range=(-5, 5), translation_range=(-5, 5), order=3):
    """
    Apply a random affine transformation and intensity shifts to a medical image.

    This function applies random rotations, translations, intensity scaling, and
    Gaussian noise to a NIfTI volume. Only spatial transformation parameters
    are returned for inversion.

    Parameters:
        nifti_img (nibabel.Nifti1Image): The input NIfTI image.
        rotation_range (tuple): Min and max for rotations in degrees.
        translation_range (tuple): Min and max for translations in voxels.
        order (int): Interpolation order for the spatial transform.

    Returns:
        tuple[nibabel.Nifti1Image, dict]: The augmented image and a dictionary
                                          containing the spatial transform parameters.
    """
    data = nifti_img.get_fdata()
    center = (np.array(data.shape) - 1) / 2.0

    # 1. Spatial Transformation
    angle_x, angle_y, angle_z = [np.random.uniform(*rotation_range) for _ in range(3)]
    ax, ay, az = np.deg2rad([angle_x, angle_y, angle_z])
    R = rot_z(az) @ rot_y(ay) @ rot_x(ax)

    shift_x, shift_y, shift_z = [np.random.uniform(*translation_range) for _ in range(3)]
    T_vector = np.array([shift_x, shift_y, shift_z])

    matrix = R.T
    offset = center - R.T @ (center + T_vector)
    data_spatial = affine_transform(data, matrix=matrix, offset=offset,
                                    order=order, mode='nearest', prefilter=(order > 1))

    # 2. Intensity Transformation
    alpha = np.random.uniform(0.9, 1.1)
    data_scaled = data_spatial * alpha

    base_std = np.std(data_scaled) if np.std(data_scaled) > 0 else 1.0
    noise_fraction = np.random.uniform(0.01, 0.05)
    noise_std = noise_fraction * base_std
    noise = np.random.normal(0, noise_std, size=data_scaled.shape)
    data_aug = data_scaled + noise

    info = {
        'rotation': {'angle_x': angle_x, 'angle_y': angle_y, 'angle_z': angle_z},
        'translation': {'shift_x': shift_x, 'shift_y': shift_y, 'shift_z': shift_z}
    }

    aug_img = nib.Nifti1Image(data_aug, affine=nifti_img.affine, header=nifti_img.header)
    return aug_img, info


def deaugment_mask(aug_mask, info, order=1):
    """
    Invert the spatial transformation for a label or probability mask.

    Uses a specified interpolation order (default is linear for probability maps)
    to reverse the rotations and translations stored in the info dictionary.

    Parameters:
        aug_mask (nibabel.Nifti1Image): The augmented mask/probability map.
        info (dict): Dictionary with spatial transformation parameters.
        order (int): Interpolation order (use 0 for integer labels, 1 for probabilities).

    Returns:
        nibabel.Nifti1Image: The de-augmented mask.
    """
    data = aug_mask.get_fdata()
    center = (np.array(data.shape) - 1) / 2.0

    angle_x = info.get('rotation', {}).get('angle_x', 0)
    angle_y = info.get('rotation', {}).get('angle_y', 0)
    angle_z = info.get('rotation', {}).get('angle_z', 0)
    ax, ay, az = np.deg2rad([angle_x, angle_y, angle_z])
    R = rot_z(az) @ rot_y(ay) @ rot_x(ax)

    shift_x = info.get('translation', {}).get('shift_x', 0)
    shift_y = info.get('translation', {}).get('shift_y', 0)
    shift_z = info.get('translation', {}).get('shift_z', 0)
    T_vector = np.array([shift_x, shift_y, shift_z])

    matrix = R
    offset = center + T_vector - R @ center

    data_deaug = affine_transform(data, matrix=matrix, offset=offset,
                                  order=order, mode='nearest', prefilter=(order > 1))

    deaug_mask = nib.Nifti1Image(data_deaug, affine=aug_mask.affine, header=aug_mask.header)
    return deaug_mask


# --- I/O and File Handling ---

def save_nii_volumes(volumes: list, save_dir: str, filenames: list[str]):
    """
    Saves multiple NIfTI volumes to a specified directory.

    Parameters:
        volumes (list): A list of paths or nibabel.Nifti1Image objects.
        save_dir (str): The directory where files will be saved.
        filenames (list[str]): A list of filenames for the saved volumes.
    """
    os.makedirs(save_dir, exist_ok=True)
    if len(volumes) != len(filenames):
        raise ValueError("The number of volumes must match the number of filenames.")

    for volume, filename in zip(volumes, filenames):
        save_path = os.path.join(save_dir, filename)
        vol_obj = nib.load(volume) if isinstance(volume, str) else volume
        nib.save(vol_obj, save_path)
        print(f"Saved: {save_path}")


# --- Configuration Parsing ---

def parse_model_path(model_path: str):
    """
    Extracts nnU-Net components from a model directory path.

    Example Path:
    '.../Dataset003_LITS/nnUNetTrainer__nnUNetPlans__3d_fullres'

    Parameters:
        model_path (str): The full path to the nnU-Net model directory.

    Returns:
        tuple[str, str, str, str]: Dataset name, trainer, plans, and configuration.
    """
    try:
        path = Path(model_path)
        dataset = next(p for p in path.parts if p.startswith("Dataset"))
        trainer, plans, config = path.name.split("__")
        return dataset, trainer, plans, config
    except (StopIteration, ValueError) as e:
        raise ValueError(f"Could not parse model path: {model_path}. "
                         "Ensure it follows the nnU-Net directory structure.") from e


def parse_experiment_name(name: str) -> dict:
    """
    Parses an experiment name string into a configuration dictionary.

    Examples:
      - 'TTA_5_ensemble_T3' -> {'tta': True, 'num_aug': 5, 'ensemble': True, 'T': 3.0}
      - 'baseline_prediction' -> {'tta': False, 'ensemble': False, 'T': 1.0}

    Parameters:
        name (str): The experiment name string.

    Returns:
        dict: A dictionary containing the parsed experiment settings.
    """
    config = {
        'tta': False,
        'ensemble': False,
        'T': 1.0,
        'num_aug': 0,
    }

    if 'TTA' in name:
        config['tta'] = True
        match_aug = re.search(r'TTA_(\d+)', name)
        if match_aug:
            config['num_aug'] = int(match_aug.group(1))

    if 'ensemble' in name or 'checkMMens' in name:
        config['ensemble'] = True

    match_T = re.search(r'T(\d+(?:_\d+)?)', name)
    if match_T:
        T_str = match_T.group(1).replace('_', '.')
        config['T'] = float(T_str)

    return config