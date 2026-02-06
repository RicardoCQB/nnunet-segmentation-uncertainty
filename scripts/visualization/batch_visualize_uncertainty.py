"""Skeleton driver to call visualize_uncertainty.py for multiple experiments/patients/slices.
Fill the RUNS list and defaults below, then run this script.
"""
from __future__ import annotations
import subprocess
from pathlib import Path

# --------- defaults you can tweak ---------
PYTHON_EXECUTABLE = "python3"  # e.g., "python3" if needed
INPUT_DIR = Path("/home/lmondo/Code/experiments_folder/final_experiments")  # folder that contains experiment subfolders
OUTPUT_DIR = Path("../../percentage_visualization")
THRESHOLD = 0.2
AXIS = 2
ALPHA = 0.6
CLIP_MIN = -150
CLIP_MAX = 250

# Each entry: experiment name, patient id, list of slice indices. Optionally override threshold/axis per run.
RUNS: list[dict] = [
    {
        #"experiment": ["ensemble", "TTA_5_checkMMens_T3"],
        "experiment": ["TTA_5_checkMMens_T3"],
        "patient_id": ["AUTOMI_00007"],
        "slices": [154,159, 186],
        "threshold": 0.208878,
        "axis": 2,
    },
]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    script_dir = Path(__file__).resolve().parent
    viz_script = script_dir / "visualize_uncertainty.py"

    for run in RUNS:
        exp_list = run["experiment"]
        pid_list = run["patient_id"]
        slices = run.get("slices", [])
        threshold = run.get("threshold", THRESHOLD)
        axis = run.get("axis", AXIS)

        # normalize to lists for cartesian product
        if not isinstance(exp_list, (list, tuple)):
            exp_list = [exp_list]
        if not isinstance(pid_list, (list, tuple)):
            pid_list = [pid_list]

        for exp in exp_list:
            exp_output_dir = OUTPUT_DIR / exp
            exp_output_dir.mkdir(parents=True, exist_ok=True)

            for pid in pid_list:
                for sl in slices:
                    cmd = [
                        PYTHON_EXECUTABLE,
                        str(viz_script),
                        "-i",
                        str(INPUT_DIR),
                        "-e",
                        exp,
                        "-p",
                        pid,
                        "-t",
                        str(threshold),
                        "-o",
                        str(exp_output_dir),
                        "-s",
                        str(sl),
                        "-a",
                        str(axis),
                        "--alpha",
                        str(ALPHA),
                        "--clip_min",
                        str(CLIP_MIN),
                        "--clip_max",
                        str(CLIP_MAX),
                    ]
                    print(f"Running: {' '.join(cmd)}")
                    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
