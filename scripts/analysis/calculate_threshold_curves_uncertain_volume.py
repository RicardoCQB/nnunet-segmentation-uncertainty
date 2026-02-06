#!/usr/bin/env python3

import os
import argparse
from pathlib import Path
import traceback
import gc

import numpy as np
import pandas as pd
import nibabel as nib
from tqdm import tqdm

# --- Constants ---
EPSILON = 1e-12


# --- Utility Functions ---

def load_and_align(pred_path: Path, gt_path: Path) -> tuple[np.ndarray, np.ndarray, tuple]:
    """Loads prediction and ground truth NIfTI images, ensures alignment, uses float32."""
    pred_nii = nib.load(str(pred_path))
    gt_nii = nib.load(str(gt_path))
    pred = pred_nii.get_fdata().astype(np.float32)
    gt = gt_nii.get_fdata().astype(np.float32)

    # Handle possible [2, H, W, D] or similar
    if pred.ndim == 4:
        pred = pred[1] if pred.shape[0] == 2 else pred[0]

    if pred.shape != gt.shape:
        # quick heuristic: sometimes arrays are transposed ZYX vs XYZ
        if pred.shape[::-1] == gt.shape:
            pred = np.transpose(pred, (2, 1, 0))
        else:
            raise ValueError(f"Shape mismatch: pred {pred.shape}, gt {gt.shape}")

    return pred, gt, pred_nii.header.get_zooms()[:3]


# --- Core Calculation Function for a Single Patient ---

def calculate_metrics_for_volume_percentiles(
        pred_prob: np.ndarray,
        gt_binary: np.ndarray,
        top_uncertain_percentages: list[float],
        n_mc_samples: int = 20,
        rng_seed: int = 0
) -> list[dict]:
    """
    Calcola le metriche (UEO-Dice e coverage TP/FP/FN/TN) per diverse percentuali
    di voxel più incerti.

    Logica:
    - Ordiniamo tutti i voxel per entropia decrescente.
    - Per una certa percentuale p (es. 5%), vogliamo esattamente ~p% dei voxel più incerti.
      Questo corrisponde a prendere i primi k voxel nell'ordinamento.
    - Se il k-esimo voxel cade dentro un gruppo di tie (stessa entropia), e dobbiamo selezionare
      SOLO una sottoparte di quel gruppo, allora la scelta di quali voxel del gruppo includere
      è intrinsecamente ambigua. In quel caso:
        * facciamo Monte Carlo: campioniamo n_mc_samples volte quei voxel in modo casuale,
          calcoliamo le metriche su ognuna, e poi riportiamo la media (e la std).
    - Se invece non c'è tie parziale (cioè o prendiamo tutto il gruppo del tie o non ci serve
      campionare), allora la selezione è deterministica e calcoliamo le metriche una volta sola.
      In quel caso la std è 0.

    Nel risultato:
    - size_U_voxels_requested = k richiesto (da coverage)
    - size_U_voxels          = numero medio di voxel effettivamente selezionati (≈ k)
    - size_U_voxels_std      = deviazione std di quel numero sui campioni MC (0 se deterministico)
    - intersection_UnE_voxels, idem con _std
    - partial_tie_sampling = True se abbiamo dovuto fare campionamento casuale nel tie

    Questo risolve:
    1) tracciare chiaramente quanti voxel sono stati richiesti e quanti effettivamente selezionati
    2) usare randomizzazione SOLO se serve davvero.
    """

    patient_results = []

    try:
        # 1. Entropy map = misura di incertezza
        p = np.clip(pred_prob, EPSILON, 1.0 - EPSILON)
        entropy_map = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
        entropy_map = np.nan_to_num(entropy_map)

        # Flatten per lavorare in 1D
        entropy_flat = entropy_map.reshape(-1)
        total_voxels = entropy_flat.size
        if total_voxels == 0:
            raise ValueError("Empty volume? total_voxels == 0")

        # 2. TP/FP/FN/TN mask flattenate
        pred_binary = (pred_prob >= 0.5).astype(bool)
        gt_binary_bool = (gt_binary >= 0.5).astype(bool)

        tp_mask = (pred_binary == 1) & (gt_binary_bool == 1)
        fp_mask = (pred_binary == 1) & (gt_binary_bool == 0)
        fn_mask = (pred_binary == 0) & (gt_binary_bool == 1)
        tn_mask = (pred_binary == 0) & (gt_binary_bool == 0)
        error_mask = fp_mask | fn_mask  # E = FP ∪ FN

        # Flatten masks
        tp_flat = tp_mask.reshape(-1)
        fp_flat = fp_mask.reshape(-1)
        fn_flat = fn_mask.reshape(-1)
        tn_flat = tn_mask.reshape(-1)
        error_flat = error_mask.reshape(-1)

        size_E = int(np.sum(error_flat))
        size_TP = int(np.sum(tp_flat))
        size_TN = int(np.sum(tn_flat))
        size_FP = int(np.sum(fp_flat))
        size_FN = int(np.sum(fn_flat))

        # 3. Ordiniamo i voxel per entropia decrescente UNA VOLTA
        sort_idx = np.argsort(entropy_flat)[::-1]  # indici dal più incerto al meno incerto
        entropy_sorted = entropy_flat[sort_idx]    # entropie ordinate

        # RNG condiviso per riproducibilità
        rng = np.random.default_rng(rng_seed)

        # 4. Loop sulle percentuali richieste
        for top_perc in top_uncertain_percentages:
            if not (0 < top_perc <= 100):
                print(f"  [Warning] Skipping invalid percentage: {top_perc}")
                continue

            # Quanti voxel vogliamo selezionare?
            desired_fraction = top_perc / 100.0
            desired_voxels = int(round(desired_fraction * total_voxels))
            desired_voxels = max(1, min(desired_voxels, total_voxels))
            k = desired_voxels

            if k <= 0:
                # fallback ultra-difensivo
                k = 1

            # Trova l'entropia al confine
            threshold_entropy = entropy_sorted[k - 1]

            # Voxel con entropia > della soglia
            higher_mask = entropy_sorted > threshold_entropy
            higher_idx = sort_idx[higher_mask]
            num_higher = higher_idx.size

            # Voxel con entropia == soglia
            equal_mask = (entropy_sorted == threshold_entropy)
            equal_idx = sort_idx[equal_mask]
            num_equal = equal_idx.size

            # Quanti voxel ci servono ancora dopo aver preso tutti quelli "più alti"?
            remaining_needed = k - num_higher

            # ---- Determinare se serve sampling casuale ----
            # Caso A: non serve sampling parziale sui tie
            #   - remaining_needed <= 0   -> ci bastano alcuni dei voxel "higher" (tagliamo i primi k)
            #   - remaining_needed >= num_equal -> prendiamo tutto il gruppo 'equal'
            #     (o addirittura più del gruppo, ma poi tronchiamo a k)
            # Caso B: serve sampling parziale sui tie
            #   - 0 < remaining_needed < num_equal
            if remaining_needed <= 0:
                # possiamo prendere solo una fetta di higher_idx
                det_idx = higher_idx[:k]
                partial_tie_sampling = False
            elif remaining_needed >= num_equal:
                # possiamo prendere higher_idx + TUTTI gli equal_idx e poi tagliare a k
                det_idx = np.concatenate([higher_idx, equal_idx])[:k]
                partial_tie_sampling = False
            else:
                # dobbiamo scegliere solo una sottoparte di equal_idx
                det_idx = None
                partial_tie_sampling = True

            # Liste per accumulare le metriche sulle simulazioni/MC
            ueo_list = []
            tp_cov_list = []
            tn_cov_list = []
            fp_cov_list = []
            fn_cov_list = []
            intersec_list = []
            sizeU_list = []

            # Numero di simulazioni effettivo
            repeat = n_mc_samples if partial_tie_sampling else 1

            for _ in range(repeat):
                if partial_tie_sampling:
                    # prendiamo tutti quelli con entropia > soglia
                    chosen_higher_idx = higher_idx

                    # campioniamo in modo casuale SOLO una parte del gruppo di tie
                    # ne vogliamo esattamente 'remaining_needed'
                    chosen_equal_idx = rng.choice(
                        equal_idx,
                        size=remaining_needed,
                        replace=False
                    )

                    chosen_idx = np.concatenate([chosen_higher_idx, chosen_equal_idx])
                    chosen_idx = chosen_idx[:k]  # difensivo, dovrebbe già essere k esatto
                else:
                    # selezione deterministica
                    chosen_idx = det_idx

                # Mask dei voxel incerti (flat)
                uncertain_mask_flat = np.zeros(total_voxels, dtype=bool)
                uncertain_mask_flat[chosen_idx] = True

                size_U = int(np.sum(uncertain_mask_flat))

                # Intersezione fra incerti e errore
                intersec_UnE = int(np.sum(uncertain_mask_flat & error_flat))

                # UEO-Dice
                denom_dice = size_U + size_E
                ueo_val = (2.0 * intersec_UnE) / denom_dice if denom_dice > 0 else 0.0

                # Coverage TP / TN / FP / FN
                tp_cov = (np.sum(uncertain_mask_flat & tp_flat) / size_TP) if size_TP > 0 else 0.0
                tn_cov = (np.sum(uncertain_mask_flat & tn_flat) / size_TN) if size_TN > 0 else 0.0
                fp_cov = (np.sum(uncertain_mask_flat & fp_flat) / size_FP) if size_FP > 0 else 0.0
                fn_cov = (np.sum(uncertain_mask_flat & fn_flat) / size_FN) if size_FN > 0 else 0.0

                ueo_list.append(ueo_val)
                tp_cov_list.append(tp_cov)
                tn_cov_list.append(tn_cov)
                fp_cov_list.append(fp_cov)
                fn_cov_list.append(fn_cov)
                intersec_list.append(intersec_UnE)
                sizeU_list.append(size_U)

            # Media e std tra le simulazioni (std = 0 se deterministico)
            mean_ueo = float(np.mean(ueo_list))
            mean_tp_cov = float(np.mean(tp_cov_list))
            mean_tn_cov = float(np.mean(tn_cov_list))
            mean_fp_cov = float(np.mean(fp_cov_list))
            mean_fn_cov = float(np.mean(fn_cov_list))
            mean_intersec = float(np.mean(intersec_list))
            std_intersec = float(np.std(intersec_list)) if repeat > 1 else 0.0
            mean_sizeU = float(np.mean(sizeU_list))
            std_sizeU = float(np.std(sizeU_list)) if repeat > 1 else 0.0

            # Percentuale effettiva rispetto al volume totale
            actual_percent_uncertain = (mean_sizeU / total_voxels) * 100.0

            results = {
                "top_percent_uncertain": top_perc,
                "actual_percent_uncertain": actual_percent_uncertain,
                "entropy_threshold": float(threshold_entropy),

                "ueo_dice": mean_ueo,
                "tp_coverage": mean_tp_cov,
                "tn_coverage": mean_tn_cov,
                "fp_coverage": mean_fp_cov,
                "fn_coverage": mean_fn_cov,

                # richiesta 1: traccia di quanti voxel volevi vs quanti hai effettivamente preso
                "size_U_voxels_requested": k,
                "size_U_voxels": mean_sizeU,
                "size_U_voxels_std": std_sizeU,

                # per debug/analisi sull'allineamento errore-incertezza
                "intersection_UnE_voxels": mean_intersec,
                "intersection_UnE_voxels_std": std_intersec,

                # info sugli errori globali
                "size_E_voxels": size_E,

                # utilissimo per sapere se qui abbiamo fatto sampling random o no
                "partial_tie_sampling": partial_tie_sampling,
            }

            patient_results.append(results)

    except Exception as e:
        print(f"  [ERROR] during metric calculation for percentiles: {e}")
        traceback.print_exc(limit=1)

        # Se qualcosa esplode, scriviamo comunque placeholder per ogni percentuale richiesta
        for top_perc in top_uncertain_percentages:
            if not any(pr.get('top_percent_uncertain', None) == top_perc for pr in patient_results):
                patient_results.append({
                    "top_percent_uncertain": top_perc,
                    "actual_percent_uncertain": np.nan,
                    "entropy_threshold": np.nan,
                    "ueo_dice": np.nan,
                    "tp_coverage": np.nan,
                    "tn_coverage": np.nan,
                    "fp_coverage": np.nan,
                    "fn_coverage": np.nan,
                    "size_U_voxels_requested": np.nan,
                    "size_U_voxels": np.nan,
                    "size_U_voxels_std": np.nan,
                    "intersection_UnE_voxels": np.nan,
                    "intersection_UnE_voxels_std": np.nan,
                    "size_E_voxels": np.nan,
                    "partial_tie_sampling": np.nan,
                })

    return patient_results


# --- MAIN ANALYSIS PIPELINE ---

def analyze_all_experiments(root_dir: Path,
                            output_dir: Path,
                            top_percentages: list,
                            n_mc_samples: int = 20,
                            rng_seed: int = 0):
    """
    Scansiona tutti gli esperimenti e i pazienti, calcola le metriche alle percentuali richieste,
    e salva un CSV riassuntivo.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    output_csv = output_dir / f"metrics_by_uncertain_volume_percent.csv"

    all_results = []

    experiment_dirs = [d for d in sorted(root_dir.iterdir())
                       if d.is_dir() and not d.name.startswith(".")]

    for exp_dir in tqdm(experiment_dirs, desc="Experiments"):
        exp_name = exp_dir.name

        case_dirs = sorted(exp_dir.glob("AUTOMI_*"))
        if not case_dirs:
            continue

        for case_dir in tqdm(case_dirs, desc=f"Cases in {exp_name}", leave=False):
            case_name = case_dir.name
            try:
                pred_path = case_dir / "results_folder" / "mask_img.nii.gz"
                gt_path = case_dir / "results_folder" / "gt_img.nii.gz"

                if not (pred_path.exists() and gt_path.exists()):
                    continue

                pred_data, gt_data, _ = load_and_align(pred_path, gt_path)

                # Calcolo metriche per tutte le percentuali richieste
                percentile_metrics = calculate_metrics_for_volume_percentiles(
                    pred_prob=pred_data,
                    gt_binary=gt_data,
                    top_uncertain_percentages=top_percentages,
                    n_mc_samples=n_mc_samples,
                    rng_seed=rng_seed
                )

                # Aggiungiamo info esperimento/paziente
                for metrics in percentile_metrics:
                    metrics["experiment"] = exp_name
                    metrics["patient"] = case_name
                    all_results.append(metrics)

                del pred_data, gt_data
                gc.collect()

            except Exception:
                print(f"\n     ❌ Error processing {exp_name}/{case_name}:")
                traceback.print_exc(limit=1)
                gc.collect()

    # Salvataggio CSV
    if all_results:
        results_df = pd.DataFrame(all_results)

        # Ordine colonne per leggibilità
        cols_order = [
            "experiment",
            "patient",
            "top_percent_uncertain",
            "actual_percent_uncertain",
            "entropy_threshold",
            "ueo_dice",
            "fp_coverage",
            "fn_coverage",
            "tp_coverage",
            "tn_coverage",
            "intersection_UnE_voxels",
            "intersection_UnE_voxels_std",
            "size_U_voxels_requested",
            "size_U_voxels",
            "size_U_voxels_std",
            "size_E_voxels",
            "partial_tie_sampling",
        ]

        results_df = results_df[[col for col in cols_order if col in results_df.columns]]
        results_df.to_csv(output_csv, index=False, float_format='%.6f')

        print(f"\n📊 Analysis complete. Results saved to: {output_csv.resolve()}")
    else:
        print("\nℹ️ No results generated.")


# --- MAIN EXECUTION BLOCK ---

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Analyze UEO-Dice and coverage metrics based on top X% uncertain volume (using entropy)."
    )
    parser.add_argument(
        "-i", "--input_dir", type=str, required=True,
        help="Root directory containing all experiment folders."
    )
    parser.add_argument(
        "-o", "--output_dir", type=str, required=True,
        help="Directory to save the resulting analysis CSV file."
    )
    parser.add_argument(
        "--top_percentages", type=float, nargs='+',
        default=[0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 2.0, 3.0, 4.0, 5.0],
        help="Space-separated list of top uncertainty percentages (of total volume) "
             "to analyze (e.g., 1 5 10 20)."
    )
    parser.add_argument(
        "--mc_samples", type=int, default=10,
        help="Numero di campioni Monte Carlo da usare SOLO quando serve "
             "selezionare una sottoparte casuale di un tie di entropia."
    )
    parser.add_argument(
        "--seed", type=int, default=0,
        help="Seed per la selezione casuale nei tie."
    )

    args = parser.parse_args()

    # Filtra percentuali invalide
    valid_percentages = [p for p in args.top_percentages if 0 < p <= 100]
    if len(valid_percentages) != len(args.top_percentages):
        print(f"Warning: Invalid percentages removed. Using: {valid_percentages}")

    if not valid_percentages:
        print("Error: No valid percentages provided.")
        exit(1)

    analyze_all_experiments(
        root_dir=Path(args.input_dir),
        output_dir=Path(args.output_dir),
        top_percentages=valid_percentages,
        n_mc_samples=args.mc_samples,
        rng_seed=args.seed
    )
