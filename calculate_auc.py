#!/usr/bin/env python3
"""
Calcolo AUC normalizzata per esperimento/paziente.

Funzionamento:
- Si parte da un CSV con colonne tipo:
    experiment, patient, <X>, <Y1>, <Y2>, ...
- Per ogni coppia (experiment, patient):
    * ordina i punti per X
    * calcola l'area sotto la curva (AUC) di Y rispetto a X
      tramite la regola del trapezio
    * normalizza dividendo per X_max (range [0, X_max])
    * se sono state fornite 2 variabili Y, salva anche la differenza
      AUC_norm(Y1) - AUC_norm(Y2)
- Scrive un CSV di output con una riga per ciascuna coppia
  (experiment, patient).

Esempio uso:
python compute_auc.py \
    --input_csv metrics_by_uncertain_volume_percent.csv \
    --output_csv auc_results.csv \
    --x_var top_percent_uncertain \
    --x_max 1.0 \
    --y_vars ueo_dice

Oppure (due Y):
python compute_auc.py \
    --input_csv metrics_by_uncertain_volume_percent.csv \
    --output_csv auc_results.csv \
    --x_var top_percent_uncertain \
    --x_max 1.0 \
    --y_vars fp_coverage fn_coverage
"""

import argparse
import pandas as pd
import numpy as np
from typing import List, Dict


def compute_auc_normalized(
    df: pd.DataFrame,
    x_col: str,
    y_cols: List[str],
    x_max: float,
) -> Dict[str, float]:
    """
    Calcola, per le colonne Y in y_cols, l'AUC normalizzata rispetto a x_max
    sulla curva Y(X), usando la regola del trapezio.

    df: subset del dataframe originale filtrato su UN SOLO experiment e UN SOLO patient
    x_col: nome della colonna da usare come asse X
    y_cols: lista con 1 oppure 2 nomi di colonne da usare come Y
    x_max: range massimo della X (si assume che X parta da 0)

    Ritorna un dizionario { Y_name : auc_norm, ..., "Y1_minus_Y2" : diff }
    """

    # Teniamo solo X e le Y richieste
    sub = df[[x_col] + y_cols].copy()

    # Converto a numerico (nel caso arrivino stringhe)
    for col in [x_col] + y_cols:
        sub[col] = pd.to_numeric(sub[col], errors="coerce")

    # Rimuovo eventuali NaN
    sub = sub.dropna()

    # Se ci sono più righe con la stessa X, faccio la media delle Y
    sub = sub.groupby(x_col, as_index=False).mean()

    # Ordino per X crescente
    sub = sub.sort_values(x_col)

    x = sub[x_col].to_numpy()

    results: Dict[str, float] = {}

    # Limito la X a [0, x_max]
    mask = x <= x_max
    x = x[mask]
    sub = sub[mask]

    # Calcolo AUC per ogni Y con la regola del trapezio e normalizzo
    for y_name in y_cols:
        y = sub[y_name].to_numpy()
        auc_raw = np.trapz(y, x)  # area sotto la curva Y(X)
        auc_norm = auc_raw / x_max if x_max != 0 else np.nan
        results[y_name] = auc_norm

    # Se ho due Y, salvo anche la differenza normalizzata
    if len(y_cols) == 2:
        y1, y2 = y_cols
        results[f"{y1}_minus_{y2}"] = results[y1] - results[y2]

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Calcola la AUC normalizzata per ogni (experiment, patient) nel CSV."
    )

    parser.add_argument(
        "--input_csv",
        required=True,
        help="Path del file CSV di input.",
    )
    parser.add_argument(
        "--output_csv",
        required=True,
        help="Path del file CSV di output.",
    )
    parser.add_argument(
        "--x_var",
        required=True,
        help="Nome della colonna da usare come variabile X.",
    )
    parser.add_argument(
        "--x_max",
        required=True,
        type=float,
        help="Valore massimo del range di X (si assume parta da 0).",
    )
    parser.add_argument(
        "--y_vars",
        required=True,
        nargs="+",
        help="Una o due colonne da usare come Y.",
    )

    args = parser.parse_args()

    # Controllo che --y_vars abbia 1 o 2 colonne
    if len(args.y_vars) < 1 or len(args.y_vars) > 2:
        raise ValueError("Devi specificare 1 oppure 2 variabili Y in --y_vars")

    # Carico il CSV
    df = pd.read_csv(args.input_csv)

    # Controllo che le colonne esistano
    required_cols = ["experiment", "patient", args.x_var] + args.y_vars
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Colonne mancanti nel CSV di input: {missing}")

    rows_out = []

    # Ciclo su ogni (experiment, patient)
    for (experiment, patient), grp in df.groupby(["experiment", "patient"]):
        auc_dict = compute_auc_normalized(grp, args.x_var, args.y_vars, args.x_max)

        # Costruisco la riga di output
        row = {
            "experiment": experiment,
            "patient": patient,
            "x_max": args.x_max,
        }

        if len(args.y_vars) == 1:
            y1 = args.y_vars[0]
            row[f"{y1}_auc_norm"] = auc_dict[y1]
        else:
            y1, y2 = args.y_vars
            row[f"{y1}_auc_norm"] = auc_dict[y1]
            row[f"{y2}_auc_norm"] = auc_dict[y2]
            row[f"{y1}_minus_{y2}_auc_norm"] = auc_dict[f"{y1}_minus_{y2}"]

        rows_out.append(row)

    # DataFrame finale e salvataggio
    out_df = pd.DataFrame(rows_out)
    out_df.to_csv(args.output_csv, index=False)


if __name__ == "__main__":
    main()
