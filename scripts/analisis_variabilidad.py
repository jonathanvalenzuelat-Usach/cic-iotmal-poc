"""Mide la variabilidad de los modelos al reducir el tamaño de las muestras."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data_loader import load_iotmal, sample_cic_ids2017
from src.models import get_models


DEFAULT_CIC_DIR = Path(
    r"C:\Users\Hp\Documents\Modulo 3\Experimentacion Computacional"
    r"\CIC-IDS-2017\CSVs\MachineLearningCSV\MachineLearningCVE"
)
SAMPLE_SIZES_PER_CLASS = (1_000, 2_500, 5_000, 10_000)
METRICS = ("precision", "recall", "f1")


def load_base_samples(cic_dir: Path, iotmal_path: Path) -> dict[str, pd.DataFrame]:
    """Carga una única muestra balanceada máxima para cada dataset."""
    cic_paths = sorted(cic_dir.glob("*.csv"))
    if not cic_paths:
        raise FileNotFoundError(f"No se encontraron CSV de CIC-IDS2017 en {cic_dir}.")

    cic = sample_cic_ids2017(
        cic_paths,
        samples_per_class=max(SAMPLE_SIZES_PER_CLASS),
        chunksize=25_000,
        random_state=42,
    )
    iotmal = load_iotmal(iotmal_path)
    iotmal = iotmal.loc[
        iotmal["Arch"].astype("string").str.strip().str.lower() == "x86"
    ].copy()

    class_counts = iotmal["binary_label"].value_counts()
    available_per_class = min(int(class_counts.get(label, 0)) for label in (0, 1))
    base_size = min(max(SAMPLE_SIZES_PER_CLASS), available_per_class)
    if base_size < max(SAMPLE_SIZES_PER_CLASS):
        raise ValueError(
            "IoTMal x86 no tiene suficientes filas de cada clase para "
            f"seleccionar {max(SAMPLE_SIZES_PER_CLASS)}."
        )
    iotmal = (
        iotmal.groupby("binary_label", group_keys=False)
        .sample(n=base_size, random_state=42)
        .reset_index(drop=True)
    )

    if cic.attrs["sample_rows_per_class"] != base_size:
        raise ValueError("Los datasets no tienen el mismo tamaño base por clase.")
    return {"CIC-IDS2017": cic, "CIC-YNU-IoTMal-2026-x86": iotmal}


def evaluate_sample(
    frame: pd.DataFrame,
    sample_size: int,
    sample_seed: int,
    split_seed: int,
    model_seed: int,
) -> list[dict]:
    """Entrena y evalúa cada clasificador para una muestra y semilla."""
    sampled = (
        frame.groupby("binary_label", group_keys=False)
        .sample(n=sample_size, random_state=sample_seed)
        .reset_index(drop=True)
    )
    excluded = {"Hash", "MalwareFamily", "Arch", "binary_label"}
    features = [
        column
        for column in sampled.select_dtypes(include="number").columns
        if column not in excluded
    ]
    if not features:
        raise ValueError("No hay variables numéricas utilizables para el modelo.")

    X = sampled[features].replace([np.inf, -np.inf], np.nan)
    y = sampled["binary_label"].astype("int8")
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=split_seed,
    )

    rows = []
    for model_name, model in get_models(random_state=model_seed).items():
        pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", model),
            ]
        )
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        rows.append(
            {
                "n_features": len(features),
                "n_train": len(y_train),
                "n_test": len(y_test),
                "precision": precision_score(y_test, y_pred, zero_division=0),
                "recall": recall_score(y_test, y_pred, zero_division=0),
                "f1": f1_score(y_test, y_pred, zero_division=0),
            }
        )
    return rows


def summarize_runs(runs: pd.DataFrame) -> pd.DataFrame:
    """Resume cada métrica con dispersión y percentiles entre repeticiones."""
    group_columns = ["dataset", "samples_per_class", "model"]
    summary = (
        runs.groupby(group_columns)[list(METRICS)]
        .agg(["mean", "std", "min", "max"])
        .reset_index()
    )
    summary.columns = [
        "_".join(str(part) for part in column if part)
        if isinstance(column, tuple)
        else column
        for column in summary.columns
    ]
    for metric in METRICS:
        quantiles = (
            runs.groupby(group_columns)[metric]
            .quantile([0.05, 0.95])
            .unstack()
            .rename(columns={0.05: f"{metric}_p05", 0.95: f"{metric}_p95"})
            .reset_index()
        )
        summary = summary.merge(quantiles, on=group_columns, validate="one_to_one")
    return summary


def summarize_differences(runs: pd.DataFrame) -> pd.DataFrame:
    """Resume diferencias IoTMal menos CIC-IDS2017 por repetición."""
    index = ["samples_per_class", "repetition", "model"]
    wide = runs.pivot(index=index, columns="dataset", values=list(METRICS))
    rows = []
    for metric in METRICS:
        differences = (
            wide[(metric, "CIC-YNU-IoTMal-2026-x86")]
            - wide[(metric, "CIC-IDS2017")]
        )
        differences = differences.rename("difference_iotmal_minus_cic").reset_index()
        for (sample_size, model), group in differences.groupby(
            ["samples_per_class", "model"]
        ):
            values = group["difference_iotmal_minus_cic"]
            rows.append(
                {
                    "samples_per_class": sample_size,
                    "model": model,
                    "metric": metric,
                    "mean_difference": values.mean(),
                    "std_difference": values.std(),
                    "p05_difference": values.quantile(0.05),
                    "p95_difference": values.quantile(0.95),
                    "proportion_at_least_0_03": (
                        float((values >= 0.03).mean())
                        if metric in {"f1", "recall"}
                        else np.nan
                    ),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--cic-dir",
        type=Path,
        default=Path(os.environ.get("CIC_IDS2017_DIR", DEFAULT_CIC_DIR)),
    )
    parser.add_argument("--iotmal", type=Path, default=Path("data/iotmal_x86.parquet"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("--repeats debe ser al menos 2.")

    datasets = load_base_samples(args.cic_dir, args.iotmal)
    records = []
    for size_index, sample_size in enumerate(SAMPLE_SIZES_PER_CLASS):
        for repetition in range(args.repeats):
            for dataset_index, (dataset_name, frame) in enumerate(datasets.items()):
                seed = args.seed + repetition * 10_000 + dataset_index * 1_000
                scores = evaluate_sample(
                    frame,
                    sample_size,
                    sample_seed=seed,
                    split_seed=seed + 1,
                    model_seed=seed + 2,
                )
                for model_name, result in zip(get_models(), scores):
                    records.append(
                        {
                            "dataset": dataset_name,
                            "samples_per_class": sample_size,
                            "repetition": repetition + 1,
                            "seed": seed,
                            "model": model_name,
                            **result,
                        }
                    )
        print(
            f"Completado: {sample_size:,} filas por clase "
            f"({size_index + 1}/{len(SAMPLE_SIZES_PER_CLASS)} tamaños).",
            flush=True,
        )

    runs = pd.DataFrame(records)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    runs.to_csv(
        args.output_dir / "variabilidad_repeticiones.csv",
        index=False,
        float_format="%.8f",
    )
    summarize_runs(runs).to_csv(
        args.output_dir / "variabilidad_resumen.csv",
        index=False,
        float_format="%.8f",
    )
    summarize_differences(runs).to_csv(
        args.output_dir / "variabilidad_diferencias.csv",
        index=False,
        float_format="%.8f",
    )
    print(
        f"Guardadas {len(runs)} evaluaciones en {args.output_dir}.",
        flush=True,
    )


if __name__ == "__main__":
    main()
