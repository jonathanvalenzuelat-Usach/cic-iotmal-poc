"""Reproducible repeated-CV experiment for the final project prototype."""

from __future__ import annotations

from functools import partial
from itertools import combinations
from pathlib import Path
import tarfile
import tempfile

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline

from src.data_loader import load_iotmal, sample_cic_ids2017
from src.models import get_models
from src.stats_tests import corrected_repeated_cv_test, holm_adjust


METRICS = (
    "precision",
    "recall",
    "f1",
    "balanced_accuracy",
    "matthews_correlation",
)
FEATURE_EXCLUSIONS = {"hash", "malwarefamily", "arch", "label", "binary_label"}
DYNAMIC_FEATURE_TERMS = (
    "duration",
    "iat",
    "rate",
    "length",
    "size",
    "header",
    "packet",
    "flow",
    "flag",
    "count",
    "total",
    "tot",
    "bytes",
    "variance",
    "std",
    "avg",
    "min",
    "max",
)


def _numeric_features(frame: pd.DataFrame) -> list[str]:
    return [
        column
        for column in frame.select_dtypes(include="number").columns
        if str(column).strip().lower() not in FEATURE_EXCLUSIONS
    ]


def _balanced_sample(
    frame: pd.DataFrame, samples_per_class: int, random_state: int
) -> pd.DataFrame:
    if samples_per_class < 1:
        raise ValueError("samples_per_class debe ser positivo.")
    if "binary_label" not in frame:
        raise KeyError("El conjunto debe contener la columna binary_label.")
    counts = frame["binary_label"].value_counts()
    if set(counts.index) != {0, 1}:
        raise ValueError("El conjunto debe incluir ambas clases binarias.")
    n = min(samples_per_class, int(counts.min()))
    if n < samples_per_class:
        raise ValueError(
            f"Solo hay {n} filas disponibles por clase; "
            f"se solicitaron {samples_per_class}."
        )
    return (
        frame.groupby("binary_label", group_keys=False)
        .sample(n=n, random_state=random_state)
        .sample(frac=1, random_state=random_state)
        .reset_index(drop=True)
    )


def _feature_groups(features: list[str]) -> dict[str, list[str] | None]:
    dynamic = [
        column
        for column in features
        if any(term in str(column).strip().lower() for term in DYNAMIC_FEATURE_TERMS)
    ]
    if not dynamic:
        raise ValueError("No se identificaron variables de flujo/dinámica.")
    return {
        "all_features": features,
        "flow_dynamics": dynamic,
        "top_10_mutual_information": None,
    }


def _make_pipeline(
    model,
    feature_group: str,
    seed: int,
    feature_count: int,
) -> Pipeline:
    steps = [("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
    if feature_group == "top_10_mutual_information":
        steps.append(
            (
                "select",
                SelectKBest(
                    score_func=partial(mutual_info_classif, random_state=seed),
                    k=min(10, feature_count),
                ),
            )
        )
    steps.append(("classifier", model))
    return Pipeline(steps)


def load_iotmal_architecture(
    data_root: str | Path, architecture: str
) -> tuple[pd.DataFrame, Path]:
    """Load one architecture from a Parquet file or its compressed archive.

    The ARM Parquet archive distributed by the dataset is supported without
    unpacking the unrelated SAR and STRACE files.
    """
    root = Path(data_root)
    arch = architecture.strip().lower()
    if not arch:
        raise ValueError("architecture no puede estar vacía.")
    candidates = [
        root / arch / "Parquet Format" / "pcap.parquet",
        root / arch / "Parquet Format.tar.xz",
        root / arch / "Parquet_Format.tar.xz",
        root / f"iotmal_{arch}.parquet",
    ]
    source = next((path for path in candidates if path.is_file()), None)
    if source is None and arch == "x86":
        repo_file = Path("data/iotmal_x86.parquet")
        if repo_file.is_file():
            source = repo_file
    if source is None:
        raise FileNotFoundError(
            f"No se encontró Parquet PCAP para {arch} bajo {root}. "
            "Se esperaba <raíz>/<arquitectura>/Parquet Format/pcap.parquet "
            "o el archivo Parquet Format.tar.xz."
        )

    if source.suffix.lower() == ".xz":
        with tarfile.open(source, mode="r:xz") as archive:
            members = [
                member
                for member in archive.getmembers()
                if member.isfile()
                and member.name.replace("\\", "/").endswith(
                    "Parquet Format/pcap.parquet"
                )
            ]
            if len(members) != 1:
                raise ValueError(
                    f"Se esperaba un único pcap.parquet dentro de {source}."
                )
            extracted = archive.extractfile(members[0])
            if extracted is None:
                raise OSError(f"No se pudo leer {members[0].name} de {source}.")
            with tempfile.TemporaryDirectory(prefix="iotmal-pcap-") as temp_dir:
                parquet_path = Path(temp_dir) / "pcap.parquet"
                with parquet_path.open("wb") as output:
                    output.write(extracted.read())
                frame = load_iotmal(parquet_path)
    else:
        frame = load_iotmal(source)

    frame = frame.loc[
        frame["Arch"].astype("string").str.strip().str.lower() == arch
    ].copy()
    if frame.empty:
        raise ValueError(
            f"El archivo {source} no contiene filas con Arch={architecture!r}."
        )
    return frame, source


def run_repeated_cv(
    datasets: dict[str, pd.DataFrame],
    samples_per_class: int = 5_000,
    n_splits: int = 5,
    n_repeats: int = 2,
    random_state: int = 2026,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run repeated stratified CV and corrected pairwise tests.

    Model and feature configurations are compared on identical folds within
    each dataset. No inferential test compares unlike dataset schemas.
    """
    if n_splits < 2 or n_repeats < 1:
        raise ValueError("Se requieren al menos 2 folds y 1 repetición.")
    if not datasets:
        raise ValueError("Se requiere al menos un dataset.")

    metric_rows: list[dict] = []
    tests_by_family: list[tuple[str, str, dict]] = []

    for dataset_name, source_frame in datasets.items():
        sampled = _balanced_sample(
            source_frame, samples_per_class, random_state
        )
        feature_columns = _numeric_features(sampled)
        if not feature_columns:
            raise ValueError(f"{dataset_name} no tiene variables numéricas.")
        x = (
            sampled[feature_columns]
            .replace([np.inf, -np.inf], np.nan)
            .reset_index(drop=True)
        )
        y = sampled["binary_label"].astype("int8").reset_index(drop=True)
        feature_groups = _feature_groups(feature_columns)
        predictions_by_config: dict[str, dict[str, list[float]]] = {}
        splits = list(
            RepeatedStratifiedKFold(
                n_splits=n_splits,
                n_repeats=n_repeats,
                random_state=random_state,
            ).split(x, y)
        )

        for feature_group, selected_columns in feature_groups.items():
            x_group = x if selected_columns is None else x[selected_columns]
            for model_name in get_models(random_state=random_state):
                config = f"{feature_group}/{model_name}"
                predictions_by_config[config] = {
                    metric: [] for metric in METRICS
                }
                for split_index, (train_indices, test_indices) in enumerate(splits):
                    repeat_index = split_index // n_splits
                    fold_index = split_index % n_splits
                    seed = random_state + repeat_index * 100 + fold_index
                    model = get_models(random_state=seed)[model_name]
                    pipeline = _make_pipeline(
                        model,
                        feature_group,
                        seed,
                        x_group.shape[1],
                    )
                    x_train = x_group.iloc[train_indices]
                    x_test = x_group.iloc[test_indices]
                    y_train = y.iloc[train_indices]
                    y_test = y.iloc[test_indices]
                    pipeline.fit(x_train, y_train)
                    y_pred = pipeline.predict(x_test)
                    scores = {
                        "precision": precision_score(
                            y_test, y_pred, zero_division=0
                        ),
                        "recall": recall_score(y_test, y_pred, zero_division=0),
                        "f1": f1_score(y_test, y_pred, zero_division=0),
                        "balanced_accuracy": balanced_accuracy_score(
                            y_test, y_pred
                        ),
                        "matthews_correlation": matthews_corrcoef(
                            y_test, y_pred
                        ),
                    }
                    for metric, score in scores.items():
                        predictions_by_config[config][metric].append(
                            float(score)
                        )
                    metric_rows.append(
                        {
                            "dataset": dataset_name,
                            "feature_set": feature_group,
                            "model": model_name,
                            "configuration": config,
                            "repeat": repeat_index + 1,
                            "fold": fold_index + 1,
                            "seed": seed,
                            "n_features": x_group.shape[1],
                            "n_train": len(train_indices),
                            "n_test": len(test_indices),
                            **scores,
                        }
                    )

        for metric in METRICS:
            comparisons = []
            for config_a, config_b in combinations(
                sorted(predictions_by_config), 2
            ):
                result = corrected_repeated_cv_test(
                    predictions_by_config[config_a][metric],
                    predictions_by_config[config_b][metric],
                    n_splits=n_splits,
                )
                comparisons.append(
                    {
                        "dataset": dataset_name,
                        "metric": metric,
                        "configuration_a": config_a,
                        "configuration_b": config_b,
                        **result,
                    }
                )
            adjusted = holm_adjust(
                [comparison["p_value"] for comparison in comparisons]
            )
            for comparison, adjusted_p in zip(comparisons, adjusted):
                comparison["p_value_holm"] = float(adjusted_p)
                comparison["significant_holm_0_05"] = bool(adjusted_p < 0.05)
            tests_by_family.extend(
                (dataset_name, metric, comparison)
                for comparison in comparisons
            )

    metrics_frame = pd.DataFrame(metric_rows)
    tests_frame = pd.DataFrame(
        [result for _, _, result in tests_by_family]
    )
    return metrics_frame, tests_frame


def sample_cic_ids_dataset(
    cic_ids_dir: str | Path,
    samples_per_class: int = 5_000,
    random_state: int = 2026,
) -> pd.DataFrame:
    """Read the CIC-IDS2017 MachineLearningCVE CSVs in bounded-memory chunks."""
    root = Path(cic_ids_dir)
    paths = sorted(root.glob("*.csv"))
    if not paths:
        raise FileNotFoundError(f"No se encontraron CSV en {root}.")
    return sample_cic_ids2017(
        paths,
        samples_per_class=samples_per_class,
        chunksize=25_000,
        random_state=random_state,
    )
