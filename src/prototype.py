"""Train and use a small, auditable binary intrusion-detection prototype."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.final_experiment import _numeric_features
from src.models import get_models


def train_detector(
    frame: pd.DataFrame,
    model_name: str = "random_forest",
    random_state: int = 2026,
) -> dict:
    """Fit one binary classifier and retain the exact feature schema."""
    if "binary_label" not in frame:
        raise KeyError("El conjunto de entrenamiento requiere binary_label.")
    features = _numeric_features(frame)
    if not features:
        raise ValueError("No hay variables numéricas para entrenar.")
    if model_name not in get_models(random_state):
        raise ValueError(f"Modelo desconocido: {model_name}")
    labels = frame["binary_label"]
    if labels.isna().any() or not set(labels.unique()).issubset({0, 1}):
        raise ValueError("binary_label debe contener únicamente etiquetas 0/1.")
    if set(labels.unique()) != {0, 1}:
        raise ValueError("El entrenamiento debe incluir las dos clases.")

    estimator = Pipeline(
        [
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    keep_empty_features=True,
                ),
            ),
            ("classifier", get_models(random_state)[model_name]),
        ]
    )
    x = frame[features].replace([np.inf, -np.inf], np.nan)
    estimator.fit(x, labels.astype("int8"))
    return {
        "estimator": estimator,
        "feature_columns": features,
        "model_name": model_name,
        "random_state": random_state,
        "classes": [0, 1],
    }


def predict_flows(bundle: dict, flows: pd.DataFrame) -> pd.DataFrame:
    """Predict benign/malicious labels and probabilities for flow records."""
    required = bundle.get("feature_columns")
    estimator = bundle.get("estimator")
    if not isinstance(required, list) or estimator is None:
        raise ValueError("El bundle no contiene un estimador y esquema válidos.")
    missing = sorted(set(required).difference(flows.columns))
    if missing:
        raise ValueError(f"Faltan variables requeridas para predecir: {missing}")

    x = flows[required].replace([np.inf, -np.inf], np.nan)
    predictions = estimator.predict(x).astype("int8")
    output = pd.DataFrame(
        {
            "prediction": predictions,
            "prediction_label": np.where(
                predictions == 0, "benign", "malicious"
            ),
        },
        index=flows.index,
    )
    if hasattr(estimator, "predict_proba"):
        output["malicious_probability"] = estimator.predict_proba(x)[:, 1]
    return output


def save_detector(bundle: dict, path: str | Path) -> Path:
    """Persist a trained detector locally; load only trusted joblib files."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, target)
    return target


def load_detector(path: str | Path) -> dict:
    """Load a previously saved detector from a trusted local artifact."""
    return joblib.load(Path(path))
