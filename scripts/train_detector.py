"""Train and save the final binary intrusion-detection prototype."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data_loader import load_iotmal
from src.prototype import save_detector, train_detector


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/iotmal_x86.parquet"),
        help="CSV o Parquet etiquetado de CIC-YNU-IoTMal.",
    )
    parser.add_argument(
        "--architecture",
        default="x86",
        help="Arquitectura que se seleccionará de la columna Arch.",
    )
    parser.add_argument(
        "--model",
        choices=("logistic", "decision_tree", "random_forest", "knn"),
        default="random_forest",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/iotmal_detector.joblib"),
    )
    args = parser.parse_args()

    frame = load_iotmal(args.data)
    frame = frame.loc[
        frame["Arch"].astype("string").str.strip().str.lower()
        == args.architecture.strip().lower()
    ].copy()
    if frame.empty:
        parser.error(
            f"No hay filas de arquitectura {args.architecture!r} en {args.data}."
        )
    bundle = train_detector(
        frame, model_name=args.model, random_state=args.seed
    )
    path = save_detector(bundle, args.output)
    print(
        f"Modelo guardado en {path}; arquitectura={args.architecture}; "
        f"clasificador={args.model}; variables={len(bundle['feature_columns'])}."
    )


if __name__ == "__main__":
    main()
