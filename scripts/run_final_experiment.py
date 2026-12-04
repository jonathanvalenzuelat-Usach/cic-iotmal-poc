"""Run the final repeated-CV experiment and save auditable result artifacts."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
import subprocess

import numpy
import pandas
import scipy
import sklearn

from src.final_experiment import (
    _balanced_sample,
    load_iotmal_architecture,
    run_repeated_cv,
    sample_cic_ids_dataset,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git_revision() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _worktree_dirty() -> bool | None:
    try:
        return bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--iotmal-root",
        type=Path,
        default=Path("data"),
        help="Carpeta raíz con los Parquet por arquitectura o archivos .tar.xz.",
    )
    parser.add_argument(
        "--architectures",
        nargs="+",
        choices=("arm", "mips", "mipsel", "x86"),
        default=("x86",),
    )
    parser.add_argument(
        "--cic-ids-dir",
        type=Path,
        help="Carpeta MachineLearningCVE; se omite CIC-IDS2017 si no se indica.",
    )
    parser.add_argument("--samples-per-class", type=int, default=5_000)
    parser.add_argument("--splits", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    if args.samples_per_class < 2:
        parser.error("--samples-per-class debe ser al menos 2.")
    if args.splits < 2 or args.repeats < 1:
        parser.error("--splits debe ser >=2 y --repeats >=1.")

    datasets = {}
    source_paths: dict[str, Path] = {}
    data_summary = []
    for architecture in args.architectures:
        frame, source = load_iotmal_architecture(
            args.iotmal_root, architecture
        )
        class_counts = frame["binary_label"].value_counts().to_dict()
        datasets[f"CIC-YNU-IoTMal-{architecture}"] = _balanced_sample(
            frame, args.samples_per_class, args.seed
        )
        source_paths[f"CIC-YNU-IoTMal-{architecture}"] = source
        data_summary.append(
            {
                "dataset": f"CIC-YNU-IoTMal-{architecture}",
                "source_rows_benign": int(class_counts.get(0, 0)),
                "source_rows_malicious": int(class_counts.get(1, 0)),
                "sample_rows_per_class": args.samples_per_class,
                "source": source.name,
            }
        )
        del frame

    if args.cic_ids_dir is not None:
        cic_sample = sample_cic_ids_dataset(
            args.cic_ids_dir, args.samples_per_class, args.seed
        )
        source_counts = cic_sample.attrs.get("source_rows_by_class", {})
        data_summary.append(
            {
                "dataset": "CIC-IDS2017",
                "source_rows_benign": int(source_counts.get(0, 0)),
                "source_rows_malicious": int(source_counts.get(1, 0)),
                "sample_rows_per_class": int(
                    cic_sample.attrs["sample_rows_per_class"]
                ),
                "source": f"{args.cic_ids_dir.name}/*.csv",
            }
        )
        datasets["CIC-IDS2017"] = cic_sample
        for path in sorted(args.cic_ids_dir.glob("*.csv")):
            source_paths[f"CIC-IDS2017/{path.name}"] = path

    metrics, tests = run_repeated_cv(
        datasets,
        samples_per_class=args.samples_per_class,
        n_splits=args.splits,
        n_repeats=args.repeats,
        random_state=args.seed,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "final_cv_metrics.csv"
    tests_path = args.output_dir / "final_cv_tests.csv"
    summary_path = args.output_dir / "final_dataset_manifest.csv"
    manifest_path = args.output_dir / "final_run_manifest.json"
    metrics.to_csv(metrics_path, index=False, float_format="%.12g")
    tests.to_csv(tests_path, index=False, float_format="%.12g")
    pandas.DataFrame(data_summary).to_csv(summary_path, index=False)

    try:
        requirements = Path("requirements.txt").read_text(
            encoding="utf-8"
        ).splitlines()
    except OSError:
        requirements = []
    code_files = [
        Path("src/data_loader.py"),
        Path("src/final_experiment.py"),
        Path("src/models.py"),
        Path("src/prototype.py"),
        Path("src/stats_tests.py"),
        Path("scripts/run_final_experiment.py"),
        Path("scripts/train_detector.py"),
        Path("scripts/build_final_presentation.py"),
        Path("notebooks/03_prototipo_final.ipynb"),
        Path("requirements.txt"),
        Path("requirements-lock.txt"),
    ]
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "git_revision": _git_revision(),
        "worktree_dirty": _worktree_dirty(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            "numpy": numpy.__version__,
            "pandas": pandas.__version__,
            "scikit_learn": sklearn.__version__,
            "scipy": scipy.__version__,
            "ipykernel": importlib.metadata.version("ipykernel"),
            "joblib": importlib.metadata.version("joblib"),
            "notebook": importlib.metadata.version("notebook"),
            "pyarrow": importlib.metadata.version("pyarrow"),
            "python_pptx": importlib.metadata.version("python-pptx"),
            "pytest": importlib.metadata.version("pytest"),
        },
        "requirements": requirements,
        "experiment": {
            "architectures": list(args.architectures),
            "samples_per_class": args.samples_per_class,
            "n_splits": args.splits,
            "n_repeats": args.repeats,
            "random_state": args.seed,
            "feature_sets": [
                "all_features",
                "flow_dynamics",
                "top_10_mutual_information",
            ],
            "models": ["logistic", "decision_tree", "random_forest", "knn"],
            "statistical_test": (
                "Nadeau-Bengio corrected repeated-CV t-test; "
                "Holm adjustment within dataset and metric"
            ),
        },
        "inputs": {
            name: {
                "filename": path.name,
                "sha256": _sha256(path),
            }
            for name, path in source_paths.items()
        },
        "code_sha256": {
            path.as_posix(): _sha256(path)
            for path in code_files
            if path.is_file()
        },
        "outputs": {
            "metrics": metrics_path.as_posix(),
            "corrected_tests": tests_path.as_posix(),
            "dataset_manifest": summary_path.as_posix(),
        },
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Métricas: {metrics_path} ({len(metrics)} folds-modelo)")
    print(f"Contrastes: {tests_path} ({len(tests)} comparaciones)")
    print(f"Manifiesto: {manifest_path}")
    if args.cic_ids_dir is None:
        print(
            "Nota: CIC-IDS2017 no se incluyó; indique --cic-ids-dir para "
            "ejecutar también el benchmark independiente."
        )


if __name__ == "__main__":
    main()
