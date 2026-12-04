import pandas as pd
import pytest

from src.data_loader import load_iotmal, sample_cic_ids2017
from src.stats_tests import (
    bootstrap_binary_metric_differences,
    corrected_repeated_cv_test,
    friedman_across_models,
    holm_adjust,
    pairwise_wilcoxon,
)


def test_iotmal_binary_label(tmp_path):
    # Crea un CSV mínimo y aislado para que la prueba no dependa del dataset real
    # ni de archivos de la máquina que ejecuta pytest.
    frame = pd.DataFrame({
        "MalwareFamily": ["Benign", "Mirai"],
        "Arch": ["x86", "x86"],
        "Rate": [1.0, 2.0],
    })
    path = tmp_path / "pcap.csv"
    frame.to_csv(path, index=False)

    # El cargador debe preservar los registros y traducir benigno/ataque a 0/1.
    loaded = load_iotmal(path)
    assert loaded["binary_label"].tolist() == [0, 1]


def test_friedman_and_pairwise_tests_use_paired_folds():
    scores = {
        "model_a": [0.70, 0.72, 0.71, 0.69, 0.73],
        "model_b": [0.80, 0.82, 0.81, 0.79, 0.83],
        "model_c": [0.75, 0.76, 0.74, 0.77, 0.75],
    }

    result = friedman_across_models(scores)
    comparisons = pairwise_wilcoxon(scores)

    assert 0 <= result["p_value"] <= 1
    assert len(comparisons) == 3
    assert (comparisons["p_value_holm"] >= comparisons["p_value"]).all()
    assert (comparisons["p_value_holm"] <= 1).all()


def test_friedman_rejects_unpaired_results():
    with pytest.raises(ValueError, match="emparejados"):
        friedman_across_models({
            "model_a": [0.7, 0.8],
            "model_b": [0.8],
            "model_c": [0.9, 0.9],
        })


def test_friedman_rejects_non_one_dimensional_results():
    with pytest.raises(ValueError, match="unidimensional"):
        friedman_across_models({
            "model_a": [[0.7, 0.8]],
            "model_b": [[0.8, 0.9]],
            "model_c": [[0.9, 0.9]],
        })


def test_pairwise_wilcoxon_handles_identical_scores():
    comparisons = pairwise_wilcoxon({
        "model_a": [0.7, 0.8],
        "model_b": [0.7, 0.8],
        "model_c": [0.7, 0.8],
    })

    assert comparisons["p_value"].tolist() == [1.0, 1.0, 1.0]


def test_sample_cic_ids2017_reads_multiple_csvs_in_balanced_binary_form(tmp_path):
    first = pd.DataFrame({
        "Flow ID": ["a", "b"],
        " Source IP": ["10.0.0.1", "10.0.0.2"],
        " Timestamp": ["t1", "t2"],
        " Destination Port": [80, 443],
        " Rate": [1.2, 2.4],
        " Label": ["BENIGN", "DoS"],
    })
    second = pd.DataFrame({
        "Flow ID": ["c", "d"],
        " Source IP": ["10.0.0.3", "10.0.0.4"],
        " Timestamp": ["t3", "t4"],
        " Destination Port": [53, 22],
        " Rate": [3.6, 4.8],
        " Label": ["BENIGN", "Bot"],
    })
    paths = [tmp_path / "day_one.csv", tmp_path / "day_two.csv"]
    first.to_csv(paths[0], index=False)
    second.to_csv(paths[1], index=False)

    sample = sample_cic_ids2017(
        paths, samples_per_class=2, chunksize=1, random_state=7
    )

    assert sample["binary_label"].value_counts().to_dict() == {0: 2, 1: 2}
    assert set(sample.columns) == {"Destination Port", "Rate", "binary_label"}
    assert sample.attrs["source_rows_by_class"] == {0: 2, 1: 2}


def test_bootstrap_metric_differences_compares_independent_binary_sets():
    y_true = [0, 0, 1, 1]
    predictions_a = [0, 1, 1, 0]
    predictions_b = [0, 0, 1, 1]

    result = bootstrap_binary_metric_differences(
        y_true,
        predictions_a,
        y_true,
        predictions_b,
        n_resamples=100,
        confidence_level=0.95,
        random_state=11,
    )

    assert result["f1"]["difference_b_minus_a"] > 0
    assert result["recall"]["difference_b_minus_a"] > 0
    assert result["f1"]["ci_lower"] <= result["f1"]["ci_upper"]


def test_corrected_repeated_cv_test_uses_paired_scores_and_returns_interval():
    result = corrected_repeated_cv_test(
        [0.70, 0.72, 0.71, 0.73, 0.69],
        [0.75, 0.77, 0.76, 0.78, 0.74],
        n_splits=5,
    )

    assert result["mean_difference_b_minus_a"] == pytest.approx(0.05)
    assert result["ci_lower"] <= result["mean_difference_b_minus_a"]
    assert result["mean_difference_b_minus_a"] <= result["ci_upper"]
    assert result["test_train_ratio"] == pytest.approx(0.25)


def test_holm_adjust_preserves_order_and_bounds():
    adjusted = holm_adjust([0.01, 0.04, 0.03])

    assert adjusted.tolist() == pytest.approx([0.03, 0.06, 0.06])
    assert (adjusted >= [0.01, 0.04, 0.03]).all()


def test_final_repeated_cv_runs_all_feature_sets_and_adjusts_tests():
    from src.final_experiment import run_repeated_cv

    frame = pd.DataFrame({
        "Flow Duration": list(range(20)) * 2,
        "Packet Size": [value % 4 for value in range(40)],
        "MalwareFamily": ["Benign"] * 20 + ["Mirai"] * 20,
        "Arch": ["x86"] * 40,
        "binary_label": [0] * 20 + [1] * 20,
    })
    metrics, tests = run_repeated_cv(
        {"synthetic": frame},
        samples_per_class=20,
        n_splits=2,
        n_repeats=1,
        random_state=5,
    )

    assert len(metrics) == 3 * 4 * 2
    assert set(metrics["feature_set"]) == {
        "all_features",
        "flow_dynamics",
        "top_10_mutual_information",
    }
    assert len(tests) == 5 * 12 * 11 // 2
    assert tests["p_value_holm"].between(0, 1).all()


def test_detector_bundle_predicts_and_rejects_missing_features():
    from src.prototype import predict_flows, train_detector

    frame = pd.DataFrame({
        "Rate": list(range(20)) * 2,
        "Packet Size": [value % 5 for value in range(40)],
        "binary_label": [0] * 20 + [1] * 20,
    })
    bundle = train_detector(frame, model_name="logistic", random_state=9)
    predictions = predict_flows(bundle, frame.drop(columns="binary_label"))

    assert len(predictions) == len(frame)
    assert set(predictions["prediction"]).issubset({0, 1})
    assert predictions["malicious_probability"].between(0, 1).all()
    with pytest.raises(ValueError, match="Faltan variables"):
        predict_flows(bundle, frame[["Rate"]])
