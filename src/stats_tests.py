"""Pruebas estadísticas exploratorias para resultados de validación cruzada."""

from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, t, wilcoxon


def _validated_scores(model_scores: dict) -> dict[str, np.ndarray]:
    """Valida que las métricas sean finitas y estén emparejadas por fold."""
    if not model_scores:
        raise ValueError("Se requiere al menos un modelo con resultados.")

    scores = {
        name: np.asarray(values, dtype=float)
        for name, values in model_scores.items()
    }
    if any(values.ndim != 1 for values in scores.values()):
        raise ValueError("Cada modelo debe tener una lista unidimensional de puntuaciones.")
    lengths = {len(values) for values in scores.values()}
    if len(lengths) != 1 or next(iter(lengths)) < 2:
        raise ValueError("Todos los modelos deben tener al menos dos folds emparejados.")
    if any(not np.isfinite(values).all() for values in scores.values()):
        raise ValueError("Las puntuaciones deben ser numéricas y finitas.")
    return scores


def paired_wilcoxon(scores_a: dict, scores_b: dict) -> pd.DataFrame:
    """Compara dos condiciones por modelo con la prueba de rangos de Wilcoxon.

    ``scores_a`` y ``scores_b`` deben contener listas emparejadas de métricas
    (por ejemplo, resultados de los mismos folds). Solo se comparan los nombres
    de modelo presentes en ambos diccionarios.
    """
    # Intersección y orden estable: evita comparar modelos que solo aparecen
    # en una condición y facilita reproducir/leer la tabla resultante.
    names = sorted(set(scores_a).intersection(scores_b))
    rows = []
    for name in names:
        # Wilcoxon es una prueba pareada no paramétrica; cada posición de las
        # listas debe corresponder a la misma partición experimental.
        a = np.asarray(scores_a[name], dtype=float)
        b = np.asarray(scores_b[name], dtype=float)
        if a.ndim != 1 or b.ndim != 1 or len(a) != len(b) or len(a) < 2:
            raise ValueError(f"El modelo {name!r} requiere al menos dos pares de puntuaciones.")
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"Las puntuaciones del modelo {name!r} deben ser finitas.")
        if np.array_equal(a, b):
            statistic, p_value = 0.0, 1.0
        else:
            statistic, p_value = wilcoxon(a, b)

        # Se conservan promedios y diferencia para interpretar dirección y
        # magnitud, además del estadístico y su valor p.
        rows.append({
            "model": name,
            "mean_a": a.mean(),
            "mean_b": b.mean(),
            "difference_b_minus_a": b.mean() - a.mean(),
            "wilcoxon_statistic": statistic,
            "p_value": p_value,
        })
    return pd.DataFrame(rows)


def pairwise_wilcoxon(model_scores: dict) -> pd.DataFrame:
    """Compara todos los pares de modelos y ajusta valores p con Holm.

    Cada lista debe representar los mismos folds. El ajuste controla el error
    familiar al realizar varias comparaciones post hoc tras Friedman.
    """
    scores = _validated_scores(model_scores)
    if len(scores) < 2:
        raise ValueError("Se requieren al menos dos modelos para comparaciones pareadas.")
    pairs = list(combinations(sorted(scores), 2))
    rows = []
    for model_a, model_b in pairs:
        a, b = scores[model_a], scores[model_b]
        if np.array_equal(a, b):
            statistic, p_value = 0.0, 1.0
        else:
            statistic, p_value = wilcoxon(a, b)
        rows.append({
            "model_a": model_a,
            "model_b": model_b,
            "mean_difference_b_minus_a": float((b - a).mean()),
            "wilcoxon_statistic": float(statistic),
            "p_value": float(p_value),
        })

    # Holm-Bonferroni: ordena p-valores y aplica factores decrecientes,
    # manteniendo el ajuste monótono para cada comparación.
    raw_p_values = np.asarray([row["p_value"] for row in rows])
    order = np.argsort(raw_p_values)
    adjusted = np.empty_like(raw_p_values)
    running_max = 0.0
    for rank, index in enumerate(order):
        running_max = max(running_max, (len(order) - rank) * raw_p_values[index])
        adjusted[index] = min(running_max, 1.0)
    for row, adjusted_p in zip(rows, adjusted):
        row["p_value_holm"] = float(adjusted_p)
    return pd.DataFrame(rows)


def friedman_across_models(model_scores: dict) -> dict:
    """Contrasta si hay diferencias globales entre varios modelos.

    Cada modelo debe tener la misma cantidad de resultados emparejados
    (normalmente, el mismo número de folds de validación cruzada). Un resultado
    significativo indica que al menos un modelo difiere; no identifica cuál.
    """
    # SciPy recibe puntuaciones por modelo; cada posición debe ser el mismo fold.
    scores = _validated_scores(model_scores)
    if len(scores) < 3:
        raise ValueError("La prueba de Friedman requiere al menos tres modelos.")
    groups = list(scores.values())
    statistic, p_value = friedmanchisquare(*groups)
    return {"statistic": float(statistic), "p_value": float(p_value)}


def bootstrap_binary_metric_differences(
    y_true_a,
    y_pred_a,
    y_true_b,
    y_pred_b,
    n_resamples: int = 2_000,
    confidence_level: float = 0.95,
    random_state: int = 42,
) -> dict[str, dict[str, float]]:
    """Estima intervalos bootstrap para F1 y recall de dos muestras independientes.

    El remuestreo se estratifica por etiqueta para conservar la cantidad de
    positivos y negativos de cada conjunto. La diferencia se calcula como B-A.
    """
    if n_resamples < 100:
        raise ValueError("Se requieren al menos 100 remuestreos bootstrap.")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level debe estar entre 0 y 1.")

    def validate_pair(y_true, y_pred, name):
        true = np.asarray(y_true)
        pred = np.asarray(y_pred)
        if true.ndim != 1 or pred.ndim != 1 or len(true) != len(pred) or len(true) == 0:
            raise ValueError(f"Las etiquetas de {name} deben ser vectores no vacíos del mismo largo.")
        if not np.isin(true, [0, 1]).all() or not np.isin(pred, [0, 1]).all():
            raise ValueError(f"Las etiquetas de {name} deben ser binarias (0/1).")
        if set(np.unique(true)) != {0, 1}:
            raise ValueError(f"{name} debe incluir ambas clases reales (0 y 1).")
        return true.astype(np.int8), pred.astype(np.int8)

    true_a, pred_a = validate_pair(y_true_a, y_pred_a, "A")
    true_b, pred_b = validate_pair(y_true_b, y_pred_b, "B")
    rng = np.random.default_rng(random_state)
    bootstrap_scores = {"f1": [], "recall": []}

    def stratified_predictions(y_true, y_pred):
        # Separa predicciones por clase real; el bootstrap conserva ambas
        # cantidades de clase y solo remuestrea observaciones dentro de ellas.
        return (
            y_pred[y_true == 1],
            y_pred[y_true == 0],
        )

    positive_a, negative_a = stratified_predictions(true_a, pred_a)
    positive_b, negative_b = stratified_predictions(true_b, pred_b)

    def score_from_predictions(positive_predictions, negative_predictions):
        true_positive = int(np.count_nonzero(positive_predictions == 1))
        false_positive = int(np.count_nonzero(negative_predictions == 1))
        false_negative = len(positive_predictions) - true_positive
        recall = true_positive / len(positive_predictions)
        denominator = 2 * true_positive + false_positive + false_negative
        f1 = 2 * true_positive / denominator if denominator else 0.0
        return f1, recall

    observed_a = score_from_predictions(positive_a, negative_a)
    observed_b = score_from_predictions(positive_b, negative_b)
    for _ in range(n_resamples):
        sample_positive_a = rng.choice(positive_a, size=len(positive_a), replace=True)
        sample_negative_a = rng.choice(negative_a, size=len(negative_a), replace=True)
        sample_positive_b = rng.choice(positive_b, size=len(positive_b), replace=True)
        sample_negative_b = rng.choice(negative_b, size=len(negative_b), replace=True)
        score_a = score_from_predictions(sample_positive_a, sample_negative_a)
        score_b = score_from_predictions(sample_positive_b, sample_negative_b)
        bootstrap_scores["f1"].append(score_b[0] - score_a[0])
        bootstrap_scores["recall"].append(score_b[1] - score_a[1])

    alpha = 1 - confidence_level
    results = {}
    for index, metric in enumerate(("f1", "recall")):
        lower, upper = np.quantile(
            bootstrap_scores[metric], [alpha / 2, 1 - alpha / 2]
        )
        results[metric] = {
            "estimate_a": float(observed_a[index]),
            "estimate_b": float(observed_b[index]),
            "difference_b_minus_a": float(observed_b[index] - observed_a[index]),
            "ci_lower": float(lower),
            "ci_upper": float(upper),
        }
    return results


def corrected_repeated_cv_test(
    scores_a,
    scores_b,
    n_splits: int,
    confidence_level: float = 0.95,
) -> dict[str, float]:
    """Compara dos configuraciones con la corrección de Nadeau-Bengio.

    Las puntuaciones deben proceder de los mismos folds de una validación
    cruzada repetida. La corrección reduce la varianza estimada para reflejar
    que los conjuntos de entrenamiento se solapan entre folds.
    """
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    if a.ndim != 1 or b.ndim != 1 or len(a) != len(b) or len(a) < 2:
        raise ValueError("Se requieren dos vectores unidimensionales emparejados.")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Las puntuaciones deben ser numéricas y finitas.")
    if n_splits < 2:
        raise ValueError("n_splits debe ser al menos 2.")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level debe estar entre 0 y 1.")

    differences = b - a
    estimate = float(differences.mean())
    sample_count = len(differences)
    test_train_ratio = 1 / (n_splits - 1)
    corrected_variance = (1 / sample_count + test_train_ratio) * float(
        differences.var(ddof=1)
    )
    standard_error = float(np.sqrt(corrected_variance))
    degrees_freedom = sample_count - 1
    critical_value = float(
        t.ppf((1 + confidence_level) / 2, degrees_freedom)
    )

    if standard_error == 0:
        p_value = 1.0 if estimate == 0 else 0.0
        statistic = 0.0 if estimate == 0 else float(np.copysign(np.inf, estimate))
    else:
        statistic = estimate / standard_error
        p_value = max(
            float(2 * t.sf(abs(statistic), degrees_freedom)),
            float(np.finfo(float).tiny),
        )

    return {
        "mean_difference_b_minus_a": estimate,
        "standard_error": standard_error,
        "ci_lower": estimate - critical_value * standard_error,
        "ci_upper": estimate + critical_value * standard_error,
        "statistic": float(statistic),
        "degrees_freedom": float(degrees_freedom),
        "p_value": p_value,
        "confidence_level": confidence_level,
        "test_train_ratio": test_train_ratio,
    }


def holm_adjust(p_values) -> np.ndarray:
    """Ajusta una familia de valores p con el procedimiento de Holm."""
    values = np.asarray(p_values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Los valores p deben ser un vector finito.")
    if ((values < 0) | (values > 1)).any():
        raise ValueError("Los valores p deben estar entre 0 y 1.")

    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running_max = 0.0
    for rank, index in enumerate(order):
        running_max = max(running_max, (len(order) - rank) * values[index])
        adjusted[index] = min(running_max, 1.0)
    return adjusted
