from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon


def paired_wilcoxon(scores_a: dict, scores_b: dict) -> pd.DataFrame:
    rows = []
    names = sorted(set(scores_a).intersection(scores_b))
    for name in names:
        a = np.asarray(scores_a[name], dtype=float)
        b = np.asarray(scores_b[name], dtype=float)
        statistic, p_value = wilcoxon(a, b)
        rows.append({
            "model": name,
            "mean_a": a.mean(),
            "mean_b": b.mean(),
            "difference_b_minus_a": b.mean() - a.mean(),
            "wilcoxon_statistic": statistic,
            "p_value": p_value,
        })
    return pd.DataFrame(rows)


def friedman_across_models(model_scores: dict) -> dict:
    groups = [np.asarray(scores, dtype=float) for scores in model_scores.values()]
    statistic, p_value = friedmanchisquare(*groups)
    return {"statistic": statistic, "p_value": p_value}
