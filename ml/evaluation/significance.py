"""Statistical comparison of models over users.

AGENTS.md section 4 requires paired Wilcoxon signed-rank tests and bootstrap
confidence intervals over per-user metrics, reported alongside the aggregate
numbers. These helpers are pure functions so they can be unit-tested.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def bootstrap_ci(
    values: np.ndarray | list[float],
    *,
    statistic: str = "mean",
    confidence: float = 0.95,
    resamples: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    """Return a percentile bootstrap confidence interval for the mean.

    Args:
        values: Per-user metric values.
        statistic: ``"mean"`` (default) or ``"median"``.
        confidence: Interval width, e.g. 0.95.
        resamples: Bootstrap draws.
        seed: RNG seed for reproducibility.

    Returns:
        ``(lower, upper)`` bounds.
    """

    sample = np.asarray(values, dtype=float)
    sample = sample[np.isfinite(sample)]
    if sample.size == 0:
        raise ValueError("values must contain at least one finite number")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")

    reducer = np.mean if statistic == "mean" else np.median
    rng = np.random.default_rng(seed)
    draws = rng.choice(sample, size=(resamples, sample.size), replace=True)
    estimates = reducer(draws, axis=1)
    tail = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(estimates, [tail, 1.0 - tail])
    return float(lower), float(upper)


def paired_wilcoxon(
    first: np.ndarray | list[float], second: np.ndarray | list[float]
) -> dict[str, float]:
    """Run a two-sided paired Wilcoxon signed-rank test.

    Returns the statistic, p-value and the mean paired difference
    (``first - second``). When every difference is zero the test is undefined;
    the function returns ``p_value = 1.0`` in that case.
    """

    a = np.asarray(first, dtype=float)
    b = np.asarray(second, dtype=float)
    if a.shape != b.shape:
        raise ValueError("paired samples must have the same length")
    if a.size == 0:
        raise ValueError("paired samples must not be empty")

    differences = a - b
    if np.allclose(differences, 0.0):
        return {"statistic": 0.0, "p_value": 1.0, "mean_difference": 0.0}

    result = stats.wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
    return {
        "statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "mean_difference": float(differences.mean()),
    }


def compare_per_user(
    first: pd.DataFrame,
    second: pd.DataFrame,
    *,
    metric: str,
    user_column: str = "userId",
    seed: int = 42,
) -> dict[str, object]:
    """Compare two models on a per-user metric.

    Frames are joined on ``user_column`` so only users scored by both models are
    compared. ``metric`` is the column to test, e.g. ``"rmse"`` or ``"ndcg@10"``.

    Returns:
        Mean values, relative change, Wilcoxon result and bootstrap interval for
        the mean paired difference.
    """

    if metric not in first.columns or metric not in second.columns:
        raise ValueError(f"both frames need a {metric!r} column")

    merged = first[[user_column, metric]].merge(
        second[[user_column, metric]], on=user_column, suffixes=("_first", "_second")
    )
    first_values = merged[f"{metric}_first"].to_numpy(dtype=float)
    second_values = merged[f"{metric}_second"].to_numpy(dtype=float)
    differences = first_values - second_values

    lower, upper = bootstrap_ci(differences, seed=seed)
    test = paired_wilcoxon(first_values, second_values)
    mean_first = float(first_values.mean())
    mean_second = float(second_values.mean())

    return {
        "users": int(len(merged)),
        "mean_first": mean_first,
        "mean_second": mean_second,
        "relative_change": ((mean_first - mean_second) / mean_second if mean_second else 0.0),
        "mean_difference": float(differences.mean()),
        "ci_lower": lower,
        "ci_upper": upper,
        "p_value": test["p_value"],
        "statistic": test["statistic"],
    }
