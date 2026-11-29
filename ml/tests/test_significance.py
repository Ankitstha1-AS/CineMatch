"""Tests for the paired significance helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from ml.evaluation.significance import (
    bootstrap_ci,
    compare_per_user,
    paired_wilcoxon,
)


def test_bootstrap_ci_brackets_the_mean() -> None:
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    lower, upper = bootstrap_ci(values, resamples=500, seed=1)

    assert lower <= values.mean() <= upper
    assert lower < upper


def test_bootstrap_ci_is_deterministic_and_handles_constants() -> None:
    values = [0.5] * 10
    assert bootstrap_ci(values, seed=3) == (0.5, 0.5)
    assert bootstrap_ci(values, seed=3) == bootstrap_ci(values, seed=3)


def test_bootstrap_ci_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        bootstrap_ci([])
    with pytest.raises(ValueError):
        bootstrap_ci([1.0], confidence=1.0)


def test_wilcoxon_identical_samples_is_not_significant() -> None:
    values = [0.5, 0.6, 0.7, 0.8]
    result = paired_wilcoxon(values, values)

    assert result["p_value"] == 1.0
    assert result["mean_difference"] == 0.0


def test_wilcoxon_detects_a_consistent_difference() -> None:
    first = [0.9, 0.8, 0.85, 0.95, 0.88, 0.92]
    second = [0.5, 0.4, 0.45, 0.55, 0.48, 0.52]

    result = paired_wilcoxon(first, second)

    assert result["mean_difference"] == pytest.approx(0.4)
    assert result["p_value"] < 0.05


def test_compare_per_user_joins_and_reports_change() -> None:
    first = pd.DataFrame({"userId": [1, 2, 3], "rmse": [0.8, 0.9, 1.0]})
    second = pd.DataFrame({"userId": [2, 3, 4], "rmse": [1.0, 1.2, 1.4]})

    result = compare_per_user(first, second, metric="rmse", seed=1)

    assert result["users"] == 2
    assert result["mean_first"] == pytest.approx(0.95)
    assert result["mean_second"] == pytest.approx(1.1)
    assert result["mean_difference"] == pytest.approx(-0.15)
    assert result["relative_change"] == pytest.approx(-0.15 / 1.1)
    assert result["ci_lower"] <= result["ci_upper"]


def test_compare_per_user_requires_the_metric() -> None:
    with pytest.raises(ValueError):
        compare_per_user(
            pd.DataFrame({"userId": [1], "mae": [1.0]}),
            pd.DataFrame({"userId": [1], "rmse": [1.0]}),
            metric="rmse",
        )
