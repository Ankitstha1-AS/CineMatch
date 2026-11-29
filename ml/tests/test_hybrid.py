"""Tests for the adaptive hybrid (M5)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from ml.features import MovieFeatures
from ml.models import HybridModel

MOVIES = pd.DataFrame(
    {
        "movieId": [1, 2, 3, 4, 5],
        "title": ["A", "B", "C", "D", "E"],
        "genres": ["Action", "Action", "Action", "Drama", "Comedy"],
    }
)

RATINGS = pd.DataFrame(
    [
        (10, 1, 5.0),
        (10, 2, 5.0),
        (10, 3, 5.0),
        (10, 4, 1.0),
        (20, 1, 4.0),
        (20, 2, 5.0),
        (20, 3, 4.0),
        (20, 4, 2.0),
        (30, 1, 5.0),
        (30, 2, 4.0),
        (30, 3, 5.0),
        (30, 4, 1.0),
        (40, 1, 4.0),
        (40, 2, 4.0),
        (40, 3, 5.0),
        (40, 4, 2.0),
        (50, 4, 5.0),
        (50, 5, 5.0),
        (60, 4, 4.0),
        (60, 5, 5.0),
    ],
    columns=["userId", "movieId", "rating"],
)


def make_model(**overrides: object) -> HybridModel:
    features = MovieFeatures.build(MOVIES, None, min_df=1)
    params: dict[str, object] = {
        "alpha_max": 0.9,
        "alpha_min": 0.1,
        "decay": 0.05,
        "knn_neighbours": 3,
        "svd_factors": 2,
        "bias_regularisation": 0.5,
        "bias_iterations": 5,
    }
    params.update(overrides)
    return HybridModel(features, **params)


def test_alpha_schedule_decays_with_history() -> None:
    model = make_model()
    model.rating_counts = {1: 0, 2: 10, 3: 10_000}

    assert model.alpha_for(1) == pytest.approx(0.9)
    assert 0.1 < model.alpha_for(2) < 0.9
    assert model.alpha_for(3) == pytest.approx(0.1, abs=1e-6)
    assert model.alpha_for(2) > model.alpha_for(3)
    assert model.alpha_for(999) == pytest.approx(0.9)  # unknown user = cold start


def test_alpha_values_are_validated() -> None:
    with pytest.raises(ValueError):
        make_model(alpha_max=0.4, alpha_min=0.6)
    with pytest.raises(ValueError):
        make_model(alpha_max=1.5)


def test_hybrid_fits_components_and_blends() -> None:
    model = make_model()
    model.fit(RATINGS)

    assert model.rating_counts[10] == 4
    assert model.user_means[10] == pytest.approx(4.0)

    scores = model.score_items(10, np.array([2, 5]))
    assert np.all((scores >= 0.0) & (scores <= 1.0))
    assert scores[0] > scores[1]  # similar Action movies beat the unrelated one

    predictions = model.predict(np.array([10, 20]), np.array([2, 3]))
    assert np.all((predictions >= 0.5) & (predictions <= 5.0))


def test_zero_rating_user_falls_back_to_popularity() -> None:
    model = make_model()
    model.fit(RATINGS)

    scores = model.score_items(999, np.array([2, 4]))
    assert np.all((scores >= 0.0) & (scores <= 1.0))
    assert scores[0] > scores[1]  # popular, well-rated Action vs disliked Drama
