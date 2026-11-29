"""Tests for the cold-start experiment helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from ml.evaluation.cold_start import (
    cold_start_experiment,
    eligible_users,
    reveal_history,
)

TRAIN = pd.DataFrame(
    [
        (1, 10, 5.0, 100),
        (1, 11, 4.0, 200),
        (1, 12, 3.0, 300),
        (1, 13, 2.0, 400),
        (2, 10, 4.0, 50),
        (2, 11, 5.0, 150),
        (3, 10, 5.0, 10),
        (3, 11, 5.0, 20),
        (3, 12, 5.0, 30),
        (3, 13, 5.0, 40),
    ],
    columns=["userId", "movieId", "rating", "timestamp"],
)

TEST = pd.DataFrame(
    [
        (1, 20, 5.0, 500),
        (1, 21, 1.0, 600),
        (3, 20, 4.0, 70),
    ],
    columns=["userId", "movieId", "rating", "timestamp"],
)

CATALOGUE = np.array([10, 11, 12, 13, 20, 21])


class DummyModel:
    """Constant model implementing the protocol for structure tests."""

    def __init__(self, name: str, value: float) -> None:
        self.name = name
        self.value = value
        self.fitted_on = 0

    def fit(self, ratings: pd.DataFrame) -> None:
        self.fitted_on = len(ratings)

    def predict(self, user_ids: np.ndarray, movie_ids: np.ndarray) -> np.ndarray:
        return np.full(len(np.asarray(user_ids)), self.value)

    def score_items(self, user_id: int, movie_ids: np.ndarray) -> np.ndarray:
        return np.full(len(np.asarray(movie_ids)), self.value)

    def describe(self) -> dict[str, object]:
        return {"value": self.value}


def test_eligible_users_filters_and_samples_deterministically() -> None:
    assert eligible_users(TRAIN, min_ratings=4) == [1, 3]
    sampled = eligible_users(TRAIN, min_ratings=2, max_users=1, seed=7)
    assert sampled == eligible_users(TRAIN, min_ratings=2, max_users=1, seed=7)
    assert len(sampled) == 1


def test_eligible_users_rejects_empty_selection() -> None:
    with pytest.raises(ValueError):
        eligible_users(TRAIN, min_ratings=99)


def test_reveal_history_takes_the_earliest_ratings() -> None:
    revealed = reveal_history(TRAIN, [1, 3], 2)

    assert revealed.groupby("userId").size().to_dict() == {1: 2, 3: 2}
    assert revealed[revealed["userId"] == 1]["movieId"].tolist() == [10, 11]
    assert revealed[revealed["userId"] == 3]["movieId"].tolist() == [10, 11]


def test_reveal_history_validates_input() -> None:
    with pytest.raises(ValueError):
        reveal_history(TRAIN, [1], 0)
    with pytest.raises(ValueError):
        reveal_history(TRAIN, [999], 1)


def test_cold_start_experiment_records_every_level() -> None:
    payload = cold_start_experiment(
        lambda: [DummyModel("M1", 4.0), DummyModel("M5", 4.0)],
        train=TRAIN,
        test=TEST,
        catalogue=CATALOGUE,
        users=[1, 3],
        counts=(1, 3),
        k_values=(5,),
    )

    assert payload["counts"] == [1, 3]
    assert payload["users"] == 2
    results = payload["results"]
    assert isinstance(results, dict)
    for name in ("M1", "M5"):
        levels = results[name]
        assert set(levels) == {"1", "3"}
        assert levels["1"]["history_ratings"] == 2  # 2 users x 1 rating
        assert levels["3"]["history_ratings"] == 6  # 2 users x 3 ratings
        assert "rmse" in levels["1"]["rating"]
        assert "ndcg@5" in levels["1"]["ranking"]["metrics"]
