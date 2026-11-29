"""Tests for the explanation generator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from ml.explanations import Explainer
from ml.features import MovieFeatures
from ml.models import ItemKNN
from scipy import sparse

MOVIES = pd.DataFrame(
    {
        "movieId": [1, 2, 3, 4],
        "title": ["Action A", "Action B", "Drama C", "Comedy D"],
        "genres": ["Action", "Action", "Drama", "Comedy"],
    }
)

TAGS = pd.DataFrame(
    {
        "userId": [1, 1, 2, 2],
        "movieId": [1, 2, 1, 2],
        "tag": ["explosive", "explosive", "action", "action"],
    }
)

RATINGS = pd.DataFrame(
    [
        (10, 1, 5.0),
        (10, 3, 1.0),
        (20, 1, 5.0),
        (20, 2, 4.0),
        (30, 1, 4.0),
        (30, 2, 5.0),
        (40, 2, 5.0),
        (40, 3, 1.0),
    ],
    columns=["userId", "movieId", "rating"],
)


@pytest.fixture()
def components() -> tuple[MovieFeatures, ItemKNN]:
    features = MovieFeatures.build(MOVIES, TAGS, min_df=1)
    knn = ItemKNN(neighbours=2, significance=1.0, shrinkage=1.0)
    knn.fit(RATINGS)
    return features, knn


def test_content_reason_uses_a_liked_shared_genre(
    components: tuple[MovieFeatures, ItemKNN],
) -> None:
    features, knn = components
    explainer = Explainer(features, knn, RATINGS, MOVIES, TAGS)

    explanation = explainer.explain(10, 2)

    assert explanation.movie_id == 2
    assert explanation.title == "Action B"
    assert explanation.content
    first = explanation.content[0]
    assert first["movie_id"] == 1
    assert first["rating"] == pytest.approx(5.0)
    assert "Action" in first["shared_genres"]
    assert "explosive" in first["shared_tags"]
    assert any("Because you rated Action A" in line for line in explanation.text)


def test_collaborative_reason_prefers_movies_the_user_rated(
    components: tuple[MovieFeatures, ItemKNN],
) -> None:
    features, knn = components
    explainer = Explainer(features, knn, RATINGS, MOVIES, TAGS)

    explanation = explainer.explain(10, 2)

    assert explanation.collaborative
    reason = explanation.collaborative[0]
    assert reason["user_rated"] is True
    assert reason["movie_id"] == 1
    assert any("also liked this" in line for line in explanation.text)


def test_explanation_is_json_serialisable(
    components: tuple[MovieFeatures, ItemKNN],
) -> None:
    features, knn = components
    explainer = Explainer(features, knn, RATINGS, MOVIES, TAGS)

    payload = explainer.explain(20, 1).as_dict()

    assert payload["movie_id"] == 1
    assert isinstance(payload["content"], list)
    assert isinstance(payload["text"], list)


def test_unknown_movie_is_rejected(components: tuple[MovieFeatures, ItemKNN]) -> None:
    features, knn = components
    explainer = Explainer(features, knn, RATINGS, MOVIES, TAGS)

    with pytest.raises(ValueError):
        explainer.explain(10, 999)


def test_user_without_signals_gets_a_popularity_fallback(
    components: tuple[MovieFeatures, ItemKNN],
) -> None:
    features, knn = components
    knn.similarity = sparse.csr_matrix(knn.similarity.shape, dtype=np.float32)
    knn.abs_similarity = sparse.csr_matrix(knn.similarity.shape, dtype=np.float32)
    explainer = Explainer(features, knn, RATINGS, MOVIES, TAGS)

    explanation = explainer.explain(999, 2)

    assert explanation.content == ()
    assert explanation.collaborative == ()
    assert explanation.text == (
        "Popular with viewers overall; rate a few movies to personalise this.",
    )
