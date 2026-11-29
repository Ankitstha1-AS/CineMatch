"""M5: adaptive hybrid of content, item-KNN and SVD.

The ranking score follows AGENTS.md section 4::

    S(u, i) = alpha(n_u) * C(u, i) + (1 - alpha(n_u)) * R(u, i)

``C`` is the content cosine (already in ``[0, 1]``) and ``R`` is the blended
collaborative rating mapped onto the same range. ``alpha`` decays exponentially
from ``alpha_max`` (new users) to ``alpha_min`` (users with a long history), so
cold users lean on content while established users lean on collaborative
signals.

Rating prediction blends the three models on the rating scale, which keeps RMSE
comparable with M0-M4.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from ml.features import MovieFeatures
from ml.models.baselines import PopularityBaseline
from ml.models.content import ContentModel
from ml.models.knn import ItemKNN
from ml.models.svd import SVDModel

MIN_RATING = 0.5
MAX_RATING = 5.0


class HybridModel:
    """Adaptive content + collaborative hybrid (M5)."""

    name = "M5"

    def __init__(
        self,
        features: MovieFeatures,
        *,
        alpha_max: float = 0.8,
        alpha_min: float = 0.2,
        decay: float = 0.01,
        rating_alpha: float = 0.2,
        ranking_knn_share: float = 0.75,
        rating_knn_share: float = 0.0,
        knn_neighbours: int = 50,
        knn_significance: float = 10.0,
        knn_shrinkage: float = 5.0,
        svd_factors: int = 32,
        bias_regularisation: float = 10.0,
        bias_iterations: int = 10,
        popularity_min_votes: float = 10.0,
        seed: int = 42,
        components: tuple[ContentModel, ItemKNN, SVDModel] | None = None,
        popularity: PopularityBaseline | None = None,
    ) -> None:
        if not 0.0 <= alpha_min <= alpha_max <= 1.0:
            raise ValueError("alpha values must satisfy 0 <= alpha_min <= alpha_max <= 1")
        if not 0.0 <= rating_alpha <= 1.0:
            raise ValueError("rating_alpha must be between 0 and 1")
        if not 0.0 <= ranking_knn_share <= 1.0:
            raise ValueError("ranking_knn_share must be between 0 and 1")
        if not 0.0 <= rating_knn_share <= 1.0:
            raise ValueError("rating_knn_share must be between 0 and 1")

        self.features = features
        self.alpha_max = alpha_max
        self.alpha_min = alpha_min
        self.decay = decay
        self.rating_alpha = rating_alpha
        self.ranking_knn_share = ranking_knn_share
        self.rating_knn_share = rating_knn_share
        self.knn_neighbours = knn_neighbours
        self.knn_significance = knn_significance
        self.knn_shrinkage = knn_shrinkage
        self.svd_factors = svd_factors
        self.bias_regularisation = bias_regularisation
        self.bias_iterations = bias_iterations
        self.popularity_min_votes = popularity_min_votes
        self.seed = seed

        self.content: ContentModel | None
        self.knn: ItemKNN | None
        self.svd: SVDModel | None
        if components is None:
            self.content = None
            self.knn = None
            self.svd = None
        else:
            self.content, self.knn, self.svd = components
        self.popularity = popularity
        self.rating_counts: dict[int, int] = {}
        self.user_means: dict[int, float] = {}

    def fit(self, ratings: pd.DataFrame) -> None:
        if self.content is None:
            self.content = ContentModel(self.features)
            self.content.fit(ratings)
        if self.knn is None:
            self.knn = ItemKNN(
                neighbours=self.knn_neighbours,
                significance=self.knn_significance,
                shrinkage=self.knn_shrinkage,
            )
            self.knn.fit(ratings)
        if self.svd is None:
            self.svd = SVDModel(
                factors=self.svd_factors,
                bias_regularisation=self.bias_regularisation,
                bias_iterations=self.bias_iterations,
                seed=self.seed,
            )
            self.svd.fit(ratings)
        if self.popularity is None:
            self.popularity = PopularityBaseline(min_votes=self.popularity_min_votes)
            self.popularity.fit(ratings)

        counts = ratings.groupby("userId").size()
        self.rating_counts = {int(user): int(count) for user, count in counts.items()}
        self.user_means = ratings.groupby("userId")["rating"].mean().astype(float).to_dict()

    def alpha_for(self, user_id: int) -> float:
        """Return the content weight for a user, based on their rating count."""

        count = self.rating_counts.get(int(user_id), 0)
        span = self.alpha_max - self.alpha_min
        return float(self.alpha_min + span * math.exp(-self.decay * count))

    def predict(self, user_ids: np.ndarray, movie_ids: np.ndarray) -> np.ndarray:
        users = np.asarray(user_ids, dtype=int)
        items = np.asarray(movie_ids, dtype=int)
        assert self.content is not None and self.knn is not None and self.svd is not None

        content = self.content.predict(users, items)
        collaborative = self.rating_knn_share * self.knn.predict(users, items) + (
            1.0 - self.rating_knn_share
        ) * self.svd.predict(users, items)

        blended = self.rating_alpha * content + (1.0 - self.rating_alpha) * collaborative
        return np.clip(blended, MIN_RATING, MAX_RATING)

    def score_items(self, user_id: int, movie_ids: np.ndarray) -> np.ndarray:
        ids = np.asarray(movie_ids, dtype=int)
        assert (
            self.content is not None
            and self.knn is not None
            and self.svd is not None
            and self.popularity is not None
        )

        if self.rating_counts.get(int(user_id), 0) == 0:
            prior = self.popularity.score_items(user_id, ids)
            return np.clip((prior - MIN_RATING) / (MAX_RATING - MIN_RATING), 0.0, 1.0)

        content = self.content.score_items(user_id, ids)
        collaborative = self.ranking_knn_share * self.knn.score_items(user_id, ids) + (
            1.0 - self.ranking_knn_share
        ) * self.svd.score_items(user_id, ids)
        collaborative = np.clip((collaborative - MIN_RATING) / (MAX_RATING - MIN_RATING), 0.0, 1.0)

        alpha = self.alpha_for(user_id)
        return np.clip(alpha * content + (1.0 - alpha) * collaborative, 0.0, 1.0)

    def describe(self) -> dict[str, object]:
        """Return the hyper-parameters for the model manifest."""

        return {
            "alpha_max": self.alpha_max,
            "alpha_min": self.alpha_min,
            "decay": self.decay,
            "schedule": "alpha_min + (alpha_max - alpha_min) * exp(-decay * n_ratings)",
            "rating_alpha": self.rating_alpha,
            "ranking_knn_share": self.ranking_knn_share,
            "rating_knn_share": self.rating_knn_share,
            "rating_blend": (
                "rating_alpha * content + (1 - rating_alpha) * "
                "(rating_knn_share * knn + (1 - rating_knn_share) * svd)"
            ),
            "ranking_blend": "alpha * content_cosine + (1 - alpha) * scaled_cf",
            "knn_neighbours": self.knn_neighbours,
            "knn_significance": self.knn_significance,
            "knn_shrinkage": self.knn_shrinkage,
            "svd_factors": self.svd_factors,
            "seed": self.seed,
        }
