"""Cold-start experiment: reveal more history and watch quality change.

AGENTS.md section 4 asks for a cold-start curve over 1, 3, 5, 10, 20 and 50
revealed ratings per test user for M1-M5. The experiment re-fits every model on
the reduced history at each level, so it is deliberately run on a deterministic
sample of users rather than the whole test set.

The helpers are pure where possible so the reveal logic can be unit-tested
without training a model.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd

from ml.evaluation.ranking import evaluate_ranking
from ml.evaluation.rating import evaluate_rating
from ml.models.base import RatingModel

REVEAL_COUNTS: tuple[int, ...] = (1, 3, 5, 10, 20, 50)


def eligible_users(
    train: pd.DataFrame,
    *,
    min_ratings: int = 50,
    max_users: int | None = None,
    seed: int = 42,
) -> list[int]:
    """Pick users with enough training history to reveal every level.

    Args:
        train: Training ratings.
        min_ratings: Minimum ratings a user needs (defaults to the largest
            reveal count so every level is a real reveal).
        max_users: Optional deterministic cap for a tractable run.
        seed: Sampling seed when ``max_users`` is set.

    Returns:
        Sorted user ids.
    """

    if min_ratings < 1:
        raise ValueError("min_ratings must be positive")

    counts = train.groupby("userId").size()
    users = sorted(int(user) for user, count in counts.items() if count >= min_ratings)
    if not users:
        raise ValueError(f"no user has at least {min_ratings} training ratings")

    if max_users is not None and len(users) > max_users:
        rng = np.random.default_rng(seed)
        sampled = rng.choice(np.array(users), size=max_users, replace=False)
        users = sorted(int(user) for user in sampled)
    return users


def reveal_history(train: pd.DataFrame, users: Sequence[int], count: int) -> pd.DataFrame:
    """Return each user's earliest ``count`` training ratings.

    Temporal order is used so the reveal mirrors what a new user would have
    accumulated, rather than peeking at later ratings.
    """

    if count < 1:
        raise ValueError("count must be at least 1")
    selected = set(int(user) for user in users)
    subset = train[train["userId"].isin(selected)]
    if subset.empty:
        raise ValueError("none of the requested users appear in the training data")

    ordered = subset.sort_values(["userId", "timestamp"], kind="stable")
    return (
        ordered.groupby("userId", group_keys=False, sort=False).head(count).reset_index(drop=True)
    )


def cold_start_experiment(
    model_factory: Callable[[], Sequence[RatingModel]],
    *,
    train: pd.DataFrame,
    test: pd.DataFrame,
    catalogue: np.ndarray | list[int],
    users: Sequence[int],
    counts: Sequence[int] = REVEAL_COUNTS,
    k_values: tuple[int, ...] = (5, 10, 20),
    relevance_threshold: float = 4.0,
) -> dict[str, object]:
    """Fit M1-M5 at every reveal level and collect rating/ranking metrics.

    Returns:
        A JSON-serialisable mapping with ``counts``, ``users`` and a ``results``
        table keyed by model name and reveal count.
    """

    if not counts:
        raise ValueError("counts must not be empty")
    if test.empty:
        raise ValueError("test must not be empty")

    user_set = set(int(user) for user in users)
    test_subset = test[test["userId"].isin(user_set)].reset_index(drop=True)
    if test_subset.empty:
        raise ValueError("no test ratings belong to the selected users")

    ordered_counts = sorted(int(count) for count in counts)
    results: dict[str, dict[str, object]] = {}

    for count in ordered_counts:
        history = reveal_history(train, user_set, count)
        print(f"  reveal {count:>2} ratings/user -> {len(history):,} training ratings")

        for model in model_factory():
            model.fit(history)
            rating = evaluate_rating(model, test_subset)
            ranking = evaluate_ranking(
                model,
                test=test_subset,
                history=history,
                catalogue=catalogue,
                k_values=k_values,
                relevance_threshold=relevance_threshold,
            )
            results.setdefault(model.name, {})[str(count)] = {
                "rating": rating,
                "ranking": ranking,
                "history_ratings": int(len(history)),
            }

    return {
        "counts": ordered_counts,
        "users": len(user_set),
        "test_ratings": int(len(test_subset)),
        "results": results,
    }
