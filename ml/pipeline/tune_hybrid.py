"""Tune the adaptive hybrid on the validation split.

Three staged searches, all on validation data only:

1. **Rating blend** — ``rating_alpha`` and ``rating_knn_share``, scored by RMSE.
2. **Fixed-alpha ranking sweep** — ``ranking_knn_share`` and a constant alpha
   from 0 to 0.5, scored by NDCG@10.
3. **Adaptive schedule grid** — ``alpha_max``, ``alpha_min`` and ``decay``
   around the best fixed alpha.

The script also evaluates M3 and M4 alone on the same sampled users so RQ1 can
compare the hybrid against its components. Results go to
``docs/results/hybrid-tuning.json``.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from pathlib import Path

from ml.data import load_movies
from ml.evaluation.ranking import evaluate_ranking
from ml.evaluation.rating import evaluate_rating
from ml.models import (
    ContentModel,
    HybridModel,
    ItemKNN,
    PopularityBaseline,
    SVDModel,
)
from ml.pipeline.evaluate import build_features, load_split
from ml.pipeline.run import load_config

RATING_KNN_SHARES = (0.0, 0.25, 0.5)
RATING_ALPHAS = tuple(round(step / 20, 2) for step in range(9))  # 0.00 .. 0.40
RANKING_KNN_SHARES = (0.5, 0.75, 1.0)
FIXED_ALPHAS = tuple(round(step / 20, 2) for step in range(11))  # 0.00 .. 0.50
DECAY_GRID = (0.01, 0.02, 0.05)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("ml/config.yaml"))
    parser.add_argument("--grid-users", type=int, default=500)
    parser.add_argument("--out", type=Path, default=Path("docs/results/hybrid-tuning.json"))
    return parser.parse_args()


def compact(payload: dict[str, object]) -> dict[str, object]:
    """Keep the metrics needed to compare configurations."""

    rating = payload["rating"]
    ranking = payload["ranking"]
    assert isinstance(rating, dict) and isinstance(ranking, dict)
    metrics = ranking["metrics"]
    coverage = ranking["coverage"]
    assert isinstance(metrics, dict) and isinstance(coverage, dict)
    return {
        "rmse": rating["rmse"],
        "mae": rating["mae"],
        "precision@10": metrics["precision@10"],
        "recall@10": metrics["recall@10"],
        "ndcg@10": metrics["ndcg@10"],
        "coverage@10": coverage["coverage@10"],
        "users": ranking["users"],
    }


def main() -> int:
    """Run the staged searches and write the tuning manifest."""

    args = parse_args()
    config = load_config(args.config)

    dataset = config.get("dataset", {})
    models_config = config.get("models", {})
    evaluation_config = config.get("evaluation", {})
    baselines_config = config.get("baselines", {})
    assert isinstance(dataset, dict) and isinstance(models_config, dict)
    assert isinstance(evaluation_config, dict) and isinstance(baselines_config, dict)

    name = str(dataset.get("name", "dataset"))
    dataset_path = Path(dataset.get("path", "data/raw/ml-latest-small"))
    k_values = tuple(int(value) for value in evaluation_config.get("k_values", [5, 10, 20]))
    threshold = float(evaluation_config.get("relevance_threshold", 4.0))
    seed = int(config.get("seed", 42))

    content_cfg = models_config.get("content", {})
    knn_cfg = models_config.get("item_knn", {})
    svd_cfg = models_config.get("svd", {})
    popularity_cfg = baselines_config.get("popularity", {})
    bias_cfg = baselines_config.get("bias", {})
    assert isinstance(content_cfg, dict) and isinstance(knn_cfg, dict)
    assert isinstance(svd_cfg, dict) and isinstance(popularity_cfg, dict)
    assert isinstance(bias_cfg, dict)

    train = load_split(dataset_path, "train")
    validation = load_split(dataset_path, "validation")
    catalogue = load_movies(dataset_path)["movieId"].unique()
    features = build_features(config, dataset_path)

    knn_params = {
        "neighbours": int(knn_cfg.get("neighbours", 50)),
        "significance": float(knn_cfg.get("significance", 10.0)),
        "shrinkage": float(knn_cfg.get("shrinkage", 5.0)),
    }
    svd_params = {
        "factors": int(svd_cfg.get("factors", 32)),
        "bias_regularisation": float(bias_cfg.get("regularisation", 10.0)),
        "bias_iterations": int(bias_cfg.get("iterations", 10)),
        "seed": seed,
    }

    print("Fitting shared components once ...")
    content = ContentModel(features, neighbour_k=int(content_cfg.get("neighbour_k", 20)))
    content.fit(train)
    knn = ItemKNN(**knn_params)
    knn.fit(train)
    svd = SVDModel(**svd_params)
    svd.fit(train)
    popularity = PopularityBaseline(min_votes=float(popularity_cfg.get("min_votes", 10.0)))
    popularity.fit(train)

    def build(
        alpha_max: float,
        alpha_min: float,
        decay: float,
        rating_alpha: float,
        ranking_knn_share: float,
        rating_knn_share: float,
    ) -> HybridModel:
        model = HybridModel(
            features,
            alpha_max=alpha_max,
            alpha_min=alpha_min,
            decay=decay,
            rating_alpha=rating_alpha,
            ranking_knn_share=ranking_knn_share,
            rating_knn_share=rating_knn_share,
            knn_neighbours=knn_params["neighbours"],
            knn_significance=knn_params["significance"],
            knn_shrinkage=knn_params["shrinkage"],
            svd_factors=svd_params["factors"],
            bias_regularisation=svd_params["bias_regularisation"],
            bias_iterations=svd_params["bias_iterations"],
            popularity_min_votes=float(popularity_cfg.get("min_votes", 10.0)),
            seed=seed,
            components=(content, knn, svd),
            popularity=popularity,
        )
        model.fit(train)
        return model

    def ranking(model: HybridModel) -> dict[str, object]:
        return compact(
            {
                "rating": evaluate_rating(model, validation),
                "ranking": evaluate_ranking(
                    model,
                    test=validation,
                    history=train,
                    catalogue=catalogue,
                    k_values=k_values,
                    relevance_threshold=threshold,
                    max_users=args.grid_users,
                    seed=seed,
                ),
            }
        )

    baseline_rows = {}
    for name_key, component in (("M2", content), ("M3", knn), ("M4", svd)):
        started = time.perf_counter()
        baseline_rows[name_key] = ranking(component)
        print(
            f"{name_key} alone: RMSE={baseline_rows[name_key]['rmse']:.4f} "
            f"NDCG@10={baseline_rows[name_key]['ndcg@10']:.4f} "
            f"({time.perf_counter() - started:.0f}s)"
        )

    # 1. Rating blend search.
    rating_grid: list[dict[str, object]] = []
    for share in RATING_KNN_SHARES:
        for alpha in RATING_ALPHAS:
            model = build(0.0, 0.0, 0.0, alpha, 0.75, share)
            rating = evaluate_rating(model, validation)
            rating_grid.append(
                {
                    "rating_knn_share": share,
                    "rating_alpha": alpha,
                    "rmse": rating["rmse"],
                    "mae": rating["mae"],
                }
            )
    best_rating = min(rating_grid, key=lambda row: row["rmse"])
    print(f"Best rating blend: {best_rating}")

    # 2. Fixed-alpha ranking sweep.
    ranking_grid: list[dict[str, object]] = []
    for share in RANKING_KNN_SHARES:
        for alpha in FIXED_ALPHAS:
            model = build(float(alpha), float(alpha), 0.0, best_rating["rating_alpha"], share, 0.0)
            row = {"ranking_knn_share": share, "alpha": alpha, **ranking(model)}
            ranking_grid.append(row)
            print(
                f"fixed alpha={alpha:.2f} share={share:.2f} "
                f"NDCG@10={row['ndcg@10']:.4f} RMSE={row['rmse']:.4f}"
            )
    best_fixed = max(ranking_grid, key=lambda row: (row["ndcg@10"], row["precision@10"]))
    print(f"Best fixed alpha: {best_fixed}")

    # 3. Adaptive schedule around the best fixed alpha.
    base_alpha = float(best_fixed["alpha"])
    alpha_max_grid = sorted(
        {
            round(min(1.0, base_alpha + 0.1), 2),
            round(min(1.0, base_alpha + 0.2), 2),
            round(min(1.0, base_alpha + 0.3), 2),
        }
    )
    alpha_min_grid = sorted({0.0, round(base_alpha / 2, 2), base_alpha})
    schedule_grid: list[dict[str, object]] = []
    for alpha_max in alpha_max_grid:
        for alpha_min in alpha_min_grid:
            for decay in DECAY_GRID:
                model = build(
                    alpha_max,
                    alpha_min,
                    decay,
                    float(best_rating["rating_alpha"]),
                    float(best_fixed["ranking_knn_share"]),
                    0.0,
                )
                row = {
                    "alpha_max": alpha_max,
                    "alpha_min": alpha_min,
                    "decay": decay,
                    **ranking(model),
                }
                schedule_grid.append(row)
                print(
                    f"schedule=({alpha_max:.2f},{alpha_min:.2f},{decay:.2f}) "
                    f"NDCG@10={row['ndcg@10']:.4f}"
                )
    best_schedule = max(schedule_grid, key=lambda row: (row["ndcg@10"], row["precision@10"]))
    print(f"Best schedule: {best_schedule}")

    payload = {
        "dataset": name,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "split": "validation",
        "grid_users": args.grid_users,
        "seed": seed,
        "selection": "best RMSE for rating, best NDCG@10 for ranking",
        "components": baseline_rows,
        "best_rating": best_rating,
        "best_fixed_alpha": best_fixed,
        "best_schedule": best_schedule,
        "rating_grid": rating_grid,
        "ranking_grid": ranking_grid,
        "schedule_grid": schedule_grid,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
