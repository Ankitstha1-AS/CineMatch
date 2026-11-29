"""Sweep a fixed hybrid weight from 0 to 1 and compare it with the schedule.

AGENTS.md section 4 asks for an alpha sweep in 0.1 steps from 0 to 1, compared
with the adaptive schedule. The sweep holds the tuned collaborative blend and
rating blend fixed and varies only the content weight used for ranking, so the
curve isolates the effect of alpha.

Usage:
    python -m ml.pipeline.alpha_sweep --config ml/config.yaml
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from ml.data import load_movies
from ml.evaluation.ranking import evaluate_ranking
from ml.evaluation.rating import evaluate_rating
from ml.models import ContentModel, HybridModel, ItemKNN, PopularityBaseline, SVDModel
from ml.pipeline.evaluate import (
    build_features,
    dataset_digests,
    load_split,
)
from ml.pipeline.run import load_config

ALPHAS = tuple(round(step / 10, 1) for step in range(11))  # 0.0 .. 1.0


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("ml/config.yaml"))
    parser.add_argument("--out", type=Path, default=Path("docs/results/alpha-sweep.json"))
    parser.add_argument("--grid-users", type=int, default=500)
    return parser.parse_args()


def main() -> int:
    """Run the sweep and write the JSON manifest."""

    args = parse_args()
    config = load_config(args.config)

    dataset = config.get("dataset", {})
    assert isinstance(dataset, dict)
    name = str(dataset.get("name", "dataset"))
    dataset_path = Path(dataset.get("path", "data/raw/ml-latest-small"))

    models_config = config.get("models", {})
    baselines = config.get("baselines", {})
    evaluation = config.get("evaluation", {})
    hybrid = config.get("hybrid", {})
    assert isinstance(models_config, dict) and isinstance(baselines, dict)
    assert isinstance(evaluation, dict) and isinstance(hybrid, dict)

    k_values = tuple(int(value) for value in evaluation.get("k_values", [5, 10, 20]))
    threshold = float(evaluation.get("relevance_threshold", 4.0))
    seed = int(config.get("seed", 42))

    train = load_split(dataset_path, "train")
    validation = load_split(dataset_path, "validation")
    catalogue = load_movies(dataset_path)["movieId"].unique()
    features = build_features(config, dataset_path)

    knn = models_config.get("item_knn", {})
    svd = models_config.get("svd", {})
    content = models_config.get("content", {})
    bias = baselines.get("bias", {})
    popularity = baselines.get("popularity", {})
    assert isinstance(knn, dict) and isinstance(svd, dict) and isinstance(content, dict)
    assert isinstance(bias, dict) and isinstance(popularity, dict)

    print("Fitting shared components once ...")
    content_model = ContentModel(features, neighbour_k=int(content.get("neighbour_k", 20)))
    content_model.fit(train)
    knn_model = ItemKNN(
        neighbours=int(knn.get("neighbours", 50)),
        significance=float(knn.get("significance", 10.0)),
        shrinkage=float(knn.get("shrinkage", 5.0)),
    )
    knn_model.fit(train)
    svd_model = SVDModel(
        factors=int(svd.get("factors", 32)),
        bias_regularisation=float(bias.get("regularisation", 10.0)),
        bias_iterations=int(bias.get("iterations", 10)),
        seed=seed,
    )
    svd_model.fit(train)
    popularity_model = PopularityBaseline(min_votes=float(popularity.get("min_votes", 10.0)))
    popularity_model.fit(train)

    def make(alpha_max: float, alpha_min: float, decay: float) -> HybridModel:
        return HybridModel(
            features,
            alpha_max=alpha_max,
            alpha_min=alpha_min,
            decay=decay,
            rating_alpha=float(hybrid.get("rating_alpha", 0.2)),
            ranking_knn_share=float(hybrid.get("ranking_knn_share", 1.0)),
            rating_knn_share=float(hybrid.get("rating_knn_share", 0.0)),
            knn_neighbours=int(knn.get("neighbours", 50)),
            knn_significance=float(knn.get("significance", 10.0)),
            knn_shrinkage=float(knn.get("shrinkage", 5.0)),
            svd_factors=int(svd.get("factors", 32)),
            bias_regularisation=float(bias.get("regularisation", 10.0)),
            bias_iterations=int(bias.get("iterations", 10)),
            popularity_min_votes=float(popularity.get("min_votes", 10.0)),
            seed=seed,
            components=(content_model, knn_model, svd_model),
            popularity=popularity_model,
        )

    def score(model: HybridModel, rating: dict[str, float]) -> dict[str, object]:
        ranking = evaluate_ranking(
            model,
            test=validation,
            history=train,
            catalogue=catalogue,
            k_values=k_values,
            relevance_threshold=threshold,
            max_users=args.grid_users,
            seed=seed,
        )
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

    # Rating prediction does not depend on the ranking alpha, so score it once.
    first = make(0.0, 0.0, 0.0)
    first.fit(train)
    shared_rating = evaluate_rating(first, validation)

    sweep: list[dict[str, object]] = []
    for alpha in ALPHAS:
        model = make(alpha, alpha, 0.0)
        model.fit(train)
        row = {"alpha": alpha, **score(model, shared_rating)}
        sweep.append(row)
        print(
            f"alpha={alpha:.1f} NDCG@10={row['ndcg@10']:.4f} "
            f"coverage@10={row['coverage@10']:.4f}"
        )

    adaptive = make(
        float(hybrid.get("alpha_max", 0.1)),
        float(hybrid.get("alpha_min", 0.0)),
        float(hybrid.get("decay", 0.05)),
    )
    adaptive.fit(train)
    adaptive_row = {
        "alpha_max": adaptive.alpha_max,
        "alpha_min": adaptive.alpha_min,
        "decay": adaptive.decay,
        **score(adaptive, shared_rating),
    }
    print(f"adaptive schedule: NDCG@10={adaptive_row['ndcg@10']:.4f}")

    best_fixed = max(sweep, key=lambda row: (row["ndcg@10"], row["precision@10"]))
    payload = {
        "dataset": name,
        "split": "validation",
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "grid_users": args.grid_users,
        "seed": seed,
        "protocol": {
            "fixed_alpha_step": 0.1,
            "fixed_alpha_range": [0.0, 1.0],
            "ranking_knn_share": float(hybrid.get("ranking_knn_share", 1.0)),
            "rating_alpha": float(hybrid.get("rating_alpha", 0.2)),
        },
        "dataset_digests": dataset_digests(dataset_path),
        "fixed_sweep": sweep,
        "best_fixed": best_fixed,
        "adaptive": adaptive_row,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n| Alpha | RMSE | P@10 | R@10 | NDCG@10 | Coverage@10 |")
    print("|---|---|---|---|---|---|")
    for row in sweep:
        print(
            f"| {row['alpha']:.1f} | {row['rmse']:.4f} | {row['precision@10']:.4f} | "
            f"{row['recall@10']:.4f} | {row['ndcg@10']:.4f} | {row['coverage@10']:.4f} |"
        )
    print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
