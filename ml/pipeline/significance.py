"""Paired significance tests for M5 against every baseline.

AGENTS.md section 4 asks for paired Wilcoxon signed-rank tests and bootstrap
confidence intervals over users. This script fits each model once on the
training split, scores the validation split per user, and writes the pairwise
comparisons to ``docs/results/significance.json``.

The test split is not touched here; significance is part of validation evidence.

Usage:
    python -m ml.pipeline.significance --config ml/config.yaml
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from ml.data import load_movies
from ml.evaluation.ranking import evaluate_ranking
from ml.evaluation.rating import per_user_errors
from ml.evaluation.significance import compare_per_user
from ml.pipeline.evaluate import (
    build_features,
    build_models,
    dataset_digests,
    load_split,
)
from ml.pipeline.run import load_config

BASELINE_MODELS = ("M0", "M1", "M2", "M3", "M4")
PROPOSED_MODEL = "M5"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("ml/config.yaml"))
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("docs/results/significance.json"),
        help="Comparison JSON path.",
    )
    parser.add_argument(
        "--max-users",
        type=int,
        default=500,
        help="Deterministic ranking sample (rating tests use every user).",
    )
    return parser.parse_args()


def main() -> int:
    """Fit models, collect per-user metrics and write comparisons."""

    args = parse_args()
    config = load_config(args.config)

    dataset = config.get("dataset", {})
    assert isinstance(dataset, dict)
    name = str(dataset.get("name", "dataset"))
    dataset_path = Path(dataset.get("path", "data/raw/ml-latest-small"))

    evaluation = config.get("evaluation", {})
    assert isinstance(evaluation, dict)
    k_values = tuple(int(value) for value in evaluation.get("k_values", [5, 10, 20]))
    threshold = float(evaluation.get("relevance_threshold", 4.0))
    seed = int(config.get("seed", 42))

    train = load_split(dataset_path, "train")
    validation = load_split(dataset_path, "validation")
    catalogue = load_movies(dataset_path)["movieId"].unique()

    features = build_features(config, dataset_path)
    rating_frames: dict[str, pd.DataFrame] = {}
    ranking_frames: dict[str, pd.DataFrame] = {}

    for model in build_models(config, dataset_path, features=features):
        print(f"Fitting {model.name} ...")
        model.fit(train)
        rating_frames[model.name] = per_user_errors(model, validation)

        ranking = evaluate_ranking(
            model,
            test=validation,
            history=train,
            catalogue=catalogue,
            k_values=k_values,
            relevance_threshold=threshold,
            max_users=args.max_users,
            seed=seed,
            return_per_user=True,
        )
        per_user = ranking.get("per_user")
        assert isinstance(per_user, list)
        ranking_frames[model.name] = pd.DataFrame(per_user)

    metrics = ["rmse", "mae", *(f"ndcg@{k}" for k in k_values)]
    comparisons: list[dict[str, object]] = []
    for baseline in BASELINE_MODELS:
        if baseline not in rating_frames or PROPOSED_MODEL not in rating_frames:
            continue
        for metric in metrics:
            source = rating_frames if metric in ("rmse", "mae") else ranking_frames
            first = source[PROPOSED_MODEL]
            second = source[baseline]
            if metric not in first.columns or metric not in second.columns:
                continue
            result = compare_per_user(first, second, metric=metric, seed=seed)
            result.update(
                {
                    "first": PROPOSED_MODEL,
                    "second": baseline,
                    "metric": metric,
                    "significant": bool(result["p_value"] < 0.05),
                }
            )
            comparisons.append(result)

    payload = {
        "dataset": name,
        "split": "validation",
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "protocol": {
            "test": "paired Wilcoxon signed-rank, two-sided",
            "interval": "95% percentile bootstrap of the mean paired difference",
            "bootstrap_resamples": 2000,
            "max_ranking_users": args.max_users,
            "seed": seed,
            "proposed": PROPOSED_MODEL,
        },
        "dataset_digests": dataset_digests(dataset_path),
        "comparisons": comparisons,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n| Comparison | Metric | Users | Mean diff | 95% CI | p-value | Significant |")
    print("|---|---|---|---|---|---|---|")
    for row in comparisons:
        print(
            f"| {row['first']} vs {row['second']} | {row['metric']} | {row['users']} | "
            f"{row['mean_difference']:+.4f} | "
            f"[{row['ci_lower']:+.4f}, {row['ci_upper']:+.4f}] | "
            f"{row['p_value']:.2e} | {'yes' if row['significant'] else 'no'} |"
        )

    print(f"\nWrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
