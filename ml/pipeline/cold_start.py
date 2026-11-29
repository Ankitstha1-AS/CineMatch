"""Run the cold-start experiment and write the results JSON and chart.

Usage:
    python -m ml.pipeline.cold_start --config ml/config.yaml

The curve re-fits M1-M5 on 1, 3, 5, 10, 20 and 50 revealed ratings per user.
A deterministic user sample keeps the run tractable on a laptop; the sample size
is recorded in the output so the report can state it.

By default the experiment evaluates the validation split, so the test split stays
reserved for the final once-only evaluation. Pass ``--split test`` for that final
run.
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from ml.data import load_movies
from ml.evaluation.cold_start import (
    REVEAL_COUNTS,
    cold_start_experiment,
    eligible_users,
)
from ml.pipeline.evaluate import (
    build_features,
    build_models,
    dataset_digests,
    load_split,
)
from ml.pipeline.run import load_config

EXPERIMENT_MODELS = ("M1", "M2", "M3", "M4", "M5")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("ml/config.yaml"))
    parser.add_argument(
        "--split",
        choices=("validation", "test"),
        default="validation",
        help="Evaluation partition. Use `test` only for the final run.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("docs/results/cold-start.json"),
        help="Results JSON path.",
    )
    parser.add_argument(
        "--plot",
        type=Path,
        default=Path("docs/results/cold-start.png"),
        help="Chart path (PNG).",
    )
    parser.add_argument(
        "--max-users",
        type=int,
        default=200,
        help="Deterministic sample of eligible users.",
    )
    parser.add_argument(
        "--min-ratings",
        type=int,
        default=max(REVEAL_COUNTS),
        help="Minimum training ratings per user.",
    )
    return parser.parse_args()


def print_table(payload: dict[str, object], k: int) -> None:
    """Print RMSE and NDCG@k per model and reveal count."""

    results = payload["results"]
    counts = payload["counts"]
    assert isinstance(results, dict) and isinstance(counts, list)

    for metric, label in (("rmse", "RMSE"), (f"ndcg@{k}", f"NDCG@{k}")):
        header = " | ".join(str(count) for count in counts)
        print(f"\n{label}")
        print(f"| Model | {header} |")
        print("|---" * (len(counts) + 1) + "|")
        for name in EXPERIMENT_MODELS:
            if name not in results:
                continue
            levels = results[name]
            assert isinstance(levels, dict)
            cells = []
            for count in counts:
                entry = levels[str(count)]
                assert isinstance(entry, dict)
                if metric == "rmse":
                    value = entry["rating"]["rmse"]  # type: ignore[index]
                else:
                    value = entry["ranking"]["metrics"][metric]  # type: ignore[index]
                cells.append(f"{value:.4f}")
            print(f"| {name} | " + " | ".join(cells) + " |")


def write_chart(payload: dict[str, object], path: Path, k: int) -> None:
    """Write a two-panel cold-start chart."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = payload["results"]
    counts = payload["counts"]
    assert isinstance(results, dict) and isinstance(counts, list)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    for name in EXPERIMENT_MODELS:
        if name not in results:
            continue
        levels = results[name]
        assert isinstance(levels, dict)
        rmse = [levels[str(count)]["rating"]["rmse"] for count in counts]  # type: ignore[index]
        ndcg = [
            levels[str(count)]["ranking"]["metrics"][f"ndcg@{k}"]  # type: ignore[index]
            for count in counts
        ]
        axes[0].plot(counts, rmse, marker="o", label=name)
        axes[1].plot(counts, ndcg, marker="o", label=name)

    axes[0].set_title("Rating error as history grows")
    axes[0].set_ylabel("RMSE (lower is better)")
    axes[1].set_title("Ranking quality as history grows")
    axes[1].set_ylabel(f"NDCG@{k} (higher is better)")
    for axis in axes:
        axis.set_xlabel("Revealed ratings per user")
        axis.set_xscale("log")
        axis.grid(alpha=0.3)
    axes[1].legend(title="Model", fontsize=8)

    fig.suptitle("CineMatch cold-start experiment")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    """Run the experiment and write the artefacts."""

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
    report_k = 10 if 10 in k_values else max(k_values)
    seed = int(config.get("seed", 42))

    train = load_split(dataset_path, "train")
    evaluation = load_split(dataset_path, args.split)
    catalogue = load_movies(dataset_path)["movieId"].unique()

    users = eligible_users(
        train,
        min_ratings=args.min_ratings,
        max_users=args.max_users,
        seed=seed,
    )
    print(
        f"Cold start on {len(users):,} users; {args.split} split has "
        f"{len(evaluation):,} ratings, catalogue {len(catalogue):,}."
    )

    features = build_features(config, dataset_path)

    def model_factory() -> list:
        models = build_models(config, dataset_path, features=features)
        return [model for model in models if model.name in EXPERIMENT_MODELS]

    payload = {
        "dataset": name,
        "split": args.split,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "protocol": {
            "revealed_ratings": list(REVEAL_COUNTS),
            "min_ratings_per_user": args.min_ratings,
            "max_users": args.max_users,
            "seed": seed,
            "relevance_threshold": threshold,
            "k_values": list(k_values),
            "history": "earliest ratings per user, re-fitted at each level",
        },
        "dataset_digests": dataset_digests(dataset_path),
        **cold_start_experiment(
            model_factory,
            train=train,
            test=evaluation,
            catalogue=catalogue,
            users=users,
            counts=REVEAL_COUNTS,
            k_values=k_values,
            relevance_threshold=threshold,
        ),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print_table(payload, report_k)
    write_chart(payload, args.plot, report_k)
    print(f"\nWrote {args.out} and {args.plot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
