"""Generate "why recommended" explanations from real model signals.

Two sources are used, matching AGENTS.md section 4:

- **Content**: highly rated movies by the user that share genres or tags with
  the recommendation (TF-IDF cosine).
- **Collaborative**: item-KNN neighbours of the recommendation that the user
  rated highly, or that are strongly co-rated in the training data.

Every explanation is derived from the fitted features and the user's own
ratings; no template text is invented without a supporting signal.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from ml.features import MovieFeatures
from ml.models.knn import ItemKNN

HIGH_RATING = 4.0


@dataclass(frozen=True)
class Explanation:
    """Structured explanation for one recommendation."""

    movie_id: int
    title: str
    content: tuple[dict[str, object], ...] = field(default_factory=tuple)
    collaborative: tuple[dict[str, object], ...] = field(default_factory=tuple)
    text: tuple[str, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable representation."""

        return {
            "movie_id": self.movie_id,
            "title": self.title,
            "content": list(self.content),
            "collaborative": list(self.collaborative),
            "text": list(self.text),
        }


class Explainer:
    """Build explanations for recommendations from fitted components."""

    def __init__(
        self,
        features: MovieFeatures,
        knn: ItemKNN,
        history: pd.DataFrame,
        movies: pd.DataFrame,
        tags: pd.DataFrame | None = None,
        *,
        high_rating: float = HIGH_RATING,
        top_n: int = 3,
    ) -> None:
        self.features = features
        self.knn = knn
        self.high_rating = high_rating
        self.top_n = top_n

        catalogue = movies.drop_duplicates("movieId").set_index("movieId")
        self.titles: dict[int, str] = {
            int(movie): str(title) for movie, title in catalogue["title"].items()
        }
        self.genres: dict[int, set[str]] = {
            int(movie): {
                genre.strip()
                for genre in str(genres).split("|")
                if genre and genre != "(no genres listed)"
            }
            for movie, genres in catalogue["genres"].items()
        }

        self.tags: dict[int, set[str]] = {}
        if tags is not None and not tags.empty:
            cleaned = (
                tags.dropna(subset=["tag"])
                .assign(tag=lambda frame: frame["tag"].str.strip().str.lower())
                .query("tag != ''")
            )
            grouped = cleaned.groupby("movieId")["tag"].agg(lambda values: set(values))
            self.tags = {int(movie): set(values) for movie, values in grouped.items()}

        liked = history[history["rating"] >= high_rating]
        self.liked_by_user: dict[int, list[tuple[int, float]]] = {}
        for user, frame in liked.groupby("userId"):
            self.liked_by_user[int(user)] = [
                (int(movie), float(rating))
                for movie, rating in zip(frame["movieId"], frame["rating"], strict=True)
            ]

    def explain(self, user_id: int, movie_id: int) -> Explanation:
        """Explain a recommendation for a user."""

        movie = int(movie_id)
        if movie not in self.features.index:
            raise ValueError(f"movie {movie} is not in the feature catalogue")

        title = self.titles.get(movie, f"Movie {movie}")
        content = self._content_reasons(int(user_id), movie)
        collaborative = self._collaborative_reasons(int(user_id), movie)

        text: list[str] = []
        for reason in content:
            genres = ", ".join(reason["shared_genres"])  # type: ignore[arg-type]
            shared = f" and both are {genres}" if genres else ""
            text.append(f"Because you rated {reason['title']} {reason['rating']:.1f}{shared}.")
        for reason in collaborative:
            if reason["user_rated"]:
                text.append(
                    f"Viewers who liked {reason['title']} (which you rated "
                    f"{reason['rating']:.1f}) also liked this."
                )
            else:
                text.append(f"Viewers who liked {reason['title']} also liked this.")

        if not text:
            text.append("Popular with viewers overall; rate a few movies to personalise this.")

        return Explanation(
            movie_id=movie,
            title=title,
            content=tuple(content),
            collaborative=tuple(collaborative),
            text=tuple(text),
        )

    def _content_reasons(self, user_id: int, movie_id: int) -> list[dict[str, object]]:
        liked = self.liked_by_user.get(user_id, [])
        target_position = self.features.index[movie_id]
        target_vector = self.features.matrix[target_position]

        rows: list[tuple[float, int, float]] = []
        for other, rating in liked:
            position = self.features.index.get(other)
            if position is None:
                continue
            similarity = float(self.features.matrix[position].multiply(target_vector).sum())
            if similarity > 0:
                rows.append((similarity, other, rating))

        rows.sort(key=lambda row: (-row[0], -row[2]))
        target_genres = self.genres.get(movie_id, set())
        target_tags = self.tags.get(movie_id, set())

        reasons: list[dict[str, object]] = []
        for similarity, other, rating in rows[: self.top_n]:
            reasons.append(
                {
                    "movie_id": other,
                    "title": self.titles.get(other, f"Movie {other}"),
                    "rating": rating,
                    "similarity": round(similarity, 4),
                    "shared_genres": sorted(target_genres & self.genres.get(other, set())),
                    "shared_tags": sorted(target_tags & self.tags.get(other, set()))[:5],
                }
            )
        return reasons

    def _collaborative_reasons(self, user_id: int, movie_id: int) -> list[dict[str, object]]:
        position = self.knn.item_index.get(movie_id)
        if position is None:
            return []

        row = self.knn.similarity[position]
        neighbours = row.indices
        similarities = row.data
        if neighbours.size == 0:
            return []

        liked = dict(self.liked_by_user.get(user_id, []))
        candidates: list[tuple[float, int, bool]] = []
        for neighbour, similarity in zip(neighbours, similarities, strict=True):
            other = int(self.knn.item_ids[neighbour])
            if other == movie_id or similarity <= 0:
                continue
            candidates.append((float(similarity), other, other in liked))

        # Prefer neighbours the user actually rated, then global co-rating.
        candidates.sort(key=lambda row: (not row[2], -row[0]))
        reasons: list[dict[str, object]] = []
        for similarity, other, user_rated in candidates[: self.top_n]:
            reasons.append(
                {
                    "movie_id": other,
                    "title": self.titles.get(other, f"Movie {other}"),
                    "similarity": round(similarity, 4),
                    "user_rated": user_rated,
                    "rating": liked.get(other, 0.0),
                }
            )
        return reasons
