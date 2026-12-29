"""Recommendation engine.

Strategy
--------
1. **Collaborative** (warm start): item-item cosine similarity over the
   user-item interaction matrix. A user's score for an unseen item is the
   similarity-weighted sum of the ratings they gave to similar items.
2. **Cold start** (unknown user or empty history): items ranked by total
   interaction weight, tie-broken by id, so results stay deterministic.

Both strategies exclude items the user already interacted with and never
return duplicates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

STRATEGY_COLLABORATIVE = "collaborative"
STRATEGY_COLD_START = "cold_start"


@dataclass(frozen=True)
class Recommendation:
    product_id: int
    score: float
    strategy: str


def _cosine_matrix(vectors: NDArray[np.float64]) -> NDArray[np.float64]:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    normalised = vectors / norms
    return np.clip(normalised @ normalised.T, -1.0, 1.0)


class Recommender:
    """Item-item collaborative recommender with popularity fallback."""

    def __init__(
        self,
        product_ids: list[int],
        interactions: list[tuple[int, int, float]],
    ) -> None:
        """Build the model.

        Parameters
        ----------
        product_ids:
            Ids of products eligible for recommendation (sorted ascending).
        interactions:
            ``(user_id, product_id, weight)`` triples. Weights <= 0 are
            ignored; unknown products/users are ignored.
        """
        self._product_ids = sorted(set(product_ids))
        self._index = {pid: i for i, pid in enumerate(self._product_ids)}
        self._n_products = len(self._product_ids)

        user_index: dict[int, int] = {}
        triples: list[tuple[int, int, float]] = []
        for user_id, product_id, weight in interactions:
            if weight <= 0 or product_id not in self._index:
                continue
            if user_id not in user_index:
                user_index[user_id] = len(user_index)
            triples.append((user_index[user_id], self._index[product_id], float(weight)))

        self._user_index = user_index
        self._n_users = len(user_index)

        matrix = np.zeros((self._n_users, self._n_products), dtype=np.float64)
        for u, p, w in triples:
            matrix[u, p] += w
        self._matrix = matrix

        self._item_similarity = (
            _cosine_matrix(matrix.T) if self._n_products > 0 else np.zeros((0, 0))
        )
        popularity = matrix.sum(axis=0)
        # Deterministic popularity ordering: weight desc, id asc.
        self._popularity_order = sorted(
            range(self._n_products),
            key=lambda i: (-float(popularity[i]), self._product_ids[i]),
        )

    @property
    def product_ids(self) -> list[int]:
        return list(self._product_ids)

    @property
    def n_users(self) -> int:
        return self._n_users

    def has_history(self, user_id: int) -> bool:
        row = self._user_index.get(user_id)
        return row is not None and bool(np.any(self._matrix[row] > 0))

    def recommend(
        self,
        user_id: int | None,
        limit: int = 10,
        exclude: set[int] | None = None,
    ) -> list[Recommendation]:
        """Return up to ``limit`` recommendations for ``user_id``."""
        excluded = set(exclude or ())
        if limit <= 0 or self._n_products == 0:
            return []

        row = self._user_index.get(user_id) if user_id is not None else None
        profile = self._matrix[row] if row is not None else None
        seen = (
            {i for i in range(self._n_products) if profile is not None and profile[i] > 0}
            if row is not None
            else set()
        )

        if row is None or profile is None or not seen:
            results = [
                Recommendation(self._product_ids[i], 1.0, STRATEGY_COLD_START)
                for i in self._popularity_order
                if self._product_ids[i] not in excluded
            ]
            return results[:limit]

        # Weighted average of item-item cosine similarities: dividing by the
        # total interaction weight keeps scores inside the documented [-1, 1]
        # range regardless of how large the interaction weights are.
        total_weight = float(profile.sum())
        raw = (
            (profile @ self._item_similarity) / total_weight
            if total_weight > 0
            else np.zeros(self._n_products, dtype=np.float64)
        )
        scores = np.clip(raw, -1.0, 1.0)

        candidates = [
            i
            for i in range(self._n_products)
            if i not in seen and self._product_ids[i] not in excluded
        ]
        candidates.sort(key=lambda i: (-float(scores[i]), self._product_ids[i]))
        return [
            Recommendation(self._product_ids[i], float(scores[i]), STRATEGY_COLLABORATIVE)
            for i in candidates[:limit]
        ]
