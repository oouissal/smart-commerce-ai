"""In-memory cosine-similarity vector index.

Used by the visual search feature. The index stores unit vectors keyed by an
integer id; search returns ``(id, score)`` pairs sorted by descending score
with the id as a deterministic tie-breaker.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


class VectorIndex:
    """Cosine similarity index over L2-normalised vectors."""

    def __init__(self) -> None:
        self._ids: list[int] = []
        self._id_to_row: dict[int, int] = {}
        self._matrix: NDArray[np.float64] = np.zeros((0, 0), dtype=np.float64)

    def __len__(self) -> int:
        return len(self._ids)

    @property
    def dimension(self) -> int | None:
        if self._matrix.size == 0:
            return None
        return int(self._matrix.shape[1])

    @property
    def ids(self) -> list[int]:
        return list(self._ids)

    def add(self, item_id: int, vector: NDArray[np.float64]) -> None:
        """Add or replace ``item_id`` with ``vector`` (re-normalised)."""
        vec: NDArray[np.float64] = np.asarray(vector, dtype=np.float64).ravel()
        if vec.size == 0:
            raise ValueError("vector must not be empty")
        if not np.all(np.isfinite(vec)):
            raise ValueError("vector contains non-finite values")

        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec = np.asarray(vec / norm, dtype=np.float64)

        if self._matrix.size == 0:
            self._matrix = vec.reshape(1, -1)
            self._ids = [item_id]
            self._id_to_row = {item_id: 0}
            return

        if vec.size != self._matrix.shape[1]:
            raise ValueError(
                f"dimension mismatch: expected {self._matrix.shape[1]}, got {vec.size}"
            )

        if item_id in self._id_to_row:
            self._matrix[self._id_to_row[item_id]] = vec
        else:
            self._matrix = np.asarray(
                np.vstack([self._matrix, vec.reshape(1, -1)]), dtype=np.float64
            )
            self._id_to_row[item_id] = len(self._ids)
            self._ids.append(item_id)

    def remove(self, item_id: int) -> None:
        """Remove ``item_id`` if present (no-op otherwise)."""
        if item_id not in self._id_to_row:
            return
        row = self._id_to_row.pop(item_id)
        self._ids.pop(row)
        self._matrix = np.asarray(np.delete(self._matrix, row, axis=0), dtype=np.float64)
        self._id_to_row = {item_id: idx for idx, item_id in enumerate(self._ids)}

    def clear(self) -> None:
        self._ids = []
        self._id_to_row = {}
        self._matrix = np.zeros((0, 0), dtype=np.float64)

    def search(self, query: NDArray[np.float64], k: int = 10) -> list[tuple[int, float]]:
        """Return the top-``k`` ``(id, score)`` pairs for ``query``.

        An empty index returns an empty list. Scores are clipped to
        ``[-1, 1]``. Ties are broken by ascending id for reproducibility.
        """
        if len(self._ids) == 0 or k <= 0:
            return []
        vec: NDArray[np.float64] = np.asarray(query, dtype=np.float64).ravel()
        if vec.size != self._matrix.shape[1]:
            raise ValueError(
                f"dimension mismatch: expected {self._matrix.shape[1]}, got {vec.size}"
            )
        if not np.all(np.isfinite(vec)):
            raise ValueError("query contains non-finite values")

        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec = np.asarray(vec / norm, dtype=np.float64)
        scores = np.clip(self._matrix @ vec, -1.0, 1.0)

        order = sorted(
            range(len(self._ids)),
            key=lambda row: (-float(scores[row]), self._ids[row]),
        )
        top = order[:k]
        return [(self._ids[row], float(scores[row])) for row in top]
