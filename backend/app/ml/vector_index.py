"""Vector indexes for visual search.

Two interchangeable backends implement the same contract (see
:class:`VectorIndexLike`):

* :class:`VectorIndex` — the original exact cosine index over float64 numpy
  arrays, now with amortised O(1) appends (pre-allocated capacity) and
  O(n) top-k selection via ``np.argpartition`` instead of a full Python
  sort. Documented tie-breaking (ascending id) is preserved exactly: all
  elements tied with the k-th score are included before the final sort.
* :class:`FaissVectorIndex` — the same exact search backed by FAISS
  ``IndexFlatIP`` (float32, CPU). FAISS only pulls its weight at scale;
  the benchmark in ``scripts/benchmark_visual_search.py`` reports where the
  crossover is rather than assuming it.

:func:`create_vector_index` resolves the configured backend (``numpy``,
``faiss`` or ``auto``).
"""

from __future__ import annotations

import importlib.util
from typing import TYPE_CHECKING, Literal, Protocol

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:  # pragma: no cover - typing only, keeps faiss lazy at runtime
    import faiss

#: Candidates fetched beyond ``k`` by the FAISS backend so the documented
#: ascending-id tie-break holds for any realistic tie group (tests use tiny
#: indexes where the over-fetch covers every element).
FAISS_TIE_OVERFETCH = 64


def _prepare(vector: NDArray[np.float64], expected_dim: int | None) -> NDArray[np.float64]:
    """Validate and L2-normalise an incoming vector (shared error messages)."""
    vec: NDArray[np.float64] = np.asarray(vector, dtype=np.float64).ravel()
    if vec.size == 0:
        raise ValueError("vector must not be empty")
    if not np.all(np.isfinite(vec)):
        raise ValueError("vector contains non-finite values")
    if expected_dim is not None and vec.size != expected_dim:
        raise ValueError(f"dimension mismatch: expected {expected_dim}, got {vec.size}")
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec = np.asarray(vec / norm, dtype=np.float64)
    return vec


class VectorIndexLike(Protocol):
    """Structural type shared by the numpy and FAISS backends."""

    def __len__(self) -> int: ...

    @property
    def dimension(self) -> int | None: ...

    @property
    def ids(self) -> list[int]: ...

    @property
    def backend(self) -> str: ...

    def add(self, item_id: int, vector: NDArray[np.float64]) -> None: ...

    def remove(self, item_id: int) -> None: ...

    def clear(self) -> None: ...

    def search(self, query: NDArray[np.float64], k: int = 10) -> list[tuple[int, float]]: ...


class VectorIndex:
    """Exact cosine-similarity index over L2-normalised float64 vectors.

    Stores unit vectors keyed by integer id; search returns ``(id, score)``
    pairs sorted by descending score with the id as a deterministic
    tie-breaker. The backing matrix grows by doubling, so appending ``n``
    vectors costs O(n) amortised instead of the previous O(n^2) re-stacking.
    """

    backend = "numpy"

    def __init__(self) -> None:
        self._ids: list[int] = []
        self._id_to_row: dict[int, int] = {}
        self._dim: int | None = None
        self._matrix: NDArray[np.float64] = np.zeros((0, 0), dtype=np.float64)

    def __len__(self) -> int:
        return len(self._ids)

    @property
    def dimension(self) -> int | None:
        if not self._ids:
            return None
        return self._dim

    @property
    def ids(self) -> list[int]:
        return list(self._ids)

    def _ensure_capacity(self) -> None:
        """Grow the backing matrix (doubling) when the next row would overflow."""
        assert self._dim is not None
        needed = len(self._ids) + 1
        capacity = self._matrix.shape[0]
        if needed <= capacity:
            return
        new_capacity = max(16, capacity * 2, needed)
        grown = np.zeros((new_capacity, self._dim), dtype=np.float64)
        if self._ids:
            grown[: len(self._ids)] = self._matrix[: len(self._ids)]
        self._matrix = grown

    def add(self, item_id: int, vector: NDArray[np.float64]) -> None:
        """Add or replace ``item_id`` with ``vector`` (re-normalised)."""
        if self._dim is None:
            vec = _prepare(vector, expected_dim=None)
            self._dim = int(vec.size)
            self._matrix = np.zeros((16, self._dim), dtype=np.float64)
            self._matrix[0] = vec
            self._ids = [item_id]
            self._id_to_row = {item_id: 0}
            return

        vec = _prepare(vector, expected_dim=self._dim)
        if item_id in self._id_to_row:
            self._matrix[self._id_to_row[item_id]] = vec
            return
        self._ensure_capacity()
        row = len(self._ids)
        self._matrix[row] = vec
        self._id_to_row[item_id] = row
        self._ids.append(item_id)

    def remove(self, item_id: int) -> None:
        """Remove ``item_id`` if present (no-op otherwise)."""
        if item_id not in self._id_to_row:
            return
        row = self._id_to_row.pop(item_id)
        self._ids.pop(row)
        self._matrix = np.delete(self._matrix, row, axis=0)
        self._id_to_row = {item_id: idx for idx, item_id in enumerate(self._ids)}

    def clear(self) -> None:
        self._ids = []
        self._id_to_row = {}
        self._dim = None
        self._matrix = np.zeros((0, 0), dtype=np.float64)

    def search(self, query: NDArray[np.float64], k: int = 10) -> list[tuple[int, float]]:
        """Return the top-``k`` ``(id, score)`` pairs for ``query``.

        An empty index returns an empty list. Scores are clipped to
        ``[-1, 1]``. Ties are broken by ascending id for reproducibility —
        including ties at the k-th boundary, which are explicitly pulled in
        before the final sort.
        """
        if len(self._ids) == 0 or k <= 0:
            return []
        assert self._dim is not None
        vec = _prepare(query, expected_dim=self._dim)

        n = len(self._ids)
        scores = np.clip(self._matrix[:n] @ vec, -1.0, 1.0)

        if k >= n:
            candidates: list[int] = list(range(n))
        else:
            # O(n) selection of the k largest, then include every element
            # tied with the k-th so the id tie-break stays exact.
            part = np.argpartition(scores, n - k)[n - k :]
            threshold = float(scores[part].min())
            candidates = [int(row) for row in np.flatnonzero(scores >= threshold)]

        candidates.sort(key=lambda row: (-float(scores[row]), self._ids[row]))
        top = candidates[:k]
        return [(self._ids[row], float(scores[row])) for row in top]


class FaissVectorIndex:
    """Exact cosine index backed by FAISS ``IndexFlatIP`` (float32, CPU).

    Same contract as :class:`VectorIndex`; vectors are stored as float32 so
    scores can differ from the float64 backend by ~1e-7. To keep the
    ascending-id tie-break deterministic, search over-fetches
    :data:`FAISS_TIE_OVERFETCH` candidates beyond ``k`` before sorting.
    """

    backend = "faiss"

    def __init__(self) -> None:
        import faiss

        self._faiss = faiss
        self._ids: list[int] = []
        self._id_to_row: dict[int, int] = {}
        self._dim: int | None = None
        self._index: faiss.Index | None = None

    def __len__(self) -> int:
        return len(self._ids)

    @property
    def dimension(self) -> int | None:
        if not self._ids:
            return None
        return self._dim

    @property
    def ids(self) -> list[int]:
        return list(self._ids)

    def add(self, item_id: int, vector: NDArray[np.float64]) -> None:
        """Add or replace ``item_id`` with ``vector`` (re-normalised)."""
        if self._dim is None:
            vec = _prepare(vector, expected_dim=None)
            self._dim = int(vec.size)
            self._index = self._faiss.IndexFlatIP(self._dim)
        else:
            vec = _prepare(vector, expected_dim=self._dim)

        assert self._index is not None
        if item_id in self._id_to_row:
            row = self._id_to_row.pop(item_id)
            self._index.remove_ids(self._faiss.IDSelectorBatch(np.asarray([row], dtype=np.int64)))
            self._ids.pop(row)
            self._id_to_row = {item_id: idx for idx, item_id in enumerate(self._ids)}

        row = len(self._ids)
        self._index.add(vec.reshape(1, -1).astype(np.float32))
        self._ids.append(item_id)
        self._id_to_row[item_id] = row

    def remove(self, item_id: int) -> None:
        """Remove ``item_id`` if present (no-op otherwise)."""
        if item_id not in self._id_to_row:
            return
        assert self._index is not None
        row = self._id_to_row.pop(item_id)
        self._index.remove_ids(self._faiss.IDSelectorBatch(np.asarray([row], dtype=np.int64)))
        self._ids.pop(row)
        self._id_to_row = {item_id: idx for idx, item_id in enumerate(self._ids)}

    def clear(self) -> None:
        self._ids = []
        self._id_to_row = {}
        self._dim = None
        self._index = None

    def search(self, query: NDArray[np.float64], k: int = 10) -> list[tuple[int, float]]:
        """Return the top-``k`` ``(id, score)`` pairs for ``query``.

        Scores are clipped to ``[-1, 1]`` and results sorted by descending
        score with ascending id as the tie-breaker (see over-fetch note).
        """
        if len(self._ids) == 0 or k <= 0 or self._index is None:
            return []
        assert self._dim is not None
        vec = _prepare(query, expected_dim=self._dim)

        n = len(self._ids)
        fetch = n if k >= n else min(n, k + FAISS_TIE_OVERFETCH)
        scores, rows = self._index.search(vec.reshape(1, -1).astype(np.float32), fetch)
        pairs = [
            (self._ids[int(row)], float(min(max(score, -1.0), 1.0)))
            for row, score in zip(rows[0], scores[0], strict=False)
            if int(row) >= 0
        ]
        pairs.sort(key=lambda pair: (-pair[1], pair[0]))
        return pairs[:k]


def faiss_available() -> bool:
    """True when the optional FAISS dependency is importable."""
    return importlib.util.find_spec("faiss") is not None


def resolve_vector_index_backend(backend: str) -> Literal["numpy", "faiss"]:
    """Map the configured backend name (including ``auto``) to a concrete one."""
    if backend == "auto":
        return "faiss" if faiss_available() else "numpy"
    if backend in ("numpy", "faiss"):
        return backend  # type: ignore[return-value]
    raise ValueError(f"unknown vector index backend: {backend!r}")


def create_vector_index(backend: str = "numpy") -> VectorIndexLike:
    """Construct the index for ``backend`` (``numpy`` | ``faiss`` | ``auto``)."""
    resolved = resolve_vector_index_backend(backend)
    if resolved == "faiss":
        if not faiss_available():
            raise RuntimeError(
                "vector index backend 'faiss' requires the optional ML "
                "dependencies; install them with: pip install -r requirements-ml.txt"
            )
        return FaissVectorIndex()
    return VectorIndex()


__all__ = [
    "FAISS_TIE_OVERFETCH",
    "FaissVectorIndex",
    "VectorIndex",
    "VectorIndexLike",
    "create_vector_index",
    "faiss_available",
    "resolve_vector_index_backend",
]
