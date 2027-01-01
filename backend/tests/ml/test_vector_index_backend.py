"""Contract, parity and factory tests for the vector index backends (Phase 2a).

The numpy and FAISS backends must behave identically (same contract, same
tie-breaking, same scores up to float32 precision), so most tests run
against both. FAISS-specific tests are skipped when the optional dependency
is absent — the unit suite never *requires* it.
"""

from __future__ import annotations

import numpy as np
import pytest

from app.ml.vector_index import (
    FaissVectorIndex,
    VectorIndex,
    create_vector_index,
    faiss_available,
    resolve_vector_index_backend,
)

BACKEND_CLASSES: list[type] = [VectorIndex]
if faiss_available():
    BACKEND_CLASSES.append(FaissVectorIndex)  # type: ignore[arg-type]


@pytest.mark.parametrize("cls", BACKEND_CLASSES, ids=lambda c: c.backend)
class TestBackendContract:
    """Every backend must honour the shared VectorIndexLike contract."""

    def test_empty_index_returns_no_results(self, cls: type) -> None:
        index = cls()
        assert len(index) == 0
        assert index.dimension is None
        assert index.search(np.ones(4)) == []

    def test_add_and_search_finds_exact_match(self, cls: type) -> None:
        index = cls()
        vector = np.array([1.0, 2.0, 3.0, 4.0])
        index.add(1, vector)
        results = index.search(vector, k=1)
        assert results[0][0] == 1
        assert results[0][1] == pytest.approx(1.0, abs=1e-6)

    def test_search_orders_by_descending_score(self, cls: type) -> None:
        index = cls()
        base = np.zeros(8)
        base[0] = 1.0
        index.add(1, base)
        index.add(2, np.roll(base, 1))
        index.add(3, np.roll(base, 2))
        scores = [score for _, score in index.search(base, k=3)]
        assert scores == sorted(scores, reverse=True)

    def test_ties_break_by_ascending_id(self, cls: type) -> None:
        index = cls()
        vector = np.ones(4)
        index.add(7, vector)
        index.add(3, vector)
        index.add(5, vector)
        assert [item_id for item_id, _ in index.search(vector, k=3)] == [3, 5, 7]

    def test_boundary_ties_include_lowest_ids(self, cls: type) -> None:
        """k smaller than the tie group must still return the lowest ids."""
        index = cls()
        vector = np.ones(4)
        for item_id in range(10):
            index.add(item_id, vector)
        assert [item_id for item_id, _ in index.search(vector, k=3)] == [0, 1, 2]

    def test_search_respects_k(self, cls: type) -> None:
        index = cls()
        for i in range(10):
            vector = np.zeros(10)
            vector[i] = 1.0
            index.add(i, vector)
        assert len(index.search(np.ones(10), k=3)) == 3

    def test_search_with_zero_k_returns_empty(self, cls: type) -> None:
        index = cls()
        index.add(1, np.ones(4))
        assert index.search(np.ones(4), k=0) == []

    def test_search_rejects_dimension_mismatch(self, cls: type) -> None:
        index = cls()
        index.add(1, np.ones(8))
        with pytest.raises(ValueError, match="dimension mismatch"):
            index.search(np.ones(4), k=1)

    def test_add_rejects_dimension_mismatch(self, cls: type) -> None:
        index = cls()
        index.add(1, np.ones(8))
        with pytest.raises(ValueError, match="dimension mismatch"):
            index.add(2, np.ones(4))

    def test_add_rejects_non_finite_values(self, cls: type) -> None:
        index = cls()
        with pytest.raises(ValueError, match="non-finite"):
            index.add(1, np.array([np.nan, 1.0, 2.0]))

    def test_search_rejects_non_finite_query(self, cls: type) -> None:
        index = cls()
        index.add(1, np.ones(4))
        with pytest.raises(ValueError, match="non-finite"):
            index.search(np.array([np.nan, 1.0, 1.0, 1.0]), k=1)

    def test_add_rejects_empty_vector(self, cls: type) -> None:
        index = cls()
        with pytest.raises(ValueError, match="empty"):
            index.add(1, np.array([]))

    def test_updating_existing_id_replaces_vector(self, cls: type) -> None:
        index = cls()
        index.add(1, np.array([1.0, 0.0, 0.0, 0.0]))
        index.add(1, np.array([0.0, 1.0, 0.0, 0.0]))
        assert len(index) == 1
        assert index.dimension == 4
        results = index.search(np.array([0.0, 1.0, 0.0, 0.0]), k=1)
        assert results[0][0] == 1
        assert results[0][1] == pytest.approx(1.0, abs=1e-6)

    def test_remove_shrinks_index(self, cls: type) -> None:
        index = cls()
        index.add(1, np.array([1.0, 0.0]))
        index.add(2, np.array([0.0, 1.0]))
        index.remove(1)
        assert len(index) == 1
        assert index.ids == [2]

    def test_remove_missing_id_is_noop(self, cls: type) -> None:
        index = cls()
        index.add(1, np.array([1.0, 0.0]))
        index.remove(99)
        assert len(index) == 1

    def test_clear_resets_index(self, cls: type) -> None:
        index = cls()
        index.add(1, np.array([1.0, 0.0]))
        index.clear()
        assert len(index) == 0
        assert index.dimension is None
        assert index.search(np.array([1.0, 0.0])) == []

    def test_backend_name_is_reported(self, cls: type) -> None:
        assert cls().backend == cls.backend  # type: ignore[attr-defined]


# -- numpy-specific: capacity growth beyond the initial allocation ----------
def test_numpy_index_grows_beyond_initial_capacity() -> None:
    index = VectorIndex()
    for i in range(1000):
        vector = np.zeros(8)
        vector[i % 8] = 1.0
        index.add(i, vector)
    assert len(index) == 1000
    assert index.dimension == 8
    results = index.search(np.eye(8)[3], k=4)
    assert len(results) == 4
    # Exact one-hot match must rank first despite many tied vectors.
    assert results[0][1] == pytest.approx(1.0, abs=1e-9)


def test_numpy_index_stays_consistent_after_removes() -> None:
    index = VectorIndex()
    for i in range(100):
        vector = np.zeros(10)
        vector[i % 10] = 1.0
        index.add(i, vector)
    for i in range(0, 100, 2):
        index.remove(i)
    assert len(index) == 50
    assert sorted(index.ids) == list(range(1, 100, 2))
    results = index.search(np.eye(10)[1], k=5)
    assert results[0][1] == pytest.approx(1.0, abs=1e-9)


# -- FAISS-specific: parity with the numpy backend --------------------------
@pytest.mark.skipif(not faiss_available(), reason="faiss not installed")
def test_faiss_matches_numpy_rankings_and_scores() -> None:
    rng = np.random.default_rng(20260101)
    vectors = rng.normal(size=(200, 64))

    numpy_index = VectorIndex()
    faiss_index = FaissVectorIndex()
    for item_id, vector in enumerate(vectors):
        numpy_index.add(item_id, vector)
        faiss_index.add(item_id, vector)

    for _ in range(10):
        query = rng.normal(size=64)
        expected = numpy_index.search(query, k=10)
        actual = faiss_index.search(query, k=10)
        assert [item_id for item_id, _ in actual] == [item_id for item_id, _ in expected]
        assert [score for _, score in actual] == pytest.approx(
            [score for _, score in expected], abs=1e-5
        )


@pytest.mark.skipif(not faiss_available(), reason="faiss not installed")
def test_faiss_remove_then_search_stays_aligned() -> None:
    index = FaissVectorIndex()
    for i in range(20):
        vector = np.zeros(4)
        vector[i % 4] = 1.0
        index.add(i, vector)
    index.remove(0)
    index.remove(5)
    assert len(index) == 18
    assert 0 not in index.ids and 5 not in index.ids
    results = index.search(np.eye(4)[2], k=18)
    assert len(results) == 18
    assert all(item_id not in (0, 5) for item_id, _ in results)
    perfect = [item_id for item_id, score in results if score == pytest.approx(1.0, abs=1e-6)]
    assert perfect, "matching one-hot vectors must score 1.0"
    assert all(item_id % 4 == 2 for item_id in perfect)


# -- factory / backend resolution ------------------------------------------
def test_factory_builds_numpy_backend() -> None:
    index = create_vector_index("numpy")
    assert index.backend == "numpy"


def test_factory_unknown_backend_rejected() -> None:
    with pytest.raises(ValueError, match="unknown vector index backend"):
        create_vector_index("annoy")


def test_auto_resolves_to_faiss_when_installed() -> None:
    expected = "faiss" if faiss_available() else "numpy"
    assert resolve_vector_index_backend("auto") == expected


def test_factory_faiss_without_dependency_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("app.ml.vector_index.faiss_available", lambda: False)
    with pytest.raises(RuntimeError, match="requirements-ml.txt"):
        create_vector_index("faiss")
    # ...but "auto" quietly resolves to numpy in the same situation.
    assert create_vector_index("auto").backend == "numpy"
