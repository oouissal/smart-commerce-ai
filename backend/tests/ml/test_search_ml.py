"""ML tests: visual embeddings, text embeddings and the vector index."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.errors import InvalidImageError
from app.ml.image_features import (
    EMBEDDING_DIM,
    IMAGE_SIZE,
    embed_image,
    load_image,
)
from app.ml.synthetic import make_image_bytes
from app.ml.text_embeddings import TextEmbedder, build_documents, preprocess
from app.ml.vector_index import VectorIndex


# -- image preprocessing ---------------------------------------------------
def test_load_image_converts_to_rgb() -> None:
    image = load_image(make_image_bytes("home", "lumen"))
    assert image.mode == "RGB"


def test_load_image_resizes_to_canonical_size() -> None:
    image = load_image(make_image_bytes("home", "lumen", variant=2))
    assert image.size == (IMAGE_SIZE, IMAGE_SIZE)


def test_load_image_accepts_file_path(tmp_path: Path) -> None:
    target = tmp_path / "img.png"
    target.write_bytes(make_image_bytes("sports", "terra"))
    image = load_image(target)
    assert image.mode == "RGB"


def test_load_image_rejects_garbage_bytes() -> None:
    with pytest.raises(InvalidImageError):
        load_image(b"not an image")


def test_load_image_rejects_truncated_file() -> None:
    payload = make_image_bytes("home", "lumen")[:20]
    with pytest.raises(InvalidImageError):
        load_image(payload)


def test_load_image_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(InvalidImageError):
        load_image(tmp_path / "absent.png")


# -- embedding properties --------------------------------------------------
def test_embedding_dimension_is_documented_value() -> None:
    vector = embed_image(make_image_bytes("electronics", "acme"))
    assert vector.shape == (EMBEDDING_DIM,)
    assert EMBEDDING_DIM == 64


def test_embedding_is_unit_length() -> None:
    vector = embed_image(make_image_bytes("fashion", "nordic"))
    assert float(np.linalg.norm(vector)) == pytest.approx(1.0, abs=1e-9)


def test_embedding_values_are_finite() -> None:
    vector = embed_image(make_image_bytes("beauty", "terra"))
    assert np.all(np.isfinite(vector))


def test_embedding_has_no_negative_values_from_histograms() -> None:
    """Histogram blocks are non-negative; only orientation weights matter."""
    vector = embed_image(make_image_bytes("grocery", "acme"))
    assert np.all(vector >= 0.0)


def test_identical_images_produce_identical_embeddings() -> None:
    payload = make_image_bytes("toys", "voltix", variant=3)
    first = embed_image(payload)
    second = embed_image(payload)
    np.testing.assert_array_equal(first, second)


def test_embedding_is_deterministic_across_file_reads(tmp_path: Path) -> None:
    target = tmp_path / "same.png"
    target.write_bytes(make_image_bytes("books", "lumen", variant=1))
    first = embed_image(target)
    second = embed_image(target)
    np.testing.assert_array_equal(first, second)


def test_similar_images_have_higher_cosine_similarity() -> None:
    same_category_a = embed_image(make_image_bytes("electronics", "acme", variant=0))
    same_category_b = embed_image(make_image_bytes("electronics", "voltix", variant=1))
    different_category = embed_image(make_image_bytes("fashion", "nordic", variant=0))

    def cosine(a: np.ndarray, b: np.ndarray) -> float:
        return float(a @ b)

    assert cosine(same_category_a, same_category_b) > cosine(same_category_a, different_category)


def test_different_image_sizes_produce_same_dimension() -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (512, 300), (12, 200, 90)).save(buffer, format="PNG")
    vector = embed_image(buffer.getvalue())
    assert vector.shape == (EMBEDDING_DIM,)
    assert float(np.linalg.norm(vector)) == pytest.approx(1.0, abs=1e-9)


def test_grayscale_image_is_handled() -> None:
    buffer = io.BytesIO()
    Image.new("L", (128, 128), 128).save(buffer, format="PNG")
    vector = embed_image(buffer.getvalue())
    assert vector.shape == (EMBEDDING_DIM,)
    assert np.all(np.isfinite(vector))


def test_uniform_image_does_not_crash() -> None:
    """A flat-colour image has no gradient signal; embedding must stay valid."""
    buffer = io.BytesIO()
    Image.new("RGB", (128, 128), (255, 255, 255)).save(buffer, format="PNG")
    vector = embed_image(buffer.getvalue())
    assert vector.shape == (EMBEDDING_DIM,)
    assert np.all(np.isfinite(vector))
    assert float(np.linalg.norm(vector)) == pytest.approx(1.0, abs=1e-9)


def test_synthetic_generator_is_deterministic() -> None:
    assert make_image_bytes("home", "lumen", 2) == make_image_bytes("home", "lumen", 2)


def test_synthetic_generator_varies_by_category() -> None:
    assert make_image_bytes("home", "lumen") != make_image_bytes("toys", "lumen")


# -- text preprocessing ----------------------------------------------------
def test_preprocess_lowercases() -> None:
    assert preprocess("Wireless HEADPHONES") == "wireless headphones"


def test_preprocess_removes_punctuation() -> None:
    assert preprocess("hello, world!!!") == "hello world"


def test_preprocess_keeps_digits() -> None:
    assert preprocess("usb-c 3.0 cable") == "usb c 3 0 cable"


def test_preprocess_truncates_long_input() -> None:
    result = preprocess("a" * 10_000, max_chars=100)
    assert len(result) <= 100


def test_preprocess_handles_special_characters_only() -> None:
    assert preprocess("!@#$%^&*()") == ""


# -- text embeddings -------------------------------------------------------
def make_embedder() -> TextEmbedder:
    products = [
        type(
            "P",
            (),
            {
                "name": "Wireless Headphones",
                "description": "great sound",
                "category": "electronics",
                "brand": "acme",
            },
        )(),
        type(
            "P",
            (),
            {
                "name": "Running Shoes",
                "description": "fast and light",
                "category": "fashion",
                "brand": "nordic",
            },
        )(),
        type(
            "P",
            (),
            {
                "name": "Yoga Mat",
                "description": "soft grip",
                "category": "sports",
                "brand": "terra",
            },
        )(),
    ]
    return TextEmbedder(build_documents(products))


def test_embedder_is_fitted() -> None:
    assert make_embedder().fitted


def test_encode_returns_finite_vector() -> None:
    vector = make_embedder().encode("wireless headphones")
    assert np.all(np.isfinite(vector))


def test_encode_produces_normalised_vector() -> None:
    vector = make_embedder().encode("wireless headphones")
    assert float(np.linalg.norm(vector)) == pytest.approx(1.0, abs=1e-9)


def test_encode_empty_query_returns_zero_vector() -> None:
    vector = make_embedder().encode("!!!")
    assert float(np.linalg.norm(vector)) == 0.0


def test_empty_corpus_is_not_fitted() -> None:
    embedder = TextEmbedder([])
    assert not embedder.fitted
    assert embedder.dimension is None
    assert embedder.similarity("anything").size == 0


def test_blank_documents_corpus_is_not_fitted() -> None:
    embedder = TextEmbedder(["", "   "])
    assert not embedder.fitted


def test_unknown_query_has_zero_similarity() -> None:
    embedder = make_embedder()
    scores = embedder.similarity("zzzqqqunknown")
    assert scores.size == 3
    assert float(scores.max()) == 0.0


def test_matching_query_ranks_document_first() -> None:
    embedder = make_embedder()
    scores = embedder.similarity("wireless headphones")
    assert int(np.argmax(scores)) == 0


def test_similarities_are_bounded() -> None:
    embedder = make_embedder()
    for query in ("wireless", "running shoes", "yoga mat", "great sound"):
        scores = embedder.similarity(query)
        assert np.all(scores >= -1.0)
        assert np.all(scores <= 1.0)


def test_identical_queries_give_identical_scores() -> None:
    embedder = make_embedder()
    np.testing.assert_array_equal(
        embedder.similarity("running shoes"), embedder.similarity("running shoes")
    )


def test_similarity_is_symmetric_for_identical_documents() -> None:
    # Disjoint vocabularies: only the identical document can match.
    embedder = TextEmbedder(["alpha beta gamma", "delta epsilon zeta"])
    scores = embedder.similarity("alpha beta gamma")
    assert float(scores[0]) == pytest.approx(1.0, abs=1e-9)
    assert float(scores[1]) == pytest.approx(0.0, abs=1e-9)


def test_build_documents_concatenates_fields() -> None:
    product = type("P", (), {"name": "N", "description": "D", "category": "C", "brand": "B"})()
    assert build_documents([product]) == ["N C B D"]


def test_build_documents_accepts_sequence() -> None:
    assert build_documents([]) == []


# -- vector index ----------------------------------------------------------
def test_empty_index_returns_no_results() -> None:
    index = VectorIndex()
    assert len(index) == 0
    assert index.search(np.ones(EMBEDDING_DIM)) == []
    assert index.dimension is None


def test_add_and_search_finds_exact_match() -> None:
    index = VectorIndex()
    vector = embed_image(make_image_bytes("home", "lumen"))
    index.add(1, vector)
    results = index.search(vector, k=1)
    assert results == [(1, pytest.approx(1.0, abs=1e-9))]


def test_search_orders_by_descending_score() -> None:
    index = VectorIndex()
    base = np.zeros(EMBEDDING_DIM)
    base[0] = 1.0
    index.add(1, base)
    index.add(2, np.roll(base, 1))
    query = base.copy()
    results = index.search(query, k=2)
    scores = [score for _, score in results]
    assert scores == sorted(scores, reverse=True)


def test_search_ties_break_by_ascending_id() -> None:
    index = VectorIndex()
    vector = np.ones(4)
    index.add(7, vector)
    index.add(3, vector)
    index.add(5, vector)
    assert [item_id for item_id, _ in index.search(vector, k=3)] == [3, 5, 7]


def test_search_respects_k() -> None:
    index = VectorIndex()
    for i in range(10):
        vector = np.zeros(10)
        vector[i] = 1.0
        index.add(i, vector)
    assert len(index.search(np.ones(10), k=3)) == 3


def test_search_with_zero_k_returns_empty() -> None:
    index = VectorIndex()
    index.add(1, np.ones(4))
    assert index.search(np.ones(4), k=0) == []


def test_search_rejects_dimension_mismatch() -> None:
    index = VectorIndex()
    index.add(1, np.ones(8))
    with pytest.raises(ValueError, match="dimension mismatch"):
        index.search(np.ones(4), k=1)


def test_add_rejects_dimension_mismatch() -> None:
    index = VectorIndex()
    index.add(1, np.ones(8))
    with pytest.raises(ValueError, match="dimension mismatch"):
        index.add(2, np.ones(4))


def test_add_rejects_non_finite_values() -> None:
    index = VectorIndex()
    with pytest.raises(ValueError, match="non-finite"):
        index.add(1, np.array([np.nan, 1.0, 2.0]))


def test_search_rejects_non_finite_query() -> None:
    index = VectorIndex()
    index.add(1, np.ones(4))
    with pytest.raises(ValueError, match="non-finite"):
        index.search(np.array([np.nan, 1.0, 1.0, 1.0]), k=1)


def test_add_rejects_empty_vector() -> None:
    index = VectorIndex()
    with pytest.raises(ValueError, match="empty"):
        index.add(1, np.array([]))


def test_add_normalises_vectors() -> None:
    index = VectorIndex()
    index.add(1, np.array([10.0, 0.0, 0.0, 0.0]))
    results = index.search(np.array([1.0, 0.0, 0.0, 0.0]), k=1)
    assert results[0][1] == pytest.approx(1.0, abs=1e-9)


def test_updating_existing_id_replaces_vector() -> None:
    index = VectorIndex()
    index.add(1, np.array([1.0, 0.0, 0.0, 0.0]))
    index.add(1, np.array([0.0, 1.0, 0.0, 0.0]))
    assert len(index) == 1
    results = index.search(np.array([0.0, 1.0, 0.0, 0.0]), k=1)
    assert results[0][0] == 1
    assert results[0][1] == pytest.approx(1.0, abs=1e-9)


def test_remove_shrinks_index() -> None:
    index = VectorIndex()
    index.add(1, np.array([1.0, 0.0]))
    index.add(2, np.array([0.0, 1.0]))
    index.remove(1)
    assert len(index) == 1
    assert index.ids == [2]


def test_remove_missing_id_is_noop() -> None:
    index = VectorIndex()
    index.add(1, np.array([1.0, 0.0]))
    index.remove(99)
    assert len(index) == 1


def test_clear_resets_index() -> None:
    index = VectorIndex()
    index.add(1, np.array([1.0, 0.0]))
    index.clear()
    assert len(index) == 0
    assert index.search(np.array([1.0, 0.0])) == []


def test_search_is_stable_across_calls() -> None:
    index = VectorIndex()
    for i in range(5):
        vector = np.zeros(8)
        vector[i] = 1.0
        index.add(i, vector)
    query = np.ones(8)
    first = index.search(query, k=5)
    second = index.search(query, k=5)
    assert first == second
