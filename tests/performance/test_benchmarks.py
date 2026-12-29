"""Micro-benchmarks for the backend's hot paths (pytest-benchmark).

Run from ``backend/``:

    .venv\\Scripts\\python.exe -m pytest ../tests/performance --benchmark-only \\
        --benchmark-json ../tests/reports/benchmark.json

Each benchmark measures one core operation with realistic input sizes.
Fixtures are built once per benchmark round setup and excluded from the
measured section (``benchmark.pedantic`` with one round keeps setup cost
out of the timing).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[2] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.ml.image_features import embed_image  # noqa: E402
from app.ml.price_model import (  # noqa: E402
    FEATURE_COLUMNS,
    PricePredictor,
    generate_training_frame,
    save_model,
    train_model,
)
from app.ml.recommender import Recommender  # noqa: E402
from app.ml.synthetic import make_image_bytes  # noqa: E402
from app.ml.text_embeddings import TextEmbedder  # noqa: E402
from app.ml.vector_index import VectorIndex  # noqa: E402

pytestmark = pytest.mark.benchmark


# -- shared inputs ---------------------------------------------------------
@pytest.fixture(scope="module")
def image_payload() -> bytes:
    return make_image_bytes("electronics", "acme", variant=1)


@pytest.fixture(scope="module")
def embedder() -> TextEmbedder:
    documents = [
        f"product {i} category {i % 8} brand {i % 6} description text {i}"
        for i in range(200)
    ]
    return TextEmbedder(documents)


@pytest.fixture(scope="module")
def vector_index() -> VectorIndex:
    index = VectorIndex()
    for i in range(1000):
        vector = embed_image(make_image_bytes("home", "lumen", variant=i % 4))
        index.add(i, vector)
    return index


@pytest.fixture(scope="module")
def recommender() -> Recommender:
    product_ids = list(range(1, 501))
    triples = [
        (user, product, 1.0)
        for user in range(1, 101)
        for product in range(1, 21)
    ]
    return Recommender(product_ids, triples)


@pytest.fixture(scope="module")
def predictor(tmp_path_factory: pytest.TempPathFactory) -> PricePredictor:
    artifacts = tmp_path_factory.mktemp("bench-artifacts")
    frame = generate_training_frame(n_samples=2000, seed=42)
    pipeline, report = train_model(frame)
    path = artifacts / "price_model.joblib"
    save_model(pipeline, path, report.to_dict())
    pred = PricePredictor(path)
    pred.load()
    return pred


# -- benchmarks ------------------------------------------------------------
def test_bench_embed_image(benchmark, image_payload: bytes) -> None:
    """Image -> 64-dim normalised embedding (decode + resize + histograms)."""
    result = benchmark(embed_image, image_payload)
    assert result.shape == (64,)


def test_bench_text_similarity(benchmark, embedder: TextEmbedder) -> None:
    """TF-IDF similarity of a query against a 200-document corpus."""
    result = benchmark(embedder.similarity, "product 3 category 3 brand 3")
    assert result.shape == (200,)


def test_bench_vector_search(benchmark, vector_index: VectorIndex) -> None:
    """Cosine top-10 over 1000 indexed 64-dim vectors."""
    query = embed_image(make_image_bytes("toys", "voltix", variant=2))
    result = benchmark(lambda: vector_index.search(query, k=10))
    assert len(result) == 10


def test_bench_recommender_warm_user(benchmark, recommender: Recommender) -> None:
    """Item-item recommendations for a user with full history."""
    result = benchmark(lambda: recommender.recommend(1, limit=10))
    assert len(result) == 10


def test_bench_recommender_cold_start(benchmark, recommender: Recommender) -> None:
    """Popularity fallback for an unknown user."""
    result = benchmark(lambda: recommender.recommend(None, limit=10))
    assert len(result) == 10


def test_bench_price_predict(benchmark, predictor: PricePredictor) -> None:
    """Single-row price inference through the sklearn pipeline."""
    features = {
        "category": "electronics",
        "brand": "acme",
        "rating": 4.2,
        "num_reviews": 25,
        "weight_kg": 1.4,
        "warranty_months": 12,
    }
    price = benchmark(lambda: predictor.predict(features))
    assert price > 0


def test_bench_price_predict_batch(benchmark, predictor: PricePredictor) -> None:
    """Batch inference of 100 rows."""
    rows = [
        {
            "category": "home",
            "brand": "nordic",
            "rating": 3.5,
            "num_reviews": 10,
            "weight_kg": 2.0,
            "warranty_months": 6,
        }
        for _ in range(100)
    ]
    prices = benchmark(lambda: predictor.predict_batch(rows))
    assert len(prices) == 100


def test_bench_feature_frame_generation(benchmark) -> None:
    """Synthetic training-frame generation (pandas construction path)."""
    frame = benchmark(lambda: generate_training_frame(n_samples=1000, seed=1))
    assert len(frame) == 1000
    assert set(FEATURE_COLUMNS) <= set(frame.columns)
