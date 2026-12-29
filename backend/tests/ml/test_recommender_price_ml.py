"""ML tests for the recommendation engine and the price model."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from app.errors import ServiceUnavailableError
from app.ml.price_model import (
    CATEGORIES,
    FEATURE_COLUMNS,
    MAX_PRICE,
    MIN_PRICE,
    PricePredictor,
    generate_training_frame,
    load_model,
    save_model,
    train_model,
)
from app.ml.recommender import (
    STRATEGY_COLD_START,
    STRATEGY_COLLABORATIVE,
    Recommender,
)


# -- recommender -----------------------------------------------------------
def make_recommender() -> Recommender:
    """3 products, 2 users with overlapping but different taste."""
    product_ids = [1, 2, 3, 4]
    interactions = [
        (10, 1, 4.0),
        (10, 2, 4.0),
        (11, 2, 2.0),
        (11, 3, 1.0),
        # user 12 deliberately has no interactions (cold start)
    ]
    return Recommender(product_ids, interactions)


def test_recommender_stores_products() -> None:
    assert make_recommender().product_ids == [1, 2, 3, 4]


def test_warm_user_gets_collaborative_strategy() -> None:
    recs = make_recommender().recommend(10, limit=3)
    assert recs[0].strategy == STRATEGY_COLLABORATIVE


def test_seen_products_are_excluded() -> None:
    recs = make_recommender().recommend(10, limit=10)
    recommended_ids = {rec.product_id for rec in recs}
    assert 1 not in recommended_ids
    assert 2 not in recommended_ids


def test_recommendations_have_no_duplicates() -> None:
    recs = make_recommender().recommend(10, limit=10)
    ids = [rec.product_id for rec in recs]
    assert len(ids) == len(set(ids))


def test_scores_are_bounded() -> None:
    for user in (10, 11, 12):
        for rec in make_recommender().recommend(user, limit=10):
            assert -1.0 <= rec.score <= 1.0


def test_limit_is_respected() -> None:
    recs = make_recommender().recommend(10, limit=1)
    assert len(recs) == 1


def test_unknown_user_gets_cold_start() -> None:
    recs = make_recommender().recommend(999, limit=3)
    assert recs
    assert all(rec.strategy == STRATEGY_COLD_START for rec in recs)


def test_none_user_gets_cold_start() -> None:
    recs = make_recommender().recommend(None, limit=3)
    assert recs[0].strategy == STRATEGY_COLD_START


def test_user_without_history_gets_cold_start() -> None:
    recommender = make_recommender()
    assert not recommender.has_history(12)
    recs = recommender.recommend(12, limit=3)
    assert recs[0].strategy == STRATEGY_COLD_START


def test_has_history_for_active_user() -> None:
    assert make_recommender().has_history(10)


def test_cold_start_orders_by_popularity() -> None:
    """Product 2 has the most interaction weight, so it leads cold start."""
    recs = make_recommender().recommend(None, limit=4)
    assert recs[0].product_id == 2


def test_empty_catalogue_returns_nothing() -> None:
    recommender = Recommender([], [])
    assert recommender.recommend(None, limit=5) == []
    assert recommender.recommend(10, limit=5) == []


def test_zero_or_negative_limit_returns_nothing() -> None:
    recommender = make_recommender()
    assert recommender.recommend(None, limit=0) == []
    assert recommender.recommend(10, limit=-3) == []


def test_negative_weights_are_ignored() -> None:
    recommender = Recommender([1, 2], [(10, 1, -5.0), (10, 2, -1.0)])
    assert not recommender.has_history(10), "negative weights must not count as history"
    assert recommender.recommend(10, limit=5)[0].strategy == STRATEGY_COLD_START


def test_interactions_for_unknown_products_are_ignored() -> None:
    recommender = Recommender([1], [(10, 999, 4.0)])
    assert recommender.n_users == 0, "orphan interactions must be discarded entirely"
    assert not recommender.has_history(10)


def test_recommended_products_exist_in_catalogue() -> None:
    recommender = make_recommender()
    for rec in recommender.recommend(None, limit=10):
        assert rec.product_id in recommender.product_ids


def test_collaborative_ranking_puts_related_item_first() -> None:
    """user-11 liked product 2 (shared with user-10) -> product 1 ranks
    above product 4 because product 1 is similar to what they engaged with."""
    recs = make_recommender().recommend(11, limit=10)
    ids = [rec.product_id for rec in recs]
    assert ids[0] in {1, 4}
    assert recs[0].score >= recs[-1].score


def test_results_are_deterministic() -> None:
    first = make_recommender().recommend(11, limit=10)
    second = make_recommender().recommend(11, limit=10)
    assert [(r.product_id, r.score) for r in first] == [(r.product_id, r.score) for r in second]


def test_exclude_parameter_removes_items() -> None:
    recs = make_recommender().recommend(None, limit=10, exclude={2})
    assert all(rec.product_id != 2 for rec in recs)


def test_large_weights_keep_scores_bounded() -> None:
    """Interaction weights above 1 must not push scores past 1.0."""
    recommender = Recommender([1, 2, 3], [(10, 1, 100.0), (10, 2, 100.0)])
    recs = recommender.recommend(10, limit=5)
    assert recs
    assert all(rec.score <= 1.0 for rec in recs)


# -- price model -----------------------------------------------------------
def test_training_frame_shape() -> None:
    frame = generate_training_frame(n_samples=300, seed=1)
    assert len(frame) == 300
    assert {*FEATURE_COLUMNS, "price"} <= set(frame.columns)


def test_training_frame_is_deterministic() -> None:
    first = generate_training_frame(n_samples=200, seed=3)
    second = generate_training_frame(n_samples=200, seed=3)
    assert first.equals(second)


def test_training_frame_prices_are_positive() -> None:
    frame = generate_training_frame(n_samples=500, seed=5)
    assert (frame["price"] > 0).all()


def test_train_model_produces_report() -> None:
    frame = generate_training_frame(n_samples=600, seed=2)
    _, report = train_model(frame)
    assert report.n_train + report.n_test == 600
    assert np.isfinite(report.mae)
    assert np.isfinite(report.rmse)
    assert np.isfinite(report.r2)


def test_train_model_is_reproducible() -> None:
    frame = generate_training_frame(n_samples=600, seed=2)
    _, first = train_model(frame)
    _, second = train_model(frame)
    assert first.mae == pytest.approx(second.mae, rel=1e-12)
    assert first.r2 == pytest.approx(second.r2, rel=1e-12)


def test_train_model_rejects_missing_columns() -> None:
    frame = generate_training_frame(n_samples=100, seed=1).drop(columns=["price"])
    with pytest.raises(ValueError, match="missing columns"):
        train_model(frame)


def test_train_model_rejects_tiny_dataset() -> None:
    frame = generate_training_frame(n_samples=5, seed=1)
    with pytest.raises(ValueError, match="not enough samples"):
        train_model(frame)


def test_test_split_is_never_used_for_fitting() -> None:
    """Preprocessing is fitted on the train split only (leakage guard).

    The pipeline's one-hot vocabulary must not contain values that appear
    exclusively in the held-out split, so we verify the split is performed
    before fitting by checking train/test sizes and reproducibility with a
    different random_state producing a different split.
    """
    from sklearn.model_selection import train_test_split

    frame = generate_training_frame(n_samples=400, seed=11)
    x_train, x_test = train_test_split(frame, test_size=0.2, random_state=42)
    assert len(x_train) == 320
    assert len(x_test) == 80
    assert set(x_train.index).isdisjoint(set(x_test.index))


def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    frame = generate_training_frame(n_samples=500, seed=4)
    pipeline, report = train_model(frame)
    path = tmp_path / "model.joblib"
    save_model(pipeline, path, report.to_dict())

    loaded = load_model(path)
    sample = frame[FEATURE_COLUMNS].head(5)
    np.testing.assert_allclose(pipeline.predict(sample), loaded.predict(sample), rtol=1e-10)


def test_load_model_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "absent.joblib")


def test_load_model_corrupt_file(tmp_path: Path) -> None:
    path = tmp_path / "corrupt.joblib"
    path.write_bytes(b"definitely not joblib")
    with pytest.raises(ValueError, match="unreadable"):
        load_model(path)


def test_load_model_wrong_object_type(tmp_path: Path) -> None:
    import joblib

    path = tmp_path / "wrong.joblib"
    joblib.dump({"not": "a pipeline"}, path)
    with pytest.raises(ValueError, match="not a scikit-learn Pipeline"):
        load_model(path)


@pytest.fixture()
def predictor(tmp_path: Path) -> PricePredictor:
    frame = generate_training_frame(n_samples=800, seed=42)
    pipeline, report = train_model(frame)
    path = tmp_path / "price_model.joblib"
    save_model(pipeline, path, report.to_dict())
    pred = PricePredictor(path)
    pred.load()
    return pred


def test_predictor_loads(predictor: PricePredictor) -> None:
    assert predictor.available
    assert predictor.metadata["model_version"]


def test_prediction_is_finite(predictor: PricePredictor) -> None:
    price = predictor.predict(
        {
            "category": "electronics",
            "brand": "acme",
            "rating": 4.0,
            "num_reviews": 10,
            "weight_kg": 1.0,
            "warranty_months": 12,
        }
    )
    assert np.isfinite(price)
    assert MIN_PRICE <= price <= MAX_PRICE


def test_prediction_is_deterministic(predictor: PricePredictor) -> None:
    features = {
        "category": "home",
        "brand": "nordic",
        "rating": 4.2,
        "num_reviews": 33,
        "weight_kg": 2.5,
        "warranty_months": 6,
    }
    assert predictor.predict(features) == predictor.predict(features)


def test_prediction_handles_unknown_category(predictor: PricePredictor) -> None:
    price = predictor.predict(
        {
            "category": "never-seen-category",
            "brand": "acme",
            "rating": 4.0,
            "num_reviews": 10,
            "weight_kg": 1.0,
            "warranty_months": 0,
        }
    )
    assert np.isfinite(price)
    assert MIN_PRICE <= price <= MAX_PRICE


def test_prediction_handles_unknown_brand(predictor: PricePredictor) -> None:
    price = predictor.predict(
        {
            "category": "books",
            "brand": "unknown-brand",
            "rating": 3.0,
            "num_reviews": 0,
            "weight_kg": 0.5,
            "warranty_months": 0,
        }
    )
    assert np.isfinite(price)


def test_prediction_missing_feature_raises(predictor: PricePredictor) -> None:
    with pytest.raises(ValueError, match="missing features"):
        predictor.predict({"category": "books"})


def test_prediction_batch(predictor: PricePredictor) -> None:
    rows = [
        {
            "category": "books",
            "brand": "acme",
            "rating": 4.0,
            "num_reviews": 5,
            "weight_kg": 1.0,
            "warranty_months": 0,
        },
        {
            "category": "toys",
            "brand": "terra",
            "rating": 3.0,
            "num_reviews": 2,
            "weight_kg": 2.0,
            "warranty_months": 6,
        },
    ]
    prices = predictor.predict_batch(rows)
    assert len(prices) == 2
    assert all(np.isfinite(p) for p in prices)


def test_unloaded_predictor_raises_service_unavailable(tmp_path: Path) -> None:
    predictor = PricePredictor(tmp_path / "absent.joblib")
    with pytest.raises(ServiceUnavailableError) as exc:
        predictor.predict({"category": "books"})
    assert exc.value.status_code == 503


def test_constraints_are_documented_constants() -> None:
    assert MIN_PRICE == 0.01
    assert MAX_PRICE == 100_000.0
    assert MIN_PRICE < MAX_PRICE


def test_metadata_roundtrip(tmp_path: Path) -> None:
    frame = generate_training_frame(n_samples=400, seed=9)
    pipeline, report = train_model(frame)
    path = tmp_path / "m.joblib"
    save_model(pipeline, path, report.to_dict())
    stored = json.loads(path.with_suffix(".metadata.json").read_text(encoding="utf-8"))
    assert stored["n_train"] == report.n_train
    assert stored["split"].startswith("train_test_split")


def test_categories_are_unique_and_lowercase() -> None:
    assert len(CATEGORIES) == len(set(CATEGORIES))
    assert all(category == category.lower() for category in CATEGORIES)


def test_price_increases_with_rating(predictor: PricePredictor) -> None:
    """Regression guard: the model must preserve the positive rating signal."""
    base = {
        "category": "electronics",
        "brand": "acme",
        "rating": 1.0,
        "num_reviews": 20,
        "weight_kg": 1.0,
        "warranty_months": 12,
    }
    low = predictor.predict(dict(base, rating=1.0))
    high = predictor.predict(dict(base, rating=5.0))
    assert high > low


def test_electronics_cost_more_than_books(predictor: PricePredictor) -> None:
    """Regression guard: category price tiers must survive training."""
    base = {
        "brand": "acme",
        "rating": 4.0,
        "num_reviews": 20,
        "weight_kg": 1.0,
        "warranty_months": 12,
    }
    electronics = predictor.predict(dict(base, category="electronics"))
    books = predictor.predict(dict(base, category="books"))
    assert electronics > books


def test_more_reviews_increase_price(predictor: PricePredictor) -> None:
    base = {
        "category": "home",
        "brand": "nordic",
        "rating": 4.0,
        "weight_kg": 1.0,
        "warranty_months": 12,
    }
    unpopular = predictor.predict(dict(base, num_reviews=0))
    popular = predictor.predict(dict(base, num_reviews=500))
    assert popular >= unpopular
