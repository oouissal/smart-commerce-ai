"""API tests for semantic and visual search."""

from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.config import Settings
from app.ml.synthetic import make_image_bytes, write_product_image
from tests.factories import FactoryBundle

# -- semantic search -------------------------------------------------------


def seed_search_catalogue(factories: FactoryBundle) -> None:
    factories.make_searchable_products()
    factories.commit()


def test_semantic_search_returns_matching_products(
    client: TestClient, factories: FactoryBundle
) -> None:
    seed_search_catalogue(factories)
    response = client.post("/api/search/semantic", json={"query": "wireless headphones"})
    assert response.status_code == 200
    body = response.json()
    assert body["count"] > 0
    top = body["results"][0]["product"]["name"].lower()
    assert "headphones" in top


def test_semantic_search_ranks_exact_match_first(
    client: TestClient, factories: FactoryBundle
) -> None:
    seed_search_catalogue(factories)
    body = client.post("/api/search/semantic", json={"query": "yoga mat", "limit": 5}).json()
    assert body["results"][0]["product"]["name"] == "Yoga Mat"


def test_semantic_search_empty_catalogue(client: TestClient) -> None:
    response = client.post("/api/search/semantic", json={"query": "anything"})
    assert response.status_code == 200
    assert response.json()["count"] == 0


def test_semantic_search_blank_query_rejected(client: TestClient) -> None:
    response = client.post("/api/search/semantic", json={"query": "   "})
    assert response.status_code == 422


def test_semantic_search_missing_query(client: TestClient) -> None:
    assert client.post("/api/search/semantic", json={}).status_code == 422


def test_semantic_search_very_long_query(client: TestClient, factories: FactoryBundle) -> None:
    """A query at the documented 5000-char limit is accepted and truncated."""
    seed_search_catalogue(factories)
    query = "headphones " + "filler " * 700
    assert 4000 <= len(query) <= 5000
    response = client.post("/api/search/semantic", json={"query": query})
    assert response.status_code == 200
    assert response.json()["count"] >= 1


def test_semantic_search_over_long_query_rejected(client: TestClient) -> None:
    response = client.post("/api/search/semantic", json={"query": "a" * 5001})
    assert response.status_code == 422


def test_semantic_search_special_characters(client: TestClient, factories: FactoryBundle) -> None:
    seed_search_catalogue(factories)
    response = client.post("/api/search/semantic", json={"query": "!@#$%^&*()_+{}|:"})
    assert response.status_code == 200
    assert response.json()["count"] == 0


def test_semantic_search_unknown_product_returns_nothing(
    client: TestClient, factories: FactoryBundle
) -> None:
    seed_search_catalogue(factories)
    body = client.post("/api/search/semantic", json={"query": "quantum flux capacitor"}).json()
    assert body["count"] == 0
    assert body["results"] == []


def test_semantic_search_category_filter(client: TestClient, factories: FactoryBundle) -> None:
    seed_search_catalogue(factories)
    body = client.post(
        "/api/search/semantic", json={"query": "shoes", "category": "fashion"}
    ).json()
    assert body["count"] >= 1
    assert all(item["product"]["category"] == "fashion" for item in body["results"])


def test_semantic_search_category_filter_excludes_matches(
    client: TestClient, factories: FactoryBundle
) -> None:
    seed_search_catalogue(factories)
    body = client.post(
        "/api/search/semantic", json={"query": "headphones", "category": "books"}
    ).json()
    assert body["count"] == 0


def test_semantic_search_price_filter(client: TestClient, factories: FactoryBundle) -> None:
    seed_search_catalogue(factories)
    body = client.post(
        "/api/search/semantic", json={"query": "headphones", "max_price": 100.0}
    ).json()
    assert body["count"] >= 1
    assert all(item["product"]["price"] <= 100.0 for item in body["results"])


def test_semantic_search_limit_respected(client: TestClient, factories: FactoryBundle) -> None:
    seed_search_catalogue(factories)
    body = client.post("/api/search/semantic", json={"query": "product", "limit": 2}).json()
    assert body["count"] <= 2


def test_semantic_search_is_deterministic(client: TestClient, factories: FactoryBundle) -> None:
    seed_search_catalogue(factories)
    first = client.post("/api/search/semantic", json={"query": "product for tests"}).json()
    second = client.post("/api/search/semantic", json={"query": "product for tests"}).json()
    ids_a = [item["product"]["id"] for item in first["results"]]
    ids_b = [item["product"]["id"] for item in second["results"]]
    assert ids_a == ids_b


def test_semantic_search_scores_are_bounded(client: TestClient, factories: FactoryBundle) -> None:
    seed_search_catalogue(factories)
    body = client.post("/api/search/semantic", json={"query": "product for tests"}).json()
    for item in body["results"]:
        assert -1.0 <= item["score"] <= 1.0


def test_semantic_search_invalid_limit(client: TestClient) -> None:
    response = client.post("/api/search/semantic", json={"query": "ok", "limit": 0})
    assert response.status_code == 422


# -- visual search ---------------------------------------------------------


@pytest.fixture()
def visual_catalogue(
    client: TestClient, factories: FactoryBundle, settings: Settings
) -> TestClient:
    """Three products with distinct images stored under settings.images_dir."""
    settings.images_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("ELEC-1", "electronics", "acme"),
        ("FASH-1", "fashion", "nordic"),
        ("HOME-1", "home", "lumen"),
    ]
    for sku, category, brand in specs:
        product = factories.make_product(sku=sku, category=category, brand=brand)
        relative = f"{sku}.png"
        write_product_image(settings.images_dir / relative, category, brand, variant=0)
        product.image_path = relative
    factories.commit()
    client.app.state.ml.refresh(factories.session)  # type: ignore[attr-defined]
    return client


def upload(client: TestClient, payload: bytes, filename: str, content_type: str, **form: str):
    return client.post(
        "/api/search/visual",
        files={"file": (filename, payload, content_type)},
        data=form or {"limit": "10"},
    )


def test_visual_search_finds_identical_image(
    visual_catalogue: TestClient, settings: Settings
) -> None:
    payload = make_image_bytes("electronics", "acme", variant=0)
    response = upload(visual_catalogue, payload, "query.png", "image/png")
    assert response.status_code == 200
    body = response.json()
    assert body["count"] >= 1
    assert body["results"][0]["product"]["sku"] == "ELEC-1"
    assert body["results"][0]["score"] == pytest.approx(1.0, abs=1e-6)


def test_visual_search_is_stable_for_identical_input(
    visual_catalogue: TestClient,
) -> None:
    payload = make_image_bytes("fashion", "nordic", variant=0)
    first = upload(visual_catalogue, payload, "q.png", "image/png").json()
    second = upload(visual_catalogue, payload, "q.png", "image/png").json()
    assert first == second


def test_visual_search_ranking_prefers_same_category(
    visual_catalogue: TestClient,
) -> None:
    payload = make_image_bytes("home", "lumen", variant=0)
    body = upload(visual_catalogue, payload, "q.png", "image/png").json()
    skus = [item["product"]["sku"] for item in body["results"]]
    scores = [item["score"] for item in body["results"]]
    assert skus[0] == "HOME-1"
    assert scores == sorted(scores, reverse=True), "scores must be descending"


def test_visual_search_empty_index_returns_empty_results(
    client: TestClient, factories: FactoryBundle
) -> None:
    """No indexed images => a valid 200 with zero results, never a 500."""
    factories.make_product(sku="NOIMG-1")
    factories.commit()
    client.app.state.ml.refresh(factories.session)  # type: ignore[attr-defined]

    payload = make_image_bytes("sports", "terra", variant=1)
    response = upload(client, payload, "q.png", "image/png")
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 0
    assert body["results"] == []


def test_visual_search_rejects_empty_file(visual_catalogue: TestClient) -> None:
    response = upload(visual_catalogue, b"", "q.png", "image/png")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_visual_search_rejects_corrupt_image(visual_catalogue: TestClient) -> None:
    response = upload(visual_catalogue, b"definitely-not-an-image", "q.png", "image/png")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_image"


def test_visual_search_rejects_unsupported_extension(visual_catalogue: TestClient) -> None:
    response = upload(visual_catalogue, b"GIF89a...", "q.gif", "image/gif")
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_media_type"


def test_visual_search_rejects_oversized_file(visual_catalogue: TestClient) -> None:
    oversized = b"\x89PNG" + b"x" * (5 * 1024 * 1024 + 100)
    response = upload(visual_catalogue, oversized, "big.png", "image/png")
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"


def test_visual_search_rejects_mime_mismatch(visual_catalogue: TestClient) -> None:
    payload = make_image_bytes("home", "lumen", variant=0)
    response = upload(visual_catalogue, payload, "q.png", "text/plain")
    assert response.status_code == 415


def test_visual_search_rejects_svg_payload(visual_catalogue: TestClient) -> None:
    svg = b"<?xml version='1.0'?><svg xmlns='http://www.w3.org/2000/svg'></svg>"
    response = upload(visual_catalogue, svg, "q.png", "image/png")
    assert response.status_code == 422


def test_visual_search_rejects_missing_file(visual_catalogue: TestClient) -> None:
    response = visual_catalogue.post("/api/search/visual", data={"limit": "5"})
    assert response.status_code == 422


def test_visual_search_rejects_invalid_limit(visual_catalogue: TestClient) -> None:
    payload = make_image_bytes("home", "lumen", variant=0)
    response = upload(visual_catalogue, payload, "q.png", "image/png", limit="0")
    assert response.status_code == 422


def test_visual_search_truncated_png(visual_catalogue: TestClient) -> None:
    payload = make_image_bytes("home", "lumen", variant=0)[:30]
    response = upload(visual_catalogue, payload, "q.png", "image/png")
    assert response.status_code == 422


def test_visual_search_garbage_bytes_with_jpeg_name(visual_catalogue: TestClient) -> None:
    response = upload(visual_catalogue, b"\xff\xd8\xff garbage", "q.jpg", "image/jpeg")
    assert response.status_code == 422


def test_visual_search_accepts_jpeg_and_webp(visual_catalogue: TestClient) -> None:
    for fmt, mime, ext in (("JPEG", "image/jpeg", "jpg"), ("WEBP", "image/webp", "webp")):
        buffer = io.BytesIO()
        Image.new("RGB", (64, 64), (10, 20, 30)).save(buffer, format=fmt)
        response = upload(visual_catalogue, buffer.getvalue(), f"q.{ext}", mime)
        assert response.status_code == 200, fmt


def test_visual_search_result_scores_are_bounded(visual_catalogue: TestClient) -> None:
    payload = make_image_bytes("electronics", "acme", variant=0)
    body = upload(visual_catalogue, payload, "q.png", "image/png").json()
    for item in body["results"]:
        assert -1.0 <= item["score"] <= 1.0


def test_visual_search_and_semantic_share_response_shape(
    visual_catalogue: TestClient,
) -> None:
    payload = make_image_bytes("electronics", "acme", variant=0)
    visual = upload(visual_catalogue, payload, "q.png", "image/png").json()
    semantic = visual_catalogue.post("/api/search/semantic", json={"query": "product"}).json()
    assert semantic["count"] > 0, "fixture catalogue must contain a text match"
    assert set(visual.keys()) == set(semantic.keys())
    assert set(visual["results"][0].keys()) == set(semantic["results"][0].keys())


def test_search_responses_report_the_serving_engine(
    visual_catalogue: TestClient,
) -> None:
    """Both endpoints must disclose which backend produced the ranking.

    The unit suite pins ``image_backend=histogram`` (see conftest), so the
    visual engine is deterministic here; CLIP has its own tests.
    """
    payload = make_image_bytes("electronics", "acme", variant=0)
    visual = upload(visual_catalogue, payload, "q.png", "image/png").json()
    semantic = visual_catalogue.post("/api/search/semantic", json={"query": "product"}).json()
    assert visual["engine"] == "histogram"
    assert semantic["engine"] == "tfidf"


def test_monitoring_summary_discloses_ml_backends(
    visual_catalogue: TestClient,
) -> None:
    body = visual_catalogue.get("/api/monitoring/summary").json()
    assert body["models"]["visual_encoder"] == "histogram"
    assert body["models"]["vector_index_backend"] == "numpy"
