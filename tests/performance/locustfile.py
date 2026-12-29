"""Locust load test for the Smart Commerce AI API.

Run against a live server seeded with development data (never production):

    cd backend
    .venv\\Scripts\\python.exe -m uvicorn app.main:app --port 8000   # terminal 1
    .venv\\Scripts\\python.exe -m locust -f ../tests/performance/locustfile.py \\
        --headless -u 20 -t 60s --host http://127.0.0.1:8000 \\
        --csv ../tests/reports/locust_run                          # terminal 2
"""

from __future__ import annotations

from locust import HttpUser, between, task

from app.ml.synthetic import make_image_bytes

IMAGE_PAYLOAD = make_image_bytes("electronics", "acme", variant=1)


class CatalogueBrowser(HttpUser):
    """Read-heavy traffic pattern mirroring a storefront visitor."""

    wait_time = between(0.1, 0.5)

    @task(10)
    def browse_products(self) -> None:
        self.client.get("/api/products", params={"page": 1, "page_size": 20})

    @task(5)
    def health(self) -> None:
        self.client.get("/api/health")

    @task(3)
    def analytics(self) -> None:
        self.client.get("/api/analytics/summary")

    @task(3)
    def recommendations(self) -> None:
        self.client.get("/api/recommendations", params={"limit": 10})

    @task(8)
    def semantic_search(self) -> None:
        self.client.post("/api/search/semantic", json={"query": "wireless"})

    @task(2)
    def visual_search(self) -> None:
        self.client.post(
            "/api/search/visual",
            files={"file": ("query.png", IMAGE_PAYLOAD, "image/png")},
            data={"limit": "5"},
        )

    @task(2)
    def price_predict(self) -> None:
        self.client.post(
            "/api/price/predict",
            json={
                "category": "electronics",
                "brand": "acme",
                "rating": 4.0,
                "num_reviews": 10,
                "weight_kg": 1.5,
                "warranty_months": 12,
            },
        )
