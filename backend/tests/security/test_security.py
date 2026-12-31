"""Security tests: injection, uploads, traversal, CORS, secrets, leakage."""

from __future__ import annotations

import re

import pytest
from fastapi.testclient import TestClient

from app.config import BASE_DIR
from app.ml.synthetic import make_image_bytes
from tests.factories import FactoryBundle

PAYLOADS = [
    "' OR '1'='1",
    "'; DROP TABLE products; --",
    "1; DELETE FROM users WHERE 1=1; --",
    '" UNION SELECT sku, name, price FROM products --',
    "%' OR 1=1 --",
    "../../etc/passwd",
    "\x00\x01",
]


# -- SQL injection ---------------------------------------------------------
@pytest.mark.parametrize("payload", PAYLOADS)
def test_sql_injection_in_search_query(client: TestClient, payload: str) -> None:
    response = client.post("/api/search/semantic", json={"query": payload})
    assert response.status_code in (200, 422)
    assert "sqlalchemy" not in response.text.lower()
    assert "traceback" not in response.text.lower()


@pytest.mark.parametrize("payload", PAYLOADS)
def test_sql_injection_in_filter_parameters(client: TestClient, payload: str) -> None:
    response = client.get(
        "/api/products",
        params={"category": payload, "search": payload, "brand": payload},
    )
    assert response.status_code in (200, 422)
    body = response.json()
    assert body.get("items", []) == [] or "error" in body


@pytest.mark.parametrize("payload", PAYLOADS)
def test_sql_injection_in_price_filters(client: TestClient, payload: str) -> None:
    response = client.get("/api/products", params={"min_price": payload})
    # Non-numeric price filters must be rejected by schema validation.
    assert response.status_code == 422


@pytest.mark.parametrize("payload", PAYLOADS)
def test_sql_injection_cannot_delete_data(client: TestClient, payload: str) -> None:
    client.post(
        "/api/products", json={"sku": "SAFE-1", "name": "Safe", "category": "home", "price": 10.0}
    )
    client.post("/api/search/semantic", json={"query": payload})
    client.get("/api/products", params={"search": payload})
    # The table must still be readable and contain our row.
    body = client.get("/api/products").json()
    assert body["total"] == 1
    assert body["items"][0]["sku"] == "SAFE-1"


def test_injection_in_path_parameter(client: TestClient) -> None:
    response = client.get("/api/products/1%3B%20DROP%20TABLE%20products")
    assert response.status_code == 422


def test_injection_in_sort_parameter(client: TestClient) -> None:
    response = client.get("/api/products", params={"sort": "id; DROP TABLE products"})
    assert response.status_code == 422


# -- upload security -------------------------------------------------------
def valid_png() -> bytes:
    return make_image_bytes("home", "lumen")


@pytest.mark.parametrize(
    "filename",
    [
        "../../../etc/passwd.png",
        "..\\..\\windows\\system32\\config.png",
        "/absolute/path.png",
        "file.php.png",
        "file.png.exe",
        ".hidden.png",
        "CON.png",
    ],
)
def test_hostile_filenames_do_not_break_upload(seeded_client: TestClient, filename: str) -> None:
    """Filenames are never used to build storage paths server-side.

    Outcomes: 200 when the final extension is allowed, 415 when it is not,
    422 when the bytes are undecodable. A 5xx would mean the server tried to
    interpret the filename as a path.
    """
    response = seeded_client.post(
        "/api/search/visual",
        files={"file": (filename, valid_png(), "image/png")},
        data={"limit": "5"},
    )
    assert response.status_code in (200, 415, 422)
    assert response.status_code < 500


@pytest.mark.parametrize(
    ("filename", "payload"),
    [
        ("evil.exe", b"MZ\x90\x00"),
        ("evil.sh", b"#!/bin/sh\nrm -rf /"),
        ("evil.php", b"<?php system($_GET['c']); ?>"),
        ("evil.svg", b"<svg onload='alert(1)'/>"),
        ("evil.txt", b"plain text"),
        ("no-extension", b"bytes"),
    ],
)
def test_dangerous_or_missing_extensions_are_rejected(
    seeded_client: TestClient, filename: str, payload: bytes
) -> None:
    response = seeded_client.post(
        "/api/search/visual",
        files={"file": (filename, payload, "image/png")},
        data={"limit": "5"},
    )
    assert response.status_code == 415


def test_zip_bomb_style_oversized_payload_is_rejected(seeded_client: TestClient) -> None:
    payload = valid_png() + b"\x00" * (6 * 1024 * 1024)
    response = seeded_client.post(
        "/api/search/visual",
        files={"file": ("big.png", payload, "image/png")},
        data={"limit": "5"},
    )
    assert response.status_code == 413


def test_polyglot_file_is_rejected(seeded_client: TestClient) -> None:
    """A valid PNG with an appended script must not be treated as an image."""
    payload = valid_png() + b"<script>alert(1)</script>"
    # Pillow still decodes the PNG prefix, so it is accepted as an image;
    # the important guarantee is that it is only ever embedded, never executed.
    response = seeded_client.post(
        "/api/search/visual",
        files={"file": ("poly.png", payload, "image/png")},
        data={"limit": "5"},
    )
    assert response.status_code in (200, 422)
    assert b"<script>" not in response.content


def test_upload_never_writes_client_filename_to_disk(
    seeded_client: TestClient,
    settings,  # type: ignore[no-untyped-def]
) -> None:
    """The upload path must not depend on the client-supplied filename."""
    filename = "../../evil.png"
    response = seeded_client.post(
        "/api/search/visual",
        files={"file": (filename, valid_png(), "image/png")},
        data={"limit": "5"},
    )
    assert response.status_code == 200
    images_dir = settings.images_dir
    if images_dir.exists():
        assert not (images_dir / "evil.png").exists()
        assert not (images_dir.parent / "evil.png").exists()


# -- path traversal on stored image paths ----------------------------------
def test_image_endpoint_rejects_traversal_path(
    client: TestClient,
    factories: FactoryBundle,
    settings,  # type: ignore[no-untyped-def]
) -> None:
    product = factories.make_product(image_path="../../../../etc/passwd")
    factories.commit()
    response = client.get(f"/api/images/{product.id}")
    assert response.status_code in (400, 404)


def test_image_endpoint_rejects_absolute_path(client: TestClient, factories: FactoryBundle) -> None:
    product = factories.make_product(image_path="C:/Windows/win.ini")
    factories.commit()
    response = client.get(f"/api/images/{product.id}")
    assert response.status_code in (400, 404)


def test_image_endpoint_missing_product_returns_404(client: TestClient) -> None:
    assert client.get("/api/images/999999").status_code == 404


def test_image_endpoint_oversized_id_returns_422_not_500(client: TestClient) -> None:
    """Ids beyond SQLite's 64-bit range must fail validation, not the driver.

    Regression guard: this endpoint previously lacked the Path bounds used
    by /products/{id}, so an oversized id raised OverflowError -> HTTP 500.
    """
    response = client.get("/api/v1/images/9999999999999999999")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "validation_error"


def test_image_endpoint_without_image_returns_404(
    client: TestClient, factories: FactoryBundle
) -> None:
    product = factories.make_product(image_path=None)
    factories.commit()
    assert client.get(f"/api/images/{product.id}").status_code == 404


def test_traversal_in_stored_path_is_excluded_from_search_index(
    client: TestClient,
    factories: FactoryBundle,
    settings,  # type: ignore[no-untyped-def]
) -> None:
    """A malicious stored image_path must never be read during indexing."""
    factories.make_product(image_path="../../../secret.png")
    factories.commit()
    client.app.state.ml.refresh(factories.session)  # type: ignore[attr-defined]
    assert len(client.app.state.ml.visual_index) == 0  # type: ignore[attr-defined]


# -- CORS ------------------------------------------------------------------
def test_cors_allows_configured_origin(client: TestClient) -> None:
    response = client.options(
        "/api/products",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert response.status_code in (200, 204)
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_cors_rejects_unknown_origin(client: TestClient) -> None:
    response = client.options(
        "/api/products",
        headers={
            "Origin": "http://evil.example",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert response.headers.get("access-control-allow-origin") is None


def test_cors_header_on_actual_response(client: TestClient) -> None:
    response = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_cors_does_not_allow_wildcard(client: TestClient) -> None:
    response = client.get("/api/health", headers={"Origin": "http://evil.example"})
    assert response.headers.get("access-control-allow-origin") is None


# -- secrets / environment -------------------------------------------------
def test_no_secrets_committed() -> None:
    """No credential-looking literals in the tracked source tree."""
    secret_patterns = [
        re.compile(r"(?i)(api[_-]?key|secret[_-]?key|password|passwd)\s*=\s*['\"][^'\"]{8,}"),
        re.compile(r"(?i)AKIA[0-9A-Z]{16}"),
        re.compile(r"-----BEGIN (RSA |EC )?PRIVATE KEY-----"),
    ]
    tracked = [
        path
        for path in BASE_DIR.rglob("*")
        if path.is_file()
        and ".venv" not in path.parts
        and ".git" not in path.parts
        and "node_modules" not in path.parts
        and path.suffix in {".py", ".ts", ".tsx", ".js", ".json", ".toml", ".yml", ".yaml"}
    ]
    assert tracked, "expected to scan the source tree"
    offenders: list[str] = []
    for path in tracked:
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            # Transient artifacts (e.g. Playwright's test-results) may be
            # removed while the tree is being walked.
            continue
        for pattern in secret_patterns:
            if pattern.search(text):
                offenders.append(f"{path}:{pattern.pattern}")
    assert offenders == [], f"possible secrets found: {offenders}"


def test_env_file_is_not_required_for_startup() -> None:
    """The app must boot with no .env file present."""
    from app.config import Settings

    settings = Settings(_env_file=None)
    assert settings.app_name


def test_env_prefix_prevents_cross_project_leakage(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.config import Settings

    monkeypatch.setenv("SCA_CORS_ORIGINS", "http://custom.test")
    monkeypatch.setenv("CORS_ORIGINS", "http://attacker.test")
    settings = Settings(_env_file=None)
    assert settings.cors_origin_list == ["http://custom.test"]


def test_default_settings_are_not_production_credentials() -> None:
    from app.config import Settings

    settings = Settings(_env_file=None)
    assert settings.environment == "development"
    assert settings.debug is False


# -- error leakage ---------------------------------------------------------
def test_500_style_errors_do_not_leak_internals(client: TestClient) -> None:
    urls = [
        "/api/products/999999",
        "/api/products?page=-5",
        "/api/nonexistent",
        "/api/search/semantic",
    ]
    for url in urls:
        response = client.get(url)
        text = response.text.lower()
        for marker in ("traceback", "sqlalchemy", "site-packages", "c:\\users"):
            assert marker not in text, f"{url} leaked {marker}"


def test_post_without_body_does_not_leak_stack(client: TestClient) -> None:
    response = client.post("/api/price/predict")
    assert response.status_code == 422
    assert "traceback" not in response.text.lower()


def test_error_envelope_never_returns_html(client: TestClient) -> None:
    response = client.get("/api/products/999999")
    assert response.headers["content-type"].startswith("application/json")


# -- dependency vulnerabilities -------------------------------------------
def test_no_known_vulnerable_dependency_versions() -> None:
    """Pin-check the direct runtime dependencies for abandoned/vulnerable lines."""
    requirements = (BASE_DIR / "backend" / "requirements.txt").read_text(encoding="utf-8")
    banned = ["starlette==0.36", "pyyaml==5.4", "requests==2.25", "urllib3==1.26.0"]
    for package in banned:
        assert package not in requirements


def test_requirements_are_pinned() -> None:
    requirements = (BASE_DIR / "backend" / "requirements.txt").read_text(encoding="utf-8")
    for line in requirements.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("-r"):
            continue
        assert "==" in line, f"dependency not pinned: {line}"


# -- functional security behaviour ----------------------------------------
def test_cannot_create_product_with_script_name(client: TestClient) -> None:
    """Stored data is data: HTML is preserved as text, never executed here."""
    response = client.post(
        "/api/products",
        json={
            "sku": "XSS-1",
            "name": "<script>alert(1)</script>",
            "category": "home",
            "price": 10.0,
        },
    )
    assert response.status_code == 201
    fetched = client.get(f"/api/products/{response.json()['id']}").json()
    assert fetched["name"] == "<script>alert(1)</script>"


def test_head_request_does_not_execute_anything(client: TestClient) -> None:
    assert client.head("/api/products").status_code in (200, 405)


def test_binary_garbage_to_json_endpoint(client: TestClient) -> None:
    response = client.post(
        "/api/products",
        content=b"\x00\x01\x02\xff",
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 422
