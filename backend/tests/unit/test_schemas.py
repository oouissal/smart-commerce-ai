"""Unit tests for Pydantic request/response schemas."""

import pytest
from pydantic import ValidationError

from app.schemas import (
    Page,
    PriceRequest,
    ProductCreate,
    ProductUpdate,
    SemanticSearchRequest,
)


def valid_product_payload() -> dict[str, object]:
    return {
        "sku": "ABC-1",
        "name": "Widget",
        "description": "desc",
        "category": "Electronics",
        "brand": "Acme",
        "price": 10.5,
    }


# -- ProductCreate ---------------------------------------------------------
def test_product_create_accepts_valid_payload() -> None:
    product = ProductCreate(**valid_product_payload())
    assert product.sku == "ABC-1"


def test_product_create_normalises_category_and_brand() -> None:
    product = ProductCreate(**valid_product_payload())
    assert product.category == "electronics"
    assert product.brand == "acme"


def test_product_create_strips_whitespace() -> None:
    payload = valid_product_payload()
    payload["name"] = "  Widget  "
    product = ProductCreate(**payload)
    assert product.name == "Widget"


@pytest.mark.parametrize("price", [0, -1, -0.01])
def test_product_create_rejects_non_positive_price(price: float) -> None:
    payload = valid_product_payload()
    payload["price"] = price
    with pytest.raises(ValidationError):
        ProductCreate(**payload)


def test_product_create_rejects_missing_required_fields() -> None:
    with pytest.raises(ValidationError):
        ProductCreate(sku="X")  # type: ignore[call-arg]


def test_product_create_rejects_blank_name() -> None:
    payload = valid_product_payload()
    payload["name"] = "   "
    with pytest.raises(ValidationError):
        ProductCreate(**payload)


@pytest.mark.parametrize("rating", [-0.1, 5.1])
def test_product_create_rejects_out_of_range_rating(rating: float) -> None:
    payload = valid_product_payload()
    payload["rating"] = rating
    with pytest.raises(ValidationError):
        ProductCreate(**payload)


@pytest.mark.parametrize("sku", ["bad sku", "slash/here", "semi;colon", ""])
def test_product_create_rejects_unsafe_skus(sku: str) -> None:
    """SKU pattern blocks quotes, spaces and separators used in injections."""
    payload = valid_product_payload()
    payload["sku"] = sku
    with pytest.raises(ValidationError):
        ProductCreate(**payload)


def test_product_create_rejects_negative_num_reviews() -> None:
    payload = valid_product_payload()
    payload["num_reviews"] = -5
    with pytest.raises(ValidationError):
        ProductCreate(**payload)


# -- ProductUpdate ---------------------------------------------------------
def test_product_update_allows_partial_payload() -> None:
    update = ProductUpdate(price=12.0)
    assert update.model_dump(exclude_unset=True) == {"price": 12.0}


def test_product_update_rejects_invalid_price() -> None:
    with pytest.raises(ValidationError):
        ProductUpdate(price=0)


def test_product_update_normalises_category() -> None:
    update = ProductUpdate(category="  Home ")
    assert update.category == "home"


def test_product_update_explicit_nulls_mean_no_change() -> None:
    """Explicit nulls are kept as "unset" semantics by the update layer.

    The repository skips ``None`` values, so sending ``{"price": null}``
    cannot wipe a non-nullable column.
    """
    update = ProductUpdate(name=None, price=None)
    changes = update.model_dump(exclude_unset=True)
    assert changes == {"name": None, "price": None}
    applied = {k: v for k, v in changes.items() if v is not None}
    assert applied == {}


# -- SemanticSearchRequest ------------------------------------------------
def test_semantic_search_requires_non_blank_query() -> None:
    with pytest.raises(ValidationError):
        SemanticSearchRequest(query="   ")


def test_semantic_search_accepts_long_query_up_to_limit() -> None:
    request = SemanticSearchRequest(query="a" * 5000)
    assert len(request.query) == 5000


def test_semantic_search_rejects_over_long_query() -> None:
    with pytest.raises(ValidationError):
        SemanticSearchRequest(query="a" * 5001)


@pytest.mark.parametrize("limit", [0, -1, 101])
def test_semantic_search_rejects_bad_limits(limit: int) -> None:
    with pytest.raises(ValidationError):
        SemanticSearchRequest(query="ok", limit=limit)


def test_semantic_search_rejects_negative_price_filter() -> None:
    with pytest.raises(ValidationError):
        SemanticSearchRequest(query="ok", min_price=-5)


# -- PriceRequest ----------------------------------------------------------
def test_price_request_defaults_are_valid() -> None:
    request = PriceRequest(category="electronics")
    assert request.rating == 3.0
    assert request.weight_kg == 1.0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("rating", -1),
        ("rating", 5.5),
        ("num_reviews", -1),
        ("weight_kg", 0),
        ("warranty_months", -1),
    ],
)
def test_price_request_rejects_invalid_values(field: str, value: float) -> None:
    with pytest.raises(ValidationError):
        PriceRequest(category="electronics", **{field: value})  # type: ignore[arg-type]


def test_price_request_rejects_blank_category() -> None:
    with pytest.raises(ValidationError):
        PriceRequest(category="   ")


def test_price_request_normalises_category() -> None:
    assert PriceRequest(category=" Electronics ").category == "electronics"


# -- Page ------------------------------------------------------------------
def test_page_is_generic_and_serialisable() -> None:
    page: Page[int] = Page(items=[1, 2], total=10, page=2, page_size=2, pages=5)
    assert page.model_dump()["pages"] == 5
    assert page.items == [1, 2]
