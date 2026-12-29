"""Pydantic request/response schemas."""

from datetime import datetime
from typing import Generic, TypeVar

from pydantic import BaseModel, ConfigDict, Field, field_validator

T = TypeVar("T")


class ORMModel(BaseModel):
    """Base schema that reads attributes from ORM objects."""

    model_config = ConfigDict(from_attributes=True)


# ---------------------------------------------------------------------------
# Products
# ---------------------------------------------------------------------------
class ProductBase(BaseModel):
    sku: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9._-]+$")
    name: str = Field(min_length=1, max_length=255)
    description: str = Field(default="", max_length=10_000)
    category: str = Field(min_length=1, max_length=100)
    brand: str = Field(default="generic", min_length=1, max_length=100)
    price: float = Field(gt=0, le=1_000_000)
    rating: float = Field(default=0.0, ge=0, le=5)
    num_reviews: int = Field(default=0, ge=0)
    weight_kg: float = Field(default=1.0, gt=0, le=10_000)
    warranty_months: int = Field(default=0, ge=0, le=120)
    image_path: str | None = Field(default=None, max_length=512)

    @field_validator("sku", "name")
    @classmethod
    def _strip(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value

    @field_validator("category", "brand")
    @classmethod
    def _normalise(cls, value: str) -> str:
        value = value.strip().lower()
        if not value:
            raise ValueError("must not be blank")
        return value


class ProductCreate(ProductBase):
    pass


class ProductUpdate(BaseModel):
    """Partial product update; every field is optional."""

    sku: str | None = Field(default=None, min_length=1, max_length=64)
    name: str | None = Field(default=None, min_length=1, max_length=255)
    description: str | None = Field(default=None, max_length=10_000)
    category: str | None = Field(default=None, min_length=1, max_length=100)
    brand: str | None = Field(default=None, min_length=1, max_length=100)
    price: float | None = Field(default=None, gt=0, le=1_000_000)
    rating: float | None = Field(default=None, ge=0, le=5)
    num_reviews: int | None = Field(default=None, ge=0)
    weight_kg: float | None = Field(default=None, gt=0, le=10_000)
    warranty_months: int | None = Field(default=None, ge=0, le=120)
    image_path: str | None = None

    @field_validator("sku", "name")
    @classmethod
    def _strip(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value

    @field_validator("category", "brand")
    @classmethod
    def _normalise(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip().lower()
        if not value:
            raise ValueError("must not be blank")
        return value


class ProductRead(ORMModel):
    id: int
    sku: str
    name: str
    description: str
    category: str
    brand: str
    price: float
    rating: float
    num_reviews: int
    weight_kg: float
    warranty_months: int
    image_path: str | None
    created_at: datetime
    updated_at: datetime


class Page(BaseModel, Generic[T]):
    """Standard pagination envelope."""

    items: list[T]
    total: int
    page: int
    page_size: int
    pages: int


class ProductPage(Page[ProductRead]):
    pass


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------
class ScoredProduct(BaseModel):
    product: ProductRead
    score: float = Field(ge=-1, le=1, description="Cosine similarity in [-1, 1]")


class SemanticSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=5_000)
    category: str | None = Field(default=None, max_length=100)
    min_price: float | None = Field(default=None, ge=0)
    max_price: float | None = Field(default=None, ge=0)
    limit: int = Field(default=10, ge=1, le=100)

    @field_validator("query")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("query must not be blank")
        return value


class SearchResponse(BaseModel):
    query: str
    results: list[ScoredProduct]
    count: int


# ---------------------------------------------------------------------------
# Recommendations
# ---------------------------------------------------------------------------
class RecommendationResponse(BaseModel):
    user_id: int | None
    strategy: str = Field(description="'collaborative' or 'cold_start'")
    results: list[ScoredProduct]
    count: int


# ---------------------------------------------------------------------------
# Price prediction
# ---------------------------------------------------------------------------
class PriceRequest(BaseModel):
    category: str = Field(min_length=1, max_length=100)
    brand: str = Field(default="generic", min_length=1, max_length=100)
    rating: float = Field(default=3.0, ge=0, le=5)
    num_reviews: int = Field(default=0, ge=0)
    weight_kg: float = Field(default=1.0, gt=0, le=10_000)
    warranty_months: int = Field(default=0, ge=0, le=120)

    @field_validator("category", "brand")
    @classmethod
    def _strip(cls, value: str) -> str:
        value = value.strip().lower()
        if not value:
            raise ValueError("must not be blank")
        return value


class PriceResponse(BaseModel):
    predicted_price: float
    currency: str = "USD"
    model_version: str
    constraints: dict[str, float]


# ---------------------------------------------------------------------------
# Analytics
# ---------------------------------------------------------------------------
class CategoryBreakdown(BaseModel):
    category: str
    count: int
    average_price: float


class AnalyticsSummary(BaseModel):
    total_products: int
    total_users: int
    total_interactions: int
    average_price: float
    min_price: float
    max_price: float
    category_breakdown: list[CategoryBreakdown]
    top_products: list[ProductRead]
