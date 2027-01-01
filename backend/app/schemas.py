"""Pydantic request/response schemas."""

from datetime import datetime
from typing import Any, Generic, Literal, Self, TypeVar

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

    @classmethod
    def build(cls, items: list[T], *, total: int, page: int, page_size: int) -> Self:
        """Build the envelope with ``pages`` derived from total/page_size."""
        return cls(
            items=items,
            total=total,
            page=page,
            page_size=page_size,
            pages=(total + page_size - 1) // page_size if total else 0,
        )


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
    engine: str = Field(
        description=(
            "Backend that produced the ranking: 'tfidf' | 'sentence-transformers' "
            "for semantic search; 'histogram' | 'clip' for visual search"
        )
    )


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


# ---------------------------------------------------------------------------
# Pricing simulation
# ---------------------------------------------------------------------------
class PricingSimulateRequest(BaseModel):
    """Request body for the rule-based dynamic pricing simulator."""

    product_id: int = Field(gt=0)
    scenario: str = Field(description="'hold', 'discount', 'markup' or 'custom'")
    target_change_pct: float | None = Field(
        default=None, gt=-100, le=100, description="Required for scenario='custom'"
    )
    cost_price: float | None = Field(default=None, gt=0, description="Enables the margin rule")
    min_price: float | None = Field(default=None, gt=0)
    max_price: float | None = Field(default=None, gt=0)
    max_change_pct: float | None = Field(default=None, gt=0, le=100)
    min_margin_pct: float | None = Field(default=None, ge=0)

    @field_validator("scenario")
    @classmethod
    def _strip_scenario(cls, value: str) -> str:
        value = value.strip().lower()
        if not value:
            raise ValueError("must not be blank")
        return value


class AppliedRule(BaseModel):
    """One constraint that altered the proposal (audit trail)."""

    rule: str
    before: float | None = None
    after: float | None = None
    limit_pct: float | None = None
    floor: float | None = None
    min_margin_pct: float | None = None
    min_price: float | None = None
    max_price: float | None = None


class PricingSimulateResponse(BaseModel):
    simulation_id: int
    product_id: int
    sku: str
    scenario: str
    target_change_pct: float
    current_price: float
    proposed_price: float
    change_abs: float
    change_pct: float
    margin_pct: float | None
    model_estimate: float | None = Field(
        default=None,
        description="Price-model estimate when the artifact is available, else null",
    )
    applied_rules: list[AppliedRule]
    constraints: dict[str, float]
    disclaimer: str


class PricingSimulationRead(ORMModel):
    id: int
    product_id: int
    scenario: str
    current_price: float
    proposed_price: float
    model_estimate: float | None
    constraints: dict
    created_at: datetime


class SimulationPage(Page[PricingSimulationRead]):
    pass


# ---------------------------------------------------------------------------
# Monitoring
# ---------------------------------------------------------------------------
class PipelineRunRead(ORMModel):
    id: int
    source: str
    started_at: datetime
    finished_at: datetime
    success: bool
    stage: str
    error: str | None
    quality: dict
    load_stats: dict


class PipelineRunPage(Page[PipelineRunRead]):
    pass


class PipelineStats(BaseModel):
    total_runs: int
    successful_runs: int
    failed_runs: int
    last_run_status: str | None
    last_run_finished_at: str | None


class MonitoringSummary(BaseModel):
    pipeline: PipelineStats
    price_predictions_total: int
    pricing_simulations_total: int
    models: dict[str, str]


# ---------------------------------------------------------------------------
# Benchmark reporting (Phase 2a)
# ---------------------------------------------------------------------------
class VisualBenchmarkStatus(BaseModel):
    """Status of the visual-search benchmark report on disk.

    ``report`` is the verbatim JSON written by
    ``scripts/benchmark_visual_search.py`` — this endpoint never computes,
    estimates or fabricates benchmark numbers.
    """

    status: Literal["running", "completed", "failed", "unavailable"] = Field(
        description=(
            "'completed' when a report file exists; 'running'/'failed' while the "
            "runner script markers are present; 'unavailable' when no report exists"
        )
    )
    report: dict[str, Any] | None = None
    detail: str | None = Field(
        default=None, description="Human-readable marker text or failure reason"
    )
    report_file: str | None = Field(default=None, description="Report filename, if completed")
    checked_at: str = Field(description="ISO-8601 timestamp of this status check")
