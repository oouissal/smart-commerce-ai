"""Analytics endpoints for the dashboard."""

from fastapi import APIRouter, Query

from app.deps import DBSession
from app.errors import error_responses
from app.repositories import AnalyticsRepository
from app.schemas import AnalyticsSummary, CategoryBreakdown, ProductRead

router = APIRouter(
    prefix="/analytics",
    tags=["analytics"],
    responses=error_responses(401, 422, 429, 500),
)


@router.get("/summary", response_model=AnalyticsSummary)
def analytics_summary(
    session: DBSession,
    top_limit: int = Query(5, ge=1, le=50),
) -> AnalyticsSummary:
    """Aggregate statistics used by the dashboard."""
    analytics = AnalyticsRepository(session)
    counts = analytics.counts()
    prices = analytics.price_stats()
    breakdown = [
        CategoryBreakdown(category=cat, count=cnt, average_price=round(avg, 2))
        for cat, cnt, avg in analytics.category_breakdown()
    ]
    # SQL-side ranking: identical ordering to the documented contract
    # (-rating, -num_reviews, id) without loading the whole table.
    top = analytics.top_products(top_limit)

    return AnalyticsSummary(
        total_products=counts["products"],
        total_users=counts["users"],
        total_interactions=counts["interactions"],
        average_price=round(prices["average"], 2),
        min_price=round(prices["min"], 2),
        max_price=round(prices["max"], 2),
        category_breakdown=breakdown,
        top_products=[ProductRead.model_validate(p) for p in top],
    )
