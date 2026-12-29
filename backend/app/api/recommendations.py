"""Recommendation endpoints."""

from fastapi import APIRouter, Path, Query

from app.deps import DBSession, FreshRegistry
from app.errors import NotFoundError, ValidationError
from app.ml.recommender import STRATEGY_COLD_START
from app.repositories import ProductRepository, UserRepository
from app.schemas import ProductRead, RecommendationResponse, ScoredProduct

router = APIRouter(prefix="/api/recommendations", tags=["recommendations"])

#: Keep path ids inside the signed 64-bit range honoured by SQLite.
MAX_SQLITE_INT = 2**63 - 1


def _build(
    session: DBSession,
    registry: FreshRegistry,
    user_id: int | None,
    limit: int,
) -> RecommendationResponse:
    if limit < 1:
        raise ValidationError("limit must be >= 1")

    repo = ProductRepository(session)
    products = {p.id: p for p in repo.all()}
    if not products:
        return RecommendationResponse(
            user_id=user_id, strategy=STRATEGY_COLD_START, results=[], count=0
        )

    known_user = user_id is None or UserRepository(session).get(user_id) is not None
    recommendations = registry.recommend(user_id if known_user else None, limit, exclude=set())

    results: list[ScoredProduct] = []
    seen: set[int] = set()
    for rec in recommendations:
        if rec.product_id in seen:  # duplicate elimination
            continue
        product = products.get(rec.product_id)
        if product is None:  # pragma: no cover - index/DB consistency
            continue
        seen.add(rec.product_id)
        results.append(ScoredProduct(product=ProductRead.model_validate(product), score=rec.score))
        if len(results) >= limit:
            break

    strategy = recommendations[0].strategy if recommendations else STRATEGY_COLD_START

    return RecommendationResponse(
        user_id=user_id, strategy=strategy, results=results, count=len(results)
    )


@router.get("", response_model=RecommendationResponse)
def recommendations_for_visitor(
    session: DBSession,
    registry: FreshRegistry,
    limit: int = Query(10, ge=1, le=100),
) -> RecommendationResponse:
    """Cold-start recommendations for a visitor without a user id."""
    return _build(session, registry, None, limit)


@router.get("/{user_id}", response_model=RecommendationResponse)
def recommendations_for_user(
    session: DBSession,
    registry: FreshRegistry,
    user_id: int = Path(ge=1, le=MAX_SQLITE_INT),
    limit: int = Query(10, ge=1, le=100),
) -> RecommendationResponse:
    """Recommendations for a specific user (cold start when unknown)."""
    return _build(session, registry, user_id, limit)


def ensure_user_exists(session: DBSession, user_id: int) -> None:
    """Raise :class:`NotFoundError` unless the user exists."""
    if UserRepository(session).get(user_id) is None:
        raise NotFoundError(f"User {user_id} not found")
