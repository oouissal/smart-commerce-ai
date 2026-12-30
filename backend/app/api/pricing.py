"""Dynamic pricing simulation endpoints.

Rule-based and fully transparent: every response reports the constraints that
altered the proposal. No revenue optimisation is claimed — the platform has
no demand or transaction data (see ``app/pricing_simulator.py``).
"""

import logging

from fastapi import APIRouter, Header, Query

from app.config import get_settings
from app.deps import DBSession, Registry
from app.errors import error_responses
from app.idempotency import normalise_key, payload_hash, replay_or_none, store_or_replay
from app.models import Product
from app.pricing_simulator import PricingConstraints, simulate_price
from app.repositories import (
    PricePredictionRepository,
    PricingSimulationRepository,
    ProductRepository,
)
from app.schemas import (
    AppliedRule,
    PricingSimulateRequest,
    PricingSimulateResponse,
    PricingSimulationRead,
    SimulationPage,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/pricing",
    tags=["pricing"],
    responses=error_responses(401, 404, 409, 422, 429, 500, 503),
)

DISCLAIMER = (
    "Rule-based simulation with explicit constraints. This is not a revenue "
    "optimisation and not a demand forecast: the platform has no transaction "
    "or conversion data."
)

#: Upper bound for paginated simulation listings (from SCA_MAX_PAGE_SIZE).
MAX_PAGE_SIZE = get_settings().max_page_size

#: Stable endpoint label for idempotency records (independent of mount path).
ENDPOINT = "pricing.simulate"


def _model_estimate(registry: Registry, product: Product) -> float | None:
    """Best-effort price-model estimate; None when the artifact is unavailable.

    The estimate is optional enrichment — a failure here is logged with its
    traceback and reported as ``model_estimate: null`` rather than failing the
    simulation, and never replaced with a fabricated value.
    """
    if not registry.predictor_available:
        return None
    features = {
        "category": product.category,
        "brand": product.brand,
        "rating": product.rating,
        "num_reviews": product.num_reviews,
        "weight_kg": product.weight_kg,
        "warranty_months": product.warranty_months,
    }
    try:
        return float(registry.predictor.predict(features))
    except Exception:
        logger.exception("Price model estimate failed for product %s", product.id)
        return None


@router.post("/simulate", response_model=PricingSimulateResponse)
def simulate(
    payload: PricingSimulateRequest,
    session: DBSession,
    registry: Registry,
    idempotency_key: str | None = Header(None, alias="Idempotency-Key"),
) -> PricingSimulateResponse:
    """Simulate a price change for a product under configurable constraints.

    With an ``Idempotency-Key`` header, retries replay the first stored
    response instead of writing a second simulation record; reusing the key
    with a different payload is HTTP 409.
    """
    key = normalise_key(idempotency_key)
    digest = payload_hash(payload)
    replayed = replay_or_none(session, key, ENDPOINT, digest)
    if replayed is not None:
        return PricingSimulateResponse.model_validate(replayed.response_body)

    settings = get_settings()
    product = ProductRepository(session).get(payload.product_id)

    constraints = PricingConstraints(
        min_price=payload.min_price
        if payload.min_price is not None
        else settings.pricing_min_price,
        max_price=payload.max_price
        if payload.max_price is not None
        else settings.pricing_max_price,
        max_change_pct=(
            payload.max_change_pct
            if payload.max_change_pct is not None
            else settings.pricing_max_change_pct
        ),
        min_margin_pct=(
            payload.min_margin_pct
            if payload.min_margin_pct is not None
            else settings.pricing_min_margin_pct
        ),
    )

    result = simulate_price(
        product.price,
        payload.scenario,
        target_change_pct=payload.target_change_pct,
        cost_price=payload.cost_price,
        constraints=constraints,
    )
    estimate = _model_estimate(registry, product)

    # Persist the audit trail (the API owns this transaction).
    if estimate is not None:
        PricePredictionRepository(session).record(
            product_id=product.id,
            input_features={
                "category": product.category,
                "brand": product.brand,
                "rating": product.rating,
                "num_reviews": product.num_reviews,
                "weight_kg": product.weight_kg,
                "warranty_months": product.warranty_months,
            },
            predicted_price=estimate,
            model_version=str(registry.predictor.metadata.get("model_version", "unknown")),
        )
    simulation = PricingSimulationRepository(session).record(
        product_id=product.id,
        scenario=result.scenario,
        current_price=result.current_price,
        proposed_price=result.proposed_price,
        model_estimate=estimate,
        constraints={
            "min_price": constraints.min_price,
            "max_price": constraints.max_price,
            "max_change_pct": constraints.max_change_pct,
            "min_margin_pct": constraints.min_margin_pct,
            "cost_price": payload.cost_price,
        },
    )
    # Transaction is committed by the get_db dependency after the response.

    response = PricingSimulateResponse(
        simulation_id=simulation.id,
        product_id=product.id,
        sku=product.sku,
        scenario=result.scenario,
        target_change_pct=result.target_change_pct,
        current_price=result.current_price,
        proposed_price=result.proposed_price,
        change_abs=round(result.change_abs, 2),
        change_pct=round(result.change_pct, 2),
        margin_pct=result.margin_pct,
        model_estimate=estimate,
        applied_rules=[AppliedRule(**rule) for rule in result.applied_rules],
        constraints={
            "min_price": constraints.min_price,
            "max_price": constraints.max_price,
            "max_change_pct": constraints.max_change_pct,
            "min_margin_pct": constraints.min_margin_pct,
        },
        disclaimer=DISCLAIMER,
    )
    raced = store_or_replay(session, key=key, endpoint=ENDPOINT, digest=digest, response=response)
    return raced if raced is not None else response


@router.get("/simulations", response_model=SimulationPage)
def list_simulations(
    session: DBSession,
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=MAX_PAGE_SIZE),
) -> SimulationPage:
    """Persisted pricing simulations, newest first."""
    simulations, total = PricingSimulationRepository(session).page(page, page_size)
    items = [PricingSimulationRead.model_validate(simulation) for simulation in simulations]
    return SimulationPage.build(items, total=total, page=page, page_size=page_size)
