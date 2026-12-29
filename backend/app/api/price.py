"""Price prediction endpoint."""

import logging

from fastapi import APIRouter

from app.deps import DBSession, FreshRegistry
from app.errors import ServiceUnavailableError, ValidationError
from app.repositories import PricePredictionRepository
from app.schemas import PriceRequest, PriceResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/price", tags=["price"])


@router.post("/predict", response_model=PriceResponse)
def predict_price(
    payload: PriceRequest, registry: FreshRegistry, session: DBSession
) -> PriceResponse:
    """Predict a product price from its attributes.

    Guarantees:
    * the model artifact must be loaded (otherwise HTTP 503);
    * the returned value is always finite and inside the documented
      business range ``[min_predicted_price, max_predicted_price]``;
    * unseen categories/brands are handled by the encoder.
    * every served prediction is persisted for monitoring (attributes only,
      no product linkage).
    """
    try:
        predicted = registry.predictor.predict(payload.model_dump())
    except ServiceUnavailableError:
        raise
    except ValueError as exc:
        raise ValidationError(str(exc)) from exc

    metadata = registry.predictor.metadata
    PricePredictionRepository(session).record(
        product_id=None,
        input_features=payload.model_dump(),
        predicted_price=predicted,
        model_version=str(metadata.get("model_version", "unknown")),
    )
    session.commit()

    return PriceResponse(
        predicted_price=predicted,
        model_version=str(metadata.get("model_version", "unknown")),
        constraints={
            "min_predicted_price": registry.settings.min_predicted_price,
            "max_predicted_price": registry.settings.max_predicted_price,
        },
    )
