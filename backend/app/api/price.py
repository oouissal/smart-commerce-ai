"""Price prediction endpoint."""

from fastapi import APIRouter

from app.deps import FreshRegistry
from app.errors import ServiceUnavailableError, ValidationError
from app.schemas import PriceRequest, PriceResponse

router = APIRouter(prefix="/api/price", tags=["price"])


@router.post("/predict", response_model=PriceResponse)
def predict_price(payload: PriceRequest, registry: FreshRegistry) -> PriceResponse:
    """Predict a product price from its attributes.

    Guarantees:
    * the model artifact must be loaded (otherwise HTTP 503);
    * the returned value is always finite and inside the documented
      business range ``[min_predicted_price, max_predicted_price]``;
    * unseen categories/brands are handled by the encoder.
    """
    try:
        predicted = registry.predictor.predict(payload.model_dump())
    except ServiceUnavailableError:
        raise
    except ValueError as exc:
        raise ValidationError(str(exc)) from exc

    metadata = registry.predictor.metadata
    return PriceResponse(
        predicted_price=predicted,
        model_version=str(metadata.get("model_version", "unknown")),
        constraints={
            "min_predicted_price": registry.settings.min_predicted_price,
            "max_predicted_price": registry.settings.max_predicted_price,
        },
    )
