"""Price prediction endpoint."""

import logging

from fastapi import APIRouter, Header

from app.deps import DBSession, FreshRegistry
from app.errors import ServiceUnavailableError, ValidationError, error_responses
from app.idempotency import normalise_key, payload_hash, replay_or_none, store_or_replay
from app.repositories import PricePredictionRepository
from app.schemas import PriceRequest, PriceResponse

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/price",
    tags=["price"],
    responses=error_responses(401, 409, 422, 429, 500, 503),
)

#: Stable endpoint label for idempotency records (independent of mount path).
ENDPOINT = "price.predict"


@router.post("/predict", response_model=PriceResponse)
def predict_price(
    payload: PriceRequest,
    registry: FreshRegistry,
    session: DBSession,
    idempotency_key: str | None = Header(None, alias="Idempotency-Key"),
) -> PriceResponse:
    """Predict a product price from its attributes.

    Guarantees:
    * the model artifact must be loaded (otherwise HTTP 503);
    * the returned value is always finite and inside the documented
      business range ``[min_predicted_price, max_predicted_price]``;
    * unseen categories/brands are handled by the encoder.
    * every served prediction is persisted for monitoring (attributes only,
      no product linkage).
    * an optional ``Idempotency-Key`` header makes retries safe: the first
      request stores its response, repeats replay it without writing a new
      prediction, and reusing the key with a different payload is HTTP 409.
    """
    key = normalise_key(idempotency_key)
    digest = payload_hash(payload)
    replayed = replay_or_none(session, key, ENDPOINT, digest)
    if replayed is not None:
        return PriceResponse.model_validate(replayed.response_body)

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

    response = PriceResponse(
        predicted_price=predicted,
        model_version=str(metadata.get("model_version", "unknown")),
        constraints={
            "min_predicted_price": registry.settings.min_predicted_price,
            "max_predicted_price": registry.settings.max_predicted_price,
        },
    )
    raced = store_or_replay(session, key=key, endpoint=ENDPOINT, digest=digest, response=response)
    return raced if raced is not None else response
