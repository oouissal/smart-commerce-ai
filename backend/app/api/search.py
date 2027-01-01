"""Semantic and visual search endpoints."""

from fastapi import APIRouter, File, Form, UploadFile, status

from app.config import get_settings
from app.deps import DBSession, FreshRegistry
from app.errors import (
    PayloadTooLargeError,
    UnsupportedMediaError,
    error_responses,
)
from app.ml.text_embeddings import TextEmbedder, build_documents, preprocess
from app.repositories import ProductRepository
from app.schemas import ProductRead, ScoredProduct, SearchResponse, SemanticSearchRequest
from app.security import is_allowed_mime, validate_image_upload

router = APIRouter(
    prefix="/search",
    tags=["search"],
    responses=error_responses(401, 413, 415, 422, 429, 500),
)

#: Semantic engine reported in ``SearchResponse.engine``. Phase 2b adds the
#: sentence-transformers backend alongside it.
ENGINE_TFIDF = "tfidf"


def _scored(product: object, score: float) -> ScoredProduct:
    return ScoredProduct(product=ProductRead.model_validate(product), score=score)


@router.post("/semantic", response_model=SearchResponse)
def semantic_search(
    payload: SemanticSearchRequest,
    session: DBSession,
) -> SearchResponse:
    """Rank products by TF-IDF cosine similarity to the query text.

    Behaviour contract:
    * relational filters (category/price) narrow the candidate set first;
    * the *entire* filtered set is ranked (no pagination cap);
    * a query with no term overlap with the catalogue returns zero results;
    * ties break by ascending product id, so ranking is reproducible;
    * ``engine`` names the backend that produced the ranking.
    """
    repo = ProductRepository(session)

    filtered = repo.list_matching(
        category=payload.category,
        min_price=payload.min_price,
        max_price=payload.max_price,
    )
    if not filtered:
        return SearchResponse(query=payload.query, results=[], count=0, engine=ENGINE_TFIDF)

    if not preprocess(payload.query):
        return SearchResponse(query=payload.query, results=[], count=0, engine=ENGINE_TFIDF)

    # Rank only within the filtered candidate set so filters are respected.
    candidate_embedder = TextEmbedder(build_documents(filtered))
    if not candidate_embedder.fitted:
        return SearchResponse(query=payload.query, results=[], count=0, engine=ENGINE_TFIDF)

    scores = candidate_embedder.similarity(payload.query)
    if scores.size == 0 or float(scores.max()) <= 0.0:
        # Documented behaviour: no term overlap -> no results, never noise.
        return SearchResponse(query=payload.query, results=[], count=0, engine=ENGINE_TFIDF)

    order = sorted(
        range(len(filtered)),
        key=lambda i: (-float(scores[i]), filtered[i].id),
    )
    results = [_scored(filtered[i], float(scores[i])) for i in order if float(scores[i]) > 0.0][
        : payload.limit
    ]
    return SearchResponse(
        query=payload.query, results=results, count=len(results), engine=ENGINE_TFIDF
    )


@router.post("/visual", response_model=SearchResponse, status_code=status.HTTP_200_OK)
def visual_search(
    session: DBSession,
    registry: FreshRegistry,
    file: UploadFile = File(...),
    limit: int = Form(10, ge=1, le=100),
) -> SearchResponse:
    """Find visually similar products for an uploaded image.

    Deliberately a *sync* endpoint: image decoding and embedding are
    CPU-bound, so FastAPI runs this in its threadpool instead of blocking
    the event loop (which ``async def`` would do).

    The query is embedded with the *same* encoder that built the registry
    index (``histogram`` or ``clip``, reported in ``engine``), so query and
    catalogue vectors are always dimension-compatible.
    """
    settings = get_settings()
    payload = file.file.read()

    if len(payload) > settings.max_upload_bytes:
        raise PayloadTooLargeError(
            f"File exceeds the {settings.max_upload_bytes} byte limit",
            details={"size": len(payload), "limit": settings.max_upload_bytes},
        )

    filename = file.filename or ""
    suffix = validate_image_upload(
        payload,
        filename,
        max_bytes=settings.max_upload_bytes,
        allowed_extensions=settings.extension_list,
    )
    if file.content_type and not is_allowed_mime(file.content_type, suffix):
        raise UnsupportedMediaError(
            f"Content type '{file.content_type}' does not match extension '{suffix}'"
        )

    query_vector = registry.encode_visual(payload)

    query_label = filename or "upload"
    if len(registry.visual_index) == 0:
        return SearchResponse(
            query=query_label, results=[], count=0, engine=registry.visual_backend
        )

    matches = registry.visual_index.search(query_vector, k=limit)
    if not matches:
        return SearchResponse(
            query=query_label, results=[], count=0, engine=registry.visual_backend
        )

    product_map = {p.id: p for p in ProductRepository(session).all()}
    results = [
        _scored(product_map[product_id], score)
        for product_id, score in matches
        if product_id in product_map
    ]
    return SearchResponse(
        query=query_label,
        results=results,
        count=len(results),
        engine=registry.visual_backend,
    )
