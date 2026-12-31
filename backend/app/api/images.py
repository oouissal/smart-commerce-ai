"""Static product image serving with path-traversal protection."""

from fastapi import APIRouter, HTTPException, Path
from fastapi.responses import FileResponse

from app.config import get_settings
from app.deps import DBSession
from app.errors import ValidationError, error_responses
from app.repositories import ProductRepository
from app.security import MAX_SQLITE_INT, safe_image_path

router = APIRouter(
    prefix="/images",
    tags=["images"],
    responses=error_responses(400, 401, 404, 422, 429, 500),
)


@router.get("/{product_id}")
def product_image(
    session: DBSession,
    product_id: int = Path(ge=-(MAX_SQLITE_INT - 1), le=MAX_SQLITE_INT),
) -> FileResponse:
    """Serve the stored image of a product.

    The path is resolved through :func:`app.security.safe_image_path`, which
    rejects absolute paths and ``..`` traversal attempts.
    """
    product = ProductRepository(session).get(product_id)
    if not product.image_path:
        raise HTTPException(status_code=404, detail="Product has no image")

    settings = get_settings()
    try:
        target = safe_image_path(settings.images_dir, product.image_path)
    except ValidationError:
        raise HTTPException(status_code=400, detail="Invalid stored image path") from None
    if not target.is_file():
        raise HTTPException(status_code=404, detail="Image file not found")
    return FileResponse(target)
