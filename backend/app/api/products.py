"""Product management endpoints."""

from fastapi import APIRouter, Path, Query, status

from app.config import get_settings
from app.deps import DBSession, FreshRegistry
from app.errors import AppError, NotFoundError, ValidationError
from app.repositories import ProductRepository
from app.schemas import Page, ProductCreate, ProductRead, ProductUpdate

router = APIRouter(prefix="/api/products", tags=["products"])

#: SQLite INTEGER is a signed 64-bit value; larger path params would raise
#: OverflowError (HTTP 500) inside the driver, so ids are bounded here.
MAX_SQLITE_INT = 2**63 - 1


class DuplicateSkuError(AppError):
    status_code = 409
    code = "duplicate_sku"


def _page_params(page: int, page_size: int, sort: str) -> tuple[int, int, str]:
    settings = get_settings()
    if page < 1:
        raise ValidationError("page must be >= 1")
    if page_size < 1:
        raise ValidationError("page_size must be >= 1")
    allowed_sorts = {"id", "price", "-price", "name", "-name", "rating"}
    if sort not in allowed_sorts:
        raise ValidationError(
            f"sort must be one of {sorted(allowed_sorts)}", details={"sort": sort}
        )
    return page, min(page_size, settings.max_page_size), sort


@router.get("", response_model=Page[ProductRead])
def list_products(
    session: DBSession,
    page: int = Query(1, ge=1),
    page_size: int = Query(get_settings().default_page_size, ge=1, le=100),
    category: str | None = Query(None, max_length=100),
    brand: str | None = Query(None, max_length=100),
    min_price: float | None = Query(None, ge=0),
    max_price: float | None = Query(None, ge=0),
    search: str | None = Query(None, max_length=255),
    sort: str = Query("id"),
) -> Page[ProductRead]:
    """List products with filtering, sorting and pagination."""
    page, page_size, sort = _page_params(page, page_size, sort)
    if min_price is not None and max_price is not None and min_price > max_price:
        raise ValidationError("min_price must be <= max_price")

    repo = ProductRepository(session)
    items, total = repo.list_page(
        page=page,
        page_size=page_size,
        category=category,
        brand=brand,
        min_price=min_price,
        max_price=max_price,
        search=search,
        sort=sort,
    )
    pages = (total + page_size - 1) // page_size
    return Page[ProductRead](
        items=[ProductRead.model_validate(p) for p in items],
        total=total,
        page=page,
        page_size=page_size,
        pages=pages,
    )


@router.get("/categories", response_model=list[str])
def list_categories(session: DBSession) -> list[str]:
    """Distinct product categories."""
    return ProductRepository(session).categories()


@router.get("/{product_id}", response_model=ProductRead)
def get_product(
    session: DBSession,
    product_id: int = Path(ge=-(MAX_SQLITE_INT - 1), le=MAX_SQLITE_INT),
) -> ProductRead:
    """Retrieve a single product by id."""
    product = ProductRepository(session).get(product_id)
    return ProductRead.model_validate(product)
    product = ProductRepository(session).get(product_id)
    return ProductRead.model_validate(product)


@router.post("", response_model=ProductRead, status_code=status.HTTP_201_CREATED)
def create_product(
    payload: ProductCreate,
    session: DBSession,
    registry: FreshRegistry,
) -> ProductRead:
    """Create a product. SKU must be unique."""
    repo = ProductRepository(session)
    if repo.get_by_sku(payload.sku) is not None:
        raise DuplicateSkuError(f"SKU '{payload.sku}' already exists")
    product = repo.create(**payload.model_dump())
    session.commit()
    registry.mark_dirty()
    return ProductRead.model_validate(product)


@router.put("/{product_id}", response_model=ProductRead)
def update_product(
    session: DBSession,
    registry: FreshRegistry,
    payload: ProductUpdate,
    product_id: int = Path(ge=-(MAX_SQLITE_INT - 1), le=MAX_SQLITE_INT),
) -> ProductRead:
    """Partially update a product."""
    repo = ProductRepository(session)
    product = repo.get(product_id)
    changes = payload.model_dump(exclude_unset=True)
    if not changes:
        raise ValidationError("No fields provided for update")
    if "sku" in changes and changes["sku"] != product.sku:
        existing = repo.get_by_sku(str(changes["sku"]))
        if existing is not None and existing.id != product_id:
            raise DuplicateSkuError(f"SKU '{changes['sku']}' already exists")
    repo.update(product, changes)
    session.commit()
    registry.mark_dirty()
    return ProductRead.model_validate(product)


@router.delete("/{product_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_product(
    session: DBSession,
    registry: FreshRegistry,
    product_id: int = Path(ge=-(MAX_SQLITE_INT - 1), le=MAX_SQLITE_INT),
) -> None:
    """Delete a product and its interactions."""
    repo = ProductRepository(session)
    product = repo.get(product_id)
    repo.delete(product)
    session.commit()
    registry.mark_dirty()


def ensure_exists(session: DBSession, product_id: int) -> None:
    """Raise :class:`NotFoundError` unless the product exists."""
    if not ProductRepository(session).exists(product_id):
        raise NotFoundError(f"Product {product_id} not found")
