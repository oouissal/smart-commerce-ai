"""Application-level ML service registry.

Holds the process-wide visual index, semantic embedder, recommender and price
predictor. Indexes are rebuilt lazily whenever the catalogue or interaction
data changes (``mark_dirty``), so API responses always reflect the database.
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.ml.price_model import PricePredictor
from app.ml.recommender import Recommendation, Recommender
from app.ml.text_embeddings import TextEmbedder, build_documents
from app.ml.vector_index import VectorIndex
from app.models import Interaction, Product


class MLRegistry:
    """Mutable cache of derived ML structures."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._dirty = True
        self._fingerprint_cache: tuple[int, int, str] | None = None
        self._visual_index: VectorIndex = VectorIndex()
        self._text_embedder: TextEmbedder | None = None
        self._text_products: list[Product] = []
        self._recommender: Recommender | None = None
        self._predictor: PricePredictor | None = None
        self._predictor_loaded = False

    # -- lifecycle ---------------------------------------------------------
    def mark_dirty(self) -> None:
        """Invalidate derived structures (called after data mutations)."""
        self._dirty = True

    @staticmethod
    def _fingerprint(session: Session) -> tuple[int, int, str]:
        """Cheap aggregate signature of the data the ML cache is built from."""
        from sqlalchemy import func, select

        products = int(session.execute(select(func.count(Product.id))).scalar() or 0)
        interactions = int(session.execute(select(func.count(Interaction.id))).scalar() or 0)
        latest = session.execute(select(func.max(Product.updated_at))).scalar()
        return (products, interactions, str(latest))

    def ensure_fresh(self, session: Session) -> None:
        """Rebuild derived structures when stale.

        Checks both an explicit :meth:`mark_dirty` flag and a database
        fingerprint, so data written outside the API (ETL pipeline, scripts)
        is picked up without requiring an explicit refresh.
        """
        if not self._dirty and self._fingerprint(session) == self._fingerprint_cache:
            return
        self.refresh(session)

    def refresh(self, session: Session) -> None:
        """Rebuild all derived structures from the database."""
        products = list(session.scalars(select(Product).order_by(Product.id)).all())
        interactions = list(session.scalars(select(Interaction)).all())

        # Visual index: only products that actually have an image file.
        # Paths are resolved through safe_image_path so a malicious stored
        # value (e.g. "../../etc/passwd") can never be read.
        from app.errors import ValidationError
        from app.ml.image_features import embed_image
        from app.security import safe_image_path

        index = VectorIndex()
        for product in products:
            if not product.image_path:
                continue
            try:
                image_path = safe_image_path(self.settings.images_dir, product.image_path)
            except ValidationError:
                continue
            if not image_path.is_file():
                continue
            index.add(product.id, embed_image(image_path))
        self._visual_index = index

        # Semantic index over the current catalogue.
        self._text_embedder = TextEmbedder(build_documents(products))
        self._text_products = products

        # Recommender over eligible products and interactions.
        product_ids = [p.id for p in products]
        triples = [(i.user_id, i.product_id, i.weight) for i in interactions]
        self._recommender = Recommender(product_ids, triples)

        self._dirty = False
        self._fingerprint_cache = self._fingerprint(session)

    # -- accessors ---------------------------------------------------------
    @property
    def visual_index(self) -> VectorIndex:
        return self._visual_index

    @property
    def text_embedder(self) -> TextEmbedder | None:
        return self._text_embedder

    @property
    def text_products(self) -> list[Product]:
        return list(self._text_products)

    @property
    def recommender(self) -> Recommender | None:
        return self._recommender

    # -- price model -------------------------------------------------------
    @property
    def predictor(self) -> PricePredictor:
        """Lazily load the price predictor (first access may raise)."""
        if self._predictor is None:
            self._predictor = PricePredictor(
                self.settings.price_model_path,
                min_price=self.settings.min_predicted_price,
                max_price=self.settings.max_predicted_price,
            )
        if not self._predictor_loaded:
            self._predictor.load()
            self._predictor_loaded = True
        return self._predictor

    @property
    def predictor_available(self) -> bool:
        """True when the price artifact exists on disk."""
        return self.settings.price_model_path.is_file()

    def recommend(
        self, user_id: int | None, limit: int, exclude: set[int] | None = None
    ) -> list[Recommendation]:
        if self._recommender is None:
            return []
        return self._recommender.recommend(user_id, limit, exclude=exclude)

    def reset(self) -> None:
        """Drop everything (used by tests)."""
        self.mark_dirty()
        self._fingerprint_cache = None
        self._visual_index = VectorIndex()
        self._text_embedder = None
        self._text_products = []
        self._recommender = None
        self._predictor = None
        self._predictor_loaded = False
