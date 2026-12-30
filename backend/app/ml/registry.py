"""Application-level ML service registry.

Holds the process-wide visual index, semantic embedder, recommender and price
predictor. Indexes are rebuilt lazily whenever the catalogue or interaction
data changes (``mark_dirty``), so API responses always reflect the database.

Concurrency model (Phase B hardening):

* derived structures live in one immutable :class:`_Snapshot` that is swapped
  in atomically after a complete rebuild — readers never observe a torn
  cache (e.g. a new visual index paired with an old recommender);
* rebuilds and predictor loading serialise on a re-entrant lock, so two
  requests can never build concurrently;
* the DB fingerprint is captured *before* reading the data it describes, so a
  write landing mid-rebuild can never pin a newer fingerprint onto older data;
* an optional TTL (``registry_fingerprint_ttl_seconds``) skips the fingerprint
  round-trip between requests; ``0`` re-checks every request (tests).
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.errors import ValidationError
from app.ml.image_features import embed_image
from app.ml.price_model import PricePredictor
from app.ml.recommender import Recommendation, Recommender
from app.ml.text_embeddings import TextEmbedder, build_documents
from app.ml.vector_index import VectorIndex
from app.models import Interaction, Product
from app.security import safe_image_path


@dataclass(frozen=True)
class _Snapshot:
    """Immutable set of derived structures plus the fingerprint they match."""

    visual_index: VectorIndex
    text_embedder: TextEmbedder | None
    text_products: tuple[Product, ...]
    recommender: Recommender | None
    fingerprint: tuple[int, int, str] | None


def _empty_snapshot() -> _Snapshot:
    return _Snapshot(
        visual_index=VectorIndex(),
        text_embedder=None,
        text_products=(),
        recommender=None,
        fingerprint=None,
    )


class MLRegistry:
    """Thread-safe cache of derived ML structures."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._lock = threading.RLock()
        self._dirty = True
        self._fingerprint_checked_at: float | None = None
        self._snapshot: _Snapshot = _empty_snapshot()
        self._predictor: PricePredictor | None = None

    # -- lifecycle ---------------------------------------------------------
    def mark_dirty(self) -> None:
        """Invalidate derived structures (called after data mutations)."""
        with self._lock:
            self._dirty = True
            self._fingerprint_checked_at = None

    @staticmethod
    def _fingerprint(session: Session) -> tuple[int, int, str]:
        """Cheap aggregate signature of the data the ML cache is built from."""
        products = int(session.execute(select(func.count(Product.id))).scalar() or 0)
        interactions = int(session.execute(select(func.count(Interaction.id))).scalar() or 0)
        latest = session.execute(select(func.max(Product.updated_at))).scalar()
        return (products, interactions, str(latest))

    def ensure_fresh(self, session: Session) -> None:
        """Rebuild derived structures when stale.

        Checks both an explicit :meth:`mark_dirty` flag and a database
        fingerprint, so data written outside the API (ETL pipeline, scripts)
        is picked up without requiring an explicit refresh. The fingerprint
        round-trip may be skipped for ``registry_fingerprint_ttl_seconds``.
        """
        ttl = self.settings.registry_fingerprint_ttl_seconds
        with self._lock:
            if not self._dirty:
                now = time.monotonic()
                checked = self._fingerprint_checked_at
                if ttl > 0 and checked is not None and (now - checked) < ttl:
                    return  # fresh enough: skip the DB round-trip
                current = self._fingerprint(session)
                self._fingerprint_checked_at = now
                if current == self._snapshot.fingerprint:
                    return
            self._refresh_locked(session)

    def refresh(self, session: Session) -> None:
        """Rebuild all derived structures from the database (thread-safe)."""
        with self._lock:
            self._refresh_locked(session)

    def _refresh_locked(self, session: Session) -> None:
        # Capture the fingerprint BEFORE reading: if a write lands between the
        # fingerprint and the reads, the cached fingerprint stays older than
        # the data and the next check detects the mismatch. Capturing after
        # the reads could pin a *newer* fingerprint onto *older* data, which
        # would then be treated as fresh indefinitely.
        fingerprint = self._fingerprint(session)
        products = list(session.scalars(select(Product).order_by(Product.id)).all())
        interactions = list(session.scalars(select(Interaction)).all())

        # Visual index: only products that actually have an image file.
        # Paths are resolved through safe_image_path so a malicious stored
        # value (e.g. "../../etc/passwd") can never be read.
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

        # Semantic index over the current catalogue.
        text_embedder = TextEmbedder(build_documents(products))

        # Recommender over eligible products and interactions.
        product_ids = [p.id for p in products]
        triples = [(i.user_id, i.product_id, i.weight) for i in interactions]
        recommender = Recommender(product_ids, triples)

        # Atomic swap: readers see either the old complete snapshot or the
        # new one, never a partially built combination.
        self._snapshot = _Snapshot(
            visual_index=index,
            text_embedder=text_embedder,
            text_products=tuple(products),
            recommender=recommender,
            fingerprint=fingerprint,
        )
        self._dirty = False
        self._fingerprint_checked_at = time.monotonic()

    # -- accessors ---------------------------------------------------------
    @property
    def visual_index(self) -> VectorIndex:
        return self._snapshot.visual_index

    @property
    def text_embedder(self) -> TextEmbedder | None:
        return self._snapshot.text_embedder

    @property
    def text_products(self) -> list[Product]:
        return list(self._snapshot.text_products)

    @property
    def recommender(self) -> Recommender | None:
        return self._snapshot.recommender

    # -- price model -------------------------------------------------------
    @property
    def predictor(self) -> PricePredictor:
        """Lazily load the price predictor (first access may raise).

        Construction and load happen under the lock and the instance is only
        stored after a successful load, so a failed load is retried on the
        next access and no caller ever sees a half-loaded predictor.
        """
        with self._lock:
            if self._predictor is None:
                predictor = PricePredictor(
                    self.settings.price_model_path,
                    min_price=self.settings.min_predicted_price,
                    max_price=self.settings.max_predicted_price,
                )
                predictor.load()
                self._predictor = predictor
            return self._predictor

    @property
    def predictor_available(self) -> bool:
        """True when the price artifact exists on disk."""
        return self.settings.price_model_path.is_file()

    def recommend(
        self, user_id: int | None, limit: int, exclude: set[int] | None = None
    ) -> list[Recommendation]:
        recommender = self._snapshot.recommender
        if recommender is None:
            return []
        return recommender.recommend(user_id, limit, exclude=exclude)

    def reset(self) -> None:
        """Drop everything (used by tests)."""
        with self._lock:
            self._dirty = True
            self._fingerprint_checked_at = None
            self._snapshot = _empty_snapshot()
            self._predictor = None
