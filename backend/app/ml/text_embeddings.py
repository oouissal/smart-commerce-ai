"""Semantic (text) embeddings built on TF-IDF.

Deterministic and dependency-light: the vectoriser is fitted on the current
catalogue so queries can be compared against products with plain cosine
similarity. Unseen query terms simply contribute zero weight, which is the
documented behaviour for unknown products.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from sklearn.feature_extraction.text import TfidfVectorizer

from app.errors import ValidationError

Vector = NDArray[np.float64]

_TOKEN_RE = re.compile(r"[a-z0-9]+")
MAX_QUERY_CHARS = 5000


class EmptyCorpusError(ValidationError):
    """Raised when there is no catalogue text to embed against."""


def preprocess(text: str, *, max_chars: int = MAX_QUERY_CHARS) -> str:
    """Lower-case, strip accents-free tokenise and truncate ``text``."""
    normalised = text[:max_chars].lower()
    tokens = _TOKEN_RE.findall(normalised)
    return " ".join(tokens)


class TextEmbedder:
    """TF-IDF embedder fitted over a document corpus."""

    def __init__(self, documents: list[str]) -> None:
        cleaned = [preprocess(doc) for doc in documents]
        self._documents = cleaned
        if not cleaned or all(not doc for doc in cleaned):
            self._vectoriser: TfidfVectorizer | None = None
            self._matrix: NDArray[np.float64] | None = None
        else:
            self._vectoriser = TfidfVectorizer(
                token_pattern=r"(?u)\b\w+\b",
                lowercase=False,  # already normalised by preprocess()
                min_df=1,
            )
            matrix = self._vectoriser.fit_transform(cleaned)
            self._matrix = matrix.toarray().astype(np.float64)

    @property
    def fitted(self) -> bool:
        return self._vectoriser is not None

    @property
    def dimension(self) -> int | None:
        if self._vectoriser is None:
            return None
        return len(self._vectoriser.vocabulary_)

    def encode(self, text: str) -> Vector:
        """Embed ``text`` into the fitted TF-IDF space."""
        if self._vectoriser is None:
            return np.zeros(1, dtype=np.float64)
        cleaned = preprocess(text)
        if not cleaned:
            return np.zeros(self.dimension or 1, dtype=np.float64)
        vector = self._vectoriser.transform([cleaned]).toarray().astype(np.float64)[0]
        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector = vector / norm
        return vector

    def similarity(self, text: str) -> Vector:
        """Cosine similarity between ``text`` and every corpus document.

        Documents are already L2-normalised by TF-IDF, so a normalised query
        vector dotted with the matrix yields cosine similarity directly.
        """
        if self._matrix is None:
            return np.zeros(0, dtype=np.float64)
        query = self.encode(text)
        scores = self._matrix @ query
        # Numerical guard: keep values strictly inside [-1, 1].
        return np.clip(scores, -1.0, 1.0)


def build_documents(products: Sequence[object]) -> list[str]:
    """Concatenate searchable text fields of each product."""
    docs: list[str] = []
    for product in products:
        name = getattr(product, "name", "")
        description = getattr(product, "description", "")
        category = getattr(product, "category", "")
        brand = getattr(product, "brand", "")
        docs.append(f"{name} {category} {brand} {description}")
    return docs
