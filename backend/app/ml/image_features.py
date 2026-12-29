"""Deterministic visual embeddings for images.

The extractor is intentionally lightweight and fully deterministic so tests
and demos do not require downloading pretrained weights:

* colour histogram over R/G/B (``COLOUR_BINS`` bins per channel)
* gradient-orientation histogram (``GRADIENT_BINS`` bins)

Both blocks are L2-normalised, concatenated and L2-normalised again, giving a
unit vector of length ``EMBEDDING_DIM`` suitable for cosine similarity.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image, UnidentifiedImageError

from app.errors import InvalidImageError

IMAGE_SIZE = 128
COLOUR_BINS = 16
GRADIENT_BINS = 16
EMBEDDING_DIM = COLOUR_BINS * 3 + GRADIENT_BINS  # 64

Vector = NDArray[np.float64]


def load_image(source: bytes | str | Path) -> Image.Image:
    """Decode ``source`` into an RGB Pillow image.

    Raises :class:`InvalidImageError` for corrupt or unsupported payloads.
    """
    try:
        if isinstance(source, bytes | bytearray):
            image = Image.open(io.BytesIO(bytes(source)))
            image.load()
        else:
            image = Image.open(Path(source))
            image.load()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError("File is not a valid image") from exc
    return image.convert("RGB")


def _l2_normalize(vector: NDArray[np.float64]) -> Vector:
    array = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(array))
    if norm == 0.0 or not np.isfinite(norm):
        return np.zeros_like(array, dtype=np.float64)
    return np.asarray(array / norm, dtype=np.float64)


def _colour_histogram(image: Image.Image) -> NDArray[np.float64]:
    array = np.asarray(image, dtype=np.float64) / 255.0
    blocks = []
    for channel in range(3):
        hist, _ = np.histogram(array[:, :, channel], bins=COLOUR_BINS, range=(0.0, 1.0))
        blocks.append(hist.astype(np.float64))
    return _l2_normalize(np.concatenate(blocks))


def _gradient_histogram(image: Image.Image) -> NDArray[np.float64]:
    gray = np.asarray(image.convert("L"), dtype=np.float64) / 255.0
    gy, gx = np.gradient(gray)
    magnitude = np.sqrt(gx * gx + gy * gy)
    orientation = (np.degrees(np.arctan2(gy, gx)) + 180.0) % 180.0  # [0, 180)
    hist, _ = np.histogram(
        orientation.ravel(),
        bins=GRADIENT_BINS,
        range=(0.0, 180.0),
        weights=magnitude.ravel(),
    )
    return _l2_normalize(hist.astype(np.float64))


def embed_image(source: bytes | str | Path) -> Vector:
    """Compute the deterministic embedding for an image.

    Returns a unit-length float64 vector of length :data:`EMBEDDING_DIM`.
    """
    image = load_image(source)
    if image.size != (IMAGE_SIZE, IMAGE_SIZE):
        image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    features = np.concatenate([_colour_histogram(image), _gradient_histogram(image)])
    vector = _l2_normalize(features.astype(np.float64))
    if vector.shape != (EMBEDDING_DIM,):  # defensive invariant
        raise InvalidImageError("Embedding produced an unexpected shape")
    if not np.all(np.isfinite(vector)):
        raise InvalidImageError("Embedding contains non-finite values")
    return vector


def validate_upload(
    payload: bytes, filename: str, *, max_bytes: int, allowed_ext: list[str]
) -> str:
    """Validate an uploaded file and return its normalised extension.

    Delegates to :mod:`app.security` so upload rules are defined in exactly
    one place.
    """
    from app.security import validate_image_upload

    return validate_image_upload(
        payload, filename, max_bytes=max_bytes, allowed_extensions=allowed_ext
    )


__all__ = [
    "COLOUR_BINS",
    "EMBEDDING_DIM",
    "GRADIENT_BINS",
    "IMAGE_SIZE",
    "InvalidImageError",
    "embed_image",
    "load_image",
    "validate_upload",
]
