"""Pluggable image encoders for visual search (Phase 2a).

Two interchangeable backends produce L2-normalised unit vectors:

* :class:`HistogramEncoder` — the original deterministic colour/gradient
  histogram (64-dim). Needs no dependencies or weights; always available.
* :class:`ClipEncoder` — CLIP ViT-B/32 image embeddings (512-dim) from
  ``transformers``, running **CPU-only** (no CUDA is assumed). Model weights
  are downloaded once from the HuggingFace Hub and then served from cache.

:class:`CachedImageEncoder` wraps any encoder with a content-addressed
(SHA-256) on-disk cache so rebuilding the visual index re-encodes only
images whose bytes actually changed.

:func:`build_image_encoder` applies the configured policy:

``histogram``  always the deterministic fallback;
``clip``       CLIP, raising a clear error when unavailable (never silent);
``auto``       CLIP when its dependencies and weights load, otherwise the
               fallback with a logged warning (the default).

Load results (success *and* failure) are memoised process-wide, so a broken
model configuration is attempted exactly once instead of on every rebuild.
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from app.config import Settings, get_settings
from app.ml.image_features import EMBEDDING_DIM, embed_image, load_image

if TYPE_CHECKING:  # pragma: no cover - typing only
    from PIL import Image

logger = logging.getLogger("app.ml.encoder")

Vector = NDArray[np.float64]

#: Batch size for CLIP encoding. Bounded so peak memory stays low on the
#: 16 GB target machine (64 images x 224x224 float32 ~= 38 MB of inputs).
CLIP_BATCH_SIZE = 64


class ImageEncoder(ABC):
    """Uniform interface implemented by every visual embedding backend."""

    #: Short identifier surfaced to API clients in ``SearchResponse.engine``.
    name: str
    #: Dimensionality of produced vectors (also the index dimension).
    dim: int
    #: Stable cache namespace (must distinguish model variants).
    key: str

    @abstractmethod
    def encode(self, source: bytes | str | Path) -> Vector:
        """Return a unit-length float64 vector for one image."""

    def encode_many(self, sources: list[bytes | str | Path]) -> NDArray[np.float64]:
        """Encode a list of images as an ``(n, dim)`` matrix."""
        if not sources:
            return np.zeros((0, self.dim), dtype=np.float64)
        return np.stack([self.encode(source) for source in sources])


class HistogramEncoder(ImageEncoder):
    """Original deterministic colour/gradient histogram (always available)."""

    name = "histogram"
    dim = EMBEDDING_DIM
    key = "histogram"

    def encode(self, source: bytes | str | Path) -> Vector:
        return embed_image(source)


def _normalise(vector: NDArray[np.float32] | NDArray[np.float64]) -> Vector:
    array = np.asarray(vector, dtype=np.float64).ravel()
    norm = float(np.linalg.norm(array))
    if norm == 0.0 or not np.isfinite(norm):
        raise ValueError("CLIP produced a zero or non-finite embedding")
    return np.asarray(array / norm, dtype=np.float64)


def _image_embeds(output: Any) -> Any:
    """Extract the projected image embedding across transformers versions.

    transformers >= 5 returns ``BaseModelOutputWithPooling`` with the
    projection already applied to ``pooler_output``; 4.x returns the
    embedding tensor directly. Both paths yield the same (batch, 512) tensor.
    """
    pooled = getattr(output, "pooler_output", None)
    return pooled if pooled is not None else output


def clip_available() -> bool:
    """True when the optional CLIP dependencies are importable."""
    import importlib.util

    return (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("transformers") is not None
    )


class ClipEncoder(ImageEncoder):
    """CLIP ViT-B/32 image encoder (CPU-only, lazily loaded singleton weights).

    Loading happens once per model name (see :func:`get_clip_encoder`); each
    :meth:`encode` call runs a no-grad forward pass on CPU.
    """

    name = "clip"
    key: str  # set in __init__ from the model name

    def __init__(
        self, model_name: str, num_threads: int = 0, *, local_files_only: bool = False
    ) -> None:
        import torch
        from transformers import CLIPModel, CLIPProcessor

        if num_threads > 0:
            torch.set_num_threads(num_threads)
        self.model_name = model_name
        self.key = f"clip-{_safe_name(model_name)}"
        self._torch = torch
        self._processor = CLIPProcessor.from_pretrained(
            model_name, local_files_only=local_files_only
        )
        self._model = CLIPModel.from_pretrained(model_name, local_files_only=local_files_only)
        self._model.eval()
        projection = self._model.config.projection_dim
        if projection is None:
            raise RuntimeError(f"model '{model_name}' exposes no projection_dim; not a CLIP model?")
        self.dim = int(projection)

    def _features(self, images: list[Image.Image]) -> Any:
        """Run the CLIP image tower; returns a torch tensor (CPU, no grad)."""
        inputs = self._processor(images=images, return_tensors="pt")
        with self._torch.inference_mode():
            features = self._model.get_image_features(**inputs)
        return _image_embeds(features)

    def encode(self, source: bytes | str | Path) -> Vector:
        image = load_image(source)  # raises InvalidImageError on bad input
        features = self._features([image])
        return _normalise(features.squeeze(0).numpy())

    def encode_many(self, sources: list[bytes | str | Path]) -> NDArray[np.float64]:
        if not sources:
            return np.zeros((0, self.dim), dtype=np.float64)
        vectors: list[Vector] = []
        for start in range(0, len(sources), CLIP_BATCH_SIZE):
            chunk = sources[start : start + CLIP_BATCH_SIZE]
            images = [load_image(source) for source in chunk]
            features = self._features(images).numpy().astype(np.float64)
            norms = np.linalg.norm(features, axis=1, keepdims=True)
            if np.any(norms == 0.0) or not np.all(np.isfinite(norms)):
                raise ValueError("CLIP produced a zero or non-finite embedding")
            vectors.append(features / norms)
        return np.concatenate(vectors, axis=0)


def _safe_name(model_name: str) -> str:
    """Filesystem-safe fragment of a Hub model id."""
    return model_name.replace("/", "--").replace(" ", "_")


# -- process-wide load memoisation ----------------------------------------
_load_lock = threading.Lock()
_clip_memo: dict[str, ClipEncoder] = {}
_clip_failures: dict[str, BaseException] = {}


def get_clip_encoder(model_name: str, num_threads: int = 0) -> ClipEncoder:
    """Return the shared :class:`ClipEncoder`, loading weights at most once.

    Both success and failure are memoised: a machine without the weights (or
    without network access) pays the failed-attempt cost exactly once per
    process instead of once per index rebuild.
    """
    with _load_lock:
        if model_name in _clip_memo:
            return _clip_memo[model_name]
        if model_name in _clip_failures:
            raise _clip_failures[model_name]
        try:
            encoder = ClipEncoder(model_name, num_threads)
        except BaseException as exc:
            _clip_failures[model_name] = exc
            raise
        _clip_memo[model_name] = encoder
        return encoder


class CachedImageEncoder(ImageEncoder):
    """Content-addressed disk cache in front of another encoder.

    The cache key is the SHA-256 of the image bytes plus the inner encoder's
    :attr:`key`, so changing model or image content can never reuse a stale
    vector. Writes are atomic (temp file + ``os.replace``) so concurrent
    rebuilds cannot observe a half-written array.
    """

    def __init__(self, inner: ImageEncoder, cache_dir: Path) -> None:
        self.inner = inner
        self.name = inner.name
        self.dim = inner.dim
        self.key = inner.key
        self.cache_dir = Path(cache_dir) / inner.key
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _payload(source: bytes | str | Path) -> bytes:
        if isinstance(source, bytes | bytearray):
            return bytes(source)
        return Path(source).read_bytes()

    def encode(self, source: bytes | str | Path) -> Vector:
        payload = self._payload(source)
        digest = hashlib.sha256(payload).hexdigest()
        path = self.cache_dir / f"{digest}.npy"
        if path.is_file():
            try:
                cached = np.load(path)
            except (OSError, ValueError):
                cached = np.zeros(0)
            if cached.shape == (self.dim,) and np.all(np.isfinite(cached)):
                return np.asarray(cached, dtype=np.float64)
        vector = self.inner.encode(source)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as handle:
            np.save(handle, vector)
        os.replace(tmp, path)
        return vector

    def encode_many(self, sources: list[bytes | str | Path]) -> NDArray[np.float64]:
        # Per-item encoding: cache hits skip the model entirely.
        return super().encode_many(sources)


def build_image_encoder(settings: Settings | None = None) -> ImageEncoder:
    """Construct the encoder selected by ``settings.image_backend``.

    ``auto`` degrades gracefully (fallback + warning); explicit backends
    raise :class:`RuntimeError` with an actionable message when unavailable.
    """
    settings = settings or get_settings()
    mode = settings.image_backend

    if mode == "histogram":
        encoder: ImageEncoder = HistogramEncoder()
    elif mode == "clip":
        if not clip_available():
            raise RuntimeError(
                "SCA_IMAGE_BACKEND=clip requires the optional ML dependencies; "
                "install them with: pip install -r requirements-ml.txt"
            )
        encoder = get_clip_encoder(settings.clip_model_name, settings.ml_torch_num_threads)
    else:  # auto
        if not clip_available():
            logger.info(
                "image backend 'auto': optional ML dependencies not installed; "
                "using the deterministic histogram encoder"
            )
            encoder = HistogramEncoder()
        else:
            try:
                encoder = get_clip_encoder(settings.clip_model_name, settings.ml_torch_num_threads)
            except Exception as exc:
                logger.warning(
                    "image backend 'auto': CLIP unavailable (%s: %s); "
                    "falling back to the deterministic histogram encoder",
                    type(exc).__name__,
                    exc,
                )
                encoder = HistogramEncoder()

    if encoder.name == "histogram":
        return encoder
    return CachedImageEncoder(encoder, settings.image_embedding_cache_dir)


__all__ = [
    "CLIP_BATCH_SIZE",
    "CachedImageEncoder",
    "ClipEncoder",
    "HistogramEncoder",
    "ImageEncoder",
    "build_image_encoder",
    "clip_available",
    "get_clip_encoder",
]
