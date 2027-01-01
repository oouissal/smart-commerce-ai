"""Tests for the pluggable image encoders (Phase 2a).

Covers the deterministic histogram backend, the selection policy in
``build_image_encoder`` (explicit vs ``auto`` with fallback), the
content-addressed embedding cache, and — when the optional ML extras and
cached weights are present — a real CLIP forward pass on CPU.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pytest

from app.config import Settings
from app.ml.image_encoder import (
    CachedImageEncoder,
    HistogramEncoder,
    ImageEncoder,
    build_image_encoder,
    clip_available,
)
from app.ml.image_features import EMBEDDING_DIM, embed_image
from app.ml.synthetic import make_image_bytes


def _settings(tmp_path: Path, **overrides: object) -> Settings:
    return Settings(
        artifacts_dir=tmp_path / "artifacts",
        images_dir=tmp_path / "images",
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        _env_file=None,
        **overrides,  # type: ignore[arg-type]
    )


# -- histogram backend -----------------------------------------------------
def test_histogram_encoder_contract() -> None:
    encoder = HistogramEncoder()
    assert encoder.name == "histogram"
    assert encoder.dim == EMBEDDING_DIM
    assert encoder.key == "histogram"

    payload = make_image_bytes("home", "lumen", variant=1)
    vector = encoder.encode(payload)
    assert vector.shape == (EMBEDDING_DIM,)
    assert float(np.linalg.norm(vector)) == pytest.approx(1.0, abs=1e-9)
    # Deterministic and identical to the underlying extractor.
    np.testing.assert_array_equal(vector, embed_image(payload))
    np.testing.assert_array_equal(vector, encoder.encode(payload))


def test_histogram_encode_many_matches_single_encodes() -> None:
    encoder = HistogramEncoder()
    payloads = [
        make_image_bytes("home", "lumen", variant=0),
        make_image_bytes("electronics", "acme", variant=2),
    ]
    matrix = encoder.encode_many(payloads)
    assert matrix.shape == (2, EMBEDDING_DIM)
    np.testing.assert_allclose(matrix[0], encoder.encode(payloads[0]))
    np.testing.assert_allclose(matrix[1], encoder.encode(payloads[1]))
    assert encoder.encode_many([]).shape == (0, EMBEDDING_DIM)


# -- selection policy ------------------------------------------------------
def test_explicit_histogram_never_touches_optional_deps(tmp_path: Path) -> None:
    encoder = build_image_encoder(_settings(tmp_path, image_backend="histogram"))
    assert isinstance(encoder, HistogramEncoder)


def test_explicit_clip_fails_loudly_without_dependencies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("app.ml.image_encoder.clip_available", lambda: False)
    with pytest.raises(RuntimeError, match="requirements-ml.txt"):
        build_image_encoder(_settings(tmp_path, image_backend="clip"))


def test_auto_falls_back_without_dependencies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("app.ml.image_encoder.clip_available", lambda: False)
    encoder = build_image_encoder(_settings(tmp_path, image_backend="auto"))
    assert isinstance(encoder, HistogramEncoder)


def test_auto_falls_back_when_clip_load_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr("app.ml.image_encoder.clip_available", lambda: True)

    def explode(*_args: object, **_kwargs: object) -> object:
        raise OSError("no network and weights not cached")

    monkeypatch.setattr("app.ml.image_encoder.get_clip_encoder", explode)
    with caplog.at_level(logging.WARNING, logger="app.ml.encoder"):
        encoder = build_image_encoder(_settings(tmp_path, image_backend="auto"))
    assert isinstance(encoder, HistogramEncoder)
    assert any("falling back" in record.getMessage() for record in caplog.records)


def test_create_app_fails_fast_for_unavailable_clip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An explicit but unavailable backend must fail at startup, not per request."""
    from app.main import create_app

    monkeypatch.setattr("app.ml.image_encoder.clip_available", lambda: False)
    settings = Settings(
        artifacts_dir=tmp_path / "artifacts",
        images_dir=tmp_path / "images",
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        image_backend="clip",
        _env_file=None,
    )
    with pytest.raises(RuntimeError, match="requirements-ml.txt"):
        create_app(settings)


# -- content-addressed cache ----------------------------------------------
class CountingEncoder(ImageEncoder):
    """Deterministic fake encoder that counts how often it actually runs."""

    name = "fake"
    dim = 4
    key = "fake"

    def __init__(self) -> None:
        self.calls = 0

    def encode(self, source: bytes | str | Path) -> np.ndarray:
        self.calls += 1
        payload = source if isinstance(source, bytes | bytearray) else Path(source).read_bytes()
        seed = float(payload[0]) if payload else 0.0
        vector = np.array([seed + 1.0, 1.0, 0.0, 0.0])
        return vector / np.linalg.norm(vector)


def test_cache_reuses_vectors_for_identical_bytes(tmp_path: Path) -> None:
    inner = CountingEncoder()
    encoder = CachedImageEncoder(inner, tmp_path / "cache")
    payload = make_image_bytes("home", "lumen", variant=0)

    first = encoder.encode(payload)
    second = encoder.encode(bytes(payload))

    assert inner.calls == 1, "identical bytes must be encoded exactly once"
    np.testing.assert_array_equal(first, second)
    cached_files = list((tmp_path / "cache" / "fake").glob("*.npy"))
    assert len(cached_files) == 1


def test_cache_recomputes_when_bytes_change(tmp_path: Path) -> None:
    inner = CountingEncoder()
    encoder = CachedImageEncoder(inner, tmp_path / "cache")
    encoder.encode(make_image_bytes("home", "lumen", variant=0))
    encoder.encode(make_image_bytes("home", "lumen", variant=1))
    assert inner.calls == 2


def test_cache_ignores_corrupt_entries(tmp_path: Path) -> None:
    inner = CountingEncoder()
    encoder = CachedImageEncoder(inner, tmp_path / "cache")
    payload = make_image_bytes("home", "lumen", variant=0)

    import hashlib

    digest = hashlib.sha256(payload).hexdigest()
    cache_file = tmp_path / "cache" / "fake" / f"{digest}.npy"
    cache_file.write_bytes(b"not a numpy file")

    vector = encoder.encode(payload)
    assert inner.calls == 1, "corrupt cache must trigger a recompute"
    assert vector.shape == (inner.dim,)
    # The rewritten entry must be valid now.
    np.testing.assert_array_equal(np.load(cache_file), vector)


def test_cache_is_distinguishing_between_encoders(tmp_path: Path) -> None:
    """The same bytes under different encoder keys must not share a vector."""
    inner = CountingEncoder()
    payload = make_image_bytes("home", "lumen", variant=0)
    CachedImageEncoder(inner, tmp_path / "a").encode(payload)
    other = CountingEncoder()
    other.key = "other"
    CachedImageEncoder(other, tmp_path / "a").encode(payload)
    assert inner.calls == 1 and other.calls == 1
    assert (tmp_path / "a" / "fake").is_dir()
    assert (tmp_path / "a" / "other").is_dir()


# -- real CLIP (skipped unless the optional extras and weights are present) --
@pytest.mark.skipif(not clip_available(), reason="optional ML extras not installed")
def test_clip_encoder_real_forward_pass() -> None:
    from app.ml.image_encoder import ClipEncoder

    try:
        encoder = ClipEncoder("openai/clip-vit-base-patch32", local_files_only=True)
    except Exception as exc:
        pytest.skip(f"CLIP weights not cached locally: {type(exc).__name__}")

    home = make_image_bytes("home", "lumen", variant=0)
    home_variant = make_image_bytes("home", "lumen", variant=1)
    electronics = make_image_bytes("electronics", "acme", variant=0)

    a = encoder.encode(home)
    b = encoder.encode(home_variant)
    c = encoder.encode(electronics)

    assert encoder.name == "clip"
    assert a.shape == (encoder.dim,) and encoder.dim == 512
    assert float(np.linalg.norm(a)) == pytest.approx(1.0, abs=1e-6)
    # Deterministic on the same input.
    np.testing.assert_allclose(a, encoder.encode(home), atol=1e-6)
    # Genuine signal: two renderings of the same product must be closer
    # than a product from a different category.
    same = float(a @ b)
    different = float(a @ c)
    assert same > different, f"expected {same=} > {different=}"
