"""Deterministic synthetic image generation for seeding and tests.

Images are generated from (category, brand, variant) with no randomness, so
the same inputs always produce byte-identical PNGs. Products of the same
category share a background hue, which gives the visual search index a
genuine, reproducible similarity structure to rank.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from app.ml.price_model import BRANDS, CATEGORIES

IMAGE_PX = 128

CATEGORY_HUES: dict[str, tuple[int, int, int]] = {
    "electronics": (30, 60, 170),
    "fashion": (200, 40, 80),
    "home": (235, 185, 60),
    "sports": (40, 160, 90),
    "beauty": (230, 120, 180),
    "toys": (250, 140, 40),
    "books": (120, 80, 45),
    "grocery": (95, 165, 65),
}

_BRAND_TINTS = [
    (-30, -20, 40),
    (25, 10, -30),
    (-15, 25, 20),
    (10, -25, 35),
    (0, 0, 0),
    (35, 35, -20),
]


def _clamp(value: float) -> int:
    return int(max(0, min(255, round(value))))


def make_product_image(category: str, brand: str = "generic", variant: int = 0) -> Image.Image:
    """Render a deterministic product image for ``category``/``brand``."""
    base = CATEGORY_HUES.get(category.lower(), (128, 128, 128))
    tint = _BRAND_TINTS[BRANDS.index(brand) % len(_BRAND_TINTS)] if brand in BRANDS else (0, 0, 0)

    image = Image.new("RGB", (IMAGE_PX, IMAGE_PX), base)
    draw = ImageDraw.Draw(image)

    shape_colour = tuple(_clamp(base[i] + tint[i] + 60) for i in range(3))
    offset = 8 + (variant % 4) * 6

    if variant % 2 == 0:
        draw.ellipse(
            [offset, offset, IMAGE_PX - offset, IMAGE_PX - offset],
            fill=shape_colour,
        )
    else:
        draw.rectangle(
            [offset, offset, IMAGE_PX - offset, IMAGE_PX - offset],
            fill=shape_colour,
        )

    # A small marker whose position depends only on the variant, keeping the
    # gradient-orientation histogram stable for identical inputs.
    marker = tuple(_clamp(base[i] - 50) for i in range(3))
    x = 16 + (variant % 5) * 20
    draw.rectangle([x, 100, x + 12, 116], fill=marker)
    return image


def make_image_bytes(category: str, brand: str = "generic", variant: int = 0) -> bytes:
    """PNG bytes for :func:`make_product_image`."""
    buffer = io.BytesIO()
    make_product_image(category, brand, variant).save(buffer, format="PNG")
    return buffer.getvalue()


def write_product_image(
    target: Path, category: str, brand: str = "generic", variant: int = 0
) -> Path:
    """Render and save a product image, returning the written path."""
    target.parent.mkdir(parents=True, exist_ok=True)
    make_product_image(category, brand, variant).save(target, format="PNG")
    return target


def deterministic_noise(seed: int, size: tuple[int, int] = (IMAGE_PX, IMAGE_PX)) -> Image.Image:
    """Deterministic noise image (used to prove dissimilar uploads rank low)."""
    rng = np.random.default_rng(seed)
    array = rng.integers(0, 256, size=(size[1], size[0], 3), dtype=np.uint8)
    return Image.fromarray(array, mode="RGB")


def all_categories() -> list[str]:
    return list(CATEGORIES)
