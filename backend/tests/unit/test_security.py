"""Unit tests for upload validation and path safety helpers."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from PIL import Image

from app.errors import (
    InvalidImageError,
    PayloadTooLargeError,
    UnsupportedMediaError,
    ValidationError,
)
from app.security import (
    is_allowed_mime,
    safe_image_path,
    validate_image_upload,
    validate_pagination,
)

ALLOWED = [".jpg", ".jpeg", ".png", ".webp"]
LIMIT = 100_000


def png_bytes(
    width: int = 8, height: int = 8, colour: tuple[int, int, int] = (200, 30, 30)
) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), colour).save(buffer, format="PNG")
    return buffer.getvalue()


def jpeg_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (10, 120, 200)).save(buffer, format="JPEG")
    return buffer.getvalue()


def webp_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (8, 8), (10, 120, 200)).save(buffer, format="WEBP")
    return buffer.getvalue()


# -- happy path ------------------------------------------------------------
def test_valid_png_accepted() -> None:
    assert (
        validate_image_upload(png_bytes(), "a.png", max_bytes=LIMIT, allowed_extensions=ALLOWED)
        == ".png"
    )


def test_valid_jpeg_accepted() -> None:
    assert (
        validate_image_upload(jpeg_bytes(), "a.jpg", max_bytes=LIMIT, allowed_extensions=ALLOWED)
        == ".jpg"
    )


def test_valid_webp_accepted() -> None:
    assert (
        validate_image_upload(webp_bytes(), "a.webp", max_bytes=LIMIT, allowed_extensions=ALLOWED)
        == ".webp"
    )


def test_extension_is_case_insensitive() -> None:
    assert (
        validate_image_upload(png_bytes(), "IMAGE.PNG", max_bytes=LIMIT, allowed_extensions=ALLOWED)
        == ".png"
    )


# -- rejections ------------------------------------------------------------
def test_empty_upload_rejected() -> None:
    with pytest.raises(ValidationError) as exc:
        validate_image_upload(b"", "a.png", max_bytes=LIMIT, allowed_extensions=ALLOWED)
    assert "empty" in exc.value.message.lower()
    assert exc.value.status_code == 422


def test_oversized_upload_rejected() -> None:
    with pytest.raises(PayloadTooLargeError) as exc:
        validate_image_upload(png_bytes(), "a.png", max_bytes=10, allowed_extensions=ALLOWED)
    assert exc.value.status_code == 413
    assert exc.value.details["limit"] == 10


def test_unknown_extension_rejected() -> None:
    with pytest.raises(UnsupportedMediaError) as exc:
        validate_image_upload(png_bytes(), "evil.exe", max_bytes=LIMIT, allowed_extensions=ALLOWED)
    assert exc.value.status_code == 415


def test_missing_extension_rejected() -> None:
    with pytest.raises(UnsupportedMediaError):
        validate_image_upload(png_bytes(), "noext", max_bytes=LIMIT, allowed_extensions=ALLOWED)


def test_corrupted_image_rejected() -> None:
    with pytest.raises(InvalidImageError) as exc:
        validate_image_upload(
            b"not an image at all", "a.png", max_bytes=LIMIT, allowed_extensions=ALLOWED
        )
    assert exc.value.status_code == 422


def test_truncated_png_rejected() -> None:
    payload = png_bytes(width=64, height=64)[:40]
    with pytest.raises(InvalidImageError):
        validate_image_upload(payload, "a.png", max_bytes=LIMIT, allowed_extensions=ALLOWED)


def test_content_type_mismatch_detected_by_extension_rule() -> None:
    """JPEG bytes renamed to .png must be rejected by the format check."""
    payload = jpeg_bytes()
    with pytest.raises(UnsupportedMediaError) as exc:
        validate_image_upload(payload, "a.png", max_bytes=LIMIT, allowed_extensions=ALLOWED)
    assert exc.value.status_code == 415
    assert "does not match extension" in exc.value.message


def test_svg_like_text_with_png_extension_rejected() -> None:
    payload = b"<?xml version='1.0'?><svg xmlns='http://www.w3.org/2000/svg'></svg>"
    with pytest.raises(InvalidImageError):
        validate_image_upload(payload, "a.png", max_bytes=LIMIT, allowed_extensions=ALLOWED)


# -- MIME helper -----------------------------------------------------------
def test_mime_matches_extension() -> None:
    assert is_allowed_mime("image/png", ".png") is True
    assert is_allowed_mime("image/png; charset=binary", ".png") is True
    assert is_allowed_mime("image/png", ".jpg") is False
    assert is_allowed_mime(None, ".png") is False
    assert is_allowed_mime("text/plain", ".png") is False


# -- path traversal --------------------------------------------------------
def test_safe_path_resolves_inside_base(tmp_path: Path) -> None:
    (tmp_path / "img.png").write_bytes(b"x")
    resolved = safe_image_path(tmp_path, "img.png")
    assert resolved == tmp_path / "img.png"


def test_safe_path_rejects_parent_traversal(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        safe_image_path(tmp_path, "../../etc/passwd")


def test_safe_path_rejects_absolute_path(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        safe_image_path(tmp_path, "/etc/passwd")


def test_safe_path_rejects_empty(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        safe_image_path(tmp_path, "   ")


def test_safe_path_rejects_backslash_traversal(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        safe_image_path(tmp_path, "..\\..\\secrets.txt")


def test_safe_path_allows_nested_folder(tmp_path: Path) -> None:
    nested = tmp_path / "sub"
    nested.mkdir()
    (nested / "a.png").write_bytes(b"x")
    assert safe_image_path(tmp_path, "sub/a.png") == nested / "a.png"


# -- pagination ------------------------------------------------------------
def test_pagination_clamps_page_size() -> None:
    assert validate_pagination(2, 10_000, max_page_size=100) == (2, 100)


def test_pagination_rejects_zero_page() -> None:
    with pytest.raises(ValidationError):
        validate_pagination(0, 10, max_page_size=100)


def test_pagination_rejects_negative_page_size() -> None:
    with pytest.raises(ValidationError):
        validate_pagination(1, -1, max_page_size=100)
