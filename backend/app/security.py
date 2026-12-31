"""Input validation and file-safety helpers.

Central place for upload validation so every endpoint applies identical
rules: size limits, extension whitelist, MIME-type allow-list, structural
image decoding, and path-traversal protection for stored image paths.
"""

from __future__ import annotations

import io
from pathlib import Path, PurePosixPath

from PIL import Image, UnidentifiedImageError

from app.errors import (
    InvalidImageError,
    PayloadTooLargeError,
    UnsupportedMediaError,
    ValidationError,
)

#: Inclusive bounds for path/query ids so oversized integers are rejected
#: with 422 during validation instead of reaching the database driver and
#: surfacing as an internal 500. Matches SQLite's signed 64-bit range.
MAX_SQLITE_INT = 2**63 - 1

ALLOWED_MIME_TYPES = {
    ".jpg": {"image/jpeg"},
    ".jpeg": {"image/jpeg"},
    ".png": {"image/png"},
    ".webp": {"image/webp"},
}

#: Real Pillow format(s) each allowed extension may legitimately contain.
EXTENSION_FORMATS: dict[str, set[str]] = {
    ".jpg": {"JPEG"},
    ".jpeg": {"JPEG"},
    ".png": {"PNG"},
    ".webp": {"WEBP"},
}


def validate_image_upload(
    payload: bytes,
    filename: str,
    *,
    max_bytes: int,
    allowed_extensions: list[str],
) -> str:
    """Validate an uploaded image and return its normalised extension.

    Raises
    ------
    ValidationError
        Empty upload or undecodable image content (HTTP 422).
    PayloadTooLargeError
        Payload larger than ``max_bytes`` (HTTP 413).
    UnsupportedMediaError
        Extension or declared MIME type not allowed (HTTP 415).
    """
    if not payload:
        raise ValidationError("Uploaded file is empty")

    if len(payload) > max_bytes:
        raise PayloadTooLargeError(
            f"File exceeds the {max_bytes} byte limit",
            details={"size": len(payload), "limit": max_bytes},
        )

    name = filename or ""
    suffix = Path(name).suffix.lower()
    if not suffix:
        raise UnsupportedMediaError("File has no extension")
    if suffix not in allowed_extensions:
        raise UnsupportedMediaError(
            f"File extension '{suffix}' is not allowed",
            details={"allowed": allowed_extensions},
        )

    # Structural decode: catches corrupt/truncated files and content whose
    # real format contradicts the extension (e.g. a .txt renamed to .png).
    try:
        with Image.open(io.BytesIO(payload)) as probe:
            probe.verify()
        with Image.open(io.BytesIO(payload)) as probe:
            image_format = (probe.format or "").upper()
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError("File is not a decodable image") from exc

    allowed_formats = EXTENSION_FORMATS.get(suffix, set())
    if image_format not in allowed_formats:
        raise UnsupportedMediaError(
            f"Image format '{image_format or 'unknown'}' does not match extension '{suffix}'",
            details={"allowed_formats": sorted(allowed_formats)},
        )
    return suffix


def is_allowed_mime(content_type: str | None, extension: str) -> bool:
    """Check a declared MIME type against the extension allow-list.

    A missing content type is rejected: browsers always send one for uploads.
    """
    if not content_type:
        return False
    normalised = content_type.split(";")[0].strip().lower()
    return normalised in ALLOWED_MIME_TYPES.get(extension.lower(), set())


def safe_image_path(base_dir: Path, relative: str) -> Path:
    """Resolve ``relative`` inside ``base_dir`` or raise.

    Guards against path traversal (``../../etc/passwd``) and absolute paths.
    """
    if not relative or relative.strip() == "":
        raise ValidationError("image path is empty")
    candidate_raw = PurePosixPath(relative.replace("\\", "/"))
    if candidate_raw.is_absolute() or ".." in candidate_raw.parts:
        raise ValidationError("image path escapes the storage directory")

    base = base_dir.resolve()
    target = (base / Path(*candidate_raw.parts)).resolve()
    if not target.is_relative_to(base):
        raise ValidationError("image path escapes the storage directory")
    return target


def validate_pagination(page: int, page_size: int, *, max_page_size: int) -> tuple[int, int]:
    """Normalise and clamp pagination inputs."""
    if page < 1:
        raise ValidationError("page must be >= 1")
    if page_size < 1:
        raise ValidationError("page_size must be >= 1")
    return page, min(page_size, max_page_size)
