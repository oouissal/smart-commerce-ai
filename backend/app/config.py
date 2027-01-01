"""Application configuration loaded from environment variables.

All settings are prefixed with ``SCA_``. See ``.env.example`` for details.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

#: Repository root (contains ``backend/``, ``frontend/``, ``data/``).
BASE_DIR = Path(__file__).resolve().parent.parent.parent
#: Backend directory.
BACKEND_DIR = BASE_DIR / "backend"


class Settings(BaseSettings):
    """Runtime settings for the Smart Commerce AI backend."""

    model_config = SettingsConfigDict(
        env_prefix="SCA_",
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Smart Commerce AI"
    environment: str = "development"
    debug: bool = False

    database_url: str = f"sqlite:///{BACKEND_DIR / 'smart_commerce.db'}"

    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"

    # Uploads / files
    max_upload_bytes: int = 5 * 1024 * 1024  # 5 MiB
    allowed_image_extensions: str = ".jpg,.jpeg,.png,.webp"
    allowed_image_formats: str = "JPEG,PNG,WEBP"
    images_dir: Path = BASE_DIR / "data" / "images"

    # ML artifacts
    artifacts_dir: Path = BASE_DIR / "artifacts"
    price_model_filename: str = "price_model.joblib"
    # Must match how ``save_model`` derives the sidecar path:
    # ``Path("price_model.joblib").with_suffix(".metadata.json")``.
    price_model_metadata_filename: str = "price_model.metadata.json"
    # Directory holding benchmark report JSONs (see
    # scripts/benchmark_visual_search.py). ``None`` resolves to
    # ``<artifacts_dir>/reports``; tests point it at an isolated tmp dir.
    benchmark_reports_dir: Path | None = None

    # Semantic search
    max_query_chars: int = 5000

    # -- ML backends (Phase 2) --------------------------------------------
    # "auto" selects the advanced backend when its optional dependencies
    # (and, for CLIP, pretrained weights) are available and otherwise falls
    # back to the deterministic implementation, logging the reason. Explicit
    # values fail loudly when unavailable so a misconfiguration is never
    # silently masked.
    image_backend: Literal["auto", "histogram", "clip"] = "auto"
    vector_index_backend: Literal["auto", "numpy", "faiss"] = "auto"
    clip_model_name: str = "openai/clip-vit-base-patch32"
    # CPU threads for torch inference; 0 keeps the library default. CUDA is
    # never assumed: encoders run on CPU by design (see app.ml.image_encoder).
    ml_torch_num_threads: int = 0

    # Authentication: when empty the API is open (local development default).
    # When set, every /api route except health and docs requires the value in
    # an ``X-API-Key`` header. Never commit a real key.
    api_key: str = ""

    # Rate limiting (per client IP, sliding window, in-process).
    rate_limit_enabled: bool = True
    rate_limit_per_minute: int = 600

    # ML registry freshness: how long (seconds) the expensive DB fingerprint
    # check may be skipped between requests. ``0`` disables the cache so every
    # request re-checks (tests use this for determinism).
    registry_fingerprint_ttl_seconds: float = 1.0

    # Business constraints for price prediction (documented + enforced)
    min_predicted_price: float = 0.01
    max_predicted_price: float = 100_000.0

    # Dynamic pricing simulator (rule-based; see app/pricing_simulator.py)
    pricing_min_price: float = 0.99
    pricing_max_price: float = 100_000.0
    pricing_max_change_pct: float = 50.0  # guardrail per simulation
    pricing_min_margin_pct: float = 0.0  # never sell below cost by default

    # Logging
    log_level: str = "INFO"

    # Pagination
    default_page_size: int = 12
    max_page_size: int = 100

    @property
    def cors_origin_list(self) -> list[str]:
        """CORS origins as a list."""
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def extension_list(self) -> list[str]:
        """Allowed upload extensions (lower case, with dot)."""
        return [e.strip().lower() for e in self.allowed_image_extensions.split(",") if e.strip()]

    @property
    def format_list(self) -> list[str]:
        """Allowed Pillow image formats."""
        return [f.strip().upper() for f in self.allowed_image_formats.split(",") if f.strip()]

    @property
    def price_model_path(self) -> Path:
        return self.artifacts_dir / self.price_model_filename

    @property
    def price_model_metadata_path(self) -> Path:
        return self.artifacts_dir / self.price_model_metadata_filename

    @property
    def image_embedding_cache_dir(self) -> Path:
        """Content-addressed cache of image embeddings (see app.ml.image_encoder).

        Keyed by SHA-256 of the image bytes, so a rebuild of the visual index
        re-encodes only images that actually changed. Lives under the
        (git-ignored) artifacts directory.
        """
        return self.artifacts_dir / "image_embeddings"

    @property
    def benchmark_reports_path(self) -> Path:
        """Directory where benchmark reports and status markers are read/written."""
        if self.benchmark_reports_dir is not None:
            return self.benchmark_reports_dir
        return self.artifacts_dir / "reports"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings instance."""
    return Settings()
