"""Unit tests for configuration."""

from pathlib import Path

from app.config import BACKEND_DIR, BASE_DIR, Settings, get_settings


def test_default_settings_shape() -> None:
    settings = Settings(_env_file=None)
    assert settings.app_name == "Smart Commerce AI"
    assert settings.max_upload_bytes == 5 * 1024 * 1024
    assert settings.default_page_size <= settings.max_page_size


def test_cors_origins_parsed_as_list() -> None:
    settings = Settings(cors_origins="http://a.test, http://b.test ,", _env_file=None)
    assert settings.cors_origin_list == ["http://a.test", "http://b.test"]


def test_extension_and_format_lists() -> None:
    settings = Settings(_env_file=None)
    assert ".png" in settings.extension_list
    assert settings.extension_list == [e.lower() for e in settings.extension_list]
    assert "JPEG" in settings.format_list


def test_artifact_paths_derive_from_artifacts_dir(tmp_path: Path) -> None:
    settings = Settings(artifacts_dir=tmp_path, _env_file=None)
    assert settings.price_model_path == tmp_path / settings.price_model_filename
    assert settings.price_model_metadata_path == tmp_path / settings.price_model_metadata_filename


def test_paths_point_at_project_layout() -> None:
    assert BASE_DIR.name == "smart-commerce-ai"
    assert BACKEND_DIR == BASE_DIR / "backend"


def test_settings_cache_returns_same_instance() -> None:
    assert get_settings() is get_settings()


def test_env_prefix_is_isolated(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Foreign env vars without the SCA_ prefix must not leak into settings."""
    monkeypatch.setenv("DATABASE_URL", "postgres://evil")
    settings = Settings(_env_file=None)
    assert not settings.database_url.startswith("postgres")


def test_debug_defaults_false() -> None:
    settings = Settings(_env_file=None)
    assert settings.debug is False
    assert settings.environment == "development"
