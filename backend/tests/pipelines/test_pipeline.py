"""ETL pipeline tests: each stage independently plus full-run behaviour."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import PipelineRun, Product
from app.pipeline.errors import ExtractError, LoadError, SchemaError
from app.pipeline.extract import extract
from app.pipeline.load import load
from app.pipeline.run import run_pipeline
from app.pipeline.transform import transform
from app.pipeline.validate import REQUIRED_COLUMNS, validate

GOOD_ROWS = [
    {
        "sku": "ETL-1",
        "name": "Alpha",
        "category": "electronics",
        "brand": "acme",
        "price": 10.0,
        "rating": 4.0,
        "num_reviews": 5,
        "weight_kg": 1.0,
        "warranty_months": 12,
        "description": "first",
    },
    {
        "sku": "ETL-2",
        "name": "Beta",
        "category": "home",
        "brand": "nordic",
        "price": 20.0,
        "rating": 3.5,
        "num_reviews": 8,
        "weight_kg": 2.0,
        "warranty_months": 0,
        "description": "second",
    },
]


def write_csv(path: Path, rows: list[dict[str, object]], **to_csv_kwargs: object) -> Path:
    pd.DataFrame(rows).to_csv(path, index=False, **to_csv_kwargs)
    return path


# -- extract ---------------------------------------------------------------
def test_extract_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ExtractError) as exc:
        extract(tmp_path / "nope.csv")
    assert "does not exist" in exc.value.message


def test_extract_directory_instead_of_file(tmp_path: Path) -> None:
    with pytest.raises(ExtractError):
        extract(tmp_path)


def test_extract_wrong_extension(tmp_path: Path) -> None:
    target = tmp_path / "data.xlsx"
    target.write_bytes(b"binary")
    with pytest.raises(ExtractError) as exc:
        extract(target)
    assert "extension" in exc.value.message


def test_extract_empty_file(tmp_path: Path) -> None:
    target = tmp_path / "empty.csv"
    target.write_bytes(b"")
    with pytest.raises(ExtractError) as exc:
        extract(target)
    assert "empty" in exc.value.message.lower()


def test_extract_header_only_file(tmp_path: Path) -> None:
    """A header-only CSV is structurally valid and yields zero rows."""
    target = tmp_path / "header.csv"
    target.write_text(",".join(REQUIRED_COLUMNS), encoding="utf-8")
    frame = extract(target)
    assert list(frame.columns) == REQUIRED_COLUMNS
    assert len(frame) == 0


def test_extract_malformed_csv(tmp_path: Path) -> None:
    target = tmp_path / "broken.csv"
    target.write_text('sku,name\n"unterminated,1\n', encoding="utf-8")
    # pandas tolerates ragged quoting differently across versions: assert we
    # either parse it or raise ExtractError, never return something invalid.
    try:
        frame = extract(target)
    except ExtractError:
        return
    assert isinstance(frame, pd.DataFrame)


def test_extract_non_utf8_file(tmp_path: Path) -> None:
    target = tmp_path / "latin.csv"
    target.write_bytes("sku,name\n1,Café\n".encode("latin-1"))
    with pytest.raises(ExtractError) as exc:
        extract(target)
    assert "utf-8" in exc.value.message.lower()


def test_extract_valid_file(tmp_path: Path) -> None:
    target = write_csv(tmp_path / "good.csv", GOOD_ROWS)
    frame = extract(target)
    assert len(frame) == 2
    assert "sku" in frame.columns


def test_extract_binary_content_named_csv(tmp_path: Path) -> None:
    target = tmp_path / "fake.csv"
    target.write_bytes(b"\x00\x01\x02\x03\xff\xfe")
    with pytest.raises(ExtractError):
        extract(target)


# -- validate --------------------------------------------------------------
def test_validate_accepts_good_rows() -> None:
    frame, report = validate(pd.DataFrame(GOOD_ROWS))
    assert report.passed
    assert report.accepted_rows == 2
    assert report.dropped_rows == 0
    assert len(frame) == 2


def test_validate_missing_required_column_raises() -> None:
    rows = [{k: v for k, v in row.items() if k != "price"} for row in GOOD_ROWS]
    with pytest.raises(SchemaError) as exc:
        validate(pd.DataFrame(rows))
    assert "price" in str(exc.value.details["missing"])
    assert exc.value.code == "schema_error"


def test_validate_multiple_missing_columns_reported() -> None:
    rows = [{k: v for k, v in row.items() if k not in ("sku", "brand")} for row in GOOD_ROWS]
    with pytest.raises(SchemaError) as exc:
        validate(pd.DataFrame(rows))
    assert set(exc.value.details["missing"]) == {"sku", "brand"}


def test_validate_drops_missing_values() -> None:
    rows = [dict(GOOD_ROWS[0]), dict(GOOD_ROWS[1], price=None)]
    _, report = validate(pd.DataFrame(rows))
    assert report.rows_with_missing_values == 1
    assert report.accepted_rows == 1


def test_validate_drops_duplicate_skus() -> None:
    rows = [dict(GOOD_ROWS[0]), dict(GOOD_ROWS[0], name="Duplicate")]
    frame, report = validate(pd.DataFrame(rows))
    assert report.duplicate_skus == 1
    assert len(frame) == 1
    assert frame.iloc[0]["name"] == "Duplicate", "last duplicate wins"


def test_validate_detects_case_insensitive_duplicates() -> None:
    rows = [dict(GOOD_ROWS[0]), dict(GOOD_ROWS[0], sku="etl-1")]
    _, report = validate(pd.DataFrame(rows))
    assert report.duplicate_skus == 1


def test_validate_drops_invalid_prices() -> None:
    rows = [
        dict(GOOD_ROWS[0]),
        dict(GOOD_ROWS[1], price=0),
        dict(GOOD_ROWS[1], sku="ETL-3", price=-5),
    ]
    _, report = validate(pd.DataFrame(rows))
    assert report.invalid_prices == 2
    assert report.accepted_rows == 1


def test_validate_drops_invalid_categories() -> None:
    rows = [
        dict(GOOD_ROWS[0]),
        dict(GOOD_ROWS[1], sku="ETL-3", category="not-a-category"),
    ]
    _, report = validate(pd.DataFrame(rows))
    assert report.invalid_categories == 1


def test_validate_normalises_category_case() -> None:
    rows = [dict(GOOD_ROWS[0], category="Electronics")]
    frame, report = validate(pd.DataFrame(rows))
    assert report.invalid_categories == 0
    assert report.accepted_rows == 1
    assert len(frame) == 1


def test_validate_drops_out_of_range_ratings() -> None:
    rows = [
        dict(GOOD_ROWS[0]),
        dict(GOOD_ROWS[1], sku="ETL-3", rating=9.0),
        dict(GOOD_ROWS[1], sku="ETL-4", rating=-1.0),
    ]
    _, report = validate(pd.DataFrame(rows))
    assert report.invalid_ratings == 2


def test_validate_drops_negative_counts() -> None:
    rows = [
        dict(GOOD_ROWS[0]),
        dict(GOOD_ROWS[1], sku="ETL-3", num_reviews=-4),
        dict(GOOD_ROWS[1], sku="ETL-4", weight_kg=0),
        dict(GOOD_ROWS[1], sku="ETL-5", warranty_months=-1),
    ]
    _, report = validate(pd.DataFrame(rows))
    assert report.negative_counts == 3


def test_validate_counts_non_numeric_values() -> None:
    rows = [dict(GOOD_ROWS[0]), dict(GOOD_ROWS[1], price="not-a-number")]
    _, report = validate(pd.DataFrame(rows))
    assert report.non_numeric_values >= 1
    assert report.accepted_rows == 1


def test_validate_empty_dataset() -> None:
    frame, report = validate(pd.DataFrame(columns=REQUIRED_COLUMNS))
    assert report.source_rows == 0
    assert report.accepted_rows == 0
    assert not report.passed
    assert "source dataset is empty" in report.warnings


def test_validate_all_rows_invalid() -> None:
    rows = [dict(GOOD_ROWS[0], price=-1), dict(GOOD_ROWS[1], price=-2)]
    frame, report = validate(pd.DataFrame(rows))
    assert report.accepted_rows == 0
    assert frame.empty
    assert "no rows survived validation" in report.warnings


def test_validate_report_is_serialisable() -> None:
    _, report = validate(pd.DataFrame(GOOD_ROWS))
    payload = json.dumps(report.to_dict())
    assert '"passed": true' in payload


# -- transform -------------------------------------------------------------
def test_transform_normalises_strings() -> None:
    rows = [dict(GOOD_ROWS[0], sku="  ETL-1 ", name="  Alpha  ", category=" ELECTRONICS ")]
    out = transform(pd.DataFrame(rows))
    assert out.iloc[0]["sku"] == "ETL-1"
    assert out.iloc[0]["name"] == "Alpha"
    assert out.iloc[0]["category"] == "electronics"


def test_transform_rounds_numerics() -> None:
    rows = [dict(GOOD_ROWS[0], price=10.567, rating=4.26, weight_kg=1.23456)]
    out = transform(pd.DataFrame(rows))
    assert out.iloc[0]["price"] == 10.57
    assert out.iloc[0]["rating"] == 4.3
    assert out.iloc[0]["weight_kg"] == 1.235


def test_transform_casts_integer_columns() -> None:
    out = transform(pd.DataFrame([dict(GOOD_ROWS[0], num_reviews=5.0)]))
    assert out["num_reviews"].dtype.kind == "i"


def test_transform_adds_price_bucket() -> None:
    rows = [
        dict(GOOD_ROWS[0], price=10.0),
        dict(GOOD_ROWS[1], sku="ETL-3", price=60.0),
        dict(GOOD_ROWS[1], sku="ETL-4", price=200.0),
        dict(GOOD_ROWS[1], sku="ETL-5", price=5000.0),
    ]
    out = transform(pd.DataFrame(rows))
    assert list(out["price_bucket"]) == ["budget", "standard", "premium", "luxury"]


def test_transform_sorts_deterministically() -> None:
    rows = [dict(GOOD_ROWS[1]), dict(GOOD_ROWS[0])]
    first = transform(pd.DataFrame(rows))
    second = transform(pd.DataFrame(list(reversed(rows))))
    assert list(first["sku"]) == list(second["sku"]) == ["ETL-1", "ETL-2"]


def test_transform_empty_frame() -> None:
    out = transform(pd.DataFrame(columns=REQUIRED_COLUMNS))
    assert out.empty


def test_transform_is_idempotent() -> None:
    once = transform(pd.DataFrame(GOOD_ROWS))
    twice = transform(once)
    pd.testing.assert_frame_equal(once, twice)


# -- load ------------------------------------------------------------------
def test_load_inserts_new_rows(session: Session) -> None:
    frame = transform(pd.DataFrame(GOOD_ROWS))
    stats = load(session, frame)
    assert stats.inserted == 2
    assert stats.updated == 0
    session.commit()

    count = session.execute(select(func.count(Product.id))).scalar()
    assert count == 2


def test_load_is_idempotent(session: Session) -> None:
    frame = transform(pd.DataFrame(GOOD_ROWS))
    load(session, frame)
    session.commit()

    second = load(session, frame)
    assert second.inserted == 0
    assert second.updated == 0
    assert second.unchanged == 2
    session.commit()

    count = session.execute(select(func.count(Product.id))).scalar()
    assert count == 2


def test_load_updates_changed_rows(session: Session) -> None:
    load(session, transform(pd.DataFrame(GOOD_ROWS)))
    session.commit()

    changed = [dict(GOOD_ROWS[0], price=99.99)]
    stats = load(session, transform(pd.DataFrame(changed)))
    assert stats.updated == 1
    session.commit()

    product = session.execute(select(Product).where(Product.sku == "ETL-1")).scalar_one()
    assert product.price == 99.99


def test_load_upsert_matches_sku_case_insensitively(session: Session) -> None:
    """'etl-1' must reuse the existing 'ETL-1' row instead of duplicating it."""
    load(session, transform(pd.DataFrame([dict(GOOD_ROWS[0], sku="ETL-1")])))
    session.commit()

    stats = load(session, transform(pd.DataFrame([dict(GOOD_ROWS[0], sku="etl-1")])))
    assert stats.inserted == 0, "case-insensitive match must not insert a duplicate"
    session.commit()

    skus = list(session.scalars(select(Product.sku)).all())
    assert skus == ["ETL-1"], "the stored key keeps its original case"


def test_load_empty_frame_is_noop(session: Session) -> None:
    stats = load(session, pd.DataFrame(columns=REQUIRED_COLUMNS))
    assert stats.total == 0


def test_load_missing_sku_column(session: Session) -> None:
    frame = pd.DataFrame([{"name": "x"}])
    with pytest.raises(LoadError):
        load(session, frame)


def test_load_leaves_existing_value_when_column_absent(session: Session) -> None:
    load(session, transform(pd.DataFrame(GOOD_ROWS)))
    session.commit()

    partial = pd.DataFrame([{"sku": "ETL-1", "name": "Renamed"}])
    load(session, partial)
    session.commit()

    product = session.execute(select(Product).where(Product.sku == "ETL-1")).scalar_one()
    assert product.name == "Renamed"
    assert product.price == 10.0, "absent column must not overwrite stored value"


def test_load_null_optional_field_clears_it(session: Session) -> None:
    row = dict(GOOD_ROWS[0], image_path="img.png")
    load(session, transform(pd.DataFrame([row])))
    session.commit()

    stats = load(session, transform(pd.DataFrame([dict(row, image_path=None)])))
    assert stats.updated == 1
    session.commit()

    product = session.execute(select(Product).where(Product.sku == "ETL-1")).scalar_one()
    assert product.image_path is None


def test_raw_catalogue_has_no_image_path_column() -> None:
    """The raw catalogue must not manage locally rendered image links.

    Regression: ``generate_dataset.py`` used to emit ``image_path=None`` for
    every row, so running the pipeline after ``seed_database.py`` applied an
    explicit NULL to every product and the visual search index silently
    became empty.
    """
    from scripts.generate_dataset import build_frame

    frame = build_frame(rows=3, seed=7)
    assert "image_path" not in frame.columns


def test_pipeline_preserves_image_links_when_source_omits_them(
    session: Session, tmp_path: Path
) -> None:
    """An image-agnostic catalogue must not erase stored image_path values."""
    seeded = dict(GOOD_ROWS[0], image_path="SKU-0001.png")
    load(session, transform(pd.DataFrame([seeded])))
    session.commit()

    source = write_csv(tmp_path / "catalogue.csv", GOOD_ROWS)
    report = run_pipeline(source, session, commit=True)

    assert report.success
    product = session.execute(select(Product).where(Product.sku == "ETL-1")).scalar_one()
    assert product.image_path == "SKU-0001.png", (
        "a source without image_path must keep the existing link "
        "(otherwise the visual index empties on every pipeline run)"
    )


# -- full pipeline ---------------------------------------------------------
def test_full_pipeline_loads_data(session: Session, tmp_path: Path) -> None:
    source = write_csv(tmp_path / "products.csv", GOOD_ROWS)
    report = run_pipeline(source, session, commit=True)

    assert report.success
    assert report.stage == "load"
    assert report.load_stats["inserted"] == 2
    assert report.quality["passed"] is True

    count = session.execute(select(func.count(Product.id))).scalar()
    assert count == 2


def test_full_pipeline_is_idempotent(session: Session, tmp_path: Path) -> None:
    source = write_csv(tmp_path / "products.csv", GOOD_ROWS)
    run_pipeline(source, session, commit=True)
    second = run_pipeline(source, session, commit=True)

    assert second.load_stats["inserted"] == 0
    assert second.load_stats["unchanged"] == 2
    count = session.execute(select(func.count(Product.id))).scalar()
    assert count == 2, "running the pipeline twice must not duplicate rows"


def test_pipeline_failure_rolls_back(session: Session, tmp_path: Path) -> None:
    """A schema failure mid-run must leave the database untouched."""
    good = write_csv(tmp_path / "good.csv", GOOD_ROWS)
    run_pipeline(good, session, commit=True)
    before = session.execute(select(func.count(Product.id))).scalar()

    bad_rows = [{k: v for k, v in row.items() if k != "price"} for row in GOOD_ROWS]
    bad = write_csv(tmp_path / "bad.csv", bad_rows)

    with pytest.raises(SchemaError):
        run_pipeline(bad, session, commit=True)

    after = session.execute(select(func.count(Product.id))).scalar()
    assert after == before


def test_pipeline_missing_source_raises(session: Session, tmp_path: Path) -> None:
    with pytest.raises(ExtractError):
        run_pipeline(tmp_path / "absent.csv", session)


def test_pipeline_writes_report(session: Session, tmp_path: Path) -> None:
    source = write_csv(tmp_path / "products.csv", GOOD_ROWS)
    report_dir = tmp_path / "reports"
    report = run_pipeline(source, session, report_dir=report_dir, commit=True)

    files = list(report_dir.glob("pipeline_*.json"))
    assert len(files) == 1
    stored = json.loads(files[0].read_text(encoding="utf-8"))
    assert stored["success"] is True
    assert stored["quality"]["source_rows"] == 2
    assert stored == report.to_dict()


def test_pipeline_failure_report_is_written(session: Session, tmp_path: Path) -> None:
    bad_rows = [{k: v for k, v in row.items() if k != "sku"} for row in GOOD_ROWS]
    bad = write_csv(tmp_path / "bad.csv", bad_rows)
    report_dir = tmp_path / "failed-reports"

    with pytest.raises(SchemaError):
        run_pipeline(bad, session, report_dir=report_dir)

    files = list(report_dir.glob("pipeline_*.json"))
    assert len(files) == 1
    stored = json.loads(files[0].read_text(encoding="utf-8"))
    assert stored["success"] is False
    assert stored["stage"] == "validate"
    assert "SchemaError" in stored["error"]


def test_pipeline_handles_dirty_dataset_end_to_end(session: Session, tmp_path: Path) -> None:
    rows = [
        dict(GOOD_ROWS[0]),
        dict(GOOD_ROWS[1]),  # valid
        dict(GOOD_ROWS[1], sku="ETL-2"),  # duplicate
        dict(GOOD_ROWS[1], sku="ETL-3", price=-1),  # invalid price
        dict(GOOD_ROWS[1], sku="ETL-4", category="mystery"),  # invalid category
        dict(GOOD_ROWS[1], sku="ETL-5", rating=99),  # invalid rating
        dict(GOOD_ROWS[1], sku="ETL-6", name=None),  # missing value
    ]
    source = write_csv(tmp_path / "dirty.csv", rows)
    report = run_pipeline(source, session, commit=True)

    assert report.success
    assert report.quality["source_rows"] == 7
    assert report.quality["accepted_rows"] == 2
    assert report.quality["duplicate_skus"] == 1
    assert report.quality["invalid_prices"] == 1
    assert report.quality["invalid_categories"] == 1
    assert report.quality["invalid_ratings"] == 1
    assert report.quality["dropped_rows"] == 5

    count = session.execute(select(func.count(Product.id))).scalar()
    assert count == 2


def test_pipeline_output_matches_api(session: Session, client, tmp_path: Path) -> None:
    """Rows loaded by the ETL pipeline are served by the API unchanged."""
    source = write_csv(tmp_path / "products.csv", GOOD_ROWS)
    run_pipeline(source, session, commit=True)

    body = client.get("/api/products?page_size=10").json()
    assert body["total"] == 2
    skus = {item["sku"] for item in body["items"]}
    assert skus == {"ETL-1", "ETL-2"}


def test_pipeline_data_is_searchable_without_manual_refresh(
    session: Session, client, tmp_path: Path
) -> None:
    """Out-of-band loads must be picked up by the ML cache automatically."""
    source = write_csv(tmp_path / "products.csv", GOOD_ROWS)
    run_pipeline(source, session, commit=True)

    response = client.post("/api/search/semantic", json={"query": "alpha"})
    assert response.status_code == 200
    assert response.json()["count"] == 1

    recommendations = client.get("/api/recommendations?limit=5").json()
    assert recommendations["count"] == 2


# -- run history (monitoring) ----------------------------------------------
def test_pipeline_records_successful_run(session: Session, tmp_path: Path) -> None:
    """A successful run must appear in the pipeline_runs monitoring table."""
    source = write_csv(tmp_path / "products.csv", GOOD_ROWS)
    run_pipeline(source, session, commit=True)

    runs = list(session.scalars(select(PipelineRun)).all())
    assert len(runs) == 1
    run = runs[0]
    assert run.success is True
    assert run.stage == "load"
    assert run.error is None
    assert run.source == str(source)
    assert run.quality["passed"] is True
    assert run.load_stats["inserted"] == 2
    assert run.started_at <= run.finished_at


def test_pipeline_records_failed_run(session: Session, tmp_path: Path) -> None:
    """A failed run must be visible to monitoring after the rollback."""
    bad_rows = [{k: v for k, v in row.items() if k != "price"} for row in GOOD_ROWS]
    bad = write_csv(tmp_path / "bad.csv", bad_rows)

    with pytest.raises(SchemaError):
        run_pipeline(bad, session, commit=True)

    runs = list(session.scalars(select(PipelineRun)).all())
    assert len(runs) == 1
    run = runs[0]
    assert run.success is False
    assert run.stage == "validate"
    assert "SchemaError" in (run.error or "")


def test_pipeline_run_history_accumulates(session: Session, tmp_path: Path) -> None:
    source = write_csv(tmp_path / "products.csv", GOOD_ROWS)
    run_pipeline(source, session, commit=True)
    run_pipeline(source, session, commit=True)

    runs = list(session.scalars(select(PipelineRun)).all())
    assert len(runs) == 2, "each execution appends one history row"
    assert all(run.success for run in runs)
