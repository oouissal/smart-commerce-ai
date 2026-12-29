"""ETL stage 1 — extract raw CSV data."""

from pathlib import Path

import pandas as pd

from app.pipeline.errors import ExtractError

ALLOWED_SUFFIXES = {".csv"}


def extract(source: str | Path) -> pd.DataFrame:
    """Read ``source`` into a DataFrame, failing fast on unusable input.

    Raises :class:`ExtractError` when the file is missing, has an unexpected
    extension, is empty, or cannot be parsed as CSV.
    """
    path = Path(source)
    if not path.exists():
        raise ExtractError(f"Input file does not exist: {path}")
    if path.is_dir():
        raise ExtractError(f"Input path is a directory: {path}")
    if path.suffix.lower() not in ALLOWED_SUFFIXES:
        raise ExtractError(
            f"Unsupported file extension '{path.suffix}'",
            details={"allowed": sorted(ALLOWED_SUFFIXES)},
        )
    if path.stat().st_size == 0:
        raise ExtractError(f"Input file is empty: {path}")

    try:
        frame = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise ExtractError("CSV file contains no parsable data") from exc
    except pd.errors.ParserError as exc:
        raise ExtractError(f"Malformed CSV file: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise ExtractError("CSV file is not UTF-8 encoded") from exc

    if list(frame.columns) == []:  # pragma: no cover - read_csv always yields columns
        raise ExtractError("CSV file contains no columns")
    return frame
