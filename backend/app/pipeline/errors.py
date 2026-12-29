"""Pipeline error types."""

from app.errors import AppError


class PipelineError(AppError):
    """Base class for ETL failures."""

    status_code = 422
    code = "pipeline_error"


class ExtractError(PipelineError):
    code = "extract_error"


class SchemaError(PipelineError):
    code = "schema_error"


class TransformError(PipelineError):
    code = "transform_error"


class LoadError(PipelineError):
    code = "load_error"
