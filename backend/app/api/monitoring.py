"""System and pipeline monitoring endpoints."""

from fastapi import APIRouter, Query

from app.deps import DBSession, Registry
from app.repositories import (
    PipelineRunRepository,
    PricePredictionRepository,
    PricingSimulationRepository,
)
from app.schemas import MonitoringSummary, PipelineRunPage, PipelineRunRead

router = APIRouter(prefix="/api/monitoring", tags=["monitoring"])

MAX_PAGE_SIZE = 100


@router.get("/pipeline-runs", response_model=PipelineRunPage)
def list_pipeline_runs(
    session: DBSession,
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=MAX_PAGE_SIZE),
) -> PipelineRunPage:
    """Paginated ETL run history, newest first."""
    runs, total = PipelineRunRepository(session).page(page, page_size)
    items = [PipelineRunRead.model_validate(run) for run in runs]
    return PipelineRunPage(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        pages=(total + page_size - 1) // page_size if total else 0,
    )


@router.get("/summary", response_model=MonitoringSummary)
def monitoring_summary(session: DBSession, registry: Registry) -> MonitoringSummary:
    """High-level health of the pipelines, models and ML structures."""
    pipeline = PipelineRunRepository(session).stats()
    predictions = PricePredictionRepository(session).count()
    simulations = PricingSimulationRepository(session).count()

    models = {
        "price_model": "available" if registry.predictor_available else "unavailable",
        "visual_index_vectors": str(len(registry.visual_index)),
        "semantic_index_products": str(len(registry.text_products)),
    }
    return MonitoringSummary(
        pipeline=pipeline,  # type: ignore[arg-type]
        price_predictions_total=predictions,
        pricing_simulations_total=simulations,
        models=models,
    )
