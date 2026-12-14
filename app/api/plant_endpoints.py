"""
CROPCARE AI - Plant Specimen & Progression API Route Handlers
Module: app.api.plant_endpoints

Provides endpoints for:
- POST /api/plants                         : Register a new monitored plant specimen
- GET  /api/plants                         : List registered plants with latest health status
- GET  /api/plants/{plant_id}              : Retrieve plant profile and summary statistics
- GET  /api/plants/{plant_id}/history      : Chronological inspection records for plant
- GET  /api/plants/{plant_id}/progression  : Longitudinal progression evaluations for plant
"""

import json
from datetime import datetime, date
from typing import Optional, List
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.database.plant_repository import (
    create_plant,
    get_plant_by_id,
    list_plants,
    get_plant_diagnostic_history,
    get_latest_plant_inspection,
    get_plant_progression_evaluations,
)
from app.api.schemas import (
    PlantCreateRequest,
    PlantProfileResponse,
    PlantListResponse,
    PlantHistoryResponse,
    DiagnosticRecordResponse,
    PlantProgressionTimelineResponse,
    ProgressionEvaluationPoint,
    ErrorResponse,
)
from app.ml.progression import ProgressionConfig

router = APIRouter(prefix="/api/plants", tags=["Plants & Progression"])


def _build_plant_profile_response(db: Session, plant) -> PlantProfileResponse:
    """Helper constructing full PlantProfileResponse with latest inspection stats."""
    latest = get_latest_plant_inspection(db, plant.plant_id)
    evals = get_plant_progression_evaluations(db, plant.plant_id, limit=1)
    latest_eval = evals[0] if evals else None

    history = get_plant_diagnostic_history(db, plant.plant_id, limit=100)

    p_date_str = plant.planting_date.isoformat() if isinstance(plant.planting_date, (datetime, date)) else None

    return PlantProfileResponse(
        plant_id=plant.plant_id,
        cultivar=plant.cultivar,
        planting_date=p_date_str,
        location_tag=plant.location_tag,
        lat_approx=plant.lat_approx,
        lon_approx=plant.lon_approx,
        location_consent=bool(getattr(plant, "location_consent", False)),
        notes=plant.notes,
        status=plant.status,
        created_at=plant.created_at.strftime("%Y-%m-%dT%H:%M:%SZ") if plant.created_at else "",
        updated_at=plant.updated_at.strftime("%Y-%m-%dT%H:%M:%SZ") if plant.updated_at else "",
        total_inspections=len(history),
        latest_inspection_date=latest.created_at.strftime("%Y-%m-%dT%H:%M:%SZ") if (latest and latest.created_at) else None,
        latest_condition=latest.condition if latest else None,
        latest_predicted_class=latest.predicted_class if latest else None,
        latest_severity_percentage=latest.severity_percentage if latest else None,
        latest_severity_tier=latest.severity_tier if latest else None,
        latest_progression_status=latest_eval.progression_status if latest_eval else ("Baseline Established" if latest else None),
    )


@router.post(
    "",
    response_model=PlantProfileResponse,
    status_code=status.HTTP_201_CREATED,
    responses={409: {"model": ErrorResponse, "description": "Plant identifier already registered"}},
    summary="Register Monitored Tomato Plant Specimen",
    description="Registers a new tomato plant specimen for longitudinal disease progression monitoring.",
)
async def register_plant(
    payload: PlantCreateRequest,
    db: Session = Depends(get_db),
) -> PlantProfileResponse:
    """Registers a plant with cultivar and location metadata."""
    p_date = None
    if payload.planting_date:
        try:
            p_date = datetime.strptime(payload.planting_date, "%Y-%m-%d").date()
        except ValueError:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Invalid planting_date format. Must be YYYY-MM-DD.",
            )

    try:
        plant = create_plant(
            db=db,
            plant_id=payload.plant_id,
            cultivar=payload.cultivar,
            planting_date=p_date,
            location_tag=payload.location_tag,
            notes=payload.notes,
            status=payload.status,
            lat_approx=payload.lat_approx,
            lon_approx=payload.lon_approx,
            location_consent=payload.location_consent,
        )
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(ve))

    return _build_plant_profile_response(db, plant)


@router.get(
    "",
    response_model=PlantListResponse,
    summary="List Registered Plants",
    description="Returns a paginated list of registered plant specimens with latest diagnostic summary.",
)
async def get_plants_list(
    status_filter: Optional[str] = Query(None, alias="status", description="Filter by status ('Active', 'Archived')"),
    limit: int = Query(default=50, ge=1, le=100, description="Max plants to return"),
    offset: int = Query(default=0, ge=0, description="Pagination offset"),
    db: Session = Depends(get_db),
) -> PlantListResponse:
    """Lists registered plants."""
    plants = list_plants(db, status=status_filter, limit=limit, offset=offset)
    profiles = [_build_plant_profile_response(db, p) for p in plants]
    return PlantListResponse(total=len(profiles), plants=profiles)


@router.get(
    "/{plant_id}",
    response_model=PlantProfileResponse,
    responses={404: {"model": ErrorResponse, "description": "Plant ID not found"}},
    summary="Retrieve Plant Profile",
    description="Retrieves metadata, latest condition, and summary stats for a registered plant.",
)
async def get_plant_profile(
    plant_id: str,
    db: Session = Depends(get_db),
) -> PlantProfileResponse:
    """Retrieves single plant profile."""
    plant = get_plant_by_id(db, plant_id)
    if not plant:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No registered plant found for plant_id='{plant_id}'.",
        )
    return _build_plant_profile_response(db, plant)


@router.get(
    "/{plant_id}/history",
    response_model=PlantHistoryResponse,
    responses={404: {"model": ErrorResponse, "description": "Plant ID not found"}},
    summary="Retrieve Plant Inspection History",
    description="Returns chronological diagnostic records linked strictly to the designated plant specimen.",
)
async def get_plant_history(
    plant_id: str,
    order: str = Query(default="desc", pattern="^(asc|desc)$", description="Order by created_at ('asc' or 'desc')"),
    limit: int = Query(default=50, ge=1, le=100, description="Maximum inspection records to return"),
    db: Session = Depends(get_db),
) -> PlantHistoryResponse:
    """Returns chronological inspection records for plant."""
    plant = get_plant_by_id(db, plant_id)
    if not plant:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No registered plant found for plant_id='{plant_id}'.",
        )

    records = get_plant_diagnostic_history(db, plant_id, order=order, limit=limit)
    serialized = []
    for rec in records:
        serialized.append(
            DiagnosticRecordResponse(
                id=rec.id,
                prediction_id=rec.prediction_id,
                created_at=rec.created_at.strftime("%Y-%m-%dT%H:%M:%SZ") if rec.created_at else "",
                predicted_class=rec.predicted_class,
                confidence=rec.confidence,
                classification_status=rec.classification_status,
                condition=rec.condition,
                severity_percentage=rec.severity_percentage,
                severity_tier=rec.severity_tier,
                segmentation_quality_status=rec.segmentation_quality_status,
                is_provisional_threshold=rec.is_provisional_threshold,
                processing_time_ms=rec.processing_time_ms,
                gradcam_visualization=rec.gradcam_visualization,
                severity_visualization=rec.severity_visualization,
                plant_id=rec.plant_id,
                leaf_image_path=rec.leaf_image_path,
            )
        )

    return PlantHistoryResponse(
        plant_id=plant.plant_id,
        cultivar=plant.cultivar,
        total_records=len(serialized),
        records=serialized,
    )


@router.get(
    "/{plant_id}/progression",
    response_model=PlantProgressionTimelineResponse,
    responses={404: {"model": ErrorResponse, "description": "Plant ID not found"}},
    summary="Retrieve Plant Progression Timeline",
    description="Returns longitudinal progression trajectory points with capture comparability scores for a registered plant.",
)
async def get_plant_progression(
    plant_id: str,
    limit: int = Query(default=50, ge=1, le=100, description="Maximum evaluations to return"),
    db: Session = Depends(get_db),
) -> PlantProgressionTimelineResponse:
    """Returns progression evaluation timeline for plant."""
    plant = get_plant_by_id(db, plant_id)
    if not plant:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No registered plant found for plant_id='{plant_id}'.",
        )

    evals = get_plant_progression_evaluations(db, plant_id, limit=limit)
    cfg = ProgressionConfig()

    points: List[ProgressionEvaluationPoint] = []
    for ev in evals:
        try:
            warns = json.loads(ev.condition_warnings) if ev.condition_warnings else []
        except Exception:
            warns = []

        points.append(
            ProgressionEvaluationPoint(
                evaluation_id=ev.evaluation_id,
                current_prediction_id=ev.current_prediction_id,
                baseline_prediction_id=ev.baseline_prediction_id,
                created_at=ev.created_at.strftime("%Y-%m-%dT%H:%M:%SZ") if ev.created_at else "",
                elapsed_days=ev.elapsed_days,
                delta_severity_percentage=ev.delta_severity_percentage,
                daily_progression_rate=ev.daily_progression_rate,
                progression_status=ev.progression_status,
                capture_reliability_score=ev.capture_reliability_score,
                is_comparable=ev.is_comparable,
                condition_warnings=warns,
            )
        )

    return PlantProgressionTimelineResponse(
        plant_id=plant.plant_id,
        cultivar=plant.cultivar,
        total_evaluations=len(points),
        specimen_scope="plant_level",
        disclaimer=cfg.provisional_disclaimer,
        evaluations=points,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Plant-Level Meteorological Convenience Endpoints (Phase 7 Stage 7.3)
# ─────────────────────────────────────────────────────────────────────────────

@router.get(
    "/{plant_id}/weather/current",
    summary="Get Current Weather for Plant",
    description="Convenience endpoint delegating to /api/environmental/current for this registered plant.",
)
def get_plant_current_weather(
    plant_id: str,
    persist: bool = Query(True),
    db: Session = Depends(get_db),
):
    from app.api.environmental_endpoints import get_current_weather
    return get_current_weather(plant_id=plant_id, persist=persist, db=db)


@router.get(
    "/{plant_id}/weather/history",
    summary="Get Hourly Weather History for Plant",
    description="Convenience endpoint delegating to /api/environmental/history for this registered plant.",
)
def get_plant_weather_history(
    plant_id: str,
    hours: int = Query(72, ge=1, le=168),
    refresh: bool = Query(False),
    db: Session = Depends(get_db),
):
    from app.api.environmental_endpoints import get_weather_history
    return get_weather_history(plant_id=plant_id, hours=hours, refresh=refresh, db=db)


@router.get(
    "/{plant_id}/weather/forecast",
    summary="Get 7-Day Weather Forecast for Plant",
    description="Convenience endpoint delegating to /api/environmental/forecast for this registered plant.",
)
def get_plant_weather_forecast(
    plant_id: str,
    days: int = Query(7, ge=1, le=7),
    db: Session = Depends(get_db),
):
    from app.api.environmental_endpoints import get_weather_forecast
    return get_weather_forecast(plant_id=plant_id, days=days, db=db)


@router.get(
    "/{plant_id}/environmental-risk",
    summary="Get Environmental Disease Risk for Plant",
    description="Convenience endpoint delegating to /api/environmental/assess for this registered plant.",
)
def get_plant_environmental_risk(
    plant_id: str,
    window_hours: int = Query(24),
    assessment_type: str = Query("observed"),
    refresh: bool = Query(False),
    persist: bool = Query(True),
    db: Session = Depends(get_db),
):
    from app.api.environmental_endpoints import assess_environmental_risk
    act_type = getattr(assessment_type, "default", assessment_type)
    act_window = getattr(window_hours, "default", window_hours)
    act_refresh = getattr(refresh, "default", refresh)
    act_persist = getattr(persist, "default", persist)
    return assess_environmental_risk(
        plant_id=plant_id,
        window_hours=act_window,
        assessment_type=act_type,
        refresh=act_refresh,
        persist=act_persist,
        db=db,
    )
