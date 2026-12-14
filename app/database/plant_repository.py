"""
CROPCARE AI - Plant Specimen & Progression Repository
Module: app.database.plant_repository

Provides database CRUD operations for:
- Plant specimen registration and profile queries
- Chronological plant inspection history
- Same-Plant enforcement and chronological ordering validations
- ProgressionEvaluation persistence and retrieval
"""

import logging
import uuid
import json
from datetime import datetime, timezone
from typing import List, Optional, Dict, Any

from sqlalchemy.orm import Session
from sqlalchemy import text

from app.database.models import Plant, DiagnosticRecord, ProgressionEvaluation

logger = logging.getLogger(__name__)


class CrossPlantComparisonError(ValueError):
    """Raised when an attempt is made to compare observations from different plant specimens."""
    pass


class ChronologicalOrderError(ValueError):
    """Raised when current observation timestamp is not strictly after baseline timestamp."""
    pass


def create_plant(
    db: Session,
    plant_id: Optional[str] = None,
    cultivar: str = "Tomato (General)",
    planting_date: Optional[Any] = None,
    location_tag: Optional[str] = None,
    notes: Optional[str] = None,
    status: str = "Active",
    lat_approx: Optional[float] = None,
    lon_approx: Optional[float] = None,
    location_consent: bool = False,
) -> Plant:
    """
    Registers a new monitored tomato plant specimen.
    If plant_id is omitted, generates a unique UUID string.
    If location_consent is True and coordinates provided, rounds to 2 decimal places.
    If location_consent is False, coordinates are strictly set to None.
    """
    pid = plant_id.strip() if plant_id else f"PLANT-{uuid.uuid4().hex[:8].upper()}"

    existing = db.query(Plant).filter(Plant.plant_id == pid).first()
    if existing:
        raise ValueError(f"Plant with identifier '{pid}' is already registered.")

    # Location privacy: coordinates rounded to 2 decimal places if consented; NULL otherwise
    final_lat = None
    final_lon = None
    if location_consent and lat_approx is not None and lon_approx is not None:
        final_lat = round(float(lat_approx), 2)
        final_lon = round(float(lon_approx), 2)

    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
    plant = Plant(
        plant_id=pid,
        cultivar=cultivar or "Tomato (General)",
        planting_date=planting_date,
        location_tag=location_tag,
        notes=notes,
        status=status or "Active",
        lat_approx=final_lat,
        lon_approx=final_lon,
        location_consent=bool(location_consent),
        created_at=now_utc,
        updated_at=now_utc,
    )
    db.add(plant)
    db.commit()
    db.refresh(plant)
    logger.info("[PlantRepository] Registered plant: %s (%s)", plant.plant_id, plant.cultivar)
    return plant


def get_plant_by_id(db: Session, plant_id: str) -> Optional[Plant]:
    """Retrieves a single Plant ORM record by unique plant_id."""
    return db.query(Plant).filter(Plant.plant_id == plant_id).first()


def list_plants(
    db: Session,
    status: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
) -> List[Plant]:
    """Retrieves a paginated list of registered plants, optionally filtered by status."""
    query = db.query(Plant)
    if status:
        query = query.filter(Plant.status == status)
    return query.order_by(Plant.created_at.desc()).offset(max(0, offset)).limit(min(100, max(1, limit))).all()


def get_plant_diagnostic_history(
    db: Session,
    plant_id: str,
    order: str = "desc",
    limit: int = 50,
) -> List[DiagnosticRecord]:
    """
    Retrieves chronological diagnostic inspection records strictly linked to plant_id.
    """
    query = db.query(DiagnosticRecord).filter(DiagnosticRecord.plant_id == plant_id)
    if order.lower() == "asc":
        query = query.order_by(DiagnosticRecord.created_at.asc())
    else:
        query = query.order_by(DiagnosticRecord.created_at.desc())
    return query.limit(min(100, max(1, limit))).all()


def get_latest_plant_inspection(
    db: Session,
    plant_id: str,
) -> Optional[DiagnosticRecord]:
    """Retrieves the most recent inspection record for a given plant."""
    return (
        db.query(DiagnosticRecord)
        .filter(DiagnosticRecord.plant_id == plant_id)
        .order_by(DiagnosticRecord.created_at.desc())
        .first()
    )


def validate_same_plant_inspections(
    baseline_rec: DiagnosticRecord,
    current_rec: DiagnosticRecord,
    expected_plant_id: str,
) -> None:
    """
    Transaction-safe validation ensuring:
    1. Both records have non-null plant_id.
    2. Both records match expected_plant_id.
    3. Both records are from the identical plant specimen.
    4. Chronological order is strictly forward (current > baseline).
    """
    if not baseline_rec.plant_id or not current_rec.plant_id:
        raise CrossPlantComparisonError(
            "Progression comparison rejected: both inspections must be linked to a registered plant ID."
        )

    if baseline_rec.plant_id != expected_plant_id or current_rec.plant_id != expected_plant_id:
        raise CrossPlantComparisonError(
            f"Cross-plant progression comparison rejected: baseline ({baseline_rec.plant_id}) "
            f"and current ({current_rec.plant_id}) do not match target plant ({expected_plant_id})."
        )

    if baseline_rec.plant_id != current_rec.plant_id:
        raise CrossPlantComparisonError(
            f"Cross-plant violation: baseline specimen ({baseline_rec.plant_id}) differs from "
            f"current specimen ({current_rec.plant_id})."
        )

    if current_rec.created_at <= baseline_rec.created_at:
        raise ChronologicalOrderError(
            f"Chronological ordering violation: current observation timestamp ({current_rec.created_at}) "
            f"must be strictly after baseline observation timestamp ({baseline_rec.created_at})."
        )


def save_progression_evaluation(
    db: Session,
    current_prediction_id: str,
    baseline_prediction_id: str,
    plant_id: str,
    elapsed_days: float,
    delta_severity_percentage: Optional[float],
    daily_progression_rate: Optional[float],
    progression_status: str,
    capture_reliability_score: float,
    is_comparable: bool,
    condition_warnings: List[str],
) -> ProgressionEvaluation:
    """Persists a new ProgressionEvaluation record in the database."""
    evaluation = ProgressionEvaluation(
        evaluation_id=str(uuid.uuid4()),
        current_prediction_id=current_prediction_id,
        baseline_prediction_id=baseline_prediction_id,
        plant_id=plant_id,
        elapsed_days=max(0.0, float(elapsed_days)),
        delta_severity_percentage=delta_severity_percentage,
        daily_progression_rate=daily_progression_rate,
        progression_status=progression_status,
        capture_reliability_score=max(0.0, min(1.0, float(capture_reliability_score))),
        is_comparable=bool(is_comparable),
        condition_warnings=json.dumps(condition_warnings),
        created_at=datetime.now(timezone.utc).replace(tzinfo=None),
    )
    db.add(evaluation)
    db.commit()
    db.refresh(evaluation)
    logger.info(
        "[PlantRepository] Saved ProgressionEvaluation %s for plant %s (Status: %s)",
        evaluation.evaluation_id,
        plant_id,
        progression_status,
    )
    return evaluation


def get_plant_progression_evaluations(
    db: Session,
    plant_id: str,
    limit: int = 50,
) -> List[ProgressionEvaluation]:
    """Retrieves all progression evaluations for a given plant ordered newest-first."""
    return (
        db.query(ProgressionEvaluation)
        .filter(ProgressionEvaluation.plant_id == plant_id)
        .order_by(ProgressionEvaluation.created_at.desc())
        .limit(min(100, max(1, limit)))
        .all()
    )

