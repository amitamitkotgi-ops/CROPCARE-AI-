"""
CROPCARE AI - Environmental Intelligence Data Repository
Module: app.database.environmental_repository

Provides database persistence and retrieval operations for:
- Hourly meteorological observations from Open-Meteo
- Observation deduplication using (plant_id, observed_at, is_forecast)
- Chronological observation time-series queries
- Forward forecast retrieval
"""

import logging
from datetime import datetime, timezone, timedelta
from typing import List, Optional

from sqlalchemy.orm import Session
from sqlalchemy import text, and_

from app.database.environmental_models import (
    HourlyEnvironmentalObservation,
    EnvironmentalAssessment,
    AssessmentObservationItem,
)

logger = logging.getLogger(__name__)


def save_hourly_observations(
    db: Session,
    observations: List[HourlyEnvironmentalObservation],
) -> List[HourlyEnvironmentalObservation]:
    """
    Persists a batch of HourlyEnvironmentalObservation records.
    Deduplicates against existing records using (plant_id, observed_at, is_forecast).
    If a record exists for the same plant, observation time, and forecast status,
    its meteorological values are updated in-place (idempotent upsert).
    """
    if not observations:
        return []

    saved: List[HourlyEnvironmentalObservation] = []

    for obs in observations:
        query = db.query(HourlyEnvironmentalObservation)
        if obs.plant_id is not None:
            query = query.filter(
                HourlyEnvironmentalObservation.plant_id == obs.plant_id,
                HourlyEnvironmentalObservation.observed_at == obs.observed_at,
                HourlyEnvironmentalObservation.is_forecast == obs.is_forecast,
            )
        else:
            query = query.filter(
                HourlyEnvironmentalObservation.plant_id.is_(None),
                HourlyEnvironmentalObservation.source_api == obs.source_api,
                HourlyEnvironmentalObservation.lat_approx == obs.lat_approx,
                HourlyEnvironmentalObservation.lon_approx == obs.lon_approx,
                HourlyEnvironmentalObservation.observed_at == obs.observed_at,
                HourlyEnvironmentalObservation.is_forecast == obs.is_forecast,
            )

        existing = query.first()

        if existing:
            # Update existing observation values
            existing.temperature_c = obs.temperature_c
            existing.relative_humidity_pct = obs.relative_humidity_pct
            existing.precipitation_mm = obs.precipitation_mm
            existing.wind_speed_ms = obs.wind_speed_ms
            existing.cloud_cover_pct = obs.cloud_cover_pct
            existing.data_quality_flag = obs.data_quality_flag
            existing.retrieved_at = obs.retrieved_at or datetime.now(timezone.utc).replace(tzinfo=None)
            if obs.raw_payload_json:
                existing.raw_payload_json = obs.raw_payload_json
            saved.append(existing)
        else:
            db.add(obs)
            saved.append(obs)

    db.commit()
    logger.info("[EnvironmentalRepository] Persisted %d hourly observation records.", len(saved))
    return saved


def get_latest_observation(
    db: Session,
    plant_id: str,
    is_forecast: bool = False,
) -> Optional[HourlyEnvironmentalObservation]:
    """Retrieves the most recent observation for a registered plant."""
    return (
        db.query(HourlyEnvironmentalObservation)
        .filter(
            HourlyEnvironmentalObservation.plant_id == plant_id,
            HourlyEnvironmentalObservation.is_forecast == is_forecast,
        )
        .order_by(HourlyEnvironmentalObservation.observed_at.desc())
        .first()
    )


def get_hourly_history(
    db: Session,
    plant_id: str,
    hours: int = 72,
    until: Optional[datetime] = None,
) -> List[HourlyEnvironmentalObservation]:
    """
    Retrieves chronological hourly observed analysis records for a plant.
    Ordered from oldest to newest.
    """
    cutoff_end = until or datetime.now(timezone.utc).replace(tzinfo=None)
    cutoff_start = cutoff_end - timedelta(hours=hours)

    return (
        db.query(HourlyEnvironmentalObservation)
        .filter(
            HourlyEnvironmentalObservation.plant_id == plant_id,
            HourlyEnvironmentalObservation.is_forecast.is_(False),
            HourlyEnvironmentalObservation.observed_at >= cutoff_start,
            HourlyEnvironmentalObservation.observed_at <= cutoff_end,
        )
        .order_by(HourlyEnvironmentalObservation.observed_at.asc())
        .all()
    )


def get_hourly_forecast(
    db: Session,
    plant_id: str,
    days: int = 7,
    from_time: Optional[datetime] = None,
) -> List[HourlyEnvironmentalObservation]:
    """
    Retrieves chronological forward forecast hourly records for a plant.
    Ordered from earliest forecast to latest.
    """
    start_time = from_time or datetime.now(timezone.utc).replace(tzinfo=None)
    end_time = start_time + timedelta(days=days)

    return (
        db.query(HourlyEnvironmentalObservation)
        .filter(
            HourlyEnvironmentalObservation.plant_id == plant_id,
            HourlyEnvironmentalObservation.is_forecast.is_(True),
            HourlyEnvironmentalObservation.observed_at >= start_time,
            HourlyEnvironmentalObservation.observed_at <= end_time,
        )
        .order_by(HourlyEnvironmentalObservation.observed_at.asc())
        .all()
    )


def count_observations(db: Session, plant_id: Optional[str] = None) -> int:
    """Returns the total number of stored observations, optionally filtered by plant_id."""
    query = db.query(HourlyEnvironmentalObservation)
    if plant_id:
        query = query.filter(HourlyEnvironmentalObservation.plant_id == plant_id)
    return query.count()


# ─────────────────────────────────────────────────────────────────────────────
# Environmental Assessment Persistence & Query Operations
# ─────────────────────────────────────────────────────────────────────────────

def save_environmental_assessment(
    db: Session,
    assessment: EnvironmentalAssessment,
    input_observations: List[HourlyEnvironmentalObservation],
) -> EnvironmentalAssessment:
    """
    Persists an EnvironmentalAssessment and creates junction links to all input observations.
    Preserves 100% audit-grade traceability.
    """
    if input_observations:
        assessment.observations.extend(input_observations)

    db.add(assessment)
    db.commit()
    db.refresh(assessment)
    logger.info(
        "[EnvironmentalRepository] Persisted assessment %s with %d linked observations.",
        assessment.assessment_id,
        len(input_observations),
    )
    return assessment


def get_latest_assessment(
    db: Session,
    plant_id: str,
    assessment_type: Optional[str] = None,
) -> Optional[EnvironmentalAssessment]:
    """Retrieves the most recent assessment for a plant, optionally filtered by assessment_type."""
    query = db.query(EnvironmentalAssessment).filter(EnvironmentalAssessment.plant_id == plant_id)
    if assessment_type:
        query = query.filter(EnvironmentalAssessment.assessment_type == assessment_type)
    return query.order_by(EnvironmentalAssessment.assessed_at.desc()).first()


def get_assessment_by_id(db: Session, assessment_id: str) -> Optional[EnvironmentalAssessment]:
    """Retrieves an environmental assessment by its UUID."""
    return db.query(EnvironmentalAssessment).filter(EnvironmentalAssessment.assessment_id == assessment_id).first()


def count_assessments(db: Session, plant_id: Optional[str] = None) -> int:
    """Returns the total number of stored assessments, optionally filtered by plant_id."""
    query = db.query(EnvironmentalAssessment)
    if plant_id:
        query = query.filter(EnvironmentalAssessment.plant_id == plant_id)
    return query.count()

