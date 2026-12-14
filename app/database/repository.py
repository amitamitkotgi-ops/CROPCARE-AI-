"""
CROPCARE AI - Diagnostic History Repository
Module: app.database.repository

Provides clean CRUD operations over the `diagnostic_records` table.
All database interaction is isolated here — endpoints and services
call these functions and never query the ORM directly.

Functions:
    save_prediction(db, response) -> DiagnosticRecord
    get_all_predictions(db, limit) -> List[DiagnosticRecord]
    get_prediction_by_id(db, prediction_id) -> Optional[DiagnosticRecord]
"""

import logging
from datetime import datetime, timezone
from typing import List, Optional

from sqlalchemy.orm import Session

from app.api.schemas import PredictionResponse
from app.database.models import DiagnosticRecord

logger = logging.getLogger(__name__)


def save_prediction(
    db: Session,
    response: PredictionResponse,
    plant_id: Optional[str] = None,
    leaf_image_path: Optional[str] = None,
    laplacian_variance: Optional[float] = None,
    lab_histogram_json: Optional[str] = None,
    leaf_aspect_ratio: Optional[float] = None,
    is_consent_stored: bool = False,
) -> DiagnosticRecord:
    """
    Persist a completed PredictionResponse to the diagnostic_records table.

    Maps all fields from the Pydantic response model to the ORM model columns.
    Nullable severity fields are mapped to None when the prediction is for a
    healthy leaf or when leaf segmentation failed.

    Args:
        db:                  Active SQLAlchemy Session.
        response:            Validated PredictionResponse from the prediction pipeline.
        plant_id:            Optional registered Plant ID to link this diagnosis to.
        leaf_image_path:     Optional relative URI to stored leaf capture image.
        laplacian_variance:  Optional focus sharpness measure.
        lab_histogram_json:  Optional JSON string of 32-bin L* histogram.
        leaf_aspect_ratio:   Optional leaf contour aspect ratio.
        is_consent_stored:   Whether user gave consent to persist leaf capture image.

    Returns:
        The newly created and committed DiagnosticRecord ORM object.

    Raises:
        SQLAlchemyError: Propagated upward; callers should catch and log.
    """
    record = DiagnosticRecord(
        prediction_id=response.prediction_id,
        plant_id=plant_id,
        created_at=datetime.now(timezone.utc).replace(tzinfo=None),
        predicted_class=response.predicted_class,
        confidence=response.confidence,
        classification_status=response.classification_status,
        condition=response.condition,
        severity_percentage=response.severity_percentage,
        severity_tier=response.severity_tier,
        segmentation_quality_status=response.segmentation_quality_status,
        is_provisional_threshold=response.is_provisional_threshold,
        processing_time_ms=response.processing_time_ms,
        gradcam_visualization=response.gradcam_visualization,
        severity_visualization=response.severity_visualization,
        leaf_image_path=leaf_image_path,
        laplacian_variance=laplacian_variance,
        lab_histogram_json=lab_histogram_json,
        leaf_aspect_ratio=leaf_aspect_ratio,
        is_consent_stored=is_consent_stored,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    logger.info(
        "[Repository] Saved prediction: id=%s class=%s confidence=%.4f",
        record.prediction_id,
        record.predicted_class,
        record.confidence,
    )
    return record


def get_all_predictions(
    db: Session,
    limit: int = 20,
) -> List[DiagnosticRecord]:
    """
    Retrieve the most recent diagnostic records ordered by creation time (newest first).

    Args:
        db:    Active SQLAlchemy Session.
        limit: Maximum number of records to return (default 20, capped at 100).

    Returns:
        List of DiagnosticRecord ORM objects, newest first.
    """
    # Cap limit to prevent accidentally returning the entire table
    limit = min(max(1, limit), 100)
    return (
        db.query(DiagnosticRecord)
        .order_by(DiagnosticRecord.created_at.desc())
        .limit(limit)
        .all()
    )


def get_prediction_by_id(
    db: Session,
    prediction_id: str,
) -> Optional[DiagnosticRecord]:
    """
    Retrieve a single diagnostic record by its UUID prediction_id.

    Args:
        db:            Active SQLAlchemy Session.
        prediction_id: UUID string to look up.

    Returns:
        The matching DiagnosticRecord, or None if not found.
    """
    return (
        db.query(DiagnosticRecord)
        .filter(DiagnosticRecord.prediction_id == prediction_id)
        .first()
    )

