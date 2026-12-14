"""
CROPCARE AI - REST API Route Handlers
Module: app.api.endpoints

Provides endpoints for:
- GET  /api/health                      : System and model readiness diagnostics
- GET  /api/classes                     : Catalogue of recognized tomato plant health classes
- POST /api/predict                     : Multi-modal leaf diagnosis (Classification, Grad-CAM, Severity)
- GET  /api/history                     : Paginated list of persisted diagnostic records
- GET  /api/history/{prediction_id}     : Single diagnostic record by UUID prediction_id
"""

import io
import json
import logging
from pathlib import Path
from datetime import datetime, timezone
from typing import Optional
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Depends, Query, status
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool
import numpy as np
from PIL import Image

from app.core.config import settings
from app.api.schemas import (
    HealthResponse,
    ClassListResponse,
    ClassInfo,
    PredictionResponse,
    ErrorResponse,
    DiagnosticRecordResponse,
    HistoryListResponse,
    ProgressionResultResponse,
)
from app.services.model_service import model_service, CLASS_BOTANICAL_CATALOG
from app.database.session import get_db
from app.database.repository import save_prediction, get_all_predictions, get_prediction_by_id
from app.database.plant_repository import (
    get_plant_by_id,
    get_latest_plant_inspection,
    save_progression_evaluation,
)
from app.ml.progression import (
    ProgressionConfig,
    compute_laplacian_variance,
    compute_lab_histogram,
    compute_leaf_geometry,
    evaluate_capture_comparability,
    evaluate_progression_trajectory,
    save_standardized_leaf_image,
)
from app.ml.severity import extract_leaf_mask

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["Diagnosis & System"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="System and Model Health Status",
    description="Returns current service status, device placement, loaded classes, and model readiness."
)
async def get_health() -> HealthResponse:
    """Returns runtime health and loaded model diagnostics."""
    if not model_service.is_loaded:
        return HealthResponse(
            status="degraded",
            model_loaded=False,
            device="none",
            torch_version="none",
            total_classes=0,
            classes=[],
            checkpoint_epoch=None,
            uptime_seconds=model_service.get_uptime_seconds()
        )

    return HealthResponse(
        status="ok",
        model_loaded=True,
        device=str(model_service.device),
        torch_version=str(model_service.checkpoint.get("extra_meta", {}).get("torch_version", "2.x")),
        total_classes=len(model_service.class_names),
        classes=model_service.class_names,
        checkpoint_epoch=model_service.checkpoint.get("epoch"),
        uptime_seconds=model_service.get_uptime_seconds()
    )


@router.get(
    "/readiness",
    summary="Safe Asset and Service Readiness Diagnostics",
    description="Returns non-sensitive availability flags for required ML/RAG assets and optional external services.",
)
async def get_readiness():
    from app.core.asset_verifier import check_asset_readiness

    diagnostics = check_asset_readiness()
    return {
        "status": "ready" if (diagnostics["required_assets_ready"] and model_service.is_loaded) else "degraded",
        "model_loaded": bool(model_service.is_loaded),
        **diagnostics,
    }


@router.get(
    "/classes",
    response_model=ClassListResponse,
    summary="List Supported Tomato Disease Classes",
    description="Returns the list of 5 supported tomato plant pathology classes with botanical etiology."
)
async def list_classes() -> ClassListResponse:
    """Returns botanical metadata and label mappings for all 5 tomato classes."""
    catalog: dict[str, ClassInfo] = {}

    for cname, meta in CLASS_BOTANICAL_CATALOG.items():
        catalog[cname] = ClassInfo(
            index=meta["index"],
            common_name=meta["common_name"],
            scientific_name=meta["scientific_name"],
            pathogen_type=meta["pathogen_type"],
            condition=meta["condition"]
        )

    return ClassListResponse(
        total_classes=len(catalog),
        classes=model_service.class_names or list(catalog.keys()),
        class_to_idx=model_service.class_to_idx or {k: v["index"] for k, v in catalog.items()},
        class_catalog=catalog
    )


@router.post(
    "/predict",
    response_model=PredictionResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid file upload or unsupported image format"},
        422: {"model": ErrorResponse, "description": "Unprocessable image content or resolution too low"},
        500: {"model": ErrorResponse, "description": "Internal diagnostic execution failure"},
        503: {"model": ErrorResponse, "description": "Model not loaded or service unavailable"}
    },
    summary="Predict Tomato Foliar Disease & Severity",
    description=(
        "Accepts a single tomato leaf image upload. Computes MobileNetV3-Small classification, "
        "generates a Grad-CAM visual attention map, and calculates foliar lesion surface area severity."
    )
)
async def predict_disease(
    file: UploadFile = File(..., description="Uploaded tomato leaf image file (.jpg, .png, .webp)"),
    plant_id: Optional[str] = Form(None, description="Optional registered Plant ID to link diagnosis"),
    consent_store_leaf: bool = Form(False, description="User consent to persist standardized leaf photograph"),
    db: Session = Depends(get_db),
) -> PredictionResponse:
    """
    Executes full multi-modal diagnostic pipeline on an uploaded leaf image:
    1. Validates format, MIME type, and buffer size
    2. Runs inference in non-blocking worker threadpool
    3. Produces classification, attention overlay, and quantitative severity metrics
    4. Evaluates capture comparability and progression trajectory if linked to a registered Plant ID
    5. Persists the result to the SQLite database
    """
    if not model_service.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Diagnostic model is not loaded. Please ensure application startup succeeded."
        )

    filename = file.filename or "upload.jpg"
    ext = Path(filename).suffix.lower()

    # 1. Extension validation
    if ext and ext not in settings.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file extension '{ext}'. Allowed: {sorted(list(settings.ALLOWED_EXTENSIONS))}"
        )

    # 2. MIME type validation (when supplied by client)
    content_type = file.content_type
    if content_type and content_type not in settings.ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported MIME type '{content_type}'. Must be image/jpeg, image/png, or image/webp."
        )

    # 3. Read image buffer
    try:
        image_bytes = await file.read()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read uploaded image buffer: {str(e)}"
        )

    if not image_bytes or len(image_bytes) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file buffer is empty (0 bytes)."
        )

    # Parse optional Form parameters safely
    actual_plant_id: Optional[str] = None
    if isinstance(plant_id, str) and plant_id.strip():
        actual_plant_id = plant_id.strip()

    actual_consent: bool = False
    if isinstance(consent_store_leaf, bool):
        actual_consent = consent_store_leaf
    elif isinstance(consent_store_leaf, str):
        actual_consent = consent_store_leaf.lower() in ("true", "1", "yes")

    # Validate plant exists if plant_id provided and db session available
    if actual_plant_id and isinstance(db, Session):
        plant_record = get_plant_by_id(db, actual_plant_id)
        if not plant_record:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Registered plant '{actual_plant_id}' not found. Please register plant before linking inspections."
            )

    # 4. Offload CPU/GPU inference to Starlette threadpool (non-blocking for async loop)
    try:
        response = await run_in_threadpool(model_service.predict, image_bytes, filename)
    except ValueError as ve:
        # Client validation error (resolution too small, unprocessable image, etc.)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(ve)
        )
    except Exception as e:
        # Unexpected server-side processing error
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Diagnostic inference failed: {str(e)}"
        )

    # 5. Extract capture descriptors & check previous inspection
    leaf_image_uri: Optional[str] = None
    lap_var: Optional[float] = None
    lab_hist_json: Optional[str] = None
    leaf_ar: Optional[float] = None
    latest_rec_before_insert = None
    img_rgb: Optional[np.ndarray] = None
    leaf_mask: Optional[np.ndarray] = None

    if actual_plant_id:
        response.plant_id = actual_plant_id

        if isinstance(db, Session):
            latest_rec_before_insert = get_latest_plant_inspection(db, actual_plant_id)

        try:
            pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            img_rgb = np.array(pil_img, dtype=np.uint8)

            lap_var = compute_laplacian_variance(img_rgb)
            leaf_mask, _ = extract_leaf_mask(img_rgb)
            lab_hist = compute_lab_histogram(img_rgb, mask=leaf_mask)
            lab_hist_json = json.dumps(lab_hist.flatten().tolist())
            leaf_ar, _, _ = compute_leaf_geometry(leaf_mask)

            if actual_consent:
                leaf_filename = f"{response.prediction_id}_leaf.jpg"
                leaf_disk_path = settings.LEAF_CAPTURES_DIR / leaf_filename
                save_standardized_leaf_image(img_rgb, leaf_disk_path, max_dim=800)
                leaf_image_uri = f"/static/predictions/leaf_captures/{leaf_filename}"
        except Exception as cv_err:
            logger.warning("[Endpoints] Capture descriptors calculation failed: %s", cv_err)

    # 6. Persist DiagnosticRecord to database (must exist prior to ProgressionEvaluation FK)
    try:
        if isinstance(db, Session):
            save_prediction(
                db=db,
                response=response,
                plant_id=actual_plant_id,
                leaf_image_path=leaf_image_uri,
                laplacian_variance=lap_var,
                lab_histogram_json=lab_hist_json,
                leaf_aspect_ratio=leaf_ar,
                is_consent_stored=actual_consent,
            )
    except Exception as db_err:
        logger.warning(
            "[Endpoints] DB persistence failed for prediction_id=%s — %s",
            response.prediction_id,
            str(db_err),
        )

    # 7. Evaluate and Persist ProgressionEvaluation (now that DiagnosticRecord is committed)
    if actual_plant_id and isinstance(db, Session):
        try:
            prog_cfg = ProgressionConfig.from_json(settings.PROGRESSION_CONFIG_PATH)

            if latest_rec_before_insert:
                now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
                dt_days = max(0.0, (now_utc - latest_rec_before_insert.created_at).total_seconds() / 86400.0)

                prev_img_rgb = None
                if latest_rec_before_insert.leaf_image_path:
                    rel_sub = latest_rec_before_insert.leaf_image_path.replace("/static/", "")
                    prev_disk_path = settings.PROJECT_ROOT / "models" / rel_sub
                    if prev_disk_path.exists():
                        try:
                            prev_img_rgb = np.array(
                                Image.open(prev_disk_path).convert("RGB"),
                                dtype=np.uint8
                            )
                        except Exception:
                            prev_img_rgb = None

                comp_score, is_comp, warns, _ = evaluate_capture_comparability(
                    image1_rgb=prev_img_rgb,
                    image2_rgb=img_rgb,
                    mask1=extract_leaf_mask(prev_img_rgb)[0] if prev_img_rgb is not None else None,
                    mask2=leaf_mask,
                    sigma1=latest_rec_before_insert.laplacian_variance,
                    sigma2=lap_var,
                    config=prog_cfg
                )

                prog_eval = evaluate_progression_trajectory(
                    baseline_condition=latest_rec_before_insert.condition,
                    baseline_severity=latest_rec_before_insert.severity_percentage,
                    current_condition=response.condition,
                    current_severity=response.severity_percentage,
                    elapsed_days=dt_days,
                    comparability_score=comp_score,
                    is_comparable=is_comp,
                    warnings=warns,
                    config=prog_cfg
                )

                save_progression_evaluation(
                    db=db,
                    current_prediction_id=response.prediction_id,
                    baseline_prediction_id=latest_rec_before_insert.prediction_id,
                    plant_id=actual_plant_id,
                    elapsed_days=prog_eval["elapsed_days"],
                    delta_severity_percentage=prog_eval["delta_severity_percentage"],
                    daily_progression_rate=prog_eval["daily_progression_rate"],
                    progression_status=prog_eval["progression_status"],
                    capture_reliability_score=prog_eval["capture_reliability_score"],
                    is_comparable=prog_eval["is_comparable"],
                    condition_warnings=prog_eval["condition_warnings"],
                )

                response.progression = ProgressionResultResponse(**prog_eval)
            else:
                # Baseline Established for this plant specimen
                response.progression = ProgressionResultResponse(
                    progression_status="Baseline Established",
                    delta_severity_percentage=None,
                    daily_progression_rate=None,
                    elapsed_days=0.0,
                    capture_reliability_score=1.0,
                    is_comparable=True,
                    condition_warnings=[],
                    specimen_scope="plant_level",
                    disclaimer=prog_cfg.provisional_disclaimer,
                    observation_summary=(
                        "Baseline photographic observation established for this registered plant. "
                        "Subsequent visits will estimate longitudinal foliar trajectory."
                    ),
                )
        except Exception as prog_err:
            logger.warning("[Endpoints] Progression calculation failed: %s", prog_err)

    return response


@router.get(
    "/history",
    response_model=HistoryListResponse,
    summary="List Recent Diagnostic History",
    description=(
        "Returns the most recent persisted diagnostic records ordered newest-first. "
        "Use the `limit` query parameter (1–100) to control how many records are returned."
    ),
)
async def list_history(
    limit: int = Query(default=20, ge=1, le=100, description="Maximum records to return (1–100)"),
    db: Session = Depends(get_db),
) -> HistoryListResponse:
    """Returns paginated diagnostic history from the SQLite persistence store."""
    records = get_all_predictions(db, limit=limit)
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
            )
        )
    return HistoryListResponse(total=len(serialized), limit=limit, records=serialized)


@router.get(
    "/history/{prediction_id}",
    response_model=DiagnosticRecordResponse,
    responses={
        404: {"model": ErrorResponse, "description": "Prediction ID not found in history"}
    },
    summary="Retrieve Single Diagnostic Record",
    description="Returns the full persisted diagnostic record for a given UUID prediction_id.",
)
async def get_history_record(
    prediction_id: str,
    db: Session = Depends(get_db),
) -> DiagnosticRecordResponse:
    """Returns one diagnostic record by its UUID prediction_id, or 404 if not found."""
    rec = get_prediction_by_id(db, prediction_id)
    if rec is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No diagnostic record found for prediction_id='{prediction_id}'."
        )
    return DiagnosticRecordResponse(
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
    )

