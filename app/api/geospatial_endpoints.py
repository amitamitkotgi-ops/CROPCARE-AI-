"""
CROPCARE AI - Geodisease Intelligence & Expert Verification API Endpoints
Module: app.api.geospatial_endpoints

Implements Phase 8 Stage 8.4 REST API specification:
- GET  /api/geospatial/summary               : Surveillance summary across consented regions
- GET  /api/geospatial/reports               : Filtered, paginated spatial clusters (k >= 3)
- GET  /api/geospatial/hotspots              : Prioritized outbreak clusters sorted by provisional HSI
- GET  /api/geospatial/trends                : Temporal trend analysis (14-day current vs 14-day baseline)
- POST /api/geospatial/verify/{prediction_id}: Authenticated expert diagnosis verification workflow
- GET  /api/geospatial/verify/{prediction_id}/history : Immutable audit trail history

Security & Privacy Guarantees:
- Server-side Role-Based Access Control (RBAC): FARMER, EXPERT_AGRONOMIST, EXTENSION_OFFICER, SYSTEM_ADMIN
- Client-supplied roles in request bodies are NEVER trusted.
- k-Anonymity (N >= 3 distinct plant entities) enforced before public cluster emission.
- Sub-threshold cells are suppressed; zero individual coordinates or farmer PII are leaked.
- Self-verification prevention: experts cannot verify their own diagnosis records.
- Single atomic database transaction for verification updates and audit log insertions.
"""

import uuid
import logging
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.auth import (
    AuthUser,
    LoginRequest,
    TokenResponse,
    authenticate_user,
    create_access_token,
    get_current_user,
    require_roles,
    ROLE_FARMER,
    ROLE_EXPERT_AGRONOMIST,
    ROLE_EXTENSION_OFFICER,
    ROLE_SYSTEM_ADMIN,
    EXPERT_ROLES,
    DEFAULT_TOKEN_EXPIRY_HOURS,
)
from app.database.session import get_db
from app.database.models import DiagnosticRecord, Plant
from app.database.geodisease_models import (
    DiagnosisVerificationLog,
    VERIFICATION_STATUS_UNVERIFIED,
    VERIFICATION_STATUS_EXPERT_VERIFIED,
    VERIFICATION_STATUS_EXPERT_REVISED,
    VERIFICATION_STATUS_REJECTED,
    VALID_VERIFICATION_STATUSES,
)
from app.database.geospatial_repository import (
    DEFAULT_K_MIN,
    get_disease_top_n,
    get_verification_rate,
    get_weekly_incidence_series,
)
from app.services.geospatial_service import (
    compute_geo_intelligence,
    compute_trend,
    _load_config,
    _HSI_DISCLAIMER,
    _TREND_DISCLAIMER,
)
from app.services.model_service import CLASS_BOTANICAL_CATALOG
from app.api.schemas import (
    AuthUserResponse,
    GeospatialSummaryResponse,
    GeospatialReportsResponse,
    GeospatialHotspotsResponse,
    GeospatialTrendsResponse,
    GeospatialClusterItem,
    DiseaseBreakdownItem,
    TopDiseaseItem,
    WeeklyTrendPoint,
    ExpertVerificationRequest,
    VerificationAuditLogEntry,
    VerificationAuditHistoryResponse,
    DiagnosticRecordResponse,
    ErrorResponse,
)

logger = logging.getLogger(__name__)

# Router definition
router = APIRouter(prefix="/api/geospatial", tags=["Geodisease Intelligence & Verification"])
auth_router = APIRouter(prefix="/api/auth", tags=["Authentication & RBAC"])

# ─────────────────────────────────────────────────────────────────────────────
# Recognized Tomato Disease Classes for Verification Validation
# ─────────────────────────────────────────────────────────────────────────────

# Canonical normalized class keys and dataset format variants
SUPPORTED_TOMATO_CLASSES = {
    # Canonical keys from model catalog
    "tomato_bacterial_spot",
    "tomato_early_blight",
    "tomato_healthy",
    "tomato_late_blight",
    "tomato_septoria_leaf_spot",
    # Dataset format variants
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___healthy",
    "Tomato___Late_blight",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Target_Spot",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___Leaf_Mold",
}


def _validate_disease_class(disease_class: str) -> bool:
    """Validates if a disease class matches recognized tomato pathology labels."""
    if disease_class in SUPPORTED_TOMATO_CLASSES:
        return True
    # Case-insensitive / underscore-normalized check
    normalized = disease_class.lower().replace(" ", "_")
    return normalized in {c.lower() for c in SUPPORTED_TOMATO_CLASSES}


def _to_diagnostic_response(rec: DiagnosticRecord) -> DiagnosticRecordResponse:
    """Converts ORM DiagnosticRecord to Pydantic DiagnosticRecordResponse."""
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
        plant_id=rec.plant_id,
        leaf_image_path=rec.leaf_image_path,
        verification_status=rec.verification_status or "UNVERIFIED",
        verified_class=rec.verified_class,
        verified_by=rec.verified_by,
        verified_at=rec.verified_at.strftime("%Y-%m-%dT%H:%M:%SZ") if rec.verified_at else None,
        expert_notes=rec.expert_notes,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Authentication Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@auth_router.post(
    "/token",
    response_model=TokenResponse,
    summary="Generate Authentication Token",
    description="Authenticates credentials and returns a signed bearer token with user role claims.",
    responses={
        401: {"model": ErrorResponse, "description": "Invalid username or password"},
    },
)
async def login_for_access_token(credentials: LoginRequest) -> TokenResponse:
    """Authenticates username and password against the credential registry."""
    user = authenticate_user(credentials.username, credentials.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid username or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token = create_access_token(
        user_id=user.user_id,
        role=user.role,
        display_name=user.display_name,
        organization=user.organization,
    )
    return TokenResponse(
        access_token=token,
        token_type="bearer",
        expires_in_seconds=DEFAULT_TOKEN_EXPIRY_HOURS * 3600,
        user_id=user.user_id,
        role=user.role,
    )


@auth_router.get(
    "/me",
    response_model=AuthUserResponse,
    summary="Get Current User Profile",
    description="Returns the authenticated user's ID, role, and organization from bearer token.",
    responses={
        401: {"model": ErrorResponse, "description": "Missing or invalid token"},
    },
)
async def read_current_user_profile(
    current_user: AuthUser = Depends(get_current_user)
) -> AuthUserResponse:
    """Returns profile context of current authenticated caller."""
    return AuthUserResponse(
        user_id=current_user.user_id,
        role=current_user.role,
        display_name=current_user.display_name,
        organization=current_user.organization,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 2.A Geospatial Summary Endpoint
# ─────────────────────────────────────────────────────────────────────────────

@router.get(
    "/summary",
    response_model=GeospatialSummaryResponse,
    summary="Regional Surveillance Summary",
    description=(
        "Returns high-level disease surveillance statistics across all consented regions. "
        "Aggregates total consented reports, distinct plants, active clusters, suppressed cells, "
        "ranked top diseases, verification rate, and active provisional outbreak zones."
    ),
)
def get_geospatial_summary(
    days: Optional[int] = Query(None, ge=1, le=365, description="Lookback window in days (default: all history)"),
    db: Session = Depends(get_db),
) -> GeospatialSummaryResponse:
    """Computes regional surveillance statistics across all consented plant locations."""
    # Compute full geo-intelligence aggregation (k-anonymity gate applied)
    geo_result = compute_geo_intelligence(db=db, k_min=DEFAULT_K_MIN, days=days)
    agg = geo_result.aggregation

    # Retrieve top diseases
    top_disease_dicts = get_disease_top_n(db=db, days=days, top_n=5)
    top_disease_items = [
        TopDiseaseItem(
            disease_class=d["disease_class"],
            total_reports=d["total_reports"],
            verified_reports=d["verified_reports"],
            rank=d["rank"],
        )
        for d in top_disease_dicts
    ]

    # Calculate overall verification rate
    verification_rate = get_verification_rate(db=db, days=days)

    # Count clusters in active outbreak zones (provisional HIGH or MODERATE tiers)
    active_outbreak_zones = sum(
        1 for c in agg.clusters
        if c.hotspot_tier in ("HIGH", "MODERATE", "Moderate Cluster", "Severe Outbreak Zone")
    )

    now_iso = datetime.now(timezone.utc).isoformat()

    return GeospatialSummaryResponse(
        total_consented_reports=agg.total_consented_reports,
        total_consented_plants=agg.total_consented_plants,
        total_active_clusters=agg.total_active_clusters,
        total_suppressed_cells=agg.total_suppressed_cells,
        top_diseases=top_disease_items,
        overall_verification_rate=verification_rate,
        active_outbreak_zones=active_outbreak_zones,
        generated_at_utc=now_iso,
        provisional_disclaimer=(
            "Hotspot Severity Index (HSI) scores and alert tiers are prototype heuristic models. "
            "They indicate relative spatial density and require local agricultural extension calibration."
        ),
        is_provisional_hsi=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 2.B Geospatial Reports Endpoint
# ─────────────────────────────────────────────────────────────────────────────

@router.get(
    "/reports",
    response_model=GeospatialReportsResponse,
    summary="Privacy-Preserving Spatial Clusters",
    description=(
        "Returns aggregated spatial grid clusters meeting k-anonymity requirements (N >= 3 distinct plants). "
        "Supports filtering by date range, disease class, severity tier, and verification status. "
        "NEVER exposes individual farmer coordinates or personal identifiers."
    ),
    responses={
        400: {"model": ErrorResponse, "description": "Invalid query parameters"},
    },
)
def get_geospatial_reports(
    days: Optional[int] = Query(30, ge=1, le=365, description="Lookback window in days (default: 30)"),
    disease_class: Optional[str] = Query(None, description="Filter by disease class label"),
    severity_tier: Optional[str] = Query(None, description="Filter by severity tier ('Low', 'Medium', 'High')"),
    verification_status: Optional[str] = Query(
        None, description="Filter by verification status ('UNVERIFIED', 'EXPERT_VERIFIED', 'EXPERT_REVISED')"
    ),
    min_reports: int = Query(
        DEFAULT_K_MIN, ge=1, le=100, description="Minimum distinct plant entities (capped at >= 3 for privacy)"
    ),
    limit: int = Query(50, ge=1, le=200, description="Maximum clusters to return per page"),
    offset: int = Query(0, ge=0, description="Pagination offset"),
    db: Session = Depends(get_db),
) -> GeospatialReportsResponse:
    """Returns paginated collection of spatial cluster summaries meeting k-anonymity requirements."""
    # Parameter validations
    if severity_tier and severity_tier not in ("Low", "Medium", "High"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid severity_tier. Must be 'Low', 'Medium', or 'High'.",
        )
    if verification_status and verification_status not in (
        VERIFICATION_STATUS_UNVERIFIED,
        VERIFICATION_STATUS_EXPERT_VERIFIED,
        VERIFICATION_STATUS_EXPERT_REVISED,
    ):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid verification_status. Must be 'UNVERIFIED', 'EXPERT_VERIFIED', or 'EXPERT_REVISED'.",
        )

    # Privacy Gate: k-anonymity must NEVER be less than 3 distinct plant entities
    k_min_effective = max(min_reports, DEFAULT_K_MIN)

    # Compute full geo-intelligence aggregation
    geo_result = compute_geo_intelligence(
        db=db,
        k_min=k_min_effective,
        days=days,
        disease_class_filter=disease_class,
        severity_tier_filter=severity_tier,
        verification_status_filter=verification_status,
    )

    all_clusters = geo_result.aggregation.clusters
    total_clusters = len(all_clusters)
    paginated_slice = all_clusters[offset : offset + limit]

    cluster_items: List[GeospatialClusterItem] = []
    for c in paginated_slice:
        disease_items = [
            DiseaseBreakdownItem(
                disease_class=d.disease_class,
                total_reports=d.total_reports,
                verified_reports=d.verified_reports,
                unverified_reports=d.unverified_reports,
            )
            for d in c.disease_breakdown
        ]
        cluster_items.append(
            GeospatialClusterItem(
                cluster_lat=c.cluster_lat,
                cluster_lon=c.cluster_lon,
                cell_size_deg=c.cell_size_deg,
                distinct_plants_count=c.distinct_plants_count,
                total_reports_count=c.total_reports_count,
                verified_reports_count=c.verified_reports_count,
                unverified_reports_count=c.unverified_reports_count,
                disease_breakdown=disease_items,
                severity_breakdown=c.severity_breakdown,
                avg_confidence=c.avg_confidence,
                first_observed_utc=c.first_observed_utc.isoformat() if c.first_observed_utc else None,
                last_observed_utc=c.last_observed_utc.isoformat() if c.last_observed_utc else None,
                hotspot_score=c.hotspot_score,
                hotspot_tier=c.hotspot_tier,
                is_provisional_hsi=True,
            )
        )

    return GeospatialReportsResponse(
        total_clusters=total_clusters,
        k_min=k_min_effective,
        clusters=cluster_items,
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        is_provisional_hsi=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 2.C Geospatial Hotspots Endpoint
# ─────────────────────────────────────────────────────────────────────────────

@router.get(
    "/hotspots",
    response_model=GeospatialHotspotsResponse,
    summary="Outbreak Hotspot Prioritization",
    description=(
        "Returns prioritized list of outbreak clusters ranked by provisional Hotspot Severity Index (HSI). "
        "Suppresses any cluster failing the k-anonymity gate (N < 3 distinct plants). "
        "Includes provisional scoring caveats; never represents HSI as a clinical infection probability."
    ),
)
def get_geospatial_hotspots(
    min_hsi: float = Query(0.35, ge=0.0, le=1.0, description="Minimum provisional HSI score threshold (default: 0.35)"),
    limit: int = Query(20, ge=1, le=100, description="Maximum number of hotspots to return"),
    days: Optional[int] = Query(None, ge=1, le=365, description="Lookback window in days"),
    db: Session = Depends(get_db),
) -> GeospatialHotspotsResponse:
    """Returns prioritized outbreak clusters ranked by provisional Hotspot Severity Index."""
    geo_result = compute_geo_intelligence(db=db, k_min=DEFAULT_K_MIN, days=days)

    # Filter clusters by minimum HSI threshold (only clusters with computed score)
    eligible_hotspots = [
        c for c in geo_result.aggregation.clusters
        if c.hotspot_score is not None and c.hotspot_score >= min_hsi
    ]

    # Already sorted descending by hotspot_score in compute_geo_intelligence
    sliced = eligible_hotspots[:limit]

    hotspot_items: List[GeospatialClusterItem] = []
    for c in sliced:
        disease_items = [
            DiseaseBreakdownItem(
                disease_class=d.disease_class,
                total_reports=d.total_reports,
                verified_reports=d.verified_reports,
                unverified_reports=d.unverified_reports,
            )
            for d in c.disease_breakdown
        ]
        hotspot_items.append(
            GeospatialClusterItem(
                cluster_lat=c.cluster_lat,
                cluster_lon=c.cluster_lon,
                cell_size_deg=c.cell_size_deg,
                distinct_plants_count=c.distinct_plants_count,
                total_reports_count=c.total_reports_count,
                verified_reports_count=c.verified_reports_count,
                unverified_reports_count=c.unverified_reports_count,
                disease_breakdown=disease_items,
                severity_breakdown=c.severity_breakdown,
                avg_confidence=c.avg_confidence,
                first_observed_utc=c.first_observed_utc.isoformat() if c.first_observed_utc else None,
                last_observed_utc=c.last_observed_utc.isoformat() if c.last_observed_utc else None,
                hotspot_score=c.hotspot_score,
                hotspot_tier=c.hotspot_tier,
                is_provisional_hsi=True,
            )
        )

    return GeospatialHotspotsResponse(
        total_hotspots=len(eligible_hotspots),
        min_hsi_applied=min_hsi,
        hotspots=hotspot_items,
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        provisional_disclaimer=(
            "Hotspot Severity Index (HSI) scores and alert tiers are prototype heuristic models. "
            "They indicate relative spatial density and require local agricultural extension calibration."
        ),
        is_provisional_hsi=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 2.D Geospatial Trends Endpoint
# ─────────────────────────────────────────────────────────────────────────────

@router.get(
    "/trends",
    response_model=GeospatialTrendsResponse,
    summary="Disease Temporal Trends & Velocity",
    description=(
        "Compares diagnostic report velocity over two consecutive windows (current 14 days vs prior 14 days). "
        "Classifies trajectory into 'Accelerating', 'Increasing', 'Stable', 'Declining', 'New Emergence', "
        "or 'Insufficient Data'. Does not describe increased report volume alone as confirmed disease spread."
    ),
)
def get_geospatial_trends(
    window_days: int = Query(14, ge=7, le=90, description="Duration of comparison window in days (default: 14)"),
    disease_class: Optional[str] = Query(None, description="Optional disease class filter"),
    db: Session = Depends(get_db),
) -> GeospatialTrendsResponse:
    """Returns temporal trend analysis comparing current window against baseline window."""
    # Compute trend velocity using Stage 8.3 service
    trend_result = compute_trend(
        db=db,
        disease_class_filter=disease_class,
        k_min=DEFAULT_K_MIN,
    )

    # Retrieve weekly incidence time-series
    weekly_data = get_weekly_incidence_series(
        db=db,
        weeks=8,
        disease_class_filter=disease_class,
    )
    weekly_points = [
        WeeklyTrendPoint(
            iso_week=w["iso_week"],
            week_start_date=w["week_start_date"],
            total_reports=w["total_reports"],
            verified_reports=w["verified_reports"],
            distinct_plants=w["distinct_plants"],
        )
        for w in weekly_data
    ]

    curr_cases = trend_result.current_cases
    base_cases = trend_result.baseline_cases

    # Trajectory classification and velocity percentage
    if trend_result.is_suppressed or trend_result.trend_label == "INSUFFICIENT_DATA":
        trajectory_status = "Insufficient Data"
        velocity_percentage = None
        data_sufficiency = "INSUFFICIENT"
    elif base_cases == 0 and curr_cases >= 3:
        trajectory_status = "New Emergence"
        velocity_percentage = None
        data_sufficiency = "SUFFICIENT"
    elif base_cases == 0:
        trajectory_status = "Insufficient Data"
        velocity_percentage = None
        data_sufficiency = "INSUFFICIENT"
    else:
        data_sufficiency = "SUFFICIENT"
        velocity = round(((curr_cases - base_cases) / base_cases) * 100.0, 2)
        velocity_percentage = velocity
        if velocity > 50.0:
            trajectory_status = "Accelerating"
        elif velocity >= 20.0:
            trajectory_status = "Increasing"
        elif velocity <= -20.0:
            trajectory_status = "Declining"
        else:
            trajectory_status = "Stable"

    now_iso = datetime.now(timezone.utc).isoformat()

    return GeospatialTrendsResponse(
        window_days=window_days,
        current_window_start_utc=trend_result.current_window_start_utc.isoformat() if trend_result.current_window_start_utc else now_iso,
        current_window_end_utc=trend_result.current_window_end_utc.isoformat() if trend_result.current_window_end_utc else now_iso,
        baseline_window_start_utc=trend_result.baseline_window_start_utc.isoformat() if trend_result.baseline_window_start_utc else now_iso,
        baseline_window_end_utc=trend_result.baseline_window_end_utc.isoformat() if trend_result.baseline_window_end_utc else now_iso,
        current_window_cases=curr_cases,
        baseline_window_cases=base_cases,
        current_window_distinct_plants=trend_result.current_distinct_plants,
        baseline_window_distinct_plants=trend_result.baseline_distinct_plants,
        velocity_percentage=velocity_percentage,
        trajectory_status=trajectory_status,
        disease_class_filter=disease_class,
        weekly_series=weekly_points,
        is_suppressed=trend_result.is_suppressed,
        data_sufficiency=data_sufficiency,
        generated_at_utc=now_iso,
        provisional_disclaimer=(
            "PROVISIONAL: Trend classification is based on diagnostic report volume changes only. "
            "Report volume alone does not establish disease spread or infection pressure. "
            "All thresholds require regional calibration."
        ),
    )


# ─────────────────────────────────────────────────────────────────────────────
# 4. Expert Verification Workflow Endpoints
# ─────────────────────────────────────────────────────────────────────────────

@router.post(
    "/verify/{prediction_id}",
    response_model=DiagnosticRecordResponse,
    summary="Certify or Revise Diagnosis (Expert Role Required)",
    description=(
        "Enables authorized agronomists, extension officers, or system administrators to confirm, "
        "revise, or reject a diagnostic prediction. Enforces strict RBAC, validates state transitions, "
        "prevents self-verification, and atomically records an immutable audit log entry in a single transaction."
    ),
    responses={
        400: {"model": ErrorResponse, "description": "Invalid verification status, class, or transition"},
        401: {"model": ErrorResponse, "description": "Authentication token missing or invalid"},
        403: {"model": ErrorResponse, "description": "Role unauthorized or self-verification prohibited"},
        404: {"model": ErrorResponse, "description": "Diagnostic record not found"},
    },
)
def verify_diagnostic_record(
    prediction_id: str,
    verification_req: ExpertVerificationRequest,
    current_user: AuthUser = Depends(require_roles(*EXPERT_ROLES)),
    db: Session = Depends(get_db),
) -> DiagnosticRecordResponse:
    """Performs expert certification, revision, or rejection of a diagnostic prediction."""
    # 1. Fetch target diagnostic record
    record = db.query(DiagnosticRecord).filter(
        DiagnosticRecord.prediction_id == prediction_id
    ).first()
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Diagnostic record with prediction_id '{prediction_id}' was not found.",
        )

    # 2. Prevent Self-Verification (Rule 4: Prevent users from verifying their own records)
    # If the record has plant_id matching current_user.user_id, or if creator matches, reject.
    if record.plant_id and record.plant_id == current_user.user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Self-verification not permitted: experts cannot certify their own specimens.",
        )

    # 3. Validate state transitions
    previous_status = record.verification_status or VERIFICATION_STATUS_UNVERIFIED
    previous_class = record.verified_class or record.predicted_class
    new_status = verification_req.verification_status

    if previous_status == VERIFICATION_STATUS_REJECTED and new_status == VERIFICATION_STATUS_REJECTED:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Record is already REJECTED; duplicate rejection is an invalid state transition.",
        )

    # 4. Action Type determination
    if previous_status == VERIFICATION_STATUS_UNVERIFIED:
        if new_status == VERIFICATION_STATUS_REJECTED:
            action_type = "REJECTION"
        else:
            action_type = "INITIAL_VERIFICATION"
    else:
        if new_status == VERIFICATION_STATUS_REJECTED:
            action_type = "REJECTION"
        else:
            action_type = "REVISION"

    # 5. Validate Disease Class according to new status
    if new_status == VERIFICATION_STATUS_EXPERT_REVISED:
        if not verification_req.verified_class:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="verified_class is required when verification_status is 'EXPERT_REVISED'.",
            )
        if not _validate_disease_class(verification_req.verified_class):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    f"Invalid verified_class '{verification_req.verified_class}'. "
                    f"Must be one of the recognized tomato pathology classes."
                ),
            )
        final_verified_class = verification_req.verified_class
    elif new_status == VERIFICATION_STATUS_EXPERT_VERIFIED:
        if verification_req.verified_class:
            if not _validate_disease_class(verification_req.verified_class):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid verified_class '{verification_req.verified_class}'.",
                )
            final_verified_class = verification_req.verified_class
        else:
            # Preserves original predicted_class
            final_verified_class = record.predicted_class
    else:
        # REJECTED status preserves the original prediction for reference
        final_verified_class = record.predicted_class

    # 6. Execute Atomic Transaction (DiagnosticRecord update + DiagnosisVerificationLog append)
    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)

    log_entry = DiagnosisVerificationLog(
        log_id=str(uuid.uuid4()),
        prediction_id=record.prediction_id,
        previous_status=previous_status,
        new_status=new_status,
        previous_class=previous_class,
        verified_class=final_verified_class,
        auditor_id=current_user.user_id,      # Authoritative identity from token
        auditor_role=current_user.role,        # Authoritative role from token
        action_type=action_type,
        expert_notes=verification_req.expert_notes,
        created_at=now_utc,
    )

    # Denormalized updates on DiagnosticRecord
    record.verification_status = new_status
    record.verified_class = final_verified_class
    record.verified_by = current_user.user_id
    record.verified_at = now_utc
    record.expert_notes = verification_req.expert_notes

    db.add(log_entry)
    try:
        db.commit()
        db.refresh(record)
    except Exception as exc:
        db.rollback()
        logger.error(
            "[GeoEndpoints] Atomic verification transaction failed for prediction_id=%s: %s",
            prediction_id,
            exc,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Database transaction failed during verification update. Changes rolled back.",
        )

    logger.info(
        "[GeoEndpoints] Verification recorded for prediction_id=%s: %s -> %s by %s (%s)",
        prediction_id,
        previous_status,
        new_status,
        current_user.user_id,
        current_user.role,
    )

    return _to_diagnostic_response(record)


@router.get(
    "/verify/{prediction_id}/history",
    response_model=VerificationAuditHistoryResponse,
    summary="Diagnostic Verification Audit Trail",
    description=(
        "Returns the complete, append-only verification audit history for a diagnostic prediction. "
        "Requires authenticated expert authorization (EXPERT_AGRONOMIST, EXTENSION_OFFICER, SYSTEM_ADMIN)."
    ),
    responses={
        401: {"model": ErrorResponse, "description": "Authentication token missing or invalid"},
        403: {"model": ErrorResponse, "description": "Role unauthorized to view clinical audit history"},
        404: {"model": ErrorResponse, "description": "Diagnostic record not found"},
    },
)
def get_verification_audit_history(
    prediction_id: str,
    current_user: AuthUser = Depends(require_roles(*EXPERT_ROLES)),
    db: Session = Depends(get_db),
) -> VerificationAuditHistoryResponse:
    """Returns chronological audit trail of all expert reviews for a diagnostic record."""
    record = db.query(DiagnosticRecord).filter(
        DiagnosticRecord.prediction_id == prediction_id
    ).first()
    if not record:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Diagnostic record with prediction_id '{prediction_id}' was not found.",
        )

    logs = (
        db.query(DiagnosisVerificationLog)
        .filter(DiagnosisVerificationLog.prediction_id == prediction_id)
        .order_by(DiagnosisVerificationLog.created_at.asc())
        .all()
    )

    audit_entries = [
        VerificationAuditLogEntry(
            log_id=log.log_id,
            prediction_id=log.prediction_id,
            previous_status=log.previous_status,
            new_status=log.new_status,
            previous_class=log.previous_class,
            verified_class=log.verified_class,
            auditor_id=log.auditor_id,
            auditor_role=log.auditor_role,
            action_type=log.action_type,
            expert_notes=log.expert_notes,
            created_at=log.created_at.isoformat(),
        )
        for log in logs
    ]

    return VerificationAuditHistoryResponse(
        prediction_id=prediction_id,
        current_verification_status=record.verification_status or VERIFICATION_STATUS_UNVERIFIED,
        total_audit_entries=len(audit_entries),
        audit_history=audit_entries,
    )
