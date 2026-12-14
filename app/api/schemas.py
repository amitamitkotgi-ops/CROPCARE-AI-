"""
CROPCARE AI - REST API Pydantic Validation Schemas
Module: app.api.schemas

Defines strict request/response data contracts for all FastAPI endpoints.
Ensures typed validation, clear agricultural metadata, and predictable error structures.
"""

from typing import Dict, Any, List, Optional, Tuple, Literal
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    """System and model health status response."""
    status: str = Field(..., description="Service status ('ok' or 'degraded')")
    model_loaded: bool = Field(..., description="Whether MobileNetV3-Small classifier is initialized in memory")
    device: str = Field(..., description="Compute device ('cuda' or 'cpu')")
    torch_version: str = Field(..., description="PyTorch runtime version")
    total_classes: int = Field(..., description="Number of active target disease classes")
    classes: List[str] = Field(..., description="List of recognized tomato class labels")
    checkpoint_epoch: Optional[int] = Field(None, description="Training epoch of loaded checkpoint")
    uptime_seconds: float = Field(..., description="Service uptime in seconds")


class ClassInfo(BaseModel):
    """Agronomic and botanical context for a target class."""
    index: int = Field(..., description="Class target integer index")
    common_name: str = Field(..., description="Human-readable common disease name")
    scientific_name: str = Field(..., description="Causal pathogen binomial nomenclature")
    pathogen_type: str = Field(..., description="Pathogen category ('Fungus', 'Bacterium', 'None')")
    condition: str = Field(..., description="'Healthy' or 'Diseased'")


class ClassListResponse(BaseModel):
    """Catalogue of all 5 supported tomato plant health classes."""
    total_classes: int = Field(..., description="Total number of supported classes")
    classes: List[str] = Field(..., description="List of class label strings")
    class_to_idx: Dict[str, int] = Field(..., description="Mapping of class name to integer index")
    class_catalog: Dict[str, ClassInfo] = Field(..., description="Detailed botanical profile per class")


class PredictionResponse(BaseModel):
    """
    Comprehensive diagnostic prediction response integrating:
    1. MobileNetV3-Small disease classification
    2. Grad-CAM visual attention mapping
    3. Disease severity surface area ratio estimation
    """
    prediction_id: str = Field(..., description="Unique UUID tracking this diagnosis request")
    predicted_class: str = Field(..., description="Top predicted disease class label")
    confidence: float = Field(..., description="Confidence probability for top predicted class (0.0 to 1.0)")
    probabilities: Dict[str, float] = Field(..., description="Confidence probabilities across all five classes")
    classification_status: str = Field(..., description="Status flag ('SUCCESS')")
    condition: str = Field(..., description="Plant condition ('Healthy' or 'Diseased')")

    # Grad-CAM Explainability
    gradcam_visualization: Optional[str] = Field(
        None,
        description="Relative URI to saved 3-panel Grad-CAM model attention figure"
    )

    # Disease Severity Estimation
    severity_percentage: Optional[float] = Field(
        None,
        description="Calculated visible damaged foliar surface area percentage (0.0 to 100.0%)"
    )
    severity_tier: Optional[str] = Field(
        None,
        description="Provisional severity tier ('Low', 'Medium', 'High', or null for Healthy/Invalid)"
    )
    segmentation_quality_status: str = Field(
        ...,
        description="Leaf segmentation quality check status ('PASSED', 'HEALTHY_NON_DISEASED', or failure code)"
    )
    is_provisional_threshold: bool = Field(
        True,
        description="Whether reported severity tiers are provisional prototype values"
    )
    disclaimer: str = Field(
        ...,
        description="Agronomic validation caveat stating thresholds are prototype estimates"
    )

    # Foliar Pixel Geometry
    leaf_area_px: Optional[int] = Field(None, description="Segmented leaf surface area in pixels")
    lesion_area_px: Optional[int] = Field(None, description="Segmented necrotic/chlorotic lesion area in pixels")
    severity_visualization: Optional[str] = Field(
        None,
        description="Relative URI to saved 4-panel diagnostic severity analysis figure"
    )

    # Image metadata and performance
    image_dimensions: Tuple[int, int] = Field(..., description="Input image resolution as (width, height)")
    processing_time_ms: float = Field(..., description="Total end-to-end processing latency in milliseconds")

    # Optional Plant Specimen & Longitudinal Progression Linkage (Phase 6)
    plant_id: Optional[str] = Field(None, description="Registered Plant ID if linked to a specimen")
    progression: Optional["ProgressionResultResponse"] = Field(
        None,
        description="Comparative progression result if a prior inspection exists for this plant"
    )


class ProgressionResultResponse(BaseModel):
    """Longitudinal progression evaluation between two chronological observations of the same plant."""
    progression_status: str = Field(..., description="Scientifically cautious progression trajectory classification")
    delta_severity_percentage: Optional[float] = Field(None, description="Delta S = S_curr - S_base (percentage points)")
    daily_progression_rate: Optional[float] = Field(None, description="Delta S / Delta t in percentage points per day")
    elapsed_days: float = Field(..., description="Elapsed wall-clock days between observations")
    capture_reliability_score: float = Field(..., description="Provisional capture-comparability score in [0.0, 1.0]")
    is_comparable: bool = Field(..., description="Whether capture comparability meets or exceeds provisional threshold")
    condition_warnings: List[str] = Field(default_factory=list, description="List of capture condition divergence alerts")
    specimen_scope: str = Field("plant_level", description="Tracking scope: 'plant_level' (not single-leaf)")
    disclaimer: str = Field(..., description="Provisional prototype disclaimer requiring agronomic validation")
    observation_summary: str = Field(..., description="Plain-language agronomic observation summary")


class PlantCreateRequest(BaseModel):
    """Payload for registering a new monitored tomato plant specimen."""
    plant_id: Optional[str] = Field(None, description="Custom identifier; auto-generated if omitted")
    cultivar: str = Field("Tomato (General)", description="Tomato cultivar or variety (e.g. 'Roma VF')")
    planting_date: Optional[str] = Field(None, description="Planting date in YYYY-MM-DD format")
    location_tag: Optional[str] = Field(None, description="Field plot, row, bed, or greenhouse identifier")
    notes: Optional[str] = Field(None, description="Agronomic baseline notes and grower observations")
    status: str = Field("Active", description="Plant status ('Active', 'Harvested', 'Archived')")
    lat_approx: Optional[float] = Field(None, ge=-90.0, le=90.0, description="Approximate latitude")
    lon_approx: Optional[float] = Field(None, ge=-180.0, le=180.0, description="Approximate longitude")
    location_consent: bool = Field(False, description="Explicit consent to store location and query weather")


class PlantProfileResponse(BaseModel):
    """Full metadata profile and latest health summary for a registered plant."""
    plant_id: str = Field(..., description="Unique plant specimen identifier")
    cultivar: str = Field(..., description="Tomato variety/cultivar")
    planting_date: Optional[str] = Field(None, description="Planting date YYYY-MM-DD")
    location_tag: Optional[str] = Field(None, description="Plot or bed location tag")
    lat_approx: Optional[float] = Field(None, description="Approximate latitude (rounded to 2 decimal places)")
    lon_approx: Optional[float] = Field(None, description="Approximate longitude (rounded to 2 decimal places)")
    location_consent: bool = Field(False, description="Whether location consent is enabled")
    notes: Optional[str] = Field(None, description="Agronomic baseline notes")
    status: str = Field(..., description="Lifecycle status ('Active', 'Harvested', 'Archived')")
    created_at: str = Field(..., description="Registration timestamp UTC")
    updated_at: str = Field(..., description="Last modification timestamp UTC")
    total_inspections: int = Field(0, description="Total diagnostic records linked to this plant")
    latest_inspection_date: Optional[str] = Field(None, description="Timestamp of latest inspection")
    latest_condition: Optional[str] = Field(None, description="Latest observed condition ('Healthy' or 'Diseased')")
    latest_predicted_class: Optional[str] = Field(None, description="Latest predicted disease class")
    latest_severity_percentage: Optional[float] = Field(None, description="Latest estimated lesion severity percentage")
    latest_severity_tier: Optional[str] = Field(None, description="Latest provisional severity tier")
    latest_progression_status: Optional[str] = Field(None, description="Latest longitudinal progression trajectory status")


class PlantListResponse(BaseModel):
    """List of registered plant profiles."""
    total: int = Field(..., description="Total registered plants matching query")
    plants: List[PlantProfileResponse] = Field(..., description="List of plant profiles")


class PlantHistoryResponse(BaseModel):
    """Chronological inspection history for a single registered plant."""
    plant_id: str = Field(..., description="Target plant specimen identifier")
    cultivar: str = Field(..., description="Tomato cultivar")
    total_records: int = Field(..., description="Number of linked inspection records")
    records: List["DiagnosticRecordResponse"] = Field(..., description="Inspection records in chronological order")


class ProgressionEvaluationPoint(BaseModel):
    """A single longitudinal progression evaluation point along a plant's inspection history."""
    evaluation_id: str = Field(..., description="Unique evaluation UUID")
    current_prediction_id: str = Field(..., description="Current inspection UUID")
    baseline_prediction_id: str = Field(..., description="Baseline inspection UUID")
    created_at: str = Field(..., description="Evaluation timestamp UTC")
    elapsed_days: float = Field(..., description="Elapsed days between observations")
    delta_severity_percentage: Optional[float] = Field(None, description="Delta severity in percentage points")
    daily_progression_rate: Optional[float] = Field(None, description="Severity percentage change per day")
    progression_status: str = Field(..., description="Scientifically cautious progression trajectory status")
    capture_reliability_score: float = Field(..., description="Provisional capture-comparability score in [0.0, 1.0]")
    is_comparable: bool = Field(..., description="True if comparability score meets provisional threshold")
    condition_warnings: List[str] = Field(default_factory=list, description="Capture condition divergence alerts")


class PlantProgressionTimelineResponse(BaseModel):
    """Complete multi-temporal progression trajectory dataset for a registered plant."""
    plant_id: str = Field(..., description="Target plant specimen identifier")
    cultivar: str = Field(..., description="Tomato cultivar")
    total_evaluations: int = Field(..., description="Total longitudinal comparisons evaluated")
    specimen_scope: str = Field("plant_level", description="Tracking scope: plant_level")
    disclaimer: str = Field(..., description="Provisional prototype disclaimer requiring agronomic validation")
    evaluations: List[ProgressionEvaluationPoint] = Field(..., description="Chronological progression evaluations")


class ErrorResponse(BaseModel):
    """Standardized error response envelope."""
    error: bool = Field(True, description="Always true on error")
    code: str = Field(..., description="Application error code (e.g. 'INVALID_IMAGE_FORMAT')")
    message: str = Field(..., description="Human-readable explanation of the error")
    details: Optional[Dict[str, Any]] = Field(None, description="Optional diagnostic details or validation errors")


class DiagnosticRecordResponse(BaseModel):
    """
    Serialized representation of a persisted DiagnosticRecord row.
    Returned by the history list and history detail endpoints.
    All nullable fields mirror the ORM column nullability.
    """
    id: int = Field(..., description="Auto-increment integer primary key")
    prediction_id: str = Field(..., description="UUID4 string identifying the original diagnosis request")
    created_at: str = Field(..., description="UTC ISO-8601 timestamp when the record was created")
    predicted_class: str = Field(..., description="Top predicted disease class label")
    confidence: float = Field(..., description="Classifier confidence probability (0.0–1.0)")
    classification_status: str = Field(..., description="Classification pipeline status flag")
    condition: str = Field(..., description="Plant condition ('Healthy' or 'Diseased')")
    severity_percentage: Optional[float] = Field(None, description="Provisional lesion area percentage; null for healthy/invalid")
    severity_tier: Optional[str] = Field(None, description="Provisional severity tier ('Low', 'Medium', 'High'); null for healthy/invalid")
    segmentation_quality_status: str = Field(..., description="Leaf segmentation quality gate result")
    is_provisional_threshold: bool = Field(..., description="True when severity thresholds are prototype values")
    processing_time_ms: float = Field(..., description="End-to-end pipeline latency in milliseconds")
    gradcam_visualization: Optional[str] = Field(None, description="Relative URI to the saved Grad-CAM figure")
    severity_visualization: Optional[str] = Field(None, description="Relative URI to the saved severity analysis figure")
    plant_id: Optional[str] = Field(None, description="Linked plant specimen identifier")
    leaf_image_path: Optional[str] = Field(None, description="Relative URI to stored leaf capture image if consented")
    # Phase 8 Expert Verification Fields
    verification_status: Optional[str] = Field("UNVERIFIED", description="Expert verification status")
    verified_class: Optional[str] = Field(None, description="Expert revised disease class")
    verified_by: Optional[str] = Field(None, description="Auditor identity")
    verified_at: Optional[str] = Field(None, description="Verification timestamp")
    expert_notes: Optional[str] = Field(None, description="Expert clinical notes")

    model_config = {"from_attributes": True}


# ==============================================================================
# Phase 8 — Geodisease Intelligence Schemas (Architecture Version 2.0)
# ==============================================================================

# ── Authentication & RBAC ──────────────────────────────────────────────────────

class LoginRequest(BaseModel):
    """Credentials for authentication."""
    username: str = Field(..., min_length=1, max_length=60)
    password: str = Field(..., min_length=1, max_length=128)


class TokenResponse(BaseModel):
    """Bearer token authentication response."""
    access_token: str = Field(..., description="Signed bearer access token")
    token_type: str = Field("bearer", description="Token type")
    expires_in_seconds: int = Field(..., description="Token validity duration in seconds")
    user_id: str = Field(..., description="Authenticated user identifier")
    role: str = Field(..., description="Authorized user role")


class AuthUserResponse(BaseModel):
    """Authenticated user context."""
    user_id: str
    role: str
    display_name: str
    organization: Optional[str] = None


# ── Expert Verification ────────────────────────────────────────────────────────

class ExpertVerificationRequest(BaseModel):
    """
    Request payload for the POST /api/geospatial/verify/{prediction_id} endpoint.
    Submitted by an authenticated agronomist or extension officer.
    """
    verification_status: Literal["EXPERT_VERIFIED", "EXPERT_REVISED", "REJECTED"] = Field(
        ...,
        description=(
            "New verification status: "
            "'EXPERT_VERIFIED' (AI class confirmed), "
            "'EXPERT_REVISED' (AI class corrected), "
            "'REJECTED' (image disqualified as unsuitable for diagnosis)"
        ),
    )
    verified_class: Optional[str] = Field(
        None,
        max_length=60,
        description=(
            "Corrected disease class label if status is 'EXPERT_REVISED'. "
            "Should match a known class label (e.g. 'tomato_late_blight'). "
            "If omitted for EXPERT_VERIFIED, the original predicted_class is preserved."
        ),
    )
    verified_by: str = Field(
        ...,
        min_length=1,
        max_length=60,
        description="Unique identifier or display name of the certifying agronomist or extension officer",
    )
    expert_notes: Optional[str] = Field(
        None,
        description=(
            "Optional field observations, laboratory culture confirmation, or rationale "
            "for revision or rejection"
        ),
    )


class VerificationAuditLogEntry(BaseModel):
    """A single entry in the immutable expert verification audit history for a diagnosis."""
    log_id: str = Field(..., description="UUID of this immutable audit log entry")
    prediction_id: str = Field(..., description="UUID of the audited DiagnosticRecord")
    previous_status: str = Field(..., description="Verification status before this action")
    new_status: str = Field(..., description="Verification status assigned by this action")
    previous_class: str = Field(..., description="Disease class before this audit action")
    verified_class: str = Field(..., description="Disease class after this audit action")
    auditor_id: str = Field(..., description="Identifier of the auditing agronomist")
    auditor_role: str = Field(..., description="Role of the auditor at time of action")
    action_type: str = Field(
        ...,
        description="Audit action type: 'INITIAL_VERIFICATION', 'REVISION', or 'REJECTION'",
    )
    expert_notes: Optional[str] = Field(None, description="Clinical notes provided by auditor")
    created_at: str = Field(..., description="UTC ISO-8601 timestamp of this audit log entry")

    model_config = {"from_attributes": True}


class VerificationAuditHistoryResponse(BaseModel):
    """Full immutable verification audit trail for a single DiagnosticRecord."""
    prediction_id: str = Field(..., description="UUID of the queried DiagnosticRecord")
    current_verification_status: str = Field(
        ..., description="Current verification status on the DiagnosticRecord"
    )
    total_audit_entries: int = Field(..., description="Total number of audit log entries")
    audit_history: List[VerificationAuditLogEntry] = Field(
        ..., description="Chronological list of all verification audit entries (oldest first)"
    )


# ── Geospatial Cluster ─────────────────────────────────────────────────────────

class DiseaseBreakdownItem(BaseModel):
    """Case count for a single disease class within a spatial cluster."""
    disease_class: str = Field(..., description="Disease class label (e.g. 'tomato_early_blight')")
    total_reports: int = Field(..., description="Total diagnostic reports for this disease in this cluster")
    verified_reports: int = Field(..., description="Reports confirmed or revised by an expert")
    unverified_reports: int = Field(..., description="Reports with AI-only classification (UNVERIFIED)")


class GeospatialClusterItem(BaseModel):
    """
    A single spatial grid cluster summary.
    Coordinates are the cell centroid (0.01° precision, ~1.1 km cell).
    Only emitted when COUNT(DISTINCT plant_id) >= k_min (default: 3).
    """
    cluster_lat: float = Field(
        ...,
        description="Cluster centroid latitude at 0.01° grid precision (~1.1 km cell)",
    )
    cluster_lon: float = Field(
        ...,
        description="Cluster centroid longitude at 0.01° grid precision (~1.1 km cell)",
    )
    cell_size_deg: float = Field(
        0.01,
        description="Spatial cell size in degrees (0.01° ≈ 1.1 km × 1.1 km)",
    )
    distinct_plants_count: int = Field(
        ...,
        description=(
            "Number of distinct registered plant entities in this cluster. "
            "k-anonymity gate: only emitted when this value >= k_min (3)."
        ),
    )
    total_reports_count: int = Field(
        ..., description="Total diagnostic report records within this cluster"
    )
    verified_reports_count: int = Field(
        ...,
        description="Reports verified or revised by a certified agronomist (EXPERT_VERIFIED + EXPERT_REVISED)",
    )
    unverified_reports_count: int = Field(
        ..., description="Reports with AI-only classification status (UNVERIFIED)"
    )
    disease_breakdown: List[DiseaseBreakdownItem] = Field(
        default_factory=list,
        description="Per-disease case count breakdown within this spatial cluster",
    )
    severity_breakdown: Dict[str, int] = Field(
        default_factory=dict,
        description="Case count by severity tier: {'Low': N, 'Medium': N, 'High': N}",
    )
    avg_confidence: Optional[float] = Field(
        None, description="Mean AI classifier confidence across all reports in this cluster"
    )
    first_observed_utc: Optional[str] = Field(
        None, description="UTC timestamp of earliest diagnostic record in this cluster"
    )
    last_observed_utc: Optional[str] = Field(
        None, description="UTC timestamp of latest diagnostic record in this cluster"
    )
    hotspot_score: Optional[float] = Field(
        None,
        description=(
            "Provisional Hotspot Severity Index (HSI) score. "
            "Higher values indicate elevated local disease pressure. "
            "Requires regional agronomic calibration before operational use."
        ),
    )
    hotspot_tier: Optional[str] = Field(
        None,
        description=(
            "Provisional HSI alert tier: "
            "'Low / Monitoring', 'Moderate Cluster', 'Severe Outbreak Zone'. "
            "Prototype classification pending regional validation."
        ),
    )
    is_provisional_hsi: bool = Field(
        True,
        description="Always True — HSI scores and tiers are provisional prototypes requiring calibration",
    )


# ── Geospatial Summary ─────────────────────────────────────────────────────────

class TopDiseaseItem(BaseModel):
    """Ranked disease entry in the regional surveillance summary."""
    disease_class: str = Field(..., description="Disease class label")
    total_reports: int = Field(..., description="Total report count across all consented clusters")
    verified_reports: int = Field(..., description="Expert-verified report count")
    rank: int = Field(..., description="Rank by total report volume (1 = highest)")


class GeospatialSummaryResponse(BaseModel):
    """
    High-level regional surveillance statistics across all consented plant locations.
    Only plants with location_consent=True and non-null coordinates contribute.
    """
    total_consented_reports: int = Field(
        ..., description="Total diagnostic records from consented plants included in surveillance"
    )
    total_consented_plants: int = Field(
        ..., description="Total distinct registered plants with location consent granted"
    )
    total_active_clusters: int = Field(
        ...,
        description=(
            "Number of distinct 0.01° grid cells containing at least k_min (3) distinct plants"
        ),
    )
    total_suppressed_cells: int = Field(
        ...,
        description=(
            "Number of grid cells below k-anonymity threshold (< 3 distinct plants). "
            "These cells are excluded from public geospatial endpoints."
        ),
    )
    top_diseases: List[TopDiseaseItem] = Field(
        default_factory=list,
        description="Ranked diseases by total report frequency across surveillance region",
    )
    overall_verification_rate: float = Field(
        ...,
        description=(
            "Fraction of consented reports that have been expert-verified or expert-revised [0.0, 1.0]"
        ),
    )
    active_outbreak_zones: int = Field(
        ...,
        description="Count of clusters in 'Moderate Cluster' or 'Severe Outbreak Zone' provisional HSI tiers",
    )
    generated_at_utc: str = Field(..., description="UTC timestamp when this summary was computed")
    provisional_disclaimer: str = Field(
        "Hotspot Severity Index (HSI) scores and alert tiers are prototype heuristic models. "
        "They indicate relative spatial density and require local agricultural extension calibration.",
        description="Mandatory provisional disclaimer for HSI-based outputs",
    )
    is_provisional_hsi: bool = Field(
        True,
        description="Always True — all HSI-derived outputs are provisional prototypes",
    )


# ── Geospatial Reports ─────────────────────────────────────────────────────────

class GeospatialReportsResponse(BaseModel):
    """Paginated collection of spatial cluster summaries meeting k-anonymity requirements."""
    total_clusters: int = Field(..., description="Total clusters matching filter criteria")
    k_min: int = Field(3, description="Minimum distinct plant entities required per cluster (k-anonymity gate)")
    clusters: List[GeospatialClusterItem] = Field(
        ..., description="Spatial cluster summaries sorted by hotspot_score descending"
    )
    generated_at_utc: str = Field(..., description="UTC timestamp when this report was generated")
    is_provisional_hsi: bool = Field(True, description="HSI scores are provisional prototypes")


# ── Hotspots ───────────────────────────────────────────────────────────────────

class GeospatialHotspotsResponse(BaseModel):
    """Prioritised list of outbreak clusters ranked by provisional Hotspot Severity Index."""
    total_hotspots: int = Field(..., description="Total clusters meeting the minimum HSI threshold")
    min_hsi_applied: float = Field(..., description="Minimum HSI threshold applied for this query")
    hotspots: List[GeospatialClusterItem] = Field(
        ..., description="Outbreak clusters sorted by hotspot_score descending"
    )
    generated_at_utc: str = Field(..., description="UTC timestamp when this hotspot list was generated")
    provisional_disclaimer: str = Field(
        "Hotspot Severity Index (HSI) scores and alert tiers are prototype heuristic models. "
        "They indicate relative spatial density and require local agricultural extension calibration.",
        description="Mandatory provisional disclaimer",
    )
    is_provisional_hsi: bool = Field(True, description="Always True — HSI is a provisional prototype")


# ── Trends ─────────────────────────────────────────────────────────────────────

class WeeklyTrendPoint(BaseModel):
    """Case counts for a single ISO calendar week."""
    iso_week: str = Field(
        ..., description="ISO 8601 week identifier (e.g. '2026-W45')"
    )
    week_start_date: str = Field(..., description="Monday of this ISO week (YYYY-MM-DD)")
    total_reports: int = Field(..., description="Total diagnostic reports in this week")
    verified_reports: int = Field(
        ..., description="Expert-verified or expert-revised reports in this week"
    )
    distinct_plants: int = Field(
        ..., description="Distinct plant entities with reports in this week"
    )


class GeospatialTrendsResponse(BaseModel):
    """
    Temporal trend analysis comparing the current observation window against
    an equal-length baseline prior window.
    """
    window_days: int = Field(..., description="Duration of each comparison window in days")
    current_window_start_utc: str = Field(..., description="Current window start (T - window_days)")
    current_window_end_utc: str = Field(..., description="Current window end (T_now)")
    baseline_window_start_utc: str = Field(..., description="Baseline window start (T - 2 * window_days)")
    baseline_window_end_utc: str = Field(..., description="Baseline window end (T - window_days)")
    current_window_cases: int = Field(..., description="Total report count in current window")
    baseline_window_cases: int = Field(..., description="Total report count in baseline window")
    current_window_distinct_plants: int = Field(
        ..., description="Distinct plant entities with reports in current window"
    )
    baseline_window_distinct_plants: Optional[int] = Field(
        None, description="Distinct plant entities with reports in baseline window"
    )
    is_suppressed: bool = Field(
        False, description="True if evidence is below k-anonymity or minimum report threshold"
    )
    data_sufficiency: str = Field(
        "SUFFICIENT", description="Evidence sufficiency classification ('SUFFICIENT' or 'INSUFFICIENT')"
    )
    velocity_percentage: Optional[float] = Field(
        None,
        description=(
            "Trend velocity Δ_rate = (N_current - N_baseline) / max(N_baseline, 1) × 100%. "
            "Positive = increasing incidence, negative = declining incidence."
        ),
    )
    trajectory_status: str = Field(
        ...,
        description=(
            "Trajectory classification: "
            "'Accelerating' (>+50%), 'Increasing' (+20% to +50%), 'Stable' (±20%), "
            "'Declining' (<-20%), 'New Emergence' (baseline=0, current≥3 plants), "
            "or 'Insufficient Data'."
        ),
    )
    disease_class_filter: Optional[str] = Field(
        None, description="Disease class filter applied to this trend query, if any"
    )
    weekly_series: List[WeeklyTrendPoint] = Field(
        default_factory=list,
        description="Week-by-week incidence time series (most recent weeks first)",
    )
    generated_at_utc: str = Field(..., description="UTC timestamp when trend was computed")
    provisional_disclaimer: str = Field(
        "PROVISIONAL: Trend classification is based on diagnostic report volume changes only. "
        "Report volume alone does not establish disease spread or infection pressure. "
        "All thresholds require regional calibration.",
        description="Mandatory reporting-volume caveat stating volume increases do not confirm disease spread",
    )


class HistoryListResponse(BaseModel):
    """
    Paginated list of historical diagnostic records.
    Returned by GET /api/history.
    """
    total: int = Field(..., description="Number of records returned in this response")
    limit: int = Field(..., description="Maximum records requested (applied cap: 100)")
    records: List[DiagnosticRecordResponse] = Field(
        ...,
        description="Diagnostic records ordered newest-first"
    )


# ==============================================================================
# Phase 7 — Environmental Intelligence Schemas (Architecture Version 3.0)
# ==============================================================================

class HourlyWeatherPoint(BaseModel):
    """A single hourly meteorological observation or forecast point."""
    timestamp_utc: str = Field(..., description="ISO-8601 UTC timestamp of the hourly observation/forecast")
    temperature_c: Optional[float] = Field(None, description="Air temperature at 2m in degrees Celsius")
    relative_humidity_pct: Optional[float] = Field(None, description="Relative humidity at 2m in percent (0.0 to 100.0%)")
    precipitation_mm: Optional[float] = Field(None, description="Precipitation accumulated in preceding hour in mm")
    wind_speed_ms: Optional[float] = Field(None, description="Wind speed at 10m in m/s")
    cloud_cover_pct: Optional[float] = Field(None, description="Total cloud cover percentage (0.0 to 100.0%)")
    is_forecast: bool = Field(False, description="True if value is a forecast; False if observed analysis")
    data_quality_flag: Literal["OK", "STALE", "PARTIAL", "MISSING"] = Field("OK", description="Data quality indicator")


class DailyForecastPoint(BaseModel):
    """Daily aggregated meteorological summary for 7-day environmental forecasting."""
    date: str = Field(..., description="Forecast date (YYYY-MM-DD)")
    temp_min_c: Optional[float] = Field(None, description="Minimum daily temperature in degrees Celsius")
    temp_max_c: Optional[float] = Field(None, description="Maximum daily temperature in degrees Celsius")
    temp_mean_c: Optional[float] = Field(None, description="Mean daily temperature in degrees Celsius")
    max_humidity_pct: Optional[float] = Field(None, description="Maximum relative humidity in percent (0.0 to 100.0%)")
    total_precipitation_mm: Optional[float] = Field(None, description="Total daily precipitation accumulation in mm")
    max_wind_speed_ms: Optional[float] = Field(None, description="Maximum wind speed in m/s")
    hours_with_rain: Optional[int] = Field(None, description="Number of hours with precipitation > 0.1 mm")
    provisional_risk_level: Optional[Literal["Low", "Moderate", "High", "Indeterminate"]] = Field(
        None,
        description="Provisional daily macroclimatic disease risk level"
    )


class PlantCurrentWeatherResponse(BaseModel):
    """Current environmental conditions snapshot for a registered plant specimen."""
    plant_id: str = Field(..., description="Target registered plant specimen identifier")
    location_tag: Optional[str] = Field(None, description="Plot, row, or greenhouse location identifier")
    lat_approx: Optional[float] = Field(None, description="Approximate latitude (rounded to 2 decimal places)")
    lon_approx: Optional[float] = Field(None, description="Approximate longitude (rounded to 2 decimal places)")
    observed_at_utc: str = Field(..., description="Observation timestamp UTC in ISO-8601 format")
    data_source: str = Field("Open-Meteo", description="Weather data provider")
    data_source_type: Literal["observed", "forecast"] = Field("observed", description="Data provenance type")
    temperature_c: Optional[float] = Field(None, description="Current ambient air temperature at 2m in Celsius")
    relative_humidity_pct: Optional[float] = Field(None, description="Current relative humidity at 2m in percent")
    precipitation_mm: Optional[float] = Field(None, description="Precipitation accumulated in preceding hour in mm")
    wind_speed_ms: Optional[float] = Field(None, description="Wind speed at 10m in m/s")
    cloud_cover_pct: Optional[float] = Field(None, description="Total cloud cover percentage")
    data_quality_flag: Literal["OK", "STALE", "PARTIAL", "MISSING"] = Field("OK", description="Data quality indicator")
    is_stale: bool = Field(False, description="True if observation is older than configured staleness threshold")
    attribution: str = Field(
        "Weather data provided by Open-Meteo.com under CC BY 4.0 license.",
        description="Required provider attribution statement"
    )
    disclaimer: str = Field(
        ...,
        description="Macroclimatic caveat stating ambient data does not substitute for canopy-level measurements"
    )


class PlantWeatherHistoryResponse(BaseModel):
    """Chronological environmental observation time series for a registered plant specimen."""
    plant_id: str = Field(..., description="Target registered plant specimen identifier")
    location_tag: Optional[str] = Field(None, description="Plot, row, or greenhouse location identifier")
    lat_approx: Optional[float] = Field(None, description="Approximate latitude (rounded to 2 decimal places)")
    lon_approx: Optional[float] = Field(None, description="Approximate longitude (rounded to 2 decimal places)")
    start_time_utc: str = Field(..., description="History window start timestamp UTC")
    end_time_utc: str = Field(..., description="History window end timestamp UTC")
    total_hours_requested: int = Field(..., description="Requested hourly interval count")
    total_hours_available: int = Field(..., description="Available valid hourly observation count")
    coverage_ratio: float = Field(..., description="Ratio of available valid hours to requested hours [0.0, 1.0]")
    data_source: str = Field("Open-Meteo", description="Weather data provider")
    observations: List[HourlyWeatherPoint] = Field(default_factory=list, description="Hourly time-series observations")
    attribution: str = Field(
        "Weather data provided by Open-Meteo.com under CC BY 4.0 license.",
        description="Required provider attribution statement"
    )


class PlantWeatherForecastResponse(BaseModel):
    """7-day forward-looking environmental disease risk forecast for a registered plant specimen."""
    plant_id: str = Field(..., description="Target registered plant specimen identifier")
    location_tag: Optional[str] = Field(None, description="Plot, row, or greenhouse location identifier")
    lat_approx: Optional[float] = Field(None, description="Approximate latitude (rounded to 2 decimal places)")
    lon_approx: Optional[float] = Field(None, description="Approximate longitude (rounded to 2 decimal places)")
    forecast_generated_at_utc: str = Field(..., description="Timestamp when forecast was retrieved UTC")
    forecast_horizon_days: int = Field(7, description="Forecast horizon in days")
    data_source: str = Field("Open-Meteo", description="Weather data provider")
    data_source_type: Literal["forecast"] = Field("forecast", description="Data provenance type")
    daily_forecasts: List[DailyForecastPoint] = Field(default_factory=list, description="Daily summary forecasts")
    hourly_forecasts: Optional[List[HourlyWeatherPoint]] = Field(None, description="Optional hourly forecast time-series")
    attribution: str = Field(
        "Weather data provided by Open-Meteo.com under CC BY 4.0 license.",
        description="Required provider attribution statement"
    )
    disclaimer: str = Field(
        ...,
        description="Provisional forecast caveat stating weather suitability is not confirmed infection"
    )


class DiseaseRuleEvaluation(BaseModel):
    """Evaluation breakdown of meteorological favourability rules for a specific tomato foliar disease."""
    disease_key: str = Field(..., description="Unique disease identifier (e.g. 'tomato_early_blight')")
    pathogen: str = Field(..., description="Botanical/microbiological scientific name of the causal agent")
    rule_status: Literal["active_provisional", "research_pending", "disabled"] = Field(
        ...,
        description="Operational rule status in the risk engine"
    )
    rule_outcome: Literal["matched", "not_matched", "not_evaluable"] = Field(
        ...,
        description="Rule outcome: 'matched' (conditions met), 'not_matched', or 'not_evaluable' (missing data/pending)"
    )
    risk_level: Literal["Low", "Moderate", "High", "Indeterminate"] = Field(
        ...,
        description="Provisional risk level for this specific disease"
    )
    matched_conditions: List[str] = Field(
        default_factory=list,
        description="List of meteorological conditions that met disease-favourability thresholds"
    )
    unmatched_conditions: List[str] = Field(
        default_factory=list,
        description="List of meteorological conditions that did not meet disease-favourability thresholds"
    )
    missing_parameters: List[str] = Field(
        default_factory=list,
        description="Required parameters that were missing, stale, or out of valid physical range"
    )
    agronomic_advisory: str = Field(..., description="Plain-language agronomic monitoring guidance")
    scientific_sources: List[str] = Field(
        default_factory=list,
        description="Traceable literature citations grounding the environmental thresholds"
    )


class PlantEnvironmentalRiskResponse(BaseModel):
    """
    Plant-level multi-pathogen environmental disease risk assessment.
    Integrates multi-hour weather observations with rule-based agronomic suitability evaluation.
    """
    assessment_id: str = Field(..., description="UUID uniquely identifying this risk assessment event")
    plant_id: str = Field(..., description="Target registered plant specimen identifier")
    location_tag: Optional[str] = Field(None, description="Plot, row, or greenhouse location identifier")
    lat_approx: Optional[float] = Field(None, description="Approximate latitude (rounded to 2 decimal places)")
    lon_approx: Optional[float] = Field(None, description="Approximate longitude (rounded to 2 decimal places)")
    assessed_at_utc: str = Field(..., description="Timestamp when assessment was computed UTC")
    assessment_window_start_utc: str = Field(..., description="Assessment time window start timestamp UTC")
    assessment_window_end_utc: str = Field(..., description="Assessment time window end timestamp UTC")
    window_hours: int = Field(..., description="Duration of the observation window in hours (typically 24 or 72)")
    observations_used: int = Field(..., description="Number of hourly observation records evaluated in window")
    coverage_ratio: float = Field(..., description="Hourly data coverage ratio across assessment window [0.0, 1.0]")
    is_sufficient_coverage: bool = Field(..., description="True if coverage ratio meets minimum threshold (>= 0.80)")
    input_data_type: Literal["observed", "forecast"] = Field(
        "observed",
        description="Whether assessment was evaluated from observed weather or forecast data"
    )
    engine_version: str = Field("3.0.0", description="Environmental risk engine version identifier")
    overall_risk_level: Literal["Low", "Moderate", "High", "Indeterminate"] = Field(
        ...,
        description="Composite provisional risk level (highest among active evaluated disease rules)"
    )
    disease_assessments: Dict[str, DiseaseRuleEvaluation] = Field(
        ...,
        description="Per-disease evaluation breakdown for all supported tomato pathology classes"
    )
    active_warnings: List[str] = Field(
        default_factory=list,
        description="High-priority agronomic alerts for elevated environmental risk"
    )
    data_quality_notes: List[str] = Field(
        default_factory=list,
        description="Data quality observations regarding coverage gaps, staleness, or missing variables"
    )
    provisional_disclaimer: str = Field(
        ...,
        description="Mandatory caveat: environmental suitability != confirmed biological infection"
    )
    attribution: str = Field(
        "Weather data provided by Open-Meteo.com under CC BY 4.0 license.",
        description="Required provider attribution statement"
    )


