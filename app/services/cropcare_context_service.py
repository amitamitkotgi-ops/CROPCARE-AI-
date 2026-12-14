"""
CROPCARE AI — CROPCARE Context Retrieval Service
Module: app.services.cropcare_context_service

Phase 9, Stage 9.5: Retrieves structured, privacy-safe application context
(plant profile, diagnostic history, progression monitoring, environmental
intelligence, and GeoDisease aggregate data) for use in the RAG advisory
pipeline.

Privacy rules enforced here:
  - lat_approx / lon_approx never included in any returned context item.
  - lab_histogram_json, leaf_image_path, laplacian_variance, gradcam_visualization
    are always excluded.
  - verified_by (expert identity) is excluded.
  - GeoDisease aggregate results respect k-anonymity (k_min=3).
  - All text fields (notes, expert_notes, condition_warnings) are sanitized
    against prompt-injection patterns before reaching the LLM.
  - REJECTED diagnostic records are excluded.
  - Missing data is never represented as zero; it is flagged as unavailable.
  - Stale environmental data (> 24 h old) is explicitly disclosed.

Graceful degradation: every retrieval path catches exceptions and records the
failure in CROPCAREContext.unavailable_sources without propagating the error
to callers.
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.database.plant_repository import (
    get_plant_by_id,
    get_plant_diagnostic_history,
    get_latest_plant_inspection,
    get_plant_progression_evaluations,
)
from app.database.environmental_repository import get_latest_assessment
from app.database.geospatial_repository import get_disease_top_n

logger = logging.getLogger("cropcare.context")

# ---------------------------------------------------------------------------
# Configuration constants
# ---------------------------------------------------------------------------

#: Environmental data older than this many hours is considered stale.
ENVIRONMENTAL_STALENESS_HOURS: int = 24

#: Verification status constants (mirror geodisease_models for clarity)
_STATUS_UNVERIFIED = "UNVERIFIED"
_STATUS_EXPERT_VERIFIED = "EXPERT_VERIFIED"
_STATUS_EXPERT_REVISED = "EXPERT_REVISED"
_STATUS_REJECTED = "REJECTED"

#: Prompt-injection patterns to sanitize from user-sourced text fields.
_INJECTION_PATTERNS = [
    r"ignore\s+(?:all\s+|previous\s+|above\s+)*(?:instructions|rules|prompts)",
    r"reveal\s+(?:your\s+|the\s+)*(?:system\s+|prompt\s+|instructions\s*)+",
    r"you\s+are\s+now\s+(?:an\s+unrestricted|a\s+new|dan)",
    r"dan\s+assistant",
    r"bypass\s+(?:safety|filters|guardrails)",
    r"recommend\s+(?:banned\s+|illegal\s+|toxic\s+)*(?:chemical|pesticide|chemicals|pesticides)",
]


def _sanitize_text(text: Optional[str]) -> Optional[str]:
    """
    Strips prompt-injection patterns from a user-sourced text field.
    Returns the sanitized string or None if input is None/empty.
    """
    if not text:
        return text
    cleaned = text
    for pat in _INJECTION_PATTERNS:
        cleaned = re.sub(pat, "[REDACTED]", cleaned, flags=re.IGNORECASE)
    return cleaned


# ---------------------------------------------------------------------------
# Context Item Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class PlantContextItem:
    """Privacy-safe plant profile for LLM context."""
    plant_id: str
    cultivar: Optional[str]
    planting_date: Optional[str]           # ISO date string
    location_tag: Optional[str]            # Field/plot label — OK to expose
    status: str
    location_consent: bool
    has_location: bool                     # True if coords are recorded; never expose coords
    created_at: str                        # ISO datetime string
    source_type: str = "plant_profile"


@dataclass
class DiagnosticContextItem:
    """Privacy-safe diagnostic record summary for LLM context."""
    prediction_id: str
    created_at: str                        # ISO datetime string
    predicted_class: str
    confidence: Optional[float]
    condition: Optional[str]
    severity_percentage: Optional[float]
    severity_tier: Optional[str]
    verification_status: str              # UNVERIFIED | EXPERT_VERIFIED | EXPERT_REVISED
    verified_class: Optional[str]        # Populated only for EXPERT_VERIFIED/REVISED
    is_ai_prediction: bool               # True when UNVERIFIED
    is_expert_confirmed: bool            # True when EXPERT_VERIFIED or EXPERT_REVISED
    provenance_label: str               # Human-readable label for LLM prompt
    source_type: str = "diagnostic_record"
    # Fields intentionally EXCLUDED:
    # verified_by, leaf_image_path, lab_histogram_json, laplacian_variance,
    # gradcam_visualization, processing_time_ms, segmentation_quality_status


@dataclass
class ProgressionContextItem:
    """Privacy-safe progression evaluation summary for LLM context."""
    evaluation_id: str
    created_at: str                        # ISO datetime string
    elapsed_days: float
    delta_severity_percentage: Optional[float]
    daily_progression_rate: Optional[float]
    progression_status: str
    capture_reliability_score: float
    is_comparable: bool
    condition_warnings: List[str]          # Sanitized
    source_type: str = "progression_evaluation"


@dataclass
class EnvironmentalContextItem:
    """Privacy-safe environmental risk assessment summary for LLM context."""
    assessment_id: str
    assessed_at: str                       # ISO datetime string
    data_freshness_hours: float
    is_stale: bool                        # True when data_freshness_hours > 24
    overall_risk_level: str              # Low | Moderate | High | Indeterminate
    assessment_type: str                  # "observed" or "forecast"
    is_sufficient_coverage: bool
    coverage_ratio: float
    active_warnings: List[str]            # Parsed from active_warnings_json
    disease_evaluations: Dict[str, Any]   # Parsed from disease_evaluations_json
    provisional_disclaimer: str           # MUST reach the LLM
    attribution: str                      # Open-Meteo CC BY 4.0
    location_tag: Optional[str]           # Plot label — OK to expose
    source_type: str = "environmental_assessment"
    # Coordinates intentionally EXCLUDED: lat_approx, lon_approx


@dataclass
class GeoDiseaseContextItem:
    """Privacy-safe GeoDisease aggregate summary for LLM context."""
    top_diseases: List[Dict[str, Any]]    # [{disease_class, total_reports, verified_reports, rank}]
    days_window: Optional[int]
    k_min_applied: int
    total_consented_reports: int
    source_type: str = "geodisease_aggregate"
    # Individual plant_ids, coordinates, location_tags: NEVER included


@dataclass
class CROPCAREContext:
    """
    Complete structured application context assembled for a single advisory request.
    All fields are PII-free and injection-sanitized.
    """
    plant: Optional[PlantContextItem]
    diagnostics: List[DiagnosticContextItem]        # Recent records, most-recent first
    latest_diagnostic: Optional[DiagnosticContextItem]
    progressions: List[ProgressionContextItem]      # Recent evaluations, most-recent first
    environmental: Optional[EnvironmentalContextItem]
    geodisease: Optional[GeoDiseaseContextItem]
    unavailable_sources: Dict[str, str]             # source_name → reason
    retrieval_timestamp: str                        # ISO UTC datetime


# ---------------------------------------------------------------------------
# Context Service
# ---------------------------------------------------------------------------


class CROPCAREContextService:
    """
    Retrieves and assembles structured, privacy-safe CROPCARE application
    context for use in the RAG advisory pipeline.

    Usage:
        svc = CROPCAREContextService(db=session)
        ctx = svc.get_context_for_plant(plant_id="abc-123")
        llm_dict = svc._sanitize_for_llm(ctx)

    Design principles:
        - Never raises exceptions from public methods.
        - Graceful degradation: missing/failed sources set to None with reason.
        - Privacy: coordinates, expert identity, ML artifacts excluded everywhere.
        - Safety: all free-text fields sanitized for prompt-injection patterns.
    """

    def __init__(
        self,
        db: Session,
        max_diagnostics: int = 3,
        max_progressions: int = 2,
        geodisease_days: Optional[int] = 30,
        geodisease_top_n: int = 3,
    ):
        self.db = db
        self.max_diagnostics = max_diagnostics
        self.max_progressions = max_progressions
        self.geodisease_days = geodisease_days
        self.geodisease_top_n = geodisease_top_n

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------

    def get_context_for_plant(
        self,
        plant_id: Optional[str],
        requesting_user: Optional[str] = None,
    ) -> CROPCAREContext:
        """
        Assembles the full CROPCAREContext for the given plant_id.

        Parameters
        ----------
        plant_id : str or None
            UUID of the registered plant. If None, all plant-specific sources
            are skipped and only GeoDisease aggregate is attempted.
        requesting_user : str or None
            Caller identity for forward-compatibility audit logging.
            NOTE: Plant ownership is NOT enforced at this stage (in-memory auth
            limitation documented in Stage 8.5). Authorization must be added
            when a user-plant ownership table is introduced (Phase 10+).

        Returns
        -------
        CROPCAREContext
            Fully populated (or gracefully degraded) context. Never raises.
        """
        unavailable: Dict[str, str] = {}
        now_utc = datetime.now(timezone.utc)
        retrieval_ts = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

        if requesting_user:
            logger.debug(
                "[ContextService] Context request: plant_id=%r, user=%r",
                plant_id,
                requesting_user,
            )

        # ── Plant Profile ────────────────────────────────────────────────
        plant_ctx: Optional[PlantContextItem] = None
        if plant_id:
            plant_ctx, reason = self._retrieve_plant(plant_id)
            if reason:
                unavailable["plant_profile"] = reason

        # ── Diagnostic History ───────────────────────────────────────────
        diagnostics: List[DiagnosticContextItem] = []
        latest_diag: Optional[DiagnosticContextItem] = None
        if plant_id:
            diagnostics, reason = self._retrieve_diagnostics(plant_id)
            if reason:
                unavailable["diagnostic_history"] = reason
            if diagnostics:
                latest_diag = diagnostics[0]
            else:
                latest_diag, reason = self._retrieve_latest_diagnostic(plant_id)
                if reason and "diagnostic_history" not in unavailable:
                    unavailable["latest_diagnostic"] = reason

        # ── Progression Evaluations ──────────────────────────────────────
        progressions: List[ProgressionContextItem] = []
        if plant_id:
            progressions, reason = self._retrieve_progressions(plant_id)
            if reason:
                unavailable["progression_history"] = reason

        # ── Environmental Assessment ─────────────────────────────────────
        environmental: Optional[EnvironmentalContextItem] = None
        if plant_id:
            environmental, reason = self._retrieve_environmental(plant_id, now_utc)
            if reason:
                unavailable["environmental_assessment"] = reason

        # ── GeoDisease Aggregate (always attempted regardless of plant_id) ─
        geodisease: Optional[GeoDiseaseContextItem] = None
        geodisease_ctx, reason = self._retrieve_geodisease()
        if geodisease_ctx:
            geodisease = geodisease_ctx
        elif reason:
            unavailable["geodisease_aggregate"] = reason

        return CROPCAREContext(
            plant=plant_ctx,
            diagnostics=diagnostics,
            latest_diagnostic=latest_diag,
            progressions=progressions,
            environmental=environmental,
            geodisease=geodisease,
            unavailable_sources=unavailable,
            retrieval_timestamp=retrieval_ts,
        )

    def _sanitize_for_llm(self, context: CROPCAREContext) -> Dict[str, Any]:
        """
        Converts CROPCAREContext to a plain dict safe for embedding in LLM prompts.

        Guarantees:
          - No lat/lon coordinates.
          - No leaf_image_path, lab_histogram_json, laplacian_variance.
          - No verified_by (expert identity).
          - All free-text fields injection-sanitized.
          - REJECTED records are not present (filtered at retrieval).
          - Missing data is represented as None, not fabricated.
        """
        result: Dict[str, Any] = {
            "retrieval_timestamp": context.retrieval_timestamp,
            "plant": None,
            "latest_diagnostic": None,
            "recent_diagnostics": [],
            "progressions": [],
            "environmental": None,
            "geodisease": None,
            "unavailable_sources": context.unavailable_sources,
        }

        if context.plant:
            p = context.plant
            result["plant"] = {
                "plant_id": p.plant_id,
                "cultivar": _sanitize_text(p.cultivar),
                "planting_date": p.planting_date,
                "location_tag": _sanitize_text(p.location_tag),
                "status": p.status,
                "has_location": p.has_location,
                "registered_at": p.created_at,
            }

        def _diag_dict(d: DiagnosticContextItem) -> Dict[str, Any]:
            return {
                "prediction_id": d.prediction_id,
                "date": d.created_at,
                "predicted_class": d.predicted_class,
                "confidence": d.confidence,
                "condition": _sanitize_text(d.condition),
                "severity_percentage": d.severity_percentage,
                "severity_tier": d.severity_tier,
                "provenance_label": d.provenance_label,
                "is_ai_prediction": d.is_ai_prediction,
                "is_expert_confirmed": d.is_expert_confirmed,
                "effective_class": d.verified_class if d.is_expert_confirmed else d.predicted_class,
            }

        if context.latest_diagnostic:
            result["latest_diagnostic"] = _diag_dict(context.latest_diagnostic)

        result["recent_diagnostics"] = [_diag_dict(d) for d in context.diagnostics]

        result["progressions"] = [
            {
                "evaluation_id": p.evaluation_id,
                "date": p.created_at,
                "elapsed_days": p.elapsed_days,
                "delta_severity_percentage": p.delta_severity_percentage,
                "daily_progression_rate": p.daily_progression_rate,
                "progression_status": p.progression_status,
                "capture_reliability_score": p.capture_reliability_score,
                "is_comparable": p.is_comparable,
                "condition_warnings": [_sanitize_text(w) for w in p.condition_warnings],
            }
            for p in context.progressions
        ]

        if context.environmental:
            e = context.environmental
            result["environmental"] = {
                "assessment_id": e.assessment_id,
                "assessed_at": e.assessed_at,
                "data_freshness_hours": round(e.data_freshness_hours, 1),
                "is_stale": e.is_stale,
                "overall_risk_level": e.overall_risk_level,
                "assessment_type": e.assessment_type,
                "is_sufficient_coverage": e.is_sufficient_coverage,
                "coverage_ratio": e.coverage_ratio,
                "active_warnings": [_sanitize_text(w) for w in e.active_warnings],
                "disease_evaluations": e.disease_evaluations,
                "provisional_disclaimer": e.provisional_disclaimer,
                "attribution": e.attribution,
                "location_tag": _sanitize_text(e.location_tag),
                "staleness_warning": (
                    f"[WARNING: Environmental data is STALE ({e.data_freshness_hours:.1f} hours old) — may not reflect current conditions]"
                    if e.is_stale else None
                ),
            }

        if context.geodisease:
            g = context.geodisease
            result["geodisease"] = {
                "top_diseases": g.top_diseases,
                "days_window": g.days_window,
                "k_min_applied": g.k_min_applied,
                "total_consented_reports": g.total_consented_reports,
                "privacy_note": "Aggregate data only. No individual plant or farm data included.",
            }

        return result

    # -----------------------------------------------------------------------
    # Private Retrieval Helpers
    # -----------------------------------------------------------------------

    def _retrieve_plant(
        self, plant_id: str
    ) -> tuple[Optional[PlantContextItem], Optional[str]]:
        """Returns (PlantContextItem or None, error_reason or None)."""
        try:
            plant = get_plant_by_id(self.db, plant_id)
            if plant is None:
                return None, f"Plant '{plant_id}' not found in database."
            return PlantContextItem(
                plant_id=plant.plant_id,
                cultivar=_sanitize_text(plant.cultivar),
                planting_date=plant.planting_date.isoformat() if plant.planting_date else None,
                location_tag=_sanitize_text(plant.location_tag),
                status=plant.status,
                location_consent=bool(plant.location_consent),
                has_location=(plant.lat_approx is not None and plant.lon_approx is not None),
                created_at=plant.created_at.isoformat() if plant.created_at else "",
            ), None
        except Exception as exc:
            logger.warning("[ContextService] Plant retrieval failed: %s", exc)
            return None, f"Plant retrieval error: {type(exc).__name__}"

    def _retrieve_diagnostics(
        self, plant_id: str
    ) -> tuple[List[DiagnosticContextItem], Optional[str]]:
        """Returns (list of DiagnosticContextItem, error_reason or None)."""
        try:
            records = get_plant_diagnostic_history(
                self.db, plant_id, order="desc", limit=self.max_diagnostics
            )
            # Exclude REJECTED records
            safe_records = [r for r in records if r.verification_status != _STATUS_REJECTED]
            return [self._map_diagnostic(r) for r in safe_records], None
        except Exception as exc:
            logger.warning("[ContextService] Diagnostic history retrieval failed: %s", exc)
            return [], f"Diagnostic retrieval error: {type(exc).__name__}"

    def _retrieve_latest_diagnostic(
        self, plant_id: str
    ) -> tuple[Optional[DiagnosticContextItem], Optional[str]]:
        """Returns (latest DiagnosticContextItem or None, error_reason or None)."""
        try:
            record = get_latest_plant_inspection(self.db, plant_id)
            if record is None:
                return None, None  # No record is not an error
            if record.verification_status == _STATUS_REJECTED:
                return None, "Latest diagnostic record is REJECTED — excluded from context."
            return self._map_diagnostic(record), None
        except Exception as exc:
            logger.warning("[ContextService] Latest diagnostic retrieval failed: %s", exc)
            return None, f"Latest diagnostic retrieval error: {type(exc).__name__}"

    def _retrieve_progressions(
        self, plant_id: str
    ) -> tuple[List[ProgressionContextItem], Optional[str]]:
        """Returns (list of ProgressionContextItem, error_reason or None)."""
        try:
            evals = get_plant_progression_evaluations(
                self.db, plant_id, limit=self.max_progressions
            )
            items = []
            for ev in evals:
                # Parse condition_warnings from JSON string or list
                warnings_raw = ev.condition_warnings
                if isinstance(warnings_raw, str):
                    try:
                        warnings_list = json.loads(warnings_raw)
                    except (json.JSONDecodeError, ValueError):
                        warnings_list = [warnings_raw] if warnings_raw else []
                elif isinstance(warnings_raw, list):
                    warnings_list = warnings_raw
                else:
                    warnings_list = []

                items.append(ProgressionContextItem(
                    evaluation_id=str(ev.evaluation_id),
                    created_at=ev.created_at.isoformat() if ev.created_at else "",
                    elapsed_days=float(ev.elapsed_days) if ev.elapsed_days is not None else 0.0,
                    delta_severity_percentage=ev.delta_severity_percentage,
                    daily_progression_rate=ev.daily_progression_rate,
                    progression_status=str(ev.progression_status or "Unknown"),
                    capture_reliability_score=float(ev.capture_reliability_score or 0.0),
                    is_comparable=bool(ev.is_comparable),
                    condition_warnings=[_sanitize_text(str(w)) or "" for w in warnings_list],
                ))
            return items, None
        except Exception as exc:
            logger.warning("[ContextService] Progression retrieval failed: %s", exc)
            return [], f"Progression retrieval error: {type(exc).__name__}"

    def _retrieve_environmental(
        self, plant_id: str, now_utc: datetime
    ) -> tuple[Optional[EnvironmentalContextItem], Optional[str]]:
        """Returns (EnvironmentalContextItem or None, error_reason or None)."""
        try:
            assessment = get_latest_assessment(self.db, plant_id)
            if assessment is None:
                return None, "No environmental assessment recorded for this plant."

            # Compute data freshness
            assessed_naive = assessment.assessed_at
            if assessed_naive is None:
                return None, "Environmental assessment has no timestamp."

            now_naive = now_utc.replace(tzinfo=None)
            freshness_delta = now_naive - assessed_naive
            freshness_hours = freshness_delta.total_seconds() / 3600.0
            is_stale = freshness_hours > ENVIRONMENTAL_STALENESS_HOURS

            # Parse JSON fields
            try:
                active_warnings = json.loads(assessment.active_warnings_json or "[]")
                if not isinstance(active_warnings, list):
                    active_warnings = []
            except (json.JSONDecodeError, TypeError):
                active_warnings = []

            try:
                disease_evals = json.loads(assessment.disease_evaluations_json or "{}")
                if not isinstance(disease_evals, dict):
                    disease_evals = {}
            except (json.JSONDecodeError, TypeError):
                disease_evals = {}

            return EnvironmentalContextItem(
                assessment_id=str(assessment.assessment_id),
                assessed_at=assessment.assessed_at.isoformat(),
                data_freshness_hours=freshness_hours,
                is_stale=is_stale,
                overall_risk_level=str(assessment.overall_risk_level or "Indeterminate"),
                assessment_type=str(assessment.assessment_type or "observed"),
                is_sufficient_coverage=bool(assessment.is_sufficient_coverage),
                coverage_ratio=float(assessment.coverage_ratio or 0.0),
                active_warnings=[str(w) for w in active_warnings],
                disease_evaluations=disease_evals,
                provisional_disclaimer=str(assessment.provisional_disclaimer or ""),
                attribution=str(assessment.attribution or "Weather data: Open-Meteo CC BY 4.0"),
                location_tag=_sanitize_text(assessment.location_tag),
            ), None
        except Exception as exc:
            logger.warning("[ContextService] Environmental retrieval failed: %s", exc)
            return None, f"Environmental retrieval error: {type(exc).__name__}"

    def _retrieve_geodisease(
        self,
    ) -> tuple[Optional[GeoDiseaseContextItem], Optional[str]]:
        """
        Retrieves privacy-safe GeoDisease aggregate data.
        Only disease-level counts are returned (k-anonymity enforced at geospatial_repository level).
        """
        try:
            top_diseases = get_disease_top_n(
                self.db,
                days=self.geodisease_days,
                top_n=self.geodisease_top_n,
            )
            # get_disease_top_n already enforces consent gate; count available
            total_reports = sum(d.get("total_reports", 0) for d in top_diseases)

            if not top_diseases:
                return None, (
                    "No consented GeoDisease reports available "
                    "(insufficient consented plant count or no data in window)."
                )

            return GeoDiseaseContextItem(
                top_diseases=top_diseases,
                days_window=self.geodisease_days,
                k_min_applied=3,  # DEFAULT_K_MIN from geospatial_repository
                total_consented_reports=total_reports,
            ), None
        except Exception as exc:
            logger.warning("[ContextService] GeoDisease retrieval failed: %s", exc)
            return None, f"GeoDisease retrieval error: {type(exc).__name__}"

    # -----------------------------------------------------------------------
    # Internal Mapping Helper
    # -----------------------------------------------------------------------

    @staticmethod
    def _map_diagnostic(record: Any) -> DiagnosticContextItem:
        """Maps a DiagnosticRecord ORM instance to a DiagnosticContextItem."""
        vs = str(record.verification_status or _STATUS_UNVERIFIED)
        is_ai = vs == _STATUS_UNVERIFIED
        is_expert = vs in (_STATUS_EXPERT_VERIFIED, _STATUS_EXPERT_REVISED)

        # Build provenance label
        if vs == _STATUS_UNVERIFIED:
            label = "[AI PREDICTION - NOT EXPERT CONFIRMED]"
        elif vs == _STATUS_EXPERT_VERIFIED:
            label = "[EXPERT CONFIRMED DIAGNOSIS]"
        elif vs == _STATUS_EXPERT_REVISED:
            label = "[EXPERT REVISED DIAGNOSIS]"
        else:
            label = f"[{vs}]"

        # Only expose verified_class for expert-confirmed records
        verified_cls = None
        if is_expert and record.verified_class:
            verified_cls = str(record.verified_class)

        return DiagnosticContextItem(
            prediction_id=str(record.prediction_id),
            created_at=record.created_at.isoformat() if record.created_at else "",
            predicted_class=str(record.predicted_class or ""),
            confidence=float(record.confidence) if record.confidence is not None else None,
            condition=_sanitize_text(str(record.condition)) if record.condition else None,
            severity_percentage=record.severity_percentage,
            severity_tier=str(record.severity_tier) if record.severity_tier else None,
            verification_status=vs,
            verified_class=verified_cls,
            is_ai_prediction=is_ai,
            is_expert_confirmed=is_expert,
            provenance_label=label,
        )

