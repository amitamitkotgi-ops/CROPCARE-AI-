"""
CROPCARE AI - Geodisease Intelligence Service
Module: app.services.geospatial_service

Stage 8.3 — Provisional Hotspot Severity Index (HSI) Engine &
             Disease Trend Velocity Service.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
MANDATORY DISCLAIMER
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
The Hotspot Severity Index (HSI) produced by this module is a
PROVISIONAL, composite data-quality index.  It has NOT been
validated against regional epidemiological field data, crop-loss
studies, or any peer-reviewed disease incidence benchmarks.

HSI MUST NOT be:
  • Presented as a clinically or scientifically validated
    disease-risk probability.
  • Used as a substitute for expert field diagnosis.
  • Interpreted as confirming active pathogen presence.

High HSI indicates elevated diagnostic *reporting* activity in a
geographic cluster.  It does not confirm disease incidence,
spread, or infection pressure.  All weights, thresholds, and
tier boundaries in geospatial_config.json are explicitly
provisional and require regional calibration before any
operational advisory use.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Architecture v2.0 privacy guarantees preserved:
  • k-anonymity (N ≥ 3 distinct plant entities) enforced by the
    geospatial_repository layer before this service receives data.
  • No individual plant_id, location_tag, or farmer identity is
    present in SpatialCluster or any output of this module.
  • Consent revocation is enforced dynamically in the repository
    layer before clusters reach this service.
  • REJECTED diagnostic records are excluded at the repository.

No GIS library dependencies — pure Python built-ins only.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, List, Optional

from sqlalchemy.orm import Session

from app.core.config import settings
from app.database.geospatial_repository import (
    SpatialCluster,
    GeospatialAggregationResult,
    aggregate_spatial_clusters,
    get_temporal_window_counts,
    DEFAULT_K_MIN,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration loading
# ---------------------------------------------------------------------------

_GEOSPATIAL_CONFIG_PATH: Path = (
    Path(__file__).resolve().parent.parent / "ml" / "geospatial_config.json"
)


def _load_config() -> Dict:
    """
    Load geospatial_config.json.  Raises RuntimeError if missing or invalid.
    Returns the parsed config dict.
    """
    if not _GEOSPATIAL_CONFIG_PATH.exists():
        raise RuntimeError(
            f"[GeospatialService] geospatial_config.json not found at "
            f"{_GEOSPATIAL_CONFIG_PATH}.  Cannot compute HSI without configuration."
        )
    with _GEOSPATIAL_CONFIG_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


# Cache config at import time; tests can call _load_config() directly.
try:
    _CONFIG: Dict = _load_config()
except RuntimeError:
    _CONFIG = {}

# Mandatory disclaimer injected into every HSI result
_HSI_DISCLAIMER: str = (
    "PROVISIONAL: HSI scores are composite data-quality indicators only. "
    "They have not been validated against regional epidemiological field data "
    "and MUST NOT be interpreted as clinically validated disease-risk "
    "probabilities or as confirmation of active pathogen infection."
)

_TREND_DISCLAIMER: str = (
    "PROVISIONAL: Trend classification is based on diagnostic report volume "
    "changes only. Report volume alone does not establish disease spread or "
    "infection pressure. All thresholds require regional calibration."
)


# ---------------------------------------------------------------------------
# Output data-transfer objects
# ---------------------------------------------------------------------------

@dataclass
class HSIComponentScores:
    """
    Decomposed component scores for one SpatialCluster's HSI calculation.

    All component scores are in [0.0, 1.0].
    weighted_* fields are each component_score * configured weight.
    """
    severity_score: float = 0.0
    concentration_score: float = 0.0
    verification_score: float = 0.0
    recency_score: float = 0.0

    weighted_severity: float = 0.0
    weighted_concentration: float = 0.0
    weighted_verification: float = 0.0
    weighted_recency: float = 0.0

    # Configured weights (from config — exposed for transparency)
    weight_severity: float = 0.30
    weight_concentration: float = 0.25
    weight_verification: float = 0.25
    weight_recency: float = 0.20


@dataclass
class HSIResult:
    """
    Hotspot Severity Index result for one spatial cluster.

    Fields
    ------
    cluster_lat, cluster_lon:
        Cluster centroid (2-decimal precision, ~1.1 km cell). PII-free.
    hsi_score:
        Composite HSI score [0.0, 1.0], or None when INDETERMINATE.
    hsi_tier:
        "HIGH" / "MODERATE" / "LOW" / "INDETERMINATE"
    is_indeterminate:
        True when below minimum evidence threshold.
    indeterminate_reason:
        Explanation of why HSI could not be computed (when is_indeterminate=True).
    components:
        Component-level score breakdown for transparency.
    evidence_quality:
        "STRONG" / "MODERATE" / "WEAK" / "INSUFFICIENT"
    distinct_plants_count:
        Distinct contributing plant entities (k-anonymity denominator).
    total_reports:
        Total eligible reports in this cluster.
    expert_verified_reports:
        Reports with EXPERT_VERIFIED or EXPERT_REVISED status.
    verification_coverage:
        Fraction of reports with expert verification [0.0, 1.0].
    config_version:
        HSI configuration version string (from geospatial_config.json).
    is_provisional_hsi:
        Always True — affirms provisional status in every result.
    disclaimer:
        Mandatory provisional disclaimer text.
    """
    # Cluster identity (PII-free centroid)
    cluster_lat: float
    cluster_lon: float

    # HSI outcome
    hsi_score: Optional[float]
    hsi_tier: str  # HIGH | MODERATE | LOW | INDETERMINATE
    is_indeterminate: bool
    indeterminate_reason: Optional[str]

    # Component transparency
    components: HSIComponentScores

    # Evidence quality
    evidence_quality: str   # STRONG | MODERATE | WEAK | INSUFFICIENT
    distinct_plants_count: int
    total_reports: int
    expert_verified_reports: int
    verification_coverage: float

    # Provenance
    config_version: str
    is_provisional_hsi: bool = True
    disclaimer: str = _HSI_DISCLAIMER


@dataclass
class TrendResult:
    """
    Disease trend velocity result for a geographic cluster or region.

    Trend is derived from comparing current-window vs. baseline-window
    report counts, both limited to consented, non-REJECTED records.

    Fields
    ------
    trend_label:
        "INCREASING" / "DECREASING" / "STABLE" / "INSUFFICIENT_DATA"
    current_cases:
        Eligible reports in the current 14-day window.
    baseline_cases:
        Eligible reports in the preceding 14-day window.
    current_distinct_plants:
        Distinct plant entities in the current window.
    baseline_distinct_plants:
        Distinct plant entities in the baseline window.
    change_ratio:
        current / baseline, or None when baseline == 0.
    is_suppressed:
        True when combined evidence is below k-anonymity/minimum threshold.
    suppression_reason:
        Why the trend result is suppressed (when is_suppressed=True).
    window_days:
        Duration of each window in days (from config).
    current_window_start_utc:
        Start of the current observation window.
    current_window_end_utc:
        End of the current observation window.
    baseline_window_start_utc:
        Start of the baseline window.
    baseline_window_end_utc:
        End of the baseline window.
    is_provisional_trend:
        Always True — affirms provisional status.
    disclaimer:
        Mandatory provisional disclaimer text.
    """
    trend_label: str  # INCREASING | DECREASING | STABLE | INSUFFICIENT_DATA
    current_cases: int
    baseline_cases: int
    current_distinct_plants: int
    baseline_distinct_plants: int
    change_ratio: Optional[float]
    is_suppressed: bool
    suppression_reason: Optional[str]
    window_days: int
    current_window_start_utc: Optional[datetime]
    current_window_end_utc: Optional[datetime]
    baseline_window_start_utc: Optional[datetime]
    baseline_window_end_utc: Optional[datetime]
    is_provisional_trend: bool = True
    disclaimer: str = _TREND_DISCLAIMER


@dataclass
class GeoIntelligenceResult:
    """
    Combined geospatial intelligence output: aggregated clusters enriched
    with HSI scores and trend analysis.
    """
    # Underlying aggregation result from repository
    aggregation: GeospatialAggregationResult

    # HSI-enriched cluster results (one per public cluster)
    hsi_results: List[HSIResult] = field(default_factory=list)

    # Regional trend result (across all consented records)
    trend_result: Optional[TrendResult] = None

    # Metadata
    hsi_config_version: str = ""
    generated_at_utc: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc).replace(tzinfo=None)
    )
    is_provisional: bool = True
    hsi_disclaimer: str = _HSI_DISCLAIMER
    trend_disclaimer: str = _TREND_DISCLAIMER


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _compute_severity_component(cluster: SpatialCluster, cfg: Dict) -> float:
    """
    Weighted proportion of High/Medium/Low severity reports.

    severity_score = Σ(severity_weight[tier] * count[tier]) / total_reports
    Clipped to [0.0, 1.0].
    """
    total = cluster.total_reports_count
    if total == 0:
        return 0.0

    sev_weights: Dict[str, float] = cfg["hsi"]["components"]["severity_score"]["severity_weights"]
    weighted_sum = 0.0
    for tier, count in cluster.severity_breakdown.items():
        w = sev_weights.get(tier, 0.0)
        weighted_sum += w * count

    return min(1.0, max(0.0, weighted_sum / total))


def _compute_concentration_component(cluster: SpatialCluster, cfg: Dict) -> float:
    """
    Logarithmic compression of report density per distinct plant.

    concentration_score = log10(1 + reports_per_plant) / log10(1 + scale_factor)

    scale_factor = 10 — a cluster averaging 10 reports per plant scores 1.0.
    This penalises bulk single-farm reporting vs. distributed multi-farm clusters.
    Clipped to [0.0, 1.0].
    """
    plants = cluster.distinct_plants_count
    total = cluster.total_reports_count
    if plants == 0 or total == 0:
        return 0.0

    reports_per_plant = total / plants
    # scale_factor = 10 → log10(11)/log10(11) = 1.0 at that density
    scale_factor = 10.0
    score = math.log10(1.0 + reports_per_plant) / math.log10(1.0 + scale_factor)
    return min(1.0, max(0.0, score))


def _compute_verification_component(cluster: SpatialCluster) -> float:
    """
    Fraction of expert-verified reports in the cluster.
    verification_score = verified_reports / total_reports
    """
    total = cluster.total_reports_count
    if total == 0:
        return 0.0
    return min(1.0, max(0.0, cluster.verified_reports_count / total))


def _compute_recency_component(cluster: SpatialCluster, cfg: Dict) -> float:
    """
    Exponential decay recency score based on the age of the most recent report.

    recency_score = exp(-λ * age_days)   where λ = ln(2) / half_life_days

    Uses last_observed_utc as a single-point representative of cluster recency.
    If no timestamp is available, returns 0.5 (neutral).
    """
    half_life: float = cfg["hsi"]["components"]["recency_score"]["decay_half_life_days"]
    lam = math.log(2.0) / half_life  # decay constant

    if cluster.last_observed_utc is None:
        return 0.5  # neutral when no timestamp

    now = _utc_now()
    age_days = max(0.0, (now - cluster.last_observed_utc).total_seconds() / 86400.0)
    return min(1.0, max(0.0, math.exp(-lam * age_days)))


def _classify_evidence_quality(
    distinct_plants: int,
    verification_ratio: float,
    cfg: Dict,
) -> str:
    """
    Returns evidence quality classification:
    "STRONG" / "MODERATE" / "WEAK" / "INSUFFICIENT"
    """
    eq = cfg["evidence_quality"]["classification"]

    if distinct_plants < cfg["hsi"]["minimum_evidence"]["min_distinct_plants"]:
        return "INSUFFICIENT"
    if (
        distinct_plants >= eq["STRONG"]["min_distinct_plants"]
        and verification_ratio >= eq["STRONG"]["min_verification_ratio"]
    ):
        return "STRONG"
    if (
        distinct_plants >= eq["MODERATE"]["min_distinct_plants"]
        and verification_ratio >= eq["MODERATE"]["min_verification_ratio"]
    ):
        return "MODERATE"
    return "WEAK"


def _hsi_tier_from_score(score: float, cfg: Dict) -> str:
    """
    Maps HSI score [0.0, 1.0] to tier label using config thresholds.
    Thresholds are evaluated from highest to lowest.
    """
    tiers = cfg["hsi"]["tiers"]
    if score >= tiers["HIGH"]["min_score"]:
        return "HIGH"
    if score >= tiers["MODERATE"]["min_score"]:
        return "MODERATE"
    return "LOW"


# ---------------------------------------------------------------------------
# HSI Engine — public function
# ---------------------------------------------------------------------------

def compute_hsi(cluster: SpatialCluster, config: Optional[Dict] = None) -> HSIResult:
    """
    Compute the provisional Hotspot Severity Index for one SpatialCluster.

    Parameters
    ----------
    cluster : SpatialCluster
        A single privacy-safe spatial cluster from the geospatial repository.
        Must have already passed the k-anonymity gate (distinct_plants_count
        >= k_min) in the repository layer.
    config : dict or None
        HSI configuration dict.  Uses module-level cached config when None.

    Returns
    -------
    HSIResult
        Component-level scores, composite HSI, tier, evidence quality, and
        provenance metadata.  Returns INDETERMINATE when evidence is below
        the configured minimum threshold.

    Privacy
    -------
    This function operates only on aggregated SpatialCluster objects.
    No plant_id, location_tag, or farmer identity is accessible or exposed.
    """
    cfg = config if config is not None else _CONFIG
    if not cfg:
        cfg = _load_config()

    hsi_cfg = cfg.get("hsi", {})
    config_version: str = hsi_cfg.get("config_version", "unknown")
    min_plants: int = hsi_cfg.get("minimum_evidence", {}).get("min_distinct_plants", 3)
    min_reports: int = hsi_cfg.get("minimum_evidence", {}).get("min_total_reports", 3)

    # ── Minimum evidence gate ────────────────────────────────────────────────
    insufficient_plants = cluster.distinct_plants_count < min_plants
    insufficient_reports = cluster.total_reports_count < min_reports

    if insufficient_plants or insufficient_reports:
        reason_parts = []
        if insufficient_plants:
            reason_parts.append(
                f"distinct_plants={cluster.distinct_plants_count} < "
                f"minimum={min_plants}"
            )
        if insufficient_reports:
            reason_parts.append(
                f"total_reports={cluster.total_reports_count} < "
                f"minimum={min_reports}"
            )
        reason = "; ".join(reason_parts)

        verification_coverage = (
            cluster.verified_reports_count / cluster.total_reports_count
            if cluster.total_reports_count > 0
            else 0.0
        )
        eq = _classify_evidence_quality(cluster.distinct_plants_count, verification_coverage, cfg)

        return HSIResult(
            cluster_lat=cluster.cluster_lat,
            cluster_lon=cluster.cluster_lon,
            hsi_score=None,
            hsi_tier=hsi_cfg.get("indeterminate_label", "INDETERMINATE"),
            is_indeterminate=True,
            indeterminate_reason=reason,
            components=HSIComponentScores(),
            evidence_quality=eq,
            distinct_plants_count=cluster.distinct_plants_count,
            total_reports=cluster.total_reports_count,
            expert_verified_reports=cluster.verified_reports_count,
            verification_coverage=round(verification_coverage, 4),
            config_version=config_version,
        )

    # ── Component scores ─────────────────────────────────────────────────────
    comp_cfg = hsi_cfg.get("components", {})

    s_score = _compute_severity_component(cluster, cfg)
    c_score = _compute_concentration_component(cluster, cfg)
    v_score = _compute_verification_component(cluster)
    r_score = _compute_recency_component(cluster, cfg)

    w_sev = comp_cfg.get("severity_score", {}).get("weight", 0.30)
    w_con = comp_cfg.get("concentration_score", {}).get("weight", 0.25)
    w_ver = comp_cfg.get("verification_score", {}).get("weight", 0.25)
    w_rec = comp_cfg.get("recency_score", {}).get("weight", 0.20)

    # Normalise weights in case they don't sum to exactly 1.0
    weight_sum = w_sev + w_con + w_ver + w_rec
    if weight_sum <= 0.0:
        weight_sum = 1.0

    ws_sev = w_sev / weight_sum
    ws_con = w_con / weight_sum
    ws_ver = w_ver / weight_sum
    ws_rec = w_rec / weight_sum

    hsi_score = round(
        ws_sev * s_score + ws_con * c_score + ws_ver * v_score + ws_rec * r_score,
        4,
    )
    hsi_score = min(1.0, max(0.0, hsi_score))
    tier = _hsi_tier_from_score(hsi_score, cfg)

    # ── Verification coverage ────────────────────────────────────────────────
    total = cluster.total_reports_count
    verification_coverage = round(cluster.verified_reports_count / total, 4) if total > 0 else 0.0
    eq = _classify_evidence_quality(cluster.distinct_plants_count, verification_coverage, cfg)

    components = HSIComponentScores(
        severity_score=round(s_score, 4),
        concentration_score=round(c_score, 4),
        verification_score=round(v_score, 4),
        recency_score=round(r_score, 4),
        weighted_severity=round(ws_sev * s_score, 4),
        weighted_concentration=round(ws_con * c_score, 4),
        weighted_verification=round(ws_ver * v_score, 4),
        weighted_recency=round(ws_rec * r_score, 4),
        weight_severity=round(w_sev, 4),
        weight_concentration=round(w_con, 4),
        weight_verification=round(w_ver, 4),
        weight_recency=round(w_rec, 4),
    )

    return HSIResult(
        cluster_lat=cluster.cluster_lat,
        cluster_lon=cluster.cluster_lon,
        hsi_score=hsi_score,
        hsi_tier=tier,
        is_indeterminate=False,
        indeterminate_reason=None,
        components=components,
        evidence_quality=eq,
        distinct_plants_count=cluster.distinct_plants_count,
        total_reports=total,
        expert_verified_reports=cluster.verified_reports_count,
        verification_coverage=verification_coverage,
        config_version=config_version,
    )


# ---------------------------------------------------------------------------
# Trend Engine — public function
# ---------------------------------------------------------------------------

def compute_trend(
    db: Session,
    disease_class_filter: Optional[str] = None,
    config: Optional[Dict] = None,
    k_min: int = DEFAULT_K_MIN,
) -> TrendResult:
    """
    Compute the disease trend velocity over two consecutive 14-day windows.

    Windows (from geospatial_config.json):
        Current:  [now - window_days,     now]
        Baseline: [now - 2*window_days,   now - window_days]

    Classification rules:
        INCREASING    — current / baseline >= 1.25
        DECREASING    — current / baseline <= 0.80
        STABLE        — ratio between 0.80 and 1.25
        INSUFFICIENT_DATA — combined evidence below minimum threshold
                            OR k-anonymity not met across both windows

    Zero-baseline rule:
        If baseline == 0 and current > 0 → INCREASING
        If both == 0 → INSUFFICIENT_DATA

    Parameters
    ----------
    db : Session
        Active SQLAlchemy session.
    disease_class_filter : str or None
        Restrict to a specific disease class label.  None = all diseases.
    config : dict or None
        Geospatial config dict.  Uses module-level cache when None.
    k_min : int
        Minimum distinct plants required across both windows combined to
        return a classified trend (privacy gate).

    Returns
    -------
    TrendResult
        Trend label, raw counts, ratio, suppression status, and provenance.

    Privacy
    -------
    Uses geospatial_repository.get_temporal_window_counts() which enforces
    the consent gate and REJECTED exclusion.  No individual coordinates or
    plant_id values are present in the output.
    """
    cfg = config if config is not None else _CONFIG
    if not cfg:
        cfg = _load_config()

    trend_cfg = cfg.get("trend", {})
    window_days: int = trend_cfg.get("window_days", 14)
    min_reports_combined: int = (
        trend_cfg.get("minimum_evidence", {}).get("min_total_reports_combined", 3)
    )
    min_plants_combined: int = (
        trend_cfg.get("minimum_evidence", {}).get("min_distinct_plants_combined", 2)
    )
    increasing_ratio: float = (
        trend_cfg.get("classification", {}).get("INCREASING", {}).get("threshold_ratio", 1.25)
    )
    decreasing_ratio: float = (
        trend_cfg.get("classification", {}).get("DECREASING", {}).get("threshold_ratio", 0.80)
    )

    # ── Fetch window counts from repository ──────────────────────────────────
    window_data = get_temporal_window_counts(
        db=db,
        window_days=window_days,
        disease_class_filter=disease_class_filter,
    )

    curr_cases: int = window_data["current_window_cases"]
    base_cases: int = window_data["baseline_window_cases"]
    curr_plants: int = window_data["current_window_distinct_plants"]
    base_plants: int = window_data["baseline_window_distinct_plants"]

    curr_start: Optional[datetime] = window_data.get("current_window_start_utc")
    curr_end: Optional[datetime] = window_data.get("current_window_end_utc")
    base_start: Optional[datetime] = window_data.get("baseline_window_start_utc")
    base_end: Optional[datetime] = window_data.get("baseline_window_end_utc")

    combined_cases = curr_cases + base_cases
    combined_plants = max(curr_plants, base_plants)  # peak distinct plants

    # ── k-anonymity / minimum evidence gate ─────────────────────────────────
    insufficient_reports = combined_cases < min_reports_combined
    insufficient_plants = combined_plants < min_plants_combined

    if insufficient_reports or insufficient_plants:
        reason_parts = []
        if insufficient_reports:
            reason_parts.append(
                f"combined_cases={combined_cases} < minimum={min_reports_combined}"
            )
        if insufficient_plants:
            reason_parts.append(
                f"combined_distinct_plants={combined_plants} < minimum={min_plants_combined}"
            )
        return TrendResult(
            trend_label="INSUFFICIENT_DATA",
            current_cases=curr_cases,
            baseline_cases=base_cases,
            current_distinct_plants=curr_plants,
            baseline_distinct_plants=base_plants,
            change_ratio=None,
            is_suppressed=True,
            suppression_reason="; ".join(reason_parts),
            window_days=window_days,
            current_window_start_utc=curr_start,
            current_window_end_utc=curr_end,
            baseline_window_start_utc=base_start,
            baseline_window_end_utc=base_end,
        )

    # ── Zero-baseline rule ───────────────────────────────────────────────────
    if base_cases == 0 and curr_cases == 0:
        return TrendResult(
            trend_label="INSUFFICIENT_DATA",
            current_cases=0,
            baseline_cases=0,
            current_distinct_plants=curr_plants,
            baseline_distinct_plants=base_plants,
            change_ratio=None,
            is_suppressed=True,
            suppression_reason="Both current and baseline windows have zero eligible reports.",
            window_days=window_days,
            current_window_start_utc=curr_start,
            current_window_end_utc=curr_end,
            baseline_window_start_utc=base_start,
            baseline_window_end_utc=base_end,
        )

    if base_cases == 0:
        # New emergence: activity in current window, none in baseline
        return TrendResult(
            trend_label="INCREASING",
            current_cases=curr_cases,
            baseline_cases=0,
            current_distinct_plants=curr_plants,
            baseline_distinct_plants=base_plants,
            change_ratio=None,  # undefined — division by zero avoided
            is_suppressed=False,
            suppression_reason=None,
            window_days=window_days,
            current_window_start_utc=curr_start,
            current_window_end_utc=curr_end,
            baseline_window_start_utc=base_start,
            baseline_window_end_utc=base_end,
        )

    # ── Standard ratio classification ────────────────────────────────────────
    ratio = round(curr_cases / base_cases, 4)

    if ratio >= increasing_ratio:
        label = "INCREASING"
    elif ratio <= decreasing_ratio:
        label = "DECREASING"
    else:
        label = "STABLE"

    return TrendResult(
        trend_label=label,
        current_cases=curr_cases,
        baseline_cases=base_cases,
        current_distinct_plants=curr_plants,
        baseline_distinct_plants=base_plants,
        change_ratio=ratio,
        is_suppressed=False,
        suppression_reason=None,
        window_days=window_days,
        current_window_start_utc=curr_start,
        current_window_end_utc=curr_end,
        baseline_window_start_utc=base_start,
        baseline_window_end_utc=base_end,
    )


# ---------------------------------------------------------------------------
# Combined geo-intelligence entry point
# ---------------------------------------------------------------------------

def compute_geo_intelligence(
    db: Session,
    k_min: int = DEFAULT_K_MIN,
    days: Optional[int] = None,
    disease_class_filter: Optional[str] = None,
    severity_tier_filter: Optional[str] = None,
    verification_status_filter: Optional[str] = None,
    config: Optional[Dict] = None,
) -> GeoIntelligenceResult:
    """
    Full Stage 8.3 geo-intelligence pipeline:

    1. Aggregate spatial clusters from repository (consent-gated, k-anonymous).
    2. Compute provisional HSI for each public cluster.
    3. Compute regional disease trend over two 14-day windows.
    4. Annotate SpatialCluster objects with hotspot_score and hotspot_tier.
    5. Return GeoIntelligenceResult containing all outputs.

    Parameters
    ----------
    db : Session
        Active SQLAlchemy session.
    k_min : int
        k-anonymity threshold (minimum distinct plant entities per cluster).
    days : int or None
        Temporal filter for aggregation look-back (None = all history).
    disease_class_filter : str or None
        Restrict to one disease class.
    severity_tier_filter : str or None
        Restrict to one severity tier.
    verification_status_filter : str or None
        Restrict to one verification status.
    config : dict or None
        Config override (for testing).

    Returns
    -------
    GeoIntelligenceResult
        Privacy-safe, HSI-enriched geo-intelligence output.

    Privacy
    -------
    All privacy guarantees from Stage 8.2 are preserved:
      • k-anonymity enforced at the repository layer.
      • No individual plant_id, coordinates, or PII in output.
      • REJECTED records excluded at repository layer.
      • Consent revocation respected dynamically at repository layer.
    """
    cfg = config if config is not None else _CONFIG
    if not cfg:
        cfg = _load_config()

    hsi_config_version = cfg.get("hsi", {}).get("config_version", "unknown")

    # Step 1 — Aggregate clusters (privacy gated by repository)
    aggregation = aggregate_spatial_clusters(
        db=db,
        k_min=k_min,
        days=days,
        disease_class_filter=disease_class_filter,
        severity_tier_filter=severity_tier_filter,
        verification_status_filter=verification_status_filter,
    )

    # Step 2 — Compute HSI per cluster
    hsi_results: List[HSIResult] = []
    for cluster in aggregation.clusters:
        hsi = compute_hsi(cluster, config=cfg)
        hsi_results.append(hsi)

        # Annotate the cluster in-place for callers that iterate aggregation.clusters
        cluster.hotspot_score = hsi.hsi_score
        cluster.hotspot_tier = hsi.hsi_tier
        cluster.is_provisional_hsi = True

    # Sort clusters by HSI score descending (INDETERMINATE clusters last)
    aggregation.clusters.sort(
        key=lambda c: (c.hotspot_score is not None, c.hotspot_score or 0.0),
        reverse=True,
    )
    hsi_results.sort(
        key=lambda h: (not h.is_indeterminate, h.hsi_score or 0.0),
        reverse=True,
    )

    # Step 3 — Compute regional trend
    trend = compute_trend(
        db=db,
        disease_class_filter=disease_class_filter,
        config=cfg,
        k_min=k_min,
    )

    logger.info(
        "[GeospatialService] GeoIntelligence complete: %d HSI results, trend=%s, "
        "config_version=%s.",
        len(hsi_results),
        trend.trend_label,
        hsi_config_version,
    )

    return GeoIntelligenceResult(
        aggregation=aggregation,
        hsi_results=hsi_results,
        trend_result=trend,
        hsi_config_version=hsi_config_version,
    )

