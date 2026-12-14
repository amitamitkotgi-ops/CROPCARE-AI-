"""
CROPCARE AI - Geodisease Intelligence Data Repository
Module: app.database.geospatial_repository

Provides pure-Python spatial aggregation over diagnostic_records linked to
registered plants that have explicitly granted location consent.

Architecture v2.0 privacy guarantees enforced at every query:

  Layer 1 — Explicit Consent Gate:
      Only plants with location_consent=True, non-NULL lat_approx/lon_approx,
      and status != 'Archived' are eligible.  Consent may be revoked at any
      time; the gate is re-evaluated dynamically on every query.

  Layer 2 — Coordinate Truncation:
      Plant.lat_approx and Plant.lon_approx are already stored at 2-decimal
      precision (~1.1 km) by Phase 7 registration logic.  This module
      trusts those values and does not apply additional rounding.

  Layer 3 — Distinct-Entity k-Anonymity (k_min = 3 by default):
      A spatial bin is emitted in public query results only when it contains
      records from at least k_min *distinct* plant_id values.
      Raw report count is NEVER used as the k-anonymity threshold.
      Sub-threshold bins are suppressed from cluster results but their counts
      are still pooled into regional (0.1-degree) macro summaries.

  Layer 4 — Aggregated Cluster Centroids Only:
      No individual plant coordinate is ever returned.  Callers receive only
      the grid-cell centroid (the already-rounded lat_approx / lon_approx pair
      from the consented Plant record) together with aggregate statistics.

  Layer 5 — PII Scrubbing:
      Returned data structures contain no plant_id, location_tag, grower notes,
      leaf image paths, or any other personally identifying information.

No GIS or spatial library dependencies — coordinate math uses only Python
built-ins (round, math.log10, math.exp).
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Tuple

from sqlalchemy import func, and_, case, or_
from sqlalchemy.orm import Session

from app.database.auth_models import Farm, User
from app.database.models import Plant, DiagnosticRecord
from app.database.geodisease_models import VERIFICATION_STATUS_REJECTED

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

#: Default minimum distinct plant entities required for a cluster to be
#: included in public spatial results (k-anonymity gate).
DEFAULT_K_MIN: int = 3

#: Base grid resolution (degrees).  0.01° ≈ 1.1 km × 1.1 km at the equator.
BASE_GRID_DEG: float = 0.01

#: Macro grid resolution (degrees).  0.1° ≈ 11 km × 11 km.
MACRO_GRID_DEG: float = 0.1

#: Severity tier ordering (ascending severity).
SEVERITY_ORDER: Dict[str, int] = {"Low": 1, "Medium": 2, "High": 3}


# ---------------------------------------------------------------------------
# Lightweight data-transfer objects (no SQLAlchemy, no Pydantic here)
# ---------------------------------------------------------------------------

@dataclass
class DiseaseCount:
    """Case counts for a single disease class within one spatial bin."""
    disease_class: str
    total_reports: int = 0
    verified_reports: int = 0       # EXPERT_VERIFIED + EXPERT_REVISED
    unverified_reports: int = 0     # UNVERIFIED only


@dataclass
class SpatialCluster:
    """
    Privacy-safe aggregated summary for a single spatial grid cell.

    Public fields intentionally omit:
      - Any individual plant_id
      - location_tag / grower notes / leaf image paths
      - Exact sub-cell coordinates

    cluster_lat / cluster_lon are the cell centroid values (already-rounded
    to 2 decimal places from Plant registration), not an individual location.
    """
    # Cell centroid — safe to expose (2-decimal precision, ~1.1 km cell)
    cluster_lat: float
    cluster_lon: float
    cell_size_deg: float = BASE_GRID_DEG

    # k-anonymity entity count (distinct plants/farms — NOT raw report count)
    distinct_plants_count: int = 0

    # Report volume aggregates
    total_reports_count: int = 0
    verified_reports_count: int = 0    # EXPERT_VERIFIED + EXPERT_REVISED
    unverified_reports_count: int = 0  # UNVERIFIED

    # Disease breakdown (PII-free)
    disease_breakdown: List[DiseaseCount] = field(default_factory=list)

    # Severity distribution
    severity_breakdown: Dict[str, int] = field(default_factory=lambda: {"Low": 0, "Medium": 0, "High": 0})

    # Confidence and time range
    avg_confidence: Optional[float] = None
    first_observed_utc: Optional[datetime] = None
    last_observed_utc: Optional[datetime] = None

    # Provisional HSI fields (populated by Stage 8.3 engine — None here)
    hotspot_score: Optional[float] = None
    hotspot_tier: Optional[str] = None
    is_provisional_hsi: bool = True


@dataclass
class MacroRegionSummary:
    """
    Coarser (0.1-degree) regional summary used for sub-k suppressed cells.
    Counts are always rolled up to macro level regardless of k-anonymity.
    """
    macro_lat: float               # 0.1-degree grid centroid
    macro_lon: float
    total_reports: int = 0
    distinct_plants: int = 0
    suppressed_base_cells: int = 0  # cells below k_min that were suppressed


@dataclass
class GeospatialAggregationResult:
    """Full output of a spatial aggregation query."""
    # Clusters that passed k-anonymity (distinct_plants_count >= k_min)
    clusters: List[SpatialCluster] = field(default_factory=list)

    # Macro-level summaries including suppressed cells
    macro_regions: List[MacroRegionSummary] = field(default_factory=list)

    # Metadata
    total_consented_reports: int = 0
    total_consented_plants: int = 0
    total_active_clusters: int = 0      # clusters with distinct_plants >= k_min
    total_suppressed_cells: int = 0     # cells below k_min

    generated_at_utc: datetime = field(default_factory=lambda: datetime.now(timezone.utc).replace(tzinfo=None))
    k_min_applied: int = DEFAULT_K_MIN


# ---------------------------------------------------------------------------
# Internal helpers — coordinate grid math
# ---------------------------------------------------------------------------

def _snap_to_grid(value: float, resolution: float) -> float:
    """
    Snaps a coordinate to the nearest grid-cell centroid at *resolution* degrees.

    Because Plant.lat_approx and Plant.lon_approx are stored at exactly 2
    decimal places (round(..., 2)), snapping to BASE_GRID_DEG (0.01°) is a
    no-op in practice — the value is already at that precision.  Snapping to
    MACRO_GRID_DEG (0.1°) uses the same formula.

    Example:
        _snap_to_grid(18.52, 0.01) -> 18.52
        _snap_to_grid(18.52, 0.1)  -> 18.5
    """
    factor = 1.0 / resolution
    return round(round(value * factor) / factor, 10)


def _base_cell_key(lat: float, lon: float) -> Tuple[float, float]:
    return (_snap_to_grid(lat, BASE_GRID_DEG), _snap_to_grid(lon, BASE_GRID_DEG))


def _macro_cell_key(lat: float, lon: float) -> Tuple[float, float]:
    return (_snap_to_grid(lat, MACRO_GRID_DEG), _snap_to_grid(lon, MACRO_GRID_DEG))


# ---------------------------------------------------------------------------
# Core consent gate
# ---------------------------------------------------------------------------

def _consented_plant_subquery(db: Session):
    """
    Returns a SQLAlchemy query of Plant objects that satisfy all five
    location-consent gate criteria:

      1. location_consent == True
      2. lat_approx IS NOT NULL
      3. lon_approx IS NOT NULL
      4. status != 'Archived'   (Archived plants are excluded from surveillance)
      5. Implicitly: plant must exist (inner-join with diagnostic_records)

    This is the single authoritative consent filter used by every public
    geospatial query in this module.
    """
    return db.query(Plant).filter(
        Plant.location_consent.is_(True),
        Plant.lat_approx.isnot(None),
        Plant.lon_approx.isnot(None),
        Plant.status != "Archived",
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _consented_farm_subquery(db: Session):
    """
    Returns Farm rows satisfying all farm-level & user-level surveillance gates:
      1. Farm.location_consent == True
      2. User.consent_aggregated_surveillance == True
      3. User.is_active == True
      4. Farm.is_archived == False
      5. Farm.lat_approx IS NOT NULL AND Farm.lon_approx IS NOT NULL
    Never substitutes Plant.location_consent for farm/user permissions.
    """
    return (
        db.query(Farm)
        .join(User, Farm.user_id == User.user_id)
        .filter(
            Farm.location_consent.is_(True),
            User.consent_aggregated_surveillance.is_(True),
            User.is_active.is_(True),
            Farm.is_archived.is_(False),
            Farm.lat_approx.isnot(None),
            Farm.lon_approx.isnot(None),
        )
    )


def get_consented_farms(db: Session) -> List[Farm]:
    """Returns all farms passing both farm.location_consent and user.consent_aggregated_surveillance."""
    return _consented_farm_subquery(db).all()


def get_consented_plants(db: Session) -> List[Plant]:
    """
    Returns all plants currently passing the location-consent gate.

    Useful for surveillance summary counts.  Returns ORM objects; callers
    must NOT expose plant_id or location_tag to public endpoints.
    """
    plants = _consented_plant_subquery(db).all()
    logger.debug("[GeoRepository] %d plants pass consent gate.", len(plants))
    return plants


def aggregate_spatial_clusters(
    db: Session,
    k_min: int = DEFAULT_K_MIN,
    days: Optional[int] = None,
    disease_class_filter: Optional[str] = None,
    severity_tier_filter: Optional[str] = None,
    verification_status_filter: Optional[str] = None,
) -> GeospatialAggregationResult:
    """
    Aggregates consented diagnostic records into spatial grid clusters.

    Parameters
    ----------
    db : Session
        Active SQLAlchemy session.
    k_min : int
        Minimum distinct plant entities (farms) required for a base cell to be
        included in the public ``clusters`` list.  Default: 3.
    days : int or None
        Look-back window in days from now.  None = all history.
    disease_class_filter : str or None
        Restrict results to a specific predicted_class (or verified_class if
        EXPERT_REVISED).  None = all diseases.
    severity_tier_filter : str or None
        Restrict to 'Low', 'Medium', or 'High'.  None = all severities.
    verification_status_filter : str or None
        Restrict to 'UNVERIFIED', 'EXPERT_VERIFIED', 'EXPERT_REVISED'.
        None = all statuses except REJECTED (always excluded).

    Returns
    -------
    GeospatialAggregationResult
        Privacy-safe aggregation result.  ``clusters`` contains only cells
        with >= k_min distinct plants.  ``macro_regions`` rolls up all cells
        (including suppressed sub-k cells) to 0.1-degree resolution.

    Privacy guarantees:
        - Only plants with location_consent=True, non-null coords, and
          status != 'Archived' are queried.
        - REJECTED records are always excluded.
        - No plant_id, location_tag, or grower identity appears in output.
        - Cluster centroids are the already-rounded 2-decimal coordinates.
        - Cells below k_min are suppressed from cluster output.
    """
    result = GeospatialAggregationResult(k_min_applied=k_min)

    # ── Step 1: Identify all currently consented plants & farms ───────────
    consented_plants = _consented_plant_subquery(db).all()
    consented_farms = _consented_farm_subquery(db).all()
    if not consented_plants and not consented_farms:
        logger.info("[GeoRepository] No consented plants or farms found — returning empty aggregation.")
        return result

    # Map plant_id / farm_id -> (lat_approx, lon_approx) for join (no PII in result)
    consented_plant_ids = {p.plant_id for p in consented_plants}
    plant_to_coords: Dict[str, Tuple[float, float]] = {
        p.plant_id: (p.lat_approx, p.lon_approx) for p in consented_plants
    }
    consented_farm_ids = {f.farm_id for f in consented_farms}
    farm_to_coords: Dict[str, Tuple[float, float]] = {
        f.farm_id: (f.lat_approx, f.lon_approx) for f in consented_farms
    }
    result.total_consented_plants = len(consented_plant_ids) + len(consented_farm_ids)

    # ── Step 2: Query diagnostic records for consented plants/farms ───────
    # Farm-linked records (farm_id IS NOT NULL) MUST pass Farm.location_consent
    # AND User.consent_aggregated_surveillance (never bypassed by Plant.location_consent).
    cutoff_start: Optional[datetime] = None
    if days is not None:
        cutoff_start = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=days)

    scope_clauses = []
    if consented_plant_ids:
        scope_clauses.append(
            DiagnosticRecord.farm_id.is_(None) & DiagnosticRecord.plant_id.in_(consented_plant_ids)
        )
    if consented_farm_ids:
        scope_clauses.append(DiagnosticRecord.farm_id.in_(consented_farm_ids))

    diag_query = (
        db.query(DiagnosticRecord)
        .filter(
            or_(*scope_clauses),
            # Always exclude REJECTED records from public spatial surveillance
            DiagnosticRecord.verification_status != VERIFICATION_STATUS_REJECTED,
        )
    )

    if cutoff_start is not None:
        diag_query = diag_query.filter(DiagnosticRecord.created_at >= cutoff_start)

    if disease_class_filter:
        # Match on predicted_class; for EXPERT_REVISED records also check verified_class
        diag_query = diag_query.filter(
            (DiagnosticRecord.predicted_class == disease_class_filter)
            | (DiagnosticRecord.verified_class == disease_class_filter)
        )

    if severity_tier_filter:
        diag_query = diag_query.filter(DiagnosticRecord.severity_tier == severity_tier_filter)

    if verification_status_filter:
        diag_query = diag_query.filter(
            DiagnosticRecord.verification_status == verification_status_filter
        )

    all_records = diag_query.all()
    result.total_consented_reports = len(all_records)

    if not all_records:
        logger.info("[GeoRepository] No consented diagnostic records match filters.")
        return result

    # ── Step 3: Aggregate records into base grid cells ────────────────────
    # Structures keyed by (cell_lat, cell_lon) tuple
    # Using plain dicts/sets — no GIS library required
    cell_plant_ids: Dict[Tuple[float, float], set] = defaultdict(set)
    cell_records: Dict[Tuple[float, float], List[DiagnosticRecord]] = defaultdict(list)

    for record in all_records:
        fid = getattr(record, "farm_id", None)
        pid = record.plant_id
        if fid is not None:
            if fid not in farm_to_coords:
                continue
            lat, lon = farm_to_coords[fid]
            entity_key = pid or f"farm:{fid}"
        elif pid is not None and pid in plant_to_coords:
            lat, lon = plant_to_coords[pid]
            entity_key = pid
        else:
            # Record lost its plant/farm linkage — skip
            continue
        cell_key = _base_cell_key(lat, lon)
        cell_plant_ids[cell_key].add(entity_key)
        cell_records[cell_key].add(record) if isinstance(cell_records[cell_key], set) else cell_records[cell_key].append(record)

    # Also track macro cells
    macro_plant_ids: Dict[Tuple[float, float], set] = defaultdict(set)
    macro_total_reports: Dict[Tuple[float, float], int] = defaultdict(int)

    clusters: List[SpatialCluster] = []
    suppressed_cell_count = 0

    for cell_key, plant_ids in cell_plant_ids.items():
        cell_lat, cell_lon = cell_key
        records_in_cell = cell_records[cell_key]
        distinct_count = len(plant_ids)

        # Accumulate macro aggregates regardless of k-anonymity
        mk = _macro_cell_key(cell_lat, cell_lon)
        macro_plant_ids[mk].update(plant_ids)
        macro_total_reports[mk] += len(records_in_cell)

        # ── k-Anonymity gate ──────────────────────────────────────────────
        if distinct_count < k_min:
            suppressed_cell_count += 1
            # Counts ARE pooled into macro (above) but cell is not in public output
            continue

        # ── Build PII-free cluster summary ───────────────────────────────
        disease_map: Dict[str, DiseaseCount] = {}
        severity_counts: Dict[str, int] = {"Low": 0, "Medium": 0, "High": 0}
        confidence_sum = 0.0
        confidence_n = 0
        first_obs: Optional[datetime] = None
        last_obs: Optional[datetime] = None
        total_verified = 0
        total_unverified = 0

        for rec in records_in_cell:
            # Effective disease class (use verified_class for EXPERT_REVISED)
            effective_class = (
                rec.verified_class
                if rec.verification_status == "EXPERT_REVISED" and rec.verified_class
                else rec.predicted_class
            )

            if effective_class not in disease_map:
                disease_map[effective_class] = DiseaseCount(disease_class=effective_class)
            dc = disease_map[effective_class]
            dc.total_reports += 1

            if rec.verification_status in ("EXPERT_VERIFIED", "EXPERT_REVISED"):
                dc.verified_reports += 1
                total_verified += 1
            else:
                dc.unverified_reports += 1
                total_unverified += 1

            # Severity
            if rec.severity_tier in severity_counts:
                severity_counts[rec.severity_tier] += 1

            # Confidence
            if rec.confidence is not None:
                confidence_sum += rec.confidence
                confidence_n += 1

            # Time range
            if rec.created_at is not None:
                if first_obs is None or rec.created_at < first_obs:
                    first_obs = rec.created_at
                if last_obs is None or rec.created_at > last_obs:
                    last_obs = rec.created_at

        avg_conf = round(confidence_sum / confidence_n, 4) if confidence_n > 0 else None

        cluster = SpatialCluster(
            cluster_lat=cell_lat,
            cluster_lon=cell_lon,
            cell_size_deg=BASE_GRID_DEG,
            distinct_plants_count=distinct_count,
            total_reports_count=len(records_in_cell),
            verified_reports_count=total_verified,
            unverified_reports_count=total_unverified,
            disease_breakdown=sorted(
                disease_map.values(), key=lambda d: d.total_reports, reverse=True
            ),
            severity_breakdown=severity_counts,
            avg_confidence=avg_conf,
            first_observed_utc=first_obs,
            last_observed_utc=last_obs,
        )
        clusters.append(cluster)

    # Sort clusters by total_reports descending (HSI will re-sort in Stage 8.3)
    clusters.sort(key=lambda c: c.total_reports_count, reverse=True)

    # ── Build macro region summaries ──────────────────────────────────────
    macro_suppressed_per_macro: Dict[Tuple[float, float], int] = defaultdict(int)
    for cell_key, plant_ids in cell_plant_ids.items():
        if len(plant_ids) < k_min:
            mk = _macro_cell_key(*cell_key)
            macro_suppressed_per_macro[mk] += 1

    macro_regions: List[MacroRegionSummary] = []
    for mk, m_plant_ids in macro_plant_ids.items():
        macro_regions.append(MacroRegionSummary(
            macro_lat=mk[0],
            macro_lon=mk[1],
            total_reports=macro_total_reports[mk],
            distinct_plants=len(m_plant_ids),
            suppressed_base_cells=macro_suppressed_per_macro.get(mk, 0),
        ))
    macro_regions.sort(key=lambda m: m.total_reports, reverse=True)

    result.clusters = clusters
    result.macro_regions = macro_regions
    result.total_active_clusters = len(clusters)
    result.total_suppressed_cells = suppressed_cell_count

    logger.info(
        "[GeoRepository] Aggregation complete: %d clusters (k>=%d), %d suppressed, "
        "%d macro regions, %d total consented reports.",
        len(clusters), k_min, suppressed_cell_count,
        len(macro_regions), result.total_consented_reports,
    )
    return result


def get_disease_top_n(
    db: Session,
    days: Optional[int] = None,
    top_n: int = 5,
) -> List[Dict]:
    """
    Returns top-N diseases by total consented report count.

    Privacy: only consented plants contribute; no plant_id exposed.

    Returns list of dicts:
        [{"disease_class": str, "total_reports": int, "verified_reports": int, "rank": int}]
    """
    consented_plant_ids = {
        p.plant_id for p in _consented_plant_subquery(db).all()
    }
    if not consented_plant_ids:
        return []

    cutoff_start: Optional[datetime] = None
    if days is not None:
        cutoff_start = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=days)

    base_q = db.query(DiagnosticRecord).filter(
        DiagnosticRecord.plant_id.in_(consented_plant_ids),
        DiagnosticRecord.verification_status != VERIFICATION_STATUS_REJECTED,
    )
    if cutoff_start:
        base_q = base_q.filter(DiagnosticRecord.created_at >= cutoff_start)

    # Aggregate in Python (avoids complex SQL CASE across ORM objects)
    class_counts: Dict[str, Dict] = {}
    for rec in base_q.all():
        effective = (
            rec.verified_class
            if rec.verification_status == "EXPERT_REVISED" and rec.verified_class
            else rec.predicted_class
        )
        if effective not in class_counts:
            class_counts[effective] = {"total_reports": 0, "verified_reports": 0}
        class_counts[effective]["total_reports"] += 1
        if rec.verification_status in ("EXPERT_VERIFIED", "EXPERT_REVISED"):
            class_counts[effective]["verified_reports"] += 1

    ranked = sorted(class_counts.items(), key=lambda x: x[1]["total_reports"], reverse=True)
    return [
        {
            "disease_class": cls,
            "total_reports": counts["total_reports"],
            "verified_reports": counts["verified_reports"],
            "rank": i + 1,
        }
        for i, (cls, counts) in enumerate(ranked[:top_n])
    ]


def get_verification_rate(db: Session, days: Optional[int] = None) -> float:
    """
    Returns the fraction of consented diagnostic reports that have been
    expert-verified or expert-revised [0.0, 1.0].

    Returns 0.0 when no consented records exist.
    """
    consented_plant_ids = {
        p.plant_id for p in _consented_plant_subquery(db).all()
    }
    if not consented_plant_ids:
        return 0.0

    cutoff_start: Optional[datetime] = None
    if days is not None:
        cutoff_start = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=days)

    base_q = db.query(DiagnosticRecord).filter(
        DiagnosticRecord.plant_id.in_(consented_plant_ids),
        DiagnosticRecord.verification_status != VERIFICATION_STATUS_REJECTED,
    )
    if cutoff_start:
        base_q = base_q.filter(DiagnosticRecord.created_at >= cutoff_start)

    all_recs = base_q.all()
    if not all_recs:
        return 0.0

    verified = sum(
        1 for r in all_recs
        if r.verification_status in ("EXPERT_VERIFIED", "EXPERT_REVISED")
    )
    return round(verified / len(all_recs), 4)


def get_weekly_incidence_series(
    db: Session,
    weeks: int = 8,
    disease_class_filter: Optional[str] = None,
) -> List[Dict]:
    """
    Returns a week-by-week incidence series for the last *weeks* ISO calendar
    weeks, ordered most-recent first.

    Each entry is a dict::
        {
            "iso_week": "2026-W45",
            "week_start_date": "2026-11-02",   # Monday of that week
            "total_reports": int,
            "verified_reports": int,
            "distinct_plants": int,
        }

    Privacy: only consented plants contribute; no plant_id exposed.
    """
    consented_plant_ids = {
        p.plant_id for p in _consented_plant_subquery(db).all()
    }
    if not consented_plant_ids:
        return []

    now = datetime.now(timezone.utc).replace(tzinfo=None)
    # Compute Monday of the current ISO week
    today_weekday = now.weekday()  # 0=Monday
    this_monday = (now - timedelta(days=today_weekday)).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    cutoff_start = this_monday - timedelta(weeks=weeks - 1)

    base_q = db.query(DiagnosticRecord).filter(
        DiagnosticRecord.plant_id.in_(consented_plant_ids),
        DiagnosticRecord.verification_status != VERIFICATION_STATUS_REJECTED,
        DiagnosticRecord.created_at >= cutoff_start,
    )
    if disease_class_filter:
        base_q = base_q.filter(
            (DiagnosticRecord.predicted_class == disease_class_filter)
            | (DiagnosticRecord.verified_class == disease_class_filter)
        )

    # Bucket records by ISO week
    week_data: Dict[str, Dict] = {}
    for rec in base_q.all():
        if rec.created_at is None:
            continue
        iso_cal = rec.created_at.isocalendar()
        iso_key = f"{iso_cal.year}-W{iso_cal.week:02d}"
        if iso_key not in week_data:
            # Compute Monday of that week
            week_monday = rec.created_at - timedelta(days=rec.created_at.weekday())
            week_data[iso_key] = {
                "iso_week": iso_key,
                "week_start_date": week_monday.strftime("%Y-%m-%d"),
                "total_reports": 0,
                "verified_reports": 0,
                "distinct_plant_ids": set(),
            }
        week_data[iso_key]["total_reports"] += 1
        if rec.verification_status in ("EXPERT_VERIFIED", "EXPERT_REVISED"):
            week_data[iso_key]["verified_reports"] += 1
        if rec.plant_id:
            week_data[iso_key]["distinct_plant_ids"].add(rec.plant_id)

    # Build output — replace set with count, sort newest first
    series = []
    for entry in sorted(week_data.values(), key=lambda e: e["iso_week"], reverse=True):
        series.append({
            "iso_week": entry["iso_week"],
            "week_start_date": entry["week_start_date"],
            "total_reports": entry["total_reports"],
            "verified_reports": entry["verified_reports"],
            "distinct_plants": len(entry["distinct_plant_ids"]),
        })
    return series


def get_temporal_window_counts(
    db: Session,
    window_days: int = 14,
    disease_class_filter: Optional[str] = None,
) -> Dict:
    """
    Returns report counts for the current observation window and baseline prior
    window, used by Stage 8.3 trend velocity calculation.

    Windows:
        Current:  [T_now - window_days,     T_now]
        Baseline: [T_now - 2*window_days,   T_now - window_days]

    Returns dict::
        {
            "current_window_cases": int,
            "baseline_window_cases": int,
            "current_window_distinct_plants": int,
            "baseline_window_distinct_plants": int,
            "current_window_start_utc": datetime,
            "current_window_end_utc": datetime,
            "baseline_window_start_utc": datetime,
            "baseline_window_end_utc": datetime,
        }

    Privacy: only consented plants contribute.
    """
    consented_plant_ids = {
        p.plant_id for p in _consented_plant_subquery(db).all()
    }
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    t_current_start = now - timedelta(days=window_days)
    t_baseline_start = now - timedelta(days=2 * window_days)
    t_baseline_end = t_current_start

    def _count(start: datetime, end: datetime) -> Tuple[int, int]:
        """Returns (report_count, distinct_plant_count) for window."""
        if not consented_plant_ids:
            return 0, 0
        base_q = db.query(DiagnosticRecord).filter(
            DiagnosticRecord.plant_id.in_(consented_plant_ids),
            DiagnosticRecord.verification_status != VERIFICATION_STATUS_REJECTED,
            DiagnosticRecord.created_at >= start,
            DiagnosticRecord.created_at < end,
        )
        if disease_class_filter:
            base_q = base_q.filter(
                (DiagnosticRecord.predicted_class == disease_class_filter)
                | (DiagnosticRecord.verified_class == disease_class_filter)
            )
        recs = base_q.all()
        plant_set = {r.plant_id for r in recs if r.plant_id}
        return len(recs), len(plant_set)

    curr_cases, curr_plants = _count(t_current_start, now)
    base_cases, base_plants = _count(t_baseline_start, t_baseline_end)

    return {
        "current_window_cases": curr_cases,
        "baseline_window_cases": base_cases,
        "current_window_distinct_plants": curr_plants,
        "baseline_window_distinct_plants": base_plants,
        "current_window_start_utc": t_current_start,
        "current_window_end_utc": now,
        "baseline_window_start_utc": t_baseline_start,
        "baseline_window_end_utc": t_baseline_end,
    }

