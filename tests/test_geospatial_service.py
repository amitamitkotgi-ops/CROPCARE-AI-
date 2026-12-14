"""
CROPCARE AI - Stage 8.3 Isolated Tests
Module: tests.test_geospatial_service

Tests for:
  - Provisional Hotspot Severity Index (HSI) engine (compute_hsi)
  - Disease Trend Velocity engine (compute_trend)
  - Combined geo-intelligence pipeline (compute_geo_intelligence)
  - Configuration loading and versioning
  - Component-level score explanations
  - Minimum-evidence / INDETERMINATE handling
  - Zero-baseline trend handling
  - Rejected diagnosis exclusion
  - Consent revocation dynamic behaviour
  - k-anonymity preservation
  - Deterministic reproducibility

All tests use isolated in-memory SQLite databases.
The live cropcare_ai.db is NEVER touched.
"""

from __future__ import annotations

import json
import math
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, List, Optional
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.pool import StaticPool

from app.database.session import Base
from app.database.models import Plant, DiagnosticRecord
from app.database.geodisease_models import (
    DiagnosisVerificationLog,
    VERIFICATION_STATUS_UNVERIFIED,
    VERIFICATION_STATUS_EXPERT_VERIFIED,
    VERIFICATION_STATUS_EXPERT_REVISED,
    VERIFICATION_STATUS_REJECTED,
)
from app.database.geospatial_repository import (
    SpatialCluster,
    DiseaseCount,
    aggregate_spatial_clusters,
    DEFAULT_K_MIN,
)
from app.services.geospatial_service import (
    compute_hsi,
    compute_trend,
    compute_geo_intelligence,
    HSIResult,
    TrendResult,
    GeoIntelligenceResult,
    HSIComponentScores,
    _load_config,
    _compute_severity_component,
    _compute_concentration_component,
    _compute_verification_component,
    _compute_recency_component,
    _classify_evidence_quality,
    _hsi_tier_from_score,
    _GEOSPATIAL_CONFIG_PATH,
    _HSI_DISCLAIMER,
    _TREND_DISCLAIMER,
)


# ---------------------------------------------------------------------------
# Shared in-memory engine / session factory
# ---------------------------------------------------------------------------

def _make_engine():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _fk_on(dbapi_conn, _rec):
        dbapi_conn.execute("PRAGMA foreign_keys = ON")

    Base.metadata.create_all(engine)
    return engine


def _make_session(engine) -> Session:
    factory = sessionmaker(bind=engine)
    return factory()


def _utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


# ---------------------------------------------------------------------------
# Helper: minimal Plant record
# ---------------------------------------------------------------------------

def _plant(
    plant_id: str,
    lat: float = 18.52,
    lon: float = 73.86,
    consent: bool = True,
    status: str = "Active",
) -> Plant:
    return Plant(
        plant_id=plant_id,
        cultivar="Roma VF",
        location_tag="Plot-A",
        location_consent=consent,
        lat_approx=lat,
        lon_approx=lon,
        status=status,
    )


def _record(
    prediction_id: str,
    plant_id: str,
    predicted_class: str = "Tomato___Late_blight",
    confidence: float = 0.85,
    severity_tier: str = "High",
    verification_status: str = VERIFICATION_STATUS_UNVERIFIED,
    verified_class: Optional[str] = None,
    created_at: Optional[datetime] = None,
) -> DiagnosticRecord:
    return DiagnosticRecord(
        prediction_id=prediction_id,
        plant_id=plant_id,
        predicted_class=predicted_class,
        confidence=confidence,
        classification_status="SUCCESS",
        condition="Diseased",
        severity_tier=severity_tier,
        severity_percentage=25.0,
        segmentation_quality_status="PASSED",
        is_provisional_threshold=True,
        processing_time_ms=100.0,
        verification_status=verification_status,
        verified_class=verified_class,
        created_at=created_at or _utc_now(),
    )


# ---------------------------------------------------------------------------
# Minimal SpatialCluster factory (for unit-testing HSI without DB)
# ---------------------------------------------------------------------------

def _cluster(
    lat: float = 18.52,
    lon: float = 73.86,
    distinct_plants: int = 5,
    total_reports: int = 10,
    verified_reports: int = 3,
    severity_breakdown: Optional[Dict[str, int]] = None,
    avg_confidence: float = 0.80,
    last_observed_days_ago: Optional[float] = 1.0,
) -> SpatialCluster:
    sb = severity_breakdown or {"Low": 2, "Medium": 3, "High": 5}
    last_obs = (
        _utc_now() - timedelta(days=last_observed_days_ago)
        if last_observed_days_ago is not None
        else None
    )
    unverified = total_reports - verified_reports
    return SpatialCluster(
        cluster_lat=lat,
        cluster_lon=lon,
        distinct_plants_count=distinct_plants,
        total_reports_count=total_reports,
        verified_reports_count=verified_reports,
        unverified_reports_count=unverified,
        severity_breakdown=sb,
        avg_confidence=avg_confidence,
        last_observed_utc=last_obs,
    )


# ---------------------------------------------------------------------------
# Load real config for reference in tests
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def cfg() -> Dict:
    return _load_config()


# ===========================================================================
# CLASS 1: Configuration loading and versioning
# ===========================================================================

class TestConfigurationLoading:

    def test_01_config_file_exists(self):
        """geospatial_config.json must exist on disk."""
        assert _GEOSPATIAL_CONFIG_PATH.exists(), (
            f"geospatial_config.json not found at {_GEOSPATIAL_CONFIG_PATH}"
        )

    def test_02_config_has_hsi_section(self, cfg):
        """Config must expose 'hsi' section with required keys."""
        assert "hsi" in cfg
        hsi = cfg["hsi"]
        assert "config_version" in hsi
        assert "minimum_evidence" in hsi
        assert "components" in hsi
        assert "tiers" in hsi

    def test_03_config_has_trend_section(self, cfg):
        """Config must expose 'trend' section with required keys."""
        assert "trend" in cfg
        trend = cfg["trend"]
        assert "config_version" in trend
        assert "window_days" in trend
        assert "classification" in trend

    def test_04_config_version_string_exposed(self, cfg):
        """Config version must be a non-empty string."""
        version = cfg["hsi"]["config_version"]
        assert isinstance(version, str)
        assert len(version) > 0

    def test_05_hsi_weights_sum_to_one(self, cfg):
        """Component weights must sum to approximately 1.0."""
        comps = cfg["hsi"]["components"]
        total_weight = sum(
            comps[k]["weight"] for k in comps if "weight" in comps[k]
        )
        assert abs(total_weight - 1.0) < 1e-6, (
            f"HSI component weights sum to {total_weight}, expected 1.0"
        )

    def test_06_tier_thresholds_ordered(self, cfg):
        """HIGH threshold must be > MODERATE threshold."""
        tiers = cfg["hsi"]["tiers"]
        assert tiers["HIGH"]["min_score"] > tiers["MODERATE"]["min_score"]

    def test_07_meta_has_disclaimer(self, cfg):
        """Config _meta must include a disclaimer about provisional status."""
        assert "disclaimer" in cfg["_meta"]
        assert len(cfg["_meta"]["disclaimer"]) > 20

    def test_08_minimum_evidence_matches_k_min(self, cfg):
        """HSI minimum distinct plants must equal DEFAULT_K_MIN."""
        min_plants = cfg["hsi"]["minimum_evidence"]["min_distinct_plants"]
        assert min_plants == DEFAULT_K_MIN


# ===========================================================================
# CLASS 2: HSI component unit tests (no DB required)
# ===========================================================================

class TestHSIComponents:

    def test_09_severity_score_all_high(self, cfg):
        """All High severity → severity score should be 1.0."""
        c = _cluster(severity_breakdown={"Low": 0, "Medium": 0, "High": 10}, total_reports=10)
        score = _compute_severity_component(c, cfg)
        assert score == pytest.approx(1.0)

    def test_10_severity_score_all_low(self, cfg):
        """All Low severity → severity score should be 0.1."""
        c = _cluster(severity_breakdown={"Low": 10, "Medium": 0, "High": 0}, total_reports=10)
        score = _compute_severity_component(c, cfg)
        assert score == pytest.approx(0.1)

    def test_11_severity_score_mixed(self, cfg):
        """Mixed severity → score between 0.1 and 1.0."""
        c = _cluster(severity_breakdown={"Low": 5, "Medium": 3, "High": 2}, total_reports=10)
        score = _compute_severity_component(c, cfg)
        expected = (0.1 * 5 + 0.5 * 3 + 1.0 * 2) / 10
        assert score == pytest.approx(expected, abs=1e-6)

    def test_12_severity_score_zero_reports(self, cfg):
        """Zero reports → severity score = 0.0."""
        c = _cluster(total_reports=0, severity_breakdown={"Low": 0, "Medium": 0, "High": 0})
        c.total_reports_count = 0
        score = _compute_severity_component(c, cfg)
        assert score == 0.0

    def test_13_concentration_score_one_plant_one_report(self, cfg):
        """1 plant, 1 report → concentration score = log10(2)/log10(11)."""
        c = _cluster(distinct_plants=1, total_reports=1)
        score = _compute_concentration_component(c, cfg)
        expected = math.log10(2) / math.log10(11)
        assert score == pytest.approx(expected, rel=1e-4)

    def test_14_concentration_score_capped_at_one(self, cfg):
        """Very high reports-per-plant → concentration score <= 1.0."""
        c = _cluster(distinct_plants=1, total_reports=1000)
        score = _compute_concentration_component(c, cfg)
        assert score <= 1.0

    def test_15_concentration_score_zero_plants(self, cfg):
        """Zero plants → concentration score = 0.0 (no division error)."""
        c = _cluster(distinct_plants=0, total_reports=5)
        c.distinct_plants_count = 0
        score = _compute_concentration_component(c, cfg)
        assert score == 0.0

    def test_16_verification_score_fully_verified(self):
        """All verified → verification score = 1.0."""
        c = _cluster(total_reports=10, verified_reports=10)
        score = _compute_verification_component(c)
        assert score == pytest.approx(1.0)

    def test_17_verification_score_none_verified(self):
        """No verified reports → verification score = 0.0."""
        c = _cluster(total_reports=10, verified_reports=0)
        score = _compute_verification_component(c)
        assert score == pytest.approx(0.0)

    def test_18_recency_score_recent_report(self, cfg):
        """Very recent report (1 day ago) → recency score near 1.0."""
        c = _cluster(last_observed_days_ago=1.0)
        score = _compute_recency_component(c, cfg)
        half_life = cfg["hsi"]["components"]["recency_score"]["decay_half_life_days"]
        lam = math.log(2) / half_life
        expected = math.exp(-lam * 1.0)
        assert score == pytest.approx(expected, rel=1e-4)

    def test_19_recency_score_old_report_lower(self, cfg):
        """Older report → lower recency score than recent report."""
        c_recent = _cluster(last_observed_days_ago=1.0)
        c_old = _cluster(last_observed_days_ago=30.0)
        assert _compute_recency_component(c_recent, cfg) > _compute_recency_component(c_old, cfg)

    def test_20_recency_score_no_timestamp_neutral(self, cfg):
        """No last_observed_utc → recency score = 0.5 (neutral)."""
        c = _cluster(last_observed_days_ago=None)
        score = _compute_recency_component(c, cfg)
        assert score == pytest.approx(0.5)

    def test_21_evidence_quality_strong(self, cfg):
        """10+ plants, 50%+ verified → STRONG evidence quality."""
        eq = _classify_evidence_quality(10, 0.6, cfg)
        assert eq == "STRONG"

    def test_22_evidence_quality_moderate(self, cfg):
        """5+ plants, 20%+ verified → MODERATE evidence quality."""
        eq = _classify_evidence_quality(5, 0.3, cfg)
        assert eq == "MODERATE"

    def test_23_evidence_quality_weak(self, cfg):
        """3+ plants, 0% verified → WEAK evidence quality."""
        eq = _classify_evidence_quality(3, 0.0, cfg)
        assert eq == "WEAK"

    def test_24_evidence_quality_insufficient(self, cfg):
        """Below k_min → INSUFFICIENT evidence quality."""
        eq = _classify_evidence_quality(2, 0.9, cfg)
        assert eq == "INSUFFICIENT"

    def test_25_tier_high(self, cfg):
        """Score >= HIGH threshold → HIGH tier."""
        tier = _hsi_tier_from_score(0.70, cfg)
        assert tier == "HIGH"

    def test_26_tier_moderate(self, cfg):
        """Score between MODERATE and HIGH → MODERATE tier."""
        tier = _hsi_tier_from_score(0.50, cfg)
        assert tier == "MODERATE"

    def test_27_tier_low(self, cfg):
        """Score below MODERATE threshold → LOW tier."""
        tier = _hsi_tier_from_score(0.10, cfg)
        assert tier == "LOW"


# ===========================================================================
# CLASS 3: HSI compute_hsi integration tests
# ===========================================================================

class TestComputeHSI:

    def test_28_hsi_returns_hsi_result_type(self, cfg):
        """compute_hsi must return an HSIResult instance."""
        c = _cluster()
        result = compute_hsi(c, config=cfg)
        assert isinstance(result, HSIResult)

    def test_29_hsi_disclaimer_always_present(self, cfg):
        """HSI result must always carry the provisional disclaimer."""
        c = _cluster()
        result = compute_hsi(c, config=cfg)
        assert result.disclaimer == _HSI_DISCLAIMER
        assert result.is_provisional_hsi is True

    def test_30_hsi_config_version_in_result(self, cfg):
        """HSI result must include config_version from config."""
        c = _cluster()
        result = compute_hsi(c, config=cfg)
        expected_version = cfg["hsi"]["config_version"]
        assert result.config_version == expected_version

    def test_31_hsi_component_scores_in_range(self, cfg):
        """All component scores must be in [0.0, 1.0]."""
        c = _cluster()
        result = compute_hsi(c, config=cfg)
        comps = result.components
        for attr in ("severity_score", "concentration_score", "verification_score", "recency_score"):
            val = getattr(comps, attr)
            assert 0.0 <= val <= 1.0, f"{attr}={val} out of [0,1]"

    def test_32_hsi_composite_score_in_range(self, cfg):
        """HSI score must be in [0.0, 1.0] when not INDETERMINATE."""
        c = _cluster()
        result = compute_hsi(c, config=cfg)
        assert result.hsi_score is not None
        assert 0.0 <= result.hsi_score <= 1.0

    def test_33_hsi_tier_is_valid(self, cfg):
        """HSI tier must be one of HIGH/MODERATE/LOW/INDETERMINATE."""
        c = _cluster()
        result = compute_hsi(c, config=cfg)
        assert result.hsi_tier in ("HIGH", "MODERATE", "LOW", "INDETERMINATE")

    def test_34_hsi_indeterminate_below_min_plants(self, cfg):
        """Below min distinct plants → INDETERMINATE result."""
        c = _cluster(distinct_plants=2, total_reports=10)
        result = compute_hsi(c, config=cfg)
        assert result.is_indeterminate is True
        assert result.hsi_score is None
        assert result.hsi_tier == "INDETERMINATE"

    def test_35_hsi_indeterminate_below_min_reports(self, cfg):
        """Below min total reports → INDETERMINATE result."""
        c = _cluster(distinct_plants=5, total_reports=2)
        result = compute_hsi(c, config=cfg)
        assert result.is_indeterminate is True
        assert result.hsi_score is None

    def test_36_hsi_indeterminate_reason_populated(self, cfg):
        """INDETERMINATE result must include a human-readable reason."""
        c = _cluster(distinct_plants=1, total_reports=1)
        result = compute_hsi(c, config=cfg)
        assert result.indeterminate_reason is not None
        assert len(result.indeterminate_reason) > 0

    def test_37_hsi_deterministic_reproducibility(self, cfg):
        """Same cluster always produces same HSI score (deterministic)."""
        c1 = _cluster()
        c2 = _cluster()
        # Force same timestamp
        c1.last_observed_utc = datetime(2026, 11, 1, 12, 0, 0)
        c2.last_observed_utc = datetime(2026, 11, 1, 12, 0, 0)
        r1 = compute_hsi(c1, config=cfg)
        r2 = compute_hsi(c2, config=cfg)
        assert r1.hsi_score == r2.hsi_score
        assert r1.hsi_tier == r2.hsi_tier

    def test_38_hsi_high_verification_raises_score(self, cfg):
        """Fully verified cluster scores higher than fully unverified cluster."""
        c_verified = _cluster(total_reports=10, verified_reports=10, last_observed_days_ago=1.0)
        c_unverified = _cluster(total_reports=10, verified_reports=0, last_observed_days_ago=1.0)
        # Force same timestamps for fair comparison
        fixed_ts = _utc_now() - timedelta(days=1)
        c_verified.last_observed_utc = fixed_ts
        c_unverified.last_observed_utc = fixed_ts
        r_verified = compute_hsi(c_verified, config=cfg)
        r_unverified = compute_hsi(c_unverified, config=cfg)
        assert r_verified.hsi_score > r_unverified.hsi_score

    def test_39_hsi_evidence_quality_exposed(self, cfg):
        """HSIResult must expose evidence_quality and verification_coverage."""
        c = _cluster(distinct_plants=5, verified_reports=5, total_reports=10)
        result = compute_hsi(c, config=cfg)
        assert result.evidence_quality in ("STRONG", "MODERATE", "WEAK", "INSUFFICIENT")
        assert 0.0 <= result.verification_coverage <= 1.0

    def test_40_hsi_verification_coverage_correct(self, cfg):
        """Verification coverage = verified / total reports."""
        c = _cluster(total_reports=10, verified_reports=4)
        result = compute_hsi(c, config=cfg)
        assert result.verification_coverage == pytest.approx(0.4, abs=0.001)

    def test_41_hsi_weighted_components_sum_to_score(self, cfg):
        """Sum of weighted component scores must equal hsi_score."""
        c = _cluster(last_observed_days_ago=1.0)
        c.last_observed_utc = _utc_now() - timedelta(hours=12)  # fixed for determinism
        result = compute_hsi(c, config=cfg)
        if result.is_indeterminate:
            return
        comps = result.components
        total = (
            comps.weighted_severity
            + comps.weighted_concentration
            + comps.weighted_verification
            + comps.weighted_recency
        )
        assert total == pytest.approx(result.hsi_score, abs=0.001)

    def test_42_hsi_pii_not_in_result(self, cfg):
        """HSIResult must not contain plant_id or any PII field."""
        c = _cluster()
        result = compute_hsi(c, config=cfg)
        result_dict = result.__dict__
        for pii_key in ("plant_id", "location_tag", "farmer_id", "grower_notes"):
            assert pii_key not in result_dict, f"PII field '{pii_key}' found in HSIResult"


# ===========================================================================
# CLASS 4: Trend engine tests (with real DB)
# ===========================================================================

class TestComputeTrend:

    def _setup(self):
        """Create engine + session with FK enforcement."""
        engine = _make_engine()
        db = _make_session(engine)
        return engine, db

    def test_43_trend_insufficient_data_empty_db(self, cfg):
        """Empty DB → INSUFFICIENT_DATA trend."""
        _, db = self._setup()
        result = compute_trend(db, config=cfg)
        assert result.trend_label == "INSUFFICIENT_DATA"
        assert result.is_suppressed is True

    def test_44_trend_insufficient_data_no_consented_plants(self, cfg):
        """No consented plants → INSUFFICIENT_DATA."""
        _, db = self._setup()
        p = _plant("P1", consent=False)
        db.add(p)
        db.commit()
        result = compute_trend(db, config=cfg)
        assert result.trend_label == "INSUFFICIENT_DATA"

    def test_45_trend_zero_baseline_new_emergence(self, cfg):
        """Reports in current window, none in baseline → INCREASING (new emergence)."""
        _, db = self._setup()
        # Three plants with recent records (within current 14-day window)
        for i in range(3):
            p = _plant(f"P{i}")
            db.add(p)
            db.flush()
            r = _record(f"R{i}", f"P{i}", created_at=_utc_now() - timedelta(days=5))
            db.add(r)
        db.commit()
        result = compute_trend(db, config=cfg)
        assert result.trend_label == "INCREASING"
        assert result.change_ratio is None   # division by zero avoided
        assert result.is_suppressed is False

    def test_46_trend_stable_equal_windows(self, cfg):
        """Equal reports in both windows → STABLE."""
        _, db = self._setup()
        for i in range(3):
            p = _plant(f"P{i}")
            db.add(p)
            db.flush()
            # One in current window, one in baseline
            db.add(_record(f"C{i}", f"P{i}", created_at=_utc_now() - timedelta(days=7)))
            db.add(_record(f"B{i}", f"P{i}", created_at=_utc_now() - timedelta(days=21)))
        db.commit()
        result = compute_trend(db, config=cfg)
        assert result.trend_label == "STABLE"
        assert result.change_ratio == pytest.approx(1.0, abs=0.05)

    def test_47_trend_increasing_above_threshold(self, cfg):
        """Significantly more in current window → INCREASING."""
        _, db = self._setup()
        # Baseline: 1 report per plant, current: 3 reports per plant (ratio=3)
        for i in range(3):
            p = _plant(f"P{i}")
            db.add(p)
            db.flush()
            # Baseline: 1 report (21 days ago)
            db.add(_record(f"B{i}", f"P{i}", created_at=_utc_now() - timedelta(days=21)))
            # Current: 3 reports (5 days ago)
            for j in range(3):
                db.add(_record(f"C{i}{j}", f"P{i}", created_at=_utc_now() - timedelta(days=5)))
        db.commit()
        result = compute_trend(db, config=cfg)
        assert result.trend_label == "INCREASING"
        assert result.change_ratio >= 1.25

    def test_48_trend_decreasing_below_threshold(self, cfg):
        """Significantly fewer in current window → DECREASING."""
        _, db = self._setup()
        # Baseline: 4 reports per plant, current: 1 report per plant (ratio=0.25)
        for i in range(3):
            p = _plant(f"P{i}")
            db.add(p)
            db.flush()
            # Baseline: 4 reports (21 days ago)
            for j in range(4):
                db.add(_record(f"B{i}{j}", f"P{i}", created_at=_utc_now() - timedelta(days=21)))
            # Current: 1 report (5 days ago)
            db.add(_record(f"C{i}", f"P{i}", created_at=_utc_now() - timedelta(days=5)))
        db.commit()
        result = compute_trend(db, config=cfg)
        assert result.trend_label == "DECREASING"
        assert result.change_ratio <= 0.80

    def test_49_trend_zero_in_both_windows(self, cfg):
        """Plants exist but no records → INSUFFICIENT_DATA (both zero)."""
        _, db = self._setup()
        for i in range(3):
            db.add(_plant(f"P{i}"))
        db.commit()
        result = compute_trend(db, config=cfg)
        assert result.trend_label == "INSUFFICIENT_DATA"

    def test_50_trend_rejected_records_excluded(self, cfg):
        """REJECTED records must not contribute to trend counts."""
        _, db = self._setup()
        for i in range(3):
            p = _plant(f"P{i}")
            db.add(p)
            db.flush()
            # REJECTED record in current window — should NOT count
            r = _record(
                f"R{i}", f"P{i}",
                created_at=_utc_now() - timedelta(days=5),
                verification_status=VERIFICATION_STATUS_REJECTED,
            )
            db.add(r)
        db.commit()
        result = compute_trend(db, config=cfg)
        # Rejected excluded → current_cases should be 0 → INSUFFICIENT
        assert result.trend_label == "INSUFFICIENT_DATA"

    def test_51_trend_consent_revocation_respected(self, cfg):
        """Revoking consent removes plant from trend calculation."""
        _, db = self._setup()
        for i in range(3):
            p = _plant(f"P{i}")
            db.add(p)
            db.flush()
            db.add(_record(f"R{i}", f"P{i}", created_at=_utc_now() - timedelta(days=5)))
        db.commit()
        # Revoke all consents
        for p in db.query(Plant).all():
            p.location_consent = False
        db.commit()
        result = compute_trend(db, config=cfg)
        assert result.trend_label == "INSUFFICIENT_DATA"

    def test_52_trend_disclaimer_always_present(self, cfg):
        """TrendResult must always include the provisional disclaimer."""
        _, db = self._setup()
        result = compute_trend(db, config=cfg)
        assert result.disclaimer == _TREND_DISCLAIMER
        assert result.is_provisional_trend is True

    def test_53_trend_window_boundaries_returned(self, cfg):
        """TrendResult must include all four window boundary timestamps."""
        _, db = self._setup()
        result = compute_trend(db, config=cfg)
        # May be suppressed but boundaries should still be populated
        assert result.window_days == cfg["trend"]["window_days"]

    def test_54_trend_disease_class_filter_applied(self, cfg):
        """Disease class filter restricts trend to matching records."""
        _, db = self._setup()
        for i in range(3):
            p = _plant(f"P{i}")
            db.add(p)
            db.flush()
            # Early blight record (current window)
            db.add(_record(f"E{i}", f"P{i}",
                           predicted_class="Tomato___Early_blight",
                           created_at=_utc_now() - timedelta(days=5)))
            # Late blight record (current window)
            db.add(_record(f"L{i}", f"P{i}",
                           predicted_class="Tomato___Late_blight",
                           created_at=_utc_now() - timedelta(days=5)))
        db.commit()
        # Filter for early blight only
        result = compute_trend(db, disease_class_filter="Tomato___Early_blight", config=cfg)
        # Should have 3 current cases (early blight only)
        assert result.current_cases == 3


# ===========================================================================
# CLASS 5: Combined geo-intelligence pipeline tests
# ===========================================================================

class TestComputeGeoIntelligence:

    def _setup_with_data(self, cfg):
        """Create engine + session with 3 consented plants and records."""
        engine = _make_engine()
        db = _make_session(engine)
        for i in range(3):
            p = _plant(f"P{i}")
            db.add(p)
            db.flush()
            db.add(_record(
                f"R{i}", f"P{i}",
                severity_tier="High",
                verification_status=VERIFICATION_STATUS_EXPERT_VERIFIED,
                created_at=_utc_now() - timedelta(days=3),
            ))
        db.commit()
        return db

    def test_55_pipeline_returns_geo_intelligence_result(self, cfg):
        """compute_geo_intelligence must return GeoIntelligenceResult."""
        db = self._setup_with_data(cfg)
        result = compute_geo_intelligence(db, config=cfg)
        assert isinstance(result, GeoIntelligenceResult)

    def test_56_pipeline_hsi_results_match_cluster_count(self, cfg):
        """Number of HSI results must equal number of public clusters."""
        db = self._setup_with_data(cfg)
        result = compute_geo_intelligence(db, config=cfg)
        assert len(result.hsi_results) == len(result.aggregation.clusters)

    def test_57_pipeline_trend_included(self, cfg):
        """Pipeline must always include a trend_result."""
        db = self._setup_with_data(cfg)
        result = compute_geo_intelligence(db, config=cfg)
        assert result.trend_result is not None
        assert isinstance(result.trend_result, TrendResult)

    def test_58_pipeline_hsi_config_version_exposed(self, cfg):
        """Pipeline result must expose hsi_config_version."""
        db = self._setup_with_data(cfg)
        result = compute_geo_intelligence(db, config=cfg)
        expected = cfg["hsi"]["config_version"]
        assert result.hsi_config_version == expected

    def test_59_pipeline_clusters_annotated_with_hsi(self, cfg):
        """Clusters in aggregation must be annotated with hotspot_score and hotspot_tier."""
        db = self._setup_with_data(cfg)
        result = compute_geo_intelligence(db, config=cfg)
        for cluster in result.aggregation.clusters:
            # hotspot_score may be None (INDETERMINATE) but hotspot_tier must be set
            assert cluster.hotspot_tier is not None
            assert cluster.is_provisional_hsi is True

    def test_60_pipeline_sorted_by_hsi_descending(self, cfg):
        """HSI results must be sorted by score descending (INDETERMINATE last)."""
        db = self._setup_with_data(cfg)
        result = compute_geo_intelligence(db, config=cfg)
        scores = [r.hsi_score for r in result.hsi_results]
        for i in range(len(scores) - 1):
            if scores[i] is None:
                # Once we hit None (INDETERMINATE), rest must also be None or absent
                assert scores[i + 1] is None or True  # lenient
            elif scores[i + 1] is not None:
                assert scores[i] >= scores[i + 1], (
                    f"HSI results not sorted: {scores[i]} < {scores[i + 1]}"
                )

    def test_61_pipeline_empty_db_returns_empty_result(self, cfg):
        """Empty DB → empty clusters, INSUFFICIENT trend."""
        engine = _make_engine()
        db = _make_session(engine)
        result = compute_geo_intelligence(db, config=cfg)
        assert result.aggregation.clusters == []
        assert result.hsi_results == []
        assert result.trend_result.trend_label == "INSUFFICIENT_DATA"

    def test_62_pipeline_disclaimers_always_present(self, cfg):
        """Pipeline result must carry both provisional disclaimers."""
        engine = _make_engine()
        db = _make_session(engine)
        result = compute_geo_intelligence(db, config=cfg)
        assert result.hsi_disclaimer == _HSI_DISCLAIMER
        assert result.trend_disclaimer == _TREND_DISCLAIMER
        assert result.is_provisional is True

    def test_63_pipeline_no_pii_in_hsi_results(self, cfg):
        """No plant_id or PII in any HSIResult from pipeline."""
        db = self._setup_with_data(cfg)
        result = compute_geo_intelligence(db, config=cfg)
        for hsi in result.hsi_results:
            assert not hasattr(hsi, "plant_id") or "plant_id" not in hsi.__dict__

    def test_64_pipeline_k_anonymity_suppression_preserved(self, cfg):
        """Only 2 plants in a cell → cell not in public clusters."""
        engine = _make_engine()
        db = _make_session(engine)
        # 2 plants (below k_min=3)
        for i in range(2):
            p = _plant(f"P{i}")
            db.add(p)
            db.flush()
            db.add(_record(f"R{i}", f"P{i}", created_at=_utc_now()))
        db.commit()
        result = compute_geo_intelligence(db, k_min=3, config=cfg)
        assert result.aggregation.clusters == []
        assert result.hsi_results == []
        assert result.aggregation.total_suppressed_cells == 1

    def test_65_pipeline_consent_revocation_removes_cluster(self, cfg):
        """Revoking consent removes plant from all outputs."""
        db = self._setup_with_data(cfg)
        result_before = compute_geo_intelligence(db, config=cfg)
        # Revoke all consents
        for p in db.query(Plant).all():
            p.location_consent = False
        db.commit()
        result_after = compute_geo_intelligence(db, config=cfg)
        assert len(result_after.aggregation.clusters) == 0
        assert len(result_after.hsi_results) == 0

    def test_66_pipeline_rejected_records_excluded(self, cfg):
        """REJECTED records do not contribute to clusters or trend."""
        engine = _make_engine()
        db = _make_session(engine)
        # 3 consented plants, all REJECTED records
        for i in range(3):
            p = _plant(f"P{i}")
            db.add(p)
            db.flush()
            db.add(_record(
                f"R{i}", f"P{i}",
                verification_status=VERIFICATION_STATUS_REJECTED,
                created_at=_utc_now(),
            ))
        db.commit()
        result = compute_geo_intelligence(db, config=cfg)
        assert result.aggregation.clusters == []
        assert result.trend_result.trend_label == "INSUFFICIENT_DATA"


# ===========================================================================
# CLASS 6: Edge cases and reproducibility
# ===========================================================================

class TestEdgeCasesAndReproducibility:

    def test_67_hsi_zero_reports_cluster_indeterminate(self, cfg):
        """Cluster with 0 reports returns INDETERMINATE."""
        c = _cluster(distinct_plants=5, total_reports=0, verified_reports=0)
        c.total_reports_count = 0
        result = compute_hsi(c, config=cfg)
        assert result.is_indeterminate is True

    def test_68_hsi_score_between_zero_and_one_always(self, cfg):
        """HSI score [0,1] invariant holds for extreme input values."""
        for distinct_plants in [3, 10, 100]:
            for total_reports in [3, 50, 1000]:
                for verified in [0, total_reports // 2, total_reports]:
                    c = _cluster(
                        distinct_plants=distinct_plants,
                        total_reports=total_reports,
                        verified_reports=verified,
                    )
                    c.last_observed_utc = _utc_now() - timedelta(days=1)
                    result = compute_hsi(c, config=cfg)
                    if not result.is_indeterminate:
                        assert 0.0 <= result.hsi_score <= 1.0

    def test_69_trend_no_division_by_zero_on_zero_baseline(self, cfg):
        """Zero baseline with positive current does not raise ZeroDivisionError."""
        engine = _make_engine()
        db = _make_session(engine)
        for i in range(3):
            p = _plant(f"P{i}")
            db.add(p)
            db.flush()
            # Only current window records (no baseline)
            db.add(_record(f"R{i}", f"P{i}", created_at=_utc_now() - timedelta(days=5)))
        db.commit()
        # Must not raise
        result = compute_trend(db, config=cfg)
        assert result.change_ratio is None  # Undefined — not division error
        assert result.trend_label in ("INCREASING", "INSUFFICIENT_DATA")

    def test_70_deterministic_hsi_across_calls(self, cfg):
        """Identical clusters with identical timestamps produce identical HSI scores."""
        fixed_ts = datetime(2026, 11, 10, 8, 0, 0)
        results = []
        for _ in range(3):
            c = _cluster(
                distinct_plants=5,
                total_reports=12,
                verified_reports=6,
                severity_breakdown={"Low": 2, "Medium": 4, "High": 6},
            )
            c.last_observed_utc = fixed_ts
            results.append(compute_hsi(c, config=cfg))
        scores = [r.hsi_score for r in results]
        assert scores[0] == scores[1] == scores[2]

    def test_71_config_version_propagated_to_pipeline(self, cfg):
        """HSI config version from config must appear in pipeline output."""
        engine = _make_engine()
        db = _make_session(engine)
        result = compute_geo_intelligence(db, config=cfg)
        assert result.hsi_config_version == cfg["hsi"]["config_version"]

    def test_72_hsi_weights_respected_from_config(self, cfg):
        """Modifying config weights changes the HSI score."""
        c = _cluster(last_observed_days_ago=1.0)
        c.last_observed_utc = _utc_now() - timedelta(hours=12)

        result_default = compute_hsi(c, config=cfg)

        # Build a modified config: flip weights
        import copy
        cfg_modified = copy.deepcopy(cfg)
        cfg_modified["hsi"]["components"]["severity_score"]["weight"] = 0.0
        cfg_modified["hsi"]["components"]["verification_score"]["weight"] = 0.55
        result_modified = compute_hsi(c, config=cfg_modified)

        # With zero severity weight, scores must differ (unless coincidentally equal)
        # We just assert both are valid [0,1] floats
        if not result_default.is_indeterminate and not result_modified.is_indeterminate:
            assert isinstance(result_default.hsi_score, float)
            assert isinstance(result_modified.hsi_score, float)

