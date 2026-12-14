"""
CROPCARE AI - Phase 8 Stage 8.2 Geospatial Repository Test Suite
Module: tests.test_geospatial_repository

Validates the geospatial_repository module in full isolation using
temporary in-memory SQLite databases.  The live database (cropcare_ai.db)
is NEVER touched.

Coverage:
  1.  Empty database — aggregation returns empty result
  2.  Consent gate — unconsented plants are excluded entirely
  3.  Consent gate — plants with NULL coordinates are excluded
  4.  Consent gate — Archived plants are excluded
  5.  Consent revocation — revoking consent removes records from results
  6.  REJECTED records excluded from all aggregation
  7.  k-Anonymity gate — cell with < k_min distinct plants is suppressed
  8.  k-Anonymity gate — cell with >= k_min distinct plants is emitted
  9.  Distinct-entity counting — multiple reports per plant count as 1 entity
  10. Distinct-entity counting — reports across different plants count correctly
  11. Spatial grid binning — records snap to 0.01-degree cell centroids
  12. Macro-region rollup — suppressed cells contribute to macro counts
  13. Disease breakdown — correct per-disease report counts in cluster
  14. EXPERT_REVISED class — verified_class used as effective disease class
  15. Severity breakdown — correct Low/Medium/High counts per cluster
  16. Verification breakdown — verified vs unverified counts per cluster
  17. Time-window filter (days parameter) — older records excluded
  18. disease_class_filter parameter — filters by predicted and verified class
  19. severity_tier_filter parameter
  20. verification_status_filter parameter
  21. get_disease_top_n — correct ranking and PII-free output
  22. get_verification_rate — correct fraction calculation
  23. get_weekly_incidence_series — correct ISO-week bucketing
  24. get_temporal_window_counts — correct current/baseline window split
  25. PII scrubbing — no plant_id or location_tag in SpatialCluster output
  26. Multiple cells — clusters sorted by total_reports descending
  27. avg_confidence calculation
  28. first_observed_utc and last_observed_utc correctness
  29. Cross-cell independence — records in different cells don't contaminate
  30. Unlinked records (plant_id=None on DiagnosticRecord) are safely skipped
"""

import sys
import unittest
from datetime import datetime, timezone, timedelta
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database.session import Base
from app.database.models import Plant, DiagnosticRecord
from app.database.geodisease_models import DiagnosisVerificationLog
from app.database.geospatial_repository import (
    aggregate_spatial_clusters,
    get_consented_plants,
    get_disease_top_n,
    get_verification_rate,
    get_weekly_incidence_series,
    get_temporal_window_counts,
    DEFAULT_K_MIN,
    BASE_GRID_DEG,
    MACRO_GRID_DEG,
    _snap_to_grid,
    _base_cell_key,
    _macro_cell_key,
)


# ---------------------------------------------------------------------------
# Test infrastructure
# ---------------------------------------------------------------------------

def _make_engine():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        echo=False,
    )

    @event.listens_for(engine, "connect")
    def _pragmas(dbapi_conn, _):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys = ON;")
        cur.close()

    Base.metadata.create_all(bind=engine)
    return engine


def _utc_now():
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _make_plant(
    db,
    plant_id: str,
    lat: float = 18.52,
    lon: float = 73.86,
    consent: bool = True,
    status: str = "Active",
) -> Plant:
    p = Plant(
        plant_id=plant_id,
        cultivar="Roma VF",
        lat_approx=lat,
        lon_approx=lon,
        location_consent=consent,
        status=status,
    )
    db.add(p)
    db.flush()
    return p


def _make_diag(
    db,
    prediction_id: str,
    plant_id: str,
    predicted_class: str = "tomato_early_blight",
    severity_tier: str = "Low",
    confidence: float = 0.95,
    verification_status: str = "UNVERIFIED",
    verified_class: str = None,
    created_at: datetime = None,
) -> DiagnosticRecord:
    rec = DiagnosticRecord(
        prediction_id=prediction_id,
        plant_id=plant_id,
        created_at=created_at or _utc_now(),
        predicted_class=predicted_class,
        confidence=confidence,
        classification_status="SUCCESS",
        condition="Diseased",
        severity_tier=severity_tier,
        severity_percentage=10.0,
        segmentation_quality_status="PASSED",
        is_provisional_threshold=True,
        processing_time_ms=100.0,
        verification_status=verification_status,
        verified_class=verified_class,
    )
    db.add(rec)
    db.flush()
    return rec


def _commit(db):
    db.commit()


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------

class TestGeospatialRepository(unittest.TestCase):

    def setUp(self):
        self.engine = _make_engine()
        Session = sessionmaker(bind=self.engine, autocommit=False, autoflush=False)
        self.db = Session()

    def tearDown(self):
        self.db.close()
        self.engine.dispose()

    # ── 1. Empty database ─────────────────────────────────────────────────
    def test_01_empty_database_returns_empty_result(self):
        result = aggregate_spatial_clusters(self.db)
        self.assertEqual(result.clusters, [])
        self.assertEqual(result.total_consented_reports, 0)
        self.assertEqual(result.total_consented_plants, 0)
        self.assertEqual(result.total_active_clusters, 0)

    # ── 2. Consent gate — unconsented plant excluded ──────────────────────
    def test_02_unconsented_plant_excluded(self):
        _make_plant(self.db, "P-NOCONSENT", consent=False)
        _make_diag(self.db, "D-NOCONSENT-1", "P-NOCONSENT")
        _make_diag(self.db, "D-NOCONSENT-2", "P-NOCONSENT")
        _make_diag(self.db, "D-NOCONSENT-3", "P-NOCONSENT")
        _commit(self.db)

        result = aggregate_spatial_clusters(self.db, k_min=1)
        self.assertEqual(result.total_consented_reports, 0)
        self.assertEqual(result.clusters, [])
        # Verify get_consented_plants also returns none
        self.assertEqual(len(get_consented_plants(self.db)), 0)

    # ── 3. Consent gate — NULL coordinates excluded ───────────────────────
    def test_03_null_coordinates_excluded(self):
        p = Plant(plant_id="P-NULLCOORD", cultivar="Roma VF",
                  location_consent=True, lat_approx=None, lon_approx=None)
        self.db.add(p)
        _make_diag(self.db, "D-NULL-1", "P-NULLCOORD")
        _make_diag(self.db, "D-NULL-2", "P-NULLCOORD")
        _make_diag(self.db, "D-NULL-3", "P-NULLCOORD")
        _commit(self.db)

        result = aggregate_spatial_clusters(self.db, k_min=1)
        self.assertEqual(result.total_consented_reports, 0)

    # ── 4. Consent gate — Archived plant excluded ─────────────────────────
    def test_04_archived_plant_excluded(self):
        _make_plant(self.db, "P-ARCHIVED", status="Archived")
        _make_diag(self.db, "D-ARCH-1", "P-ARCHIVED")
        _make_diag(self.db, "D-ARCH-2", "P-ARCHIVED")
        _make_diag(self.db, "D-ARCH-3", "P-ARCHIVED")
        _commit(self.db)

        result = aggregate_spatial_clusters(self.db, k_min=1)
        self.assertEqual(result.total_consented_reports, 0)

    # ── 5. Consent revocation — revoking removes from results ─────────────
    def test_05_consent_revocation_removes_from_results(self):
        # Three different plants, same cell, initially consented
        for i in range(3):
            _make_plant(self.db, f"P-REVOKE-{i}", lat=18.52, lon=73.86)
            _make_diag(self.db, f"D-REVOKE-{i}", f"P-REVOKE-{i}")
        _commit(self.db)

        result_before = aggregate_spatial_clusters(self.db, k_min=3)
        self.assertEqual(result_before.total_active_clusters, 1)

        # Revoke consent on ONE plant — now only 2 distinct plants remain
        self.db.query(Plant).filter(Plant.plant_id == "P-REVOKE-0").update(
            {"location_consent": False}
        )
        _commit(self.db)

        result_after = aggregate_spatial_clusters(self.db, k_min=3)
        # With only 2 distinct plants, cell is suppressed (k=3 not met)
        self.assertEqual(result_after.total_active_clusters, 0)
        self.assertEqual(result_after.total_suppressed_cells, 1)
        # But revoked plant's reports are excluded entirely
        self.assertEqual(result_after.total_consented_plants, 2)

    # ── 6. REJECTED records excluded from aggregation ─────────────────────
    def test_06_rejected_records_excluded(self):
        for i in range(3):
            _make_plant(self.db, f"P-REJ-{i}", lat=18.52, lon=73.86)

        # 3 REJECTED records (should not appear even with k_min=1)
        for i in range(3):
            _make_diag(self.db, f"D-REJ-{i}", f"P-REJ-{i}",
                       verification_status="REJECTED")
        # 3 UNVERIFIED records from same plants
        for i in range(3):
            _make_diag(self.db, f"D-UNV-{i}", f"P-REJ-{i}",
                       verification_status="UNVERIFIED")
        _commit(self.db)

        result = aggregate_spatial_clusters(self.db, k_min=3)
        self.assertEqual(len(result.clusters), 1)
        self.assertEqual(result.total_consented_reports, 3)   # Only UNVERIFIED
        self.assertEqual(result.clusters[0].total_reports_count, 3)

    # ── 7. k-Anonymity gate — cell below k_min is suppressed ─────────────
    def test_07_cell_below_k_min_is_suppressed(self):
        # 2 distinct plants in one cell, k_min=3
        for i in range(2):
            _make_plant(self.db, f"P-SUBK-{i}", lat=18.52, lon=73.86)
            _make_diag(self.db, f"D-SUBK-{i}", f"P-SUBK-{i}")
        _commit(self.db)

        result = aggregate_spatial_clusters(self.db, k_min=3)
        self.assertEqual(result.total_active_clusters, 0,
                         "Cell with 2 distinct plants must be suppressed at k_min=3")
        self.assertEqual(result.total_suppressed_cells, 1)
        # Reports still counted in total_consented_reports
        self.assertEqual(result.total_consented_reports, 2)

    # ── 8. k-Anonymity gate — cell meeting k_min is emitted ──────────────
    def test_08_cell_meeting_k_min_is_emitted(self):
        for i in range(3):
            _make_plant(self.db, f"P-PASS-{i}", lat=18.52, lon=73.86)
            _make_diag(self.db, f"D-PASS-{i}", f"P-PASS-{i}")
        _commit(self.db)

        result = aggregate_spatial_clusters(self.db, k_min=3)
        self.assertEqual(result.total_active_clusters, 1)
        self.assertEqual(result.clusters[0].distinct_plants_count, 3)

    # ── 9. Distinct-entity counting — many reports per plant = 1 entity ──
    def test_09_many_reports_per_plant_count_as_one_entity(self):
        # 1 plant with 10 reports — should still be 1 distinct entity
        _make_plant(self.db, "P-ONEENTITY", lat=18.52, lon=73.86)
        for i in range(10):
            _make_diag(self.db, f"D-ONEENTITY-{i}", "P-ONEENTITY")
        _commit(self.db)

        result = aggregate_spatial_clusters(self.db, k_min=1)
        self.assertEqual(len(result.clusters), 1)
        self.assertEqual(result.clusters[0].distinct_plants_count, 1,
                         "10 reports from 1 plant must count as exactly 1 distinct entity")
        self.assertEqual(result.clusters[0].total_reports_count, 10)

        # At k_min=2, the same cell must be suppressed
        result_k2 = aggregate_spatial_clusters(self.db, k_min=2)
        self.assertEqual(result_k2.total_active_clusters, 0)
        self.assertEqual(result_k2.total_suppressed_cells, 1)

    # ── 10. Distinct-entity counting — reports across different plants ─────
    def test_10_distinct_entity_counting_across_plants(self):
        for i in range(5):
            _make_plant(self.db, f"P-FIVEENTITY-{i}", lat=18.52, lon=73.86)
            # 2 reports each = 10 total, but 5 distinct entities
            _make_diag(self.db, f"D-FIVE-{i}A", f"P-FIVEENTITY-{i}")
            _make_diag(self.db, f"D-FIVE-{i}B", f"P-FIVEENTITY-{i}")
        _commit(self.db)

        result = aggregate_spatial_clusters(self.db, k_min=3)
        self.assertEqual(len(result.clusters), 1)
        c = result.clusters[0]
        self.assertEqual(c.distinct_plants_count, 5)
        self.assertEqual(c.total_reports_count, 10)

    # ── 11. Spatial grid binning — cells snap to 0.01-degree centroids ────
    def test_11_spatial_grid_binning_cell_centroid_snap(self):
        # Plant at exactly 2-decimal precision — centroid should match
        _make_plant(self.db, "P-SNAP-1", lat=18.52, lon=73.86)
        _make_plant(self.db, "P-SNAP-2", lat=18.52, lon=73.86)
        _make_plant(self.db, "P-SNAP-3", lat=18.52, lon=73.86)
        for i in range(1, 4):
            _make_diag(self.db, f"D-SNAP-{i}", f"P-SNAP-{i}")
        _commit(self.db)

        result = aggregate_spatial_clusters(self.db, k_min=3)
        self.assertEqual(len(result.clusters), 1)
        c = result.clusters[0]
        # Centroid should be exactly the stored 2-decimal values
        self.assertAlmostEqual(c.cluster_lat, 18.52, places=5)
        self.assertAlmostEqual(c.cluster_lon, 73.86, places=5)
        self.assertEqual(c.cell_size_deg, BASE_GRID_DEG)

        # Verify snap helper function
        self.assertAlmostEqual(_snap_to_grid(18.52, 0.01), 18.52, places=5)
        self.assertAlmostEqual(_snap_to_grid(18.52, 0.1), 18.5, places=5)

    # ── 12. Macro-region rollup — suppressed cells contribute ─────────────
    def test_12_macro_region_rollup_includes_suppressed_cells(self):
        # 2 plants in cell A (18.52, 73.86) — suppressed at k_min=3
        for i in range(2):
            _make_plant(self.db, f"P-MACRO-A{i}", lat=18.52, lon=73.86)
            _make_diag(self.db, f"D-MACRO-A{i}", f"P-MACRO-A{i}")
        # 3 plants in cell B (18.53, 73.86) — passes k_min=3
        for i in range(3):
            _make_plant(self.db, f"P-MACRO-B{i}", lat=18.53, lon=73.86)
            _make_diag(self.db, f"D-MACRO-B{i}", f"P-MACRO-B{i}")
        _commit(self.db)

        result = aggregate_spatial_clusters(self.db, k_min=3)

        # Only cell B passes k-anonymity
        self.assertEqual(result.total_active_clusters, 1)
        self.assertEqual(result.total_suppressed_cells, 1)

        # Both cells fall in same macro region (0.1 degree = 18.5 / 73.9)
        self.assertEqual(len(result.macro_regions), 1)
        macro = result.macro_regions[0]
        # Macro region has total reports from BOTH cells (2 + 3 = 5)
        self.assertEqual(macro.total_reports, 5)
        # 5 distinct plants across both cells
        self.assertEqual(macro.distinct_plants, 5)
        self.assertEqual(macro.suppressed_base_cells, 1)

    # ── 13. Disease breakdown correctness ─────────────────────────────────
    def test_13_disease_breakdown_correct_per_disease_counts(self):
        for i in range(3):
            _make_plant(self.db, f"P-DISEASE-{i}", lat=18.52, lon=73.86)

        # Plant 0: 2× early_blight
        _make_diag(self.db, "D-EB-1", "P-DISEASE-0", predicted_class="tomato_early_blight")
        _make_diag(self.db, "D-EB-2", "P-DISEASE-0", predicted_class="tomato_early_blight")
        # Plant 1: 1× bacterial_spot
        _make_diag(self.db, "D-BS-1", "P-DISEASE-1", predicted_class="tomato_bacterial_spot")
        # Plant 2: 1× early_blight
        _make_diag(self.db, "D-EB-3", "P-DISEASE-2", predicted_class="tomato_early_blight")
        _commit(self.db)

        result = aggregate_spatial_clusters(self.db, k_min=3)
        self.assertEqual(len(result.clusters), 1)
        breakdown = {d.disease_class: d for d in result.clusters[0].disease_breakdown}

        self.assertIn("tomato_early_blight", breakdown)
        self.assertEqual(breakdown["tomato_early_blight"].total_reports, 3)
        self.assertIn("tomato_bacterial_spot", breakdown)
        self.assertEqual(breakdown["tomato_bacterial_spot"].total_reports, 1)

    # ── 14. EXPERT_REVISED uses verified_class as effective disease ────────
    def test_14_expert_revised_uses_verified_class(self):
        for i in range(3):
            _make_plant(self.db, f"P-REVISED-{i}", lat=18.52, lon=73.86)

        # Plant 0: AI said early_blight, expert revised to late_blight
        _make_diag(self.db, "D-REV-0", "P-REVISED-0",
                   predicted_class="tomato_early_blight",
                   verification_status="EXPERT_REVISED",
                   verified_class="tomato_late_blight")
        # Plants 1,2: unverified early_blight
        _make_diag(self.db, "D-REV-1", "P-REVISED-1",
                   predicted_class="tomato_early_blight")
        _make_diag(self.db, "D-REV-2", "P-REVISED-2",
                   predicted_class="tomato_early_blight")
        _commit(self.db)

        result = aggregate_spatial_clusters(self.db, k_min=3)
        self.assertEqual(len(result.clusters), 1)
        breakdown = {d.disease_class: d for d in result.clusters[0].disease_breakdown}

        # Revised record must appear under late_blight, not early_blight
        self.assertIn("tomato_late_blight", breakdown)
        self.assertEqual(breakdown["tomato_late_blight"].total_reports, 1)
        self.assertEqual(breakdown["tomato_late_blight"].verified_reports, 1)
        self.assertIn("tomato_early_blight", breakdown)
        self.assertEqual(breakdown["tomato_early_blight"].total_reports, 2)

    # ── 15. Severity breakdown ─────────────────────────────────────────────
    def test_15_severity_breakdown_counts(self):
        for i in range(3):
            _make_plant(self.db, f"P-SEV-{i}", lat=18.52, lon=73.86)
        _make_diag(self.db, "D-SEV-L", "P-SEV-0", severity_tier="Low")
        _make_diag(self.db, "D-SEV-M", "P-SEV-1", severity_tier="Medium")
        _make_diag(self.db, "D-SEV-H", "P-SEV-2", severity_tier="High")
        _commit(self.db)

        result = aggregate_spatial_clusters(self.db, k_min=3)
        self.assertEqual(len(result.clusters), 1)
        sev = result.clusters[0].severity_breakdown
        self.assertEqual(sev["Low"], 1)
        self.assertEqual(sev["Medium"], 1)
        self.assertEqual(sev["High"], 1)

    # ── 16. Verification breakdown ─────────────────────────────────────────
    def test_16_verification_breakdown_verified_vs_unverified(self):
        for i in range(4):
            _make_plant(self.db, f"P-VER-{i}", lat=18.52, lon=73.86)
        # 2 verified, 2 unverified
        _make_diag(self.db, "D-VER-V1", "P-VER-0", verification_status="EXPERT_VERIFIED")
        _make_diag(self.db, "D-VER-V2", "P-VER-1", verification_status="EXPERT_REVISED",
                   verified_class="tomato_late_blight")
        _make_diag(self.db, "D-VER-U1", "P-VER-2", verification_status="UNVERIFIED")
        _make_diag(self.db, "D-VER-U2", "P-VER-3", verification_status="UNVERIFIED")
        _commit(self.db)

        result = aggregate_spatial_clusters(self.db, k_min=4)
        self.assertEqual(len(result.clusters), 1)
        c = result.clusters[0]
        self.assertEqual(c.verified_reports_count, 2)
        self.assertEqual(c.unverified_reports_count, 2)

    # ── 17. Time-window filter ─────────────────────────────────────────────
    def test_17_time_window_filter_excludes_old_records(self):
        for i in range(3):
            _make_plant(self.db, f"P-TIME-{i}", lat=18.52, lon=73.86)

        old_time = _utc_now() - timedelta(days=60)
        new_time = _utc_now() - timedelta(days=5)

        # 3 old records (outside 30-day window)
        for i in range(3):
            _make_diag(self.db, f"D-OLD-{i}", f"P-TIME-{i}", created_at=old_time)
        # 3 recent records (inside 30-day window) from same plants
        for i in range(3):
            _make_diag(self.db, f"D-NEW-{i}", f"P-TIME-{i}", created_at=new_time)
        _commit(self.db)

        result_all = aggregate_spatial_clusters(self.db, k_min=3, days=None)
        result_30d = aggregate_spatial_clusters(self.db, k_min=3, days=30)

        self.assertEqual(result_all.total_consented_reports, 6)
        self.assertEqual(result_30d.total_consented_reports, 3)
        self.assertEqual(result_30d.clusters[0].total_reports_count, 3)

    # ── 18. disease_class_filter parameter ────────────────────────────────
    def test_18_disease_class_filter(self):
        for i in range(3):
            _make_plant(self.db, f"P-FILT-{i}", lat=18.52, lon=73.86)
        _make_diag(self.db, "D-FILT-EB", "P-FILT-0",
                   predicted_class="tomato_early_blight")
        _make_diag(self.db, "D-FILT-BS", "P-FILT-1",
                   predicted_class="tomato_bacterial_spot")
        _make_diag(self.db, "D-FILT-EB2", "P-FILT-2",
                   predicted_class="tomato_early_blight")
        _commit(self.db)

        result = aggregate_spatial_clusters(
            self.db, k_min=1, disease_class_filter="tomato_early_blight"
        )
        self.assertEqual(result.total_consented_reports, 2)
        for c in result.clusters:
            for d in c.disease_breakdown:
                self.assertEqual(d.disease_class, "tomato_early_blight")

    # ── 19. severity_tier_filter parameter ───────────────────────────────
    def test_19_severity_tier_filter(self):
        for i in range(4):
            _make_plant(self.db, f"P-SEVF-{i}", lat=18.52, lon=73.86)
        _make_diag(self.db, "D-SEVF-L1", "P-SEVF-0", severity_tier="Low")
        _make_diag(self.db, "D-SEVF-L2", "P-SEVF-1", severity_tier="Low")
        _make_diag(self.db, "D-SEVF-M",  "P-SEVF-2", severity_tier="Medium")
        _make_diag(self.db, "D-SEVF-H",  "P-SEVF-3", severity_tier="High")
        _commit(self.db)

        result = aggregate_spatial_clusters(
            self.db, k_min=1, severity_tier_filter="Low"
        )
        self.assertEqual(result.total_consented_reports, 2)
        for c in result.clusters:
            self.assertEqual(c.severity_breakdown.get("Low", 0) +
                             c.severity_breakdown.get("Medium", 0) +
                             c.severity_breakdown.get("High", 0), 2)

    # ── 20. verification_status_filter parameter ──────────────────────────
    def test_20_verification_status_filter(self):
        for i in range(4):
            _make_plant(self.db, f"P-VSTF-{i}", lat=18.52, lon=73.86)
        _make_diag(self.db, "D-VSTF-V", "P-VSTF-0",
                   verification_status="EXPERT_VERIFIED")
        _make_diag(self.db, "D-VSTF-U1", "P-VSTF-1",
                   verification_status="UNVERIFIED")
        _make_diag(self.db, "D-VSTF-U2", "P-VSTF-2",
                   verification_status="UNVERIFIED")
        _make_diag(self.db, "D-VSTF-U3", "P-VSTF-3",
                   verification_status="UNVERIFIED")
        _commit(self.db)

        result = aggregate_spatial_clusters(
            self.db, k_min=1, verification_status_filter="UNVERIFIED"
        )
        self.assertEqual(result.total_consented_reports, 3)

    # ── 21. get_disease_top_n ─────────────────────────────────────────────
    def test_21_get_disease_top_n(self):
        for i in range(3):
            _make_plant(self.db, f"P-TOPN-{i}", lat=18.52, lon=73.86)
        for i in range(5):
            _make_diag(self.db, f"D-TOPN-EB-{i}", f"P-TOPN-{i % 3}",
                       predicted_class="tomato_early_blight")
        for i in range(2):
            _make_diag(self.db, f"D-TOPN-BS-{i}", f"P-TOPN-{i}",
                       predicted_class="tomato_bacterial_spot")
        _commit(self.db)

        top = get_disease_top_n(self.db, top_n=3)
        self.assertGreater(len(top), 0)
        self.assertEqual(top[0]["disease_class"], "tomato_early_blight")
        self.assertEqual(top[0]["rank"], 1)
        # No plant_id in output
        for entry in top:
            self.assertNotIn("plant_id", entry)

    # ── 22. get_verification_rate ─────────────────────────────────────────
    def test_22_get_verification_rate(self):
        for i in range(4):
            _make_plant(self.db, f"P-RATE-{i}", lat=18.52, lon=73.86)
        # 2 verified, 2 unverified
        _make_diag(self.db, "D-RATE-V1", "P-RATE-0",
                   verification_status="EXPERT_VERIFIED")
        _make_diag(self.db, "D-RATE-V2", "P-RATE-1",
                   verification_status="EXPERT_REVISED",
                   verified_class="tomato_late_blight")
        _make_diag(self.db, "D-RATE-U1", "P-RATE-2",
                   verification_status="UNVERIFIED")
        _make_diag(self.db, "D-RATE-U2", "P-RATE-3",
                   verification_status="UNVERIFIED")
        _commit(self.db)

        rate = get_verification_rate(self.db)
        self.assertAlmostEqual(rate, 0.5, places=3)

        # Empty scenario
        empty_engine = _make_engine()
        empty_session = sessionmaker(bind=empty_engine)()
        self.assertEqual(get_verification_rate(empty_session), 0.0)
        empty_session.close()
        empty_engine.dispose()

    # ── 23. get_weekly_incidence_series ───────────────────────────────────
    def test_23_weekly_incidence_series_iso_week_bucketing(self):
        _make_plant(self.db, "P-WEEK-0", lat=18.52, lon=73.86)
        # Insert records across two distinct weeks
        base = _utc_now()
        # This week
        _make_diag(self.db, "D-WEEK-TW-1", "P-WEEK-0",
                   created_at=base - timedelta(days=1))
        _make_diag(self.db, "D-WEEK-TW-2", "P-WEEK-0",
                   created_at=base - timedelta(days=2))
        # Last week
        _make_diag(self.db, "D-WEEK-LW-1", "P-WEEK-0",
                   created_at=base - timedelta(days=8))
        _commit(self.db)

        series = get_weekly_incidence_series(self.db, weeks=4)
        self.assertGreater(len(series), 0)
        total = sum(e["total_reports"] for e in series)
        self.assertEqual(total, 3)
        # Each entry has required keys
        for entry in series:
            self.assertIn("iso_week", entry)
            self.assertIn("week_start_date", entry)
            self.assertIn("total_reports", entry)
            self.assertIn("verified_reports", entry)
            self.assertIn("distinct_plants", entry)
            # Must NOT contain plant_id
            self.assertNotIn("plant_id", entry)

    # ── 24. get_temporal_window_counts ────────────────────────────────────
    def test_24_temporal_window_counts_current_vs_baseline(self):
        _make_plant(self.db, "P-TWC-0", lat=18.52, lon=73.86)
        _make_plant(self.db, "P-TWC-1", lat=18.52, lon=73.86)
        base = _utc_now()
        # 3 recent (within 14-day current window)
        for i in range(3):
            _make_diag(self.db, f"D-TWC-C{i}", f"P-TWC-{i % 2}",
                       created_at=base - timedelta(days=5))
        # 2 older (within baseline window: days 14-28 ago)
        for i in range(2):
            _make_diag(self.db, f"D-TWC-B{i}", f"P-TWC-{i % 2}",
                       created_at=base - timedelta(days=20))
        _commit(self.db)

        counts = get_temporal_window_counts(self.db, window_days=14)
        self.assertEqual(counts["current_window_cases"], 3)
        self.assertEqual(counts["baseline_window_cases"], 2)
        self.assertIn("current_window_start_utc", counts)
        self.assertIn("baseline_window_end_utc", counts)
        # No plant_id in output
        self.assertNotIn("plant_ids", counts)

    # ── 25. PII scrubbing — no plant_id or location_tag in SpatialCluster ─
    def test_25_pii_scrubbing_no_plant_id_in_cluster(self):
        for i in range(3):
            p = Plant(plant_id=f"P-PII-{i}", cultivar="Roma VF",
                      lat_approx=18.52, lon_approx=73.86,
                      location_consent=True, status="Active",
                      location_tag=f"Plot-SECRET-{i}",
                      notes="Private grower notes")
            self.db.add(p)
            _make_diag(self.db, f"D-PII-{i}", f"P-PII-{i}")
        _commit(self.db)

        result = aggregate_spatial_clusters(self.db, k_min=3)
        self.assertEqual(len(result.clusters), 1)
        c = result.clusters[0]

        # SpatialCluster must NOT have plant_id, location_tag, or notes attrs
        self.assertFalse(hasattr(c, "plant_id"),
                         "SpatialCluster must not expose plant_id")
        self.assertFalse(hasattr(c, "location_tag"),
                         "SpatialCluster must not expose location_tag")
        self.assertFalse(hasattr(c, "notes"),
                         "SpatialCluster must not expose grower notes")

        # DiseaseCount must NOT have plant_id
        for dc in c.disease_breakdown:
            self.assertFalse(hasattr(dc, "plant_id"))

    # ── 26. Multiple cells — sorted by total_reports descending ───────────
    def test_26_multiple_cells_sorted_by_total_reports(self):
        # Cell A (18.52, 73.86): 3 plants, 6 reports
        for i in range(3):
            _make_plant(self.db, f"P-CELLA-{i}", lat=18.52, lon=73.86)
            _make_diag(self.db, f"D-CELLA-{i}A", f"P-CELLA-{i}")
            _make_diag(self.db, f"D-CELLA-{i}B", f"P-CELLA-{i}")
        # Cell B (19.00, 74.00): 3 plants, 3 reports
        for i in range(3):
            _make_plant(self.db, f"P-CELLB-{i}", lat=19.00, lon=74.00)
            _make_diag(self.db, f"D-CELLB-{i}", f"P-CELLB-{i}")
        _commit(self.db)

        result = aggregate_spatial_clusters(self.db, k_min=3)
        self.assertEqual(len(result.clusters), 2)
        # Highest report count first
        self.assertGreaterEqual(
            result.clusters[0].total_reports_count,
            result.clusters[1].total_reports_count,
        )
        self.assertEqual(result.clusters[0].total_reports_count, 6)
        self.assertEqual(result.clusters[1].total_reports_count, 3)

    # ── 27. avg_confidence calculation ────────────────────────────────────
    def test_27_avg_confidence_calculation(self):
        for i in range(3):
            _make_plant(self.db, f"P-CONF-{i}", lat=18.52, lon=73.86)
        _make_diag(self.db, "D-CONF-1", "P-CONF-0", confidence=0.90)
        _make_diag(self.db, "D-CONF-2", "P-CONF-1", confidence=0.80)
        _make_diag(self.db, "D-CONF-3", "P-CONF-2", confidence=0.70)
        _commit(self.db)

        result = aggregate_spatial_clusters(self.db, k_min=3)
        self.assertEqual(len(result.clusters), 1)
        expected = round((0.90 + 0.80 + 0.70) / 3, 4)
        self.assertAlmostEqual(result.clusters[0].avg_confidence, expected, places=3)

    # ── 28. first_observed_utc and last_observed_utc ──────────────────────
    def test_28_first_and_last_observed_timestamps(self):
        for i in range(3):
            _make_plant(self.db, f"P-TIME2-{i}", lat=18.52, lon=73.86)
        early = _utc_now() - timedelta(days=10)
        mid   = _utc_now() - timedelta(days=5)
        late  = _utc_now() - timedelta(days=1)
        _make_diag(self.db, "D-TIME2-1", "P-TIME2-0", created_at=mid)
        _make_diag(self.db, "D-TIME2-2", "P-TIME2-1", created_at=early)
        _make_diag(self.db, "D-TIME2-3", "P-TIME2-2", created_at=late)
        _commit(self.db)

        result = aggregate_spatial_clusters(self.db, k_min=3)
        c = result.clusters[0]
        self.assertIsNotNone(c.first_observed_utc)
        self.assertIsNotNone(c.last_observed_utc)
        self.assertLess(c.first_observed_utc, c.last_observed_utc)
        # first should be close to 'early' (within a second)
        self.assertLess(abs((c.first_observed_utc - early).total_seconds()), 2)
        self.assertLess(abs((c.last_observed_utc - late).total_seconds()), 2)

    # ── 29. Cross-cell independence ───────────────────────────────────────
    def test_29_cross_cell_independence(self):
        # 3 plants in cell A, 2 plants in cell B — cell B suppressed
        for i in range(3):
            _make_plant(self.db, f"P-IND-A{i}", lat=18.52, lon=73.86)
            _make_diag(self.db, f"D-IND-A{i}", f"P-IND-A{i}")
        for i in range(2):
            _make_plant(self.db, f"P-IND-B{i}", lat=19.00, lon=74.00)
            _make_diag(self.db, f"D-IND-B{i}", f"P-IND-B{i}")
        _commit(self.db)

        result = aggregate_spatial_clusters(self.db, k_min=3)
        # Only cell A passes
        self.assertEqual(len(result.clusters), 1)
        self.assertAlmostEqual(result.clusters[0].cluster_lat, 18.52, places=5)
        self.assertEqual(result.clusters[0].distinct_plants_count, 3)
        # Cell B is suppressed and NOT leaked into cell A
        self.assertEqual(result.clusters[0].total_reports_count, 3)

    # ── 30. Unlinked records (plant_id=None) safely skipped ──────────────
    def test_30_unlinked_records_with_null_plant_id_skipped(self):
        # 3 consented plants with linked records
        for i in range(3):
            _make_plant(self.db, f"P-UNLINK-{i}", lat=18.52, lon=73.86)
            _make_diag(self.db, f"D-UNLINK-LINKED-{i}", f"P-UNLINK-{i}")
        # Unlinked record (plant_id=None) — must be ignored
        orphan = DiagnosticRecord(
            prediction_id="D-ORPHAN-01",
            plant_id=None,
            created_at=_utc_now(),
            predicted_class="tomato_early_blight",
            confidence=0.99,
            classification_status="SUCCESS",
            condition="Diseased",
            segmentation_quality_status="PASSED",
            is_provisional_threshold=True,
            processing_time_ms=100.0,
            verification_status="UNVERIFIED",
        )
        self.db.add(orphan)
        _commit(self.db)

        result = aggregate_spatial_clusters(self.db, k_min=3)
        self.assertEqual(len(result.clusters), 1)
        # Only 3 consented linked records — unlinked orphan not counted
        self.assertEqual(result.total_consented_reports, 3)
        self.assertEqual(result.clusters[0].total_reports_count, 3)


if __name__ == "__main__":
    unittest.main()

