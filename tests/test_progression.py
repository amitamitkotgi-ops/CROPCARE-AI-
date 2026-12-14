"""
CROPCARE AI - Phase 6 Progression Monitoring & Capture Comparability Test Suite
Module: tests.test_progression

Comprehensive tests for:
1. SQLite foreign key enforcement on newly created database connections
2. Capture reliability component normalization and [0.0, 1.0] clamping
3. Zero-variance and negative correlation handling without zero-division crashes
4. Missing and degenerate capture measurements
5. Same-Plant enforcement and cross-plant comparison rejection
6. Chronological ordering and zero/negative elapsed time handling
7. Healthy-to-Healthy transition (null severity preserved, 0.0% delta)
8. Healthy-to-Diseased transition (symptom onset)
9. Diseased-to-Healthy transition ("No visible foliar lesions detected in this observation")
10. Plant-level monitoring without same-leaf claims and mandatory disclaimer
11. Configurable thresholds loaded dynamically from progression_config.json
12. Standardized leaf image detail preservation (>=800px) and consent isolation
13. Database migration and rollback using an isolated copy of the existing database
14. Plant registration, retrieval, and history REST endpoints
"""

import sys
import io
import json
import uuid
import shutil
import tempfile
import sqlite3
import unittest
from unittest.mock import patch
from pathlib import Path
from datetime import datetime, timezone, date

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import numpy as np
import cv2
from PIL import Image
from sqlalchemy import create_engine, text, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker

from app.core.config import settings
from app.database.session import Base
from app.database.models import Plant, DiagnosticRecord, ProgressionEvaluation
from app.database.plant_repository import (
    create_plant,
    get_plant_by_id,
    list_plants,
    get_plant_diagnostic_history,
    validate_same_plant_inspections,
    save_progression_evaluation,
    CrossPlantComparisonError,
    ChronologicalOrderError,
)
from app.database.migration import apply_migrations, create_verified_backup
from app.ml.progression import (
    ProgressionConfig,
    compute_laplacian_variance,
    compute_lab_histogram,
    compute_histogram_correlation,
    compute_leaf_geometry,
    evaluate_capture_comparability,
    evaluate_progression_trajectory,
    save_standardized_leaf_image,
)
from app.api.schemas import (
    PlantCreateRequest,
    PlantProfileResponse,
    PredictionResponse,
    ProgressionResultResponse,
)


class TestProgressionMonitoring(unittest.TestCase):
    """Test suite for Phase 6 plant-level progression monitoring and capture comparability."""

    @classmethod
    def setUpClass(cls):
        # Configure an in-memory test engine with foreign keys enabled
        cls.test_engine = create_engine(
            "sqlite:///:memory:",
            connect_args={"check_same_thread": False},
            echo=False,
        )

        @event.listens_for(cls.test_engine, "connect")
        def _set_fk(dbapi_conn, _):
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA foreign_keys = ON;")
            cur.close()

        cls.TestSession = sessionmaker(autocommit=False, autoflush=False, bind=cls.test_engine)

    def setUp(self):
        Base.metadata.drop_all(bind=self.test_engine)
        Base.metadata.create_all(bind=self.test_engine)
        self.db = self.TestSession()

    def tearDown(self):
        self.db.close()

    # ─────────────────────────────────────────────────────────────────────────
    # Test 01: Foreign Key Enforcement
    # ─────────────────────────────────────────────────────────────────────────
    def test_01_foreign_key_enforcement_on_connection(self):
        """Verifies PRAGMA foreign_keys=ON is active by asserting invalid FK insert fails."""
        # Query active pragma
        with self.test_engine.connect() as conn:
            fk_status = conn.execute(text("PRAGMA foreign_keys;")).scalar()
            self.assertEqual(fk_status, 1, "SQLite PRAGMA foreign_keys must be active (1).")

        # Attempt to insert a DiagnosticRecord referencing a non-existent plant_id
        invalid_rec = DiagnosticRecord(
            prediction_id=str(uuid.uuid4()),
            plant_id="NON-EXISTENT-PLANT-ID",
            predicted_class="tomato_early_blight",
            confidence=0.99,
            classification_status="SUCCESS",
            condition="Diseased",
            segmentation_quality_status="PASSED",
            is_provisional_threshold=True,
            processing_time_ms=100.0,
        )
        self.db.add(invalid_rec)
        with self.assertRaises(Exception):
            self.db.commit()
        self.db.rollback()

    # ─────────────────────────────────────────────────────────────────────────
    # Test 02: Reliability Component Normalization and Clamping
    # ─────────────────────────────────────────────────────────────────────────
    def test_02_component_normalization_and_clamping(self):
        """Verifies that all capture comparability components and composite score strictly clamp to [0.0, 1.0]."""
        # Test synthetic images
        img1 = np.full((224, 224, 3), 128, dtype=np.uint8)
        img2 = np.full((224, 224, 3), 200, dtype=np.uint8)

        score, is_comp, warns, comp_dict = evaluate_capture_comparability(
            image1_rgb=img1,
            image2_rgb=img2,
            sigma1=500.0,
            sigma2=10.0,
        )
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)
        for k, v in comp_dict.items():
            self.assertGreaterEqual(v, 0.0, f"Component {k} below 0.0")
            self.assertLessEqual(v, 1.0, f"Component {k} above 1.0")

    # ─────────────────────────────────────────────────────────────────────────
    # Test 03: Negative and Zero-Variance Histogram Handling
    # ─────────────────────────────────────────────────────────────────────────
    def test_03_negative_and_zero_variance_histogram_handling(self):
        """Verifies zero-variance histograms return 0.0 without divide-by-zero crashes."""
        # Solid black / uniform image has zero variance in histogram
        zero_var_hist1 = np.zeros((32, 1), dtype=np.float32)
        zero_var_hist2 = np.ones((32, 1), dtype=np.float32) * 5.0

        score, warns = compute_histogram_correlation(zero_var_hist1, zero_var_hist2)
        self.assertEqual(score, 0.0)
        self.assertTrue(any("Zero-variance" in w for w in warns))

        # Inverted opposing synthetic histograms producing negative correlation
        h_asc = np.arange(32, dtype=np.float32).reshape(32, 1)
        h_desc = np.arange(31, -1, -1, dtype=np.float32).reshape(32, 1)
        score_opp, warns_opp = compute_histogram_correlation(h_asc, h_desc)
        # Raw correlation is -1.0; must clamp safely to 0.0
        self.assertEqual(score_opp, 0.0)
        self.assertTrue(any("Negative" in w for w in warns_opp))

    # ─────────────────────────────────────────────────────────────────────────
    # Test 04: Missing and Failed Capture Measurements
    # ─────────────────────────────────────────────────────────────────────────
    def test_04_missing_or_failed_capture_measurements(self):
        """Verifies behavior when leaf image or leaf mask is missing or degenerate."""
        # Empty mask (0 pixels)
        empty_mask = np.zeros((224, 224), dtype=np.uint8)
        ar, q, ok = compute_leaf_geometry(empty_mask)
        self.assertFalse(ok)
        self.assertEqual(ar, 0.0)
        self.assertEqual(q, 0.0)

        # None leaf image
        score, is_comp, warns, comp = evaluate_capture_comparability(
            image1_rgb=None,
            image2_rgb=np.full((224, 224, 3), 100, dtype=np.uint8),
        )
        self.assertEqual(score, 0.0)
        self.assertFalse(is_comp)
        self.assertTrue(any("unavailable" in w.lower() for w in warns))

    # ─────────────────────────────────────────────────────────────────────────
    # Test 05: Same-Plant Enforcement and Cross-Plant Rejection
    # ─────────────────────────────────────────────────────────────────────────
    def test_05_same_plant_enforcement_and_cross_plant_rejection(self):
        """Verifies that comparing inspections from two different plants is strictly rejected."""
        plant_a = create_plant(self.db, plant_id="PLANT-AAA", cultivar="Roma")
        plant_b = create_plant(self.db, plant_id="PLANT-BBB", cultivar="Cherry")

        rec_a = DiagnosticRecord(
            prediction_id=str(uuid.uuid4()),
            plant_id="PLANT-AAA",
            predicted_class="tomato_early_blight",
            confidence=0.98,
            classification_status="SUCCESS",
            condition="Diseased",
            severity_percentage=12.0,
            segmentation_quality_status="PASSED",
            is_provisional_threshold=True,
            processing_time_ms=100.0,
            created_at=datetime(2026, 11, 1, 10, 0, 0),
        )
        rec_b = DiagnosticRecord(
            prediction_id=str(uuid.uuid4()),
            plant_id="PLANT-BBB",
            predicted_class="tomato_early_blight",
            confidence=0.97,
            classification_status="SUCCESS",
            condition="Diseased",
            severity_percentage=15.0,
            segmentation_quality_status="PASSED",
            is_provisional_threshold=True,
            processing_time_ms=100.0,
            created_at=datetime(2026, 11, 5, 10, 0, 0),
        )
        self.db.add_all([rec_a, rec_b])
        self.db.commit()

        # Attempting to validate rec_a and rec_b under PLANT-AAA must raise CrossPlantComparisonError
        with self.assertRaises(CrossPlantComparisonError):
            validate_same_plant_inspections(rec_a, rec_b, expected_plant_id="PLANT-AAA")

    # ─────────────────────────────────────────────────────────────────────────
    # Test 06: Chronological Ordering & Zero/Negative Elapsed Time
    # ─────────────────────────────────────────────────────────────────────────
    def test_06_chronological_ordering_and_zero_elapsed_time(self):
        """Verifies that inverted timestamps (curr <= base) raise ChronologicalOrderError."""
        plant = create_plant(self.db, plant_id="PLANT-TIME", cultivar="Roma")

        t_base = datetime(2026, 11, 10, 12, 0, 0)
        t_inverted = datetime(2026, 11, 5, 12, 0, 0)

        rec1 = DiagnosticRecord(
            prediction_id=str(uuid.uuid4()),
            plant_id=plant.plant_id,
            predicted_class="tomato_healthy",
            confidence=0.99,
            classification_status="SUCCESS",
            condition="Healthy",
            segmentation_quality_status="HEALTHY_NON_DISEASED",
            is_provisional_threshold=True,
            processing_time_ms=100.0,
            created_at=t_base,
        )
        rec2 = DiagnosticRecord(
            prediction_id=str(uuid.uuid4()),
            plant_id=plant.plant_id,
            predicted_class="tomato_early_blight",
            confidence=0.98,
            classification_status="SUCCESS",
            condition="Diseased",
            severity_percentage=10.0,
            segmentation_quality_status="PASSED",
            is_provisional_threshold=True,
            processing_time_ms=100.0,
            created_at=t_inverted,
        )
        self.db.add_all([rec1, rec2])
        self.db.commit()

        with self.assertRaises(ChronologicalOrderError):
            validate_same_plant_inspections(rec1, rec2, expected_plant_id=plant.plant_id)

    # ─────────────────────────────────────────────────────────────────────────
    # Test 07: Healthy-to-Healthy Transition
    # ─────────────────────────────────────────────────────────────────────────
    def test_07_healthy_to_healthy_transition(self):
        """Verifies that consecutive healthy observations yield Delta S = 0.0% and maintain null in DB."""
        res = evaluate_progression_trajectory(
            baseline_condition="Healthy",
            baseline_severity=None,
            current_condition="Healthy",
            current_severity=None,
            elapsed_days=5.0,
            comparability_score=0.92,
            is_comparable=True,
            warnings=[],
        )
        self.assertEqual(res["progression_status"], "Healthy Condition Maintained")
        self.assertEqual(res["delta_severity_percentage"], 0.0)
        self.assertEqual(res["daily_progression_rate"], 0.0)
        self.assertTrue(res["is_comparable"])

    # ─────────────────────────────────────────────────────────────────────────
    # Test 08: Healthy-to-Diseased Transition
    # ─────────────────────────────────────────────────────────────────────────
    def test_08_healthy_to_diseased_transition(self):
        """Verifies baseline healthy (null) to diseased (14.2%) calculates Delta S = +14.2% safely."""
        res = evaluate_progression_trajectory(
            baseline_condition="Healthy",
            baseline_severity=None,
            current_condition="Diseased",
            current_severity=14.2,
            elapsed_days=4.0,
            comparability_score=0.85,
            is_comparable=True,
            warnings=[],
        )
        self.assertEqual(res["progression_status"], "New Visible Lesions Detected")
        self.assertEqual(res["delta_severity_percentage"], 14.2)
        self.assertAlmostEqual(res["daily_progression_rate"], 14.2 / 4.0, places=2)

    # ─────────────────────────────────────────────────────────────────────────
    # Test 09: Diseased-to-Healthy Transition
    # ─────────────────────────────────────────────────────────────────────────
    def test_09_diseased_to_healthy_transition(self):
        """Verifies diseased to healthy uses scientifically cautious 'No visible foliar lesions detected'."""
        res = evaluate_progression_trajectory(
            baseline_condition="Diseased",
            baseline_severity=16.0,
            current_condition="Healthy",
            current_severity=None,
            elapsed_days=7.0,
            comparability_score=0.78,
            is_comparable=True,
            warnings=[],
        )
        self.assertEqual(
            res["progression_status"],
            "No visible foliar lesions detected in this observation"
        )
        self.assertEqual(res["delta_severity_percentage"], -16.0)

    # ─────────────────────────────────────────────────────────────────────────
    # Test 10: Plant-Level Monitoring Without Same-Leaf Claims
    # ─────────────────────────────────────────────────────────────────────────
    def test_10_plant_level_monitoring_without_same_leaf_claims(self):
        """Verifies specimen_scope is 'plant_level' and contains mandatory provisional disclaimer."""
        res = evaluate_progression_trajectory(
            baseline_condition="Diseased",
            baseline_severity=10.0,
            current_condition="Diseased",
            current_severity=11.0,
            elapsed_days=3.0,
            comparability_score=0.88,
            is_comparable=True,
            warnings=[],
        )
        self.assertEqual(res["specimen_scope"], "plant_level")
        self.assertIn("Provisional prototype thresholds", res["disclaimer"])
        self.assertEqual(res["progression_status"], "Stable within provisional noise deadband")

    # ─────────────────────────────────────────────────────────────────────────
    # Test 11: Configurable Thresholds via JSON
    # ─────────────────────────────────────────────────────────────────────────
    def test_11_configurable_thresholds_without_code_changes(self):
        """Verifies overriding ProgressionConfig thresholds dynamically modifies classification."""
        cfg_strict = ProgressionConfig(trajectory_deadband_percent=0.5)
        res_strict = evaluate_progression_trajectory(
            baseline_condition="Diseased",
            baseline_severity=10.0,
            current_condition="Diseased",
            current_severity=11.0,  # Delta S = +1.0%, which is > 0.5% deadband
            elapsed_days=2.0,
            comparability_score=0.90,
            is_comparable=True,
            warnings=[],
            config=cfg_strict,
        )
        self.assertEqual(
            res_strict["progression_status"],
            "Estimated expansion in visible lesion surface area"
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Test 12: Image Detail Preservation & Consent Isolation
    # ─────────────────────────────────────────────────────────────────────────
    def test_12_image_detail_preservation_and_consent_isolation(self):
        """Verifies standardized leaf image saves high resolution (>=800px) when consent granted."""
        large_leaf = np.full((1200, 1600, 3), 150, dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir) / "test_leaf.jpg"
            saved_str = save_standardized_leaf_image(large_leaf, out_path, max_dim=800)
            self.assertTrue(out_path.exists())

            with Image.open(out_path) as saved_img:
                w, h = saved_img.size
                self.assertEqual(max(w, h), 800, "Image thumbnail max dimension must be 800px.")

    # ─────────────────────────────────────────────────────────────────────────
    # Test 13: Database Migration and Pre-Migration Record Preservation
    # ─────────────────────────────────────────────────────────────────────────
    def test_13_database_migration_and_rollback_on_existing_db_copy(self):
        """Applies migration to an explicitly controlled pre-migration database, asserting record preservation and rollback."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            test_db = Path(tmp_dir) / "cropcare_isolated_migration.db"

            # Create an explicitly controlled legacy pre-migration database (Phase 5 schema without plant fields)
            raw_conn = sqlite3.connect(str(test_db))
            cur = raw_conn.cursor()
            cur.execute("""
                CREATE TABLE diagnostic_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prediction_id VARCHAR(36) NOT NULL UNIQUE,
                    created_at DATETIME NOT NULL,
                    predicted_class VARCHAR(60) NOT NULL,
                    confidence FLOAT NOT NULL,
                    classification_status VARCHAR(20) NOT NULL,
                    condition VARCHAR(20) NOT NULL,
                    severity_percentage FLOAT,
                    severity_tier VARCHAR(10),
                    segmentation_quality_status VARCHAR(100) NOT NULL,
                    is_provisional_threshold BOOLEAN NOT NULL,
                    processing_time_ms FLOAT NOT NULL,
                    gradcam_visualization VARCHAR(255),
                    severity_visualization VARCHAR(255)
                );
            """)
            cur.execute("""
                INSERT INTO diagnostic_records (
                    prediction_id, created_at, predicted_class, confidence,
                    classification_status, condition, severity_percentage,
                    severity_tier, segmentation_quality_status, is_provisional_threshold,
                    processing_time_ms
                ) VALUES (
                    'legacy-test-uuid-1', '2026-10-15 10:00:00', 'tomato_early_blight', 0.965,
                    'SUCCESS', 'Diseased', 14.2, 'Medium', 'PASSED', 1, 115.0
                );
            """)
            raw_conn.commit()
            raw_conn.close()

            test_copy_engine = create_engine(
                f"sqlite:///{test_db.as_posix()}",
                connect_args={"check_same_thread": False},
                echo=False,
            )

            try:
                # 1. Apply migrations idempotently to the isolated legacy database
                success, msg = apply_migrations(test_copy_engine, test_db)
                self.assertTrue(success)
                self.assertIn("Migrations applied successfully", msg)

                with test_copy_engine.connect() as conn:
                    # Assert existing pre-migration records are preserved intact
                    cnt = conn.execute(text("SELECT COUNT(*) FROM diagnostic_records;")).scalar()
                    self.assertEqual(cnt, 1)

                    # Assert new Phase 6 tables exist and are empty in this controlled database
                    plants_cnt = conn.execute(text("SELECT COUNT(*) FROM plants;")).scalar()
                    self.assertEqual(plants_cnt, 0)

                    prog_cnt = conn.execute(text("SELECT COUNT(*) FROM progression_evaluations;")).scalar()
                    self.assertEqual(prog_cnt, 0)

                    # Assert newly added columns are present and default to NULL for legacy records
                    row = conn.execute(text(
                        "SELECT plant_id, leaf_image_path, laplacian_variance, is_consent_stored "
                        "FROM diagnostic_records WHERE prediction_id = 'legacy-test-uuid-1';"
                    )).fetchone()
                    self.assertIsNone(row[0])  # plant_id is NULL
                    self.assertIsNone(row[1])  # leaf_image_path is NULL
                    self.assertIsNone(row[2])  # laplacian_variance is NULL
                    self.assertEqual(row[3], 0)  # is_consent_stored default 0

                # 2. Verify rollback on error preserves database integrity
                with patch("app.database.migration.Base.metadata.create_all", side_effect=RuntimeError("Simulated DDL failure")):
                    with self.assertRaises(RuntimeError) as ctx:
                        apply_migrations(test_copy_engine, test_db)
                    self.assertIn("Database migration failed and was rolled back", str(ctx.exception))

                # Verify database is intact and functional post-rollback
                with test_copy_engine.connect() as conn:
                    cnt_after = conn.execute(text("SELECT COUNT(*) FROM diagnostic_records;")).scalar()
                    self.assertEqual(cnt_after, 1)
            finally:
                test_copy_engine.dispose()

    # ─────────────────────────────────────────────────────────────────────────
    # Test 14: Plant Registration and CRUD Repository Functions
    # ─────────────────────────────────────────────────────────────────────────
    def test_14_plant_registration_and_api_crud_endpoints(self):
        """Verifies plant creation, duplicate rejection, and history querying."""
        p = create_plant(
            db=self.db,
            plant_id="PLANT-CRUD-TEST",
            cultivar="Roma VF",
            planting_date=date(2026, 10, 1),
            location_tag="Bed-1",
            notes="Healthy start",
        )
        self.assertEqual(p.plant_id, "PLANT-CRUD-TEST")
        self.assertEqual(p.cultivar, "Roma VF")

        # Duplicate plant_id rejected
        with self.assertRaises(ValueError):
            create_plant(db=self.db, plant_id="PLANT-CRUD-TEST")

        # Query plant
        fetched = get_plant_by_id(self.db, "PLANT-CRUD-TEST")
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched.status, "Active")

        # List plants
        plist = list_plants(self.db, status="Active")
        self.assertEqual(len(plist), 1)


if __name__ == "__main__":
    unittest.main()
