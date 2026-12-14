"""
CROPCARE AI - Phase 7 Stage 7.2 Environmental Database Models & Migration Test Suite
Module: tests.test_environmental_database

Validates:
1. Environmental model creation and ORM metadata registration
2. Hourly observation fields, units, and ranges
3. Unique deduplication constraint on hourly observations
4. Environmental assessment fields and risk-level constraints
5. 100% audit-grade assessment-to-observation traceability via junction entity
6. Plant model location fields (lat_approx, lon_approx) and location_consent default (False)
7. Plant-to-environmental ORM relationships
8. Idempotent schema migration preserving all pre-existing database records
9. Safe migration rollback upon simulated error
10. SQLite PRAGMA integrity_check and PRAGMA foreign_key_check
"""

import sys
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from datetime import datetime, timezone, timedelta
from unittest.mock import patch

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from sqlalchemy import create_engine, text, event, inspect
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.exc import IntegrityError

from app.database.session import Base
from app.database.models import Plant, DiagnosticRecord, ProgressionEvaluation
from app.database.environmental_models import (
    HourlyEnvironmentalObservation,
    EnvironmentalAssessment,
    AssessmentObservationItem,
)
from app.database.migration import apply_migrations, create_verified_backup


def _utc_now():
    return datetime.now(timezone.utc).replace(tzinfo=None)


class TestEnvironmentalDatabase(unittest.TestCase):
    """Test suite for Environmental Intelligence database entities, constraints, and migrations."""

    def setUp(self):
        """Initializes an in-memory SQLite database for unit tests with foreign keys enabled."""
        self.engine = create_engine(
            "sqlite:///:memory:",
            connect_args={"check_same_thread": False},
            echo=False,
        )

        @event.listens_for(self.engine, "connect")
        def set_sqlite_pragmas(dbapi_connection, connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys = ON;")
            cursor.close()

        Base.metadata.create_all(bind=self.engine)
        self.Session = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
        self.db = self.Session()

    def tearDown(self):
        """Closes session and disposes engine."""
        self.db.close()
        self.engine.dispose()

    # ─────────────────────────────────────────────────────────────────────────
    # Test 1: Environmental Models In-Memory Creation
    # ─────────────────────────────────────────────────────────────────────────
    def test_01_environmental_models_in_memory_creation(self):
        """Verifies that all Phase 7 environmental tables are created and registered on Base."""
        inspector = inspect(self.engine)
        tables = inspector.get_table_names()

        self.assertIn("plants", tables)
        self.assertIn("diagnostic_records", tables)
        self.assertIn("progression_evaluations", tables)
        self.assertIn("environmental_observations", tables)
        self.assertIn("environmental_assessments", tables)
        self.assertIn("assessment_observation_items", tables)

    # ─────────────────────────────────────────────────────────────────────────
    # Test 2: Observation Creation and Field Validation
    # ─────────────────────────────────────────────────────────────────────────
    def test_02_observation_creation_and_fields(self):
        """Verifies creating an HourlyEnvironmentalObservation record with all meteorological attributes."""
        obs_time = _utc_now()
        obs = HourlyEnvironmentalObservation(
            observation_id="OBS-TEST-001",
            plant_id=None,
            location_label="Plot-North-3",
            lat_approx=18.52,
            lon_approx=73.86,
            source_api="open_meteo",
            observed_at=obs_time,
            temperature_c=24.5,
            relative_humidity_pct=82.0,
            precipitation_mm=1.2,
            wind_speed_ms=3.4,
            cloud_cover_pct=65.0,
            is_forecast=False,
            data_quality_flag="OK",
            raw_payload_json=json.dumps({"temp": 24.5, "rh": 82.0}),
        )
        self.db.add(obs)
        self.db.commit()

        retrieved = self.db.query(HourlyEnvironmentalObservation).filter_by(observation_id="OBS-TEST-001").one()
        self.assertEqual(retrieved.observation_id, "OBS-TEST-001")
        self.assertEqual(retrieved.source_api, "open_meteo")
        self.assertAlmostEqual(retrieved.temperature_c, 24.5)
        self.assertAlmostEqual(retrieved.relative_humidity_pct, 82.0)
        self.assertAlmostEqual(retrieved.precipitation_mm, 1.2)
        self.assertAlmostEqual(retrieved.wind_speed_ms, 3.4)
        self.assertFalse(retrieved.is_forecast)
        self.assertEqual(retrieved.data_quality_flag, "OK")

    # ─────────────────────────────────────────────────────────────────────────
    # Test 3: Unique Observation Deduplication Constraint
    # ─────────────────────────────────────────────────────────────────────────
    def test_03_observation_deduplication_uniqueness_constraint(self):
        """Verifies deduplication constraints for registered-plant and unregistered-plant observations."""
        plant = Plant(plant_id="PLANT-DEDUP-01", cultivar="Roma VF")
        self.db.add(plant)
        self.db.commit()

        timestamp = datetime(2026, 11, 13, 14, 0, 0)
        # 1. Registered plant observation
        obs1 = HourlyEnvironmentalObservation(
            observation_id="OBS-DEDUP-001",
            plant_id="PLANT-DEDUP-01",
            observed_at=timestamp,
            temperature_c=22.0,
            relative_humidity_pct=75.0,
            is_forecast=False,
        )
        self.db.add(obs1)
        self.db.commit()

        # Duplicate observation for same plant, observed_at, and is_forecast must fail
        obs2 = HourlyEnvironmentalObservation(
            observation_id="OBS-DEDUP-002",
            plant_id="PLANT-DEDUP-01",
            observed_at=timestamp,
            temperature_c=23.0,
            relative_humidity_pct=76.0,
            is_forecast=False,
        )
        self.db.add(obs2)
        with self.assertRaises(IntegrityError):
            self.db.commit()
        self.db.rollback()

        # 2. Unregistered plant observation (plant_id is NULL) with valid coordinates
        obs_unlinked_1 = HourlyEnvironmentalObservation(
            observation_id="OBS-UNLINK-001",
            plant_id=None,
            source_api="open_meteo",
            lat_approx=18.52,
            lon_approx=73.86,
            observed_at=timestamp,
            is_forecast=False,
        )
        self.db.add(obs_unlinked_1)
        self.db.commit()

        # Duplicate unlinked observation with identical coordinates, timestamp, source, and is_forecast must fail
        obs_unlinked_dup = HourlyEnvironmentalObservation(
            observation_id="OBS-UNLINK-002",
            plant_id=None,
            source_api="open_meteo",
            lat_approx=18.52,
            lon_approx=73.86,
            observed_at=timestamp,
            is_forecast=False,
        )
        self.db.add(obs_unlinked_dup)
        with self.assertRaises(IntegrityError):
            self.db.commit()
        self.db.rollback()

        # Unlinked observation with different coordinates at the same time must succeed
        obs_unlinked_diff_coords = HourlyEnvironmentalObservation(
            observation_id="OBS-UNLINK-003",
            plant_id=None,
            source_api="open_meteo",
            lat_approx=19.05,
            lon_approx=74.12,
            observed_at=timestamp,
            is_forecast=False,
        )
        self.db.add(obs_unlinked_diff_coords)
        self.db.commit()

        # Unlinked observation with same coordinates and time but is_forecast=True must succeed
        obs_unlinked_forecast = HourlyEnvironmentalObservation(
            observation_id="OBS-UNLINK-004",
            plant_id=None,
            source_api="open_meteo",
            lat_approx=18.52,
            lon_approx=73.86,
            observed_at=timestamp,
            is_forecast=True,
        )
        self.db.add(obs_unlinked_forecast)
        self.db.commit()

    # ─────────────────────────────────────────────────────────────────────────
    # Test 4: Assessment Creation and Metadata Attributes
    # ─────────────────────────────────────────────────────────────────────────
    def test_04_assessment_creation_and_fields(self):
        """Verifies EnvironmentalAssessment creation with composite risk levels and multi-hour windows."""
        now = _utc_now()
        t_start = now - timedelta(hours=24)
        t_end = now

        assessment = EnvironmentalAssessment(
            assessment_id="ASM-TEST-001",
            plant_id=None,
            location_tag="Bed-4",
            lat_approx=18.52,
            lon_approx=73.86,
            assessed_at=now,
            assessment_window_start=t_start,
            assessment_window_end=t_end,
            window_hours=24,
            observations_used=24,
            coverage_ratio=1.0,
            is_sufficient_coverage=True,
            assessment_type="observed",
            engine_version="3.0.0",
            overall_risk_level="Indeterminate",
            disease_evaluations_json=json.dumps({
                "tomato_early_blight": {"risk_level": "Indeterminate", "rule_status": "research_pending"}
            }),
            active_warnings_json=json.dumps([]),
            data_quality_notes_json=json.dumps(["All disease rules are research-pending."]),
            provisional_disclaimer="Environmental suitability scores are provisional research indicators.",
        )
        self.db.add(assessment)
        self.db.commit()

        retrieved = self.db.query(EnvironmentalAssessment).filter_by(assessment_id="ASM-TEST-001").one()
        self.assertEqual(retrieved.assessment_id, "ASM-TEST-001")
        self.assertEqual(retrieved.window_hours, 24)
        self.assertEqual(retrieved.observations_used, 24)
        self.assertEqual(retrieved.overall_risk_level, "Indeterminate")
        self.assertTrue(retrieved.is_sufficient_coverage)

    # ─────────────────────────────────────────────────────────────────────────
    # Test 5: Assessment-to-Observation Traceability
    # ─────────────────────────────────────────────────────────────────────────
    def test_05_assessment_to_observation_traceability(self):
        """Verifies 100% audit-grade traceability linking an assessment to its exact input observations."""
        now = _utc_now()
        observations = []
        for h in range(3):
            obs = HourlyEnvironmentalObservation(
                observation_id=f"OBS-TRACE-{h}",
                observed_at=now - timedelta(hours=3 - h),
                temperature_c=20.0 + h,
                relative_humidity_pct=80.0,
            )
            self.db.add(obs)
            observations.append(obs)
        self.db.commit()

        assessment = EnvironmentalAssessment(
            assessment_id="ASM-TRACE-001",
            assessment_window_start=now - timedelta(hours=3),
            assessment_window_end=now,
            window_hours=3,
            observations_used=3,
            coverage_ratio=1.0,
            is_sufficient_coverage=True,
            overall_risk_level="Indeterminate",
            provisional_disclaimer="Provisional research disclaimer.",
        )
        # Establish many-to-many relationship via association junction
        assessment.observations.extend(observations)
        self.db.add(assessment)
        self.db.commit()

        # Query back and verify bi-directional traceability
        asm_loaded = self.db.query(EnvironmentalAssessment).filter_by(assessment_id="ASM-TRACE-001").one()
        self.assertEqual(len(asm_loaded.observations), 3)
        obs_ids = {o.observation_id for o in asm_loaded.observations}
        self.assertEqual(obs_ids, {"OBS-TRACE-0", "OBS-TRACE-1", "OBS-TRACE-2"})

        # Verify from observation side
        obs_loaded = self.db.query(HourlyEnvironmentalObservation).filter_by(observation_id="OBS-TRACE-0").one()
        self.assertEqual(len(obs_loaded.assessments), 1)
        self.assertEqual(obs_loaded.assessments[0].assessment_id, "ASM-TRACE-001")

        # Verify junction records directly
        links_cnt = self.db.query(AssessmentObservationItem).filter_by(assessment_id="ASM-TRACE-001").count()
        self.assertEqual(links_cnt, 3)

    # ─────────────────────────────────────────────────────────────────────────
    # Test 6: Assessment-Observation Audit-Link Deletion Behavior (RESTRICT)
    # ─────────────────────────────────────────────────────────────────────────
    def test_06_assessment_observation_audit_link_deletion_behavior(self):
        """Verifies that observation deletion is RESTRICTed when cited by an assessment, and assessment deletion cascades."""
        now = _utc_now()
        obs = HourlyEnvironmentalObservation(
            observation_id="OBS-DEL-001",
            observed_at=now,
            temperature_c=25.0,
            relative_humidity_pct=80.0,
        )
        asm = EnvironmentalAssessment(
            assessment_id="ASM-DEL-001",
            assessed_at=now,
            assessment_window_start=now - timedelta(hours=24),
            assessment_window_end=now,
            overall_risk_level="Low",
            provisional_disclaimer="Audit deletion test disclaimer.",
        )
        asm.observations.append(obs)
        self.db.add(asm)
        self.db.commit()

        # 1. Attempting to delete an observation referenced by an assessment junction must be RESTRICTed
        self.db.delete(obs)
        with self.assertRaises(IntegrityError):
            self.db.commit()
        self.db.rollback()

        # 2. Deleting the assessment itself cascades to the junction table (assessment_observation_items)
        # while preserving the underlying historical observation intact in environmental_observations
        loaded_asm = self.db.query(EnvironmentalAssessment).filter_by(assessment_id="ASM-DEL-001").one()
        self.db.delete(loaded_asm)
        self.db.commit()

        # Assessment deleted
        self.assertIsNone(self.db.query(EnvironmentalAssessment).filter_by(assessment_id="ASM-DEL-001").first())
        # Junction link cascade-deleted
        self.assertEqual(self.db.query(AssessmentObservationItem).filter_by(assessment_id="ASM-DEL-001").count(), 0)
        # Raw observation preserved
        self.assertIsNotNone(self.db.query(HourlyEnvironmentalObservation).filter_by(observation_id="OBS-DEL-001").first())

    # ─────────────────────────────────────────────────────────────────────────
    # Test 7: Plant Location and Consent Defaults
    # ─────────────────────────────────────────────────────────────────────────
    def test_07_plant_location_and_consent_defaults(self):
        """Verifies that plant location fields are optional and location_consent defaults strictly to False."""
        # Plant without coordinates or consent
        p1 = Plant(plant_id="PLANT-DEFAULT-01", cultivar="Roma VF")
        self.db.add(p1)
        self.db.commit()

        loaded_p1 = self.db.query(Plant).filter_by(plant_id="PLANT-DEFAULT-01").one()
        self.assertIsNone(loaded_p1.lat_approx)
        self.assertIsNone(loaded_p1.lon_approx)
        self.assertFalse(loaded_p1.location_consent)

        # Plant with consented approximate coordinates
        p2 = Plant(
            plant_id="PLANT-CONSENT-02",
            cultivar="Cherry",
            lat_approx=18.52,
            lon_approx=73.86,
            location_consent=True,
        )
        self.db.add(p2)
        self.db.commit()

        loaded_p2 = self.db.query(Plant).filter_by(plant_id="PLANT-CONSENT-02").one()
        self.assertAlmostEqual(loaded_p2.lat_approx, 18.52)
        self.assertAlmostEqual(loaded_p2.lon_approx, 73.86)
        self.assertTrue(loaded_p2.location_consent)

    # ─────────────────────────────────────────────────────────────────────────
    # Test 8: Plant Relationships to Environmental Entities
    # ─────────────────────────────────────────────────────────────────────────
    def test_08_plant_relationships_to_environmental_entities(self):
        """Verifies relationship navigation from Plant to environmental observations and assessments."""
        plant = Plant(plant_id="PLANT-REL-01", cultivar="Pusa Ruby")
        self.db.add(plant)
        self.db.commit()

        now = _utc_now()
        obs = HourlyEnvironmentalObservation(
            observation_id="OBS-REL-001",
            plant_id="PLANT-REL-01",
            observed_at=now,
            temperature_c=25.0,
        )
        asm = EnvironmentalAssessment(
            assessment_id="ASM-REL-001",
            plant_id="PLANT-REL-01",
            assessment_window_start=now - timedelta(hours=1),
            assessment_window_end=now,
            overall_risk_level="Low",
            provisional_disclaimer="Disclaimer",
        )
        self.db.add_all([obs, asm])
        self.db.commit()

        loaded_plant = self.db.query(Plant).filter_by(plant_id="PLANT-REL-01").one()
        self.assertEqual(len(loaded_plant.environmental_observations), 1)
        self.assertEqual(loaded_plant.environmental_observations[0].observation_id, "OBS-REL-001")
        self.assertEqual(len(loaded_plant.environmental_assessments), 1)
        self.assertEqual(loaded_plant.environmental_assessments[0].assessment_id, "ASM-REL-001")

    # ─────────────────────────────────────────────────────────────────────────
    # Test 9: Idempotent Migration on Pre-Existing Database Copy
    # ─────────────────────────────────────────────────────────────────────────
    def test_09_idempotent_migration_on_pre_existing_database(self):
        """Creates an isolated temporary database with pre-existing Phase 5/6 data, migrates, and verifies idempotency."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            test_db = Path(tmp_dir) / "test_migration_stage72.db"

            # 1. Populate initial pre-Phase 7 schema and records
            raw_conn = sqlite3.connect(str(test_db))
            cur = raw_conn.cursor()
            cur.execute("""
                CREATE TABLE plants (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    plant_id VARCHAR(36) NOT NULL UNIQUE,
                    cultivar VARCHAR(60) NOT NULL,
                    planting_date DATE,
                    location_tag VARCHAR(60),
                    notes TEXT,
                    status VARCHAR(20) NOT NULL,
                    created_at DATETIME NOT NULL,
                    updated_at DATETIME NOT NULL
                );
            """)
            cur.execute("""
                CREATE TABLE diagnostic_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prediction_id VARCHAR(36) NOT NULL UNIQUE,
                    plant_id VARCHAR(36) REFERENCES plants(plant_id),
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
                    severity_visualization VARCHAR(255),
                    leaf_image_path VARCHAR(255),
                    laplacian_variance FLOAT,
                    lab_histogram_json TEXT,
                    leaf_aspect_ratio FLOAT,
                    is_consent_stored BOOLEAN DEFAULT 0
                );
            """)
            cur.execute("""
                CREATE TABLE progression_evaluations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    evaluation_id VARCHAR(36) NOT NULL UNIQUE,
                    current_prediction_id VARCHAR(36) NOT NULL,
                    baseline_prediction_id VARCHAR(36) NOT NULL,
                    plant_id VARCHAR(36) NOT NULL,
                    elapsed_days FLOAT NOT NULL,
                    delta_severity_percentage FLOAT,
                    daily_progression_rate FLOAT,
                    progression_status VARCHAR(80) NOT NULL,
                    capture_reliability_score FLOAT NOT NULL,
                    is_comparable BOOLEAN NOT NULL,
                    condition_warnings TEXT NOT NULL,
                    created_at DATETIME NOT NULL
                );
            """)
            # Insert pre-existing records (2 plants, 2 diagnoses, 1 progression)
            cur.execute("INSERT INTO plants VALUES (1, 'PLANT-PRE-1', 'Roma VF', '2026-10-01', 'Bed-A', 'Note', 'Active', '2026-10-01 10:00:00', '2026-10-01 10:00:00');")
            cur.execute("INSERT INTO plants VALUES (2, 'PLANT-PRE-2', 'Cherry', '2026-10-02', 'Bed-B', 'Note', 'Active', '2026-10-02 10:00:00', '2026-10-02 10:00:00');")
            cur.execute("INSERT INTO diagnostic_records (id, prediction_id, plant_id, created_at, predicted_class, confidence, classification_status, condition, segmentation_quality_status, is_provisional_threshold, processing_time_ms) VALUES (1, 'PRED-1', 'PLANT-PRE-1', '2026-10-15 12:00:00', 'tomato_early_blight', 0.95, 'SUCCESS', 'Diseased', 'PASSED', 1, 100.0);")
            cur.execute("INSERT INTO diagnostic_records (id, prediction_id, plant_id, created_at, predicted_class, confidence, classification_status, condition, segmentation_quality_status, is_provisional_threshold, processing_time_ms) VALUES (2, 'PRED-2', 'PLANT-PRE-1', '2026-10-20 12:00:00', 'tomato_early_blight', 0.97, 'SUCCESS', 'Diseased', 'PASSED', 1, 105.0);")
            cur.execute("INSERT INTO progression_evaluations (id, evaluation_id, current_prediction_id, baseline_prediction_id, plant_id, elapsed_days, progression_status, capture_reliability_score, is_comparable, condition_warnings, created_at) VALUES (1, 'EVAL-1', 'PRED-2', 'PRED-1', 'PLANT-PRE-1', 5.0, 'Progression Estimated', 0.88, 1, '[]', '2026-10-20 12:05:00');")
            raw_conn.commit()
            raw_conn.close()

            test_engine = create_engine(
                f"sqlite:///{test_db.as_posix()}",
                connect_args={"check_same_thread": False},
                echo=False,
            )

            try:
                # 2. Run first migration
                ok, msg = apply_migrations(test_engine, test_db)
                self.assertTrue(ok)
                self.assertIn("Migrations applied successfully", msg)

                # Verify all pre-existing records intact
                with test_engine.connect() as conn:
                    self.assertEqual(conn.execute(text("SELECT COUNT(*) FROM plants;")).scalar(), 2)
                    self.assertEqual(conn.execute(text("SELECT COUNT(*) FROM diagnostic_records;")).scalar(), 2)
                    self.assertEqual(conn.execute(text("SELECT COUNT(*) FROM progression_evaluations;")).scalar(), 1)

                    # Verify new plant columns added and default to NULL/0
                    plant_row = conn.execute(text("SELECT lat_approx, lon_approx, location_consent FROM plants WHERE plant_id='PLANT-PRE-1';")).fetchone()
                    self.assertIsNone(plant_row[0])
                    self.assertIsNone(plant_row[1])
                    self.assertEqual(plant_row[2], 0)

                    # Verify environmental tables exist
                    self.assertEqual(conn.execute(text("SELECT COUNT(*) FROM environmental_observations;")).scalar(), 0)
                    self.assertEqual(conn.execute(text("SELECT COUNT(*) FROM environmental_assessments;")).scalar(), 0)
                    self.assertEqual(conn.execute(text("SELECT COUNT(*) FROM assessment_observation_items;")).scalar(), 0)

                # 3. Run second migration (assert idempotency)
                ok2, msg2 = apply_migrations(test_engine, test_db)
                self.assertTrue(ok2)

                with test_engine.connect() as conn:
                    self.assertEqual(conn.execute(text("SELECT COUNT(*) FROM plants;")).scalar(), 2)
                    self.assertEqual(conn.execute(text("SELECT COUNT(*) FROM diagnostic_records;")).scalar(), 2)
                    self.assertEqual(conn.execute(text("SELECT COUNT(*) FROM progression_evaluations;")).scalar(), 1)
            finally:
                test_engine.dispose()

    # ─────────────────────────────────────────────────────────────────────────
    # Test 10: Pre-Migration Row Count Failure Aborts Before DDL
    # ─────────────────────────────────────────────────────────────────────────
    def test_10_pre_migration_row_count_failure_aborts_before_ddl(self):
        """Verifies that if pre-migration row counts cannot be read, migration aborts immediately before modifying schema."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            test_db = Path(tmp_dir) / "test_precount_fail.db"
            raw_conn = sqlite3.connect(str(test_db))
            cur = raw_conn.cursor()
            cur.execute("CREATE TABLE plants (id INTEGER PRIMARY KEY, plant_id VARCHAR(36) UNIQUE, cultivar VARCHAR(60));")
            cur.execute("INSERT INTO plants VALUES (1, 'PLANT-PRESERVED', 'Roma VF');")
            raw_conn.commit()
            raw_conn.close()

            test_engine = create_engine(
                f"sqlite:///{test_db.as_posix()}",
                connect_args={"check_same_thread": False},
                echo=False,
            )

            real_connect = test_engine.connect
            class FailingConnection:
                def __init__(self, conn):
                    self._conn = conn
                def execute(self, statement, *args, **kwargs):
                    if "SELECT COUNT(*) FROM plants" in str(statement):
                        raise RuntimeError("Simulated failure reading pre-migration row count")
                    return self._conn.execute(statement, *args, **kwargs)
                def __getattr__(self, name):
                    return getattr(self._conn, name)
                def __enter__(self):
                    return self
                def __exit__(self, exc_type, exc_val, exc_tb):
                    return self._conn.__exit__(exc_type, exc_val, exc_tb)

            def mock_connect():
                return FailingConnection(real_connect())

            test_engine.connect = mock_connect

            try:
                with self.assertRaises(RuntimeError) as ctx:
                    apply_migrations(test_engine, test_db)
                self.assertIn("Failed to capture pre-migration row count for 'plants'", str(ctx.exception))
            finally:
                test_engine.connect = real_connect
                test_engine.dispose()

            # Verify that NO schema modifications occurred (only original 'plants' table exists)
            verify_engine = create_engine(f"sqlite:///{test_db.as_posix()}", echo=False)
            try:
                insp = inspect(verify_engine)
                self.assertEqual(insp.get_table_names(), ["plants"])
                with verify_engine.connect() as conn:
                    cnt = conn.execute(text("SELECT COUNT(*) FROM plants;")).scalar()
                    self.assertEqual(cnt, 1)
            finally:
                verify_engine.dispose()

    # ─────────────────────────────────────────────────────────────────────────
    # Test 11: Migration Rollback After Partial Schema Modification
    # ─────────────────────────────────────────────────────────────────────────
    def test_11_migration_rollback_after_partial_schema_modification(self):
        """Verifies clean rollback and schema restoration when failure occurs after partial schema modification."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            test_db = Path(tmp_dir) / "test_partial_rollback.db"
            raw_conn = sqlite3.connect(str(test_db))
            cur = raw_conn.cursor()
            cur.execute("CREATE TABLE plants (id INTEGER PRIMARY KEY, plant_id VARCHAR(36) UNIQUE, cultivar VARCHAR(60));")
            cur.execute("INSERT INTO plants VALUES (1, 'PLANT-PRESERVED', 'Roma VF');")
            raw_conn.commit()
            raw_conn.close()

            test_engine = create_engine(
                f"sqlite:///{test_db.as_posix()}",
                connect_args={"check_same_thread": False},
                echo=False,
            )

            try:
                # Base.metadata.create_all creates new tables, then force error during ALTER TABLE inspection
                real_inspect = inspect
                call_count = [0]
                def partial_inspect(eng):
                    call_count[0] += 1
                    # 1st call is during pre_counts inspection
                    # 2nd call is during ALTER TABLE step after Base.metadata.create_all has created new tables
                    if call_count[0] > 1:
                        raise RuntimeError("Simulated mid-migration failure after partial DDL schema changes")
                    return real_inspect(eng)

                with patch("app.database.migration.inspect", side_effect=partial_inspect):
                    with self.assertRaises(RuntimeError) as ctx:
                        apply_migrations(test_engine, test_db)
                    self.assertIn("Database migration failed and was rolled back from backup", str(ctx.exception))

                # Verify that the database was fully rolled back to pre-migration state:
                # 1. Newly created environmental tables must NOT be present
                insp = inspect(test_engine)
                self.assertEqual(insp.get_table_names(), ["plants"])

                with test_engine.connect() as conn:
                    # 2. Original record preserved
                    cnt = conn.execute(text("SELECT COUNT(*) FROM plants;")).scalar()
                    self.assertEqual(cnt, 1)
                    val = conn.execute(text("SELECT plant_id FROM plants WHERE id=1;")).scalar()
                    self.assertEqual(val, "PLANT-PRESERVED")

                    # 3. PRAGMA integrity_check == 'ok'
                    int_check = conn.execute(text("PRAGMA integrity_check;")).scalar()
                    self.assertEqual(int_check, "ok")

                    # 4. PRAGMA foreign_key_check has 0 violations
                    fk_violations = conn.execute(text("PRAGMA foreign_key_check;")).fetchall()
                    self.assertEqual(len(fk_violations), 0)
            finally:
                test_engine.dispose()

    # ─────────────────────────────────────────────────────────────────────────
    # Test 12: SQLite PRAGMA Integrity and Foreign Key Checks
    # ─────────────────────────────────────────────────────────────────────────
    def test_12_sqlite_integrity_and_foreign_keys(self):
        """Asserts PRAGMA integrity_check and PRAGMA foreign_key_check on migrated temporary database."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            test_db = Path(tmp_dir) / "test_integrity_stage72.db"
            test_engine = create_engine(
                f"sqlite:///{test_db.as_posix()}",
                connect_args={"check_same_thread": False},
                echo=False,
            )
            try:
                ok, _ = apply_migrations(test_engine, test_db)
                self.assertTrue(ok)

                with test_engine.connect() as conn:
                    int_check = conn.execute(text("PRAGMA integrity_check;")).scalar()
                    self.assertEqual(int_check, "ok")

                    fk_violations = conn.execute(text("PRAGMA foreign_key_check;")).fetchall()
                    self.assertEqual(len(fk_violations), 0)
            finally:
                test_engine.dispose()


if __name__ == "__main__":
    unittest.main()

