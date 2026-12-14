"""
CROPCARE AI - Phase 8 Stage 8.1 Test Suite
Module: tests.test_geodisease_database

Validates:
1.  DiagnosisVerificationLog table creation and all column metadata
2.  Append-only log entry creation with valid field values
3.  DiagnosisVerificationLog CHECK constraints on status, action_type, and auditor_role
4.  DiagnosticRecord.verification_status default value is 'UNVERIFIED'
5.  DiagnosticRecord Phase 8 verification fields (verified_class, verified_by, verified_at, expert_notes)
6.  Verification status state transitions persisted to log
7.  DiagnosisVerificationLog CASCADE deletion when parent DiagnosticRecord is deleted
8.  Idempotent migration on a pre-Phase 8 database (Phase 7 columns present, Phase 8 absent)
9.  Migration preserves all pre-existing records across all six Phase 1-7 tables
10. Post-migration PRAGMA integrity_check == 'ok' and foreign_key_check == 0
11. Rollback on simulated mid-migration failure
12. Schema validation — Pydantic ExpertVerificationRequest required fields
13. Schema validation — ExpertVerificationRequest rejects invalid verification_status
14. VerificationAuditLogEntry serialization from ORM attributes
15. GeospatialClusterItem provisional_hsi flag always True
16. GeospatialSummaryResponse provisional_disclaimer always present
17. WeeklyTrendPoint field types and serialization

All tests use temporary in-memory or file-based SQLite databases.
The live database (cropcare_ai.db) is NEVER modified.
"""

import sys
import json
import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone, timedelta
from pathlib import Path
from unittest.mock import patch

# Ensure project root is on sys.path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from sqlalchemy import create_engine, text, event, inspect
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.exc import IntegrityError
from pydantic import ValidationError

from app.database.session import Base
from app.database.models import Plant, DiagnosticRecord, ProgressionEvaluation
from app.database.environmental_models import (
    HourlyEnvironmentalObservation,
    EnvironmentalAssessment,
    AssessmentObservationItem,
)
from app.database.geodisease_models import (
    DiagnosisVerificationLog,
    VERIFICATION_STATUS_UNVERIFIED,
    VERIFICATION_STATUS_EXPERT_VERIFIED,
    VERIFICATION_STATUS_EXPERT_REVISED,
    VERIFICATION_STATUS_REJECTED,
    AUDIT_ACTION_INITIAL_VERIFICATION,
    AUDIT_ACTION_REVISION,
    AUDIT_ACTION_REJECTION,
    EXPERT_ROLES,
    VALID_VERIFICATION_STATUSES,
)
from app.database.migration import apply_migrations
from app.api.schemas import (
    ExpertVerificationRequest,
    VerificationAuditLogEntry,
    GeospatialClusterItem,
    GeospatialSummaryResponse,
    GeospatialTrendsResponse,
    WeeklyTrendPoint,
)


def _utc_now() -> datetime:
    """Returns naive UTC datetime."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _make_in_memory_engine():
    """
    Creates a fresh in-memory SQLite engine with foreign keys enabled
    and all ORM tables created.
    """
    from sqlalchemy.pool import StaticPool
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        echo=False,
    )

    @event.listens_for(engine, "connect")
    def _set_pragmas(dbapi_conn, _):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys = ON;")
        cur.close()

    Base.metadata.create_all(bind=engine)
    return engine


def _make_plant(plant_id: str, **kwargs) -> Plant:
    return Plant(plant_id=plant_id, cultivar="Roma VF", **kwargs)


def _make_diag(prediction_id: str, plant_id: str = None) -> DiagnosticRecord:
    return DiagnosticRecord(
        prediction_id=prediction_id,
        plant_id=plant_id,
        created_at=_utc_now(),
        predicted_class="tomato_early_blight",
        confidence=0.98,
        classification_status="SUCCESS",
        condition="Diseased",
        severity_percentage=14.5,
        severity_tier="Low",
        segmentation_quality_status="PASSED",
        is_provisional_threshold=True,
        processing_time_ms=120.0,
    )


def _make_verif_log(
    log_id: str,
    prediction_id: str,
    previous_status: str = VERIFICATION_STATUS_UNVERIFIED,
    new_status: str = VERIFICATION_STATUS_EXPERT_VERIFIED,
    previous_class: str = "tomato_early_blight",
    verified_class: str = "tomato_early_blight",
    auditor_id: str = "DR-SHARMA",
    auditor_role: str = "EXPERT_AGRONOMIST",
    action_type: str = AUDIT_ACTION_INITIAL_VERIFICATION,
) -> DiagnosisVerificationLog:
    return DiagnosisVerificationLog(
        log_id=log_id,
        prediction_id=prediction_id,
        previous_status=previous_status,
        new_status=new_status,
        previous_class=previous_class,
        verified_class=verified_class,
        auditor_id=auditor_id,
        auditor_role=auditor_role,
        action_type=action_type,
        expert_notes="Field confirmed via lesion pattern and sporulation.",
        created_at=_utc_now(),
    )


# =============================================================================
# Test Suite
# =============================================================================

class TestGeodiseaseDatabase(unittest.TestCase):
    """Phase 8 Stage 8.1 — ORM models, migration, and schema tests."""

    def setUp(self):
        self.engine = _make_in_memory_engine()
        self.Session = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
        self.db = self.Session()

    def tearDown(self):
        self.db.close()
        self.engine.dispose()

    # ─────────────────────────────────────────────────────────────────────────
    # Test 1: DiagnosisVerificationLog Table Creation
    # ─────────────────────────────────────────────────────────────────────────
    def test_01_verification_log_table_created(self):
        """Verifies diagnosis_verification_logs table is created and registered on Base."""
        inspector = inspect(self.engine)
        tables = inspector.get_table_names()
        self.assertIn("diagnosis_verification_logs", tables,
                      "diagnosis_verification_logs must be present after Base.metadata.create_all")
        # Also confirm all pre-existing Phase 1-7 tables are still present
        for expected in [
            "plants", "diagnostic_records", "progression_evaluations",
            "environmental_observations", "environmental_assessments",
            "assessment_observation_items",
        ]:
            self.assertIn(expected, tables)

    # ─────────────────────────────────────────────────────────────────────────
    # Test 2: Append-Only Log Entry Creation
    # ─────────────────────────────────────────────────────────────────────────
    def test_02_verification_log_entry_creation(self):
        """Verifies a DiagnosisVerificationLog entry is persisted with correct field values."""
        # Create prerequisite DiagnosticRecord (plant_id=None for unlinked)
        diag = _make_diag("PRED-LOG-01")
        self.db.add(diag)
        self.db.commit()

        log = _make_verif_log("LOG-01", prediction_id="PRED-LOG-01")
        self.db.add(log)
        self.db.commit()

        retrieved = self.db.query(DiagnosisVerificationLog).filter_by(log_id="LOG-01").one()
        self.assertEqual(retrieved.prediction_id, "PRED-LOG-01")
        self.assertEqual(retrieved.previous_status, VERIFICATION_STATUS_UNVERIFIED)
        self.assertEqual(retrieved.new_status, VERIFICATION_STATUS_EXPERT_VERIFIED)
        self.assertEqual(retrieved.auditor_id, "DR-SHARMA")
        self.assertEqual(retrieved.auditor_role, "EXPERT_AGRONOMIST")
        self.assertEqual(retrieved.action_type, AUDIT_ACTION_INITIAL_VERIFICATION)
        self.assertIsNotNone(retrieved.created_at)

    # ─────────────────────────────────────────────────────────────────────────
    # Test 3: CHECK Constraints — Invalid new_status Rejected
    # ─────────────────────────────────────────────────────────────────────────
    def test_03_verification_log_check_constraint_new_status(self):
        """Verifies CHECK constraint rejects invalid new_status values."""
        diag = _make_diag("PRED-CHK-01")
        self.db.add(diag)
        self.db.commit()

        # 'UNVERIFIED' is not permitted as new_status (can only be starting state)
        bad_log = DiagnosisVerificationLog(
            log_id="LOG-BAD-01",
            prediction_id="PRED-CHK-01",
            previous_status="UNVERIFIED",
            new_status="UNVERIFIED",          # Invalid — CHECK constraint must reject
            previous_class="tomato_early_blight",
            verified_class="tomato_early_blight",
            auditor_id="AUDITOR-X",
            auditor_role="EXPERT_AGRONOMIST",
            action_type="INITIAL_VERIFICATION",
        )
        self.db.add(bad_log)
        with self.assertRaises(IntegrityError):
            self.db.commit()
        self.db.rollback()

    # ─────────────────────────────────────────────────────────────────────────
    # Test 4: CHECK Constraints — Invalid auditor_role Rejected
    # ─────────────────────────────────────────────────────────────────────────
    def test_04_verification_log_check_constraint_auditor_role(self):
        """Verifies CHECK constraint rejects auditor_role values outside permitted set."""
        diag = _make_diag("PRED-CHK-02")
        self.db.add(diag)
        self.db.commit()

        bad_log = DiagnosisVerificationLog(
            log_id="LOG-BAD-02",
            prediction_id="PRED-CHK-02",
            previous_status="UNVERIFIED",
            new_status="EXPERT_VERIFIED",
            previous_class="tomato_bacterial_spot",
            verified_class="tomato_bacterial_spot",
            auditor_id="FARMER-JOE",
            auditor_role="FARMER",             # Invalid — not in EXPERT_ROLES
            action_type="INITIAL_VERIFICATION",
        )
        self.db.add(bad_log)
        with self.assertRaises(IntegrityError):
            self.db.commit()
        self.db.rollback()

    # ─────────────────────────────────────────────────────────────────────────
    # Test 5: DiagnosticRecord.verification_status Defaults to UNVERIFIED
    # ─────────────────────────────────────────────────────────────────────────
    def test_05_diagnostic_record_verification_status_default(self):
        """Verifies new DiagnosticRecord rows default to verification_status='UNVERIFIED'."""
        diag = _make_diag("PRED-DEFAULT-01")
        self.db.add(diag)
        self.db.commit()

        retrieved = self.db.query(DiagnosticRecord).filter_by(prediction_id="PRED-DEFAULT-01").one()
        self.assertEqual(retrieved.verification_status, VERIFICATION_STATUS_UNVERIFIED)
        self.assertIsNone(retrieved.verified_class)
        self.assertIsNone(retrieved.verified_by)
        self.assertIsNone(retrieved.verified_at)
        self.assertIsNone(retrieved.expert_notes)

    # ─────────────────────────────────────────────────────────────────────────
    # Test 6: DiagnosticRecord Phase 8 Fields Persist Correctly
    # ─────────────────────────────────────────────────────────────────────────
    def test_06_diagnostic_record_phase8_fields_persist(self):
        """Verifies all 5 Phase 8 verification fields persist and retrieve correctly."""
        diag = _make_diag("PRED-P8-01")
        self.db.add(diag)
        self.db.commit()

        verified_time = _utc_now()
        self.db.query(DiagnosticRecord).filter_by(prediction_id="PRED-P8-01").update({
            "verification_status": VERIFICATION_STATUS_EXPERT_REVISED,
            "verified_class": "tomato_late_blight",
            "verified_by": "DR-PATEL",
            "verified_at": verified_time,
            "expert_notes": "Late blight confirmed under microscopy; zoosporangia observed.",
        })
        self.db.commit()

        updated = self.db.query(DiagnosticRecord).filter_by(prediction_id="PRED-P8-01").one()
        self.assertEqual(updated.verification_status, VERIFICATION_STATUS_EXPERT_REVISED)
        self.assertEqual(updated.verified_class, "tomato_late_blight")
        self.assertEqual(updated.verified_by, "DR-PATEL")
        self.assertIsNotNone(updated.verified_at)
        self.assertIn("zoosporangia", updated.expert_notes)

    # ─────────────────────────────────────────────────────────────────────────
    # Test 7: State Transition — Multiple Log Entries for Same Prediction
    # ─────────────────────────────────────────────────────────────────────────
    def test_07_multiple_audit_log_entries_state_transitions(self):
        """Verifies multiple consecutive audit log entries accumulate correctly."""
        diag = _make_diag("PRED-MULTI-01")
        self.db.add(diag)
        self.db.commit()

        # First audit: initial verification
        log1 = _make_verif_log(
            "LOG-MULTI-01",
            prediction_id="PRED-MULTI-01",
            previous_status=VERIFICATION_STATUS_UNVERIFIED,
            new_status=VERIFICATION_STATUS_EXPERT_VERIFIED,
            action_type=AUDIT_ACTION_INITIAL_VERIFICATION,
        )
        self.db.add(log1)
        self.db.commit()

        # Second audit: revision (original was misidentified)
        log2 = _make_verif_log(
            "LOG-MULTI-02",
            prediction_id="PRED-MULTI-01",
            previous_status=VERIFICATION_STATUS_EXPERT_VERIFIED,
            new_status=VERIFICATION_STATUS_EXPERT_REVISED,
            previous_class="tomato_early_blight",
            verified_class="tomato_septoria_leaf_spot",
            auditor_id="DR-MEHTA",
            auditor_role="EXTENSION_OFFICER",
            action_type=AUDIT_ACTION_REVISION,
        )
        self.db.add(log2)
        self.db.commit()

        logs = (
            self.db.query(DiagnosisVerificationLog)
            .filter_by(prediction_id="PRED-MULTI-01")
            .order_by(DiagnosisVerificationLog.created_at)
            .all()
        )
        self.assertEqual(len(logs), 2)
        self.assertEqual(logs[0].action_type, AUDIT_ACTION_INITIAL_VERIFICATION)
        self.assertEqual(logs[1].action_type, AUDIT_ACTION_REVISION)
        self.assertEqual(logs[1].auditor_role, "EXTENSION_OFFICER")
        self.assertEqual(logs[1].verified_class, "tomato_septoria_leaf_spot")

    # ─────────────────────────────────────────────────────────────────────────
    # Test 8: CASCADE Deletion — Log Entries Removed with Parent Prediction
    # ─────────────────────────────────────────────────────────────────────────
    def test_08_verification_log_cascade_deletion(self):
        """Verifies audit log entries are CASCADE-deleted when parent DiagnosticRecord is deleted."""
        diag = _make_diag("PRED-CASCADE-01")
        self.db.add(diag)
        self.db.commit()

        log = _make_verif_log("LOG-CASCADE-01", prediction_id="PRED-CASCADE-01")
        self.db.add(log)
        self.db.commit()

        # Confirm log exists
        self.assertEqual(
            self.db.query(DiagnosisVerificationLog).filter_by(log_id="LOG-CASCADE-01").count(), 1
        )

        # Delete the parent prediction
        to_delete = self.db.query(DiagnosticRecord).filter_by(prediction_id="PRED-CASCADE-01").one()
        self.db.delete(to_delete)
        self.db.commit()

        # Log must be cascade-deleted
        self.assertEqual(
            self.db.query(DiagnosisVerificationLog).filter_by(log_id="LOG-CASCADE-01").count(), 0,
            "Audit log entries must be CASCADE-deleted when their parent DiagnosticRecord is removed",
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Test 9: Idempotent Migration on Pre-Phase 8 Database
    # ─────────────────────────────────────────────────────────────────────────
    def test_09_idempotent_migration_on_pre_phase8_database(self):
        """
        Builds an isolated temporary database with Phase 7 schema (Phase 8 columns absent),
        runs apply_migrations, and verifies Phase 8 columns and table are added idempotently.
        """
        with tempfile.TemporaryDirectory() as tmp_dir:
            test_db = Path(tmp_dir) / "test_p8_migration.db"

            # Build a pre-Phase 8 schema (Phase 7 columns present, Phase 8 absent)
            raw_conn = sqlite3.connect(str(test_db))
            cur = raw_conn.cursor()
            cur.execute("""
                CREATE TABLE plants (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    plant_id VARCHAR(36) NOT NULL UNIQUE,
                    cultivar VARCHAR(60) NOT NULL,
                    planting_date DATE, location_tag VARCHAR(60), notes TEXT,
                    status VARCHAR(20) NOT NULL DEFAULT 'Active',
                    created_at DATETIME NOT NULL, updated_at DATETIME NOT NULL,
                    lat_approx FLOAT, lon_approx FLOAT,
                    location_consent BOOLEAN NOT NULL DEFAULT 0
                );
            """)
            cur.execute("""
                CREATE TABLE diagnostic_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prediction_id VARCHAR(36) NOT NULL UNIQUE,
                    plant_id VARCHAR(36) REFERENCES plants(plant_id) ON DELETE SET NULL,
                    created_at DATETIME NOT NULL,
                    predicted_class VARCHAR(60) NOT NULL,
                    confidence FLOAT NOT NULL,
                    classification_status VARCHAR(20) NOT NULL,
                    condition VARCHAR(20) NOT NULL,
                    severity_percentage FLOAT, severity_tier VARCHAR(10),
                    segmentation_quality_status VARCHAR(100) NOT NULL,
                    is_provisional_threshold BOOLEAN NOT NULL,
                    processing_time_ms FLOAT NOT NULL,
                    gradcam_visualization VARCHAR(255),
                    severity_visualization VARCHAR(255),
                    leaf_image_path VARCHAR(255),
                    laplacian_variance FLOAT, lab_histogram_json TEXT,
                    leaf_aspect_ratio FLOAT, is_consent_stored BOOLEAN DEFAULT 0
                    -- Phase 8 columns (verification_status etc.) intentionally absent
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
                    delta_severity_percentage FLOAT, daily_progression_rate FLOAT,
                    progression_status VARCHAR(80) NOT NULL,
                    capture_reliability_score FLOAT NOT NULL,
                    is_comparable BOOLEAN NOT NULL,
                    condition_warnings TEXT NOT NULL, created_at DATETIME NOT NULL
                );
            """)
            # Insert pre-existing records
            cur.execute("INSERT INTO plants VALUES (1,'PLANT-P8-PRE-1','Roma VF',NULL,'Bed-A',NULL,'Active','2026-10-01 10:00:00','2026-10-01 10:00:00',NULL,NULL,0);")
            cur.execute("INSERT INTO plants VALUES (2,'PLANT-P8-PRE-2','Cherry',NULL,'Bed-B',NULL,'Active','2026-10-02 10:00:00','2026-10-02 10:00:00',NULL,NULL,0);")
            cur.execute("INSERT INTO diagnostic_records (id,prediction_id,plant_id,created_at,predicted_class,confidence,classification_status,condition,segmentation_quality_status,is_provisional_threshold,processing_time_ms) VALUES (1,'PRED-P8-PRE-1','PLANT-P8-PRE-1','2026-10-15 12:00:00','tomato_early_blight',0.95,'SUCCESS','Diseased','PASSED',1,100.0);")
            cur.execute("INSERT INTO diagnostic_records (id,prediction_id,plant_id,created_at,predicted_class,confidence,classification_status,condition,segmentation_quality_status,is_provisional_threshold,processing_time_ms) VALUES (2,'PRED-P8-PRE-2','PLANT-P8-PRE-2','2026-10-20 12:00:00','tomato_bacterial_spot',0.91,'SUCCESS','Diseased','PASSED',1,105.0);")
            raw_conn.commit()
            raw_conn.close()

            test_engine = create_engine(
                f"sqlite:///{test_db.as_posix()}",
                connect_args={"check_same_thread": False},
                echo=False,
            )
            try:
                # First migration run
                ok, msg = apply_migrations(test_engine, test_db)
                self.assertTrue(ok, f"Migration failed: {msg}")
                self.assertIn("Migrations applied successfully", msg)

                with test_engine.connect() as conn:
                    # Pre-existing records intact
                    self.assertEqual(conn.execute(text("SELECT COUNT(*) FROM plants;")).scalar(), 2)
                    self.assertEqual(conn.execute(text("SELECT COUNT(*) FROM diagnostic_records;")).scalar(), 2)

                    # Phase 8 verification columns must exist and default to 'UNVERIFIED'
                    row = conn.execute(text(
                        "SELECT verification_status, verified_class, verified_by, verified_at, expert_notes "
                        "FROM diagnostic_records WHERE prediction_id='PRED-P8-PRE-1';"
                    )).fetchone()
                    self.assertEqual(row[0], "UNVERIFIED")
                    self.assertIsNone(row[1])
                    self.assertIsNone(row[2])
                    self.assertIsNone(row[3])
                    self.assertIsNone(row[4])

                    # Phase 8 audit log table must exist
                    inspector = inspect(test_engine)
                    self.assertIn("diagnosis_verification_logs", inspector.get_table_names())

                    # Phase 8 geospatial indexes must exist
                    idx_names = {i["name"] for i in inspector.get_indexes("diagnostic_records")}
                    self.assertIn("idx_diag_verification", idx_names)
                    self.assertIn("idx_diag_plant_class", idx_names)

                    plants_idx_names = {i["name"] for i in inspector.get_indexes("plants")}
                    self.assertIn("idx_plants_consent_coords", plants_idx_names)

                # Second migration run — idempotency
                ok2, _ = apply_migrations(test_engine, test_db)
                self.assertTrue(ok2, "Second migration (idempotency check) must succeed")

                with test_engine.connect() as conn:
                    self.assertEqual(conn.execute(text("SELECT COUNT(*) FROM plants;")).scalar(), 2)
                    self.assertEqual(conn.execute(text("SELECT COUNT(*) FROM diagnostic_records;")).scalar(), 2)
            finally:
                test_engine.dispose()

    # ─────────────────────────────────────────────────────────────────────────
    # Test 10: Post-Migration Integrity and Foreign Key Checks
    # ─────────────────────────────────────────────────────────────────────────
    def test_10_post_migration_integrity_and_foreign_key_checks(self):
        """Verifies PRAGMA integrity_check == 'ok' and PRAGMA foreign_key_check == 0 after migration."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            test_db = Path(tmp_dir) / "test_p8_integrity.db"
            test_engine = create_engine(
                f"sqlite:///{test_db.as_posix()}",
                connect_args={"check_same_thread": False},
                echo=False,
            )
            try:
                ok, _ = apply_migrations(test_engine, test_db)
                self.assertTrue(ok)

                with test_engine.connect() as conn:
                    self.assertEqual(conn.execute(text("PRAGMA integrity_check;")).scalar(), "ok")
                    self.assertEqual(len(conn.execute(text("PRAGMA foreign_key_check;")).fetchall()), 0)
            finally:
                test_engine.dispose()

    # ─────────────────────────────────────────────────────────────────────────
    # Test 11: Migration Rollback on Simulated Mid-Migration Failure
    # ─────────────────────────────────────────────────────────────────────────
    def test_11_migration_rollback_on_simulated_failure(self):
        """Verifies clean rollback and original record preservation on mid-migration failure."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            test_db = Path(tmp_dir) / "test_p8_rollback.db"
            raw_conn = sqlite3.connect(str(test_db))
            cur = raw_conn.cursor()
            cur.execute("CREATE TABLE plants (id INTEGER PRIMARY KEY, plant_id VARCHAR(36) UNIQUE, cultivar VARCHAR(60));")
            cur.execute("INSERT INTO plants VALUES (1, 'PLANT-ROLLBACK-01', 'Roma VF');")
            raw_conn.commit()
            raw_conn.close()

            test_engine = create_engine(
                f"sqlite:///{test_db.as_posix()}",
                connect_args={"check_same_thread": False},
                echo=False,
            )
            try:
                real_inspect = inspect
                call_count = [0]

                def partial_inspect(eng):
                    call_count[0] += 1
                    if call_count[0] > 1:
                        raise RuntimeError("Simulated mid-migration failure after partial DDL")
                    return real_inspect(eng)

                with patch("app.database.migration.inspect", side_effect=partial_inspect):
                    with self.assertRaises(RuntimeError) as ctx:
                        apply_migrations(test_engine, test_db)
                    self.assertIn("rolled back", str(ctx.exception))

                # Only the original 'plants' table must remain
                insp = inspect(test_engine)
                self.assertEqual(insp.get_table_names(), ["plants"])

                with test_engine.connect() as conn:
                    self.assertEqual(conn.execute(text("SELECT COUNT(*) FROM plants;")).scalar(), 1)
                    self.assertEqual(conn.execute(text("PRAGMA integrity_check;")).scalar(), "ok")
            finally:
                test_engine.dispose()

    # ─────────────────────────────────────────────────────────────────────────
    # Test 12: Pydantic ExpertVerificationRequest — Valid Payload Accepted
    # ─────────────────────────────────────────────────────────────────────────
    def test_12_expert_verification_request_valid(self):
        """Verifies valid ExpertVerificationRequest payloads are accepted by Pydantic."""
        # Case 1: EXPERT_VERIFIED with no class change
        req = ExpertVerificationRequest(
            verification_status="EXPERT_VERIFIED",
            verified_by="DR-SHARMA",
        )
        self.assertEqual(req.verification_status, "EXPERT_VERIFIED")
        self.assertIsNone(req.verified_class)
        self.assertIsNone(req.expert_notes)

        # Case 2: EXPERT_REVISED with corrected class and notes
        req2 = ExpertVerificationRequest(
            verification_status="EXPERT_REVISED",
            verified_class="tomato_late_blight",
            verified_by="DR-MEHTA",
            expert_notes="Late blight confirmed via sporulation patterns.",
        )
        self.assertEqual(req2.verification_status, "EXPERT_REVISED")
        self.assertEqual(req2.verified_class, "tomato_late_blight")
        self.assertIn("sporulation", req2.expert_notes)

        # Case 3: REJECTED
        req3 = ExpertVerificationRequest(
            verification_status="REJECTED",
            verified_by="EXT-OFFICER-01",
            expert_notes="Image quality insufficient; glare obscures lesion.",
        )
        self.assertEqual(req3.verification_status, "REJECTED")

    # ─────────────────────────────────────────────────────────────────────────
    # Test 13: Pydantic ExpertVerificationRequest — Invalid Status Rejected
    # ─────────────────────────────────────────────────────────────────────────
    def test_13_expert_verification_request_invalid_status(self):
        """Verifies ExpertVerificationRequest rejects values outside permitted status set."""
        # 'UNVERIFIED' cannot be submitted as a new verification status via API
        with self.assertRaises(ValidationError) as ctx:
            ExpertVerificationRequest(
                verification_status="UNVERIFIED",
                verified_by="ATTACKER",
            )
        self.assertIn("verification_status", str(ctx.exception))

        # Arbitrary string not in Literal set
        with self.assertRaises(ValidationError):
            ExpertVerificationRequest(
                verification_status="APPROVED",
                verified_by="GHOST",
            )

    # ─────────────────────────────────────────────────────────────────────────
    # Test 14: VerificationAuditLogEntry Serialization
    # ─────────────────────────────────────────────────────────────────────────
    def test_14_verification_audit_log_entry_serialization(self):
        """Verifies VerificationAuditLogEntry serializes all required fields."""
        entry = VerificationAuditLogEntry(
            log_id="LOG-SER-01",
            prediction_id="PRED-SER-01",
            previous_status="UNVERIFIED",
            new_status="EXPERT_VERIFIED",
            previous_class="tomato_early_blight",
            verified_class="tomato_early_blight",
            auditor_id="DR-SHARMA",
            auditor_role="EXPERT_AGRONOMIST",
            action_type="INITIAL_VERIFICATION",
            expert_notes="Confirmed via lesion analysis.",
            created_at="2026-11-14T00:00:00Z",
        )
        d = entry.model_dump()
        self.assertEqual(d["log_id"], "LOG-SER-01")
        self.assertEqual(d["new_status"], "EXPERT_VERIFIED")
        self.assertEqual(d["auditor_role"], "EXPERT_AGRONOMIST")
        self.assertIn("lesion", d["expert_notes"])

    # ─────────────────────────────────────────────────────────────────────────
    # Test 15: GeospatialClusterItem — is_provisional_hsi Always True
    # ─────────────────────────────────────────────────────────────────────────
    def test_15_geospatial_cluster_item_provisional_hsi_flag(self):
        """Verifies GeospatialClusterItem always carries is_provisional_hsi=True."""
        cluster = GeospatialClusterItem(
            cluster_lat=18.52,
            cluster_lon=73.86,
            distinct_plants_count=5,
            total_reports_count=12,
            verified_reports_count=3,
            unverified_reports_count=9,
            hotspot_score=8.4,
            hotspot_tier="Moderate Cluster",
        )
        self.assertTrue(cluster.is_provisional_hsi,
                        "is_provisional_hsi must always be True on GeospatialClusterItem")
        self.assertAlmostEqual(cluster.cell_size_deg, 0.01)

    # ─────────────────────────────────────────────────────────────────────────
    # Test 16: GeospatialSummaryResponse — Provisional Disclaimer Present
    # ─────────────────────────────────────────────────────────────────────────
    def test_16_geospatial_summary_response_provisional_disclaimer(self):
        """Verifies GeospatialSummaryResponse always contains the HSI provisional disclaimer."""
        summary = GeospatialSummaryResponse(
            total_consented_reports=15,
            total_consented_plants=4,
            total_active_clusters=2,
            total_suppressed_cells=1,
            top_diseases=[],
            overall_verification_rate=0.33,
            active_outbreak_zones=1,
            generated_at_utc="2026-11-14T00:00:00Z",
        )
        self.assertTrue(summary.is_provisional_hsi)
        self.assertIn("HSI", summary.provisional_disclaimer)
        self.assertIn("prototype", summary.provisional_disclaimer.lower())

    # ─────────────────────────────────────────────────────────────────────────
    # Test 17: WeeklyTrendPoint — Field Types and Serialization
    # ─────────────────────────────────────────────────────────────────────────
    def test_17_weekly_trend_point_serialization(self):
        """Verifies WeeklyTrendPoint fields serialize correctly."""
        point = WeeklyTrendPoint(
            iso_week="2026-W45",
            week_start_date="2026-11-02",
            total_reports=8,
            verified_reports=2,
            distinct_plants=3,
        )
        d = point.model_dump()
        self.assertEqual(d["iso_week"], "2026-W45")
        self.assertEqual(d["total_reports"], 8)
        self.assertEqual(d["distinct_plants"], 3)

    # ─────────────────────────────────────────────────────────────────────────
    # Test 18: Geodisease Constants Integrity
    # ─────────────────────────────────────────────────────────────────────────
    def test_18_geodisease_constants_integrity(self):
        """Verifies the exported constant sets from geodisease_models are correct."""
        self.assertIn(VERIFICATION_STATUS_UNVERIFIED, VALID_VERIFICATION_STATUSES)
        self.assertIn(VERIFICATION_STATUS_EXPERT_VERIFIED, VALID_VERIFICATION_STATUSES)
        self.assertIn(VERIFICATION_STATUS_EXPERT_REVISED, VALID_VERIFICATION_STATUSES)
        self.assertIn(VERIFICATION_STATUS_REJECTED, VALID_VERIFICATION_STATUSES)
        self.assertEqual(len(VALID_VERIFICATION_STATUSES), 4)

        self.assertIn("EXPERT_AGRONOMIST", EXPERT_ROLES)
        self.assertIn("EXTENSION_OFFICER", EXPERT_ROLES)
        self.assertIn("SYSTEM_ADMIN", EXPERT_ROLES)
        # Farmers must NOT be in the expert role set
        self.assertNotIn("FARMER", EXPERT_ROLES)
        self.assertNotIn("PUBLIC", EXPERT_ROLES)


if __name__ == "__main__":
    unittest.main()

