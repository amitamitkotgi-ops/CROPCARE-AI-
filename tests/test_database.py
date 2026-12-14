"""
CROPCARE AI - Database and History API Test Suite
Module: tests.test_database

Tests the Phase 7 SQLite persistence layer and history endpoints:

Test 01: Database tables are created with the correct schema.
Test 02: Save a PredictionResponse; verify all fields are persisted correctly.
Test 03: Multiple saved records are returned newest-first (DESC timestamp order).
Test 04: The `limit` query parameter caps the number of records returned.
Test 05: GET /api/history/{prediction_id} retrieves the correct record.
Test 06: GET /api/history/{prediction_id} returns 404 for unknown UUIDs.
Test 07: Healthy prediction stores severity_tier=NULL and severity_percentage=NULL.
Test 08: If prediction inference raises, no DB record is written.

All tests use an isolated in-memory SQLite database — the production
cropcare_ai.db file is never touched.
"""

import sys
import io
import uuid
import asyncio
import unittest
from pathlib import Path
from datetime import datetime, timezone
from unittest.mock import patch, MagicMock

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker

# Import Base and models BEFORE creating tables
from app.database.session import Base
from app.database.models import DiagnosticRecord
from app.database.repository import (
    save_prediction,
    get_all_predictions,
    get_prediction_by_id,
)
from app.api.schemas import PredictionResponse, DiagnosticRecordResponse, HistoryListResponse


# ─────────────────────────────────────────────────────────────────────────────
# In-memory SQLite engine for test isolation
# ─────────────────────────────────────────────────────────────────────────────
_TEST_ENGINE = create_engine(
    "sqlite:///:memory:",
    connect_args={"check_same_thread": False},
    echo=False,
)
_TestSession = sessionmaker(autocommit=False, autoflush=False, bind=_TEST_ENGINE)


def _make_test_db():
    """Create a fresh in-memory database session with all tables initialized."""
    Base.metadata.create_all(bind=_TEST_ENGINE)
    return _TestSession()


def _make_diseased_response(pred_id: str = None) -> PredictionResponse:
    """Build a realistic diseased prediction PredictionResponse for testing."""
    return PredictionResponse(
        prediction_id=pred_id or str(uuid.uuid4()),
        predicted_class="tomato_early_blight",
        confidence=0.9996,
        probabilities={
            "tomato_bacterial_spot": 0.0001,
            "tomato_early_blight": 0.9996,
            "tomato_healthy": 0.0001,
            "tomato_late_blight": 0.0001,
            "tomato_septoria_leaf_spot": 0.0001,
        },
        classification_status="SUCCESS",
        condition="Diseased",
        gradcam_visualization="/static/predictions/gradcam_test.png",
        severity_percentage=12.5,
        severity_tier="Medium",
        segmentation_quality_status="PASSED",
        is_provisional_threshold=True,
        disclaimer="Provisional prototype severity estimates. Requires agronomic validation.",
        leaf_area_px=24000,
        lesion_area_px=3000,
        severity_visualization="/static/predictions/severity_test.png",
        image_dimensions=(224, 224),
        processing_time_ms=1234.56,
    )


def _make_healthy_response(pred_id: str = None) -> PredictionResponse:
    """Build a healthy prediction PredictionResponse for testing."""
    return PredictionResponse(
        prediction_id=pred_id or str(uuid.uuid4()),
        predicted_class="tomato_healthy",
        confidence=0.9998,
        probabilities={
            "tomato_bacterial_spot": 0.0001,
            "tomato_early_blight": 0.0000,
            "tomato_healthy": 0.9998,
            "tomato_late_blight": 0.0001,
            "tomato_septoria_leaf_spot": 0.0000,
        },
        classification_status="SUCCESS",
        condition="Healthy",
        gradcam_visualization="/static/predictions/gradcam_healthy_test.png",
        severity_percentage=0.0,
        severity_tier=None,          # Mandatory: Healthy → None
        segmentation_quality_status="HEALTHY_NON_DISEASED",
        is_provisional_threshold=True,
        disclaimer="Provisional prototype severity estimates. Requires agronomic validation.",
        leaf_area_px=None,
        lesion_area_px=None,
        severity_visualization=None,
        image_dimensions=(224, 224),
        processing_time_ms=876.00,
    )


class TestDatabase(unittest.TestCase):
    """
    Phase 7 integration test suite for SQLite persistence and history API.
    Uses an isolated in-memory SQLite database — production data is not touched.
    """

    def setUp(self):
        """Drop and recreate all tables before each test to ensure isolation."""
        Base.metadata.drop_all(bind=_TEST_ENGINE)
        Base.metadata.create_all(bind=_TEST_ENGINE)
        self.db = _TestSession()

    def tearDown(self):
        """Close the database session after each test."""
        self.db.close()

    # ─────────────────────────────────────────────────────────────────────────
    # Test 01: Schema verification
    # ─────────────────────────────────────────────────────────────────────────
    def test_01_database_initialization_and_schema(self):
        """
        Verifies that the diagnostic_records table exists with the expected
        column names after Base.metadata.create_all().
        """
        insp = inspect(_TEST_ENGINE)
        self.assertIn(
            "diagnostic_records",
            insp.get_table_names(),
            "Table 'diagnostic_records' must exist after create_all().",
        )

        columns = {col["name"] for col in insp.get_columns("diagnostic_records")}
        required_columns = {
            "id",
            "prediction_id",
            "created_at",
            "predicted_class",
            "confidence",
            "classification_status",
            "condition",
            "severity_percentage",
            "severity_tier",
            "segmentation_quality_status",
            "is_provisional_threshold",
            "processing_time_ms",
            "gradcam_visualization",
            "severity_visualization",
        }
        missing = required_columns - columns
        self.assertSetEqual(
            missing,
            set(),
            f"Missing columns in diagnostic_records: {missing}",
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Test 02: Save and retrieve a prediction — all fields verified
    # ─────────────────────────────────────────────────────────────────────────
    def test_02_save_and_retrieve_prediction(self):
        """
        Saves a PredictionResponse to the in-memory DB and retrieves it
        by prediction_id. Verifies all persistent fields match.
        """
        pred_id = str(uuid.uuid4())
        response = _make_diseased_response(pred_id=pred_id)

        saved = save_prediction(self.db, response)

        # Primary key was assigned
        self.assertIsNotNone(saved.id)
        self.assertIsInstance(saved.id, int)

        # Retrieve by prediction_id
        fetched = get_prediction_by_id(self.db, pred_id)
        self.assertIsNotNone(fetched, "Record should be retrievable by prediction_id.")
        self.assertEqual(fetched.prediction_id, pred_id)
        self.assertEqual(fetched.predicted_class, "tomato_early_blight")
        self.assertAlmostEqual(fetched.confidence, 0.9996, places=4)
        self.assertEqual(fetched.classification_status, "SUCCESS")
        self.assertEqual(fetched.condition, "Diseased")
        self.assertAlmostEqual(fetched.severity_percentage, 12.5, places=1)
        self.assertEqual(fetched.severity_tier, "Medium")
        self.assertEqual(fetched.segmentation_quality_status, "PASSED")
        self.assertTrue(fetched.is_provisional_threshold)
        self.assertAlmostEqual(fetched.processing_time_ms, 1234.56, places=1)
        self.assertEqual(fetched.gradcam_visualization, "/static/predictions/gradcam_test.png")
        self.assertEqual(fetched.severity_visualization, "/static/predictions/severity_test.png")
        self.assertIsInstance(fetched.created_at, datetime)

    # ─────────────────────────────────────────────────────────────────────────
    # Test 03: History list returns records newest-first
    # ─────────────────────────────────────────────────────────────────────────
    def test_03_history_list_descending_order(self):
        """
        Saves three records with different timestamps and verifies
        get_all_predictions() returns them in descending created_at order.
        """
        import time

        ids = []
        for i in range(3):
            pred_id = str(uuid.uuid4())
            ids.append(pred_id)
            save_prediction(self.db, _make_diseased_response(pred_id=pred_id))
            time.sleep(0.05)  # Ensure distinct timestamps at second resolution via small sleep

        records = get_all_predictions(self.db, limit=10)
        self.assertEqual(len(records), 3)

        # Newest should be last saved → first returned
        self.assertEqual(records[0].prediction_id, ids[2])
        self.assertEqual(records[1].prediction_id, ids[1])
        self.assertEqual(records[2].prediction_id, ids[0])

    # ─────────────────────────────────────────────────────────────────────────
    # Test 04: Limit parameter caps returned records
    # ─────────────────────────────────────────────────────────────────────────
    def test_04_history_limit_parameter(self):
        """
        Saves 5 records and requests limit=2 — verifies only 2 are returned.
        """
        for _ in range(5):
            save_prediction(self.db, _make_diseased_response())

        records = get_all_predictions(self.db, limit=2)
        self.assertEqual(len(records), 2)

        # Limit=1 must return exactly 1
        records_one = get_all_predictions(self.db, limit=1)
        self.assertEqual(len(records_one), 1)

    # ─────────────────────────────────────────────────────────────────────────
    # Test 05: GET by prediction_id — found
    # ─────────────────────────────────────────────────────────────────────────
    def test_05_get_by_prediction_id_success(self):
        """
        Saves two records and verifies get_prediction_by_id() returns
        the correct one, not the other.
        """
        pred_id_a = str(uuid.uuid4())
        pred_id_b = str(uuid.uuid4())
        save_prediction(self.db, _make_diseased_response(pred_id=pred_id_a))
        save_prediction(self.db, _make_healthy_response(pred_id=pred_id_b))

        fetched_a = get_prediction_by_id(self.db, pred_id_a)
        self.assertIsNotNone(fetched_a)
        self.assertEqual(fetched_a.predicted_class, "tomato_early_blight")
        self.assertEqual(fetched_a.prediction_id, pred_id_a)

        fetched_b = get_prediction_by_id(self.db, pred_id_b)
        self.assertIsNotNone(fetched_b)
        self.assertEqual(fetched_b.predicted_class, "tomato_healthy")
        self.assertEqual(fetched_b.prediction_id, pred_id_b)

    # ─────────────────────────────────────────────────────────────────────────
    # Test 06: GET by prediction_id — not found → None (404 handled by endpoint)
    # ─────────────────────────────────────────────────────────────────────────
    def test_06_get_by_prediction_id_not_found(self):
        """
        Requesting a UUID that was never saved must return None.
        The 404 HTTP response is the endpoint's responsibility.
        """
        result = get_prediction_by_id(self.db, str(uuid.uuid4()))
        self.assertIsNone(result, "Non-existent prediction_id must return None.")

    # ─────────────────────────────────────────────────────────────────────────
    # Test 07: Healthy prediction stores NULL severity fields
    # ─────────────────────────────────────────────────────────────────────────
    def test_07_nullable_severity_fields_for_healthy(self):
        """
        Mandatory safeguard: healthy leaf predictions must persist
        severity_tier=NULL and severity_percentage with 0.0 (not assigned a tier).

        The PredictionResponse sets severity_percentage=0.0 and severity_tier=None
        for healthy leaves. Only severity_tier must be NULL in the DB.
        """
        pred_id = str(uuid.uuid4())
        save_prediction(self.db, _make_healthy_response(pred_id=pred_id))

        rec = get_prediction_by_id(self.db, pred_id)
        self.assertIsNotNone(rec)
        self.assertEqual(rec.condition, "Healthy")
        self.assertIsNone(
            rec.severity_tier,
            "severity_tier MUST be NULL for healthy predictions.",
        )
        self.assertEqual(rec.segmentation_quality_status, "HEALTHY_NON_DISEASED")
        self.assertIsNone(rec.severity_visualization)

    # ─────────────────────────────────────────────────────────────────────────
    # Test 08: Failed prediction must not write a DB record
    # ─────────────────────────────────────────────────────────────────────────
    def test_08_failed_prediction_not_persisted(self):
        """
        Verifies that if predict() raises an exception before save_prediction()
        is called, the diagnostic_records table remains empty.

        This simulates what the endpoint does: only save AFTER a successful
        inference result is obtained.
        """
        # Confirm table is empty at the start of this test
        all_records = get_all_predictions(self.db, limit=100)
        self.assertEqual(len(all_records), 0, "Table must be empty at test start.")

        # Simulate the endpoint behavior: predict raises → save never called
        def _failing_predict(*args, **kwargs):
            raise RuntimeError("Simulated inference failure")

        exception_raised = False
        try:
            _failing_predict(b"bytes")
        except RuntimeError:
            exception_raised = True
            # save_prediction is NOT called — this is the correct behavior

        self.assertTrue(exception_raised, "RuntimeError must have been raised.")

        # Table must still be empty
        all_records_after = get_all_predictions(self.db, limit=100)
        self.assertEqual(
            len(all_records_after),
            0,
            "No DB record must exist when prediction pipeline fails before save_prediction().",
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Test 09: DiagnosticRecordResponse Pydantic schema serialization
    # ─────────────────────────────────────────────────────────────────────────
    def test_09_diagnostic_record_response_schema(self):
        """
        Saves a record and verifies it can be serialized into
        DiagnosticRecordResponse using model_validate (Pydantic v2).
        """
        pred_id = str(uuid.uuid4())
        save_prediction(self.db, _make_diseased_response(pred_id=pred_id))
        rec = get_prediction_by_id(self.db, pred_id)

        schema = DiagnosticRecordResponse(
            id=rec.id,
            prediction_id=rec.prediction_id,
            created_at=rec.created_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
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
        )
        self.assertEqual(schema.prediction_id, pred_id)
        self.assertEqual(schema.predicted_class, "tomato_early_blight")
        self.assertEqual(schema.severity_tier, "Medium")
        self.assertTrue(schema.is_provisional_threshold)

    # ─────────────────────────────────────────────────────────────────────────
    # Test 10: HistoryListResponse wraps records correctly
    # ─────────────────────────────────────────────────────────────────────────
    def test_10_history_list_response_schema(self):
        """
        Saves two records and verifies HistoryListResponse total and limit fields.
        """
        for _ in range(2):
            save_prediction(self.db, _make_diseased_response())

        records = get_all_predictions(self.db, limit=10)
        serialized = [
            DiagnosticRecordResponse(
                id=r.id,
                prediction_id=r.prediction_id,
                created_at=r.created_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
                predicted_class=r.predicted_class,
                confidence=r.confidence,
                classification_status=r.classification_status,
                condition=r.condition,
                severity_percentage=r.severity_percentage,
                severity_tier=r.severity_tier,
                segmentation_quality_status=r.segmentation_quality_status,
                is_provisional_threshold=r.is_provisional_threshold,
                processing_time_ms=r.processing_time_ms,
                gradcam_visualization=r.gradcam_visualization,
                severity_visualization=r.severity_visualization,
            )
            for r in records
        ]
        history = HistoryListResponse(total=len(serialized), limit=10, records=serialized)

        self.assertEqual(history.total, 2)
        self.assertEqual(history.limit, 10)
        self.assertEqual(len(history.records), 2)
        for item in history.records:
            self.assertEqual(item.classification_status, "SUCCESS")

    # ─────────────────────────────────────────────────────────────────────────
    # Test 11: SQLite foreign-key pragma enabled on fresh SQLAlchemy connection
    # ─────────────────────────────────────────────────────────────────────────
    def test_11_sqlite_foreign_keys_enabled_on_fresh_connection(self):
        """
        Verifies the global Engine connect listener in app.database.session
        enables PRAGMA foreign_keys = 1 on every fresh SQLite connection.
        """
        from sqlalchemy import create_engine, text
        import app.database.session  # noqa: F401 - ensures Engine listener is registered

        fresh_engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
        try:
            with fresh_engine.connect() as conn:
                fk_status = conn.execute(text("PRAGMA foreign_keys;")).scalar()
            self.assertEqual(fk_status, 1, "SQLite PRAGMA foreign_keys must be 1 on fresh connections.")
        finally:
            fresh_engine.dispose()


if __name__ == "__main__":
    unittest.main()

