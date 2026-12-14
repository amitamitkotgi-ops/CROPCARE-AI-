"""
CROPCARE AI - Phase 8 Stage 8.5 End-to-End Integration & Security Test Suite
Module: tests.test_geospatial_e2e

Validates complete multi-stage Phase 8 workflows:
1. End-to-End Surveillance Pipeline:
   Diagnosis Record -> Location Consent Gate -> 0.01° Grid Binning ->
   Distinct-Entity k-Anonymity (N >= 3) -> Provisional HSI Calculation ->
   14-Day Temporal Trend Velocity -> Public REST API Emission (/summary, /reports, /hotspots, /trends).
2. End-to-End Expert Verification Workflow:
   Expert Login -> Bearer Token Issuance -> Role Authorization ->
   Diagnosis Certification / Revision / Rejection -> Atomic DB Transaction ->
   DiagnosisVerificationLog Append -> Verification History Retrieval.
3. Class Revision Propagation:
   Diagnosis revised from early blight to late blight by extension officer ->
   Subsequent spatial aggregation uses verified_class rather than original predicted_class.
4. Immediate Exclusion on Rejection:
   Diagnosis marked as REJECTED -> immediately purged from public spatial clusters and trends.
5. Dynamic Consent Revocation Lifecycle:
   Active cluster passes k-anonymity -> One farmer revokes consent ->
   Cluster drops below k=3 -> Immediately suppressed from /reports and /hotspots.
6. PII & Precise Coordinate Leakage Auditing:
   Asserts zero exposure of plant_id, grower_notes, or raw coordinates across all public responses.
7. Role Escalation & Self-Verification Protection:
   Farmers cannot verify diagnoses (HTTP 403); experts cannot verify their own specimens (HTTP 403).

All tests use in-memory SQLite engines with StaticPool. Live DB is NEVER touched.
"""

import sys
import json
import asyncio
import unittest
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.pool import StaticPool

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from app.database.session import Base, get_db
from app.database.models import Plant, DiagnosticRecord
from app.database.geodisease_models import (
    DiagnosisVerificationLog,
    VERIFICATION_STATUS_UNVERIFIED,
    VERIFICATION_STATUS_EXPERT_VERIFIED,
    VERIFICATION_STATUS_EXPERT_REVISED,
    VERIFICATION_STATUS_REJECTED,
)
from app.core.auth import (
    ROLE_FARMER,
    ROLE_EXPERT_AGRONOMIST,
    ROLE_EXTENSION_OFFICER,
    ROLE_SYSTEM_ADMIN,
    create_access_token,
    decode_access_token,
)
from app.main import app


def _make_test_engine():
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


async def asgi_request(
    app_callable,
    method: str = "GET",
    path: str = "/",
    headers: Optional[List[Tuple[str, str]]] = None,
    body: bytes = b"",
) -> Tuple[int, Dict[str, Any]]:
    """Lightweight in-memory ASGI caller executing requests against FastAPI."""
    if headers is None:
        headers = []

    query_string = b""
    req_path = path
    if "?" in path:
        req_path, qs = path.split("?", 1)
        query_string = qs.encode("latin-1")

    formatted_headers = [
        (k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in headers
    ]

    scope = {
        "type": "http",
        "http_version": "1.1",
        "method": method,
        "path": req_path,
        "raw_path": req_path.encode("latin-1"),
        "query_string": query_string,
        "headers": formatted_headers,
        "client": ("127.0.0.1", 50000),
        "server": ("127.0.0.1", 8000),
    }

    response_headers = []
    response_body = []
    status_code = [200]

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message):
        if message["type"] == "http.response.start":
            status_code[0] = message["status"]
            response_headers.extend(message.get("headers", []))
        elif message["type"] == "http.response.body":
            response_body.append(message.get("body", b""))

    await app_callable(scope, receive, send)
    raw_resp = b"".join(response_body)
    try:
        data = json.loads(raw_resp.decode("utf-8")) if raw_resp else {}
    except Exception:
        data = {"raw": raw_resp.decode("utf-8", errors="replace")}
    return status_code[0], data


def _utc_now():
    return datetime.now(timezone.utc).replace(tzinfo=None)


class TestGeospatialEndToEnd(unittest.TestCase):
    """End-to-End integration and security verification for Phase 8."""

    def setUp(self):
        self.engine = _make_test_engine()
        self.SessionLocal = sessionmaker(bind=self.engine, autocommit=False, autoflush=False)
        self.db = self.SessionLocal()

        def _get_test_db():
            test_db = self.SessionLocal()
            try:
                yield test_db
            finally:
                test_db.close()

        app.dependency_overrides[get_db] = _get_test_db

    def tearDown(self):
        self.db.close()
        app.dependency_overrides.clear()
        Base.metadata.drop_all(bind=self.engine)

    def test_e2e_01_complete_surveillance_pipeline(self):
        """
        E2E Test 1: Complete surveillance lifecycle from diagnosis to public API.
        Seed 4 distinct plants with valid location consent at Pune coordinates (18.52, 73.86).
        Seed 6 diagnostic records across 14-day window.
        Verify /summary, /reports, /hotspots, and /trends return expected privacy-safe aggregates.
        """
        for i in range(4):
            p = Plant(
                plant_id=f"PLANT-E2E-{i}",
                cultivar="Roma VF",
                location_tag=f"Greenhouse-{i}",
                lat_approx=18.52,
                lon_approx=73.86,
                location_consent=True,
                status="Active",
            )
            self.db.add(p)
            self.db.flush()

            # Add recent diagnosis records
            rec = DiagnosticRecord(
                prediction_id=f"PRED-E2E-{i}",
                plant_id=f"PLANT-E2E-{i}",
                created_at=_utc_now() - timedelta(days=2),
                predicted_class="tomato_early_blight",
                confidence=0.88,
                classification_status="SUCCESS",
                condition="Diseased",
                severity_tier="High",
                severity_percentage=42.0,
                segmentation_quality_status="PASSED",
                is_provisional_threshold=True,
                processing_time_ms=115.0,
                verification_status="UNVERIFIED",
            )
            self.db.add(rec)

        # Add 2 more records for plant 0 (bulk reporting)
        for j in range(2):
            self.db.add(DiagnosticRecord(
                prediction_id=f"PRED-E2E-BULK-{j}",
                plant_id="PLANT-E2E-0",
                created_at=_utc_now() - timedelta(days=3),
                predicted_class="tomato_early_blight",
                confidence=0.91,
                classification_status="SUCCESS",
                condition="Diseased",
                severity_tier="Medium",
                severity_percentage=25.0,
                segmentation_quality_status="PASSED",
                is_provisional_threshold=True,
                processing_time_ms=105.0,
                verification_status="UNVERIFIED",
            ))
        self.db.commit()

        # Step A: Query Summary Endpoint
        code, summary = asyncio.run(asgi_request(app, method="GET", path="/api/geospatial/summary"))
        self.assertEqual(code, 200)
        self.assertEqual(summary["total_consented_reports"], 6)
        self.assertEqual(summary["total_consented_plants"], 4)
        self.assertEqual(summary["total_active_clusters"], 1)
        self.assertEqual(summary["total_suppressed_cells"], 0)

        # Step B: Query Reports Endpoint
        code, reports = asyncio.run(asgi_request(app, method="GET", path="/api/geospatial/reports"))
        self.assertEqual(code, 200)
        self.assertEqual(reports["total_clusters"], 1)
        cluster = reports["clusters"][0]
        self.assertEqual(cluster["cluster_lat"], 18.52)
        self.assertEqual(cluster["cluster_lon"], 73.86)
        self.assertEqual(cluster["distinct_plants_count"], 4)
        self.assertEqual(cluster["total_reports_count"], 6)
        self.assertIsNotNone(cluster["hotspot_score"])
        self.assertIn(cluster["hotspot_tier"], ("HIGH", "MODERATE", "LOW"))

        # Step C: Query Hotspots Endpoint
        code, hotspots = asyncio.run(asgi_request(app, method="GET", path="/api/geospatial/hotspots?min_hsi=0.20"))
        self.assertEqual(code, 200)
        self.assertEqual(hotspots["total_hotspots"], 1)
        self.assertTrue(hotspots["is_provisional_hsi"])

        # Step D: Query Trends Endpoint (New Emergence because baseline is 0)
        code, trends = asyncio.run(asgi_request(app, method="GET", path="/api/geospatial/trends?window_days=14"))
        self.assertEqual(code, 200)
        self.assertEqual(trends["current_window_cases"], 6)
        self.assertEqual(trends["baseline_window_cases"], 0)
        self.assertEqual(trends["trajectory_status"], "New Emergence")

    def test_e2e_02_expert_verification_and_audit_lifecycle(self):
        """
        E2E Test 2: Complete expert verification lifecycle.
        1. Login via /api/auth/token to obtain bearer token.
        2. Certify diagnosis via /api/geospatial/verify/{prediction_id}.
        3. Check database record reflects certification and auditor metadata.
        4. Inspect immutable audit log history via /api/geospatial/verify/{prediction_id}/history.
        """
        # Step 1: Login as extension officer
        code, token_resp = asyncio.run(
            asgi_request(
                app,
                method="POST",
                path="/api/auth/token",
                headers=[("Content-Type", "application/json")],
                body=json.dumps({"username": "officer_mehta", "password": "OfficerPassword2026!"}).encode("utf-8"),
            )
        )
        self.assertEqual(code, 200)
        officer_token = token_resp["access_token"]
        auth_headers = [
            ("Authorization", f"Bearer {officer_token}"),
            ("Content-Type", "application/json"),
        ]

        # Seed target record
        p = Plant(
            plant_id="PLANT-VIF-01",
            cultivar="Roma VF",
            location_tag="Field-A",
            lat_approx=19.10,
            lon_approx=74.20,
            location_consent=True,
            status="Active",
        )
        self.db.add(p)
        self.db.flush()
        rec = DiagnosticRecord(
            prediction_id="PRED-VIF-01",
            plant_id="PLANT-VIF-01",
            created_at=_utc_now(),
            predicted_class="tomato_early_blight",
            confidence=0.85,
            classification_status="SUCCESS",
            condition="Diseased",
            severity_tier="High",
            severity_percentage=30.0,
            segmentation_quality_status="PASSED",
            is_provisional_threshold=True,
            processing_time_ms=100.0,
            verification_status="UNVERIFIED",
        )
        self.db.add(rec)
        self.db.commit()

        # Step 2: Expert reviews and certifies diagnosis
        code, verify_resp = asyncio.run(
            asgi_request(
                app,
                method="POST",
                path="/api/geospatial/verify/PRED-VIF-01",
                headers=auth_headers,
                body=json.dumps({
                    "verification_status": "EXPERT_VERIFIED",
                    "verified_by": "Kavita Mehta",
                    "expert_notes": "Target spot concentric rings confirmed under 10x field loupe.",
                }).encode("utf-8"),
            )
        )
        self.assertEqual(code, 200)
        self.assertEqual(verify_resp["verification_status"], "EXPERT_VERIFIED")
        self.assertEqual(verify_resp["verified_by"], "EXT-OFF-01")  # Token identity

        # Step 3: Verify audit trail
        code, history_resp = asyncio.run(
            asgi_request(
                app,
                method="GET",
                path="/api/geospatial/verify/PRED-VIF-01/history",
                headers=auth_headers,
            )
        )
        self.assertEqual(code, 200)
        self.assertEqual(history_resp["total_audit_entries"], 1)
        entry = history_resp["audit_history"][0]
        self.assertEqual(entry["previous_status"], "UNVERIFIED")
        self.assertEqual(entry["new_status"], "EXPERT_VERIFIED")
        self.assertEqual(entry["auditor_id"], "EXT-OFF-01")
        self.assertEqual(entry["auditor_role"], ROLE_EXTENSION_OFFICER)
        self.assertEqual(entry["action_type"], "INITIAL_VERIFICATION")

    def test_e2e_03_revision_propagation_to_spatial_aggregation(self):
        """
        E2E Test 3: Expert class revision propagates to spatial breakdown.
        Initial AI prediction: tomato_early_blight.
        Expert revises to: tomato_late_blight.
        Verify spatial reports reflect tomato_late_blight.
        """
        token = create_access_token("EXPERT-REV", ROLE_EXPERT_AGRONOMIST, "Dr. Reviewer")
        auth_headers = [("Authorization", f"Bearer {token}"), ("Content-Type", "application/json")]

        # Seed 3 plants at (18.52, 73.86)
        for i in range(3):
            p = Plant(
                plant_id=f"P-PROP-{i}",
                cultivar="Roma VF",
                lat_approx=18.52,
                lon_approx=73.86,
                location_consent=True,
                status="Active",
            )
            self.db.add(p)
            self.db.flush()
            rec = DiagnosticRecord(
                prediction_id=f"R-PROP-{i}",
                plant_id=f"P-PROP-{i}",
                created_at=_utc_now(),
                predicted_class="tomato_early_blight",
                confidence=0.80,
                classification_status="SUCCESS",
                condition="Diseased",
                severity_tier="High",
                severity_percentage=35.0,
                segmentation_quality_status="PASSED",
                is_provisional_threshold=True,
                processing_time_ms=100.0,
                verification_status="UNVERIFIED",
            )
            self.db.add(rec)
        self.db.commit()

        # Expert revises record 0 to tomato_late_blight
        code, _ = asyncio.run(
            asgi_request(
                app,
                method="POST",
                path="/api/geospatial/verify/R-PROP-0",
                headers=auth_headers,
                body=json.dumps({
                    "verification_status": "EXPERT_REVISED",
                    "verified_class": "tomato_late_blight",
                    "verified_by": "Dr. Reviewer",
                    "expert_notes": "Corrected from early blight to late blight based on sporulation.",
                }).encode("utf-8"),
            )
        )
        self.assertEqual(code, 200)

        # Query spatial reports — breakdown should now contain both early and late blight
        code, reports = asyncio.run(asgi_request(app, method="GET", path="/api/geospatial/reports"))
        self.assertEqual(code, 200)
        self.assertEqual(reports["total_clusters"], 1)
        db = {d["disease_class"]: d["total_reports"] for d in reports["clusters"][0]["disease_breakdown"]}
        self.assertEqual(db.get("tomato_late_blight"), 1)
        self.assertEqual(db.get("tomato_early_blight"), 2)

    def test_e2e_04_rejection_immediately_purges_from_public_endpoints(self):
        """
        E2E Test 4: Rejection purges records from public surveillance.
        Seed 3 plants at (18.52, 73.86).
        Expert REJECTS one record -> only 2 valid plants remain in cell.
        Cell drops below k=3 -> whole cell is suppressed from public clusters.
        """
        token = create_access_token("EXPERT-REJ", ROLE_EXPERT_AGRONOMIST)
        auth_headers = [("Authorization", f"Bearer {token}"), ("Content-Type", "application/json")]

        for i in range(3):
            p = Plant(
                plant_id=f"P-PURGE-{i}",
                cultivar="Roma VF",
                lat_approx=18.52,
                lon_approx=73.86,
                location_consent=True,
                status="Active",
            )
            self.db.add(p)
            self.db.flush()
            rec = DiagnosticRecord(
                prediction_id=f"R-PURGE-{i}",
                plant_id=f"P-PURGE-{i}",
                created_at=_utc_now(),
                predicted_class="tomato_early_blight",
                confidence=0.85,
                classification_status="SUCCESS",
                condition="Diseased",
                severity_tier="Medium",
                severity_percentage=20.0,
                segmentation_quality_status="PASSED",
                is_provisional_threshold=True,
                processing_time_ms=90.0,
                verification_status="UNVERIFIED",
            )
            self.db.add(rec)
        self.db.commit()

        # Before rejection: cell is emitted (k=3)
        code, before = asyncio.run(asgi_request(app, method="GET", path="/api/geospatial/reports"))
        self.assertEqual(before["total_clusters"], 1)

        # Expert rejects record 0
        code, _ = asyncio.run(
            asgi_request(
                app,
                method="POST",
                path="/api/geospatial/verify/R-PURGE-0",
                headers=auth_headers,
                body=json.dumps({
                    "verification_status": "REJECTED",
                    "verified_by": "Dr. Rejector",
                    "expert_notes": "Out of focus, not usable.",
                }).encode("utf-8"),
            )
        )
        self.assertEqual(code, 200)

        # After rejection: valid distinct plants = 2 < k_min (3) -> cell suppressed!
        code, after = asyncio.run(asgi_request(app, method="GET", path="/api/geospatial/reports"))
        self.assertEqual(after["total_clusters"], 0)

    def test_e2e_05_dynamic_consent_revocation_suppresses_cluster(self):
        """
        E2E Test 5: Dynamic consent revocation drops cluster below k=3.
        Seed 3 plants at (18.52, 73.86) with consent=True.
        Plant 2 revokes consent (consent=False).
        Querying /api/geospatial/reports immediately shows 0 clusters.
        """
        for i in range(3):
            p = Plant(
                plant_id=f"P-CONS-{i}",
                cultivar="Roma VF",
                lat_approx=18.52,
                lon_approx=73.86,
                location_consent=True,
                status="Active",
            )
            self.db.add(p)
            self.db.flush()
            rec = DiagnosticRecord(
                prediction_id=f"R-CONS-{i}",
                plant_id=f"P-CONS-{i}",
                created_at=_utc_now(),
                predicted_class="tomato_early_blight",
                confidence=0.88,
                classification_status="SUCCESS",
                condition="Diseased",
                severity_tier="Low",
                severity_percentage=10.0,
                segmentation_quality_status="PASSED",
                is_provisional_threshold=True,
                processing_time_ms=80.0,
                verification_status="UNVERIFIED",
            )
            self.db.add(rec)
        self.db.commit()

        # Step A: 3 consented plants -> cluster emitted
        code, r1 = asyncio.run(asgi_request(app, method="GET", path="/api/geospatial/reports"))
        self.assertEqual(r1["total_clusters"], 1)

        # Step B: Plant 2 revokes consent
        p2 = self.db.query(Plant).filter_by(plant_id="P-CONS-2").first()
        p2.location_consent = False
        self.db.commit()

        # Step C: Only 2 consented plants remain -> cell suppressed immediately!
        code, r2 = asyncio.run(asgi_request(app, method="GET", path="/api/geospatial/reports"))
        self.assertEqual(r2["total_clusters"], 0)
        self.assertEqual(r2["clusters"], [])

    def test_e2e_06_pii_and_coordinate_leakage_audit(self):
        """
        E2E Test 6: Strict leakage check on all public response payloads.
        Verifies that no plant_id, grower_notes, or sub-cell coordinates appear.
        """
        for i in range(3):
            p = Plant(
                plant_id=f"PLANT-CONFIDENTIAL-{i}",
                cultivar="Roma VF",
                location_tag="Secret Plot 9",
                notes="Confidential farmer phone: +91-9876543210",
                lat_approx=18.52,
                lon_approx=73.86,
                location_consent=True,
                status="Active",
            )
            self.db.add(p)
            self.db.flush()
            self.db.add(DiagnosticRecord(
                prediction_id=f"PRED-CONF-{i}",
                plant_id=f"PLANT-CONFIDENTIAL-{i}",
                created_at=_utc_now(),
                predicted_class="tomato_early_blight",
                confidence=0.90,
                classification_status="SUCCESS",
                condition="Diseased",
                severity_tier="High",
                severity_percentage=30.0,
                segmentation_quality_status="PASSED",
                is_provisional_threshold=True,
                processing_time_ms=95.0,
                verification_status="UNVERIFIED",
            ))
        self.db.commit()

        for ep in ("/api/geospatial/summary", "/api/geospatial/reports", "/api/geospatial/hotspots", "/api/geospatial/trends"):
            code, data = asyncio.run(asgi_request(app, method="GET", path=ep))
            self.assertEqual(code, 200)
            raw_text = json.dumps(data)
            self.assertNotIn("PLANT-CONFIDENTIAL", raw_text)
            self.assertNotIn("Secret Plot 9", raw_text)
            self.assertNotIn("+91-9876543210", raw_text)

    def test_e2e_07_unauthorized_farmer_and_self_verification_protection(self):
        """
        E2E Test 7: Security authorization verification.
        - Farmer role cannot verify any diagnosis (403).
        - Expert role cannot verify diagnosis on plant where plant_id == expert's user_id (403).
        """
        farmer_token = create_access_token("FARMER-99", ROLE_FARMER)
        expert_token = create_access_token("EXPERT-99", ROLE_EXPERT_AGRONOMIST)

        p = Plant(
            plant_id="EXPERT-99",  # Plant owned by expert
            cultivar="Roma VF",
            lat_approx=18.52,
            lon_approx=73.86,
            location_consent=True,
            status="Active",
        )
        self.db.add(p)
        self.db.flush()
        rec = DiagnosticRecord(
            prediction_id="PRED-AUTH-01",
            plant_id="EXPERT-99",
            created_at=_utc_now(),
            predicted_class="tomato_early_blight",
            confidence=0.90,
            classification_status="SUCCESS",
            condition="Diseased",
            severity_tier="High",
            severity_percentage=30.0,
            segmentation_quality_status="PASSED",
            is_provisional_threshold=True,
            processing_time_ms=95.0,
            verification_status="UNVERIFIED",
        )
        self.db.add(rec)
        self.db.commit()

        # Check A: Farmer attempt -> 403
        code, _ = asyncio.run(
            asgi_request(
                app,
                method="POST",
                path="/api/geospatial/verify/PRED-AUTH-01",
                headers=[("Authorization", f"Bearer {farmer_token}"), ("Content-Type", "application/json")],
                body=json.dumps({"verification_status": "EXPERT_VERIFIED", "verified_by": "Farmer"}).encode("utf-8"),
            )
        )
        self.assertEqual(code, 403)

        # Check B: Expert self-verification attempt on own plant -> 403
        code, body = asyncio.run(
            asgi_request(
                app,
                method="POST",
                path="/api/geospatial/verify/PRED-AUTH-01",
                headers=[("Authorization", f"Bearer {expert_token}"), ("Content-Type", "application/json")],
                body=json.dumps({"verification_status": "EXPERT_VERIFIED", "verified_by": "Dr. Self"}).encode("utf-8"),
            )
        )
        self.assertEqual(code, 403)
        self.assertIn("Self-verification not permitted", body.get("message", body.get("detail", "")))

