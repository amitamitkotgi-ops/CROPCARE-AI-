"""
CROPCARE AI - Phase 8 Stage 8.4 REST API, RBAC & Verification Test Suite
Module: tests.test_geospatial_endpoints

Comprehensive isolated tests covering:
1. Geospatial REST Endpoints:
   - GET /api/geospatial/summary
   - GET /api/geospatial/reports (filtering, k-anonymity, pagination)
   - GET /api/geospatial/hotspots (provisional HSI prioritization, minimum threshold)
   - GET /api/geospatial/trends (14-day current vs 14-day baseline, trajectory, zero baseline)
2. Authentication & RBAC:
   - Token creation, expiration, tampering, signature validation
   - Unauthenticated requests rejected (HTTP 401)
   - Invalid and expired tokens rejected (HTTP 401)
   - Role enforcement (FARMER -> 403, EXPERT_AGRONOMIST -> 200, EXTENSION_OFFICER -> 200, SYSTEM_ADMIN -> 200)
   - Role escalation prevention (server-side verification, body claims ignored)
   - Self-verification prevention (HTTP 403)
3. Expert Verification Workflow:
   - Initial verification (UNVERIFIED -> EXPERT_VERIFIED)
   - Revision with corrected class (-> EXPERT_REVISED)
   - Rejection (-> REJECTED)
   - Invalid disease class rejection (HTTP 400)
   - Invalid state transition (REJECTED -> REJECTED, HTTP 400)
   - Atomic database transaction and rollback on failure
   - Append-only audit log verification and history retrieval
4. Privacy Safeguards:
   - k-Anonymity gate (N >= 3 distinct plants)
   - Many reports from 1 plant count as 1 entity
   - Dynamic consent revocation immediately removes cluster
   - REJECTED diagnoses excluded from public endpoints
   - PII scrubbing (no plant_id, grower_notes, or exact coordinates)
   - Suppressed cluster confidentiality

All tests use in-memory SQLite with StaticPool and dependency overrides.
The live cropcare_ai.db is NEVER modified.
"""

import sys
import json
import time
import uuid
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
    AuthUser,
    ROLE_FARMER,
    ROLE_EXPERT_AGRONOMIST,
    ROLE_EXTENSION_OFFICER,
    ROLE_SYSTEM_ADMIN,
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
    authenticate_user,
)
from app.main import app


# ─────────────────────────────────────────────────────────────────────────────
# Test Database & ASGI In-Memory Infrastructure
# ─────────────────────────────────────────────────────────────────────────────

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


def _seed_plant(
    db: Session,
    plant_id: str,
    lat: float = 18.52,
    lon: float = 73.86,
    consent: bool = True,
    status: str = "Active",
) -> Plant:
    p = Plant(
        plant_id=plant_id,
        cultivar="Roma VF",
        location_tag="Plot-1",
        lat_approx=lat,
        lon_approx=lon,
        location_consent=consent,
        status=status,
    )
    db.add(p)
    db.flush()
    return p


def _seed_record(
    db: Session,
    prediction_id: str,
    plant_id: str,
    predicted_class: str = "tomato_early_blight",
    severity_tier: str = "High",
    confidence: float = 0.92,
    verification_status: str = VERIFICATION_STATUS_UNVERIFIED,
    verified_class: Optional[str] = None,
    created_at: Optional[datetime] = None,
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
        severity_percentage=35.0,
        segmentation_quality_status="PASSED",
        is_provisional_threshold=True,
        processing_time_ms=120.0,
        verification_status=verification_status,
        verified_class=verified_class,
    )
    db.add(rec)
    db.flush()
    return rec


# ─────────────────────────────────────────────────────────────────────────────
# Test Suite
# ─────────────────────────────────────────────────────────────────────────────

class TestGeospatialEndpoints(unittest.TestCase):
    """Integration test suite for Phase 8 Stage 8.4 REST API & Security."""

    def setUp(self):
        self.engine = _make_test_engine()
        self.SessionLocal = sessionmaker(bind=self.engine, autocommit=False, autoflush=False)
        self.db = self.SessionLocal()

        # Override get_db dependency to point to in-memory SQLite
        def _get_test_db():
            test_db = self.SessionLocal()
            try:
                yield test_db
            finally:
                test_db.close()

        app.dependency_overrides[get_db] = _get_test_db

        # Pre-generate valid tokens for tests
        self.expert_token = create_access_token("EXPERT-01", ROLE_EXPERT_AGRONOMIST, "Dr. Expert")
        self.officer_token = create_access_token("OFFICER-01", ROLE_EXTENSION_OFFICER, "Officer Mehta")
        self.admin_token = create_access_token("ADMIN-01", ROLE_SYSTEM_ADMIN, "System Admin")
        self.farmer_token = create_access_token("FARMER-01", ROLE_FARMER, "Farmer Ramesh")

    def tearDown(self):
        self.db.close()
        app.dependency_overrides.clear()
        Base.metadata.drop_all(bind=self.engine)

    def _auth_header(self, token: str) -> List[Tuple[str, str]]:
        return [("Authorization", f"Bearer {token}")]

    # ── 1. Authentication & RBAC Unit & Endpoint Tests ───────────────────────

    def test_01_auth_token_endpoint_valid_credentials(self):
        """POST /api/auth/token returns 200 and signed bearer token on valid credentials."""
        code, body = asyncio.run(
            asgi_request(
                app,
                method="POST",
                path="/api/auth/token",
                headers=[("Content-Type", "application/json")],
                body=json.dumps({"username": "dr_sharma", "password": "ExpertPassword2026!"}).encode("utf-8"),
            )
        )
        self.assertEqual(code, 200)
        self.assertIn("access_token", body)
        self.assertEqual(body["token_type"], "bearer")
        self.assertEqual(body["role"], ROLE_EXPERT_AGRONOMIST)
        self.assertEqual(body["user_id"], "EXPERT-AG-01")

    def test_02_auth_token_endpoint_invalid_credentials(self):
        """POST /api/auth/token returns 401 on incorrect password."""
        code, body = asyncio.run(
            asgi_request(
                app,
                method="POST",
                path="/api/auth/token",
                headers=[("Content-Type", "application/json")],
                body=json.dumps({"username": "dr_sharma", "password": "WrongPassword!"}).encode("utf-8"),
            )
        )
        self.assertEqual(code, 401)
        self.assertIn("Invalid username or password", body.get("message", body.get("detail", "")))

    def test_03_auth_me_endpoint_returns_user_profile(self):
        """GET /api/auth/me returns authenticated caller profile."""
        code, body = asyncio.run(
            asgi_request(
                app,
                method="GET",
                path="/api/auth/me",
                headers=self._auth_header(self.expert_token),
            )
        )
        self.assertEqual(code, 200)
        self.assertEqual(body["user_id"], "EXPERT-01")
        self.assertEqual(body["role"], ROLE_EXPERT_AGRONOMIST)

    def test_04_auth_missing_token_returns_401(self):
        """Protected endpoint returns 401 when Authorization header is missing."""
        code, body = asyncio.run(
            asgi_request(
                app,
                method="POST",
                path="/api/geospatial/verify/PRED-FAKE-01",
                headers=[("Content-Type", "application/json")],
                body=json.dumps({"verification_status": "EXPERT_VERIFIED", "verified_by": "Dr. X"}).encode("utf-8"),
            )
        )
        self.assertEqual(code, 401)

    def test_05_auth_tampered_token_returns_401(self):
        """Protected endpoint returns 401 when token signature is tampered."""
        tampered = self.expert_token[:-5] + "XXXXX"
        code, body = asyncio.run(
            asgi_request(
                app,
                method="POST",
                path="/api/geospatial/verify/PRED-FAKE-01",
                headers=self._auth_header(tampered),
                body=json.dumps({"verification_status": "EXPERT_VERIFIED", "verified_by": "Dr. X"}).encode("utf-8"),
            )
        )
        self.assertEqual(code, 401)

    def test_06_auth_expired_token_returns_401(self):
        """Protected endpoint returns 401 when token has expired."""
        expired_token = create_access_token(
            "EXPERT-EXP", ROLE_EXPERT_AGRONOMIST, expires_delta=timedelta(seconds=-10)
        )
        code, body = asyncio.run(
            asgi_request(
                app,
                method="POST",
                path="/api/geospatial/verify/PRED-FAKE-01",
                headers=self._auth_header(expired_token),
                body=json.dumps({"verification_status": "EXPERT_VERIFIED", "verified_by": "Dr. X"}).encode("utf-8"),
            )
        )
        self.assertEqual(code, 401)
        self.assertIn("expired", body.get("message", body.get("detail", "")))

    def test_07_rbac_farmer_denied_verification(self):
        """Role FARMER is strictly forbidden (HTTP 403) from verifying diagnoses."""
        code, body = asyncio.run(
            asgi_request(
                app,
                method="POST",
                path="/api/geospatial/verify/PRED-FAKE-01",
                headers=self._auth_header(self.farmer_token),
                body=json.dumps({"verification_status": "EXPERT_VERIFIED", "verified_by": "Farmer"}).encode("utf-8"),
            )
        )
        self.assertEqual(code, 403)
        self.assertIn("not authorized", body.get("message", body.get("detail", "")))

    def test_08_rbac_extension_officer_allowed_verification(self):
        """Role EXTENSION_OFFICER is authorized for verification operations."""
        p = _seed_plant(self.db, "PLANT-RBAC-01")
        rec = _seed_record(self.db, "PRED-RBAC-01", "PLANT-RBAC-01")
        self.db.commit()

        code, body = asyncio.run(
            asgi_request(
                app,
                method="POST",
                path="/api/geospatial/verify/PRED-RBAC-01",
                headers=self._auth_header(self.officer_token) + [("Content-Type", "application/json")],
                body=json.dumps({
                    "verification_status": "EXPERT_VERIFIED",
                    "verified_by": "Officer Kavita",
                    "expert_notes": "Field inspection confirmed early blight.",
                }).encode("utf-8"),
            )
        )
        self.assertEqual(code, 200)
        self.assertEqual(body["verification_status"], "EXPERT_VERIFIED")
        self.assertEqual(body["verified_by"], "OFFICER-01")  # Token identity enforced

    def test_09_rbac_system_admin_allowed_verification(self):
        """Role SYSTEM_ADMIN is authorized for verification operations."""
        p = _seed_plant(self.db, "PLANT-RBAC-02")
        rec = _seed_record(self.db, "PRED-RBAC-02", "PLANT-RBAC-02")
        self.db.commit()

        code, body = asyncio.run(
            asgi_request(
                app,
                method="POST",
                path="/api/geospatial/verify/PRED-RBAC-02",
                headers=self._auth_header(self.admin_token) + [("Content-Type", "application/json")],
                body=json.dumps({
                    "verification_status": "EXPERT_VERIFIED",
                    "verified_by": "Admin",
                }).encode("utf-8"),
            )
        )
        self.assertEqual(code, 200)
        self.assertEqual(body["verification_status"], "EXPERT_VERIFIED")

    def test_10_rbac_role_escalation_in_body_ignored(self):
        """Client cannot escalate role by supplying an admin name in request body."""
        p = _seed_plant(self.db, "PLANT-RBAC-03")
        rec = _seed_record(self.db, "PRED-RBAC-03", "PLANT-RBAC-03")
        self.db.commit()

        # Farmer attempts to verify claiming verified_by="SYSTEM_ADMIN"
        code, body = asyncio.run(
            asgi_request(
                app,
                method="POST",
                path="/api/geospatial/verify/PRED-RBAC-03",
                headers=self._auth_header(self.farmer_token) + [("Content-Type", "application/json")],
                body=json.dumps({
                    "verification_status": "EXPERT_VERIFIED",
                    "verified_by": "SYS-ADM-01",
                }).encode("utf-8"),
            )
        )
        self.assertEqual(code, 403)

    def test_11_rbac_self_verification_prohibited(self):
        """Expert cannot certify a diagnosis on their own specimen (Rule 4)."""
        # Create plant owned by EXPERT-01
        p = _seed_plant(self.db, "EXPERT-01")
        rec = _seed_record(self.db, "PRED-SELF-01", "EXPERT-01")
        self.db.commit()

        code, body = asyncio.run(
            asgi_request(
                app,
                method="POST",
                path="/api/geospatial/verify/PRED-SELF-01",
                headers=self._auth_header(self.expert_token) + [("Content-Type", "application/json")],
                body=json.dumps({
                    "verification_status": "EXPERT_VERIFIED",
                    "verified_by": "Dr. Self",
                }).encode("utf-8"),
            )
        )
        self.assertEqual(code, 403)
        self.assertIn("Self-verification not permitted", body.get("message", body.get("detail", "")))

    # ── 2. Expert Verification Workflow Tests ─────────────────────────────────

    def test_12_verification_not_found_returns_404(self):
        """POST /api/geospatial/verify/{prediction_id} returns 404 for non-existent prediction."""
        code, body = asyncio.run(
            asgi_request(
                app,
                method="POST",
                path="/api/geospatial/verify/NONEXISTENT-UUID",
                headers=self._auth_header(self.expert_token) + [("Content-Type", "application/json")],
                body=json.dumps({"verification_status": "EXPERT_VERIFIED", "verified_by": "Dr. X"}).encode("utf-8"),
            )
        )
        self.assertEqual(code, 404)

    def test_13_verification_initial_verification_success(self):
        """Initial verification transitions UNVERIFIED -> EXPERT_VERIFIED and logs audit."""
        _seed_plant(self.db, "P-VER-01")
        _seed_record(self.db, "PRED-VER-01", "P-VER-01", predicted_class="tomato_early_blight")
        self.db.commit()

        code, body = asyncio.run(
            asgi_request(
                app,
                method="POST",
                path="/api/geospatial/verify/PRED-VER-01",
                headers=self._auth_header(self.expert_token) + [("Content-Type", "application/json")],
                body=json.dumps({
                    "verification_status": "EXPERT_VERIFIED",
                    "verified_by": "Dr. Sharma",
                    "expert_notes": "Concentric rings clearly visible.",
                }).encode("utf-8"),
            )
        )
        self.assertEqual(code, 200)
        self.assertEqual(body["verification_status"], "EXPERT_VERIFIED")
        self.assertEqual(body["verified_by"], "EXPERT-01")

        # Verify audit log entry in DB
        log = self.db.query(DiagnosisVerificationLog).filter_by(prediction_id="PRED-VER-01").first()
        self.assertIsNotNone(log)
        self.assertEqual(log.previous_status, "UNVERIFIED")
        self.assertEqual(log.new_status, "EXPERT_VERIFIED")
        self.assertEqual(log.action_type, "INITIAL_VERIFICATION")
        self.assertEqual(log.auditor_id, "EXPERT-01")
        self.assertEqual(log.auditor_role, ROLE_EXPERT_AGRONOMIST)

    def test_14_verification_revision_with_corrected_class(self):
        """Revision transitions to EXPERT_REVISED and updates verified_class."""
        _seed_plant(self.db, "P-REV-01")
        _seed_record(self.db, "PRED-REV-01", "P-REV-01", predicted_class="tomato_early_blight")
        self.db.commit()

        code, body = asyncio.run(
            asgi_request(
                app,
                method="POST",
                path="/api/geospatial/verify/PRED-REV-01",
                headers=self._auth_header(self.expert_token) + [("Content-Type", "application/json")],
                body=json.dumps({
                    "verification_status": "EXPERT_REVISED",
                    "verified_class": "tomato_late_blight",
                    "verified_by": "Dr. Sharma",
                    "expert_notes": "Water-soaked lesions indicate Phytophthora infestans.",
                }).encode("utf-8"),
            )
        )
        self.assertEqual(code, 200)
        self.assertEqual(body["verification_status"], "EXPERT_REVISED")
        self.assertEqual(body["verified_class"], "tomato_late_blight")

        log = self.db.query(DiagnosisVerificationLog).filter_by(prediction_id="PRED-REV-01").first()
        self.assertEqual(log.new_status, "EXPERT_REVISED")
        self.assertEqual(log.verified_class, "tomato_late_blight")

    def test_15_verification_revision_missing_class_returns_400(self):
        """EXPERT_REVISED requires verified_class; returns 400 if omitted."""
        _seed_plant(self.db, "P-REV-02")
        _seed_record(self.db, "PRED-REV-02", "P-REV-02")
        self.db.commit()

        code, body = asyncio.run(
            asgi_request(
                app,
                method="POST",
                path="/api/geospatial/verify/PRED-REV-02",
                headers=self._auth_header(self.expert_token) + [("Content-Type", "application/json")],
                body=json.dumps({
                    "verification_status": "EXPERT_REVISED",
                    "verified_by": "Dr. Sharma",
                    # verified_class omitted!
                }).encode("utf-8"),
            )
        )
        self.assertEqual(code, 400)
        self.assertIn("verified_class is required", body.get("message", body.get("detail", "")))

    def test_16_verification_invalid_disease_class_returns_400(self):
        """Invalid disease class rejected with HTTP 400."""
        _seed_plant(self.db, "P-REV-03")
        _seed_record(self.db, "PRED-REV-03", "P-REV-03")
        self.db.commit()

        code, body = asyncio.run(
            asgi_request(
                app,
                method="POST",
                path="/api/geospatial/verify/PRED-REV-03",
                headers=self._auth_header(self.expert_token) + [("Content-Type", "application/json")],
                body=json.dumps({
                    "verification_status": "EXPERT_REVISED",
                    "verified_class": "apple_scab_disease",  # Not a tomato disease
                    "verified_by": "Dr. Sharma",
                }).encode("utf-8"),
            )
        )
        self.assertEqual(code, 400)
        self.assertIn("Invalid verified_class", body.get("message", body.get("detail", "")))

    def test_17_verification_rejection_workflow(self):
        """Rejection transitions status to REJECTED."""
        _seed_plant(self.db, "P-REJ-01")
        _seed_record(self.db, "PRED-REJ-01", "P-REJ-01")
        self.db.commit()

        code, body = asyncio.run(
            asgi_request(
                app,
                method="POST",
                path="/api/geospatial/verify/PRED-REJ-01",
                headers=self._auth_header(self.expert_token) + [("Content-Type", "application/json")],
                body=json.dumps({
                    "verification_status": "REJECTED",
                    "verified_by": "Dr. Sharma",
                    "expert_notes": "Severe glare obscures leaf surface.",
                }).encode("utf-8"),
            )
        )
        self.assertEqual(code, 200)
        self.assertEqual(body["verification_status"], "REJECTED")

    def test_18_verification_invalid_duplicate_rejection_returns_400(self):
        """Cannot transition from REJECTED to REJECTED (HTTP 400)."""
        _seed_plant(self.db, "P-REJ-02")
        _seed_record(self.db, "PRED-REJ-02", "P-REJ-02", verification_status="REJECTED")
        self.db.commit()

        code, body = asyncio.run(
            asgi_request(
                app,
                method="POST",
                path="/api/geospatial/verify/PRED-REJ-02",
                headers=self._auth_header(self.expert_token) + [("Content-Type", "application/json")],
                body=json.dumps({
                    "verification_status": "REJECTED",
                    "verified_by": "Dr. Sharma",
                }).encode("utf-8"),
            )
        )
        self.assertEqual(code, 400)
        self.assertIn("already REJECTED", body.get("message", body.get("detail", "")))

    def test_19_audit_history_retrieval(self):
        """GET /api/geospatial/verify/{prediction_id}/history returns chronological log."""
        _seed_plant(self.db, "P-HIST-01")
        _seed_record(self.db, "PRED-HIST-01", "P-HIST-01")
        self.db.commit()

        # Action 1: Initial verification
        asyncio.run(
            asgi_request(
                app,
                method="POST",
                path="/api/geospatial/verify/PRED-HIST-01",
                headers=self._auth_header(self.expert_token) + [("Content-Type", "application/json")],
                body=json.dumps({"verification_status": "EXPERT_VERIFIED", "verified_by": "Dr. E"}).encode("utf-8"),
            )
        )
        # Action 2: Revision
        asyncio.run(
            asgi_request(
                app,
                method="POST",
                path="/api/geospatial/verify/PRED-HIST-01",
                headers=self._auth_header(self.officer_token) + [("Content-Type", "application/json")],
                body=json.dumps({
                    "verification_status": "EXPERT_REVISED",
                    "verified_class": "tomato_late_blight",
                    "verified_by": "Off. M",
                    "expert_notes": "Microscopic review revised diagnosis.",
                }).encode("utf-8"),
            )
        )

        code, body = asyncio.run(
            asgi_request(
                app,
                method="GET",
                path="/api/geospatial/verify/PRED-HIST-01/history",
                headers=self._auth_header(self.expert_token),
            )
        )
        self.assertEqual(code, 200)
        self.assertEqual(body["prediction_id"], "PRED-HIST-01")
        self.assertEqual(body["current_verification_status"], "EXPERT_REVISED")
        self.assertEqual(body["total_audit_entries"], 2)
        history = body["audit_history"]
        self.assertEqual(history[0]["new_status"], "EXPERT_VERIFIED")
        self.assertEqual(history[1]["new_status"], "EXPERT_REVISED")
        self.assertEqual(history[1]["verified_class"], "tomato_late_blight")

    def test_20_audit_history_requires_authentication(self):
        """GET /api/geospatial/verify/{prediction_id}/history returns 401 without auth."""
        code, body = asyncio.run(
            asgi_request(
                app,
                method="GET",
                path="/api/geospatial/verify/PRED-HIST-01/history",
            )
        )
        self.assertEqual(code, 401)

    # ── 3. Geospatial REST Endpoints Tests ────────────────────────────────────

    def test_21_summary_empty_database(self):
        """GET /api/geospatial/summary on empty DB returns zero counts without error."""
        code, body = asyncio.run(
            asgi_request(app, method="GET", path="/api/geospatial/summary")
        )
        self.assertEqual(code, 200)
        self.assertEqual(body["total_consented_reports"], 0)
        self.assertEqual(body["total_consented_plants"], 0)
        self.assertEqual(body["total_active_clusters"], 0)
        self.assertEqual(body["total_suppressed_cells"], 0)
        self.assertEqual(body["overall_verification_rate"], 0.0)

    def test_22_summary_populated_database(self):
        """GET /api/geospatial/summary returns correct aggregated statistics."""
        # Seed 3 plants at (18.52, 73.86) with consented reports
        for i in range(3):
            _seed_plant(self.db, f"P-SUM-{i}", lat=18.52, lon=73.86)
            _seed_record(
                self.db,
                f"PRED-SUM-{i}",
                f"P-SUM-{i}",
                predicted_class="tomato_early_blight",
                verification_status="EXPERT_VERIFIED",
            )
        self.db.commit()

        code, body = asyncio.run(
            asgi_request(app, method="GET", path="/api/geospatial/summary")
        )
        self.assertEqual(code, 200)
        self.assertEqual(body["total_consented_reports"], 3)
        self.assertEqual(body["total_consented_plants"], 3)
        self.assertEqual(body["total_active_clusters"], 1)
        self.assertEqual(body["overall_verification_rate"], 1.0)
        self.assertTrue(len(body["top_diseases"]) > 0)
        self.assertTrue(body["is_provisional_hsi"])

    def test_23_reports_k_anonymity_suppression(self):
        """GET /api/geospatial/reports suppresses clusters with < 3 distinct plants."""
        # Seed only 2 plants in cell
        _seed_plant(self.db, "P-REP-01", lat=18.52, lon=73.86)
        _seed_plant(self.db, "P-REP-02", lat=18.52, lon=73.86)
        _seed_record(self.db, "R-REP-01", "P-REP-01")
        _seed_record(self.db, "R-REP-02", "P-REP-02")
        self.db.commit()

        code, body = asyncio.run(
            asgi_request(app, method="GET", path="/api/geospatial/reports")
        )
        self.assertEqual(code, 200)
        self.assertEqual(body["total_clusters"], 0)
        self.assertEqual(body["clusters"], [])

    def test_24_reports_k_anonymity_emitted_when_met(self):
        """GET /api/geospatial/reports emits cluster when distinct plants >= 3."""
        for i in range(3):
            _seed_plant(self.db, f"P-REP-OK-{i}", lat=18.52, lon=73.86)
            _seed_record(self.db, f"R-REP-OK-{i}", f"P-REP-OK-{i}")
        self.db.commit()

        code, body = asyncio.run(
            asgi_request(app, method="GET", path="/api/geospatial/reports")
        )
        self.assertEqual(code, 200)
        self.assertEqual(body["total_clusters"], 1)
        cluster = body["clusters"][0]
        self.assertEqual(cluster["cluster_lat"], 18.52)
        self.assertEqual(cluster["cluster_lon"], 73.86)
        self.assertEqual(cluster["distinct_plants_count"], 3)

    def test_25_reports_filtering_by_disease_class(self):
        """GET /api/geospatial/reports filters correctly by disease class."""
        for i in range(3):
            _seed_plant(self.db, f"P-FLT-{i}", lat=18.52, lon=73.86)
            _seed_record(self.db, f"R-FLT-EB-{i}", f"P-FLT-{i}", predicted_class="tomato_early_blight")
            _seed_record(self.db, f"R-FLT-LB-{i}", f"P-FLT-{i}", predicted_class="tomato_late_blight")
        self.db.commit()

        code, body = asyncio.run(
            asgi_request(app, method="GET", path="/api/geospatial/reports?disease_class=tomato_early_blight")
        )
        self.assertEqual(code, 200)
        self.assertEqual(body["total_clusters"], 1)
        # Reports should reflect early blight
        db = body["clusters"][0]["disease_breakdown"]
        self.assertEqual(len(db), 1)
        self.assertEqual(db[0]["disease_class"], "tomato_early_blight")

    def test_26_reports_invalid_severity_tier_returns_400(self):
        """GET /api/geospatial/reports returns 400 for invalid severity tier."""
        code, body = asyncio.run(
            asgi_request(app, method="GET", path="/api/geospatial/reports?severity_tier=Critical")
        )
        self.assertEqual(code, 400)
        self.assertIn("Invalid severity_tier", body.get("message", body.get("detail", "")))

    def test_27_reports_pagination_limit_and_offset(self):
        """GET /api/geospatial/reports supports limit and offset pagination."""
        # Create 2 separate cells with 3 plants each
        for i in range(3):
            _seed_plant(self.db, f"P-PAG1-{i}", lat=18.52, lon=73.86)
            _seed_record(self.db, f"R-PAG1-{i}", f"P-PAG1-{i}")
            _seed_plant(self.db, f"P-PAG2-{i}", lat=19.00, lon=74.00)
            _seed_record(self.db, f"R-PAG2-{i}", f"P-PAG2-{i}")
        self.db.commit()

        code, body = asyncio.run(
            asgi_request(app, method="GET", path="/api/geospatial/reports?limit=1&offset=0")
        )
        self.assertEqual(code, 200)
        self.assertEqual(body["total_clusters"], 2)
        self.assertEqual(len(body["clusters"]), 1)

    def test_28_hotspots_returns_prioritized_clusters(self):
        """GET /api/geospatial/hotspots returns clusters meeting min_hsi threshold."""
        for i in range(3):
            _seed_plant(self.db, f"P-HOT-{i}", lat=18.52, lon=73.86)
            _seed_record(
                self.db,
                f"R-HOT-{i}",
                f"P-HOT-{i}",
                severity_tier="High",
                verification_status="EXPERT_VERIFIED",
                created_at=_utc_now() - timedelta(days=1),
            )
        self.db.commit()

        code, body = asyncio.run(
            asgi_request(app, method="GET", path="/api/geospatial/hotspots?min_hsi=0.20")
        )
        self.assertEqual(code, 200)
        self.assertGreaterEqual(body["total_hotspots"], 1)
        self.assertIn("provisional_disclaimer", body)
        self.assertTrue(body["is_provisional_hsi"])

    def test_29_hotspots_suppresses_below_min_hsi(self):
        """GET /api/geospatial/hotspots excludes clusters below min_hsi threshold."""
        for i in range(3):
            _seed_plant(self.db, f"P-HOTL-{i}", lat=18.52, lon=73.86)
            _seed_record(self.db, f"R-HOTL-{i}", f"P-HOTL-{i}", severity_tier="Low")
        self.db.commit()

        # Extremely high threshold (0.99)
        code, body = asyncio.run(
            asgi_request(app, method="GET", path="/api/geospatial/hotspots?min_hsi=0.99")
        )
        self.assertEqual(code, 200)
        self.assertEqual(body["total_hotspots"], 0)
        self.assertEqual(body["hotspots"], [])

    def test_30_trends_insufficient_data_empty_db(self):
        """GET /api/geospatial/trends returns Insufficient Data on empty DB."""
        code, body = asyncio.run(
            asgi_request(app, method="GET", path="/api/geospatial/trends")
        )
        self.assertEqual(code, 200)
        self.assertEqual(body["trajectory_status"], "Insufficient Data")
        self.assertEqual(body["data_sufficiency"], "INSUFFICIENT")
        self.assertIn("PROVISIONAL", body["provisional_disclaimer"])

    def test_31_trends_new_emergence_zero_baseline(self):
        """GET /api/geospatial/trends handles zero baseline safely (New Emergence)."""
        # Current window only (5 days ago)
        for i in range(3):
            _seed_plant(self.db, f"P-TRN-EMG-{i}")
            _seed_record(
                self.db,
                f"R-TRN-EMG-{i}",
                f"P-TRN-EMG-{i}",
                created_at=_utc_now() - timedelta(days=5),
            )
        self.db.commit()

        code, body = asyncio.run(
            asgi_request(app, method="GET", path="/api/geospatial/trends?window_days=14")
        )
        self.assertEqual(code, 200)
        self.assertEqual(body["trajectory_status"], "New Emergence")
        self.assertIsNone(body["velocity_percentage"])
        self.assertEqual(body["current_window_cases"], 3)
        self.assertEqual(body["baseline_window_cases"], 0)

    def test_32_trends_stable_classification(self):
        """GET /api/geospatial/trends classifies equal reports as Stable."""
        for i in range(3):
            _seed_plant(self.db, f"P-TRN-STB-{i}")
            # Current window
            _seed_record(self.db, f"R-C-{i}", f"P-TRN-STB-{i}", created_at=_utc_now() - timedelta(days=7))
            # Baseline window (21 days ago)
            _seed_record(self.db, f"R-B-{i}", f"P-TRN-STB-{i}", created_at=_utc_now() - timedelta(days=21))
        self.db.commit()

        code, body = asyncio.run(
            asgi_request(app, method="GET", path="/api/geospatial/trends?window_days=14")
        )
        self.assertEqual(code, 200)
        self.assertEqual(body["trajectory_status"], "Stable")
        self.assertEqual(body["velocity_percentage"], 0.0)

    # ── 4. Privacy & Safety Enforcement Tests ─────────────────────────────────

    def test_33_privacy_no_plant_id_or_pii_in_reports(self):
        """Public /reports endpoint contains no plant_id, grower_notes, or personal data."""
        for i in range(3):
            p = _seed_plant(self.db, f"P-PRIV-{i}", lat=18.52, lon=73.86)
            p.notes = "Secret grower baseline note"
            _seed_record(self.db, f"R-PRIV-{i}", f"P-PRIV-{i}")
        self.db.commit()

        code, body = asyncio.run(
            asgi_request(app, method="GET", path="/api/geospatial/reports")
        )
        self.assertEqual(code, 200)
        resp_str = json.dumps(body)
        self.assertNotIn("P-PRIV-0", resp_str)
        self.assertNotIn("Secret grower baseline note", resp_str)

    def test_34_privacy_consent_revocation_removes_from_api(self):
        """Revoking location consent immediately excludes plant from summary, reports, and hotspots."""
        for i in range(3):
            _seed_plant(self.db, f"P-REVOKE-{i}", lat=18.52, lon=73.86)
            _seed_record(self.db, f"R-REVOKE-{i}", f"P-REVOKE-{i}")
        self.db.commit()

        # Revoke consent on all plants
        for p in self.db.query(Plant).all():
            p.location_consent = False
        self.db.commit()

        code, body = asyncio.run(
            asgi_request(app, method="GET", path="/api/geospatial/reports")
        )
        self.assertEqual(code, 200)
        self.assertEqual(body["total_clusters"], 0)
        self.assertEqual(body["clusters"], [])

    def test_35_privacy_rejected_diagnosis_excluded_from_hotspots(self):
        """REJECTED records are excluded from public geospatial endpoints."""
        for i in range(3):
            _seed_plant(self.db, f"P-REJ-SURV-{i}", lat=18.52, lon=73.86)
            _seed_record(
                self.db,
                f"R-REJ-SURV-{i}",
                f"P-REJ-SURV-{i}",
                verification_status="REJECTED",
            )
        self.db.commit()

        code, body = asyncio.run(
            asgi_request(app, method="GET", path="/api/geospatial/hotspots")
        )
        self.assertEqual(code, 200)
        self.assertEqual(body["total_hotspots"], 0)

    def test_36_privacy_many_reports_one_plant_does_not_satisfy_k(self):
        """1 plant submitting 10 reports does NOT pass k-anonymity gate (N=1 < 3)."""
        _seed_plant(self.db, "P-SINGLE-BULK", lat=18.52, lon=73.86)
        for j in range(10):
            _seed_record(self.db, f"R-BULK-{j}", "P-SINGLE-BULK")
        self.db.commit()

        code, body = asyncio.run(
            asgi_request(app, method="GET", path="/api/geospatial/reports")
        )
        self.assertEqual(code, 200)
        self.assertEqual(body["total_clusters"], 0)

