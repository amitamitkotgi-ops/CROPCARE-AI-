"""
CROPCARE AI - Phase 7 Stage 7.4 Environmental Disease Risk Engine Test Suite
Module: tests.test_environmental_risk

Validates:
1. Agronomic config loading and verifiable scientific sources for all 4 diseases
2. Strict 24-hour and 72-hour window slicing (invalid windows rejected)
3. Minimum 80% hourly data coverage gate (<80% marked insufficient & Indeterminate)
4. Independent missing-data tracking per disease rule (no cross-rule leakage)
5. Research-pending safeguard: all rules remain research_pending, not_evaluable, and Indeterminate
6. Leaf wetness decoupling: explicitly distinguishes 2m ambient RH from in-canopy leaf wetness
7. Separation of observed vs forecast assessment types
8. 100% audit-grade assessment-to-observation traceability via junction entity
9. Database persistence and query retrieval
10. API endpoints: /api/environmental/assess and /api/plants/{plant_id}/environmental-risk
11. Consent and coordinate enforcement on assessment endpoints
"""

import sys
import json
import asyncio
import unittest
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional, List
from unittest.mock import patch, MagicMock

import requests
from fastapi import HTTPException
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from app.database.session import Base, get_db
from app.database.models import Plant
from app.database.environmental_models import (
    HourlyEnvironmentalObservation,
    EnvironmentalAssessment,
    AssessmentObservationItem,
)
from app.database import environmental_repository
from app.ml.environmental_risk import EnvironmentalRiskEngine, risk_engine
from app.api.environmental_endpoints import assess_environmental_risk
from app.main import app


async def asgi_request(app_callable, method="GET", path="/", headers=None, body=b""):
    """Lightweight in-memory ASGI caller executing requests directly against FastAPI."""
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

    body_bytes = b"".join(response_body)
    return status_code[0], dict(response_headers), body_bytes


def _create_synthetic_observations(
    plant_id: str,
    num_hours: int = 24,
    start_time: Optional[datetime] = None,
    temp_c: float = 24.0,
    rh_pct: float = 80.0,
    precip_mm: float = 0.5,
    wind_ms: float = 2.0,
    is_forecast: bool = False,
) -> List[HourlyEnvironmentalObservation]:
    """Generates synthetic hourly observations for testing."""
    t0 = start_time or (datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0) - timedelta(hours=num_hours))
    obs_list = []
    for h in range(num_hours):
        obs_time = t0 + timedelta(hours=h)
        obs_list.append(
            HourlyEnvironmentalObservation(
                observation_id=f"OBS-TEST-{plant_id}-{h}",
                plant_id=plant_id,
                location_label="Bed-1",
                lat_approx=18.52,
                lon_approx=73.86,
                source_api="open_meteo",
                observed_at=obs_time.replace(tzinfo=None),
                retrieved_at=datetime.now(timezone.utc).replace(tzinfo=None),
                temperature_c=temp_c,
                relative_humidity_pct=rh_pct,
                precipitation_mm=precip_mm,
                wind_speed_ms=wind_ms,
                cloud_cover_pct=50.0,
                is_forecast=is_forecast,
                data_quality_flag="OK",
                raw_payload_json="{}",
            )
        )
    return obs_list


class TestEnvironmentalRiskEngine(unittest.TestCase):
    """Test suite for Environmental Disease Risk Engine and assessment functionality."""

    def setUp(self):
        """Initializes in-memory database and test environment."""
        self.engine = create_engine(
            "sqlite:///:memory:",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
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

        def override_get_db():
            db = self.Session()
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = override_get_db

        self.plant = Plant(
            plant_id="PLANT-RISK-01",
            cultivar="Roma VF",
            location_tag="Bed-North-1",
            lat_approx=18.52,
            lon_approx=73.86,
            location_consent=True,
        )
        self.unconsented_plant = Plant(
            plant_id="PLANT-RISK-NOCONSENT",
            cultivar="Cherry",
            location_tag="Bed-South-2",
            lat_approx=18.52,
            lon_approx=73.86,
            location_consent=False,
        )
        self.db.add_all([self.plant, self.unconsented_plant])
        self.db.commit()

    def tearDown(self):
        """Cleans up database and dependency overrides."""
        self.db.close()
        self.engine.dispose()
        app.dependency_overrides.clear()

    # ─────────────────────────────────────────────────────────────────────────
    # Test 1: Config Loading & Scientific Sources
    # ─────────────────────────────────────────────────────────────────────────
    def test_01_config_loading_and_scientific_sources(self):
        """Verifies that the risk engine loads all 4 diseases with traceable peer-reviewed literature."""
        engine = EnvironmentalRiskEngine()
        self.assertEqual(engine.ENGINE_VERSION, "3.0.0")

        expected_diseases = [
            "tomato_late_blight",
            "tomato_early_blight",
            "tomato_septoria_leaf_spot",
            "tomato_bacterial_spot",
        ]
        for dis in expected_diseases:
            self.assertIn(dis, engine.disease_rules)
            rule = engine.disease_rules[dis]
            self.assertEqual(rule["status"], "research_pending")
            self.assertIn("research_sources", rule)
            self.assertGreater(len(rule["research_sources"]), 0)
            self.assertIn("required_variables", rule)

    # ─────────────────────────────────────────────────────────────────────────
    # Test 2: Exact Window Slicing (24h and 72h)
    # ─────────────────────────────────────────────────────────────────────────
    def test_02_exact_observation_windows_24_and_72_hours(self):
        """Verifies strict 24-hour and 72-hour window boundaries and rejection of unsupported intervals."""
        engine = EnvironmentalRiskEngine()
        now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0, tzinfo=None)
        observations = _create_synthetic_observations("PLANT-RISK-01", num_hours=100, start_time=now_utc - timedelta(hours=100))

        # 24-hour window
        sliced_24, t_start_24, t_end_24 = engine.slice_observation_window(
            observations=observations, window_hours=24, end_time=now_utc
        )
        self.assertEqual(t_start_24, now_utc - timedelta(hours=24))
        self.assertEqual(t_end_24, now_utc)
        self.assertEqual(len(sliced_24), 24)

        # 72-hour window
        sliced_72, t_start_72, t_end_72 = engine.slice_observation_window(
            observations=observations, window_hours=72, end_time=now_utc
        )
        self.assertEqual(t_start_72, now_utc - timedelta(hours=72))
        self.assertEqual(t_end_72, now_utc)
        self.assertEqual(len(sliced_72), 72)

        # Invalid window duration must raise ValueError
        for invalid_w in [12, 36, 48, 100]:
            with self.assertRaises(ValueError):
                engine.slice_observation_window(observations, window_hours=invalid_w)

    # ─────────────────────────────────────────────────────────────────────────
    # Test 3: Minimum 80% Hourly Data Coverage Gate
    # ─────────────────────────────────────────────────────────────────────────
    def test_03_minimum_coverage_ratio_gate_80_percent(self):
        """Verifies that windows with <80% data coverage fail the coverage gate and output Indeterminate."""
        engine = EnvironmentalRiskEngine()

        # Insufficient coverage: 15 / 24 hours = 62.5% (< 80%)
        obs_sparse = _create_synthetic_observations("PLANT-RISK-01", num_hours=15)
        cov_ratio, is_sufficient, notes = engine.evaluate_coverage(obs_sparse, window_hours=24)
        self.assertAlmostEqual(cov_ratio, 0.625)
        self.assertFalse(is_sufficient)
        self.assertGreater(len(notes), 0)

        pydantic_resp, _ = engine.assess(self.plant, obs_sparse, window_hours=24)
        self.assertFalse(pydantic_resp.is_sufficient_coverage)
        self.assertEqual(pydantic_resp.overall_risk_level, "Indeterminate")
        self.assertGreater(len(pydantic_resp.active_warnings), 0)

        # Sufficient coverage: 22 / 24 hours = 91.7% (>= 80%)
        obs_dense = _create_synthetic_observations("PLANT-RISK-01", num_hours=22)
        cov_ratio2, is_sufficient2, _ = engine.evaluate_coverage(obs_dense, window_hours=24)
        self.assertTrue(is_sufficient2)

    # ─────────────────────────────────────────────────────────────────────────
    # Test 4: Independent Missing-Data Tracking
    # ─────────────────────────────────────────────────────────────────────────
    def test_04_independent_missing_parameter_handling(self):
        """Verifies that missing variables are tracked independently for each disease rule without cross-rule leakage."""
        engine = EnvironmentalRiskEngine()
        now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0, tzinfo=None)

        # Create observations with temperature and humidity but NULL precipitation
        observations = _create_synthetic_observations(
            "PLANT-RISK-01",
            num_hours=24,
            start_time=now_utc - timedelta(hours=24),
            precip_mm=None,  # Missing precipitation
        )
        for o in observations:
            o.precipitation_mm = None

        pydantic_resp, _ = engine.assess(self.plant, observations, window_hours=24, end_time=now_utc)

        # Late Blight requires precipitation -> must record 'precipitation' as missing
        late_blight_eval = pydantic_resp.disease_assessments["tomato_late_blight"]
        self.assertIn("precipitation", late_blight_eval.missing_parameters)

        # Early Blight does NOT require precipitation -> must NOT record 'precipitation' as missing
        early_blight_eval = pydantic_resp.disease_assessments["tomato_early_blight"]
        self.assertNotIn("precipitation", early_blight_eval.missing_parameters)

    # ─────────────────────────────────────────────────────────────────────────
    # Test 5: Research-Pending Safeguard & Leaf Wetness Decoupling
    # ─────────────────────────────────────────────────────────────────────────
    def test_05_research_pending_status_and_leaf_wetness_decoupling(self):
        """Verifies research-pending safeguards, leaf wetness decoupling, and mandatory disclaimers."""
        engine = EnvironmentalRiskEngine()
        now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0, tzinfo=None)
        observations = _create_synthetic_observations(
            "PLANT-RISK-01",
            num_hours=24,
            start_time=now_utc - timedelta(hours=24),
            temp_c=16.0,  # Highly favorable for Phytophthora in theory
            rh_pct=95.0,  # High ambient RH
            precip_mm=5.0,
        )

        pydantic_resp, _ = engine.assess(self.plant, observations, window_hours=24, end_time=now_utc)

        # Overall risk level must strictly be Indeterminate
        self.assertEqual(pydantic_resp.overall_risk_level, "Indeterminate")

        # Every individual disease rule must remain research_pending and not_evaluable
        for dis_key, eval_res in pydantic_resp.disease_assessments.items():
            self.assertEqual(eval_res.rule_status, "research_pending")
            self.assertEqual(eval_res.rule_outcome, "not_evaluable")
            self.assertEqual(eval_res.risk_level, "Indeterminate")
            # Explicit leaf wetness decoupling in advisory
            self.assertIn("leaf wetness", eval_res.agronomic_advisory.lower())

        # Mandatory disclaimer present
        self.assertIn("provisional", pydantic_resp.provisional_disclaimer.lower())
        self.assertIn("Open-Meteo", pydantic_resp.attribution)

    # ─────────────────────────────────────────────────────────────────────────
    # Test 6: Separate Observed and Forecast Assessments
    # ─────────────────────────────────────────────────────────────────────────
    def test_06_separate_observed_and_forecast_assessments(self):
        """Verifies that observed and forecast assessments are properly tagged with distinct provenance."""
        engine = EnvironmentalRiskEngine()
        obs = _create_synthetic_observations("PLANT-RISK-01", num_hours=24)

        resp_obs, orm_obs = engine.assess(self.plant, obs, window_hours=24, assessment_type="observed")
        self.assertEqual(resp_obs.input_data_type, "observed")
        self.assertEqual(orm_obs.assessment_type, "observed")

        resp_fc, orm_fc = engine.assess(self.plant, obs, window_hours=24, assessment_type="forecast")
        self.assertEqual(resp_fc.input_data_type, "forecast")
        self.assertEqual(orm_fc.assessment_type, "forecast")

    # ─────────────────────────────────────────────────────────────────────────
    # Test 7: Assessment Traceability & Database Persistence
    # ─────────────────────────────────────────────────────────────────────────
    def test_07_assessment_to_observation_traceability_persistence(self):
        """Verifies 100% audit-grade traceability linking an assessment to its exact input observations."""
        now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0, tzinfo=None)
        observations = _create_synthetic_observations(
            "PLANT-RISK-01", num_hours=24, start_time=now_utc - timedelta(hours=24)
        )
        saved_obs = environmental_repository.save_hourly_observations(self.db, observations)
        self.assertEqual(len(saved_obs), 24)

        pydantic_resp, orm_entity = risk_engine.assess(
            plant=self.plant,
            observations=saved_obs,
            window_hours=24,
            end_time=now_utc,
        )

        saved_assessment = environmental_repository.save_environmental_assessment(
            db=self.db,
            assessment=orm_entity,
            input_observations=saved_obs,
        )

        self.assertIsNotNone(saved_assessment.id)
        self.assertEqual(saved_assessment.plant_id, "PLANT-RISK-01")
        self.assertEqual(saved_assessment.window_hours, 24)
        self.assertEqual(len(saved_assessment.observations), 24)

        # Verify junction records directly
        links_cnt = self.db.query(AssessmentObservationItem).filter_by(
            assessment_id=saved_assessment.assessment_id
        ).count()
        self.assertEqual(links_cnt, 24)

        # Verify latest assessment retrieval
        latest = environmental_repository.get_latest_assessment(self.db, "PLANT-RISK-01", "observed")
        self.assertIsNotNone(latest)
        self.assertEqual(latest.assessment_id, saved_assessment.assessment_id)

    # ─────────────────────────────────────────────────────────────────────────
    # Test 8: API Assess Endpoint (Direct Handler and ASGI)
    # ─────────────────────────────────────────────────────────────────────────
    @patch("app.services.weather_service.weather_service.fetch_open_meteo_raw")
    def test_08_api_assess_endpoints(self, mock_fetch):
        """Tests GET /api/environmental/assess and plant convenience route."""
        # Pre-seed database with observations
        now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0, tzinfo=None)
        observations = _create_synthetic_observations(
            "PLANT-RISK-01", num_hours=24, start_time=now_utc - timedelta(hours=24)
        )
        environmental_repository.save_hourly_observations(self.db, observations)

        # 1. Direct handler call for 24h observed assessment
        resp = assess_environmental_risk(
            plant_id="PLANT-RISK-01",
            window_hours=24,
            assessment_type="observed",
            refresh=False,
            persist=True,
            db=self.db,
        )
        self.assertEqual(resp.plant_id, "PLANT-RISK-01")
        self.assertEqual(resp.window_hours, 24)
        self.assertEqual(resp.overall_risk_level, "Indeterminate")
        self.assertTrue(resp.is_sufficient_coverage)

        # 2. ASGI call for /api/environmental/assess
        status_c, _, body = asyncio.run(
            asgi_request(
                app,
                method="GET",
                path="/api/environmental/assess?plant_id=PLANT-RISK-01&window_hours=24&assessment_type=observed",
            )
        )
        self.assertEqual(status_c, 200)
        data = json.loads(body.decode("utf-8"))
        self.assertEqual(data["plant_id"], "PLANT-RISK-01")
        self.assertEqual(data["overall_risk_level"], "Indeterminate")

        # 3. ASGI call for convenience route /api/plants/{plant_id}/environmental-risk
        status_conv, _, body_conv = asyncio.run(
            asgi_request(
                app,
                method="GET",
                path="/api/plants/PLANT-RISK-01/environmental-risk?window_hours=24",
            )
        )
        self.assertEqual(status_conv, 200)

    # ─────────────────────────────────────────────────────────────────────────
    # Test 9: Consent and Validation Enforcement on Assess Endpoint
    # ─────────────────────────────────────────────────────────────────────────
    def test_09_api_consent_and_validation_errors(self):
        """Verifies rejection of unconsented plants, non-existent plants, and invalid window hours."""
        # 1. Unconsented plant -> 400 Bad Request
        with self.assertRaises(HTTPException) as ctx_consent:
            assess_environmental_risk(
                plant_id="PLANT-RISK-NOCONSENT",
                window_hours=24,
                db=self.db,
            )
        self.assertEqual(ctx_consent.exception.status_code, 400)
        self.assertIn("location consent", str(ctx_consent.exception.detail).lower())

        # 2. Non-existent plant -> 404 Not Found
        with self.assertRaises(HTTPException) as ctx_404:
            assess_environmental_risk(
                plant_id="PLANT-NONEXISTENT",
                window_hours=24,
                db=self.db,
            )
        self.assertEqual(ctx_404.exception.status_code, 404)

        # 3. Invalid window hours (48h) -> 422 Unprocessable Entity
        with self.assertRaises(HTTPException) as ctx_422:
            assess_environmental_risk(
                plant_id="PLANT-RISK-01",
                window_hours=48,  # Only 24 and 72 supported
                db=self.db,
            )
        self.assertEqual(ctx_422.exception.status_code, 422)


if __name__ == "__main__":
    unittest.main()

