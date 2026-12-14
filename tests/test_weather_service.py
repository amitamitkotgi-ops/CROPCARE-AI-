"""
CROPCARE AI - Phase 7 Stage 7.3 Weather Service Integration Test Suite
Module: tests.test_weather_service

Validates:
1. Coordinate privacy: 2-decimal-place rounding (~1.1 km) before provider queries
2. Location consent requirement: unconsented plant requests rejected with 400
3. Missing coordinate validation: plants without coordinates rejected with 400
4. Coordinate bounds validation (-90 to 90, -180 to 180)
5. Open-Meteo API query structure and parameters
6. Parsing current meteorological observations
7. Stale data detection (> 6 hours old)
8. Parsing hourly time-series observations and database persistence
9. Observation deduplication idempotency (upsert)
10. 7-day daily forecast aggregation with research-pending ('Indeterminate') risk level
11. Open-Meteo timeout handling (504 Gateway Timeout)
12. Open-Meteo API error handling (502 Bad Gateway)
13. Open-Meteo connection failure handling (502 Bad Gateway)
14. API endpoints: /api/environmental/current, /history, /forecast and plant convenience routes
15. CC BY 4.0 license attribution and provisional disclaimer preservation
"""

import sys
import json
import asyncio
import unittest
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Optional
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
from app.database.environmental_models import HourlyEnvironmentalObservation
from app.database import environmental_repository
from app.services.weather_service import (
    WeatherService,
    weather_service,
    LocationConsentRequiredError,
    MissingPlantLocationError,
    WeatherServiceTimeoutError,
    WeatherServiceAPIError,
    WeatherServiceConnectionError,
)
from app.api.environmental_endpoints import (
    get_current_weather,
    get_weather_history,
    get_weather_forecast,
)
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


def _generate_mock_open_meteo_payload(
    base_time: Optional[datetime] = None,
    temp_c: float = 24.5,
    humidity_pct: float = 82.0,
    precipitation_mm: float = 1.2,
    wind_speed_ms: float = 3.4,
    cloud_cover_pct: float = 65.0,
    num_hours: int = 168,
) -> dict:
    """Generates a realistic mock Open-Meteo JSON response payload."""
    t0 = base_time or datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    start = t0 - timedelta(hours=72)

    times = []
    temps = []
    rhs = []
    precips = []
    winds = []
    clouds = []

    for h in range(num_hours):
        t = start + timedelta(hours=h)
        times.append(t.strftime("%Y-%m-%dT%H:00"))
        temps.append(temp_c + (h % 5) - 2.0)
        rhs.append(min(100.0, max(20.0, humidity_pct + (h % 10) - 5.0)))
        precips.append(precipitation_mm if (h % 8 == 0) else 0.0)
        winds.append(wind_speed_ms + (h % 3) * 0.5)
        clouds.append(cloud_cover_pct)

    return {
        "latitude": 18.52,
        "longitude": 73.86,
        "generationtime_ms": 0.25,
        "utc_offset_seconds": 0,
        "timezone": "UTC",
        "timezone_abbreviation": "UTC",
        "elevation": 560.0,
        "current": {
            "time": t0.strftime("%Y-%m-%dT%H:00"),
            "temperature_2m": temp_c,
            "relative_humidity_2m": humidity_pct,
            "precipitation": precipitation_mm,
            "wind_speed_10m": wind_speed_ms,
            "cloud_cover": cloud_cover_pct,
        },
        "hourly": {
            "time": times,
            "temperature_2m": temps,
            "relative_humidity_2m": rhs,
            "precipitation": precips,
            "wind_speed_10m": winds,
            "cloud_cover": clouds,
        },
    }


class TestWeatherServiceIntegration(unittest.TestCase):
    """Test suite for Open-Meteo Weather Service, database persistence, and API endpoints."""

    def setUp(self):
        """Initializes in-memory database and dependency overrides."""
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

        # Create standard test plants
        self.consented_plant = Plant(
            plant_id="PLANT-CONSENTED",
            cultivar="Roma VF",
            location_tag="Bed-North-1",
            lat_approx=18.52,
            lon_approx=73.86,
            location_consent=True,
        )
        self.unconsented_plant = Plant(
            plant_id="PLANT-NO-CONSENT",
            cultivar="Cherry",
            location_tag="Bed-South-2",
            lat_approx=18.52,
            lon_approx=73.86,
            location_consent=False,
        )
        self.no_coords_plant = Plant(
            plant_id="PLANT-NO-COORDS",
            cultivar="Pusa Ruby",
            location_tag="Bed-East-3",
            lat_approx=None,
            lon_approx=None,
            location_consent=True,
        )
        self.db.add_all([self.consented_plant, self.unconsented_plant, self.no_coords_plant])
        self.db.commit()

    def tearDown(self):
        """Cleans up database and dependency overrides."""
        self.db.close()
        self.engine.dispose()
        app.dependency_overrides.clear()

    # ─────────────────────────────────────────────────────────────────────────
    # Test 1: Coordinate Privacy Rounding
    # ─────────────────────────────────────────────────────────────────────────
    def test_01_coordinate_privacy_rounding(self):
        """Verifies that full-precision GPS coordinates are rounded to 2 decimal places."""
        svc = WeatherService()
        lat, lon = svc.round_coordinates(18.520489, 73.856712)
        self.assertEqual(lat, 18.52)
        self.assertEqual(lon, 73.86)

        lat2, lon2 = svc.round_coordinates(28.613939, 77.209021)
        self.assertEqual(lat2, 28.61)
        self.assertEqual(lon2, 77.21)

    # ─────────────────────────────────────────────────────────────────────────
    # Test 2: Location Consent Enforcement
    # ─────────────────────────────────────────────────────────────────────────
    def test_02_location_consent_enforcement(self):
        """Verifies that querying weather for a plant without location consent raises LocationConsentRequiredError."""
        svc = WeatherService()
        with self.assertRaises(LocationConsentRequiredError) as ctx:
            svc.validate_plant_consent_and_location(self.unconsented_plant)
        self.assertIn("location consent", str(ctx.exception).lower())

    # ─────────────────────────────────────────────────────────────────────────
    # Test 3: Missing Coordinates Enforcement
    # ─────────────────────────────────────────────────────────────────────────
    def test_03_missing_coordinates_enforcement(self):
        """Verifies that querying weather for a plant without coordinates raises MissingPlantLocationError."""
        svc = WeatherService()
        with self.assertRaises(MissingPlantLocationError) as ctx:
            svc.validate_plant_consent_and_location(self.no_coords_plant)
        self.assertIn("no registered approximate coordinates", str(ctx.exception).lower())

    # ─────────────────────────────────────────────────────────────────────────
    # Test 4: Coordinate Bounds Validation
    # ─────────────────────────────────────────────────────────────────────────
    def test_04_coordinate_bounds_validation(self):
        """Verifies that invalid latitude/longitude values outside standard boundaries are rejected."""
        svc = WeatherService()
        invalid_plant = Plant(
            plant_id="PLANT-INVALID-COORDS",
            cultivar="Test",
            lat_approx=95.0,  # Invalid: > 90
            lon_approx=73.86,
            location_consent=True,
        )
        with self.assertRaises(ValueError):
            svc.validate_plant_consent_and_location(invalid_plant)

    # ─────────────────────────────────────────────────────────────────────────
    # Test 5: Open-Meteo Query Structure
    # ─────────────────────────────────────────────────────────────────────────
    @patch("requests.get")
    def test_05_fetch_open_meteo_raw_query_structure(self, mock_get):
        """Verifies that Open-Meteo query parameters adhere to Open-Meteo API specifications."""
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = _generate_mock_open_meteo_payload()
        mock_get.return_value = mock_resp

        svc = WeatherService()
        payload = svc.fetch_open_meteo_raw(18.5204, 73.8567, past_days=3, forecast_days=7)
        self.assertIsInstance(payload, dict)

        mock_get.assert_called_once()
        args, kwargs = mock_get.call_args
        self.assertEqual(args[0], "https://api.open-meteo.com/v1/forecast")
        params = kwargs["params"]
        self.assertEqual(params["latitude"], 18.52)  # Rounded
        self.assertEqual(params["longitude"], 73.86)  # Rounded
        self.assertEqual(params["past_days"], 3)
        self.assertEqual(params["forecast_days"], 7)
        self.assertEqual(params["timezone"], "UTC")

    # ─────────────────────────────────────────────────────────────────────────
    # Test 6: Parsing Current Weather
    # ─────────────────────────────────────────────────────────────────────────
    def test_06_parse_current_weather_valid(self):
        """Verifies parsing current weather section into PlantCurrentWeatherResponse."""
        mock_payload = _generate_mock_open_meteo_payload(temp_c=25.2, humidity_pct=84.0)
        svc = WeatherService()
        resp = svc.parse_current_weather(mock_payload, self.consented_plant)

        self.assertEqual(resp.plant_id, "PLANT-CONSENTED")
        self.assertEqual(resp.data_source, "Open-Meteo")
        self.assertAlmostEqual(resp.temperature_c, 25.2)
        self.assertAlmostEqual(resp.relative_humidity_pct, 84.0)
        self.assertEqual(resp.data_quality_flag, "OK")
        self.assertFalse(resp.is_stale)
        self.assertEqual(resp.attribution, "Weather data provided by Open-Meteo.com under CC BY 4.0 license.")

    # ─────────────────────────────────────────────────────────────────────────
    # Test 7: Stale Data Detection
    # ─────────────────────────────────────────────────────────────────────────
    def test_07_parse_current_weather_stale(self):
        """Verifies that observations older than configured threshold (6 hours) are flagged STALE."""
        stale_time = datetime.now(timezone.utc) - timedelta(hours=9)
        mock_payload = _generate_mock_open_meteo_payload(base_time=stale_time)
        svc = WeatherService()
        resp = svc.parse_current_weather(mock_payload, self.consented_plant)

        self.assertTrue(resp.is_stale)
        self.assertEqual(resp.data_quality_flag, "STALE")

    # ─────────────────────────────────────────────────────────────────────────
    # Test 8: Parsing Hourly Observations and Persistence
    # ─────────────────────────────────────────────────────────────────────────
    def test_08_parse_hourly_observations_and_persistence(self):
        """Verifies parsing hourly time-series into ORM objects and idempotent persistence in database."""
        mock_payload = _generate_mock_open_meteo_payload(num_hours=48)
        svc = WeatherService()
        obs_list = svc.parse_hourly_observations(
            raw_payload=mock_payload,
            plant_id="PLANT-CONSENTED",
            lat_approx=18.52,
            lon_approx=73.86,
            location_label="Bed-North-1",
        )
        self.assertEqual(len(obs_list), 48)

        # Save to database
        saved = environmental_repository.save_hourly_observations(self.db, obs_list)
        self.assertEqual(len(saved), 48)
        self.assertEqual(environmental_repository.count_observations(self.db, "PLANT-CONSENTED"), 48)

        # Deduplication test: re-saving same observations updates in-place without error
        re_saved = environmental_repository.save_hourly_observations(self.db, obs_list)
        self.assertEqual(len(re_saved), 48)
        self.assertEqual(environmental_repository.count_observations(self.db, "PLANT-CONSENTED"), 48)

    # ─────────────────────────────────────────────────────────────────────────
    # Test 9: Daily Forecast Aggregation (Research-Pending Risk Level)
    # ─────────────────────────────────────────────────────────────────────────
    def test_09_daily_forecast_aggregation(self):
        """Verifies 7-day daily forecast aggregation with research-pending ('Indeterminate') risk level."""
        mock_payload = _generate_mock_open_meteo_payload(num_hours=168)
        svc = WeatherService()
        daily_forecasts = svc.parse_daily_forecast(mock_payload)

        self.assertGreaterEqual(len(daily_forecasts), 1)
        self.assertLessEqual(len(daily_forecasts), 7)

        for d in daily_forecasts:
            self.assertIsNotNone(d.date)
            self.assertIsNotNone(d.temp_min_c)
            self.assertIsNotNone(d.temp_max_c)
            self.assertIsNotNone(d.max_humidity_pct)
            # Mandatory constraint: Disease rules are research-pending
            self.assertEqual(d.provisional_risk_level, "Indeterminate")

    # ─────────────────────────────────────────────────────────────────────────
    # Test 10: Timeout Handling
    # ─────────────────────────────────────────────────────────────────────────
    @patch("requests.get", side_effect=requests.exceptions.Timeout("Request timed out"))
    def test_10_open_meteo_timeout_handling(self, mock_get):
        """Verifies that Open-Meteo timeout raises WeatherServiceTimeoutError."""
        svc = WeatherService()
        with self.assertRaises(WeatherServiceTimeoutError):
            svc.fetch_open_meteo_raw(18.52, 73.86)

    # ─────────────────────────────────────────────────────────────────────────
    # Test 11: HTTP Error Handling
    # ─────────────────────────────────────────────────────────────────────────
    @patch("requests.get")
    def test_11_open_meteo_http_error_handling(self, mock_get):
        """Verifies that non-200 HTTP response raises WeatherServiceAPIError."""
        mock_resp = MagicMock()
        mock_resp.status_code = 500
        mock_resp.text = "Internal Server Error"
        mock_get.return_value = mock_resp

        svc = WeatherService()
        with self.assertRaises(WeatherServiceAPIError):
            svc.fetch_open_meteo_raw(18.52, 73.86)

    # ─────────────────────────────────────────────────────────────────────────
    # Test 12: Connection Error Handling
    # ─────────────────────────────────────────────────────────────────────────
    @patch("requests.get", side_effect=requests.exceptions.ConnectionError("DNS failure"))
    def test_12_open_meteo_connection_error_handling(self, mock_get):
        """Verifies that connection failure raises WeatherServiceConnectionError."""
        svc = WeatherService()
        with self.assertRaises(WeatherServiceConnectionError):
            svc.fetch_open_meteo_raw(18.52, 73.86)

    # ─────────────────────────────────────────────────────────────────────────
    # Test 13: Current Weather API Endpoint
    # ─────────────────────────────────────────────────────────────────────────
    @patch("requests.get")
    def test_13_api_current_weather_endpoint(self, mock_get):
        """Tests GET /api/environmental/current with consented plant, unconsented plant, and missing plant."""
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = _generate_mock_open_meteo_payload(temp_c=26.0)
        mock_get.return_value = mock_resp

        # 1. Consented plant: 200 OK via direct handler invocation
        resp = get_current_weather(plant_id="PLANT-CONSENTED", persist=True, db=self.db)
        self.assertEqual(resp.plant_id, "PLANT-CONSENTED")
        self.assertAlmostEqual(resp.temperature_c, 26.0)
        self.assertEqual(resp.attribution, "Weather data provided by Open-Meteo.com under CC BY 4.0 license.")

        # 2. Consented plant: 200 OK via ASGI router request
        status_c, _, body = asyncio.run(
            asgi_request(app, method="GET", path="/api/environmental/current?plant_id=PLANT-CONSENTED")
        )
        self.assertEqual(status_c, 200)
        data = json.loads(body.decode("utf-8"))
        self.assertEqual(data["plant_id"], "PLANT-CONSENTED")

        # 3. Unconsented plant: 400 Bad Request
        with self.assertRaises(HTTPException) as ctx:
            get_current_weather(plant_id="PLANT-NO-CONSENT", persist=True, db=self.db)
        self.assertEqual(ctx.exception.status_code, 400)
        self.assertIn("location consent", str(ctx.exception.detail).lower())

        # 4. Missing plant: 404 Not Found
        with self.assertRaises(HTTPException) as ctx404:
            get_current_weather(plant_id="PLANT-NONEXISTENT", persist=True, db=self.db)
        self.assertEqual(ctx404.exception.status_code, 404)

    # ─────────────────────────────────────────────────────────────────────────
    # Test 14: History and Forecast Endpoints + Convenience Routes
    # ─────────────────────────────────────────────────────────────────────────
    @patch("requests.get")
    def test_14_api_history_and_forecast_endpoints(self, mock_get):
        """Tests GET /api/environmental/history, /forecast and plant convenience routes."""
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = _generate_mock_open_meteo_payload(num_hours=240)
        mock_get.return_value = mock_resp

        # 1. Environmental history endpoint (direct handler)
        resp_hist = get_weather_history(plant_id="PLANT-CONSENTED", hours=48, refresh=True, db=self.db)
        self.assertEqual(resp_hist.plant_id, "PLANT-CONSENTED")
        self.assertGreater(len(resp_hist.observations), 0)

        # 2. Environmental forecast endpoint (direct handler)
        resp_fc = get_weather_forecast(plant_id="PLANT-CONSENTED", days=5, db=self.db)
        self.assertEqual(resp_fc.plant_id, "PLANT-CONSENTED")
        self.assertEqual(len(resp_fc.daily_forecasts), 5)
        self.assertEqual(resp_fc.attribution, "Weather data provided by Open-Meteo.com under CC BY 4.0 license.")

        # 3. Plant convenience routes via ASGI router request
        status_curr, _, body_curr = asyncio.run(
            asgi_request(app, method="GET", path="/api/plants/PLANT-CONSENTED/weather/current")
        )
        self.assertEqual(status_curr, 200)

        status_hist, _, body_hist = asyncio.run(
            asgi_request(app, method="GET", path="/api/plants/PLANT-CONSENTED/weather/history?hours=24")
        )
        self.assertEqual(status_hist, 200)

        status_fc, _, body_fc = asyncio.run(
            asgi_request(app, method="GET", path="/api/plants/PLANT-CONSENTED/weather/forecast?days=7")
        )
        self.assertEqual(status_fc, 200)


if __name__ == "__main__":
    unittest.main()
