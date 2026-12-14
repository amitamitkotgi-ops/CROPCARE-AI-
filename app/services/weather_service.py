"""
CROPCARE AI - Open-Meteo Weather Service Integration
Module: app.services.weather_service

Responsibilities:
1. Open-Meteo forecast API client (only approved weather provider)
2. Strict coordinate privacy: 2-decimal-place rounding (~1.1 km) before queries
3. Enforces registered plant validation and explicit location consent
4. Robust network error handling: timeouts, HTTP errors, DNS/connection failures
5. Meteorological validation against physical parameter bounds
6. Staleness detection against configured threshold (6 hours)
7. Parsing into typed Pydantic response models and SQLAlchemy ORM entities
8. CC BY 4.0 compliant Open-Meteo attribution
"""

import sys
import json
import logging
import uuid
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import requests

from app.core.config import settings
from app.database.models import Plant
from app.database.environmental_models import HourlyEnvironmentalObservation
from app.database import environmental_repository
from app.api.schemas import (
    PlantCurrentWeatherResponse,
    PlantWeatherHistoryResponse,
    PlantWeatherForecastResponse,
    HourlyWeatherPoint,
    DailyForecastPoint,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Custom Weather Service Exceptions
# ─────────────────────────────────────────────────────────────────────────────

class WeatherServiceError(Exception):
    """Base exception for all weather service errors."""
    pass


class LocationConsentRequiredError(WeatherServiceError):
    """Raised when weather is requested for a plant without explicit location consent."""
    pass


class MissingPlantLocationError(WeatherServiceError):
    """Raised when weather is requested for a plant with no geographic coordinates."""
    pass


class WeatherServiceTimeoutError(WeatherServiceError):
    """Raised when weather provider request times out."""
    pass


class WeatherServiceAPIError(WeatherServiceError):
    """Raised when weather provider returns an HTTP error or malformed payload."""
    pass


class WeatherServiceConnectionError(WeatherServiceError):
    """Raised when network connection to weather provider fails."""
    pass


# ─────────────────────────────────────────────────────────────────────────────
# Weather Service Implementation
# ─────────────────────────────────────────────────────────────────────────────

class WeatherService:
    """Service client for Open-Meteo weather integration and observations management."""

    DEFAULT_ATTRIBUTION = "Weather data provided by Open-Meteo.com under CC BY 4.0 license."
    DEFAULT_DISCLAIMER = (
        "Environmental suitability indices are provisional, research-grade indicators of macroclimatic "
        "favourability and DO NOT constitute a biological diagnosis or confirmation of active pathogen infection."
    )

    def __init__(self, config_path: Optional[Path] = None):
        """Initializes weather service and loads configuration."""
        self.config_path = config_path or settings.ENVIRONMENTAL_CONFIG_PATH
        self.config = self._load_config()

        provider_cfg = self.config.get("provider", {})
        self.forecast_api_url = provider_cfg.get(
            "api_endpoints", {}
        ).get("forecast", "https://api.open-meteo.com/v1/forecast")
        self.attribution = provider_cfg.get("attribution", self.DEFAULT_ATTRIBUTION)

        privacy_cfg = self.config.get("location_and_privacy", {})
        self.precision_decimals = privacy_cfg.get("coordinate_precision_decimals", 2)
        self.consent_required = privacy_cfg.get("location_consent_required", True)

        assess_cfg = self.config.get("assessment_configuration", {})
        self.stale_hours_threshold = assess_cfg.get("stale_data_threshold_hours", 6)

        self.supported_vars = self.config.get("supported_variables", {})

    def _load_config(self) -> Dict[str, Any]:
        """Loads environmental configuration JSON."""
        if not self.config_path.exists():
            logger.warning("[WeatherService] Config not found at %s. Using defaults.", self.config_path)
            return {}
        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error("[WeatherService] Failed to load config from %s: %s", self.config_path, e)
            return {}

    def round_coordinates(self, lat: float, lon: float) -> Tuple[float, float]:
        """
        Rounds latitude and longitude to 2 decimal places (~1.1 km cell).
        Farmer privacy requirement: never store or transmit full-precision coordinates.
        """
        return round(float(lat), self.precision_decimals), round(float(lon), self.precision_decimals)

    def validate_plant_consent_and_location(self, plant: Plant) -> Tuple[float, float]:
        """
        Verifies that a registered plant has location consent granted and valid coordinates.
        Returns the rounded (lat_approx, lon_approx) tuple.
        """
        if self.consent_required and not getattr(plant, "location_consent", False):
            raise LocationConsentRequiredError(
                f"Plant '{plant.plant_id}' does not have location consent enabled. "
                "Explicit grower consent is required to query meteorological weather."
            )

        lat = getattr(plant, "lat_approx", None)
        lon = getattr(plant, "lon_approx", None)

        if lat is None or lon is None:
            raise MissingPlantLocationError(
                f"Plant '{plant.plant_id}' has no registered approximate coordinates. "
                "Update plant profile with approximate latitude and longitude."
            )

        # Validate coordinate boundary
        if not (-90.0 <= lat <= 90.0) or not (-180.0 <= lon <= 180.0):
            raise ValueError(f"Invalid coordinate bounds for plant '{plant.plant_id}': ({lat}, {lon})")

        return self.round_coordinates(lat, lon)

    def validate_farm_weather_consent_and_location(self, farm: Any, owner: Any) -> Tuple[float, float]:
        """
        Enforces independent farm-level location_consent AND user-level consent_weather_autofill
        before allowing any farm-linked weather autofill request.
        Never uses Plant.location_consent as a substitute.
        """
        if farm is None or owner is None or getattr(farm, "user_id", None) != getattr(owner, "user_id", None):
            raise LocationConsentRequiredError("Valid farm and owning user are required for weather autofill.")
        if not bool(getattr(farm, "location_consent", False)):
            raise LocationConsentRequiredError(
                "Farm location consent is disabled. Enable location consent to use weather autofill."
            )
        if not bool(getattr(owner, "consent_weather_autofill", False)):
            raise LocationConsentRequiredError(
                "Weather autofill consent is disabled for this account."
            )
        lat = getattr(farm, "lat_approx", None)
        lon = getattr(farm, "lon_approx", None)
        if lat is None or lon is None:
            raise MissingPlantLocationError(
                "Farm has no consented approximate coordinates for weather autofill."
            )
        if not (-90.0 <= float(lat) <= 90.0) or not (-180.0 <= float(lon) <= 180.0):
            raise ValueError("Invalid farm coordinate bounds.")
        return self.round_coordinates(lat, lon)

    def fetch_weather_for_farm(
        self,
        farm: Any,
        owner: Any,
        past_days: int = 3,
        forecast_days: int = 7,
        timeout_seconds: float = 10.0,
    ) -> Dict[str, Any]:
        """
        Enforces farm.location_consent AND owner.consent_weather_autofill before
        dispatching an Open-Meteo request using rounded farm coordinates.
        """
        lat, lon = self.validate_farm_weather_consent_and_location(farm, owner)
        return self.fetch_open_meteo_raw(
            lat=lat,
            lon=lon,
            past_days=past_days,
            forecast_days=forecast_days,
            timeout_seconds=timeout_seconds,
        )

    def fetch_open_meteo_raw(
        self,
        lat: float,
        lon: float,
        past_days: int = 3,
        forecast_days: int = 7,
        timeout_seconds: float = 10.0,
    ) -> Dict[str, Any]:
        """
        Fetches current and hourly meteorological data from Open-Meteo.
        Coordinates are strictly rounded to 2 decimal places before making request.
        """
        round_lat, round_lon = self.round_coordinates(lat, lon)

        params = {
            "latitude": round_lat,
            "longitude": round_lon,
            "current": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,cloud_cover",
            "hourly": "temperature_2m,relative_humidity_2m,precipitation,wind_speed_10m,cloud_cover",
            "past_days": past_days,
            "forecast_days": forecast_days,
            "timezone": "UTC",
        }

        try:
            logger.info("[WeatherService] Requesting Open-Meteo for lat=%s, lon=%s", round_lat, round_lon)
            response = requests.get(
                self.forecast_api_url,
                params=params,
                timeout=timeout_seconds,
                headers={"User-Agent": "CROPCARE-AI/3.0.0 (Tomato Disease Research)"},
            )
        except requests.exceptions.Timeout as te:
            logger.error("[WeatherService] Request timeout calling Open-Meteo: %s", te)
            raise WeatherServiceTimeoutError("Open-Meteo weather service timed out after 10 seconds.") from te
        except requests.exceptions.RequestException as re:
            logger.error("[WeatherService] Connection error calling Open-Meteo: %s", re)
            raise WeatherServiceConnectionError(f"Failed to connect to Open-Meteo API: {re}") from re

        if response.status_code != 200:
            logger.error("[WeatherService] Open-Meteo returned status %d: %s", response.status_code, response.text)
            raise WeatherServiceAPIError(
                f"Open-Meteo API error (HTTP {response.status_code}): {response.text[:200]}"
            )

        try:
            return response.json()
        except Exception as je:
            logger.error("[WeatherService] Failed to parse Open-Meteo JSON response: %s", je)
            raise WeatherServiceAPIError(f"Malformed JSON received from Open-Meteo: {je}") from je

    def _validate_param(self, name: str, value: Optional[float]) -> Optional[float]:
        """Validates parameter value against physical ranges specified in environmental_config.json."""
        if value is None:
            return None
        var_spec = self.supported_vars.get(name, {})
        v_min = var_spec.get("valid_min", -100.0)
        v_max = var_spec.get("valid_max", 1000.0)

        if not (v_min <= value <= v_max):
            logger.warning("[WeatherService] Parameter %s out of physical bounds (%s): %s", name, [v_min, v_max], value)
            return None
        return float(value)

    def parse_current_weather(
        self,
        raw_payload: Dict[str, Any],
        plant: Plant,
    ) -> PlantCurrentWeatherResponse:
        """Parses Open-Meteo current weather section into PlantCurrentWeatherResponse."""
        current = raw_payload.get("current", {})
        time_str = current.get("time")

        now_utc = datetime.now(timezone.utc)
        is_stale = False
        quality_flag = "OK"

        if not time_str:
            obs_time_iso = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
            quality_flag = "MISSING"
        else:
            try:
                obs_dt = datetime.fromisoformat(time_str.replace("Z", "")).replace(tzinfo=timezone.utc)
                obs_time_iso = obs_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
                age_hours = (now_utc - obs_dt).total_seconds() / 3600.0
                if age_hours > self.stale_hours_threshold:
                    is_stale = True
                    quality_flag = "STALE"
            except Exception:
                obs_time_iso = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
                quality_flag = "PARTIAL"

        temp = self._validate_param("temperature_2m", current.get("temperature_2m"))
        rh = self._validate_param("relative_humidity_2m", current.get("relative_humidity_2m"))
        precip = self._validate_param("precipitation", current.get("precipitation"))
        wind = self._validate_param("wind_speed_10m", current.get("wind_speed_10m"))
        cloud = self._validate_param("cloud_cover", current.get("cloud_cover"))

        if any(v is None for v in [temp, rh, precip, wind, cloud]) and quality_flag == "OK":
            quality_flag = "PARTIAL"

        return PlantCurrentWeatherResponse(
            plant_id=plant.plant_id,
            location_tag=plant.location_tag,
            lat_approx=plant.lat_approx,
            lon_approx=plant.lon_approx,
            observed_at_utc=obs_time_iso,
            data_source="Open-Meteo",
            data_source_type="observed",
            temperature_c=temp,
            relative_humidity_pct=rh,
            precipitation_mm=precip,
            wind_speed_ms=wind,
            cloud_cover_pct=cloud,
            data_quality_flag=quality_flag,
            is_stale=is_stale,
            attribution=self.attribution,
            disclaimer=self.DEFAULT_DISCLAIMER,
        )

    def parse_hourly_observations(
        self,
        raw_payload: Dict[str, Any],
        plant_id: str,
        lat_approx: float,
        lon_approx: float,
        location_label: Optional[str] = None,
    ) -> List[HourlyEnvironmentalObservation]:
        """
        Parses Open-Meteo hourly arrays into HourlyEnvironmentalObservation ORM entities.
        Determines forecast vs observed status based on current UTC hour.
        """
        hourly = raw_payload.get("hourly", {})
        times = hourly.get("time", [])
        temps = hourly.get("temperature_2m", [])
        rhs = hourly.get("relative_humidity_2m", [])
        precips = hourly.get("precipitation", [])
        winds = hourly.get("wind_speed_10m", [])
        clouds = hourly.get("cloud_cover", [])

        now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
        observations: List[HourlyEnvironmentalObservation] = []

        n = len(times)
        for i in range(n):
            t_str = times[i]
            try:
                obs_dt = datetime.fromisoformat(t_str.replace("Z", "")).replace(tzinfo=timezone.utc)
            except Exception:
                continue

            is_fc = obs_dt >= now_utc

            temp = self._validate_param("temperature_2m", temps[i] if i < len(temps) else None)
            rh = self._validate_param("relative_humidity_2m", rhs[i] if i < len(rhs) else None)
            precip = self._validate_param("precipitation", precips[i] if i < len(precips) else None)
            wind = self._validate_param("wind_speed_10m", winds[i] if i < len(winds) else None)
            cloud = self._validate_param("cloud_cover", clouds[i] if i < len(clouds) else None)

            q_flag = "OK"
            if any(v is None for v in [temp, rh, precip, wind, cloud]):
                q_flag = "PARTIAL"

            obs_record = HourlyEnvironmentalObservation(
                observation_id=f"OBS-{uuid.uuid4().hex[:12].upper()}",
                plant_id=plant_id,
                location_label=location_label,
                lat_approx=lat_approx,
                lon_approx=lon_approx,
                source_api="open_meteo",
                observed_at=obs_dt.replace(tzinfo=None),
                retrieved_at=datetime.now(timezone.utc).replace(tzinfo=None),
                temperature_c=temp,
                relative_humidity_pct=rh,
                precipitation_mm=precip,
                wind_speed_ms=wind,
                cloud_cover_pct=cloud,
                is_forecast=is_fc,
                data_quality_flag=q_flag,
                raw_payload_json=json.dumps({
                    "time": t_str,
                    "temp": temp,
                    "rh": rh,
                    "precip": precip,
                    "wind": wind,
                    "cloud": cloud,
                }),
            )
            observations.append(obs_record)

        return observations

    def parse_daily_forecast(
        self,
        raw_payload: Dict[str, Any],
    ) -> List[DailyForecastPoint]:
        """
        Aggregates Open-Meteo hourly forecast steps into 7 daily summary forecast points.
        Disease risk rules remain research-pending ('Indeterminate').
        """
        hourly = raw_payload.get("hourly", {})
        times = hourly.get("time", [])
        temps = hourly.get("temperature_2m", [])
        rhs = hourly.get("relative_humidity_2m", [])
        precips = hourly.get("precipitation", [])
        winds = hourly.get("wind_speed_10m", [])

        daily_buckets: Dict[str, Dict[str, list]] = {}

        now_date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")

        for i, t_str in enumerate(times):
            d_str = t_str[:10]
            # Only consider today and future dates for forecast
            if d_str < now_date_str:
                continue

            if d_str not in daily_buckets:
                daily_buckets[d_str] = {
                    "temps": [],
                    "rhs": [],
                    "precips": [],
                    "winds": [],
                }

            if i < len(temps) and temps[i] is not None:
                daily_buckets[d_str]["temps"].append(float(temps[i]))
            if i < len(rhs) and rhs[i] is not None:
                daily_buckets[d_str]["rhs"].append(float(rhs[i]))
            if i < len(precips) and precips[i] is not None:
                daily_buckets[d_str]["precips"].append(float(precips[i]))
            if i < len(winds) and winds[i] is not None:
                daily_buckets[d_str]["winds"].append(float(winds[i]))

        daily_points: List[DailyForecastPoint] = []
        for d_str in sorted(daily_buckets.keys())[:7]:
            b = daily_buckets[d_str]
            temps_list = b["temps"]
            rhs_list = b["rhs"]
            precips_list = b["precips"]
            winds_list = b["winds"]

            t_min = min(temps_list) if temps_list else None
            t_max = max(temps_list) if temps_list else None
            t_mean = round(sum(temps_list) / len(temps_list), 1) if temps_list else None
            max_rh = max(rhs_list) if rhs_list else None
            tot_precip = round(sum(precips_list), 1) if precips_list else None
            max_wind = max(winds_list) if winds_list else None
            rain_hours = sum(1 for p in precips_list if p > 0.1) if precips_list else 0

            point = DailyForecastPoint(
                date=d_str,
                temp_min_c=t_min,
                temp_max_c=t_max,
                temp_mean_c=t_mean,
                max_humidity_pct=max_rh,
                total_precipitation_mm=tot_precip,
                max_wind_speed_ms=max_wind,
                hours_with_rain=rain_hours,
                provisional_risk_level="Indeterminate",  # Strict: rules remain research-pending
            )
            daily_points.append(point)

        return daily_points

    def refresh_weather_for_plant(
        self,
        db,
        plant: Plant,
        past_days: int = 3,
        forecast_days: int = 7,
        persist: bool = True,
    ) -> Tuple[PlantCurrentWeatherResponse, List[HourlyEnvironmentalObservation], List[DailyForecastPoint]]:
        """
        Fetches fresh Open-Meteo weather for a plant, validates coordinates & consent,
        parses observations, and optionally persists them into the database.
        """
        lat, lon = self.validate_plant_consent_and_location(plant)
        raw_payload = self.fetch_open_meteo_raw(lat, lon, past_days=past_days, forecast_days=forecast_days)

        current_resp = self.parse_current_weather(raw_payload, plant)
        hourly_obs = self.parse_hourly_observations(
            raw_payload=raw_payload,
            plant_id=plant.plant_id,
            lat_approx=lat,
            lon_approx=lon,
            location_label=plant.location_tag,
        )
        daily_forecasts = self.parse_daily_forecast(raw_payload)

        if persist and hourly_obs:
            environmental_repository.save_hourly_observations(db, hourly_obs)

        return current_resp, hourly_obs, daily_forecasts


# Global singleton service instance
weather_service = WeatherService()

