"""
CROPCARE AI - Environmental Intelligence API Endpoints
Module: app.api.environmental_endpoints

Provides endpoints for:
- GET /api/environmental/current   : Current weather for a registered plant
- GET /api/environmental/history   : Chronological hourly weather history for a plant
- GET /api/environmental/forecast  : 7-day weather and macroclimatic risk forecast for a plant
- GET /api/environmental/assess    : Multi-pathogen disease risk assessment (24h or 72h window)
"""

import logging
from datetime import datetime, timezone, timedelta
from typing import Optional, List, Literal
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.database.models import Plant
from app.database import environmental_repository
from app.services.weather_service import (
    weather_service,
    WeatherServiceError,
    LocationConsentRequiredError,
    MissingPlantLocationError,
    WeatherServiceTimeoutError,
    WeatherServiceAPIError,
    WeatherServiceConnectionError,
)
from app.ml.environmental_risk import risk_engine
from app.api.schemas import (
    PlantCurrentWeatherResponse,
    PlantWeatherHistoryResponse,
    PlantWeatherForecastResponse,
    PlantEnvironmentalRiskResponse,
    HourlyWeatherPoint,
    DailyForecastPoint,
    ErrorResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/environmental", tags=["Environmental Intelligence"])


def _get_registered_plant(db: Session, plant_id: str) -> Plant:
    """Helper to retrieve plant by identifier or raise 404."""
    plant = db.query(Plant).filter(Plant.plant_id == plant_id).first()
    if not plant:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Plant with identifier '{plant_id}' was not found in registry.",
        )
    return plant


@router.get(
    "/current",
    response_model=PlantCurrentWeatherResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Location consent not granted or coordinates missing"},
        404: {"model": ErrorResponse, "description": "Plant not found"},
        502: {"model": ErrorResponse, "description": "Weather service API error"},
        504: {"model": ErrorResponse, "description": "Weather service timeout"},
    },
    summary="Get Current Weather for Registered Plant",
    description="Fetches current ambient meteorological conditions from Open-Meteo for a registered plant specimen with explicit location consent.",
)
def get_current_weather(
    plant_id: str = Query(..., description="Registered plant identifier"),
    persist: bool = Query(True, description="Whether to persist observations in database"),
    db: Session = Depends(get_db),
) -> PlantCurrentWeatherResponse:
    """Returns current weather observation for a consented, registered plant."""
    plant = _get_registered_plant(db, plant_id)

    try:
        current_resp, _, _ = weather_service.refresh_weather_for_plant(
            db=db,
            plant=plant,
            past_days=1,
            forecast_days=1,
            persist=persist,
        )
        return current_resp
    except LocationConsentRequiredError as ce:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(ce),
        )
    except MissingPlantLocationError as me:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(me),
        )
    except WeatherServiceTimeoutError as te:
        raise HTTPException(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            detail=str(te),
        )
    except (WeatherServiceAPIError, WeatherServiceConnectionError, WeatherServiceTimeoutError) as we:
        now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
        cached_obs = environmental_repository.get_hourly_history(db, plant_id, hours=6, until=now_utc)
        if cached_obs:
            latest_o = cached_obs[-1]
            return PlantCurrentWeatherResponse(
                plant_id=plant.plant_id,
                location_tag=plant.location_tag,
                lat_approx=plant.lat_approx,
                lon_approx=plant.lon_approx,
                retrieved_at_utc=latest_o.retrieved_at.strftime("%Y-%m-%dT%H:%M:%SZ") if latest_o.retrieved_at else now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                observed_at_utc=latest_o.observed_at.strftime("%Y-%m-%dT%H:%M:%SZ") if latest_o.observed_at else now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                data_source="Local Meteorological Cache",
                temperature_c=latest_o.temperature_c,
                relative_humidity_pct=latest_o.relative_humidity_pct,
                precipitation_mm=latest_o.precipitation_mm,
                wind_speed_ms=latest_o.wind_speed_ms,
                cloud_cover_pct=latest_o.cloud_cover_pct,
                data_quality_flag=latest_o.data_quality_flag or "OK",
                is_stale=False,
                attribution=weather_service.attribution,
                disclaimer=weather_service.DEFAULT_DISCLAIMER,
            )
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(we),
        )
    except Exception as e:
        logger.error("[EnvironmentalAPI] Unexpected error fetching current weather: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Internal error processing environmental observation: {e}",
        )


@router.get(
    "/history",
    response_model=PlantWeatherHistoryResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Location consent not granted or coordinates missing"},
        404: {"model": ErrorResponse, "description": "Plant not found"},
        502: {"model": ErrorResponse, "description": "Weather service API error"},
        504: {"model": ErrorResponse, "description": "Weather service timeout"},
    },
    summary="Get Hourly Weather History for Registered Plant",
    description="Returns chronological hourly weather history over a specified window (default 72h).",
)
def get_weather_history(
    plant_id: str = Query(..., description="Registered plant identifier"),
    hours: int = Query(72, ge=1, le=168, description="History window duration in hours (1-168)"),
    refresh: bool = Query(False, description="Whether to query provider for latest past observations"),
    db: Session = Depends(get_db),
) -> PlantWeatherHistoryResponse:
    """Returns chronological hourly weather observation history for a plant."""
    plant = _get_registered_plant(db, plant_id)

    try:
        # Validate consent & location
        weather_service.validate_plant_consent_and_location(plant)

        now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
        cutoff_start = now_utc - timedelta(hours=hours)

        # Check existing observations
        existing_obs = environmental_repository.get_hourly_history(db, plant_id, hours=hours, until=now_utc)

        # If refresh requested or insufficient existing observations, fetch from Open-Meteo
        if refresh or len(existing_obs) < (hours * 0.5):
            past_days = min(7, max(1, (hours // 24) + 1))
            weather_service.refresh_weather_for_plant(
                db=db,
                plant=plant,
                past_days=past_days,
                forecast_days=1,
                persist=True,
            )
            existing_obs = environmental_repository.get_hourly_history(db, plant_id, hours=hours, until=now_utc)

        points: List[HourlyWeatherPoint] = []
        for o in existing_obs:
            t_iso = o.observed_at.strftime("%Y-%m-%dT%H:%M:%SZ") if o.observed_at else ""
            points.append(
                HourlyWeatherPoint(
                    timestamp_utc=t_iso,
                    temperature_c=o.temperature_c,
                    relative_humidity_pct=o.relative_humidity_pct,
                    precipitation_mm=o.precipitation_mm,
                    wind_speed_ms=o.wind_speed_ms,
                    cloud_cover_pct=o.cloud_cover_pct,
                    is_forecast=o.is_forecast,
                    data_quality_flag=o.data_quality_flag or "OK",
                )
            )

        avail_count = len(points)
        cov_ratio = round(avail_count / max(1, hours), 3)

        return PlantWeatherHistoryResponse(
            plant_id=plant.plant_id,
            location_tag=plant.location_tag,
            lat_approx=plant.lat_approx,
            lon_approx=plant.lon_approx,
            start_time_utc=cutoff_start.strftime("%Y-%m-%dT%H:%M:%SZ"),
            end_time_utc=now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            total_hours_requested=hours,
            total_hours_available=avail_count,
            coverage_ratio=min(1.0, cov_ratio),
            data_source="Open-Meteo",
            observations=points,
            attribution=weather_service.attribution,
        )

    except LocationConsentRequiredError as ce:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ce))
    except MissingPlantLocationError as me:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(me))
    except WeatherServiceTimeoutError as te:
        raise HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail=str(te))
    except (WeatherServiceAPIError, WeatherServiceConnectionError) as we:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(we))


@router.get(
    "/forecast",
    response_model=PlantWeatherForecastResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Location consent not granted or coordinates missing"},
        404: {"model": ErrorResponse, "description": "Plant not found"},
        502: {"model": ErrorResponse, "description": "Weather service API error"},
        504: {"model": ErrorResponse, "description": "Weather service timeout"},
    },
    summary="Get 7-Day Weather Forecast for Registered Plant",
    description="Fetches 7-day weather forecast with daily summaries and research-pending disease risk indications.",
)
def get_weather_forecast(
    plant_id: str = Query(..., description="Registered plant identifier"),
    days: int = Query(7, ge=1, le=7, description="Forecast horizon in days (1-7)"),
    db: Session = Depends(get_db),
) -> PlantWeatherForecastResponse:
    """Returns 7-day forecast for a registered plant with location consent."""
    plant = _get_registered_plant(db, plant_id)

    try:
        _, hourly_obs, daily_forecasts = weather_service.refresh_weather_for_plant(
            db=db,
            plant=plant,
            past_days=1,
            forecast_days=days,
            persist=True,
        )

        # Slice daily forecast to requested horizon
        sliced_daily = daily_forecasts[:days]

        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        # Convert hourly forecast points
        hourly_forecast_points = [
            HourlyWeatherPoint(
                timestamp_utc=o.observed_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
                temperature_c=o.temperature_c,
                relative_humidity_pct=o.relative_humidity_pct,
                precipitation_mm=o.precipitation_mm,
                wind_speed_ms=o.wind_speed_ms,
                cloud_cover_pct=o.cloud_cover_pct,
                is_forecast=True,
                data_quality_flag=o.data_quality_flag or "OK",
            )
            for o in hourly_obs
            if o.is_forecast
        ]

        return PlantWeatherForecastResponse(
            plant_id=plant.plant_id,
            location_tag=plant.location_tag,
            lat_approx=plant.lat_approx,
            lon_approx=plant.lon_approx,
            forecast_generated_at_utc=now_iso,
            forecast_horizon_days=days,
            data_source="Open-Meteo",
            data_source_type="forecast",
            daily_forecasts=sliced_daily,
            hourly_forecasts=hourly_forecast_points,
            attribution=weather_service.attribution,
            disclaimer=weather_service.DEFAULT_DISCLAIMER,
        )

    except LocationConsentRequiredError as ce:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ce))
    except MissingPlantLocationError as me:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(me))
    except WeatherServiceTimeoutError as te:
        raise HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail=str(te))
    except (WeatherServiceAPIError, WeatherServiceConnectionError) as we:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(we))


@router.get(
    "/assess",
    response_model=PlantEnvironmentalRiskResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Location consent not granted or coordinates missing"},
        404: {"model": ErrorResponse, "description": "Plant not found"},
        422: {"model": ErrorResponse, "description": "Invalid window duration"},
        502: {"model": ErrorResponse, "description": "Weather service API error"},
        504: {"model": ErrorResponse, "description": "Weather service timeout"},
    },
    summary="Assess Environmental Disease Risk for Registered Plant",
    description="Evaluates macroclimatic disease risk for tomato pathogens over exact 24h or 72h windows. "
                "Preserves audit traceability linking assessment to input observations. "
                "Disease rules remain research-pending (Indeterminate) until validated.",
)
def assess_environmental_risk(
    plant_id: str = Query(..., description="Registered plant identifier"),
    window_hours: int = Query(24, description="Evaluation window duration in hours: 24 or 72"),
    assessment_type: Literal["observed", "forecast"] = Query("observed", description="Data provenance: observed or forecast"),
    refresh: bool = Query(False, description="Whether to query provider for latest observations before assessing"),
    persist: bool = Query(True, description="Whether to persist the assessment and audit junction links"),
    db: Session = Depends(get_db),
) -> PlantEnvironmentalRiskResponse:
    """Computes environmental disease risk assessment for a registered plant."""
    actual_window = getattr(window_hours, "default", window_hours)
    actual_type = getattr(assessment_type, "default", assessment_type)
    actual_refresh = getattr(refresh, "default", refresh)
    actual_persist = getattr(persist, "default", persist)

    if actual_window not in (24, 72):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"Invalid window_hours: {actual_window}. Must be exactly 24 or 72 hours.",
        )

    plant = _get_registered_plant(db, plant_id)

    try:
        # Validate consent & location
        weather_service.validate_plant_consent_and_location(plant)

        now_utc = datetime.now(timezone.utc).replace(tzinfo=None)

        if actual_type == "observed":
            # Fetch from DB first
            existing_obs = environmental_repository.get_hourly_history(
                db, plant_id, hours=actual_window, until=now_utc
            )
            # If refresh requested or coverage is low, refresh from Open-Meteo
            if actual_refresh or len(existing_obs) < (actual_window * 0.8):
                past_days = min(7, max(1, (actual_window // 24) + 1))
                try:
                    weather_service.refresh_weather_for_plant(
                        db=db,
                        plant=plant,
                        past_days=past_days,
                        forecast_days=1,
                        persist=True,
                    )
                    existing_obs = environmental_repository.get_hourly_history(
                        db, plant_id, hours=actual_window, until=now_utc
                    )
                except (WeatherServiceAPIError, WeatherServiceConnectionError, WeatherServiceTimeoutError) as we:
                    logger.warning("[Assess] Open-Meteo refresh failed: %s. Using cached observation data.", we)
                    if not existing_obs:
                        raise
            input_obs = existing_obs
            end_eval_time = now_utc

        else:  # forecast
            days_needed = min(7, max(1, (actual_window // 24) + 1))
            existing_fc = environmental_repository.get_hourly_forecast(
                db, plant_id, days=days_needed, from_time=now_utc
            )
            if actual_refresh or len(existing_fc) < (actual_window * 0.8):
                try:
                    weather_service.refresh_weather_for_plant(
                        db=db,
                        plant=plant,
                        past_days=1,
                        forecast_days=days_needed,
                        persist=True,
                    )
                    existing_fc = environmental_repository.get_hourly_forecast(
                        db, plant_id, days=days_needed, from_time=now_utc
                    )
                except (WeatherServiceAPIError, WeatherServiceConnectionError, WeatherServiceTimeoutError) as we:
                    logger.warning("[Assess] Open-Meteo forecast refresh failed: %s. Using cached forecast data.", we)
                    if not existing_fc:
                        raise
            input_obs = existing_fc
            end_eval_time = now_utc + timedelta(hours=actual_window)

        # Execute risk evaluation
        pydantic_resp, orm_entity = risk_engine.assess(
            plant=plant,
            observations=input_obs,
            window_hours=actual_window,
            assessment_type=actual_type,
            end_time=end_eval_time,
        )

        # Slice matching window observations for exact audit-grade traceability linking
        window_obs, _, _ = risk_engine.slice_observation_window(
            observations=input_obs,
            window_hours=window_hours,
            end_time=end_eval_time,
        )

        if persist:
            environmental_repository.save_environmental_assessment(
                db=db,
                assessment=orm_entity,
                input_observations=window_obs,
            )

        return pydantic_resp

    except LocationConsentRequiredError as ce:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ce))
    except MissingPlantLocationError as me:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(me))
    except WeatherServiceTimeoutError as te:
        raise HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail=str(te))
    except (WeatherServiceAPIError, WeatherServiceConnectionError) as we:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(we))
