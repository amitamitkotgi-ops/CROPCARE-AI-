"""
CROPCARE AI - Environmental Intelligence ORM Models
Module: app.database.environmental_models

Defines SQLAlchemy ORM models for Environmental Intelligence (Phase 7, Stage 7.2):
1. HourlyEnvironmentalObservation: Point-in-time hourly meteorological observation from Open-Meteo.
2. EnvironmentalAssessment: Multi-pathogen disease risk assessment evaluated across an hourly observation window.
3. AssessmentObservationItem: Association entity ensuring 100% audit-grade traceability between assessments and exact observations.

All models inherit from declarative Base configured in app.database.session.
"""

from datetime import datetime, timezone
from sqlalchemy import (
    Column,
    Integer,
    String,
    Float,
    Boolean,
    DateTime,
    Text,
    ForeignKey,
    CheckConstraint,
    UniqueConstraint,
    Index,
    text,
)
from sqlalchemy.orm import relationship
from app.database.session import Base


def _utc_now():
    """Returns naive UTC datetime for database timestamp defaults."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class AssessmentObservationItem(Base):
    """
    SQLAlchemy ORM model linking EnvironmentalAssessment to exact HourlyEnvironmentalObservation records.
    Provides strict input-observation traceability required by Architecture v3.0.
    Table: assessment_observation_items
    """
    __tablename__ = "assessment_observation_items"

    id = Column(Integer, primary_key=True, autoincrement=True, index=True)
    assessment_id = Column(
        String(36),
        ForeignKey("environmental_assessments.assessment_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
        comment="UUID identifier of the environmental risk assessment",
    )
    observation_id = Column(
        String(36),
        ForeignKey("environmental_observations.observation_id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
        comment="UUID identifier of the exact hourly observation used in the assessment window. RESTRICT deletion preserves historical auditability.",
    )
    created_at = Column(
        DateTime,
        nullable=False,
        default=_utc_now,
        comment="UTC timestamp when link was established",
    )

    __table_args__ = (
        UniqueConstraint(
            "assessment_id",
            "observation_id",
            name="uq_assessment_observation_item",
        ),
        Index("idx_assessment_obs_link", "assessment_id", "observation_id"),
    )

    def __repr__(self) -> str:
        return f"<AssessmentObservationItem assessment_id={self.assessment_id!r} observation_id={self.observation_id!r}>"


class HourlyEnvironmentalObservation(Base):
    """
    SQLAlchemy ORM model for an hourly meteorological observation from Open-Meteo.
    Table: environmental_observations
    """
    __tablename__ = "environmental_observations"

    id = Column(Integer, primary_key=True, autoincrement=True, index=True)
    observation_id = Column(
        String(36),
        unique=True,
        nullable=False,
        index=True,
        comment="UUID4 uniquely identifying this hourly observation event",
    )
    plant_id = Column(
        String(36),
        ForeignKey("plants.plant_id", ondelete="SET NULL"),
        nullable=True,
        index=True,
        comment="Optional reference to registered Plant specimen. NULL for unlinked queries",
    )
    farm_id = Column(
        String(36),
        ForeignKey("farms.farm_id", ondelete="RESTRICT"),
        nullable=True,
        index=True,
        comment="Optional reference to registered Farm. NULL for historical/unlinked queries",
    )
    location_label = Column(
        String(100),
        nullable=True,
        comment="Human-readable field, bed, or greenhouse label",
    )
    lat_approx = Column(
        Float,
        nullable=True,
        comment="Approximate latitude rounded to 2 decimal places (~1.1 km)",
    )
    lon_approx = Column(
        Float,
        nullable=True,
        comment="Approximate longitude rounded to 2 decimal places (~1.1 km)",
    )
    source_api = Column(
        String(30),
        nullable=False,
        default="open_meteo",
        comment="Weather data provider (strictly 'open_meteo')",
    )
    observed_at = Column(
        DateTime,
        nullable=False,
        index=True,
        comment="UTC hour timestamp of meteorological observation or forecast step",
    )
    retrieved_at = Column(
        DateTime,
        nullable=False,
        default=_utc_now,
        comment="UTC timestamp when observation payload was retrieved from Open-Meteo",
    )
    temperature_c = Column(
        Float,
        nullable=True,
        comment="Ambient air temperature at 2 metres (°C)",
    )
    relative_humidity_pct = Column(
        Float,
        nullable=True,
        comment="Relative humidity at 2 metres (0-100%). Ambient macroclimate, NOT leaf wetness",
    )
    precipitation_mm = Column(
        Float,
        nullable=True,
        comment="Precipitation accumulated in preceding hour (mm)",
    )
    wind_speed_ms = Column(
        Float,
        nullable=True,
        comment="Wind speed at 10 metres (m/s)",
    )
    cloud_cover_pct = Column(
        Float,
        nullable=True,
        comment="Total cloud cover percentage (0-100%)",
    )
    is_forecast = Column(
        Boolean,
        nullable=False,
        default=False,
        comment="True if value is a forward-looking forecast; False if observed analysis",
    )
    data_quality_flag = Column(
        String(20),
        nullable=False,
        default="OK",
        comment="Data quality indicator ('OK', 'STALE', 'PARTIAL', 'MISSING')",
    )
    raw_payload_json = Column(
        Text,
        nullable=True,
        comment="Sanitized raw API response payload snippet for auditability",
    )
    created_at = Column(
        DateTime,
        nullable=False,
        default=_utc_now,
        comment="UTC timestamp when record was persisted",
    )

    # Relationships
    plant = relationship("Plant", back_populates="environmental_observations")
    assessments = relationship(
        "EnvironmentalAssessment",
        secondary="assessment_observation_items",
        back_populates="observations",
        passive_deletes=True,
    )

    __table_args__ = (
        # 1. Deduplication for registered plant observations (plant_id IS NOT NULL)
        Index(
            "uq_obs_plant_observed_forecast",
            "plant_id",
            "observed_at",
            "is_forecast",
            unique=True,
            sqlite_where=text("plant_id IS NOT NULL"),
        ),
        # 2. Deduplication for unlinked coordinate-based observations (plant_id IS NULL)
        Index(
            "uq_obs_coords_observed_forecast",
            "source_api",
            "lat_approx",
            "lon_approx",
            "observed_at",
            "is_forecast",
            unique=True,
            sqlite_where=text("plant_id IS NULL AND lat_approx IS NOT NULL AND lon_approx IS NOT NULL"),
        ),
        Index("idx_env_obs_plant_time", "plant_id", "observed_at"),
        Index("idx_env_obs_coords_time", "lat_approx", "lon_approx", "observed_at"),
        CheckConstraint(
            "relative_humidity_pct IS NULL OR (relative_humidity_pct >= 0.0 AND relative_humidity_pct <= 100.0)",
            name="check_obs_humidity_range",
        ),
        CheckConstraint(
            "temperature_c IS NULL OR (temperature_c >= -40.0 AND temperature_c <= 60.0)",
            name="check_obs_temperature_range",
        ),
        CheckConstraint(
            "precipitation_mm IS NULL OR precipitation_mm >= 0.0",
            name="check_obs_precipitation_range",
        ),
        CheckConstraint(
            "wind_speed_ms IS NULL OR wind_speed_ms >= 0.0",
            name="check_obs_wind_speed_range",
        ),
        CheckConstraint(
            "cloud_cover_pct IS NULL OR (cloud_cover_pct >= 0.0 AND cloud_cover_pct <= 100.0)",
            name="check_obs_cloud_cover_range",
        ),
    )

    def __repr__(self) -> str:
        return (
            f"<HourlyEnvironmentalObservation id={self.id} observation_id={self.observation_id!r} "
            f"plant_id={self.plant_id!r} time={self.observed_at} temp={self.temperature_c}>"
        )


class EnvironmentalAssessment(Base):
    """
    SQLAlchemy ORM model for a multi-pathogen environmental disease risk assessment.
    Table: environmental_assessments
    """
    __tablename__ = "environmental_assessments"

    id = Column(Integer, primary_key=True, autoincrement=True, index=True)
    assessment_id = Column(
        String(36),
        unique=True,
        nullable=False,
        index=True,
        comment="UUID4 uniquely identifying this risk assessment computation",
    )
    plant_id = Column(
        String(36),
        ForeignKey("plants.plant_id", ondelete="SET NULL"),
        nullable=True,
        index=True,
        comment="Registered Plant specimen identifier",
    )
    farm_id = Column(
        String(36),
        ForeignKey("farms.farm_id", ondelete="RESTRICT"),
        nullable=True,
        index=True,
        comment="Optional reference to registered Farm. NULL for historical/unlinked queries",
    )
    location_tag = Column(
        String(60),
        nullable=True,
        comment="Plot or bed identifier",
    )
    lat_approx = Column(
        Float,
        nullable=True,
        comment="Approximate latitude (rounded to 2 decimal places)",
    )
    lon_approx = Column(
        Float,
        nullable=True,
        comment="Approximate longitude (rounded to 2 decimal places)",
    )
    assessed_at = Column(
        DateTime,
        nullable=False,
        default=_utc_now,
        index=True,
        comment="UTC timestamp when assessment was calculated",
    )
    assessment_window_start = Column(
        DateTime,
        nullable=False,
        comment="UTC timestamp of the start of the hourly observation window",
    )
    assessment_window_end = Column(
        DateTime,
        nullable=False,
        comment="UTC timestamp of the end of the hourly observation window",
    )
    window_hours = Column(
        Integer,
        nullable=False,
        default=24,
        comment="Duration of evaluation window in hours (typically 24 or 72)",
    )
    observations_used = Column(
        Integer,
        nullable=False,
        default=0,
        comment="Total count of hourly observation records evaluated in window",
    )
    coverage_ratio = Column(
        Float,
        nullable=False,
        default=0.0,
        comment="Ratio of valid hourly observations to expected hours [0.0, 1.0]",
    )
    is_sufficient_coverage = Column(
        Boolean,
        nullable=False,
        default=False,
        comment="True if coverage_ratio meets or exceeds threshold (>= 0.80)",
    )
    assessment_type = Column(
        String(20),
        nullable=False,
        default="observed",
        comment="Provenance of inputs: 'observed' or 'forecast'",
    )
    engine_version = Column(
        String(20),
        nullable=False,
        default="3.0.0",
        comment="Environmental risk engine version identifier",
    )
    overall_risk_level = Column(
        String(20),
        nullable=False,
        default="Indeterminate",
        comment="Composite provisional risk level ('Low', 'Moderate', 'High', 'Indeterminate')",
    )
    disease_evaluations_json = Column(
        Text,
        nullable=False,
        default="{}",
        comment="JSON dictionary of per-disease rule evaluation outcomes",
    )
    active_warnings_json = Column(
        Text,
        nullable=False,
        default="[]",
        comment="JSON list of active agronomic risk alerts",
    )
    data_quality_notes_json = Column(
        Text,
        nullable=False,
        default="[]",
        comment="JSON list of data quality notes, gaps, or staleness flags",
    )
    provisional_disclaimer = Column(
        Text,
        nullable=False,
        comment="Mandatory disclaimer: environmental suitability != confirmed biological infection",
    )
    attribution = Column(
        String(255),
        nullable=False,
        default="Weather data provided by Open-Meteo.com under CC BY 4.0 license.",
        comment="Open-Meteo CC BY 4.0 attribution statement",
    )
    created_at = Column(
        DateTime,
        nullable=False,
        default=_utc_now,
        comment="UTC timestamp when record was persisted",
    )

    # Relationships
    plant = relationship("Plant", back_populates="environmental_assessments")
    observations = relationship(
        "HourlyEnvironmentalObservation",
        secondary="assessment_observation_items",
        back_populates="assessments",
        passive_deletes=True,
    )

    __table_args__ = (
        Index("idx_env_assessment_plant_time", "plant_id", "assessed_at"),
        CheckConstraint(
            "assessment_type IN ('observed', 'forecast')",
            name="check_assessment_type",
        ),
        CheckConstraint(
            "overall_risk_level IN ('Low', 'Moderate', 'High', 'Indeterminate')",
            name="check_overall_risk_level",
        ),
        CheckConstraint(
            "coverage_ratio >= 0.0 AND coverage_ratio <= 1.0",
            name="check_coverage_ratio_range",
        ),
    )

    def __repr__(self) -> str:
        return (
            f"<EnvironmentalAssessment id={self.id} assessment_id={self.assessment_id!r} "
            f"plant_id={self.plant_id!r} type={self.assessment_type!r} risk={self.overall_risk_level!r}>"
        )

