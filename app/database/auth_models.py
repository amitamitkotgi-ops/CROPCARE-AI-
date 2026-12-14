"""
CROPCARE AI - Farmer Identity, OTP Challenge & Farm Hierarchy ORM Models
Module: app.database.auth_models

Strictly aligned with the Stage 3B migrated SQLite schema in cropcare_ai.db:
- users
- otp_challenges
- farms
- plots
- crop_batches
"""

from datetime import datetime, timezone
from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Column,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    text,
)
from sqlalchemy.orm import relationship
from app.database.session import Base


def _utc_now() -> datetime:
    """Returns naive UTC datetime matching SQLite DATETIME storage."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class User(Base):
    """Registered farmer account (Table: users)."""

    __tablename__ = "users"

    user_id = Column(String(36), primary_key=True)
    mobile_number = Column(String(15), nullable=False, unique=True, index=True)
    display_name = Column(String(80), nullable=False)
    preferred_language = Column(String(5), nullable=False, default="kn", server_default=text("'kn'"))
    pin_hash = Column(String(255), nullable=False)
    pin_salt = Column(String(64), nullable=False)
    token_version = Column(Integer, nullable=False, default=1, server_default=text("1"))
    failed_pin_attempts = Column(Integer, nullable=False, default=0, server_default=text("0"))
    locked_until = Column(DateTime, nullable=True)

    # Optional location (nullable)
    residential_district = Column(String(64), nullable=True)
    residential_taluk = Column(String(64), nullable=True)
    residential_village = Column(String(100), nullable=True)

    # Disaggregated 4-tier privacy consents
    consent_profile_storage = Column(Boolean, nullable=False, default=False, server_default=text("0"))
    consent_weather_autofill = Column(Boolean, nullable=False, default=False, server_default=text("0"))
    consent_aggregated_surveillance = Column(Boolean, nullable=False, default=False, server_default=text("0"))
    consent_expert_outreach = Column(Boolean, nullable=False, default=False, server_default=text("0"))
    consent_version = Column(String(16), nullable=False, default="v1.0", server_default=text("'v1.0'"))
    consent_updated_at = Column(DateTime, nullable=True)

    role = Column(String(32), nullable=False, default="farmer", server_default=text("'farmer'"))
    is_active = Column(Boolean, nullable=False, default=True, server_default=text("1"))
    created_at = Column(DateTime, nullable=False, default=_utc_now, server_default=text("CURRENT_TIMESTAMP"))
    updated_at = Column(DateTime, nullable=False, default=_utc_now, server_default=text("CURRENT_TIMESTAMP"))

    farms = relationship("Farm", back_populates="owner", passive_deletes="all")

    __table_args__ = (
        CheckConstraint("preferred_language IN ('en', 'kn')", name="ck_users_preferred_language"),
        CheckConstraint("role = 'farmer'", name="ck_users_role_farmer"),
    )


class OTPChallenge(Base):
    """Append-only OTP challenge store (Table: otp_challenges)."""

    __tablename__ = "otp_challenges"

    challenge_id = Column(String(36), primary_key=True)
    mobile_number = Column(String(15), nullable=False)
    purpose = Column(String(16), nullable=False)
    otp_hash = Column(String(128), nullable=False)
    otp_salt = Column(String(64), nullable=False)
    expires_at = Column(DateTime, nullable=False)
    verify_attempts = Column(Integer, nullable=False, default=0, server_default=text("0"))
    is_consumed = Column(Boolean, nullable=False, default=False, server_default=text("0"))
    verification_nonce = Column(String(64), nullable=True)
    nonce_consumed_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, nullable=False, default=_utc_now, server_default=text("CURRENT_TIMESTAMP"))

    __table_args__ = (
        Index("ix_otp_challenges_mobile_created", "mobile_number", "created_at"),
        CheckConstraint("purpose IN ('REGISTER', 'RESET_PIN')", name="ck_otp_purpose"),
    )


class Farm(Base):
    """Operational agricultural holding owned by a farmer (Table: farms)."""

    __tablename__ = "farms"

    farm_id = Column(String(36), primary_key=True)
    user_id = Column(
        String(36),
        ForeignKey("users.user_id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    farm_name = Column(String(100), nullable=False)
    district = Column(String(64), nullable=True)
    taluk = Column(String(64), nullable=True)
    village = Column(String(100), nullable=True)
    lat_approx = Column(Float, nullable=True)
    lon_approx = Column(Float, nullable=True)
    location_consent = Column(Boolean, nullable=False, default=False, server_default=text("0"))
    location_consent_updated_at = Column(DateTime, nullable=True)
    total_area_acres = Column(Float, nullable=True)
    irrigation_source = Column(String(32), nullable=True)
    is_archived = Column(Boolean, nullable=False, default=False, server_default=text("0"))
    created_at = Column(DateTime, nullable=False, default=_utc_now, server_default=text("CURRENT_TIMESTAMP"))
    updated_at = Column(DateTime, nullable=False, default=_utc_now, server_default=text("CURRENT_TIMESTAMP"))

    owner = relationship("User", back_populates="farms")
    plots = relationship("Plot", back_populates="farm", passive_deletes="all")

    __table_args__ = (
        Index("ix_farms_user_location_consent", "user_id", "location_consent"),
    )


class Plot(Base):
    """Field subdivision within a farm (Table: plots)."""

    __tablename__ = "plots"

    plot_id = Column(String(36), primary_key=True)
    farm_id = Column(
        String(36),
        ForeignKey("farms.farm_id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    plot_name = Column(String(100), nullable=False)
    area_acres = Column(Float, nullable=True)
    soil_type = Column(String(64), nullable=True)
    irrigation_type = Column(String(32), nullable=True)
    plot_type = Column(String(32), nullable=False, default="open_field", server_default=text("'open_field'"))
    is_archived = Column(Boolean, nullable=False, default=False, server_default=text("0"))
    created_at = Column(DateTime, nullable=False, default=_utc_now, server_default=text("CURRENT_TIMESTAMP"))
    updated_at = Column(DateTime, nullable=False, default=_utc_now, server_default=text("CURRENT_TIMESTAMP"))

    farm = relationship("Farm", back_populates="plots")
    crop_batches = relationship("CropBatch", back_populates="plot", passive_deletes="all")

    __table_args__ = (
        CheckConstraint("plot_type IN ('open_field', 'polyhouse', 'shade_net')", name="ck_plots_type"),
    )


class CropBatch(Base):
    """Tomato crop batch cultivated in a plot (Table: crop_batches)."""

    __tablename__ = "crop_batches"

    crop_id = Column(String(36), primary_key=True)
    plot_id = Column(
        String(36),
        ForeignKey("plots.plot_id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    crop_name = Column(String(64), nullable=False, default="Tomato", server_default=text("'Tomato'"))
    cultivar = Column(String(100), nullable=True)
    sowing_date = Column(Date, nullable=True)
    growth_stage = Column(String(32), nullable=True)
    status = Column(String(32), nullable=False, default="active", server_default=text("'active'"))
    created_at = Column(DateTime, nullable=False, default=_utc_now, server_default=text("CURRENT_TIMESTAMP"))
    updated_at = Column(DateTime, nullable=False, default=_utc_now, server_default=text("CURRENT_TIMESTAMP"))

    plot = relationship("Plot", back_populates="crop_batches")

    __table_args__ = (
        CheckConstraint("crop_name = 'Tomato'", name="ck_crop_batches_tomato"),
        CheckConstraint("status IN ('active', 'harvested', 'archived')", name="ck_crop_batches_status"),
    )
