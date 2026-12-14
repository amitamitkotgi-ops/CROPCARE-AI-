"""
CROPCARE AI — Farmer Farm & Optional Location Consent Service (Stage 3D.6.2)
Module: app.services.farm_service

Implements independent consent semantics:
- farm.location_consent (per-farm coordinate storage & location processing)
- user.consent_weather_autofill (weather autofill preference)
- user.consent_aggregated_surveillance (aggregated surveillance preference)
"""

import logging
import math
import uuid
from typing import Optional

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from app.core.auth import AuthUser
from app.database.auth_models import Farm, User
from app.services.otp_service import _begin_immediate, _utc_now

logger = logging.getLogger(__name__)


def _clean_optional_text(value: Optional[str], max_len: int, field_label: str) -> Optional[str]:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        return None
    if len(cleaned) > max_len:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"{field_label} must be {max_len} characters or fewer.",
        )
    if any(ord(ch) < 32 for ch in cleaned):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"{field_label} contains invalid control characters.",
        )
    return cleaned


def _serialize_farm(farm: Farm, user: User) -> dict:
    """
    Serializes farm with independent consent flags.
    Never treats previously stored coordinates as consented when farm.location_consent is False.
    """
    has_consented_coords = bool(farm.location_consent) and farm.lat_approx is not None and farm.lon_approx is not None
    return {
        "farm_id": farm.farm_id,
        "farm_name": farm.farm_name,
        "district": farm.district,
        "taluk": farm.taluk,
        "village": farm.village,
        "lat_approx": farm.lat_approx if bool(farm.location_consent) else None,
        "lon_approx": farm.lon_approx if bool(farm.location_consent) else None,
        "has_approx_location": has_consented_coords,
        "total_area_acres": farm.total_area_acres,
        "irrigation_source": farm.irrigation_source,
        "location_consent": bool(farm.location_consent),
        "consent_weather_autofill": bool(user.consent_weather_autofill),
        "consent_aggregated_surveillance": bool(user.consent_aggregated_surveillance),
        "location_consent_updated_at": (
            farm.location_consent_updated_at.strftime("%Y-%m-%dT%H:%M:%SZ")
            if farm.location_consent_updated_at
            else None
        ),
        "created_at": farm.created_at.strftime("%Y-%m-%dT%H:%M:%SZ") if farm.created_at else "",
    }


def list_farmer_farms(db: Session, auth_user: AuthUser) -> list[dict]:
    """Returns non-archived farms owned strictly by the authenticated farmer."""
    user = db.query(User).filter(User.user_id == auth_user.user_id).first()
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Account not found.")
    if not user.is_active:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Account is inactive.")

    farms = (
        db.query(Farm)
        .filter(Farm.user_id == auth_user.user_id, Farm.is_archived.is_(False))
        .order_by(Farm.created_at.desc())
        .all()
    )
    return [_serialize_farm(f, user) for f in farms]


def create_farmer_farm(
    db: Session,
    auth_user: AuthUser,
    farm_name: str,
    district: Optional[str] = None,
    taluk: Optional[str] = None,
    village: Optional[str] = None,
    location_consent: bool = False,
    consent_weather_autofill: Optional[bool] = None,
    consent_aggregated_surveillance: Optional[bool] = None,
    lat_approx: Optional[float] = None,
    lon_approx: Optional[float] = None,
    total_area_acres: Optional[float] = None,
    irrigation_source: Optional[str] = None,
) -> dict:
    """
    Creates a Farm owned by auth_user.user_id with independent consent flags.
    Enforces explicit farm.location_consent before storing rounded (~1.1 km) coordinates.
    """
    cleaned_name = (farm_name or "").strip()
    if not cleaned_name or len(cleaned_name) > 100:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Farm name must be between 1 and 100 characters.",
        )

    c_district = _clean_optional_text(district, 64, "District")
    c_taluk = _clean_optional_text(taluk, 64, "Taluk")
    c_village = _clean_optional_text(village, 100, "Village")
    c_irrigation = _clean_optional_text(irrigation_source, 32, "Irrigation source")

    if c_taluk and not c_district:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Please provide a district when specifying a taluk.",
        )

    if (lat_approx is not None) != (lon_approx is not None):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Both latitude and longitude must be provided together.",
        )

    rounded_lat: Optional[float] = None
    rounded_lon: Optional[float] = None
    if lat_approx is not None and lon_approx is not None:
        if not location_consent:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Location coordinates cannot be stored without explicit location consent.",
            )
        if (
            not math.isfinite(lat_approx)
            or not math.isfinite(lon_approx)
            or lat_approx < -90.0
            or lat_approx > 90.0
            or lon_approx < -180.0
            or lon_approx > 180.0
        ):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Coordinates must be valid finite latitude/longitude values.",
            )
        rounded_lat = round(float(lat_approx), 2)
        rounded_lon = round(float(lon_approx), 2)

    if total_area_acres is not None and (not math.isfinite(total_area_acres) or total_area_acres <= 0):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Total area must be a positive number.",
        )

    now = _utc_now()
    _begin_immediate(db)
    try:
        user = db.query(User).filter(User.user_id == auth_user.user_id).first()
        if user is None:
            db.rollback()
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Account not found.")
        if not user.is_active:
            db.rollback()
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Account is inactive.")

        farm = Farm(
            farm_id=str(uuid.uuid4()),
            user_id=user.user_id,
            farm_name=cleaned_name,
            district=c_district,
            taluk=c_taluk,
            village=c_village,
            lat_approx=rounded_lat,
            lon_approx=rounded_lon,
            location_consent=bool(location_consent),
            location_consent_updated_at=now,
            total_area_acres=total_area_acres,
            irrigation_source=c_irrigation,
            is_archived=False,
            created_at=now,
            updated_at=now,
        )
        db.add(farm)

        user_consent_changed = False
        if consent_weather_autofill is not None:
            user.consent_weather_autofill = bool(consent_weather_autofill)
            user_consent_changed = True
        if consent_aggregated_surveillance is not None:
            user.consent_aggregated_surveillance = bool(consent_aggregated_surveillance)
            user_consent_changed = True
        if user_consent_changed:
            user.consent_updated_at = now
            user.updated_at = now

        db.commit()
        db.refresh(farm)
        db.refresh(user)
    except HTTPException:
        raise
    except Exception as exc:
        db.rollback()
        raise RuntimeError(f"Failed to create farm: {exc}") from exc

    logger.info("[FARM] Created farm_id=%s user_id=%s location_consent=%s", farm.farm_id, user.user_id, bool(location_consent))
    return _serialize_farm(farm, user)


def update_farm_consent(
    db: Session,
    auth_user: AuthUser,
    farm_id: str,
    location_consent: Optional[bool] = None,
    consent_weather_autofill: Optional[bool] = None,
    consent_aggregated_surveillance: Optional[bool] = None,
    clear_coordinates_on_revoke: bool = True,
) -> dict:
    """
    Partially updates only explicitly supplied consent fields.
    Never overwrites unrelated consent flags with defaults.
    Clears stored coordinates when location_consent is revoked.
    """
    if (
        location_consent is None
        and consent_weather_autofill is None
        and consent_aggregated_surveillance is None
    ):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="At least one consent field must be explicitly provided.",
        )

    now = _utc_now()
    _begin_immediate(db)
    try:
        user = db.query(User).filter(User.user_id == auth_user.user_id).first()
        if user is None:
            db.rollback()
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Account not found.")
        if not user.is_active:
            db.rollback()
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Account is inactive.")

        farm = db.query(Farm).filter(Farm.farm_id == farm_id, Farm.is_archived.is_(False)).first()
        if farm is None:
            db.rollback()
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Farm not found.")
        if farm.user_id != auth_user.user_id:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have permission to modify this farm.",
            )

        changed_fields = []
        if location_consent is not None:
            farm.location_consent = bool(location_consent)
            farm.location_consent_updated_at = now
            changed_fields.append("location_consent")
            if not location_consent and clear_coordinates_on_revoke:
                farm.lat_approx = None
                farm.lon_approx = None
            farm.updated_at = now

        user_changed = False
        if consent_weather_autofill is not None:
            user.consent_weather_autofill = bool(consent_weather_autofill)
            changed_fields.append("consent_weather_autofill")
            user_changed = True
        if consent_aggregated_surveillance is not None:
            user.consent_aggregated_surveillance = bool(consent_aggregated_surveillance)
            changed_fields.append("consent_aggregated_surveillance")
            user_changed = True
        if user_changed:
            user.consent_updated_at = now
            user.updated_at = now

        db.commit()
        db.refresh(farm)
        db.refresh(user)
    except HTTPException:
        raise
    except Exception as exc:
        db.rollback()
        raise RuntimeError(f"Failed to update farm consent: {exc}") from exc

    logger.info("[FARM] Updated consent farm_id=%s changed_fields=%s", farm.farm_id, ",".join(changed_fields))
    return _serialize_farm(farm, user)
