"""
CROPCARE AI — Farmer Farm & Optional Location Onboarding Endpoints (Stage 3D.6.2)
Module: app.api.farm_endpoints

Implements:
- GET /api/farms
- POST /api/farms
- PATCH /api/farms/{farm_id}/consent (partial, independent consent updates)
"""

from typing import List, Optional

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from app.core.auth import AuthUser, ROLE_FARMER, require_roles
from app.database.session import get_db
from app.services.farm_service import create_farmer_farm, list_farmer_farms, update_farm_consent

farm_router = APIRouter(prefix="/api/farms", tags=["Farmer Farms & Location"])


class FarmCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    farm_name: str = Field(..., min_length=1, max_length=100)
    district: Optional[str] = Field(None, max_length=64)
    taluk: Optional[str] = Field(None, max_length=64)
    village: Optional[str] = Field(None, max_length=100)
    location_consent: bool = False
    consent_weather_autofill: Optional[bool] = None
    consent_aggregated_surveillance: Optional[bool] = None
    lat_approx: Optional[float] = None
    lon_approx: Optional[float] = None
    total_area_acres: Optional[float] = None
    irrigation_source: Optional[str] = Field(None, max_length=32)


class FarmConsentUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    location_consent: Optional[bool] = None
    consent_weather_autofill: Optional[bool] = None
    consent_aggregated_surveillance: Optional[bool] = None
    clear_coordinates_on_revoke: bool = True


class FarmResponse(BaseModel):
    farm_id: str
    farm_name: str
    district: Optional[str] = None
    taluk: Optional[str] = None
    village: Optional[str] = None
    lat_approx: Optional[float] = None
    lon_approx: Optional[float] = None
    has_approx_location: bool
    total_area_acres: Optional[float] = None
    irrigation_source: Optional[str] = None
    location_consent: bool
    consent_weather_autofill: bool
    consent_aggregated_surveillance: bool
    location_consent_updated_at: Optional[str] = None
    created_at: str


class FarmListResponse(BaseModel):
    farms: List[FarmResponse]
    total: int


@farm_router.get(
    "",
    response_model=FarmListResponse,
    status_code=status.HTTP_200_OK,
    summary="List Authenticated Farmer Farms",
)
def get_farms_endpoint(
    current_user: AuthUser = Depends(require_roles(ROLE_FARMER)),
    db: Session = Depends(get_db),
) -> FarmListResponse:
    farms = list_farmer_farms(db=db, auth_user=current_user)
    return FarmListResponse(farms=[FarmResponse(**f) for f in farms], total=len(farms))


@farm_router.post(
    "",
    response_model=FarmResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create Farmer Farm with Optional Location & Independent Consents",
)
def create_farm_endpoint(
    payload: FarmCreateRequest,
    current_user: AuthUser = Depends(require_roles(ROLE_FARMER)),
    db: Session = Depends(get_db),
) -> FarmResponse:
    created = create_farmer_farm(
        db=db,
        auth_user=current_user,
        farm_name=payload.farm_name,
        district=payload.district,
        taluk=payload.taluk,
        village=payload.village,
        location_consent=payload.location_consent,
        consent_weather_autofill=payload.consent_weather_autofill,
        consent_aggregated_surveillance=payload.consent_aggregated_surveillance,
        lat_approx=payload.lat_approx,
        lon_approx=payload.lon_approx,
        total_area_acres=payload.total_area_acres,
        irrigation_source=payload.irrigation_source,
    )
    return FarmResponse(**created)


@farm_router.patch(
    "/{farm_id}/consent",
    response_model=FarmResponse,
    status_code=status.HTTP_200_OK,
    summary="Update or Revoke Independent Farm/User Consent Flags",
)
def update_farm_consent_endpoint(
    farm_id: str,
    payload: FarmConsentUpdateRequest,
    current_user: AuthUser = Depends(require_roles(ROLE_FARMER)),
    db: Session = Depends(get_db),
) -> FarmResponse:
    updated = update_farm_consent(
        db=db,
        auth_user=current_user,
        farm_id=farm_id,
        location_consent=payload.location_consent,
        consent_weather_autofill=payload.consent_weather_autofill,
        consent_aggregated_surveillance=payload.consent_aggregated_surveillance,
        clear_coordinates_on_revoke=payload.clear_coordinates_on_revoke,
    )
    return FarmResponse(**updated)
