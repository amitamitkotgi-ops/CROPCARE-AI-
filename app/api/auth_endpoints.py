"""
CROPCARE AI — Farmer OTP Registration, PIN Setup, Login, Logout & Reset Endpoints (Stages 3C.2 & 3C.3)
Module: app.api.auth_endpoints

Implements:
- POST /api/auth/farmer/register
- POST /api/auth/farmer/verify-otp
- POST /api/auth/farmer/set-pin
- POST /api/auth/farmer/login
- POST /api/auth/farmer/logout
- POST /api/auth/farmer/reset-pin/request-otp
- POST /api/auth/farmer/reset-pin/verify-otp
- POST /api/auth/farmer/reset-pin/confirm
"""

import hmac
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from app.core.auth import (
    AuthUser,
    ROLE_FARMER,
    SCOPE_API_ACCESS,
    create_access_token,
    get_current_user,
    require_roles,
)
from app.core.config import settings
from app.database.session import get_db
from app.services.farmer_auth_service import (
    confirm_farmer_pin_reset,
    get_farmer_profile,
    login_farmer_with_pin,
    logout_farmer,
    set_farmer_pin,
    update_farmer_profile,
)
from app.services.otp_service import (
    request_pin_reset_otp,
    request_registration_otp,
    verify_pin_reset_otp,
    verify_registration_otp,
)

farmer_auth_router = APIRouter(prefix="/api/auth/farmer", tags=["Farmer Authentication"])
_bearer_scheme = HTTPBearer(auto_error=False)


class FarmerRegisterOTPRequest(BaseModel):
    mobile_number: str = Field(..., min_length=10, max_length=20, description="10-digit Indian mobile number")


class FarmerRegisterOTPResponse(BaseModel):
    challenge_id: str
    purpose: str
    expires_in_seconds: int
    resend_cooldown_seconds: int
    delivery_status: str
    message: str


class FarmerVerifyOTPRequest(BaseModel):
    challenge_id: str = Field(..., min_length=1, max_length=64)
    otp_code: str = Field(..., min_length=6, max_length=6, pattern=r"^\d{6}$")


class FarmerVerifyOTPResponse(BaseModel):
    verified: bool
    challenge_id: str
    purpose: str
    next_step: str
    verification_token: str
    expires_in_seconds: int
    message: str


class FarmerSetPINRequest(BaseModel):
    pin: str = Field(..., min_length=4, max_length=4, pattern=r"^\d{4}$")
    display_name: str = Field("Farmer", min_length=1, max_length=80)
    preferred_language: str = Field("kn", min_length=2, max_length=5)


class FarmerLoginRequest(BaseModel):
    mobile_number: str = Field(..., min_length=10, max_length=20)
    pin: str = Field(..., min_length=4, max_length=4, pattern=r"^\d{4}$")


class FarmerDemoLoginRequest(BaseModel):
    user_id: str = Field(..., min_length=1, max_length=40)
    password: str = Field(..., min_length=1, max_length=64)


class FarmerDemoStatusResponse(BaseModel):
    local_demo_enabled: bool


class FarmerAuthTokenResponse(BaseModel):
    access_token: str
    token_type: str
    expires_in_seconds: int
    user_id: str
    role: str
    display_name: str
    preferred_language: str


class FarmerLogoutResponse(BaseModel):
    logged_out: bool
    message: str


class FarmerResetPINConfirmRequest(BaseModel):
    new_pin: str = Field(..., min_length=4, max_length=4, pattern=r"^\d{4}$")


class FarmerResetPINConfirmResponse(BaseModel):
    reset_completed: bool
    message: str


class FarmerProfileResponse(BaseModel):
    full_name: str
    mobile_number: str
    preferred_language: str
    account_status: str
    is_active: bool


class FarmerProfileUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    full_name: Optional[str] = Field(None, min_length=1, max_length=80)
    preferred_language: Optional[str] = Field(None, min_length=2, max_length=5)


def _extract_bearer_token(credentials: Optional[HTTPAuthorizationCredentials]) -> str:
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authorization Bearer token is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return credentials.credentials


def _call_auth_service(fn, *args, **kwargs):
    """Maps missing/misconfigured server auth secrets to 503 instead of unhandled HTTP 500."""
    try:
        return fn(*args, **kwargs)
    except RuntimeError as exc:
        msg = str(exc)
        if any(tok in msg for tok in ("is not configured", "Weak or placeholder", "Mock SMS provider")):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=(
                    "Authentication service is not configured on the server. "
                    "Set CROPCARE_AUTH_SECRET_KEY, CROPCARE_OTP_PEPPER, and CROPCARE_PIN_PEPPER in .env."
                ),
            ) from exc
        raise


@farmer_auth_router.post(
    "/register",
    response_model=FarmerRegisterOTPResponse,
    status_code=status.HTTP_200_OK,
    summary="Request Farmer Registration OTP",
    description="Validates mobile number, enforces persistent rate limits, and dispatches a 6-digit OTP.",
)
def register_farmer_otp(
    payload: FarmerRegisterOTPRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> FarmerRegisterOTPResponse:
    client_ip = request.client.host if request.client else "127.0.0.1"
    result = _call_auth_service(
        request_registration_otp,
        db=db,
        raw_mobile=payload.mobile_number,
        client_ip=client_ip,
    )
    return FarmerRegisterOTPResponse(**result)


@farmer_auth_router.post(
    "/verify-otp",
    response_model=FarmerVerifyOTPResponse,
    status_code=status.HTTP_200_OK,
    summary="Verify Farmer Registration OTP",
    description="Atomically verifies the 6-digit OTP challenge and returns a short-lived PIN-setup token.",
)
def verify_farmer_otp(
    payload: FarmerVerifyOTPRequest,
    db: Session = Depends(get_db),
) -> FarmerVerifyOTPResponse:
    result = _call_auth_service(
        verify_registration_otp,
        db=db,
        challenge_id=payload.challenge_id,
        otp_code=payload.otp_code,
    )
    return FarmerVerifyOTPResponse(**result)


@farmer_auth_router.post(
    "/set-pin",
    response_model=FarmerAuthTokenResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Complete Farmer Registration with 4-Digit PIN",
    description="Requires a valid pin_setup Bearer token, consumes verification nonce, creates farmer account, and issues api_access JWT.",
)
def set_farmer_pin_endpoint(
    payload: FarmerSetPINRequest,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
    db: Session = Depends(get_db),
) -> FarmerAuthTokenResponse:
    token = _extract_bearer_token(credentials)
    result = _call_auth_service(
        set_farmer_pin,
        db=db,
        verification_token=token,
        pin=payload.pin,
        display_name=payload.display_name,
        preferred_language=payload.preferred_language,
    )
    return FarmerAuthTokenResponse(**result)


@farmer_auth_router.post(
    "/login",
    response_model=FarmerAuthTokenResponse,
    status_code=status.HTTP_200_OK,
    summary="Farmer Login with Mobile Number & 4-Digit PIN",
    description="Authenticates farmer credentials with persistent IP throttling and 5-attempt account lockout.",
)
def login_farmer_endpoint(
    payload: FarmerLoginRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> FarmerAuthTokenResponse:
    client_ip = request.client.host if request.client else "127.0.0.1"
    result = _call_auth_service(
        login_farmer_with_pin,
        db=db,
        raw_mobile=payload.mobile_number,
        pin=payload.pin,
        client_ip=client_ip,
    )
    return FarmerAuthTokenResponse(**result)


@farmer_auth_router.get(
    "/demo-status",
    response_model=FarmerDemoStatusResponse,
    status_code=status.HTTP_200_OK,
    summary="Check Local Demo Mode Availability",
    description="Returns whether non-production local demo login is enabled (never exposes credentials).",
)
def get_demo_status_endpoint() -> FarmerDemoStatusResponse:
    return FarmerDemoStatusResponse(local_demo_enabled=settings.is_local_demo_enabled())


@farmer_auth_router.post(
    "/demo-login",
    response_model=FarmerAuthTokenResponse,
    status_code=status.HTTP_200_OK,
    summary="Local Development Demo Farmer Login",
    description="Issues a Farmer session token for local demo testing only. Strictly disabled in production.",
)
def demo_login_farmer_endpoint(payload: FarmerDemoLoginRequest) -> FarmerAuthTokenResponse:
    if not settings.is_local_demo_enabled():
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Local demo login is disabled.",
        )
    if not (
        hmac.compare_digest(payload.user_id.strip(), "demo")
        and hmac.compare_digest(payload.password, "demo")
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid demo credentials.",
        )
    ttl_seconds = int(settings.ACCESS_TOKEN_EXPIRE_MINUTES) * 60
    token = _call_auth_service(
        create_access_token,
        user_id="demo-farmer-local",
        role=ROLE_FARMER,
        display_name="Demo Farmer",
        scope=SCOPE_API_ACCESS,
        token_version=1,
        auth_source="demo",
    )
    return FarmerAuthTokenResponse(
        access_token=token,
        token_type="bearer",
        expires_in_seconds=ttl_seconds,
        user_id="demo-farmer-local",
        role=ROLE_FARMER,
        display_name="Demo Farmer",
        preferred_language="en",
    )


@farmer_auth_router.post(
    "/logout",
    response_model=FarmerLogoutResponse,
    status_code=status.HTTP_200_OK,
    summary="Farmer Logout & Session Revocation",
    description="Requires a valid api_access Bearer token and increments token_version to revoke active sessions.",
)
def logout_farmer_endpoint(
    current_user: AuthUser = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> FarmerLogoutResponse:
    result = logout_farmer(db=db, auth_user=current_user)
    return FarmerLogoutResponse(**result)


@farmer_auth_router.post(
    "/reset-pin/request-otp",
    response_model=FarmerRegisterOTPResponse,
    status_code=status.HTTP_200_OK,
    summary="Request Farmer PIN Reset OTP",
    description="Dispatches a RESET_PIN OTP challenge with persistent rate limits and anti-enumeration response.",
)
def request_pin_reset_otp_endpoint(
    payload: FarmerRegisterOTPRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> FarmerRegisterOTPResponse:
    client_ip = request.client.host if request.client else "127.0.0.1"
    result = _call_auth_service(
        request_pin_reset_otp,
        db=db,
        raw_mobile=payload.mobile_number,
        client_ip=client_ip,
    )
    return FarmerRegisterOTPResponse(**result)


@farmer_auth_router.post(
    "/reset-pin/verify-otp",
    response_model=FarmerVerifyOTPResponse,
    status_code=status.HTTP_200_OK,
    summary="Verify Farmer PIN Reset OTP",
    description="Atomically verifies a RESET_PIN OTP challenge and issues a short-lived pin_reset token.",
)
def verify_pin_reset_otp_endpoint(
    payload: FarmerVerifyOTPRequest,
    db: Session = Depends(get_db),
) -> FarmerVerifyOTPResponse:
    result = _call_auth_service(
        verify_pin_reset_otp,
        db=db,
        challenge_id=payload.challenge_id,
        otp_code=payload.otp_code,
    )
    return FarmerVerifyOTPResponse(**result)


@farmer_auth_router.post(
    "/reset-pin/confirm",
    response_model=FarmerResetPINConfirmResponse,
    status_code=status.HTTP_200_OK,
    summary="Confirm Farmer PIN Reset",
    description="Requires a valid pin_reset Bearer token, updates PIN, clears lockout, and invalidates prior sessions.",
)
def confirm_pin_reset_endpoint(
    payload: FarmerResetPINConfirmRequest,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
    db: Session = Depends(get_db),
) -> FarmerResetPINConfirmResponse:
    token = _extract_bearer_token(credentials)
    result = _call_auth_service(
        confirm_farmer_pin_reset,
        db=db,
        reset_token=token,
        new_pin=payload.new_pin,
    )
    return FarmerResetPINConfirmResponse(**result)


@farmer_auth_router.get(
    "/me",
    response_model=FarmerProfileResponse,
    status_code=status.HTTP_200_OK,
    summary="Get Authenticated Farmer Profile",
    description="Returns safe profile fields for the authenticated farmer account.",
)
def get_farmer_me_endpoint(
    current_user: AuthUser = Depends(require_roles(ROLE_FARMER)),
    db: Session = Depends(get_db),
) -> FarmerProfileResponse:
    result = get_farmer_profile(db=db, auth_user=current_user)
    return FarmerProfileResponse(**result)


@farmer_auth_router.patch(
    "/profile",
    response_model=FarmerProfileResponse,
    status_code=status.HTTP_200_OK,
    summary="Update Authenticated Farmer Profile",
    description="Updates full_name and/or preferred_language ('en' or 'kn') for the authenticated farmer.",
)
def update_farmer_profile_endpoint(
    payload: FarmerProfileUpdateRequest,
    current_user: AuthUser = Depends(require_roles(ROLE_FARMER)),
    db: Session = Depends(get_db),
) -> FarmerProfileResponse:
    result = update_farmer_profile(
        db=db,
        auth_user=current_user,
        full_name=payload.full_name,
        preferred_language=payload.preferred_language,
    )
    return FarmerProfileResponse(**result)
