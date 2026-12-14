"""
CROPCARE AI — Farmer PIN Authentication, Lockout, Logout & Reset Service (Stage 3C.3)
Module: app.services.farmer_auth_service

Implements:
- First-time farmer PIN setup after OTP verification (scope="pin_setup")
- Farmer mobile + 4-digit PIN login with persistent account lockout & IP throttling
- Farmer logout / session revocation via atomic token_version increment
- Farmer PIN reset confirmation after RESET_PIN OTP verification (scope="pin_reset")
"""

import logging
import re
import uuid
from datetime import timedelta
from typing import Optional

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from app.core.auth import (
    AuthUser,
    ROLE_FARMER,
    SCOPE_API_ACCESS,
    SCOPE_PIN_RESET,
    SCOPE_PIN_SETUP,
    create_access_token,
    decode_token_with_claims,
    hash_pin,
    validate_pin_policy,
    verify_pin,
)
from app.core.config import settings
from app.database.auth_models import OTPChallenge, User
from app.services.otp_service import (
    IPRateLimitStore,
    PURPOSE_REGISTER,
    PURPOSE_RESET_PIN,
    _begin_immediate,
    _hmac_keyed_id,
    _utc_now,
    normalize_mobile_number,
)

logger = logging.getLogger(__name__)

MAX_CONSECUTIVE_PIN_FAILURES = 5
ACCOUNT_LOCKOUT_MINUTES = 15
ALLOWED_LANGUAGES = {"en", "kn"}


def _consume_verification_nonce(
    db: Session,
    challenge_id: str,
    mobile_number: str,
    expected_purpose: str,
    nonce: str,
    now,
) -> None:
    """Atomically marks an OTP verification nonce as consumed; fails closed on reuse or mismatch."""
    updated = (
        db.query(OTPChallenge)
        .filter(
            OTPChallenge.challenge_id == challenge_id,
            OTPChallenge.mobile_number == mobile_number,
            OTPChallenge.purpose == expected_purpose,
            OTPChallenge.is_consumed.is_(True),
            OTPChallenge.verification_nonce == nonce,
            OTPChallenge.nonce_consumed_at.is_(None),
        )
        .update({"nonce_consumed_at": now}, synchronize_session=False)
    )
    if updated != 1:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Verification token is invalid, expired, or has already been used.",
        )


def _issue_farmer_api_token(user: User) -> dict:
    """Issues a DB-backed api_access JWT for an authenticated farmer account."""
    access_token = create_access_token(
        user_id=user.user_id,
        role=ROLE_FARMER,
        display_name=user.display_name,
        scope=SCOPE_API_ACCESS,
        token_version=int(user.token_version),
        auth_source="db",
    )
    return {
        "access_token": access_token,
        "token_type": "bearer",
        "expires_in_seconds": settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        "user_id": user.user_id,
        "role": ROLE_FARMER,
        "display_name": user.display_name,
        "preferred_language": user.preferred_language,
    }


def set_farmer_pin(
    db: Session,
    verification_token: str,
    pin: str,
    display_name: str = "Farmer",
    preferred_language: str = "kn",
) -> dict:
    """
    Completes first-time farmer registration by validating a short-lived pin_setup token,
    atomically consuming the OTP verification nonce, enforcing PIN policy, hashing the PIN,
    creating the farmer account server-side with role='farmer', and issuing an api_access JWT.
    """
    auth_user, claims = decode_token_with_claims(
        verification_token,
        expected_scope=SCOPE_PIN_SETUP,
    )
    cid = claims.get("cid")
    nonce = claims.get("nonce")
    purpose = claims.get("purpose")
    mobile_number = auth_user.user_id

    if purpose != PURPOSE_REGISTER or not isinstance(cid, str) or not cid or not isinstance(nonce, str) or not nonce:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid PIN setup authorization.",
        )

    lang = (preferred_language or "kn").strip().lower()
    if lang not in ALLOWED_LANGUAGES:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Preferred language must be 'en' or 'kn'.",
        )
    cleaned_name = (display_name or "Farmer").strip() or "Farmer"
    if len(cleaned_name) > 80:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Display name must be 80 characters or fewer.",
        )

    try:
        validate_pin_policy(pin, mobile_number=mobile_number)
    except ValueError as err:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(err))

    pin_salt, pin_hash = hash_pin(pin)
    now = _utc_now()
    user_id = str(uuid.uuid4())

    _begin_immediate(db)
    try:
        _consume_verification_nonce(
            db=db,
            challenge_id=cid,
            mobile_number=mobile_number,
            expected_purpose=PURPOSE_REGISTER,
            nonce=nonce,
            now=now,
        )

        existing = db.query(User).filter(User.mobile_number == mobile_number).first()
        if existing is not None:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Unable to complete registration for this mobile number.",
            )

        user = User(
            user_id=user_id,
            mobile_number=mobile_number,
            display_name=cleaned_name,
            preferred_language=lang,
            pin_hash=pin_hash,
            pin_salt=pin_salt,
            token_version=1,
            failed_pin_attempts=0,
            locked_until=None,
            role="farmer",
            is_active=True,
            created_at=now,
            updated_at=now,
        )
        db.add(user)
        db.commit()
        db.refresh(user)
    except HTTPException:
        raise
    except Exception as exc:
        db.rollback()
        raise RuntimeError(f"Failed to complete farmer PIN setup: {exc}") from exc

    logger.info(
        "[AUTH] Farmer account registered user_id=%s mobile_hmac=%s",
        user.user_id,
        _hmac_keyed_id(mobile_number),
    )
    return _issue_farmer_api_token(user)


def login_farmer_with_pin(
    db: Session,
    raw_mobile: str,
    pin: str,
    client_ip: str = "127.0.0.1",
    ip_store: Optional[IPRateLimitStore] = None,
) -> dict:
    """
    Authenticates a farmer using normalized mobile number and 4-digit PIN.
    Enforces persistent per-IP throttling, atomic 5-attempt lockout (15 minutes),
    salt consistency, and generic anti-enumeration errors.
    """
    try:
        mobile_number = normalize_mobile_number(raw_mobile)
    except ValueError as err:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(err))

    if not isinstance(pin, str) or not re.fullmatch(r"\d{4}", pin):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="PIN must be exactly 4 numeric digits.",
        )

    store = ip_store or IPRateLimitStore()
    store.check_and_record_login(client_ip)

    now = _utc_now()
    _begin_immediate(db)
    try:
        user = db.query(User).filter(User.mobile_number == mobile_number).first()
        if user is None or not user.is_active:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid mobile number or PIN.",
            )

        if user.locked_until is not None:
            if user.locked_until > now:
                db.rollback()
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Account temporarily locked due to too many failed attempts. Please try again later.",
                )
            # Lockout window expired: reset counter before verifying this attempt
            user.locked_until = None
            user.failed_pin_attempts = 0

        pin_valid = False
        if isinstance(user.pin_salt, str) and user.pin_salt and isinstance(user.pin_hash, str) and user.pin_hash:
            pin_valid = verify_pin(pin, user.pin_salt, user.pin_hash)

        if not pin_valid:
            attempts = int(user.failed_pin_attempts or 0) + 1
            user.failed_pin_attempts = attempts
            if attempts >= MAX_CONSECUTIVE_PIN_FAILURES:
                user.locked_until = now + timedelta(minutes=ACCOUNT_LOCKOUT_MINUTES)
            user.updated_at = now
            db.commit()
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid mobile number or PIN.",
            )

        user.failed_pin_attempts = 0
        user.locked_until = None
        user.updated_at = now
        db.commit()
        db.refresh(user)
    except HTTPException:
        raise
    except Exception as exc:
        db.rollback()
        raise RuntimeError(f"Farmer login failed: {exc}") from exc

    logger.info(
        "[AUTH] Farmer login succeeded user_id=%s mobile_hmac=%s",
        user.user_id,
        _hmac_keyed_id(mobile_number),
    )
    return _issue_farmer_api_token(user)


def logout_farmer(db: Session, auth_user: AuthUser) -> dict:
    """
    Revokes the farmer's active session(s) by atomically incrementing token_version in SQLite.
    Does not affect any other user accounts.
    """
    if auth_user.auth_source == "demo":
        return {"logged_out": True, "message": "Signed out safely."}

    now = _utc_now()
    _begin_immediate(db)
    try:
        updated = (
            db.query(User)
            .filter(
                User.user_id == auth_user.user_id,
                User.is_active.is_(True),
                User.token_version == int(auth_user.token_version),
            )
            .update(
                {
                    "token_version": User.token_version + 1,
                    "updated_at": now,
                },
                synchronize_session=False,
            )
        )
        if updated != 1:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Session is invalid or has already been revoked.",
            )
        db.commit()
    except HTTPException:
        raise
    except Exception as exc:
        db.rollback()
        raise RuntimeError(f"Farmer logout failed: {exc}") from exc

    logger.info("[AUTH] Farmer logout revoked token_version user_id=%s", auth_user.user_id)
    return {"logged_out": True, "message": "Session revoked successfully."}


def confirm_farmer_pin_reset(
    db: Session,
    reset_token: str,
    new_pin: str,
) -> dict:
    """
    Completes farmer PIN reset using a short-lived pin_reset token, atomically consuming
    the RESET_PIN verification nonce, enforcing PIN policy, updating PIN hash/salt,
    clearing lockouts, and incrementing token_version to invalidate all prior sessions.
    """
    auth_user, claims = decode_token_with_claims(
        reset_token,
        expected_scope=SCOPE_PIN_RESET,
    )
    cid = claims.get("cid")
    nonce = claims.get("nonce")
    purpose = claims.get("purpose")
    mobile_number = auth_user.user_id

    if purpose != PURPOSE_RESET_PIN or not isinstance(cid, str) or not cid or not isinstance(nonce, str) or not nonce:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid PIN reset authorization.",
        )

    try:
        validate_pin_policy(new_pin, mobile_number=mobile_number)
    except ValueError as err:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(err))

    pin_salt, pin_hash = hash_pin(new_pin)
    now = _utc_now()

    _begin_immediate(db)
    try:
        _consume_verification_nonce(
            db=db,
            challenge_id=cid,
            mobile_number=mobile_number,
            expected_purpose=PURPOSE_RESET_PIN,
            nonce=nonce,
            now=now,
        )

        user = (
            db.query(User)
            .filter(User.mobile_number == mobile_number, User.is_active.is_(True))
            .first()
        )
        if user is None:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Unable to reset PIN for this request.",
            )

        user.pin_hash = pin_hash
        user.pin_salt = pin_salt
        user.token_version = int(user.token_version or 1) + 1
        user.failed_pin_attempts = 0
        user.locked_until = None
        user.updated_at = now
        db.commit()
    except HTTPException:
        raise
    except Exception as exc:
        db.rollback()
        raise RuntimeError(f"Failed to reset farmer PIN: {exc}") from exc

    logger.info(
        "[AUTH] Farmer PIN reset completed user_id=%s mobile_hmac=%s",
        user.user_id,
        _hmac_keyed_id(mobile_number),
    )
    return {
        "reset_completed": True,
        "message": "PIN updated successfully. Please log in with your new PIN.",
    }


def _serialize_safe_farmer_profile(user: User) -> dict:
    """Returns only safe, non-sensitive farmer profile fields (no user_id, hashes, or counters)."""
    return {
        "full_name": user.display_name,
        "mobile_number": user.mobile_number,
        "preferred_language": user.preferred_language,
        "account_status": "active" if user.is_active else "inactive",
        "is_active": bool(user.is_active),
    }


def get_farmer_profile(db: Session, auth_user: AuthUser) -> dict:
    """Fetches the authenticated farmer's profile using the token's user_id."""
    if auth_user.auth_source == "demo":
        return {
            "full_name": auth_user.display_name or "Demo Farmer",
            "mobile_number": "demo",
            "preferred_language": "en",
            "account_status": "active",
            "is_active": True,
        }

    user = db.query(User).filter(User.user_id == auth_user.user_id).first()
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Account not found or no longer valid.",
        )
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account is inactive or suspended.",
        )
    return _serialize_safe_farmer_profile(user)


def update_farmer_profile(
    db: Session,
    auth_user: AuthUser,
    full_name: Optional[str] = None,
    preferred_language: Optional[str] = None,
) -> dict:
    """
    Updates only full_name (display_name) and preferred_language ('en' | 'kn')
    for the authenticated farmer account. Never modifies role, mobile, PIN, or security fields.
    """
    cleaned_name: Optional[str] = None
    if full_name is not None:
        cleaned_name = full_name.strip()
        if not cleaned_name or len(cleaned_name) > 80:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Full name must be between 1 and 80 characters.",
            )

    cleaned_lang: Optional[str] = None
    if preferred_language is not None:
        cleaned_lang = preferred_language.strip().lower()
        if cleaned_lang not in ALLOWED_LANGUAGES:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Preferred language must be 'en' or 'kn'.",
            )

    if cleaned_name is None and cleaned_lang is None:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Provide at least one profile field to update.",
        )

    now = _utc_now()
    _begin_immediate(db)
    try:
        user = db.query(User).filter(User.user_id == auth_user.user_id).first()
        if user is None:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Account not found or no longer valid.",
            )
        if not user.is_active:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Account is inactive or suspended.",
            )

        if cleaned_name is not None:
            user.display_name = cleaned_name
        if cleaned_lang is not None:
            user.preferred_language = cleaned_lang
        user.updated_at = now
        db.commit()
        db.refresh(user)
    except HTTPException:
        raise
    except Exception as exc:
        db.rollback()
        raise RuntimeError(f"Failed to update farmer profile: {exc}") from exc

    logger.info("[AUTH] Farmer profile updated user_id=%s", user.user_id)
    return _serialize_safe_farmer_profile(user)
