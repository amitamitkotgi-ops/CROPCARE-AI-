
"""
CROPCARE AI — Secure OTP Generation, Hashing & Persistent Rate-Limiting Service
Module: app.services.otp_service

Implements Stage 3C.2 OTP Registration & Verification security controls:
- CSPRNG 6-digit OTP generation via secrets.randbelow(1_000_000)
- PBKDF2-HMAC-SHA256 OTP hashing with 16-byte random salt & constant-time verification
- 5-minute UTC expiration
- Atomic SQLite BEGIN IMMEDIATE rate limiting on otp_challenges:
  * 60-second resend cooldown per (mobile_number, purpose)
  * Max 3 OTP requests per 15 minutes per mobile_number
  * Max 5 OTP requests per 24 hours per mobile_number
  * Max 3 verification attempts per challenge
- Persistent keyed-HMAC per-IP rate limiting in an isolated SQLite rate-limit store
- Account enumeration protection & zero OTP/PII logging
"""

import base64
import hashlib
import hmac
import logging
import os
import re
import secrets
import sqlite3
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from fastapi import HTTPException, status
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.core.auth import (
    PBKDF2_ITERATIONS,
    ROLE_FARMER,
    SCOPE_PIN_RESET,
    SCOPE_PIN_SETUP,
    _get_signing_secret,
    create_access_token,
)
from app.core.config import _KNOWN_WEAK_SECRETS, settings
from app.database.auth_models import OTPChallenge
from app.services.sms_service import SMSProvider, get_sms_provider

logger = logging.getLogger(__name__)

OTP_LENGTH = 6
OTP_TTL_MINUTES = 5
RESEND_COOLDOWN_SECONDS = 60
MAX_REQUESTS_15_MIN = 3
MAX_REQUESTS_24_HOURS = 5
MAX_VERIFY_ATTEMPTS = 3

OTP_HASH_VERSION = "v1"
OTP_HASH_ALGORITHM = "pbkdf2_sha256"
MIN_OTP_PBKDF2_ITERATIONS = 100_000
MAX_OTP_PBKDF2_ITERATIONS = 1_000_000

IP_MAX_REQUESTS_15_MIN = 10
IP_MAX_REQUESTS_24_HOURS = 25
IP_LOGIN_MAX_15_MIN = 20
IP_LOGIN_MAX_24_HOURS = 60

PURPOSE_REGISTER = "REGISTER"
PURPOSE_RESET_PIN = "RESET_PIN"


def _utc_now() -> datetime:
    """Returns naive UTC datetime matching SQLite DATETIME columns."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def normalize_mobile_number(raw_mobile: str) -> str:
    """
    Validates and normalizes an Indian 10-digit mobile number to E.164 (+91XXXXXXXXXX).
    Raises ValueError on invalid format.
    """
    if not isinstance(raw_mobile, str):
        raise ValueError("Invalid mobile number format.")
    cleaned = re.sub(r"[\s\-()]+", "", raw_mobile.strip())
    if cleaned.startswith("+91"):
        digits = cleaned[3:]
    elif cleaned.startswith("91") and len(cleaned) == 12:
        digits = cleaned[2:]
    elif cleaned.startswith("0") and len(cleaned) == 11:
        digits = cleaned[1:]
    else:
        digits = cleaned

    if not re.fullmatch(r"[6-9]\d{9}", digits):
        raise ValueError("Please enter a valid 10-digit Indian mobile number.")
    return f"+91{digits}"


def _hmac_keyed_id(value: str) -> str:
    """Computes a keyed HMAC-SHA256 identifier so raw mobile numbers/IPs are never logged."""
    key = _get_signing_secret()
    return hmac.new(key, value.encode("utf-8"), hashlib.sha256).hexdigest()[:24]


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("utf-8").rstrip("=")


def _b64url_decode(data: str) -> bytes:
    padding = 4 - (len(data) % 4)
    if padding != 4:
        data += "=" * padding
    return base64.urlsafe_b64decode(data.encode("utf-8"))


def get_otp_pepper(otp_pepper: Optional[str] = None) -> bytes:
    """
    Resolves CROPCARE_OTP_PEPPER from argument or environment (independent of CROPCARE_PIN_PEPPER).
    Fails closed if missing, or if weak/placeholder in production. Never logs or returns value.
    """
    raw = otp_pepper if otp_pepper is not None else (os.getenv("CROPCARE_OTP_PEPPER") or settings.OTP_PEPPER)
    active_env = os.getenv("CROPCARE_ENV", settings.APP_ENV).strip().lower()
    if not raw or not raw.strip():
        raise RuntimeError("CROPCARE_OTP_PEPPER is not configured.")
    cleaned = raw.strip()
    if active_env == "production" and (cleaned in _KNOWN_WEAK_SECRETS or len(cleaned) < 32):
        raise RuntimeError("Weak or placeholder CROPCARE_OTP_PEPPER rejected in production.")
    return cleaned.encode("utf-8")


def hash_otp(otp_code: str, salt: Optional[str] = None, otp_pepper: Optional[str] = None) -> tuple[str, str]:
    """
    Hashes a 6-digit OTP using HMAC-SHA256(CROPCARE_OTP_PEPPER, otp) followed by
    PBKDF2-HMAC-SHA256 (100,000 iterations, 16-byte CSPRNG salt).
    Returns (salt_b64, versioned_hash):
        v1$pbkdf2_sha256$100000$<salt_b64>$<derived_b64>
    """
    if not isinstance(otp_code, str) or not re.fullmatch(r"\d{6}", otp_code):
        raise ValueError("OTP must be exactly 6 numeric digits.")
    pepper_bytes = get_otp_pepper(otp_pepper)
    if salt is None:
        salt_bytes = secrets.token_bytes(16)
        salt = _b64url_encode(salt_bytes)
    else:
        if not isinstance(salt, str) or not salt:
            raise ValueError("Invalid OTP salt.")
        salt_bytes = _b64url_decode(salt)

    peppered_digest = hmac.new(pepper_bytes, otp_code.encode("utf-8"), hashlib.sha256).digest()
    derived = hashlib.pbkdf2_hmac("sha256", peppered_digest, salt_bytes, PBKDF2_ITERATIONS)
    versioned_hash = f"{OTP_HASH_VERSION}${OTP_HASH_ALGORITHM}${PBKDF2_ITERATIONS}${salt}${_b64url_encode(derived)}"
    return salt, versioned_hash


def verify_otp_hash(otp_code: str, salt: str, expected_hash: str, otp_pepper: Optional[str] = None) -> bool:
    """
    Constant-time verification of a 6-digit OTP against a versioned hash:
        v1$pbkdf2_sha256$<iterations>$<salt_b64>$<derived_b64>
    Requires CROPCARE_OTP_PEPPER, validates stored salt match, version, algorithm,
    iteration bounds, and decoded byte lengths before PBKDF2 computation.
    """
    pepper_bytes = get_otp_pepper(otp_pepper)
    if not isinstance(otp_code, str) or not re.fullmatch(r"\d{6}", otp_code):
        return False
    if not isinstance(expected_hash, str) or not expected_hash:
        return False
    if not isinstance(salt, str) or not salt:
        return False

    parts = expected_hash.split("$")
    if len(parts) != 5:
        return False
    version, alg, iter_str, hash_salt, expected_digest_b64 = parts

    if version != OTP_HASH_VERSION or alg != OTP_HASH_ALGORITHM:
        return False
    if not iter_str.isdigit():
        return False
    iterations = int(iter_str)
    if iterations < MIN_OTP_PBKDF2_ITERATIONS or iterations > MAX_OTP_PBKDF2_ITERATIONS:
        return False
    if not hash_salt or not expected_digest_b64:
        return False
    if not hmac.compare_digest(hash_salt, salt):
        return False

    try:
        salt_bytes = _b64url_decode(hash_salt)
        expected_digest_bytes = _b64url_decode(expected_digest_b64)
    except Exception:
        return False

    if len(salt_bytes) < 16 or len(expected_digest_bytes) != 32:
        return False

    peppered_digest = hmac.new(pepper_bytes, otp_code.encode("utf-8"), hashlib.sha256).digest()
    computed = hashlib.pbkdf2_hmac("sha256", peppered_digest, salt_bytes, iterations)
    return hmac.compare_digest(computed, expected_digest_bytes)


class IPRateLimitStore:
    """
    Persistent SQLite-backed per-IP rate-limit store using keyed HMAC identifiers.
    Stored separately from cropcare_ai.db so no live DB schema migration is needed.
    """

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else settings.RATE_LIMIT_DB_PATH
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), isolation_level=None, timeout=10.0)

    def _init_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ip_otp_requests (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ip_hmac VARCHAR(32) NOT NULL,
                    created_at DATETIME NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS ix_ip_otp_requests_hmac_time ON ip_otp_requests(ip_hmac, created_at)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ip_login_attempts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ip_hmac VARCHAR(32) NOT NULL,
                    created_at DATETIME NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS ix_ip_login_attempts_hmac_time ON ip_login_attempts(ip_hmac, created_at)"
            )
            conn.execute("COMMIT;")
        except Exception:
            try:
                conn.execute("ROLLBACK;")
            except Exception:
                pass
            raise
        finally:
            conn.close()

    def _check_and_record_table(
        self,
        table_name: str,
        client_ip: str,
        max_15m: int,
        max_24h: int,
        msg_15m: str,
        msg_24h: str,
    ) -> None:
        """Atomically checks 15-minute and 24-hour per-IP limits and records the attempt."""
        ip_hmac = _hmac_keyed_id(f"ip:{client_ip or 'unknown'}")
        now = _utc_now()
        cutoff_15m = (now - timedelta(minutes=15)).strftime("%Y-%m-%d %H:%M:%S")
        cutoff_24h = (now - timedelta(hours=24)).strftime("%Y-%m-%d %H:%M:%S")
        now_str = now.strftime("%Y-%m-%d %H:%M:%S")

        conn = self._connect()
        in_tx = False
        try:
            conn.execute("BEGIN IMMEDIATE;")
            in_tx = True
            cnt_15m = conn.execute(
                f"SELECT COUNT(*) FROM {table_name} WHERE ip_hmac = ? AND created_at >= ?",
                (ip_hmac, cutoff_15m),
            ).fetchone()[0]
            if cnt_15m >= max_15m:
                conn.execute("ROLLBACK;")
                in_tx = False
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail=msg_15m,
                )

            cnt_24h = conn.execute(
                f"SELECT COUNT(*) FROM {table_name} WHERE ip_hmac = ? AND created_at >= ?",
                (ip_hmac, cutoff_24h),
            ).fetchone()[0]
            if cnt_24h >= max_24h:
                conn.execute("ROLLBACK;")
                in_tx = False
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail=msg_24h,
                )

            conn.execute(
                f"INSERT INTO {table_name} (ip_hmac, created_at) VALUES (?, ?)",
                (ip_hmac, now_str),
            )
            conn.execute("COMMIT;")
            in_tx = False
        except HTTPException:
            raise
        except Exception as exc:
            if in_tx:
                conn.execute("ROLLBACK;")
            raise RuntimeError(f"IP rate-limit check failed: {exc}") from exc
        finally:
            conn.close()

    def check_and_record(self, client_ip: str) -> None:
        """Atomically checks 15-minute and 24-hour per-IP OTP limits and records the attempt."""
        self._check_and_record_table(
            table_name="ip_otp_requests",
            client_ip=client_ip,
            max_15m=IP_MAX_REQUESTS_15_MIN,
            max_24h=IP_MAX_REQUESTS_24_HOURS,
            msg_15m="Too many verification requests from this network. Please wait before trying again.",
            msg_24h="Daily verification request limit reached for this network.",
        )

    def check_and_record_login(self, client_ip: str) -> None:
        """Atomically checks 15-minute and 24-hour per-IP login limits and records the attempt."""
        self._check_and_record_table(
            table_name="ip_login_attempts",
            client_ip=client_ip,
            max_15m=IP_LOGIN_MAX_15_MIN,
            max_24h=IP_LOGIN_MAX_24_HOURS,
            msg_15m="Too many login attempts from this network. Please wait before trying again.",
            msg_24h="Daily login attempt limit reached for this network.",
        )


def _begin_immediate(db: Session) -> None:
    """Starts an atomic SQLite IMMEDIATE write transaction on the SQLAlchemy session."""
    if db.in_transaction():
        db.commit()
    db.execute(text("BEGIN IMMEDIATE"))


def _request_otp_challenge(
    db: Session,
    raw_mobile: str,
    purpose: str,
    client_ip: str = "127.0.0.1",
    sms_provider: Optional[SMSProvider] = None,
    ip_store: Optional[IPRateLimitStore] = None,
) -> dict:
    """
    Validates mobile number, enforces persistent per-IP and per-mobile rate limits,
    creates a hashed OTPChallenge for the specified purpose ('REGISTER' or 'RESET_PIN'),
    and dispatches via the SMS provider adapter.
    Never exposes OTPs or whether the mobile number is already registered.
    """
    if purpose not in {PURPOSE_REGISTER, PURPOSE_RESET_PIN}:
        raise ValueError("Unsupported OTP purpose.")
    try:
        mobile_number = normalize_mobile_number(raw_mobile)
    except ValueError as err:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(err))

    provider = sms_provider or get_sms_provider()
    store = ip_store or IPRateLimitStore()
    store.check_and_record(client_ip)

    now = _utc_now()
    cooldown_cutoff = now - timedelta(seconds=RESEND_COOLDOWN_SECONDS)
    cutoff_15m = now - timedelta(minutes=15)
    cutoff_24h = now - timedelta(hours=24)

    otp_code = f"{secrets.randbelow(1_000_000):06d}"
    otp_salt, otp_hash = hash_otp(otp_code)
    challenge_id = str(uuid.uuid4())
    expires_at = now + timedelta(minutes=OTP_TTL_MINUTES)

    _begin_immediate(db)
    try:
        latest = (
            db.query(OTPChallenge)
            .filter(
                OTPChallenge.mobile_number == mobile_number,
                OTPChallenge.purpose == purpose,
            )
            .order_by(OTPChallenge.created_at.desc())
            .first()
        )
        if latest is not None and latest.created_at is not None and latest.created_at > cooldown_cutoff:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Please wait 60 seconds before requesting another verification code.",
            )

        cnt_15m = (
            db.query(OTPChallenge)
            .filter(
                OTPChallenge.mobile_number == mobile_number,
                OTPChallenge.created_at >= cutoff_15m,
            )
            .count()
        )
        if cnt_15m >= MAX_REQUESTS_15_MIN:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Too many OTP requests. Please wait 15 minutes before trying again.",
            )

        cnt_24h = (
            db.query(OTPChallenge)
            .filter(
                OTPChallenge.mobile_number == mobile_number,
                OTPChallenge.created_at >= cutoff_24h,
            )
            .count()
        )
        if cnt_24h >= MAX_REQUESTS_24_HOURS:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Daily OTP request limit reached. Please try again tomorrow.",
            )

        # Invalidate prior unconsumed challenges of the same purpose for this mobile number
        db.query(OTPChallenge).filter(
            OTPChallenge.mobile_number == mobile_number,
            OTPChallenge.purpose == purpose,
            OTPChallenge.is_consumed.is_(False),
        ).update({"is_consumed": True}, synchronize_session=False)

        challenge = OTPChallenge(
            challenge_id=challenge_id,
            mobile_number=mobile_number,
            purpose=purpose,
            otp_hash=otp_hash,
            otp_salt=otp_salt,
            expires_at=expires_at,
            verify_attempts=0,
            is_consumed=False,
            created_at=now,
        )
        db.add(challenge)
        db.commit()
    except HTTPException:
        raise
    except Exception as exc:
        db.rollback()
        raise RuntimeError(f"Failed to persist OTP challenge: {exc}") from exc

    # Deliver OTP via provider adapter (fail closed if production gateway fails)
    sms_message = f"Your CROPCARE AI verification code is {otp_code}. Valid for 5 minutes."
    delivery = provider.send_otp(mobile_number, sms_message)
    if delivery.status == "failed":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Unable to deliver verification code at this time. Please try again later.",
        )

    logger.info(
        "[OTP] Challenge dispatched purpose=%s challenge_id=%s mobile_hmac=%s status=%s",
        purpose,
        challenge_id,
        _hmac_keyed_id(mobile_number),
        delivery.status,
    )

    return {
        "challenge_id": challenge_id,
        "purpose": purpose,
        "expires_in_seconds": OTP_TTL_MINUTES * 60,
        "resend_cooldown_seconds": RESEND_COOLDOWN_SECONDS,
        "delivery_status": delivery.status,
        "message": "If this mobile number is eligible, a 6-digit verification code has been dispatched.",
    }


def request_registration_otp(
    db: Session,
    raw_mobile: str,
    client_ip: str = "127.0.0.1",
    sms_provider: Optional[SMSProvider] = None,
    ip_store: Optional[IPRateLimitStore] = None,
) -> dict:
    """Requests a REGISTER OTP challenge."""
    return _request_otp_challenge(
        db=db,
        raw_mobile=raw_mobile,
        purpose=PURPOSE_REGISTER,
        client_ip=client_ip,
        sms_provider=sms_provider,
        ip_store=ip_store,
    )


def request_pin_reset_otp(
    db: Session,
    raw_mobile: str,
    client_ip: str = "127.0.0.1",
    sms_provider: Optional[SMSProvider] = None,
    ip_store: Optional[IPRateLimitStore] = None,
) -> dict:
    """Requests a RESET_PIN OTP challenge with generic anti-enumeration response."""
    return _request_otp_challenge(
        db=db,
        raw_mobile=raw_mobile,
        purpose=PURPOSE_RESET_PIN,
        client_ip=client_ip,
        sms_provider=sms_provider,
        ip_store=ip_store,
    )


def verify_registration_otp(
    db: Session,
    challenge_id: str,
    otp_code: str,
    expected_purpose: str = PURPOSE_REGISTER,
) -> dict:
    """
    Atomically verifies an OTP challenge under BEGIN IMMEDIATE:
    - Validates purpose, expiry (UTC), consumption status, and attempt limit (< 3).
    - Increments verify_attempts atomically.
    - Marks challenge consumed on success, expiry, or max attempts.
    - Issues a short-lived SCOPE_PIN_SETUP token bound to mobile_number & nonce (no API session yet).
    """
    if not isinstance(challenge_id, str) or not challenge_id.strip():
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid or expired verification code.")
    if not isinstance(otp_code, str) or not re.fullmatch(r"\d{6}", otp_code.strip()):
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail="OTP must be exactly 6 numeric digits.")

    now = _utc_now()
    _begin_immediate(db)
    try:
        challenge = (
            db.query(OTPChallenge)
            .filter(OTPChallenge.challenge_id == challenge_id.strip())
            .first()
        )
        if (
            challenge is None
            or challenge.purpose != expected_purpose
            or challenge.is_consumed
            or challenge.verify_attempts >= MAX_VERIFY_ATTEMPTS
        ):
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid or expired verification code.",
            )

        # Fail closed on missing/invalid/expired timestamp
        if challenge.expires_at is None or challenge.expires_at < now:
            challenge.is_consumed = True
            db.commit()
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid or expired verification code.",
            )

        # Atomic attempt increment guard
        updated_rows = (
            db.query(OTPChallenge)
            .filter(
                OTPChallenge.challenge_id == challenge.challenge_id,
                OTPChallenge.is_consumed.is_(False),
                OTPChallenge.verify_attempts < MAX_VERIFY_ATTEMPTS,
            )
            .update(
                {"verify_attempts": OTPChallenge.verify_attempts + 1},
                synchronize_session=False,
            )
        )
        if updated_rows != 1:
            db.rollback()
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid or expired verification code.",
            )

        db.refresh(challenge)
        if not verify_otp_hash(otp_code.strip(), challenge.otp_salt, challenge.otp_hash):
            if challenge.verify_attempts >= MAX_VERIFY_ATTEMPTS:
                challenge.is_consumed = True
            db.commit()
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid or expired verification code.",
            )

        nonce = secrets.token_hex(16)
        challenge.is_consumed = True
        challenge.verification_nonce = nonce
        mobile_number = challenge.mobile_number
        db.commit()
    except HTTPException:
        raise
    except Exception as exc:
        db.rollback()
        raise RuntimeError(f"Failed to verify OTP challenge: {exc}") from exc

    token_scope = SCOPE_PIN_RESET if expected_purpose == PURPOSE_RESET_PIN else SCOPE_PIN_SETUP
    next_step = "RESET_PIN" if expected_purpose == PURPOSE_RESET_PIN else "SET_PIN"
    msg = (
        "Mobile number verified. Proceed to set your new 4-digit PIN."
        if expected_purpose == PURPOSE_RESET_PIN
        else "Mobile number verified. Proceed to set your 4-digit PIN."
    )
    verification_token = create_access_token(
        user_id=mobile_number,
        role=ROLE_FARMER,
        display_name="Pending Farmer",
        expires_delta=timedelta(minutes=10),
        scope=token_scope,
        token_version=1,
        auth_source="otp_setup",
        extra_claims={
            "cid": challenge_id.strip(),
            "nonce": nonce,
            "purpose": expected_purpose,
        },
    )

    logger.info(
        "[OTP] Challenge verified purpose=%s challenge_id=%s mobile_hmac=%s",
        expected_purpose,
        challenge_id.strip(),
        _hmac_keyed_id(mobile_number),
    )

    return {
        "verified": True,
        "challenge_id": challenge_id.strip(),
        "purpose": expected_purpose,
        "next_step": next_step,
        "verification_token": verification_token,
        "expires_in_seconds": 600,
        "message": msg,
    }


def verify_pin_reset_otp(
    db: Session,
    challenge_id: str,
    otp_code: str,
) -> dict:
    """Verifies a RESET_PIN OTP challenge and returns a short-lived pin_reset token."""
    return verify_registration_otp(
        db=db,
        challenge_id=challenge_id,
        otp_code=otp_code,
        expected_purpose=PURPOSE_RESET_PIN,
    )
