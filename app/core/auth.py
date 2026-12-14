"""
CROPCARE AI - Authentication, Token Security & Role-Based Access Control (RBAC)
Module: app.core.auth

Stage 3C.1 Security Foundation:
- Zero hardcoded secret fallbacks and zero hardcoded demo credentials in production code.
- Signed, time-bounded HMAC-SHA256 bearer tokens with explicit alg, exp, sub, scope, and tv (token_version).
- Clear separation between API-access tokens (scope="api_access") and PIN-setup tokens (scope="pin_setup").
- Database-backed account-status (is_active) and token-version (tv) validation for persisted farmer accounts.
- Staff authentication loaded from environment configuration (CROPCARE_STAFF_CREDENTIALS_JSON).
- Reusable 4-digit PIN hashing (HMAC-SHA256 pepper + PBKDF2-HMAC-SHA256) and weak-PIN policy foundation.
"""

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import sys
import time
from datetime import timedelta
from typing import Any, Callable, Dict, Optional, Set, Tuple

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.config import _KNOWN_WEAK_SECRETS, settings
from app.database.auth_models import User
from app.database.session import get_db

# ─────────────────────────────────────────────────────────────────────────────
# Roles, Scopes & Constants
# ─────────────────────────────────────────────────────────────────────────────

ROLE_FARMER = "FARMER"
ROLE_EXPERT_AGRONOMIST = "EXPERT_AGRONOMIST"
ROLE_EXTENSION_OFFICER = "EXTENSION_OFFICER"
ROLE_SYSTEM_ADMIN = "SYSTEM_ADMIN"

ALL_ROLES: Set[str] = {
    ROLE_FARMER,
    ROLE_EXPERT_AGRONOMIST,
    ROLE_EXTENSION_OFFICER,
    ROLE_SYSTEM_ADMIN,
}

EXPERT_ROLES: Set[str] = {
    ROLE_EXPERT_AGRONOMIST,
    ROLE_EXTENSION_OFFICER,
    ROLE_SYSTEM_ADMIN,
}

SCOPE_API_ACCESS = "api_access"
SCOPE_PIN_SETUP = "pin_setup"
SCOPE_PIN_RESET = "pin_reset"
VALID_SCOPES: Set[str] = {SCOPE_API_ACCESS, SCOPE_PIN_SETUP, SCOPE_PIN_RESET}

DEFAULT_TOKEN_EXPIRY_HOURS = 12
PBKDF2_ITERATIONS = 100_000
PIN_HASH_VERSION = "v1"
PIN_HASH_ALGORITHM = "pbkdf2_sha256"
MIN_PIN_PBKDF2_ITERATIONS = 100_000
MAX_PIN_PBKDF2_ITERATIONS = 1_000_000

# Ephemeral per-process key used ONLY under pytest when no env secret is injected
_EPHEMERAL_TEST_SECRET: Optional[bytes] = None

# Weak 4-digit PINs rejected by policy (10^4 entropy requires online throttling in Stage 3C.3)
_WEAK_PINS: Set[str] = {
    *(str(d) * 4 for d in range(10)),
    "0123", "1234", "2345", "3456", "4567", "5678", "6789",
    "9876", "8765", "7654", "6543", "5432", "4321", "3210",
    "2580", "0852", "1122", "2211", "1212", "2121", "1010", "2020",
    *(str(y) for y in range(1980, 2027)),
}


def normalize_role(role: str) -> str:
    """Canonicalizes role strings (e.g., SQLite 'farmer' -> 'FARMER')."""
    return (role or "").strip().upper()


def _get_signing_secret(secret_key: Optional[bytes] = None) -> bytes:
    """
    Resolves the active HMAC-SHA256 signing key from argument or environment.
    Fails closed when missing in production or development; allows an ephemeral
    per-process CSPRNG key only during pytest test runs.
    """
    global _EPHEMERAL_TEST_SECRET
    if secret_key is not None:
        if len(secret_key) == 0:
            raise RuntimeError("Empty authentication secret key is not permitted.")
        return secret_key

    env_secret = (
        os.getenv("CROPCARE_AUTH_SECRET_KEY")
        or os.getenv("AUTH_SECRET_KEY")
        or settings.AUTH_SECRET_KEY
    )
    active_env = os.getenv("CROPCARE_ENV", settings.APP_ENV).strip().lower()

    if env_secret and env_secret.strip():
        settings.validate_auth_security_config(
            env=active_env,
            auth_secret=env_secret,
            pin_pepper=os.getenv("CROPCARE_PIN_PEPPER") or settings.PIN_PEPPER or ("0" * 32 if active_env != "production" else ""),
            jwt_algorithm=os.getenv("CROPCARE_JWT_ALGORITHM", settings.JWT_ALGORITHM),
        )
        return env_secret.strip().encode("utf-8")

    if active_env != "production" and "pytest" in sys.modules:
        if _EPHEMERAL_TEST_SECRET is None:
            _EPHEMERAL_TEST_SECRET = secrets.token_bytes(32)
        return _EPHEMERAL_TEST_SECRET

    raise RuntimeError(
        "CROPCARE_AUTH_SECRET_KEY is not configured. Refusing to sign or verify tokens without a secret."
    )


def get_pin_pepper(pin_pepper: Optional[str] = None) -> bytes:
    """
    Resolves CROPCARE_PIN_PEPPER from argument or environment.
    Fails closed if missing or weak in production.
    """
    raw = pin_pepper if pin_pepper is not None else (os.getenv("CROPCARE_PIN_PEPPER") or settings.PIN_PEPPER)
    active_env = os.getenv("CROPCARE_ENV", settings.APP_ENV).strip().lower()
    if not raw or not raw.strip():
        raise RuntimeError("CROPCARE_PIN_PEPPER is not configured.")
    cleaned = raw.strip()
    if active_env == "production" and (cleaned in _KNOWN_WEAK_SECRETS or len(cleaned) < 32):
        raise RuntimeError("Weak or placeholder CROPCARE_PIN_PEPPER rejected in production.")
    return cleaned.encode("utf-8")


# ─────────────────────────────────────────────────────────────────────────────
# Data Models
# ─────────────────────────────────────────────────────────────────────────────

class AuthUser(BaseModel):
    """Authenticated user context injected by FastAPI dependencies."""
    user_id: str = Field(..., description="Unique user or staff identifier")
    role: str = Field(..., description="Assigned authorization role")
    display_name: str = Field(..., description="Human-readable user name")
    organization: Optional[str] = Field(None, description="Department, cooperative, or institution")
    scope: str = Field(SCOPE_API_ACCESS, description="Validated token scope")
    token_version: int = Field(1, description="Token version claim (tv)")
    auth_source: str = Field("staff", description="Identity origin ('db' or 'staff')")


class TokenResponse(BaseModel):
    """Response returned upon successful authentication."""
    access_token: str = Field(..., description="Signed bearer access token")
    token_type: str = Field("bearer", description="Token type")
    expires_in_seconds: int = Field(..., description="Token lifespan in seconds")
    user_id: str = Field(..., description="Authenticated user identifier")
    role: str = Field(..., description="Assigned role")


class LoginRequest(BaseModel):
    """Request payload for staff token generation endpoint."""
    username: str = Field(..., min_length=1, max_length=60)
    password: str = Field(..., min_length=1, max_length=128)


# ─────────────────────────────────────────────────────────────────────────────
# Password & 4-Digit PIN Cryptographic Foundation
# ─────────────────────────────────────────────────────────────────────────────

def hash_password(password: str, salt: Optional[str] = None) -> Tuple[str, str]:
    """Hashes a staff password with PBKDF2-HMAC-SHA256. Returns (salt, hex_hash)."""
    if salt is None:
        salt = secrets.token_hex(16)
    hash_bytes = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        PBKDF2_ITERATIONS,
    )
    return salt, hash_bytes.hex()


def verify_password(password: str, salt: str, expected_hash: str) -> bool:
    """Constant-time verification of password against salt and expected hash."""
    _, computed_hash = hash_password(password, salt)
    return hmac.compare_digest(computed_hash, expected_hash)


def validate_pin_policy(pin: str, mobile_number: Optional[str] = None) -> None:
    """
    Enforces the 4-digit farmer PIN policy.
    Note: A 4-digit PIN has only 10,000 possible values (13.3 bits of entropy).
    Peppering + PBKDF2 protects against offline DB leaks, but online attempt throttling
    and account-level lockout (Stage 3C.3) are mandatory for complete protection.
    """
    if not isinstance(pin, str) or not re.fullmatch(r"\d{4}", pin):
        raise ValueError("PIN must be exactly 4 numeric digits.")
    if pin in _WEAK_PINS:
        raise ValueError("PIN is too weak or predictable. Choose a less common 4-digit PIN.")
    if mobile_number:
        digits_only = re.sub(r"\D", "", mobile_number)
        if len(digits_only) >= 4 and pin in digits_only:
            raise ValueError("PIN must not match digits from your mobile number.")


def hash_pin(pin: str, salt: Optional[str] = None, pin_pepper: Optional[str] = None) -> Tuple[str, str]:
    """
    Hashes a 4-digit PIN using HMAC-SHA256(CROPCARE_PIN_PEPPER, pin) followed by
    PBKDF2-HMAC-SHA256 (100,000 iterations, 16-byte CSPRNG salt).
    Returns (salt_b64, versioned_hash) where versioned_hash has format:
        v1$pbkdf2_sha256$100000$<salt_b64>$<derived_b64>
    Never logs or returns plaintext PINs or peppers.
    """
    if not isinstance(pin, str) or not re.fullmatch(r"\d{4}", pin):
        raise ValueError("PIN must be exactly 4 numeric digits.")
    pepper_bytes = get_pin_pepper(pin_pepper)
    if salt is None:
        salt_bytes = secrets.token_bytes(16)
        salt = _b64url_encode(salt_bytes)
    else:
        if not isinstance(salt, str) or not salt:
            raise ValueError("Invalid PIN salt.")
        salt_bytes = _b64url_decode(salt)

    peppered_digest = hmac.new(pepper_bytes, pin.encode("utf-8"), hashlib.sha256).digest()
    derived = hashlib.pbkdf2_hmac(
        "sha256",
        peppered_digest,
        salt_bytes,
        PBKDF2_ITERATIONS,
    )
    digest_b64 = _b64url_encode(derived)
    versioned_hash = f"{PIN_HASH_VERSION}${PIN_HASH_ALGORITHM}${PBKDF2_ITERATIONS}${salt}${digest_b64}"
    return salt, versioned_hash


def verify_pin(pin: str, salt: str, expected_hash: str, pin_pepper: Optional[str] = None) -> bool:
    """
    Constant-time verification of a 4-digit PIN against a versioned hash:
        v1$pbkdf2_sha256$<iterations>$<salt_b64>$<derived_b64>
    Rejects malformed hashes, unsupported versions/algorithms, and out-of-bounds
    iteration counts before performing expensive key derivation.
    Raises RuntimeError if CROPCARE_PIN_PEPPER is missing.
    """
    pepper_bytes = get_pin_pepper(pin_pepper)
    if not isinstance(pin, str) or not re.fullmatch(r"\d{4}", pin):
        return False
    if not isinstance(expected_hash, str) or not expected_hash:
        return False

    parts = expected_hash.split("$")
    if len(parts) != 5:
        return False
    version, alg, iter_str, hash_salt, expected_digest_b64 = parts

    if version != PIN_HASH_VERSION or alg != PIN_HASH_ALGORITHM:
        return False
    if not iter_str.isdigit():
        return False
    iterations = int(iter_str)
    if iterations < MIN_PIN_PBKDF2_ITERATIONS or iterations > MAX_PIN_PBKDF2_ITERATIONS:
        return False
    if not hash_salt or not expected_digest_b64:
        return False
    if salt and not hmac.compare_digest(hash_salt, salt):
        return False

    try:
        salt_bytes = _b64url_decode(hash_salt)
        expected_digest_bytes = _b64url_decode(expected_digest_b64)
    except Exception:
        return False

    if len(salt_bytes) < 16 or len(expected_digest_bytes) != 32:
        return False

    peppered_digest = hmac.new(pepper_bytes, pin.encode("utf-8"), hashlib.sha256).digest()
    computed_digest = hashlib.pbkdf2_hmac(
        "sha256",
        peppered_digest,
        salt_bytes,
        iterations,
    )
    return hmac.compare_digest(computed_digest, expected_digest_bytes)


# ─────────────────────────────────────────────────────────────────────────────
# Token Creation & Verification (HMAC-SHA256)
# ─────────────────────────────────────────────────────────────────────────────

def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("utf-8").rstrip("=")


def _b64url_decode(data: str) -> bytes:
    padding = 4 - (len(data) % 4)
    if padding != 4:
        data += "=" * padding
    return base64.urlsafe_b64decode(data.encode("utf-8"))


def create_access_token(
    user_id: str,
    role: str,
    display_name: str = "",
    organization: Optional[str] = None,
    expires_delta: Optional[timedelta] = None,
    secret_key: Optional[bytes] = None,
    scope: str = SCOPE_API_ACCESS,
    token_version: int = 1,
    auth_source: str = "staff",
    extra_claims: Optional[Dict[str, Any]] = None,
) -> str:
    """
    Generates a cryptographically signed, time-bounded bearer token.
    Includes explicit alg, sub, role, scope, tv (token_version), iat, and exp claims.
    """
    canonical_role = normalize_role(role)
    if canonical_role not in ALL_ROLES:
        raise ValueError(f"Invalid role '{role}' for access token.")
    if scope not in VALID_SCOPES:
        raise ValueError(f"Invalid scope '{scope}' for access token.")
    if not isinstance(token_version, int) or token_version < 1:
        raise ValueError("token_version must be a positive integer.")

    key = _get_signing_secret(secret_key)
    now = int(time.time())
    if expires_delta is not None:
        exp = now + int(expires_delta.total_seconds())
    else:
        exp = now + (settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60)

    payload: Dict[str, Any] = {
        "alg": settings.JWT_ALGORITHM,
        "sub": user_id,
        "role": canonical_role,
        "name": display_name or user_id,
        "org": organization,
        "scope": scope,
        "tv": token_version,
        "src": auth_source,
        "iat": now,
        "exp": exp,
    }
    if extra_claims:
        for k, v in extra_claims.items():
            if k not in payload:
                payload[k] = v

    payload_json = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    payload_b64 = _b64url_encode(payload_json)
    signature = hmac.new(key, payload_b64.encode("utf-8"), hashlib.sha256).digest()
    sig_b64 = _b64url_encode(signature)
    return f"{payload_b64}.{sig_b64}"


def decode_token_with_claims(
    token: str,
    secret_key: Optional[bytes] = None,
    expected_scope: str = SCOPE_API_ACCESS,
) -> Tuple[AuthUser, Dict[str, Any]]:
    """
    Validates signature, algorithm, expiry, subject, role, scope, and token_version.
    Returns (AuthUser, raw_claims_dict) if valid; raises HTTPException(401) on failure.
    """
    try:
        key = _get_signing_secret(secret_key)
    except RuntimeError as cfg_err:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(cfg_err),
        )

    parts = token.split(".")
    if len(parts) != 2:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token format.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    payload_b64, sig_b64 = parts[0], parts[1]
    expected_sig = hmac.new(key, payload_b64.encode("utf-8"), hashlib.sha256).digest()
    try:
        actual_sig = _b64url_decode(sig_b64)
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Malformed authentication token signature.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if not hmac.compare_digest(actual_sig, expected_sig):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or tampered authentication token signature.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        payload_bytes = _b64url_decode(payload_b64)
        payload = json.loads(payload_bytes.decode("utf-8"))
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token payload encoding.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    alg = payload.get("alg")
    if alg != settings.JWT_ALGORITHM:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unsupported or invalid token algorithm.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    exp = payload.get("exp", 0)
    now = int(time.time())
    if not isinstance(exp, (int, float)) or now > exp:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication token has expired. Please log in again.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user_id = payload.get("sub")
    role = normalize_role(str(payload.get("role", "")))
    if not user_id or role not in ALL_ROLES:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token payload contains invalid user or role claims.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token_scope = payload.get("scope", SCOPE_API_ACCESS)
    if token_scope != expected_scope:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication token scope is not authorized for this operation.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    tv = payload.get("tv", 1)
    if not isinstance(tv, int) or tv < 1:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token payload contains invalid token version.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return (
        AuthUser(
            user_id=user_id,
            role=role,
            display_name=payload.get("name", user_id),
            organization=payload.get("org"),
            scope=token_scope,
            token_version=tv,
            auth_source=payload.get("src", "staff"),
        ),
        payload,
    )


def decode_access_token(
    token: str,
    secret_key: Optional[bytes] = None,
    expected_scope: str = SCOPE_API_ACCESS,
) -> AuthUser:
    """
    Validates signature, algorithm, expiry, subject, role, scope, and token_version.
    Returns AuthUser if valid; raises HTTPException(401) on failure.
    """
    auth_user, _ = decode_token_with_claims(
        token=token,
        secret_key=secret_key,
        expected_scope=expected_scope,
    )
    return auth_user


# ─────────────────────────────────────────────────────────────────────────────
# Environment-Configured Staff Credentials Registry (Zero Hardcoded Passwords)
# ─────────────────────────────────────────────────────────────────────────────

def _load_staff_registry() -> Dict[str, Dict[str, Any]]:
    """
    Loads authorized staff credentials from CROPCARE_STAFF_CREDENTIALS_JSON.
    Fails closed (returns {}) on missing, malformed, or duplicate-ID configuration.
    """
    raw = os.getenv("CROPCARE_STAFF_CREDENTIALS_JSON", "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            return {}
        validated: Dict[str, Dict[str, Any]] = {}
        seen_user_ids: Set[str] = set()
        for username, rec in parsed.items():
            if not isinstance(username, str) or not username.strip() or not isinstance(rec, dict):
                return {}
            uid = rec.get("user_id")
            role_raw = rec.get("role")
            salt = rec.get("salt")
            pw_hash = rec.get("hash")
            if (
                not isinstance(uid, str) or not uid.strip()
                or not isinstance(role_raw, str)
                or not isinstance(salt, str) or not salt
                or not isinstance(pw_hash, str) or not pw_hash
            ):
                return {}
            norm_role = normalize_role(role_raw)
            if norm_role not in ALL_ROLES or uid in seen_user_ids:
                return {}
            seen_user_ids.add(uid)
            validated[username] = {
                **rec,
                "role": norm_role,
            }
        return validated
    except Exception:
        return {}


def authenticate_user(username: str, password: str) -> Optional[AuthUser]:
    """Authenticates staff username and password against the environment-configured registry."""
    registry = _load_staff_registry()
    record = registry.get(username)
    if not record:
        return None
    if not verify_password(password, record["salt"], record["hash"]):
        return None
    return AuthUser(
        user_id=record["user_id"],
        role=record["role"],
        display_name=record.get("display_name", username),
        organization=record.get("organization"),
        scope=SCOPE_API_ACCESS,
        token_version=1,
        auth_source="staff",
    )


# ─────────────────────────────────────────────────────────────────────────────
# FastAPI Dependencies
# ─────────────────────────────────────────────────────────────────────────────

_bearer_scheme = HTTPBearer(auto_error=False)


def _verify_db_account_status(auth_user: AuthUser, db: Session) -> AuthUser:
    """
    Validates persisted DB farmer accounts for active status and exact token_version.
    Staff tokens (auth_source='staff') remain compatible with environment-configured staff auth.
    Local demo tokens (auth_source='demo') are permitted only when local demo mode is active.
    """
    if auth_user.auth_source == "demo":
        if not settings.is_local_demo_enabled():
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Demo session is disabled.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        return auth_user

    db_user = db.query(User).filter(User.user_id == auth_user.user_id).first()
    if auth_user.auth_source == "db" and db_user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Account not found or no longer valid.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if db_user is not None:
        if not db_user.is_active:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Account is inactive or suspended.",
            )
        if int(auth_user.token_version) != int(db_user.token_version):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication token has been revoked. Please log in again.",
                headers={"WWW-Authenticate": "Bearer"},
            )
    return auth_user


async def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
    db: Session = Depends(get_db),
) -> AuthUser:
    """
    FastAPI dependency extracting and validating Authorization: Bearer token,
    scope ('api_access'), account status (is_active), and token_version (tv).
    """
    if credentials is None or not credentials.credentials:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required. Please provide a valid Bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    auth_user = decode_access_token(credentials.credentials, expected_scope=SCOPE_API_ACCESS)
    return _verify_db_account_status(auth_user, db)


async def get_optional_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_bearer_scheme),
    db: Session = Depends(get_db),
) -> Optional[AuthUser]:
    """Optional authentication dependency for public endpoints with personalized extensions."""
    if credentials is None or not credentials.credentials:
        return None
    try:
        auth_user = decode_access_token(credentials.credentials, expected_scope=SCOPE_API_ACCESS)
        return _verify_db_account_status(auth_user, db)
    except HTTPException:
        return None


def require_roles(*allowed_roles: str) -> Callable:
    """FastAPI dependency factory enforcing server-side Role-Based Access Control (RBAC)."""
    normalized_allowed = {normalize_role(r) for r in allowed_roles}

    async def _role_checker(user: AuthUser = Depends(get_current_user)) -> AuthUser:
        if normalize_role(user.role) not in normalized_allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    f"Access forbidden: role '{user.role}' is not authorized for this operation. "
                    f"Required role(s): {', '.join(allowed_roles)}."
                ),
            )
        return user

    return _role_checker
