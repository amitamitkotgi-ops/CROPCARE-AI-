"""
CROPCARE AI — Phase 11, Stage 3C.1: Authentication Security Foundation Tests
Uses isolated in-memory / temporary SQLite databases ONLY. Never touches live cropcare_ai.db.
"""

import asyncio
import json
import os
import secrets
from datetime import timedelta
from unittest.mock import patch

import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine, event, inspect
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.auth import (
    ROLE_FARMER,
    SCOPE_API_ACCESS,
    SCOPE_PIN_SETUP,
    _verify_db_account_status,
    authenticate_user,
    create_access_token,
    decode_access_token,
    hash_password,
    hash_pin,
    validate_pin_policy,
    verify_pin,
)
from app.core.config import Settings, settings
from app.database.auth_models import CropBatch, Farm, OTPChallenge, Plot, User
from app.database.environmental_models import (
    EnvironmentalAssessment,
    HourlyEnvironmentalObservation,
)
from app.database.models import DiagnosticRecord
from app.database.session import Base
from app.main import app, lifespan


def _make_disposable_session():
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _fk_on(dbapi_conn, _):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys = ON;")
        cur.close()

    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    return engine, Session()


def test_01_missing_auth_secret_rejected():
    s = Settings(APP_ENV="production", AUTH_SECRET_KEY=None, PIN_PEPPER="a" * 32)
    with pytest.raises(RuntimeError, match="CROPCARE_AUTH_SECRET_KEY"):
        s.validate_auth_security_config()


def test_02_weak_secret_and_pepper_rejected_in_production():
    s_weak_key = Settings(APP_ENV="production", AUTH_SECRET_KEY="short", PIN_PEPPER="a" * 32)
    with pytest.raises(RuntimeError, match="Weak or placeholder CROPCARE_AUTH_SECRET_KEY"):
        s_weak_key.validate_auth_security_config()

    s_weak_pepper = Settings(APP_ENV="production", AUTH_SECRET_KEY="b" * 32, PIN_PEPPER="changeme")
    with pytest.raises(RuntimeError, match="Weak or placeholder CROPCARE_PIN_PEPPER"):
        s_weak_pepper.validate_auth_security_config()


def test_03_jwt_signature_verification_and_tamper_rejection():
    key = secrets.token_bytes(32)
    tok = create_access_token("u-1", ROLE_FARMER, "Farmer", secret_key=key)
    user = decode_access_token(tok, secret_key=key)
    assert user.user_id == "u-1"
    assert user.role == ROLE_FARMER

    tampered = tok[:-4] + "AAAA"
    with pytest.raises(HTTPException) as exc:
        decode_access_token(tampered, secret_key=key)
    assert exc.value.status_code == 401


def test_04_expired_token_rejected():
    key = secrets.token_bytes(32)
    tok = create_access_token(
        "u-exp", ROLE_FARMER, expires_delta=timedelta(seconds=-5), secret_key=key
    )
    with pytest.raises(HTTPException) as exc:
        decode_access_token(tok, secret_key=key)
    assert exc.value.status_code == 401


def test_05_invalid_scope_rejected():
    key = secrets.token_bytes(32)
    pin_setup_tok = create_access_token(
        "+919845012345", ROLE_FARMER, scope=SCOPE_PIN_SETUP, secret_key=key
    )
    with pytest.raises(HTTPException) as exc:
        decode_access_token(pin_setup_tok, secret_key=key, expected_scope=SCOPE_API_ACCESS)
    assert exc.value.status_code == 401


def test_06_invalid_token_version_rejected():
    engine, db = _make_disposable_session()
    try:
        salt, h = hash_pin("4829")
        db.add(User(
            user_id="u-tv-1",
            mobile_number="+919845011111",
            display_name="Girish",
            pin_hash=h,
            pin_salt=salt,
            token_version=2,
            is_active=True,
        ))
        db.commit()

        key = secrets.token_bytes(32)
        stale_tok = create_access_token(
            "u-tv-1", ROLE_FARMER, token_version=1, auth_source="db", secret_key=key
        )
        decoded = decode_access_token(stale_tok, secret_key=key)
        with pytest.raises(HTTPException) as exc:
            _verify_db_account_status(decoded, db)
        assert exc.value.status_code == 401
    finally:
        db.close()
        engine.dispose()


def test_07_inactive_account_rejected():
    engine, db = _make_disposable_session()
    try:
        salt, h = hash_pin("4829")
        db.add(User(
            user_id="u-inactive",
            mobile_number="+919845022222",
            display_name="Suspended",
            pin_hash=h,
            pin_salt=salt,
            token_version=1,
            is_active=False,
        ))
        db.commit()

        key = secrets.token_bytes(32)
        tok = create_access_token(
            "u-inactive", ROLE_FARMER, token_version=1, auth_source="db", secret_key=key
        )
        decoded = decode_access_token(tok, secret_key=key)
        with pytest.raises(HTTPException) as exc:
            _verify_db_account_status(decoded, db)
        assert exc.value.status_code == 403
    finally:
        db.close()
        engine.dispose()


def test_08_revoked_token_after_version_bump_rejected():
    engine, db = _make_disposable_session()
    try:
        salt, h = hash_pin("7391")
        user = User(
            user_id="u-rev",
            mobile_number="+919845033333",
            display_name="Ramesh",
            pin_hash=h,
            pin_salt=salt,
            token_version=1,
            is_active=True,
        )
        db.add(user)
        db.commit()

        key = secrets.token_bytes(32)
        tok = create_access_token(
            "u-rev", ROLE_FARMER, token_version=1, auth_source="db", secret_key=key
        )
        decoded = decode_access_token(tok, secret_key=key)
        assert _verify_db_account_status(decoded, db).user_id == "u-rev"

        # Simulate logout / PIN reset bumping token_version
        user.token_version += 1
        db.commit()
        with pytest.raises(HTTPException) as exc:
            _verify_db_account_status(decoded, db)
        assert exc.value.status_code == 401
    finally:
        db.close()
        engine.dispose()


def test_09_cors_wildcard_rejected_with_credentials():
    s = Settings(CORS_ALLOWED_ORIGINS=["*"], CORS_ALLOW_CREDENTIALS=True)
    with pytest.raises(ValueError, match="wildcard origin"):
        s.validate_cors_origins()


def test_10_trusted_cors_origins_validated_on_app():
    s = Settings(CORS_ALLOWED_ORIGINS=["http://localhost:8501", "https://cropcare.example.org"])
    assert s.validate_cors_origins() == ["http://localhost:8501", "https://cropcare.example.org"]

    cors_mw = [m for m in app.user_middleware if m.cls.__name__ == "CORSMiddleware"]
    assert len(cors_mw) == 1
    assert "*" not in cors_mw[0].kwargs.get("allow_origins", [])


def test_11_orm_schema_and_nullable_ownership_compatibility():
    engine, db = _make_disposable_session()
    try:
        insp = inspect(engine)
        for tbl in ("users", "otp_challenges", "farms", "plots", "crop_batches"):
            assert insp.has_table(tbl)

        diag_cols = {c["name"]: c for c in insp.get_columns("diagnostic_records")}
        for fk_col in ("user_id", "farm_id", "plot_id", "crop_id"):
            assert fk_col in diag_cols
            assert diag_cols[fk_col]["nullable"] is True

        obs_cols = {c["name"]: c for c in insp.get_columns("environmental_observations")}
        assert obs_cols["farm_id"]["nullable"] is True

        ass_cols = {c["name"]: c for c in insp.get_columns("environmental_assessments")}
        assert ass_cols["farm_id"]["nullable"] is True

        # Verify historical/Guest Mode DiagnosticRecord persists with NULL ownership FKs
        rec = DiagnosticRecord(
            prediction_id="pred-guest-3c1",
            predicted_class="tomato_healthy",
            confidence=0.98,
            classification_status="SUCCESS",
            condition="Healthy",
            segmentation_quality_status="HEALTHY_NON_DISEASED",
            is_provisional_threshold=True,
            processing_time_ms=42.0,
        )
        db.add(rec)
        db.commit()
        saved = db.query(DiagnosticRecord).filter_by(prediction_id="pred-guest-3c1").first()
        assert saved.user_id is None and saved.farm_id is None and saved.plot_id is None and saved.crop_id is None
    finally:
        db.close()
        engine.dispose()


def test_12_orm_foreign_key_on_delete_restrict_compatibility():
    engine, db = _make_disposable_session()
    try:
        salt, h = hash_pin("4829")
        u = User(user_id="u-fk-1", mobile_number="+919845044444", display_name="A", pin_hash=h, pin_salt=salt)
        f = Farm(farm_id="f-fk-1", user_id="u-fk-1", farm_name="Farm 1")
        p = Plot(plot_id="p-fk-1", farm_id="f-fk-1", plot_name="Plot 1")
        c = CropBatch(crop_id="c-fk-1", plot_id="p-fk-1", crop_name="Tomato")
        db.add_all([u, f, p, c])
        db.commit()

        db.delete(p)
        with pytest.raises(IntegrityError):
            db.commit()
        db.rollback()
    finally:
        db.close()
        engine.dispose()


def test_13_pin_policy_and_peppered_hashing():
    for weak in ("0000", "1234", "9876", "2026", "123"):
        with pytest.raises(ValueError):
            validate_pin_policy(weak)

    with pytest.raises(ValueError, match="mobile number"):
        validate_pin_policy("8450", mobile_number="+919845012345")

    validate_pin_policy("4829", mobile_number="+919845012345")
    salt, h = hash_pin("4829")
    assert h.startswith("v1$pbkdf2_sha256$100000$")
    assert len(h.split("$")) == 5
    assert verify_pin("4829", salt, h) is True
    assert verify_pin("9999", salt, h) is False


def test_14_no_default_demo_accounts_when_env_unconfigured():
    with patch.dict(os.environ, {"CROPCARE_STAFF_CREDENTIALS_JSON": ""}, clear=False):
        assert authenticate_user("dr_sharma", "ExpertPassword2026!") is None
        assert authenticate_user("farmer_user", "FarmerPassword2026!") is None
        assert authenticate_user("admin_user", "AdminPassword2026!") is None


def test_15_missing_pin_pepper_rejected_without_exposing_secrets():
    salt, valid_hash = hash_pin("4829")
    with patch.dict(os.environ, {"CROPCARE_PIN_PEPPER": ""}, clear=False), patch.object(settings, "PIN_PEPPER", None):
        with pytest.raises(RuntimeError, match="CROPCARE_PIN_PEPPER is not configured"):
            hash_pin("4829")
        with pytest.raises(RuntimeError, match="CROPCARE_PIN_PEPPER is not configured"):
            verify_pin("4829", salt, valid_hash)


def test_16_pin_unique_salts_for_identical_pin():
    s1, h1 = hash_pin("4829")
    s2, h2 = hash_pin("4829")
    assert s1 != s2
    assert h1 != h2
    assert verify_pin("4829", s1, h1) is True
    assert verify_pin("4829", s2, h2) is True


def test_17_tampered_and_malformed_pin_hashes_rejected():
    salt, h = hash_pin("4829")
    parts = h.split("$")
    # Modified digest
    tampered_digest = "$".join(parts[:4] + [parts[4][:-4] + "AAAA"])
    assert verify_pin("4829", salt, tampered_digest) is False
    # Modified salt
    tampered_salt = "$".join(parts[:3] + [parts[3][:-4] + "BBBB", parts[4]])
    assert verify_pin("4829", salt, tampered_salt) is False
    # Invalid Base64
    assert verify_pin("4829", salt, "v1$pbkdf2_sha256$100000$!!!$@@@") is False
    # Unsupported algorithm
    assert verify_pin("4829", salt, f"v1$md5$100000${parts[3]}${parts[4]}") is False
    # Unsupported version
    assert verify_pin("4829", salt, f"v99$pbkdf2_sha256$100000${parts[3]}${parts[4]}") is False
    # Excessive / invalid iteration counts
    assert verify_pin("4829", salt, f"v1$pbkdf2_sha256$999999999${parts[3]}${parts[4]}") is False
    assert verify_pin("4829", salt, f"v1$pbkdf2_sha256$10${parts[3]}${parts[4]}") is False
    assert verify_pin("4829", salt, f"v1$pbkdf2_sha256$abc${parts[3]}${parts[4]}") is False
    # Truncated & empty hashes
    assert verify_pin("4829", salt, "v1$pbkdf2_sha256$100000") is False
    assert verify_pin("4829", salt, "") is False


def test_18_malformed_staff_credentials_json_fails_closed():
    s_ok, h_ok = hash_password("ValidStaffPass!2026")
    bad_payloads = [
        "{invalid-json",
        json.dumps(["not", "a", "dict"]),
        json.dumps({"u1": {"user_id": "S1"}}),  # missing fields
        json.dumps({"u1": {"user_id": "S1", "role": "SUPERUSER", "salt": s_ok, "hash": h_ok}}),  # invalid role
        json.dumps({
            "u1": {"user_id": "DUP-1", "role": "EXPERT_AGRONOMIST", "salt": s_ok, "hash": h_ok},
            "u2": {"user_id": "DUP-1", "role": "EXTENSION_OFFICER", "salt": s_ok, "hash": h_ok},
        }),  # duplicate user_id
        json.dumps({"u1": "unexpected_string_record"}),
        json.dumps({"u1": {"user_id": 123, "role": "EXPERT_AGRONOMIST", "salt": s_ok, "hash": h_ok}}),
    ]
    for raw_payload in bad_payloads:
        with patch.dict(os.environ, {"CROPCARE_STAFF_CREDENTIALS_JSON": raw_payload}, clear=False):
            assert authenticate_user("u1", "ValidStaffPass!2026") is None
            assert authenticate_user("u2", "ValidStaffPass!2026") is None


def test_19_startup_validation_production_fail_closed_and_no_secret_leak():
    async def _run_lifespan():
        async with lifespan(app):
            pass

    # 1. Production fails when AUTH_SECRET_KEY missing
    with patch.dict(os.environ, {"CROPCARE_ENV": "production", "CROPCARE_AUTH_SECRET_KEY": "", "CROPCARE_PIN_PEPPER": "p" * 32}, clear=False):
        with pytest.raises(RuntimeError, match="CROPCARE_AUTH_SECRET_KEY"):
            asyncio.run(_run_lifespan())

    # 2. Production rejects weak secret without leaking secret value in error message
    weak_secret = "weak_secret_value_12345"
    with patch.dict(os.environ, {"CROPCARE_ENV": "production", "CROPCARE_AUTH_SECRET_KEY": weak_secret, "CROPCARE_PIN_PEPPER": "p" * 32}, clear=False):
        with pytest.raises(RuntimeError) as exc_info:
            asyncio.run(_run_lifespan())
        assert weak_secret not in str(exc_info.value)

    # 3. Invalid JWT algorithm rejected
    with patch.dict(os.environ, {"CROPCARE_ENV": "production", "CROPCARE_AUTH_SECRET_KEY": "a" * 32, "CROPCARE_PIN_PEPPER": "b" * 32, "CROPCARE_JWT_ALGORITHM": "none"}, clear=False):
        with pytest.raises(RuntimeError, match="Unsupported JWT algorithm"):
            asyncio.run(_run_lifespan())

    # 4. Invalid CORS wildcard rejected
    with patch.dict(os.environ, {"CROPCARE_ENV": "production", "CROPCARE_AUTH_SECRET_KEY": "a" * 32, "CROPCARE_PIN_PEPPER": "b" * 32, "CROPCARE_CORS_ORIGINS": "*"}, clear=False):
        with pytest.raises(ValueError, match="wildcard origin"):
            asyncio.run(_run_lifespan())

    # 5. Valid production configuration passes startup validation
    with patch.dict(
        os.environ,
        {
            "CROPCARE_ENV": "production",
            "CROPCARE_AUTH_SECRET_KEY": "a" * 32,
            "CROPCARE_PIN_PEPPER": "b" * 32,
            "CROPCARE_OTP_PEPPER": "c" * 32,
            "CROPCARE_JWT_ALGORITHM": "HS256",
            "CROPCARE_CORS_ORIGINS": "https://cropcare.example.org",
        },
        clear=False,
    ):
        settings.validate_startup_security()

    # 6. Production fails when CROPCARE_OTP_PEPPER is missing
    with patch.dict(
        os.environ,
        {
            "CROPCARE_ENV": "production",
            "CROPCARE_AUTH_SECRET_KEY": "a" * 32,
            "CROPCARE_PIN_PEPPER": "b" * 32,
            "CROPCARE_OTP_PEPPER": "",
            "CROPCARE_JWT_ALGORITHM": "HS256",
            "CROPCARE_CORS_ORIGINS": "https://cropcare.example.org",
        },
        clear=False,
    ):
        with pytest.raises(RuntimeError, match="CROPCARE_OTP_PEPPER"):
            settings.validate_startup_security()

