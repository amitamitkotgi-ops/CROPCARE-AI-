"""
CROPCARE AI — Phase 11, Stage 3C.2: Farmer OTP Registration & Verification Tests
Covers all 24 required security, concurrency, SMS provider, and retention trigger tests
using isolated disposable SQLite databases ONLY. Never touches live cropcare_ai.db.
"""

import asyncio
import json
import logging
import os
import sqlite3
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import sessionmaker

from app.core.auth import (
    ROLE_FARMER,
    SCOPE_API_ACCESS,
    SCOPE_PIN_SETUP,
    decode_access_token,
    hash_pin,
)
from app.core.config import settings
from app.database.auth_models import OTPChallenge, User
from app.database.session import Base, get_db
from app.main import app
from app.services.otp_service import (
    IPRateLimitStore,
    PURPOSE_REGISTER,
    PURPOSE_RESET_PIN,
    hash_otp,
    request_registration_otp,
    verify_otp_hash,
    verify_registration_otp,
)
from app.services.sms_service import (
    DEFAULT_SMS_TIMEOUT_SECONDS,
    ConfiguredHTTPSMSProvider,
    MockSMSProvider,
    get_sms_provider,
)


def _make_disposable_db(tmp_path: Path, name: str = "stage3c2_test.db"):
    db_file = tmp_path / name
    engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False, "timeout": 15.0},
    )

    @event.listens_for(engine, "connect")
    def _pragmas(dbapi_conn, _):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys = ON;")
        cur.execute("PRAGMA journal_mode = WAL;")
        cur.close()

    Base.metadata.create_all(bind=engine)
    # Install Stage 3B OTP retention trigger on disposable DB
    with engine.begin() as conn:
        conn.execute(text("DROP TRIGGER IF EXISTS trg_otp_challenges_prevent_delete;"))
        conn.execute(text("""
            CREATE TRIGGER trg_otp_challenges_prevent_delete
            BEFORE DELETE ON otp_challenges
            WHEN
                datetime(OLD.created_at) IS NULL
                OR datetime(OLD.created_at) >= datetime('now', '-30 days')
                OR datetime(OLD.expires_at) IS NULL
                OR datetime(OLD.expires_at) >= datetime('now')
            BEGIN
                SELECT RAISE(ABORT, 'Security violation: otp_challenges rows within 30-day retention or unexpired challenges cannot be deleted');
            END;
        """))

    SessionFactory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    ip_store = IPRateLimitStore(db_path=tmp_path / f"rl_{name}")
    return engine, SessionFactory, ip_store


class _CaptureSMSProvider:
    """Test-only SMS provider capturing message text without logging or network calls."""

    def __init__(self):
        self.sent = []

    def send_otp(self, mobile_number: str, message_text: str):
        self.sent.append((mobile_number, message_text))
        from app.services.sms_service import SMSDeliveryResult
        return SMSDeliveryResult(status="mock", provider="test_capture", message_id="msg-1")


def _extract_otp(message_text: str) -> str:
    for token in message_text.split():
        cleaned = token.strip(".")
        if len(cleaned) == 6 and cleaned.isdigit():
            return cleaned
    raise AssertionError(f"No 6-digit OTP found in SMS: {message_text}")


def test_01_valid_otp_request_and_04_hash_stored(tmp_path):
    engine, SessionFactory, ip_store = _make_disposable_db(tmp_path)
    db = SessionFactory()
    sms = _CaptureSMSProvider()
    try:
        res = request_registration_otp(db, "9845012345", "10.0.0.1", sms_provider=sms, ip_store=ip_store)
        assert res["purpose"] == "REGISTER"
        assert res["expires_in_seconds"] == 300
        assert res["resend_cooldown_seconds"] == 60
        assert len(sms.sent) == 1
        otp = _extract_otp(sms.sent[0][1])

        row = db.query(OTPChallenge).filter_by(challenge_id=res["challenge_id"]).first()
        assert row is not None
        assert row.mobile_number == "+919845012345"
        assert row.otp_hash != otp
        assert otp not in row.otp_hash
        assert verify_otp_hash(otp, row.otp_salt, row.otp_hash) is True
    finally:
        db.close()
        engine.dispose()


def test_02_invalid_mobile_number_rejected(tmp_path):
    engine, SessionFactory, ip_store = _make_disposable_db(tmp_path)
    db = SessionFactory()
    try:
        for bad in ("1234567890", "98450", "abcdefghij", "+14155552671"):
            with pytest.raises(HTTPException) as exc:
                request_registration_otp(db, bad, "10.0.0.1", ip_store=ip_store)
            assert exc.value.status_code == 422
    finally:
        db.close()
        engine.dispose()


def test_03_cryptographically_generated_otp_uniqueness(tmp_path):
    engine, SessionFactory, ip_store = _make_disposable_db(tmp_path)
    db = SessionFactory()
    sms = _CaptureSMSProvider()
    try:
        otps = set()
        for i in range(5):
            request_registration_otp(db, f"984501234{i}", f"10.0.0.{i+1}", sms_provider=sms, ip_store=ip_store)
            otps.add(_extract_otp(sms.sent[-1][1]))
        assert len(otps) >= 4  # 6-digit CSPRNG collisions across 5 draws are ~1e-5
    finally:
        db.close()
        engine.dispose()


def test_05_correct_otp_verification_returns_pin_setup_only(tmp_path):
    engine, SessionFactory, ip_store = _make_disposable_db(tmp_path)
    db = SessionFactory()
    sms = _CaptureSMSProvider()
    try:
        req = request_registration_otp(db, "9845012345", "10.0.0.1", sms_provider=sms, ip_store=ip_store)
        otp = _extract_otp(sms.sent[0][1])

        ver = verify_registration_otp(db, req["challenge_id"], otp)
        assert ver["verified"] is True
        assert ver["next_step"] == "SET_PIN"
        tok = ver["verification_token"]

        # Must be accepted ONLY for SCOPE_PIN_SETUP, rejected for SCOPE_API_ACCESS
        with pytest.raises(HTTPException):
            decode_access_token(tok, expected_scope=SCOPE_API_ACCESS)
        decoded = decode_access_token(tok, expected_scope=SCOPE_PIN_SETUP)
        assert decoded.user_id == "+919845012345"
        assert decoded.role == ROLE_FARMER
    finally:
        db.close()
        engine.dispose()


def test_06_incorrect_otp_rejected_and_10_max_3_attempts(tmp_path):
    engine, SessionFactory, ip_store = _make_disposable_db(tmp_path)
    db = SessionFactory()
    sms = _CaptureSMSProvider()
    try:
        req = request_registration_otp(db, "9845012345", "10.0.0.1", sms_provider=sms, ip_store=ip_store)
        otp = _extract_otp(sms.sent[0][1])
        wrong_otp = "000000" if otp != "000000" else "999999"

        for _ in range(3):
            with pytest.raises(HTTPException) as exc:
                verify_registration_otp(db, req["challenge_id"], wrong_otp)
            assert exc.value.status_code == 400

        # 4th attempt with even the CORRECT OTP must fail because challenge is blocked/consumed
        with pytest.raises(HTTPException) as exc:
            verify_registration_otp(db, req["challenge_id"], otp)
        assert exc.value.status_code == 400

        row = db.query(OTPChallenge).filter_by(challenge_id=req["challenge_id"]).first()
        assert row.verify_attempts == 3
        assert row.is_consumed is True
    finally:
        db.close()
        engine.dispose()


def test_07_expired_otp_rejected(tmp_path):
    engine, SessionFactory, ip_store = _make_disposable_db(tmp_path)
    db = SessionFactory()
    sms = _CaptureSMSProvider()
    try:
        req = request_registration_otp(db, "9845012345", "10.0.0.1", sms_provider=sms, ip_store=ip_store)
        otp = _extract_otp(sms.sent[0][1])
        row = db.query(OTPChallenge).filter_by(challenge_id=req["challenge_id"]).first()
        row.expires_at = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(seconds=10)
        db.commit()

        with pytest.raises(HTTPException) as exc:
            verify_registration_otp(db, req["challenge_id"], otp)
        assert exc.value.status_code == 400
    finally:
        db.close()
        engine.dispose()


def test_08_reused_otp_rejected(tmp_path):
    engine, SessionFactory, ip_store = _make_disposable_db(tmp_path)
    db = SessionFactory()
    sms = _CaptureSMSProvider()
    try:
        req = request_registration_otp(db, "9845012345", "10.0.0.1", sms_provider=sms, ip_store=ip_store)
        otp = _extract_otp(sms.sent[0][1])
        verify_registration_otp(db, req["challenge_id"], otp)

        with pytest.raises(HTTPException) as exc:
            verify_registration_otp(db, req["challenge_id"], otp)
        assert exc.value.status_code == 400
    finally:
        db.close()
        engine.dispose()


def test_09_challenge_purpose_mismatch_rejected(tmp_path):
    engine, SessionFactory, ip_store = _make_disposable_db(tmp_path)
    db = SessionFactory()
    try:
        salt, h = hash_otp("123456")
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        cid = str(uuid.uuid4())
        db.add(OTPChallenge(
            challenge_id=cid,
            mobile_number="+919845012345",
            purpose=PURPOSE_RESET_PIN,
            otp_hash=h,
            otp_salt=salt,
            expires_at=now + timedelta(minutes=5),
            created_at=now,
        ))
        db.commit()

        with pytest.raises(HTTPException) as exc:
            verify_registration_otp(db, cid, "123456", expected_purpose=PURPOSE_REGISTER)
        assert exc.value.status_code == 400
    finally:
        db.close()
        engine.dispose()


def test_11_cooldown_12_15min_cap_and_13_24h_cap(tmp_path):
    engine, SessionFactory, ip_store = _make_disposable_db(tmp_path)
    db = SessionFactory()
    sms = _CaptureSMSProvider()
    try:
        # 1st request succeeds
        r1 = request_registration_otp(db, "9845012345", "10.0.0.1", sms_provider=sms, ip_store=ip_store)
        # Immediate resend blocked by 60s cooldown
        with pytest.raises(HTTPException) as exc:
            request_registration_otp(db, "9845012345", "10.0.0.1", sms_provider=sms, ip_store=ip_store)
        assert exc.value.status_code == 429

        # Backdate r1 by 70s, r2 by 70s -> allow 3 total within 15m, block 4th
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        db.query(OTPChallenge).filter_by(challenge_id=r1["challenge_id"]).update({"created_at": now - timedelta(minutes=10)})
        db.commit()
        r2 = request_registration_otp(db, "9845012345", "10.0.0.1", sms_provider=sms, ip_store=ip_store)
        db.query(OTPChallenge).filter_by(challenge_id=r2["challenge_id"]).update({"created_at": now - timedelta(minutes=5)})
        db.commit()
        r3 = request_registration_otp(db, "9845012345", "10.0.0.1", sms_provider=sms, ip_store=ip_store)
        db.query(OTPChallenge).filter_by(challenge_id=r3["challenge_id"]).update({"created_at": now - timedelta(minutes=2)})
        db.commit()

        with pytest.raises(HTTPException) as exc_15m:
            request_registration_otp(db, "9845012345", "10.0.0.1", sms_provider=sms, ip_store=ip_store)
        assert exc_15m.value.status_code == 429

        # Backdate all 3 by 2 hours, add 2 more (total 5 in 24h) -> 6th blocked by 24h cap
        for idx, cid in enumerate((r1["challenge_id"], r2["challenge_id"], r3["challenge_id"])):
            db.query(OTPChallenge).filter_by(challenge_id=cid).update({"created_at": now - timedelta(hours=5 - idx)})
        db.commit()
        r4 = request_registration_otp(db, "9845012345", "10.0.0.1", sms_provider=sms, ip_store=ip_store)
        db.query(OTPChallenge).filter_by(challenge_id=r4["challenge_id"]).update({"created_at": now - timedelta(minutes=30)})
        db.commit()
        r5 = request_registration_otp(db, "9845012345", "10.0.0.1", sms_provider=sms, ip_store=ip_store)
        db.query(OTPChallenge).filter_by(challenge_id=r5["challenge_id"]).update({"created_at": now - timedelta(minutes=20)})
        db.commit()

        with pytest.raises(HTTPException) as exc_24h:
            request_registration_otp(db, "9845012345", "10.0.0.1", sms_provider=sms, ip_store=ip_store)
        assert exc_24h.value.status_code == 429
    finally:
        db.close()
        engine.dispose()


def test_14_concurrent_request_and_15_concurrent_verification_protection(tmp_path):
    engine, SessionFactory, ip_store = _make_disposable_db(tmp_path, "concurrent.db")
    sms = _CaptureSMSProvider()

    def _req_worker(_):
        s = SessionFactory()
        try:
            request_registration_otp(s, "9845099999", "10.0.0.50", sms_provider=sms, ip_store=ip_store)
            return "ok"
        except HTTPException as e:
            return f"err:{e.status_code}"
        finally:
            s.close()

    with ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(_req_worker, range(4)))
    assert outcomes.count("ok") == 1
    assert outcomes.count("err:429") == 3

    # Concurrent verification: only 1 of 4 concurrent verify calls with correct OTP succeeds
    s_read = SessionFactory()
    cid = s_read.query(OTPChallenge).filter_by(mobile_number="+919845099999").first().challenge_id
    s_read.close()
    otp = _extract_otp(sms.sent[0][1])

    def _ver_worker(_):
        s = SessionFactory()
        try:
            verify_registration_otp(s, cid, otp)
            return "ok"
        except HTTPException as e:
            return f"err:{e.status_code}"
        finally:
            s.close()

    with ThreadPoolExecutor(max_workers=4) as pool:
        v_outcomes = list(pool.map(_ver_worker, range(4)))
    assert v_outcomes.count("ok") == 1
    assert v_outcomes.count("err:400") == 3
    engine.dispose()


def test_16_account_enumeration_resistance_and_17_no_otp_in_logs(tmp_path, caplog):
    engine, SessionFactory, ip_store = _make_disposable_db(tmp_path)
    db = SessionFactory()
    sms = _CaptureSMSProvider()
    try:
        salt, h = hash_pin("4829")
        db.add(User(
            user_id="u-existing",
            mobile_number="+919845055555",
            display_name="Existing Farmer",
            pin_hash=h,
            pin_salt=salt,
        ))
        db.commit()

        with caplog.at_level(logging.INFO):
            res_existing = request_registration_otp(db, "9845055555", "10.0.0.1", sms_provider=sms, ip_store=ip_store)
            res_new = request_registration_otp(db, "9845066666", "10.0.0.1", sms_provider=sms, ip_store=ip_store)

        assert res_existing.keys() == res_new.keys()
        assert res_existing["message"] == res_new["message"]
        assert res_existing["purpose"] == res_new["purpose"] == "REGISTER"

        otp1 = _extract_otp(sms.sent[0][1])
        otp2 = _extract_otp(sms.sent[1][1])
        log_text = caplog.text
        assert otp1 not in log_text
        assert otp2 not in log_text
        assert "9845055555" not in log_text
        assert "9845066666" not in log_text
    finally:
        db.close()
        engine.dispose()


def test_18_mock_sms_dev_only_19_prod_rejected_20_missing_creds_fail_closed():
    with patch.dict(os.environ, {"CROPCARE_ENV": "development", "CROPCARE_SMS_PROVIDER": "mock"}, clear=False):
        prov = get_sms_provider()
        assert isinstance(prov, MockSMSProvider)
        res = prov.send_otp("+919845012345", "code")
        assert res.status == "mock"

    with patch.dict(os.environ, {"CROPCARE_ENV": "production", "CROPCARE_SMS_PROVIDER": "mock"}, clear=False):
        with pytest.raises(RuntimeError, match="Mock SMS"):
            get_sms_provider()
        with pytest.raises(RuntimeError, match="prohibited in production"):
            MockSMSProvider().send_otp("+919845012345", "code")

    with patch.dict(
        os.environ,
        {"CROPCARE_ENV": "production", "CROPCARE_SMS_PROVIDER": "http", "CROPCARE_SMS_API_URL": "", "CROPCARE_SMS_API_KEY": ""},
        clear=False,
    ):
        with pytest.raises(RuntimeError, match="CROPCARE_SMS_API_URL"):
            get_sms_provider()


def test_21_otp_retention_trigger_and_22_db_integrity(tmp_path):
    engine, SessionFactory, ip_store = _make_disposable_db(tmp_path)
    db = SessionFactory()
    sms = _CaptureSMSProvider()
    try:
        req = request_registration_otp(db, "9845012345", "10.0.0.1", sms_provider=sms, ip_store=ip_store)
        with pytest.raises(Exception):
            db.execute(text("DELETE FROM otp_challenges WHERE challenge_id = :cid"), {"cid": req["challenge_id"]})
            db.commit()
        db.rollback()

        ic = db.execute(text("PRAGMA integrity_check")).fetchone()[0]
        fk = db.execute(text("PRAGMA foreign_key_check")).fetchall()
        assert ic == "ok"
        assert fk == []
    finally:
        db.close()
        engine.dispose()


def test_23_and_24_fastapi_endpoints_register_and_verify_otp_e2e(tmp_path):
    from tests.test_geospatial_endpoints import asgi_request

    engine, SessionFactory, ip_store = _make_disposable_db(tmp_path, "e2e_otp.db")
    sms = _CaptureSMSProvider()

    def _override_db():
        s = SessionFactory()
        try:
            yield s
        finally:
            s.close()

    app.dependency_overrides[get_db] = _override_db
    try:
        with patch("app.services.otp_service.get_sms_provider", return_value=sms), patch(
            "app.services.otp_service.IPRateLimitStore", return_value=ip_store
        ):
            code, reg_body = asyncio.run(
                asgi_request(
                    app,
                    method="POST",
                    path="/api/auth/farmer/register",
                    headers=[("Content-Type", "application/json")],
                    body=json.dumps({"mobile_number": "9845012345"}).encode("utf-8"),
                )
            )
            assert code == 200
            assert "challenge_id" in reg_body
            otp = _extract_otp(sms.sent[0][1])

            code2, ver_body = asyncio.run(
                asgi_request(
                    app,
                    method="POST",
                    path="/api/auth/farmer/verify-otp",
                    headers=[("Content-Type", "application/json")],
                    body=json.dumps({"challenge_id": reg_body["challenge_id"], "otp_code": otp}).encode("utf-8"),
                )
            )
            assert code2 == 200
            assert ver_body["verified"] is True
            assert ver_body["next_step"] == "SET_PIN"
            assert "verification_token" in ver_body
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_25_aud07_otp_pepper_and_versioned_hash_hardening():
    # 1. Missing OTP pepper rejected (never falls back to PIN pepper)
    salt, h = hash_otp("482910")
    assert h.startswith("v1$pbkdf2_sha256$100000$")
    assert len(h.split("$")) == 5

    with patch.dict(os.environ, {"CROPCARE_OTP_PEPPER": ""}, clear=False), patch.object(settings, "OTP_PEPPER", None):
        with pytest.raises(RuntimeError, match="CROPCARE_OTP_PEPPER is not configured"):
            hash_otp("482910")
        with pytest.raises(RuntimeError, match="CROPCARE_OTP_PEPPER is not configured"):
            verify_otp_hash("482910", salt, h)

    # 2. Different salts for identical OTPs
    s1, h1 = hash_otp("482910")
    s2, h2 = hash_otp("482910")
    assert s1 != s2 and h1 != h2
    assert verify_otp_hash("482910", s1, h1) is True
    assert verify_otp_hash("482910", s2, h2) is True

    # 3 & 4. Correct vs incorrect OTP
    assert verify_otp_hash("000000", s1, h1) is False

    # 5 & 6. Wrong pepper / DB-only copy without right pepper rejected
    assert verify_otp_hash("482910", s1, h1, otp_pepper="x" * 32) is False

    # 7-14. Tampered digest, tampered salt, stored salt mismatch, unsupported version/alg, bad iterations, invalid b64, truncated
    parts = h1.split("$")
    assert verify_otp_hash("482910", s1, "$".join(parts[:4] + [parts[4][:-4] + "AAAA"])) is False
    assert verify_otp_hash("482910", s1, "$".join(parts[:3] + [parts[3][:-4] + "BBBB", parts[4]])) is False
    assert verify_otp_hash("482910", s2, h1) is False  # separate stored salt mismatch
    assert verify_otp_hash("482910", "", h1) is False
    assert verify_otp_hash("482910", s1, f"v2$pbkdf2_sha256$100000${parts[3]}${parts[4]}") is False
    assert verify_otp_hash("482910", s1, f"v1$sha1$100000${parts[3]}${parts[4]}") is False
    assert verify_otp_hash("482910", s1, f"v1$pbkdf2_sha256$99999999${parts[3]}${parts[4]}") is False
    assert verify_otp_hash("482910", s1, f"v1$pbkdf2_sha256$10${parts[3]}${parts[4]}") is False
    assert verify_otp_hash("482910", s1, "v1$pbkdf2_sha256$100000$!!!$@@@") is False
    assert verify_otp_hash("482910", s1, "v1$pbkdf2_sha256$100000") is False


def test_26_aud08_sms_https_timeout_and_credential_safety(caplog):
    # 16. HTTPS URL accepted & default 10s timeout validated
    prov = ConfiguredHTTPSMSProvider(
        api_url="https://sms.example.org/v1/send",
        api_key="super_secret_sms_api_key_value",
    )
    assert prov.timeout_seconds == DEFAULT_SMS_TIMEOUT_SECONDS == 10.0
    # 25. Unwired HTTP transport never reports false success
    res = prov.send_otp("+919845012345", "msg")
    assert res.status == "failed"

    # 17-19. HTTP, malformed, and embedded-credential URLs rejected
    for bad_url in (
        "http://sms.example.org/v1/send",
        "not-a-url",
        "https:///missing-host",
        "https://user:pass@sms.example.org/v1/send",
    ):
        with pytest.raises(RuntimeError):
            ConfiguredHTTPSMSProvider(api_url=bad_url, api_key="secret_key_val")

    # 21. Invalid timeout rejected
    for bad_timeout in (0, -5, 120.0, float("nan"), True):
        with pytest.raises(RuntimeError):
            ConfiguredHTTPSMSProvider(
                api_url="https://sms.example.org/v1/send",
                api_key="secret_key_val",
                timeout_seconds=bad_timeout,
            )

    # 22 & 23. Provider timeout handled safely and API key never appears in logs or results
    with caplog.at_level(logging.DEBUG):
        with patch.object(prov, "_dispatch_http", side_effect=TimeoutError("timed out")):
            t_res = prov.send_otp("+919845012345", "msg")
            assert t_res.status == "failed"
            assert "timed out" in (t_res.detail or "")
            assert "super_secret_sms_api_key_value" not in (t_res.detail or "")
            assert "super_secret_sms_api_key_value" not in caplog.text


def test_27_stage3c_2_4_otp_pepper_placeholder_and_prod_validation(caplog):
    placeholder = "REPLACE_WITH_32_PLUS_BYTE_RANDOM_HEX_OTP_PEPPER"
    valid_secret = "a" * 32
    valid_pin_pepper = "b" * 32
    valid_otp_pepper = "c" * 32
    weak_otp_pepper = "short_otp_pepper"

    # 1. Exact .env.example OTP pepper placeholder rejected at production startup & get_otp_pepper()
    with patch.dict(
        os.environ,
        {
            "CROPCARE_ENV": "production",
            "CROPCARE_AUTH_SECRET_KEY": valid_secret,
            "CROPCARE_PIN_PEPPER": valid_pin_pepper,
            "CROPCARE_OTP_PEPPER": placeholder,
            "CROPCARE_JWT_ALGORITHM": "HS256",
            "CROPCARE_CORS_ORIGINS": "https://cropcare.example.org",
        },
        clear=False,
    ):
        with caplog.at_level(logging.DEBUG):
            with pytest.raises(RuntimeError) as exc_startup:
                settings.validate_startup_security()
            assert placeholder not in str(exc_startup.value)
            with pytest.raises(RuntimeError) as exc_hash:
                hash_otp("482910")
            assert placeholder not in str(exc_hash.value)
            with pytest.raises(RuntimeError) as exc_verify:
                verify_otp_hash("482910", "AAAAAAAAAAAAAAAAAAAAAA", "v1$pbkdf2_sha256$100000$AAAAAAAAAAAAAAAAAAAAAA$" + "B" * 43)
            assert placeholder not in str(exc_verify.value)
            assert placeholder not in caplog.text

    # 2. Missing OTP pepper rejected in production
    with patch.dict(
        os.environ,
        {
            "CROPCARE_ENV": "production",
            "CROPCARE_AUTH_SECRET_KEY": valid_secret,
            "CROPCARE_PIN_PEPPER": valid_pin_pepper,
            "CROPCARE_OTP_PEPPER": "",
            "CROPCARE_JWT_ALGORITHM": "HS256",
            "CROPCARE_CORS_ORIGINS": "https://cropcare.example.org",
        },
        clear=False,
    ), patch.object(settings, "OTP_PEPPER", None):
        with pytest.raises(RuntimeError, match="CROPCARE_OTP_PEPPER"):
            settings.validate_startup_security()
        with pytest.raises(RuntimeError, match="CROPCARE_OTP_PEPPER"):
            hash_otp("482910")

    # 3. Weak OTP pepper (< 32 chars) rejected in production without leaking secret
    with patch.dict(
        os.environ,
        {
            "CROPCARE_ENV": "production",
            "CROPCARE_AUTH_SECRET_KEY": valid_secret,
            "CROPCARE_PIN_PEPPER": valid_pin_pepper,
            "CROPCARE_OTP_PEPPER": weak_otp_pepper,
            "CROPCARE_JWT_ALGORITHM": "HS256",
            "CROPCARE_CORS_ORIGINS": "https://cropcare.example.org",
        },
        clear=False,
    ):
        with pytest.raises(RuntimeError) as exc_weak_startup:
            settings.validate_startup_security()
        assert weak_otp_pepper not in str(exc_weak_startup.value)
        with pytest.raises(RuntimeError) as exc_weak_hash:
            hash_otp("482910")
        assert weak_otp_pepper not in str(exc_weak_hash.value)

    # 4. Valid configured OTP pepper accepted and PIN pepper validation remains unchanged
    with patch.dict(
        os.environ,
        {
            "CROPCARE_ENV": "production",
            "CROPCARE_AUTH_SECRET_KEY": valid_secret,
            "CROPCARE_PIN_PEPPER": valid_pin_pepper,
            "CROPCARE_OTP_PEPPER": valid_otp_pepper,
            "CROPCARE_JWT_ALGORITHM": "HS256",
            "CROPCARE_CORS_ORIGINS": "https://cropcare.example.org",
        },
        clear=False,
    ):
        settings.validate_startup_security()
        s, h = hash_otp("482910")
        assert verify_otp_hash("482910", s, h) is True

    # 5. PIN pepper placeholder still rejected at production startup
    with patch.dict(
        os.environ,
        {
            "CROPCARE_ENV": "production",
            "CROPCARE_AUTH_SECRET_KEY": valid_secret,
            "CROPCARE_PIN_PEPPER": "REPLACE_WITH_32_PLUS_BYTE_RANDOM_HEX_PEPPER",
            "CROPCARE_OTP_PEPPER": valid_otp_pepper,
            "CROPCARE_JWT_ALGORITHM": "HS256",
            "CROPCARE_CORS_ORIGINS": "https://cropcare.example.org",
        },
        clear=False,
    ):
        with pytest.raises(RuntimeError, match="CROPCARE_PIN_PEPPER"):
            settings.validate_startup_security()


