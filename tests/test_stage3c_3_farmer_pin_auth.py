"""
CROPCARE AI — Stage 3C.3 Farmer PIN Setup, Login, Logout, Reset & Account Protection Tests
Uses disposable SQLite databases and isolated test configurations.
Never touches live cropcare_ai.db or sends real SMS.
"""

import asyncio
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from app.core.auth import (
    ROLE_EXPERT_AGRONOMIST,
    ROLE_FARMER,
    SCOPE_API_ACCESS,
    SCOPE_PIN_SETUP,
    create_access_token,
)
from app.core.config import settings
from app.database.auth_models import OTPChallenge, User
from app.database.session import Base, get_db
from app.main import app
from app.services.farmer_auth_service import (
    MAX_CONSECUTIVE_PIN_FAILURES,
    login_farmer_with_pin,
    set_farmer_pin,
)
from app.services.otp_service import (
    IP_LOGIN_MAX_15_MIN,
    IPRateLimitStore,
    PURPOSE_REGISTER,
    PURPOSE_RESET_PIN,
    hash_otp,
    verify_pin_reset_otp,
    verify_registration_otp,
)
from tests.test_geospatial_endpoints import asgi_request


def _utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _create_isolated_db(db_path: Path):
    engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False, "timeout": 15},
    )

    @event.listens_for(engine, "connect")
    def _set_pragma(dbapi_conn, _conn_record):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON;")
        cur.execute("PRAGMA journal_mode=WAL;")
        cur.close()

    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    return engine, SessionLocal


def _post(path: str, payload: Optional[dict] = None, token: Optional[str] = None) -> tuple[int, dict]:
    headers = [("Content-Type", "application/json")]
    if token is not None:
        headers.append(("Authorization", f"Bearer {token}"))
    body = json.dumps(payload).encode("utf-8") if payload is not None else b""
    return asyncio.run(asgi_request(app, method="POST", path=path, headers=headers, body=body))


def _seed_verified_otp_token(db, mobile: str, purpose: str, otp_code: str = "482910") -> tuple[str, str]:
    """Helper to create an OTP challenge and verify it to obtain a scoped token + challenge_id."""
    salt, otp_hash = hash_otp(otp_code)
    cid = f"cid-{purpose.lower()}-{os.urandom(4).hex()}"
    now = _utc_now()
    db.add(
        OTPChallenge(
            challenge_id=cid,
            mobile_number=mobile,
            purpose=purpose,
            otp_hash=otp_hash,
            otp_salt=salt,
            expires_at=now + timedelta(minutes=5),
            verify_attempts=0,
            is_consumed=False,
            created_at=now,
        )
    )
    db.commit()
    if purpose == PURPOSE_REGISTER:
        res = verify_registration_otp(db, cid, otp_code)
    else:
        res = verify_pin_reset_otp(db, cid, otp_code)
    return res["verification_token"], cid


@pytest.fixture()
def isolated_env(tmp_path: Path):
    db_path = tmp_path / "stage3c3_test.db"
    rl_path = tmp_path / "stage3c3_ratelimit.db"
    engine, SessionLocal = _create_isolated_db(db_path)

    def _override_get_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_get_db
    with patch.object(settings, "RATE_LIMIT_DB_PATH", rl_path):
        yield SessionLocal, db_path, rl_path

    app.dependency_overrides.clear()
    engine.dispose()


def test_01_to_07_pin_setup_security_and_validation(isolated_env):
    SessionLocal, _, _ = isolated_env
    mobile = "+919845011111"

    with SessionLocal() as db:
        pin_setup_token, _ = _seed_verified_otp_token(db, mobile, PURPOSE_REGISTER)

    # 2. Missing pin_setup token rejected
    code_missing, _ = _post("/api/auth/farmer/set-pin", {"pin": "4927"})
    assert code_missing == 401

    # 2b. Expired pin_setup token rejected
    expired_token = create_access_token(
        user_id=mobile,
        role=ROLE_FARMER,
        expires_delta=timedelta(seconds=-10),
        scope=SCOPE_PIN_SETUP,
        extra_claims={"cid": "x", "nonce": "y", "purpose": PURPOSE_REGISTER},
    )
    code_exp, _ = _post("/api/auth/farmer/set-pin", {"pin": "4927"}, token=expired_token)
    assert code_exp == 401

    # 4. api_access token rejected by PIN setup
    api_token = create_access_token(user_id="some-user", role=ROLE_FARMER, scope=SCOPE_API_ACCESS)
    code_api, _ = _post("/api/auth/farmer/set-pin", {"pin": "4927"}, token=api_token)
    assert code_api == 401

    # 5. Weak PIN rejected (e.g. 1234)
    code_weak, _ = _post("/api/auth/farmer/set-pin", {"pin": "1234"}, token=pin_setup_token)
    assert code_weak == 422

    # 6. Invalid PIN format rejected
    code_fmt, _ = _post("/api/auth/farmer/set-pin", {"pin": "12ab"}, token=pin_setup_token)
    assert code_fmt == 422

    # 1. Valid first-time PIN setup succeeds and issues api_access JWT with server-assigned role
    code_ok, body = _post(
        "/api/auth/farmer/set-pin",
        {"pin": "4927", "display_name": "Ramesh Gowda", "preferred_language": "kn"},
        token=pin_setup_token,
    )
    assert code_ok == 201, body
    assert body["access_token"]
    assert body["role"] == ROLE_FARMER
    assert body["display_name"] == "Ramesh Gowda"

    # Verify stored hash & matching salt in DB
    with SessionLocal() as db:
        user = db.query(User).filter(User.mobile_number == mobile).first()
        assert user is not None
        assert user.role == "farmer"
        assert user.pin_hash.startswith("v1$pbkdf2_sha256$100000$")
        assert user.pin_hash.split("$")[3] == user.pin_salt

    # 3. Reused verification nonce / token rejected
    code_reuse, _ = _post("/api/auth/farmer/set-pin", {"pin": "5839"}, token=pin_setup_token)
    assert code_reuse == 401

    # 7. Duplicate mobile registration rejected even with a fresh OTP verification token
    with SessionLocal() as db:
        token2, _ = _seed_verified_otp_token(db, mobile, PURPOSE_REGISTER, otp_code="654321")
    code_dup, _ = _post("/api/auth/farmer/set-pin", {"pin": "5839"}, token=token2)
    assert code_dup == 409


def test_08_to_16_login_lockout_and_persistence(isolated_env):
    SessionLocal, db_path, _ = isolated_env
    mobile = "+919845022222"

    with SessionLocal() as db:
        tok, _ = _seed_verified_otp_token(db, mobile, PURPOSE_REGISTER)
        set_farmer_pin(db, tok, "4927", display_name="Lakshmi", preferred_language="en")

    # 10. Generic error for unknown account vs existing account
    code_unk, body_unk = _post("/api/auth/farmer/login", {"mobile_number": "+919845099999", "pin": "4927"})
    code_wrong, body_wrong = _post("/api/auth/farmer/login", {"mobile_number": mobile, "pin": "8371"})
    assert code_unk == 401
    assert code_wrong == 401
    assert body_unk == body_wrong

    # 8. Correct PIN login succeeds and resets counter
    code_ok, body_ok = _post("/api/auth/farmer/login", {"mobile_number": mobile, "pin": "4927"})
    assert code_ok == 200
    assert body_ok["access_token"]

    with SessionLocal() as db:
        u = db.query(User).filter(User.mobile_number == mobile).first()
        assert u.failed_pin_attempts == 0
        assert u.locked_until is None

    # 11 & 12. Five consecutive failed attempts trigger 15-minute lockout
    for _ in range(MAX_CONSECUTIVE_PIN_FAILURES):
        code_fail, _ = _post("/api/auth/farmer/login", {"mobile_number": mobile, "pin": "8371"})
        assert code_fail == 401

    # 13. Login blocked during lockout (even with correct PIN!)
    code_locked, _ = _post("/api/auth/farmer/login", {"mobile_number": mobile, "pin": "4927"})
    assert code_locked == 429

    # 16. Persistent lockout survives process restart (new engine & session on same DB file)
    engine2, SessionLocal2 = _create_isolated_db(db_path)
    try:
        with SessionLocal2() as db2:
            u2 = db2.query(User).filter(User.mobile_number == mobile).first()
            assert u2.failed_pin_attempts == MAX_CONSECUTIVE_PIN_FAILURES
            assert u2.locked_until is not None
            with pytest.raises(Exception) as exc_info:
                login_farmer_with_pin(db2, mobile, "4927", ip_store=IPRateLimitStore())
            assert getattr(exc_info.value, "status_code", None) == 429

            # 14 & 15. Simulate lockout expiration -> login permitted & resets failed_pin_attempts
            u2.locked_until = _utc_now() - timedelta(seconds=1)
            db2.commit()
            ok_after = login_farmer_with_pin(db2, mobile, "4927", ip_store=IPRateLimitStore())
            assert ok_after["access_token"]
            db2.refresh(u2)
            assert u2.failed_pin_attempts == 0
            assert u2.locked_until is None
    finally:
        engine2.dispose()


def test_17_concurrent_login_protection_and_18_ip_rate_limit(isolated_env):
    SessionLocal, _, rl_path = isolated_env
    mobile = "+919845033333"

    with SessionLocal() as db:
        tok, _ = _seed_verified_otp_token(db, mobile, PURPOSE_REGISTER)
        set_farmer_pin(db, tok, "4927", display_name="Suresh")

    # 17. Concurrent wrong PIN attempts must atomically accumulate and lock after 5 failures
    def _attempt(_idx: int):
        with SessionLocal() as db_thread:
            try:
                login_farmer_with_pin(db_thread, mobile, "8371", client_ip="10.1.1.5", ip_store=IPRateLimitStore(rl_path))
                return 200
            except Exception as exc:
                return getattr(exc, "status_code", 500)

    with ThreadPoolExecutor(max_workers=4) as pool:
        statuses = list(pool.map(_attempt, range(8)))

    assert statuses.count(401) == MAX_CONSECUTIVE_PIN_FAILURES
    assert statuses.count(429) == 8 - MAX_CONSECUTIVE_PIN_FAILURES

    # 18. Persistent IP rate limiting blocks excessive login attempts from same IP
    store = IPRateLimitStore(rl_path)
    for _ in range(IP_LOGIN_MAX_15_MIN):
        store.check_and_record_login("192.168.10.50")
    with pytest.raises(Exception) as exc_ip:
        store.check_and_record_login("192.168.10.50")
    assert getattr(exc_ip.value, "status_code", None) == 429


def test_19_to_21_token_version_and_logout_revocation(isolated_env):
    SessionLocal, _, _ = isolated_env
    m1 = "+919845044444"
    m2 = "+919845055555"

    with SessionLocal() as db:
        t1, _ = _seed_verified_otp_token(db, m1, PURPOSE_REGISTER)
        res1 = set_farmer_pin(db, t1, "4927", display_name="Farmer One")
        t2, _ = _seed_verified_otp_token(db, m2, PURPOSE_REGISTER)
        res2 = set_farmer_pin(db, t2, "5839", display_name="Farmer Two")

    tok1 = res1["access_token"]
    tok2 = res2["access_token"]

    # 20. Logout invalidates tok1
    c_out, b_out = _post("/api/auth/farmer/logout", token=tok1)
    assert c_out == 200
    assert b_out["logged_out"] is True

    # 21. Revoked token rejected on subsequent authenticated calls
    c_rev, _ = _post("/api/auth/farmer/logout", token=tok1)
    assert c_rev == 401

    # 20b. Unrelated user tok2 remains unaffected
    c_other, _ = _post("/api/auth/farmer/logout", token=tok2)
    assert c_other == 200

    # 19. Fresh login issues token with incremented token_version=2
    c_login, _ = _post("/api/auth/farmer/login", {"mobile_number": m1, "pin": "4927"})
    assert c_login == 200
    with SessionLocal() as db:
        u1 = db.query(User).filter(User.mobile_number == m1).first()
        assert u1.token_version == 2


def test_22_to_29_pin_reset_purpose_isolation_and_session_invalidation(isolated_env):
    SessionLocal, _, _ = isolated_env
    mobile = "+919845066666"

    with SessionLocal() as db:
        t_reg, _ = _seed_verified_otp_token(db, mobile, PURPOSE_REGISTER)
        reg_res = set_farmer_pin(db, t_reg, "4927", display_name="Kavitha")
    old_api_token = reg_res["access_token"]

    # 23. Registration OTP cannot verify via reset-pin/verify-otp
    with SessionLocal() as db:
        salt_r, hash_r = hash_otp("112233")
        db.add(
            OTPChallenge(
                challenge_id="cid-reg-only",
                mobile_number=mobile,
                purpose=PURPOSE_REGISTER,
                otp_hash=hash_r,
                otp_salt=salt_r,
                expires_at=_utc_now() + timedelta(minutes=5),
                verify_attempts=0,
                is_consumed=False,
                created_at=_utc_now(),
            )
        )
        db.commit()
    c_cross1, _ = _post("/api/auth/farmer/reset-pin/verify-otp", {"challenge_id": "cid-reg-only", "otp_code": "112233"})
    assert c_cross1 == 400

    # 22. Request PIN reset OTP (via endpoint) & 24. Reset OTP cannot register an account
    c_req, b_req = _post("/api/auth/farmer/reset-pin/request-otp", {"mobile_number": mobile})
    assert c_req == 200
    reset_cid = b_req["challenge_id"]
    assert b_req["purpose"] == PURPOSE_RESET_PIN

    with SessionLocal() as db:
        ch = db.query(OTPChallenge).filter(OTPChallenge.challenge_id == reset_cid).first()
        s_new, h_new = hash_otp("778899")
        ch.otp_salt = s_new
        ch.otp_hash = h_new
        db.commit()

    # 24. Reset OTP challenge rejected by registration verify-otp
    c_cross2, _ = _post("/api/auth/farmer/verify-otp", {"challenge_id": reset_cid, "otp_code": "778899"})
    assert c_cross2 == 400

    # Verify reset OTP -> issues pin_reset token
    c_ver, b_ver = _post("/api/auth/farmer/reset-pin/verify-otp", {"challenge_id": reset_cid, "otp_code": "778899"})
    assert c_ver == 200
    reset_token = b_ver["verification_token"]

    # 25. Replay of reset OTP rejected
    c_replay, _ = _post("/api/auth/farmer/reset-pin/verify-otp", {"challenge_id": reset_cid, "otp_code": "778899"})
    assert c_replay == 400

    # 26. Reset token restricted: rejected by ordinary API endpoint & set-pin
    c_guard1, _ = _post("/api/auth/farmer/logout", token=reset_token)
    assert c_guard1 == 401
    c_guard2, _ = _post("/api/auth/farmer/set-pin", {"pin": "5839"}, token=reset_token)
    assert c_guard2 == 401

    # Confirm PIN reset
    c_conf, b_conf = _post("/api/auth/farmer/reset-pin/confirm", {"new_pin": "6482"}, token=reset_token)
    assert c_conf == 200
    assert b_conf["reset_completed"] is True

    # 25b. Reuse of reset token / nonce rejected
    c_reuse_reset, _ = _post("/api/auth/farmer/reset-pin/confirm", {"new_pin": "7391"}, token=reset_token)
    assert c_reuse_reset == 401

    # 27. Previous active session invalidated after PIN reset
    c_old_sess, _ = _post("/api/auth/farmer/logout", token=old_api_token)
    assert c_old_sess == 401

    # 28. Old PIN rejected after reset
    c_old_pin, _ = _post("/api/auth/farmer/login", {"mobile_number": mobile, "pin": "4927"})
    assert c_old_pin == 401

    # 29. New PIN accepted after reset
    c_new_pin, b_new_pin = _post("/api/auth/farmer/login", {"mobile_number": mobile, "pin": "6482"})
    assert c_new_pin == 200
    assert b_new_pin["access_token"]


def test_30_no_secrets_or_pins_in_logs_and_31_staff_auth_compatible(isolated_env, caplog):
    SessionLocal, _, _ = isolated_env
    mobile = "+919845077777"
    pin_val = "7391"

    with caplog.at_level(logging.DEBUG):
        with SessionLocal() as db:
            tok, _ = _seed_verified_otp_token(db, mobile, PURPOSE_REGISTER)
        _post("/api/auth/farmer/set-pin", {"pin": pin_val, "display_name": "Basavaraj"}, token=tok)
        _post("/api/auth/farmer/login", {"mobile_number": mobile, "pin": pin_val})

        # 30. Plaintext PIN, mobile number, and peppers must never appear in logs
        assert pin_val not in caplog.text
        assert "9845077777" not in caplog.text
        assert os.environ.get("CROPCARE_PIN_PEPPER", "x") not in caplog.text

    # 31. Existing staff authentication remains compatible
    c_staff, b_staff = _post("/api/auth/token", {"username": "dr_sharma", "password": "ExpertPassword2026!"})
    assert c_staff == 200
    assert b_staff["role"] == ROLE_EXPERT_AGRONOMIST
