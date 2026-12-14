"""
CROPCARE AI — Stage 3D.5 Farmer Profile & Persistent Language Preferences Tests
Uses disposable SQLite databases and isolated Streamlit state.
Never touches live cropcare_ai.db.
"""

import asyncio
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional
from unittest.mock import patch

import pytest
import streamlit as st
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from app.core.config import settings
from app.database.auth_models import OTPChallenge, User
from app.database.session import Base, get_db
from app.main import app
from app.services.farmer_auth_service import set_farmer_pin
from app.services.otp_service import PURPOSE_REGISTER, hash_otp, verify_registration_otp
from frontend.utils.state import init_session_state, is_farmer_authenticated, set_farmer_auth
from frontend.views.profile import fetch_farmer_profile, submit_farmer_profile_update
from tests.test_geospatial_endpoints import asgi_request


def _utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _request(method: str, path: str, payload: Optional[dict] = None, token: Optional[str] = None) -> tuple[int, dict]:
    headers = [("Content-Type", "application/json")]
    if token is not None:
        headers.append(("Authorization", f"Bearer {token}"))
    body = json.dumps(payload).encode("utf-8") if payload is not None else b""
    return asyncio.run(asgi_request(app, method=method, path=path, headers=headers, body=body))


@pytest.fixture()
def isolated_profile_env(tmp_path: Path):
    db_path = tmp_path / "stage3d5_profile.db"
    rl_path = tmp_path / "stage3d5_rl.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False, "timeout": 15})

    @event.listens_for(engine, "connect")
    def _set_pragma(dbapi_conn, _conn_record):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON;")
        cur.execute("PRAGMA journal_mode=WAL;")
        cur.close()

    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    def _override_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_db
    st.session_state.clear()
    init_session_state()

    with patch.object(settings, "RATE_LIMIT_DB_PATH", rl_path):
        yield SessionLocal

    app.dependency_overrides.clear()
    st.session_state.clear()
    engine.dispose()


def _register_farmer(SessionLocal, mobile: str = "+919845012345", name: str = "Ramesh Gowda", lang: str = "en") -> str:
    with SessionLocal() as db:
        salt, otp_hash = hash_otp("482910")
        cid = f"cid-{os.urandom(4).hex()}"
        now = _utc_now()
        db.add(
            OTPChallenge(
                challenge_id=cid,
                mobile_number=mobile,
                purpose=PURPOSE_REGISTER,
                otp_hash=otp_hash,
                otp_salt=salt,
                expires_at=now + timedelta(minutes=5),
                verify_attempts=0,
                is_consumed=False,
                created_at=now,
            )
        )
        db.commit()
        ver = verify_registration_otp(db, cid, "482910")
        res = set_farmer_pin(db, ver["verification_token"], "4927", display_name=name, preferred_language=lang)
        return res["access_token"]


def test_01_to_08_backend_profile_get_patch_and_security_boundaries(isolated_profile_env):
    SessionLocal = isolated_profile_env
    token = _register_farmer(SessionLocal, mobile="+919845012345", name="Ramesh Gowda", lang="en")

    # 2. Unauthenticated profile access rejected (401)
    c_unauth, _ = _request("GET", "/api/auth/farmer/me")
    assert c_unauth == 401
    c_unauth_p, _ = _request("PATCH", "/api/auth/farmer/profile", {"full_name": "Hacker"})
    assert c_unauth_p == 401

    # 1. Authenticated profile retrieval returns only safe fields (no user_id, pin_hash, pin_salt, token_version)
    c_me, b_me = _request("GET", "/api/auth/farmer/me", token=token)
    assert c_me == 200
    assert b_me == {
        "full_name": "Ramesh Gowda",
        "mobile_number": "+919845012345",
        "preferred_language": "en",
        "account_status": "active",
        "is_active": True,
    }
    for forbidden in ("user_id", "pin_hash", "pin_salt", "token_version", "failed_pin_attempts"):
        assert forbidden not in b_me

    # 3. Profile update (full_name + preferred_language)
    c_upd, b_upd = _request(
        "PATCH",
        "/api/auth/farmer/profile",
        {"full_name": "Ramesh K Gowda", "preferred_language": "kn"},
        token=token,
    )
    assert c_upd == 200
    assert b_upd["full_name"] == "Ramesh K Gowda"
    assert b_upd["preferred_language"] == "kn"
    assert b_upd["mobile_number"] == "+919845012345"

    # 4. Invalid language rejected (422)
    c_lang, _ = _request("PATCH", "/api/auth/farmer/profile", {"preferred_language": "fr"}, token=token)
    assert c_lang == 422

    # 5. Invalid full_name rejected (422)
    c_name_empty, _ = _request("PATCH", "/api/auth/farmer/profile", {"full_name": "   "}, token=token)
    assert c_name_empty == 422
    c_name_long, _ = _request("PATCH", "/api/auth/farmer/profile", {"full_name": "A" * 81}, token=token)
    assert c_name_long == 422

    # 6, 7 & 8. Mobile number, role, and PIN/security fields cannot be modified (extra="forbid" -> 422)
    for forbidden_payload in (
        {"mobile_number": "+919999999999"},
        {"role": "SYSTEM_ADMIN"},
        {"pin_hash": "tampered"},
        {"token_version": 99},
        {"is_active": False},
        {"failed_pin_attempts": 0},
    ):
        c_forb, _ = _request("PATCH", "/api/auth/farmer/profile", forbidden_payload, token=token)
        assert c_forb == 422


def test_09_and_11_language_persistence_across_logout_and_login(isolated_profile_env):
    SessionLocal = isolated_profile_env
    # 11. Registration with preferred_language="en"
    token = _register_farmer(SessionLocal, mobile="+919845022222", name="Lakshmi", lang="en")

    # Update language to Kannada ("kn") via PATCH
    c_upd, _ = _request("PATCH", "/api/auth/farmer/profile", {"preferred_language": "kn"}, token=token)
    assert c_upd == 200

    # Logout (revokes old token)
    c_out, _ = _request("POST", "/api/auth/farmer/logout", token=token)
    assert c_out == 200

    # Re-login -> returns saved preferred_language="kn"
    c_login, b_login = _request("POST", "/api/auth/farmer/login", {"mobile_number": "+919845022222", "pin": "4927"})
    assert c_login == 200
    assert b_login["preferred_language"] == "kn"

    # Frontend set_farmer_auth applies saved language into st.session_state
    set_farmer_auth(b_login["access_token"], b_login)
    assert st.session_state["language"] == "kn"


def test_10_and_12_frontend_profile_helpers_401_clearing_and_update():
    set_farmer_auth("valid-jwt", {"display_name": "Kavitha", "preferred_language": "en"})

    # Successful fetch syncs language & name
    with patch(
        "frontend.views.profile.client.get_farmer_profile",
        return_value={
            "success": True,
            "status_code": 200,
            "data": {
                "full_name": "Kavitha Devi",
                "mobile_number": "+919845033333",
                "preferred_language": "kn",
                "account_status": "active",
                "is_active": True,
            },
        },
    ):
        ok, data, _ = fetch_farmer_profile()
    assert ok is True
    assert data["full_name"] == "Kavitha Devi"
    assert st.session_state["language"] == "kn"

    # Successful update syncs session
    with patch(
        "frontend.views.profile.client.update_farmer_profile",
        return_value={
            "success": True,
            "status_code": 200,
            "data": {
                "full_name": "Kavitha S",
                "mobile_number": "+919845033333",
                "preferred_language": "en",
                "account_status": "active",
                "is_active": True,
            },
        },
    ):
        ok_u, _ = submit_farmer_profile_update("Kavitha S", "en")
    assert ok_u is True
    assert st.session_state["language"] == "en"
    assert st.session_state["session_farmer_name"] == "Kavitha S"

    # 10. HTTP 401 clears authenticated session safely
    with patch(
        "frontend.views.profile.client.get_farmer_profile",
        return_value={"success": False, "status_code": 401, "data": None, "error": "Expired"},
    ):
        ok_401, _, _ = fetch_farmer_profile()
    assert ok_401 is False
    assert is_farmer_authenticated() is False
    assert st.session_state["farmer_token"] is None


def test_13_expert_auth_remains_separate_from_farmer_profile(isolated_profile_env):
    c_staff, b_staff = _request("POST", "/api/auth/token", {"username": "dr_sharma", "password": "ExpertPassword2026!"})
    assert c_staff == 200
    expert_token = b_staff["access_token"]

    # Expert token rejected by farmer-only profile endpoints (403 Forbidden)
    c_me_exp, _ = _request("GET", "/api/auth/farmer/me", token=expert_token)
    assert c_me_exp == 403
    c_upd_exp, _ = _request("PATCH", "/api/auth/farmer/profile", {"full_name": "Dr Sharma"}, token=expert_token)
    assert c_upd_exp == 403
