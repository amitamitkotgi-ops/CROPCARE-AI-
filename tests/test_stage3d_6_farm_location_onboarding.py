"""
CROPCARE AI — Stage 3D.6 Optional Farm Location Onboarding & Consent Tests
Uses isolated disposable SQLite databases and Streamlit state.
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
from app.database.auth_models import OTPChallenge
from app.database.session import Base, get_db
from app.main import app
from app.services.farmer_auth_service import set_farmer_pin
from app.services.otp_service import PURPOSE_REGISTER, hash_otp, verify_registration_otp
from frontend.utils.state import init_session_state, set_farmer_auth
from frontend.views.plants import (
    revoke_or_update_farm_consent,
    skip_farm_onboarding,
    submit_farm_onboarding,
)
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
def isolated_farm_env(tmp_path: Path):
    db_path = tmp_path / "stage3d6_farms.db"
    rl_path = tmp_path / "stage3d6_rl.db"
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


def _register_farmer(SessionLocal, mobile: str, name: str = "Farmer") -> str:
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
        res = set_farmer_pin(db, ver["verification_token"], "4927", display_name=name, preferred_language="kn")
        return res["access_token"]


def test_01_skip_onboarding_and_04_12_no_gps_without_permission_or_consent():
    init_session_state()
    # 1. Skip onboarding sets session flag cleanly
    assert st.session_state["farm_onboarding_skipped"] is False
    skip_farm_onboarding()
    assert st.session_state["farm_onboarding_skipped"] is True

    set_farmer_auth("farmer-jwt", {"display_name": "Ramesh", "preferred_language": "en"})

    # 4. GPS permission denied -> coordinates never sent even if values passed
    with patch("frontend.views.plants.client.create_farm", return_value={"success": True, "status_code": 201, "data": {}}) as m_cf:
        ok, _ = submit_farm_onboarding(
            farm_name="North Farm",
            district="Kolar",
            location_consent=True,
            lat_approx=13.1234,
            lon_approx=77.5678,
            gps_permission_granted=False,
        )
    assert ok is True
    sent = m_cf.call_args[0][1]
    assert "lat_approx" not in sent
    assert "lon_approx" not in sent

    # 12. Location consent declined -> coordinates never sent
    with patch("frontend.views.plants.client.create_farm", return_value={"success": True, "status_code": 201, "data": {}}) as m_cf2:
        ok2, _ = submit_farm_onboarding(
            farm_name="South Farm",
            district="Kolar",
            location_consent=False,
            lat_approx=13.1234,
            lon_approx=77.5678,
            gps_permission_granted=True,
        )
    assert ok2 is True
    sent2 = m_cf2.call_args[0][1]
    assert sent2["location_consent"] is False
    assert "lat_approx" not in sent2


def test_02_03_05_06_07_08_09_backend_farms_crud_privacy_and_ownership(isolated_farm_env):
    SessionLocal = isolated_farm_env
    tok1 = _register_farmer(SessionLocal, "+919845011111", "Farmer One")
    tok2 = _register_farmer(SessionLocal, "+919845022222", "Farmer Two")

    # 7. Unauthorized farm creation rejected (401) & expert token rejected (403)
    c_unauth, _ = _request("POST", "/api/farms", {"farm_name": "Unauth Farm"})
    assert c_unauth == 401
    c_staff, b_staff = _request("POST", "/api/auth/token", {"username": "dr_sharma", "password": "ExpertPassword2026!"})
    assert c_staff == 200
    c_exp_farm, _ = _request("POST", "/api/farms", {"farm_name": "Staff Farm"}, token=b_staff["access_token"])
    assert c_exp_farm == 403

    # 5. Backend rejects coordinates when location_consent=False
    c_noconsent, _ = _request(
        "POST",
        "/api/farms",
        {"farm_name": "Bad Farm", "location_consent": False, "lat_approx": 13.12, "lon_approx": 77.58},
        token=tok1,
    )
    assert c_noconsent == 422

    # 6. Invalid district/taluk combination (taluk without district) rejected
    c_bad_loc, _ = _request("POST", "/api/farms", {"farm_name": "Bad Loc", "taluk": "Malur"}, token=tok1)
    assert c_bad_loc == 422

    # 2. Create farm with manual location only
    c_man, b_man = _request(
        "POST",
        "/api/farms",
        {"farm_name": "Kaveri Manual", "district": "Kolar", "taluk": "Malur", "village": "Tekal", "location_consent": False},
        token=tok1,
    )
    assert c_man == 201
    assert b_man["has_approx_location"] is False
    assert b_man["lat_approx"] is None

    # 3. Create farm with optional GPS + consent (rounded to 2 decimals ~1.1 km)
    c_gps, b_gps = _request(
        "POST",
        "/api/farms",
        {
            "farm_name": "Kaveri GPS",
            "district": "Chikkaballapur",
            "location_consent": True,
            "lat_approx": 13.43567,
            "lon_approx": 77.72891,
        },
        token=tok1,
    )
    assert c_gps == 201
    assert b_gps["has_approx_location"] is True
    assert b_gps["lat_approx"] == 13.44
    assert b_gps["lon_approx"] == 77.73
    gps_farm_id = b_gps["farm_id"]

    # 8. Cross-user isolation: Farmer 2 sees 0 farms & gets 403 when touching Farmer 1's farm
    c_list2, b_list2 = _request("GET", "/api/farms", token=tok2)
    assert c_list2 == 200
    assert b_list2["total"] == 0

    c_cross, _ = _request("PATCH", f"/api/farms/{gps_farm_id}/consent", {"location_consent": False}, token=tok2)
    assert c_cross == 403

    # 9. Consent revocation clears stored coordinates
    c_rev, b_rev = _request("PATCH", f"/api/farms/{gps_farm_id}/consent", {"location_consent": False}, token=tok1)
    assert c_rev == 200
    assert b_rev["location_consent"] is False
    assert b_rev["has_approx_location"] is False
    assert b_rev["lat_approx"] is None
    assert b_rev["lon_approx"] is None


def test_10_and_11_bilingual_validation_and_existing_plants_preserved(isolated_farm_env):
    set_farmer_auth("farmer-jwt", {"display_name": "Lakshmi", "preferred_language": "kn"})

    # 11. Bilingual validation (Kannada & English) for taluk without district
    ok_kn, err_kn = submit_farm_onboarding("ತೋಟ", district="", taluk="ಮಾಲೂರು", is_kn=True)
    assert ok_kn is False
    assert "ಜಿಲ್ಲೆ" in err_kn

    ok_en, err_en = submit_farm_onboarding("Farm", district="", taluk="Malur", is_kn=False)
    assert ok_en is False
    assert "district" in err_en.lower()

    # Consent revocation frontend helper
    with patch("frontend.views.plants.client.update_farm_consent", return_value={"success": True, "status_code": 200, "data": {}}):
        ok_rev, _ = revoke_or_update_farm_consent("farm-1", False, is_kn=True)
    assert ok_rev is True

    # 10. Existing /api/plants endpoint remains functional
    c_plants, _ = _request("GET", "/api/plants")
    assert c_plants == 200
