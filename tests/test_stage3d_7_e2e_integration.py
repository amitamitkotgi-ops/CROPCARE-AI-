"""
CROPCARE AI — Stage 3D.7 Frontend Consent Alignment, SEC-07 Cleanup & E2E Integration Tests
Uses isolated disposable SQLite databases and Streamlit session state.
Never touches live cropcare_ai.db.
"""

import asyncio
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional
from unittest.mock import MagicMock, patch

import pytest
import streamlit as st
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from app.core.config import settings
from app.database.auth_models import OTPChallenge
from app.database.session import Base, get_db
from app.main import app
from app.services.otp_service import PURPOSE_REGISTER, hash_otp, verify_registration_otp
from frontend.utils.api_client import BackendAPIClient
from frontend.utils.state import init_session_state, set_farmer_auth
from frontend.views.plants import revoke_or_update_farm_consent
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
def isolated_e2e_env(tmp_path: Path):
    db_path = tmp_path / "stage3d7_e2e.db"
    rl_path = tmp_path / "stage3d7_rl.db"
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


def test_01_api_client_update_farm_consent_sends_only_explicit_fields():
    api = BackendAPIClient(base_url="http://127.0.0.1:8000")

    # Empty consent update rejected locally before network call
    with patch.object(api.session, "request") as m_none:
        res_empty = api.update_farm_consent("tok", "farm-1")
    m_none.assert_not_called()
    assert res_empty["success"] is False
    assert res_empty["status_code"] == 422

    # Only weather consent supplied -> payload omits location_consent & consent_aggregated_surveillance
    mock_ok = MagicMock()
    mock_ok.status_code = 200
    mock_ok.json.return_value = {"farm_id": "farm-1"}
    with patch.object(api.session, "request", return_value=mock_ok) as m_wx:
        res_wx = api.update_farm_consent("tok", "farm-1", consent_weather_autofill=True)
    assert res_wx["success"] is True
    sent_json = m_wx.call_args.kwargs["json"]
    assert sent_json == {"clear_coordinates_on_revoke": True, "consent_weather_autofill": True}

    # Only surveillance consent supplied
    with patch.object(api.session, "request", return_value=mock_ok) as m_surv:
        api.update_farm_consent("tok", "farm-1", consent_aggregated_surveillance=True)
    assert m_surv.call_args.kwargs["json"] == {
        "clear_coordinates_on_revoke": True,
        "consent_aggregated_surveillance": True,
    }


def test_02_frontend_independent_consent_helpers():
    st.session_state.clear()
    init_session_state()
    set_farmer_auth("farmer-jwt", {"display_name": "Ramesh", "preferred_language": "kn"})

    with patch("frontend.views.plants.client.update_farm_consent", return_value={"success": True, "status_code": 200, "data": {}}) as m_u:
        ok1, _ = revoke_or_update_farm_consent("f-1", consent_weather_autofill=True, is_kn=True)
        assert ok1 is True
        assert m_u.call_args.kwargs["location_consent"] is None
        assert m_u.call_args.kwargs["consent_weather_autofill"] is True
        assert m_u.call_args.kwargs["consent_aggregated_surveillance"] is None

        ok2, _ = revoke_or_update_farm_consent("f-1", consent_aggregated_surveillance=True, is_kn=True)
        assert ok2 is True
        assert m_u.call_args.kwargs["location_consent"] is None
        assert m_u.call_args.kwargs["consent_weather_autofill"] is None
        assert m_u.call_args.kwargs["consent_aggregated_surveillance"] is True


def test_03_sec07_no_hardcoded_officer_credentials_in_geospatial_ui():
    geo_src = Path("D:/CROPCARE_AI/frontend/views/geospatial.py").read_text(encoding="utf-8")
    assert "agri_officer" not in geo_src
    assert "ExpertSec#2026" not in geo_src


def test_04_e2e_farmer_lifecycle_independent_consents_and_expert_separation(isolated_e2e_env):
    SessionLocal = isolated_e2e_env
    mobile = "+919845088888"

    # 1. Seed & verify OTP, complete PIN setup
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

    c_pin, b_pin = _request(
        "POST",
        "/api/auth/farmer/set-pin",
        {"pin": "4927", "display_name": "Basavaraj", "preferred_language": "en"},
        token=ver["verification_token"],
    )
    assert c_pin == 201
    tok = b_pin["access_token"]

    # 2. Update language to Kannada
    c_prof, b_prof = _request("PATCH", "/api/auth/farmer/profile", {"preferred_language": "kn"}, token=tok)
    assert c_prof == 200
    assert b_prof["preferred_language"] == "kn"

    # 3. Create farm with GPS + weather consent, surveillance=False
    c_farm, b_farm = _request(
        "POST",
        "/api/farms",
        {
            "farm_name": "Tungabhadra Farm",
            "district": "Ballari",
            "location_consent": True,
            "consent_weather_autofill": True,
            "consent_aggregated_surveillance": False,
            "lat_approx": 15.139,
            "lon_approx": 76.921,
        },
        token=tok,
    )
    assert c_farm == 201
    fid = b_farm["farm_id"]
    assert b_farm["location_consent"] is True
    assert b_farm["consent_weather_autofill"] is True
    assert b_farm["consent_aggregated_surveillance"] is False

    # 4. Enable surveillance independently -> location & weather stay True
    c_s, b_s = _request("PATCH", f"/api/farms/{fid}/consent", {"consent_aggregated_surveillance": True}, token=tok)
    assert c_s == 200
    assert b_s["location_consent"] is True
    assert b_s["consent_weather_autofill"] is True
    assert b_s["consent_aggregated_surveillance"] is True

    # 5. Revoke location consent independently -> clears coords, weather & surveillance stay True
    c_r, b_r = _request("PATCH", f"/api/farms/{fid}/consent", {"location_consent": False}, token=tok)
    assert c_r == 200
    assert b_r["location_consent"] is False
    assert b_r["has_approx_location"] is False
    assert b_r["lat_approx"] is None
    assert b_r["lon_approx"] is None
    assert b_r["consent_weather_autofill"] is True
    assert b_r["consent_aggregated_surveillance"] is True

    # 6. Logout revokes token; re-login preserves preferred_language="kn"
    c_out, _ = _request("POST", "/api/auth/farmer/logout", token=tok)
    assert c_out == 200
    c_me_rev, _ = _request("GET", "/api/auth/farmer/me", token=tok)
    assert c_me_rev == 401

    c_in, b_in = _request("POST", "/api/auth/farmer/login", {"mobile_number": mobile, "pin": "4927"})
    assert c_in == 200
    assert b_in["preferred_language"] == "kn"

    # 7. Separated Expert auth works for staff and is rejected on farmer routes
    c_exp, b_exp = _request("POST", "/api/auth/token", {"username": "dr_sharma", "password": "ExpertPassword2026!"})
    assert c_exp == 200
    c_exp_farm, _ = _request("GET", "/api/farms", token=b_exp["access_token"])
    assert c_exp_farm == 403
