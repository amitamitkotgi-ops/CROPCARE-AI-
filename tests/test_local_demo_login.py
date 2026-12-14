"""
Focused tests for Local Demo Mode login, production lockout, and session lifecycle.
Uses an isolated in-memory SQLite DB only; never touches cropcare_ai.db.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.api.auth_endpoints import (
    FarmerDemoLoginRequest,
    demo_login_farmer_endpoint,
    get_demo_status_endpoint,
    get_farmer_me_endpoint,
    logout_farmer_endpoint,
)
from app.core.auth import AuthUser, ROLE_FARMER, decode_access_token
from app.database.session import Base
from frontend.utils.state import clear_farmer_auth, init_session_state, is_farmer_authenticated
from frontend.views.profile import perform_farmer_logout, submit_demo_login


def _make_session():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    return Session(), engine


def test_demo_login_disabled_by_default_and_blocked_in_production(monkeypatch):
    monkeypatch.setenv("CROPCARE_ENV", "development")
    monkeypatch.setenv("CROPCARE_LOCAL_DEMO_MODE", "false")
    assert get_demo_status_endpoint().local_demo_enabled is False
    with pytest.raises(HTTPException) as exc:
        demo_login_farmer_endpoint(FarmerDemoLoginRequest(user_id="demo", password="demo"))
    assert exc.value.status_code == 403

    # Even if CROPCARE_LOCAL_DEMO_MODE=true, production MUST block demo mode
    monkeypatch.setenv("CROPCARE_ENV", "production")
    monkeypatch.setenv("CROPCARE_LOCAL_DEMO_MODE", "true")
    assert get_demo_status_endpoint().local_demo_enabled is False
    with pytest.raises(HTTPException) as exc_prod:
        demo_login_farmer_endpoint(FarmerDemoLoginRequest(user_id="demo", password="demo"))
    assert exc_prod.value.status_code == 403


def test_demo_login_success_invalid_password_profile_and_logout(monkeypatch):
    monkeypatch.setenv("CROPCARE_ENV", "development")
    monkeypatch.setenv("CROPCARE_LOCAL_DEMO_MODE", "true")
    monkeypatch.setenv("CROPCARE_AUTH_SECRET_KEY", "a" * 64)

    assert get_demo_status_endpoint().local_demo_enabled is True

    # Invalid password rejected
    with pytest.raises(HTTPException) as exc_bad:
        demo_login_farmer_endpoint(FarmerDemoLoginRequest(user_id="demo", password="wrong"))
    assert exc_bad.value.status_code == 401

    # Valid demo/demo succeeds
    tok_resp = demo_login_farmer_endpoint(FarmerDemoLoginRequest(user_id="demo", password="demo"))
    assert tok_resp.display_name == "Demo Farmer"
    assert tok_resp.role == ROLE_FARMER
    decoded = decode_access_token(tok_resp.access_token)
    assert decoded.auth_source == "demo"
    assert decoded.role == ROLE_FARMER

    # Protected /me and /logout work cleanly without DB writes
    db, engine = _make_session()
    try:
        profile = get_farmer_me_endpoint(current_user=decoded, db=db)
        assert profile.full_name == "Demo Farmer"
        assert profile.is_active is True

        logout_res = logout_farmer_endpoint(current_user=decoded, db=db)
        assert logout_res.logged_out is True
    finally:
        db.close()
        engine.dispose()


def test_frontend_demo_login_and_logout_state(monkeypatch):
    import streamlit as st

    st.session_state.clear()
    init_session_state()
    assert is_farmer_authenticated() is False

    monkeypatch.setattr(
        "frontend.views.profile.client.demo_login_farmer",
        MagicMock(
            return_value={
                "success": True,
                "status_code": 200,
                "data": {
                    "access_token": "demo-jwt-token",
                    "display_name": "Demo Farmer",
                    "preferred_language": "en",
                    "role": "farmer",
                },
            }
        ),
    )
    ok, err = submit_demo_login("demo", "demo")
    assert ok is True
    assert err == ""
    assert is_farmer_authenticated() is True
    assert st.session_state["farmer_user"]["display_name"] == "Demo Farmer"

    monkeypatch.setattr(
        "frontend.views.profile.client.logout_farmer",
        MagicMock(return_value={"success": True, "status_code": 200, "data": {"logged_out": True}}),
    )
    ok_out, _ = perform_farmer_logout()
    assert ok_out is True
    assert is_farmer_authenticated() is False
    clear_farmer_auth()
