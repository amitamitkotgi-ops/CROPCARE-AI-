"""
CROPCARE AI — Stage 3D.3 Farmer Login, Logout & Protected Screen Integration Tests
Uses isolated mocks/disposable DBs; never touches live cropcare_ai.db.
"""

import logging
import os
from unittest.mock import MagicMock, patch

import pytest
import streamlit as st

import frontend.app as frontend_app
from frontend.utils.api_client import BackendAPIClient
from frontend.utils.state import (
    handle_farmer_api_auth_error,
    init_session_state,
    is_farmer_authenticated,
    set_farmer_auth,
)
from frontend.views.profile import perform_farmer_logout, submit_farmer_login


@pytest.fixture(autouse=True)
def clean_state():
    st.session_state.clear()
    init_session_state()
    yield
    st.session_state.clear()


def test_01_successful_login_sets_session_and_clears_reg_state(caplog):
    st.session_state["reg_challenge_id"] = "stale-cid"
    st.session_state["reg_pin_setup_token"] = "stale-setup"
    mock_resp = {
        "success": True,
        "status_code": 200,
        "data": {
            "access_token": "jwt-farmer-api-token",
            "token_type": "bearer",
            "expires_in_seconds": 43200,
            "user_id": "farmer-uuid-1",
            "role": "FARMER",
            "display_name": "Ramesh Gowda",
            "preferred_language": "kn",
        },
        "error": None,
    }
    with caplog.at_level(logging.DEBUG):
        with patch("frontend.views.profile.client.login_farmer", return_value=mock_resp):
            ok, err = submit_farmer_login("9845012345", "4927", is_kn=False)

    assert ok is True
    assert err == ""
    assert is_farmer_authenticated() is True
    assert st.session_state["farmer_token"] == "jwt-farmer-api-token"
    assert st.session_state["farmer_user"]["display_name"] == "Ramesh Gowda"
    assert st.session_state["language"] == "kn"
    assert st.session_state["reg_challenge_id"] is None
    assert st.session_state["reg_pin_setup_token"] is None
    assert "4927" not in caplog.text
    assert "jwt-farmer-api-token" not in caplog.text


def test_02_and_03_invalid_pin_and_unknown_mobile_generic_errors():
    mock_401 = {
        "success": False,
        "status_code": 401,
        "data": None,
        "error": "Invalid mobile number or PIN.",
    }
    with patch("frontend.views.profile.client.login_farmer", return_value=mock_401):
        ok_wrong_pin, err_wrong_pin = submit_farmer_login("9845012345", "8371", is_kn=False)
        ok_unknown, err_unknown = submit_farmer_login("9845099999", "4927", is_kn=False)

    assert ok_wrong_pin is False
    assert ok_unknown is False
    assert err_wrong_pin == err_unknown == "Invalid mobile number or PIN."
    assert is_farmer_authenticated() is False


def test_04_and_05_account_lockout_and_rate_limiting():
    mock_lockout = {
        "success": False,
        "status_code": 429,
        "data": None,
        "error": "Account temporarily locked due to too many failed attempts. Please try again later.",
    }
    with patch("frontend.views.profile.client.login_farmer", return_value=mock_lockout):
        ok, err = submit_farmer_login("9845012345", "4927")
    assert ok is False
    assert "locked" in err.lower()

    mock_ratelimit = {
        "success": False,
        "status_code": 429,
        "data": None,
        "error": "Too many login attempts from this network. Please wait before trying again.",
    }
    with patch("frontend.views.profile.client.login_farmer", return_value=mock_ratelimit):
        ok2, err2 = submit_farmer_login("9845012345", "4927")
    assert ok2 is False
    assert "network" in err2.lower()


def test_06_07_and_10_expired_revoked_and_401_clears_session():
    set_farmer_auth("expired-or-revoked-jwt", {"user_id": "u1", "display_name": "Lakshmi", "preferred_language": "en"})
    assert is_farmer_authenticated() is True

    # 401 from expired or revoked token clears session safely
    handled = handle_farmer_api_auth_error({"success": False, "status_code": 401, "error": "Authentication token has expired."}, is_kn=False)
    assert handled is True
    assert is_farmer_authenticated() is False
    assert st.session_state["farmer_token"] is None
    assert st.session_state["farmer_user"] is None
    assert st.session_state["farmer_auth_mode"] == "login"
    assert "expired" in (st.session_state.get("auth_notice") or "").lower()


def test_08_and_09_successful_logout_and_logout_api_failure():
    set_farmer_auth("active-jwt", {"user_id": "u1", "display_name": "Suresh", "preferred_language": "en"})
    with patch("frontend.views.profile.client.logout_farmer", return_value={"success": True, "status_code": 200, "data": {"logged_out": True}}) as m_out:
        ok, err = perform_farmer_logout(is_kn=False)
    m_out.assert_called_once_with("active-jwt")
    assert ok is True
    assert err == ""
    assert is_farmer_authenticated() is False
    assert st.session_state["farmer_token"] is None
    assert st.session_state["farmer_auth_mode"] == "login"

    # Logout API failure still clears local session safely
    set_farmer_auth("active-jwt-2", {"user_id": "u1", "display_name": "Suresh", "preferred_language": "en"})
    with patch("frontend.views.profile.client.logout_farmer", return_value={"success": False, "status_code": None, "error": "Backend offline"}):
        ok_fail, err_fail = perform_farmer_logout(is_kn=False)
    assert ok_fail is False
    assert "Backend offline" in err_fail
    assert is_farmer_authenticated() is False
    assert st.session_state["farmer_token"] is None


def test_11_protected_routes_gated_when_logged_out_and_allowed_when_logged_in():
    # Unauthenticated user blocked from protected farmer routes
    for route in ("dashboard", "detection", "diagnosis", "plants", "progression", "environmental", "assistant"):
        view = frontend_app.resolve_view_for_route(route)
        assert view is not frontend_app.VIEW_REGISTRY[route]

    # Public & Expert routes remain accessible
    assert frontend_app.resolve_view_for_route("home") is frontend_app.VIEW_REGISTRY["home"]
    assert frontend_app.resolve_view_for_route("profile") is frontend_app.VIEW_REGISTRY["profile"]
    assert frontend_app.resolve_view_for_route("geospatial") is frontend_app.VIEW_REGISTRY["geospatial"]

    # Authenticated farmer can access all protected screens
    set_farmer_auth("valid-jwt", {"user_id": "u1", "display_name": "Kavitha", "preferred_language": "en"})
    for route in ("dashboard", "detection", "diagnosis", "plants", "progression", "environmental", "assistant"):
        assert frontend_app.resolve_view_for_route(route) is frontend_app.VIEW_REGISTRY[route]


def test_12_api_client_login_logout_headers_and_production_https():
    api_http = BackendAPIClient(base_url="http://api.cropcare.local")
    with patch.dict(os.environ, {"CROPCARE_ENV": "production"}, clear=False):
        res_http = api_http.login_farmer("+919845012345", "4927")
        assert res_http["success"] is False
        assert "HTTPS" in res_http["error"]

    mock_out = MagicMock()
    mock_out.status_code = 200
    mock_out.json.return_value = {"logged_out": True, "message": "ok"}
    with patch.object(api_http.session, "request", return_value=mock_out) as m_req:
        res_out = api_http.logout_farmer("my-jwt-token")
        assert res_out["success"] is True
        assert m_req.call_args.kwargs["headers"] == {"Authorization": "Bearer my-jwt-token"}
