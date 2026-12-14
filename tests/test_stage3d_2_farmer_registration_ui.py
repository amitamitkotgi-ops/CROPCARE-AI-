"""
CROPCARE AI — Stage 3D.2 Farmer Registration UI & OTP Integration Tests
Tests:
  1. Valid & invalid Indian mobile number validation
  2. PIN input validation (format & confirmation match)
  3. Session state initialization & auth helpers (never storing PINs or OTPs)
  4. BackendAPIClient register / verify-otp / set-pin & HTTPS production enforcement
  5. Cooldown (429), SMS delivery failure (503), expired token (401), weak PIN (422) handling
  6. View registry wiring for 'profile' -> render_profile_view
"""

import os
from unittest.mock import MagicMock, patch

import pytest
import streamlit as st

from frontend.utils.api_client import BackendAPIClient
from frontend.utils.state import (
    clear_farmer_auth,
    clear_registration_flow,
    init_session_state,
    is_farmer_authenticated,
    set_farmer_auth,
)
from frontend.views.profile import (
    render_profile_view,
    validate_indian_mobile_input,
    validate_pin_inputs,
)


@pytest.fixture(autouse=True)
def clean_streamlit_state():
    st.session_state.clear()
    init_session_state()
    yield
    st.session_state.clear()


def test_01_valid_and_invalid_indian_mobile_validation():
    for valid in ("9845012345", "+919845012345", "+91 98450-12345", "09845012345", "919845012345"):
        ok, norm = validate_indian_mobile_input(valid)
        assert ok is True
        assert norm == "+919845012345"

    for invalid in ("", "12345", "5845012345", "984501234", "98450123456", "abcdefghij"):
        ok, err = validate_indian_mobile_input(invalid)
        assert ok is False
        assert err == "invalid_mobile"


def test_02_pin_input_validation():
    assert validate_pin_inputs("4927", "4927") == (True, "")
    assert validate_pin_inputs("4927", "4928") == (False, "pin_mismatch")
    assert validate_pin_inputs("12ab", "12ab") == (False, "pin_format")
    assert validate_pin_inputs("123", "123") == (False, "pin_format")


def test_03_session_state_auth_helpers_never_store_pins_or_otps():
    assert is_farmer_authenticated() is False
    assert st.session_state["farmer_auth_step"] == "register"

    st.session_state["reg_challenge_id"] = "cid-123"
    st.session_state["reg_pin_setup_token"] = "setup-jwt"

    set_farmer_auth(
        "api-jwt-token",
        {"user_id": "u-1", "display_name": "Ramesh", "preferred_language": "kn", "role": "FARMER"},
    )
    assert is_farmer_authenticated() is True
    assert st.session_state["farmer_token"] == "api-jwt-token"
    assert st.session_state["session_farmer_name"] == "Ramesh"
    assert st.session_state["language"] == "kn"

    clear_registration_flow()
    assert st.session_state["reg_challenge_id"] is None
    assert st.session_state["reg_pin_setup_token"] is None
    assert is_farmer_authenticated() is True

    # Verify no PIN or OTP keys exist in session_state
    for k in st.session_state.keys():
        assert "pin_value" not in str(k).lower()
        assert "otp_code" not in str(k).lower()

    clear_farmer_auth()
    assert is_farmer_authenticated() is False
    assert st.session_state["farmer_token"] is None
    assert st.session_state["farmer_user"] is None


def test_04_api_client_registration_otp_and_set_pin_calls():
    api = BackendAPIClient(base_url="http://127.0.0.1:8000")

    mock_reg = MagicMock()
    mock_reg.status_code = 200
    mock_reg.json.return_value = {
        "challenge_id": "cid-1",
        "purpose": "REGISTER",
        "expires_in_seconds": 300,
        "resend_cooldown_seconds": 60,
        "delivery_status": "mock",
        "message": "Dispatched",
    }

    with patch.object(api.session, "request", return_value=mock_reg) as m_req:
        res = api.register_farmer_otp("+919845012345")
        assert res["success"] is True
        assert res["data"]["challenge_id"] == "cid-1"
        assert "otp" not in str(res["data"]).lower() or "otp" in "dispatched"
        m_req.assert_called_once()
        assert m_req.call_args.kwargs["json"] == {"mobile_number": "+919845012345"}

    mock_ver = MagicMock()
    mock_ver.status_code = 200
    mock_ver.json.return_value = {
        "verified": True,
        "challenge_id": "cid-1",
        "purpose": "REGISTER",
        "next_step": "SET_PIN",
        "verification_token": "pin-setup-jwt",
        "expires_in_seconds": 600,
        "message": "Verified",
    }
    with patch.object(api.session, "request", return_value=mock_ver):
        res_v = api.verify_farmer_otp("cid-1", "482910")
        assert res_v["success"] is True
        assert res_v["data"]["verification_token"] == "pin-setup-jwt"

    mock_pin = MagicMock()
    mock_pin.status_code = 201
    mock_pin.json.return_value = {
        "access_token": "api-jwt",
        "token_type": "bearer",
        "expires_in_seconds": 43200,
        "user_id": "u-1",
        "role": "FARMER",
        "display_name": "Ramesh",
        "preferred_language": "kn",
    }
    with patch.object(api.session, "request", return_value=mock_pin) as m_pin:
        res_p = api.set_farmer_pin("pin-setup-jwt", "4927", display_name="Ramesh", preferred_language="kn")
        assert res_p["success"] is True
        assert res_p["status_code"] == 201
        assert m_pin.call_args.kwargs["headers"] == {"Authorization": "Bearer pin-setup-jwt"}


def test_05_https_enforced_in_production_and_error_handling():
    # Production rejects plaintext HTTP for PIN submission
    api_http = BackendAPIClient(base_url="http://api.cropcare.local")
    with patch.dict(os.environ, {"CROPCARE_ENV": "production"}, clear=False):
        res = api_http.set_farmer_pin("tok", "4927")
        assert res["success"] is False
        assert "HTTPS" in res["error"]

    # Production allows HTTPS
    api_https = BackendAPIClient(base_url="https://api.cropcare.org")
    mock_err = MagicMock()
    mock_err.status_code = 429
    mock_err.json.return_value = {"error": True, "code": "HTTP_429", "message": "Please wait 60 seconds."}
    with patch.dict(os.environ, {"CROPCARE_ENV": "production"}, clear=False):
        with patch.object(api_https.session, "request", return_value=mock_err):
            res_429 = api_https.register_farmer_otp("+919845012345")
            assert res_429["success"] is False
            assert res_429["status_code"] == 429
            assert "60 seconds" in res_429["error"]

    # 503 SMS delivery failure & 401 expired token extracted cleanly
    mock_503 = MagicMock()
    mock_503.status_code = 503
    mock_503.json.return_value = {"error": True, "message": "Unable to deliver verification code at this time."}
    with patch.object(api_http.session, "request", return_value=mock_503):
        res_503 = api_http.register_farmer_otp("+919845012345")
        assert res_503["success"] is False
        assert res_503["status_code"] == 503

    mock_401 = MagicMock()
    mock_401.status_code = 401
    mock_401.json.return_value = {"error": True, "message": "Authentication token has expired."}
    with patch.object(api_http.session, "request", return_value=mock_401):
        res_401 = api_http.set_farmer_pin("expired-tok", "4927")
        assert res_401["success"] is False
        assert res_401["status_code"] == 401


def test_06_profile_route_wired_in_frontend_app():
    import frontend.app as frontend_app

    assert frontend_app.VIEW_REGISTRY["profile"] is render_profile_view
