"""
CROPCARE AI — Stage 3D.4 Farmer Forgot PIN & Reset PIN UI Integration Tests
Uses isolated mocks and disposable SQLite databases; never touches live cropcare_ai.db.
"""

import logging
import os
from unittest.mock import MagicMock, patch

import pytest
import streamlit as st

from frontend.utils.api_client import BackendAPIClient
from frontend.utils.state import (
    clear_pin_reset_flow,
    init_session_state,
    is_farmer_authenticated,
    set_farmer_auth,
)
from frontend.views.profile import (
    submit_pin_reset_confirm,
    submit_pin_reset_otp_verify,
    submit_pin_reset_request,
)


@pytest.fixture(autouse=True)
def clean_state():
    st.session_state.clear()
    init_session_state()
    yield
    st.session_state.clear()


def test_01_to_03_forgot_pin_nav_and_mobile_validation():
    st.session_state["farmer_auth_mode"] = "reset_pin"
    clear_pin_reset_flow()
    assert st.session_state["reset_auth_step"] == "request_otp"

    # 3. Invalid mobile number rejected before API call
    with patch("frontend.views.profile.client.request_pin_reset_otp") as m_req:
        ok_bad, err_bad = submit_pin_reset_request("12345")
    m_req.assert_not_called()
    assert ok_bad is False
    assert "valid 10-digit" in err_bad.lower()

    # 2 & 4. Valid mobile number calls reset-pin/request-otp
    mock_ok = {
        "success": True,
        "status_code": 200,
        "data": {
            "challenge_id": "reset-cid-1",
            "purpose": "RESET_PIN",
            "expires_in_seconds": 300,
            "resend_cooldown_seconds": 60,
            "delivery_status": "mock",
            "message": "Dispatched",
        },
        "error": None,
    }
    with patch("frontend.views.profile.client.request_pin_reset_otp", return_value=mock_ok) as m_ok:
        ok, err = submit_pin_reset_request("9845012345")
    m_ok.assert_called_once_with("+919845012345")
    assert ok is True
    assert err == ""
    assert st.session_state["reset_challenge_id"] == "reset-cid-1"
    assert st.session_state["reset_purpose"] == "RESET_PIN"
    assert st.session_state["reset_auth_step"] == "verify_otp"


def test_05_06_and_07_otp_verification_and_purpose_isolation(caplog):
    # 7. REGISTER purpose rejected by reset-pin request & verify
    mock_wrong_purpose = {
        "success": True,
        "status_code": 200,
        "data": {"challenge_id": "reg-cid", "purpose": "REGISTER"},
        "error": None,
    }
    with patch("frontend.views.profile.client.request_pin_reset_otp", return_value=mock_wrong_purpose):
        ok_p, _ = submit_pin_reset_request("9845012345")
    assert ok_p is False

    st.session_state["reset_challenge_id"] = "reset-cid-1"
    st.session_state["reset_purpose"] = "RESET_PIN"
    st.session_state["reset_auth_step"] = "verify_otp"

    # 6. Invalid / expired OTP rejected
    with patch(
        "frontend.views.profile.client.verify_pin_reset_otp",
        return_value={"success": False, "status_code": 400, "data": None, "error": "Invalid or expired verification code."},
    ):
        ok_bad, err_bad = submit_pin_reset_otp_verify("000000")
    assert ok_bad is False
    assert "invalid or expired" in err_bad.lower()
    assert st.session_state["reset_pin_token"] is None

    # 5. Valid RESET_PIN OTP verification advances to confirm_pin
    with caplog.at_level(logging.DEBUG):
        with patch(
            "frontend.views.profile.client.verify_pin_reset_otp",
            return_value={
                "success": True,
                "status_code": 200,
                "data": {
                    "verified": True,
                    "challenge_id": "reset-cid-1",
                    "purpose": "RESET_PIN",
                    "next_step": "RESET_PIN",
                    "verification_token": "pin-reset-jwt-secret",
                    "expires_in_seconds": 600,
                },
                "error": None,
            },
        ):
            ok_v, err_v = submit_pin_reset_otp_verify("482910")
    assert ok_v is True
    assert err_v == ""
    assert st.session_state["reset_pin_token"] == "pin-reset-jwt-secret"
    assert st.session_state["reset_auth_step"] == "confirm_pin"
    assert "482910" not in caplog.text
    assert "pin-reset-jwt-secret" not in caplog.text


def test_08_09_and_11_pin_policy_reset_confirm_and_local_session_clearing(caplog):
    set_farmer_auth("prior-session-jwt", {"user_id": "u1", "display_name": "Ramesh", "preferred_language": "en"})
    st.session_state["reset_pin_token"] = "pin-reset-jwt"
    st.session_state["reset_auth_step"] = "confirm_pin"

    # 8. Client-side mismatch & format check, plus backend 422 weak PIN check
    ok_mis, err_mis = submit_pin_reset_confirm("4927", "4928")
    assert ok_mis is False
    assert "match" in err_mis.lower()

    with patch(
        "frontend.views.profile.client.confirm_pin_reset",
        return_value={"success": False, "status_code": 422, "data": None, "error": "PIN is too weak."},
    ):
        ok_weak, err_weak = submit_pin_reset_confirm("1234", "1234")
    assert ok_weak is False
    assert "weak" in err_weak.lower()
    assert st.session_state["reset_auth_step"] == "confirm_pin"

    # 9 & 11. Successful reset clears local session & reset state and returns to login (not auto-authenticated)
    with caplog.at_level(logging.DEBUG):
        with patch(
            "frontend.views.profile.client.confirm_pin_reset",
            return_value={"success": True, "status_code": 200, "data": {"reset_completed": True, "message": "PIN updated."}, "error": None},
        ):
            ok_res, err_res = submit_pin_reset_confirm("6482", "6482")
    assert ok_res is True
    assert err_res == ""
    assert is_farmer_authenticated() is False
    assert st.session_state["farmer_token"] is None
    assert st.session_state["reset_pin_token"] is None
    assert st.session_state["farmer_auth_mode"] == "login"
    assert "updated" in (st.session_state.get("auth_notice") or "").lower()
    assert "6482" not in caplog.text


def test_12_network_api_errors_and_production_https():
    api_http = BackendAPIClient(base_url="http://api.cropcare.local")
    with patch.dict(os.environ, {"CROPCARE_ENV": "production"}, clear=False):
        res_https = api_http.confirm_pin_reset("reset-tok", "6482")
        assert res_https["success"] is False
        assert "HTTPS" in res_https["error"]

    # 429 Rate Limit, 503 SMS Failure, 408 Timeout
    for status_code, msg in (
        (429, "Please wait 60 seconds."),
        (503, "Unable to deliver verification code at this time."),
        (408, "Request timed out."),
    ):
        with patch("frontend.views.profile.client.request_pin_reset_otp", return_value={"success": False, "status_code": status_code, "data": None, "error": msg}):
            ok, err = submit_pin_reset_request("9845012345")
            assert ok is False
            assert msg in err

    # 401 Expired reset token clears reset flow safely
    st.session_state["reset_pin_token"] = "expired-reset-tok"
    st.session_state["reset_auth_step"] = "confirm_pin"
    with patch(
        "frontend.views.profile.client.confirm_pin_reset",
        return_value={"success": False, "status_code": 401, "data": None, "error": "Reset token expired."},
    ):
        ok_401, _ = submit_pin_reset_confirm("6482", "6482")
    assert ok_401 is False
    assert st.session_state["reset_pin_token"] is None
    assert st.session_state["reset_auth_step"] == "request_otp"


def test_13_api_client_reset_endpoints_and_headers():
    api = BackendAPIClient(base_url="https://api.cropcare.org")
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {"reset_completed": True}
    with patch.object(api.session, "request", return_value=mock_resp) as m_req:
        res = api.confirm_pin_reset("my-reset-jwt", "6482")
        assert res["success"] is True
        assert m_req.call_args.kwargs["headers"] == {"Authorization": "Bearer my-reset-jwt"}
        assert m_req.call_args.kwargs["json"] == {"new_pin": "6482"}
