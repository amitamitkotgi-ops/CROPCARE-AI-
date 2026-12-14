"""
CROPCARE AI — Screen 8: Farmer Profile, Registration & OTP Verification (Stage 3D.2)
Implements:
  - Step 1: Farmer Registration (Full name, Mobile number, Preferred language, Terms/Privacy consent)
  - Step 2: 6-digit OTP Verification (respects backend TTL, cooldown, rate limits; never exposes OTPs)
  - Step 3: 4-digit PIN Setup & Confirmation (clears PIN inputs immediately; stores token in session memory only)
  - Authenticated Farmer Profile Summary
"""

import re
from typing import Optional, Tuple

import streamlit as st

from frontend.utils.api_client import client
from frontend.utils.formatting import render_badge, render_page_header
from frontend.utils.state import (
    clear_farmer_auth,
    clear_pin_reset_flow,
    clear_registration_flow,
    get_language,
    handle_farmer_api_auth_error,
    is_farmer_authenticated,
    navigate_to,
    set_farmer_auth,
    set_language,
)


def validate_indian_mobile_input(raw_mobile: str) -> Tuple[bool, str]:
    """
    Validates a 10-digit Indian mobile number before submitting to /api/auth/farmer/register.
    Returns (is_valid, normalized_or_error_key).
    """
    if not isinstance(raw_mobile, str):
        return False, "invalid_mobile"
    cleaned = re.sub(r"[\s\-()]+", "", raw_mobile.strip())
    if cleaned.startswith("+91"):
        digits = cleaned[3:]
    elif cleaned.startswith("91") and len(cleaned) == 12:
        digits = cleaned[2:]
    elif cleaned.startswith("0") and len(cleaned) == 11:
        digits = cleaned[1:]
    else:
        digits = cleaned

    if not re.fullmatch(r"[6-9]\d{9}", digits):
        return False, "invalid_mobile"
    return True, f"+91{digits}"


def validate_pin_inputs(pin1: str, pin2: str) -> Tuple[bool, str]:
    """Validates that both PIN entries are 4 numeric digits and match."""
    if not isinstance(pin1, str) or not re.fullmatch(r"\d{4}", pin1.strip()):
        return False, "pin_format"
    if pin1.strip() != (pin2 or "").strip():
        return False, "pin_mismatch"
    return True, ""


def submit_farmer_login(raw_mobile: str, pin: str, is_kn: bool = False) -> Tuple[bool, str]:
    """
    Validates mobile + 4-digit PIN, calls POST /api/auth/farmer/login,
    and updates session state on success. Never stores PIN or reveals account existence.
    """
    ok_mobile, mobile_res = validate_indian_mobile_input(raw_mobile)
    if not ok_mobile:
        return False, (
            "ದಯವಿಟ್ಟು ಮಾನ್ಯವಾದ 10-ಅಂಕಿಯ ಭಾರತೀಯ ಮೊಬೈಲ್ ಸಂಖ್ಯೆಯನ್ನು ನಮೂದಿಸಿ."
            if is_kn
            else "Please enter a valid 10-digit Indian mobile number."
        )
    if not isinstance(pin, str) or not re.fullmatch(r"\d{4}", pin.strip()):
        return False, (
            "PIN ನಿಖರವಾಗಿ 4 ಅಂಕಿಗಳನ್ನು ಹೊಂದಿರಬೇಕು."
            if is_kn
            else "PIN must be exactly 4 numeric digits."
        )

    resp = client.login_farmer(mobile_res, pin.strip())
    if resp.get("success") and isinstance(resp.get("data"), dict):
        data = resp["data"]
        token = data.get("access_token")
        if not token:
            return False, ("ಲಾಗಿನ್ ವಿಫಲವಾಗಿದೆ." if is_kn else "Login failed. Please try again.")
        user_meta = {
            "user_id": data.get("user_id"),
            "display_name": data.get("display_name", "Farmer"),
            "preferred_language": data.get("preferred_language", "kn"),
            "role": data.get("role", "FARMER"),
        }
        clear_registration_flow()
        st.session_state["auth_notice"] = None
        set_farmer_auth(token, user_meta)
        return True, ""

    status_code = resp.get("status_code")
    if status_code == 401:
        return False, (
            "ತಪ್ಪಾದ ಮೊಬೈಲ್ ಸಂಖ್ಯೆ ಅಥವಾ PIN. ದಯವಿಟ್ಟು ಮತ್ತೆ ಪ್ರಯತ್ನಿಸಿ."
            if is_kn
            else "Invalid mobile number or PIN."
        )
    if status_code == 429:
        return False, (
            resp.get("error")
            or ("ಹಲವು ವಿಫಲ ಪ್ರಯತ್ನಗಳು. ದಯವಿಟ್ಟು ಸ್ವಲ್ಪ ಸಮಯದ ನಂತರ ಪ್ರಯತ್ನಿಸಿ." if is_kn else "Too many failed attempts. Please try again later.")
        )
    return False, (
        resp.get("error")
        or ("ಸರ್ವರ್ ಸಂಪರ್ಕಿಸಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ. ದಯವಿಟ್ಟು ಮತ್ತೆ ಪ್ರಯತ್ನಿಸಿ." if is_kn else "Unable to reach authentication server.")
    )


def perform_farmer_logout(is_kn: bool = False) -> Tuple[bool, str]:
    """
    Calls POST /api/auth/farmer/logout with the active Bearer token and always clears
    farmer session state safely, even if the backend call fails.
    """
    token = st.session_state.get("farmer_token") or ""
    resp = client.logout_farmer(token) if token else {"success": False, "status_code": 401, "error": "No token"}
    clear_farmer_auth()
    st.session_state["farmer_auth_mode"] = "login"
    if resp.get("success"):
        st.session_state["auth_notice"] = (
            "ನೀವು ಸುರಕ್ಷಿತವಾಗಿ ಲಾಗ್ ಔಟ್ ಆಗಿದ್ದೀರಿ."
            if is_kn
            else "You have been signed out safely."
        )
        return True, ""

    st.session_state["auth_notice"] = (
        "ಸ್ಥಳೀಯ ಸೆಷನ್ ತೆರವುಗೊಳಿಸಲಾಗಿದೆ (ಸರ್ವರ್ ಲಾಗ್ ಔಟ್ ದೃಢೀಕರಣ ವಿಫಲವಾಗಿದೆ)."
        if is_kn
        else "Local session cleared (backend logout could not be confirmed)."
    )
    return False, str(resp.get("error") or "Logout request failed.")


def submit_pin_reset_request(raw_mobile: str, is_kn: bool = False) -> Tuple[bool, str]:
    """
    Validates mobile number and requests a RESET_PIN OTP challenge.
    Never exposes whether the account exists or any OTP value.
    """
    ok_mobile, mobile_res = validate_indian_mobile_input(raw_mobile)
    if not ok_mobile:
        return False, (
            "ದಯವಿಟ್ಟು ಮಾನ್ಯವಾದ 10-ಅಂಕಿಯ ಭಾರತೀಯ ಮೊಬೈಲ್ ಸಂಖ್ಯೆಯನ್ನು ನಮೂದಿಸಿ."
            if is_kn
            else "Please enter a valid 10-digit Indian mobile number."
        )

    resp = client.request_pin_reset_otp(mobile_res)
    if resp.get("success") and isinstance(resp.get("data"), dict):
        data = resp["data"]
        if data.get("purpose") != "RESET_PIN" or not data.get("challenge_id"):
            return False, ("ಅಮಾನ್ಯ OTP ಪ್ರತಿಕ್ರಿಯೆ." if is_kn else "Invalid reset challenge response.")
        st.session_state["reset_challenge_id"] = data.get("challenge_id")
        st.session_state["reset_purpose"] = "RESET_PIN"
        st.session_state["reset_expires_in"] = int(data.get("expires_in_seconds") or 0)
        st.session_state["reset_cooldown_seconds"] = int(data.get("resend_cooldown_seconds") or 0)
        st.session_state["reset_delivery_status"] = data.get("delivery_status")
        st.session_state["reset_auth_step"] = "verify_otp"
        return True, ""

    return False, (
        resp.get("error")
        or ("PIN ಮರುಹೊಂದಿಸಲು OTP ಕಳುಹಿಸಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ." if is_kn else "Unable to send PIN reset verification code.")
    )


def submit_pin_reset_otp_verify(otp_code: str, is_kn: bool = False) -> Tuple[bool, str]:
    """
    Verifies a RESET_PIN OTP challenge and stores only the scoped pin_reset token.
    Never accepts REGISTER-purpose tokens or stores OTPs.
    """
    challenge_id = st.session_state.get("reset_challenge_id")
    if not challenge_id or st.session_state.get("reset_purpose") != "RESET_PIN":
        clear_pin_reset_flow()
        return False, ("ಮರುಹೊಂದಿಸುವ ಸೆಷನ್ ಅವಧಿ ಮುಗಿದಿದೆ. ದಯವಿಟ್ಟು ಮತ್ತೆ ಪ್ರಾರಂಭಿಸಿ." if is_kn else "Reset session expired. Please start again.")

    cleaned_otp = (otp_code or "").strip()
    if not re.fullmatch(r"\d{6}", cleaned_otp):
        return False, ("ದಯವಿಟ್ಟು ಸರಿಯಾದ 6-ಅಂಕಿಯ OTP ಸಂಖ್ಯೆಯನ್ನು ನಮೂದಿಸಿ." if is_kn else "Please enter a valid 6-digit numeric OTP.")

    resp = client.verify_pin_reset_otp(challenge_id=challenge_id, otp_code=cleaned_otp)
    if resp.get("success") and isinstance(resp.get("data"), dict):
        data = resp["data"]
        if (
            data.get("verified")
            and data.get("purpose") == "RESET_PIN"
            and data.get("verification_token")
        ):
            st.session_state["reset_pin_token"] = data.get("verification_token")
            st.session_state["reset_auth_step"] = "confirm_pin"
            return True, ""
        return False, ("ಅಮಾನ್ಯ ಮರುಹೊಂದಿಸುವಿಕೆ ಪ್ರತಿಕ್ರಿಯೆ." if is_kn else "Invalid reset verification response.")

    return False, (
        resp.get("error")
        or ("OTP ಪರಿಶೀಲನೆ ವಿಫಲವಾಗಿದೆ." if is_kn else "Verification code is invalid or expired.")
    )


def submit_pin_reset_confirm(new_pin: str, confirm_pin: str, is_kn: bool = False) -> Tuple[bool, str]:
    """
    Submits new 4-digit PIN using the short-lived pin_reset token, clears all local
    auth and reset state, and returns the user to login without auto-authenticating.
    """
    reset_token = st.session_state.get("reset_pin_token")
    if not reset_token:
        clear_pin_reset_flow()
        return False, ("ಮರುಹೊಂದಿಸುವ ಟೋಕನ್ ಅವಧಿ ಮುಗಿದಿದೆ. ದಯವಿಟ್ಟು ಮತ್ತೆ ಪ್ರಾರಂಭಿಸಿ." if is_kn else "Reset authorization expired. Please start again.")

    ok_pins, err_key = validate_pin_inputs(new_pin, confirm_pin)
    if not ok_pins:
        if err_key == "pin_mismatch":
            return False, ("ಎರಡೂ PIN ಗಳು ಒಂದೇ ಆಗಿರಬೇಕು." if is_kn else "Both PIN entries must match.")
        return False, ("PIN ನಿಖರವಾಗಿ 4 ಅಂಕಿಗಳನ್ನು ಹೊಂದಿರಬೇಕು." if is_kn else "PIN must be exactly 4 numeric digits.")

    resp = client.confirm_pin_reset(reset_token=reset_token, new_pin=new_pin.strip())
    if resp.get("success") and isinstance(resp.get("data"), dict) and resp["data"].get("reset_completed"):
        clear_farmer_auth()
        clear_pin_reset_flow()
        st.session_state["farmer_auth_mode"] = "login"
        st.session_state["auth_notice"] = (
            "ನಿಮ್ಮ PIN ಯಶಸ್ವಿಯಾಗಿ ಬದಲಾಗಿದೆ! ದಯವಿಟ್ಟು ಹೊಸ PIN ಬಳಸಿ ಲಾಗಿನ್ ಮಾಡಿ."
            if is_kn
            else "Your PIN has been updated. Please sign in with your new PIN."
        )
        return True, ""

    status_code = resp.get("status_code")
    if status_code == 401:
        clear_pin_reset_flow()
        return False, (
            resp.get("error")
            or ("ಮರುಹೊಂದಿಸುವ ಟೋಕನ್ ಅವಧಿ ಮುಗಿದಿದೆ ಅಥವಾ ಈಗಾಗಲೇ ಬಳಸಲಾಗಿದೆ. ದಯವಿಟ್ಟು ಮತ್ತೆ ಪ್ರಾರಂಭಿಸಿ." if is_kn else "Reset authorization expired or already used. Please start again.")
        )

    return False, (
        resp.get("error")
        or ("PIN ಮರುಹೊಂದಿಸಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ." if is_kn else "Unable to reset PIN.")
    )


def fetch_farmer_profile(is_kn: bool = False) -> Tuple[bool, Optional[dict], str]:
    """
    Fetches the authenticated farmer's profile from GET /api/auth/farmer/me.
    Handles 401 (session clearing), 403, timeout, and offline errors safely.
    """
    token = st.session_state.get("farmer_token") or ""
    resp = client.get_farmer_profile(token)
    if resp.get("success") and isinstance(resp.get("data"), dict):
        data = resp["data"]
        safe_user = {
            "display_name": data.get("full_name", "Farmer"),
            "full_name": data.get("full_name", "Farmer"),
            "mobile_number": data.get("mobile_number", ""),
            "preferred_language": data.get("preferred_language", "kn"),
            "account_status": data.get("account_status", "active"),
            "is_active": bool(data.get("is_active", True)),
        }
        st.session_state["farmer_user"] = safe_user
        st.session_state["session_farmer_name"] = safe_user["full_name"]
        if safe_user["preferred_language"] in ("en", "kn"):
            set_language(safe_user["preferred_language"])
        return True, safe_user, ""

    if handle_farmer_api_auth_error(resp, is_kn=is_kn):
        return False, None, st.session_state.get("auth_notice") or "Session expired."
    if resp.get("status_code") == 403:
        return False, None, (
            "ಈ ಪ್ರೊಫೈಲ್ ಪ್ರವೇಶಿಸಲು ಅನುಮತಿ ಇಲ್ಲ."
            if is_kn
            else "Access denied for this farmer profile."
        )
    return False, None, (
        resp.get("error")
        or ("ಪ್ರೊಫೈಲ್ ಲೋಡ್ ಮಾಡಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ." if is_kn else "Unable to load profile.")
    )


def submit_farmer_profile_update(
    full_name: str,
    preferred_language: str,
    is_kn: bool = False,
) -> Tuple[bool, str]:
    """
    Validates and submits full_name and preferred_language ('en' | 'kn') to
    PATCH /api/auth/farmer/profile. Syncs session state and language on success.
    """
    cleaned_name = (full_name or "").strip()
    if not cleaned_name or len(cleaned_name) > 80:
        return False, (
            "ಪೂರ್ಣ ಹೆಸರು 1 ರಿಂದ 80 ಅಕ್ಷರಗಳ ನಡುವೆ ಇರಬೇಕು."
            if is_kn
            else "Full name must be between 1 and 80 characters."
        )
    cleaned_lang = (preferred_language or "").strip().lower()
    if cleaned_lang not in ("en", "kn"):
        return False, (
            "ದಯವಿಟ್ಟು ಕನ್ನಡ ಅಥವಾ ಇಂಗ್ಲಿಷ್ ಭಾಷೆಯನ್ನು ಆಯ್ಕೆಮಾಡಿ."
            if is_kn
            else "Preferred language must be English ('en') or Kannada ('kn')."
        )

    token = st.session_state.get("farmer_token") or ""
    resp = client.update_farmer_profile(
        farmer_token=token,
        full_name=cleaned_name,
        preferred_language=cleaned_lang,
    )
    if resp.get("success") and isinstance(resp.get("data"), dict):
        data = resp["data"]
        safe_user = {
            "display_name": data.get("full_name", cleaned_name),
            "full_name": data.get("full_name", cleaned_name),
            "mobile_number": data.get("mobile_number", ""),
            "preferred_language": data.get("preferred_language", cleaned_lang),
            "account_status": data.get("account_status", "active"),
            "is_active": bool(data.get("is_active", True)),
        }
        st.session_state["farmer_user"] = safe_user
        st.session_state["session_farmer_name"] = safe_user["full_name"]
        st.session_state["profile_edit_mode"] = False
        if safe_user["preferred_language"] in ("en", "kn"):
            set_language(safe_user["preferred_language"])
        return True, ""

    if handle_farmer_api_auth_error(resp, is_kn=is_kn):
        return False, st.session_state.get("auth_notice") or "Session expired."
    if resp.get("status_code") == 403:
        return False, (
            "ಪ್ರೊಫೈಲ್ ನವೀಕರಿಸಲು ಅನುಮತಿ ಇಲ್ಲ."
            if is_kn
            else "You are not authorized to update this profile."
        )
    return False, (
        resp.get("error")
        or ("ಪ್ರೊಫೈಲ್ ನವೀಕರಿಸಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ." if is_kn else "Unable to update profile.")
    )


def _render_authenticated_profile(is_kn: bool) -> None:
    """Renders the functional authenticated farmer profile with Edit & Language Persistence."""
    ok, profile_data, fetch_err = fetch_farmer_profile(is_kn=is_kn)
    if not ok:
        if not is_farmer_authenticated():
            st.rerun()
            return
        st.warning(fetch_err)
        profile_data = st.session_state.get("farmer_user") or {}

    name = profile_data.get("full_name") or profile_data.get("display_name") or ("ರೈತ" if is_kn else "Farmer")
    mobile = profile_data.get("mobile_number") or "—"
    cur_lang = profile_data.get("preferred_language") or get_language()
    pref_lang_label = "ಕನ್ನಡ (Kannada)" if cur_lang == "kn" else "English"
    acct_status = (profile_data.get("account_status") or "active").upper()
    is_active = bool(profile_data.get("is_active", True))

    badge = render_badge(
        "verified" if is_active else "prediction",
        ("ಸಕ್ರಿಯ ಖಾತೆ" if is_kn else acct_status) if is_active else ("ನಿಷ್ಕ್ರಿಯ" if is_kn else "INACTIVE"),
    )
    st.markdown(
        f"""
        <div class="ag-card ag-card-accent-forest">
          <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
            <div>
              <h3 style="margin:0; color:var(--color-primary);">{name}</h3>
              <p style="margin:0.35rem 0 0 0; color:var(--color-text-secondary); font-size:0.9rem;">
                📱 {'ನೋಂದಾಯಿತ ಮೊಬೈಲ್:' if is_kn else 'Registered Mobile:'} <strong>{mobile}</strong><br>
                🌐 {'ಆದ್ಯತೆಯ ಭಾಷೆ:' if is_kn else 'Preferred Language:'} <strong>{pref_lang_label}</strong>
              </p>
            </div>
            <div>{badge}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.session_state.get("profile_edit_mode"):
        with st.form("farmer_profile_edit_form"):
            new_name = st.text_input(
                "ಪೂರ್ಣ ಹೆಸರು *" if is_kn else "Full Name *",
                value=name,
                max_chars=80,
            )
            st.text_input(
                "ನೋಂದಾಯಿತ ಮೊಬೈಲ್ ಸಂಖ್ಯೆ (ಬದಲಾಯಿಸಲು ಸಾಧ್ಯವಿಲ್ಲ)" if is_kn else "Registered Mobile Number (Read-Only)",
                value=mobile,
                disabled=True,
            )
            new_lang = st.radio(
                "ಆದ್ಯತೆಯ ಭಾಷೆ *" if is_kn else "Preferred Language *",
                options=["kn", "en"],
                index=0 if cur_lang == "kn" else 1,
                format_func=lambda c: "ಕನ್ನಡ (Kannada)" if c == "kn" else "English",
                horizontal=True,
            )
            col_save, col_cancel = st.columns(2)
            with col_save:
                saved = st.form_submit_button(
                    "💾 " + ("ಬದಲಾವಣೆಗಳನ್ನು ಉಳಿಸಿ" if is_kn else "Save Changes"),
                    use_container_width=True,
                    type="primary",
                )
            with col_cancel:
                cancelled = st.form_submit_button(
                    "✖️ " + ("ರದ್ದುಮಾಡಿ" if is_kn else "Cancel"),
                    use_container_width=True,
                )

        if cancelled:
            st.session_state["profile_edit_mode"] = False
            st.rerun()
        elif saved:
            ok_upd, err_upd = submit_farmer_profile_update(new_name, new_lang, is_kn=is_kn)
            if ok_upd:
                st.success(
                    "✅ ಪ್ರೊಫೈಲ್ ಯಶಸ್ವಿಯಾಗಿ ನವೀಕರಿಸಲಾಗಿದೆ."
                    if new_lang == "kn"
                    else "✅ Profile updated successfully."
                )
                st.rerun()
            else:
                if not is_farmer_authenticated():
                    st.rerun()
                st.error(err_upd)
    else:
        col_edit, col_dash, col_out = st.columns(3)
        with col_edit:
            if st.button("✏️ " + ("ಪ್ರೊಫೈಲ್ ಸಂಪಾದಿಸಿ" if is_kn else "Edit Profile"), use_container_width=True, type="secondary"):
                st.session_state["profile_edit_mode"] = True
                st.rerun()
        with col_dash:
            if st.button("🏠 " + ("ಮುಖಪುಟ ಡ್ಯಾಶ್‌ಬೋರ್ಡ್" if is_kn else "Home Dashboard"), use_container_width=True, type="primary"):
                navigate_to("dashboard")
                st.rerun()
        with col_out:
            if st.button("🚪 " + ("ಲಾಗ್ ಔಟ್" if is_kn else "Sign Out"), use_container_width=True, type="secondary"):
                perform_farmer_logout(is_kn=is_kn)
                navigate_to("profile")
                st.rerun()
        if st.button("🏡 " + ("ನನ್ನ ತೋಟ ಮತ್ತು ಸ್ಥಳ ಸೆಟಪ್ (My Farm)" if is_kn else "Farm & Location Setup (My Farm)"), use_container_width=True):
            navigate_to("plants")
            st.rerun()


def submit_demo_login(user_id: str, password: str, is_kn: bool = False) -> Tuple[bool, str]:
    """Submits local-development-only demo credentials to POST /api/auth/farmer/demo-login."""
    if not isinstance(user_id, str) or not user_id.strip() or not isinstance(password, str) or not password:
        return False, (
            "ದಯವಿಟ್ಟು ಬಳಕೆದಾರ ಐಡಿ ಮತ್ತು ಪಾಸ್‌ವರ್ಡ್ ನಮೂದಿಸಿ."
            if is_kn
            else "Please enter both User ID and Password."
        )
    resp = client.demo_login_farmer(user_id.strip(), password)
    if not resp.get("success") or not isinstance(resp.get("data"), dict):
        return False, resp.get("error") or (
            "ಡೆಮೊ ಲಾಗಿನ್ ವಿಫಲವಾಗಿದೆ." if is_kn else "Demo login failed."
        )
    data = resp["data"]
    token = data.get("access_token")
    if not token:
        return False, "Authentication token was not returned."
    safe_user = {
        "display_name": data.get("display_name", "Demo Farmer"),
        "full_name": data.get("display_name", "Demo Farmer"),
        "preferred_language": data.get("preferred_language", "en"),
        "role": data.get("role", "farmer"),
        "auth_source": "demo",
        "is_active": True,
    }
    set_farmer_auth(token, safe_user)
    st.session_state["farmer_auth_mode"] = "login"
    st.session_state["auth_notice"] = None
    return True, ""


def _render_login_step(is_kn: bool) -> None:
    """Renders the bilingual Farmer Login form (Mobile + masked 4-digit PIN)."""
    with st.form("farmer_login_form", clear_on_submit=True):
        mobile_raw = st.text_input(
            "ನೋಂದಾಯಿತ 10-ಅಂಕಿಯ ಮೊಬೈಲ್ ಸಂಖ್ಯೆ *" if is_kn else "Registered 10-Digit Mobile Number *",
            max_chars=16,
            placeholder="9845012345",
        )
        pin_val = st.text_input(
            "4-ಅಂಕಿಯ PIN *" if is_kn else "4-Digit PIN *",
            max_chars=4,
            type="password",
            key="login_pin_widget",
        )
        login_submitted = st.form_submit_button(
            "🔐 " + ("ಲಾಗಿನ್ ಮಾಡಿ" if is_kn else "Sign In"),
            use_container_width=True,
            type="primary",
        )

    if login_submitted:
        ok, err_msg = submit_farmer_login(mobile_raw, pin_val, is_kn=is_kn)
        if ok:
            navigate_to("dashboard")
            st.rerun()
        else:
            st.error(err_msg)

    if st.button(
        "🔑 " + ("PIN ಮರೆತಿದ್ದೀರಾ? (Forgot PIN)" if is_kn else "Forgot PIN? Reset with OTP"),
        use_container_width=True,
        type="secondary",
        key="forgot_pin_nav_btn",
    ):
        clear_pin_reset_flow()
        st.session_state["farmer_auth_mode"] = "reset_pin"
        st.rerun()

    # Local Development Demo Login (never shown when disabled or in production)
    import os as _os
    if _os.getenv("CROPCARE_ENV", "development").strip().lower() != "production":
        demo_status = client.get_demo_mode_status()
        if demo_status.get("success") and isinstance(demo_status.get("data"), dict) and demo_status["data"].get("local_demo_enabled"):
            st.markdown("---")
            with st.expander("🧪 " + ("ಸ್ಥಳೀಯ ಡೆಮೊ ಲಾಗಿನ್ (Local Demo Mode)" if is_kn else "Local Demo Login (Dev Only)"), expanded=True):
                with st.form("farmer_demo_login_form", clear_on_submit=True):
                    demo_uid = st.text_input("User ID", value="", placeholder="demo", key="demo_uid_widget")
                    demo_pw = st.text_input("Password", value="", type="password", placeholder="demo", key="demo_pw_widget")
                    demo_submitted = st.form_submit_button(
                        "🚀 " + ("ಡೆಮೊ ಲಾಗಿನ್ (Demo Sign In)" if is_kn else "Demo Sign In"),
                        use_container_width=True,
                    )
                if demo_submitted:
                    ok_demo, err_demo = submit_demo_login(demo_uid, demo_pw, is_kn=is_kn)
                    if ok_demo:
                        navigate_to("dashboard")
                        st.rerun()
                    else:
                        st.error(err_demo)


def _render_reset_pin_flow(is_kn: bool) -> None:
    """Renders the 3-step Forgot PIN / Reset PIN flow using RESET_PIN endpoints only."""
    step = st.session_state.get("reset_auth_step", "request_otp")

    if step == "verify_otp":
        expires_s = int(st.session_state.get("reset_expires_in") or 0)
        cooldown_s = int(st.session_state.get("reset_cooldown_seconds") or 0)
        delivery_status = st.session_state.get("reset_delivery_status")
        if expires_s > 0:
            mins = max(1, expires_s // 60)
            st.info(
                f"⏱️ ಮರುಹೊಂದಿಸುವ OTP {mins} ನಿಮಿಷಗಳವರೆಗೆ ಮಾನ್ಯವಾಗಿರುತ್ತದೆ. (ಸ್ಥಿತಿ: {delivery_status})"
                if is_kn
                else f"⏱️ Reset verification code is valid for {mins} minute(s). (Dispatch status: {delivery_status})"
            )
        with st.form("farmer_reset_verify_otp_form", clear_on_submit=True):
            otp_code = st.text_input(
                "6-ಅಂಕಿಯ OTP ಕೋಡ್ ನಮೂದಿಸಿ *" if is_kn else "Enter 6-Digit Verification Code *",
                max_chars=6,
                type="password",
                key="reset_otp_input_widget",
            )
            verified_click = st.form_submit_button(
                "✅ " + ("OTP ಪರಿಶೀಲಿಸಿ" if is_kn else "Verify Reset Code"),
                use_container_width=True,
                type="primary",
            )
        if verified_click:
            ok, err_msg = submit_pin_reset_otp_verify(otp_code, is_kn=is_kn)
            if ok:
                st.rerun()
            else:
                st.error(err_msg)
        if cooldown_s > 0:
            st.caption(
                f"ಮರುಕಳುಹಿಸುವಿಕೆ ಕಾಯುವ ಅವಧಿ: {cooldown_s} ಸೆಕೆಂಡುಗಳು."
                if is_kn
                else f"Resend cooldown enforced by server: {cooldown_s} seconds."
            )
    elif step == "confirm_pin":
        st.success(
            "✅ OTP ಪರಿಶೀಲನೆಯಾಗಿದೆ! ದಯವಿಟ್ಟು ನಿಮ್ಮ ಹೊಸ 4-ಅಂಕಿಯ PIN ಅನ್ನು ನಮೂದಿಸಿ."
            if is_kn
            else "✅ Verification complete! Enter your new 4-digit security PIN."
        )
        with st.form("farmer_reset_confirm_pin_form", clear_on_submit=True):
            pin1 = st.text_input(
                "ಹೊಸ 4-ಅಂಕಿಯ PIN *" if is_kn else "New 4-Digit PIN *",
                max_chars=4,
                type="password",
                key="reset_pin1_widget",
            )
            pin2 = st.text_input(
                "ಹೊಸ PIN ದೃಢೀಕರಿಸಿ *" if is_kn else "Confirm New 4-Digit PIN *",
                max_chars=4,
                type="password",
                key="reset_pin2_widget",
            )
            conf_click = st.form_submit_button(
                "🔐 " + ("ಹೊಸ PIN ಉಳಿಸಿ" if is_kn else "Update PIN"),
                use_container_width=True,
                type="primary",
            )
        if conf_click:
            ok, err_msg = submit_pin_reset_confirm(pin1, pin2, is_kn=is_kn)
            if ok:
                st.rerun()
            else:
                st.error(err_msg)
    else:
        st.info(
            "ℹ️ ಅಭಿವೃದ್ಧಿ ಸೂಚನೆ: ನೈಜ SMS ಗೇಟ್‌ವೇ ಇನ್ನೂ ಸಂಪರ್ಕಗೊಂಡಿಲ್ಲ. ಪರೀಕ್ಷಾ ವಿಧಾನದಲ್ಲಿ OTP ಮೌಲ್ಯಗಳನ್ನು UI ನಲ್ಲಿ ತೋರಿಸಲಾಗುವುದಿಲ್ಲ."
            if is_kn
            else "ℹ️ Notice: Real SMS delivery is not yet configured. Mock/test mode never exposes OTP codes in the UI."
        )
        with st.form("farmer_reset_request_form", clear_on_submit=False):
            mobile_raw = st.text_input(
                "ನೋಂದಾಯಿತ 10-ಅಂಕಿಯ ಮೊಬೈಲ್ ಸಂಖ್ಯೆ *" if is_kn else "Registered 10-Digit Mobile Number *",
                max_chars=16,
                placeholder="9845012345",
            )
            req_click = st.form_submit_button(
                "📲 " + ("ಮರುಹೊಂದಿಸುವ OTP ಕಳುಹಿಸಿ" if is_kn else "Send Reset Code (OTP)"),
                use_container_width=True,
                type="primary",
            )
        if req_click:
            ok, err_msg = submit_pin_reset_request(mobile_raw, is_kn=is_kn)
            if ok:
                st.rerun()
            else:
                st.error(err_msg)

    if st.button("↩️ " + ("ಲಾಗಿನ್‌ಗೆ ಹಿಂತಿರುಗಿ" if is_kn else "Back to Sign In"), use_container_width=True):
        clear_pin_reset_flow()
        st.session_state["farmer_auth_mode"] = "login"
        st.rerun()


def _render_register_step(is_kn: bool) -> None:
    """Step 1: Farmer registration form."""
    st.info(
        "ℹ️ ಅಭಿವೃದ್ಧಿ ಸೂಚನೆ: ನೈಜ SMS ಗೇಟ್‌ವೇ ಇನ್ನೂ ಸಂಪರ್ಕಗೊಂಡಿಲ್ಲ. ಪರೀಕ್ಷಾ ವಿಧಾನದಲ್ಲಿ OTP ಮೌಲ್ಯಗಳನ್ನು UI ನಲ್ಲಿ ತೋರಿಸಲಾಗುವುದಿಲ್ಲ."
        if is_kn
        else "ℹ️ Notice: Real SMS delivery is not yet configured. Mock/test mode never exposes OTP codes in the UI."
    )

    with st.form("farmer_register_form", clear_on_submit=False):
        full_name = st.text_input(
            "ಪೂರ್ಣ ಹೆಸರು *" if is_kn else "Full Name *",
            value=st.session_state.get("reg_pending_name", ""),
            max_chars=80,
            placeholder="ಉದಾ: ರಮೇಶ್ ಗೌಡ" if is_kn else "e.g., Ramesh Gowda",
        )
        mobile_raw = st.text_input(
            "10-ಅಂಕಿಯ ಮೊಬೈಲ್ ಸಂಖ್ಯೆ *" if is_kn else "10-Digit Mobile Number *",
            max_chars=16,
            placeholder="9845012345",
        )
        lang_choice = st.radio(
            "ಆದ್ಯತೆಯ ಭಾಷೆ *" if is_kn else "Preferred Language *",
            options=["kn", "en"],
            index=0 if st.session_state.get("reg_pending_lang", get_language()) == "kn" else 1,
            format_func=lambda code: "ಕನ್ನಡ (Kannada)" if code == "kn" else "English",
            horizontal=True,
        )
        consent_ok = st.checkbox(
            "ನನ್ನ ಖಾತೆ ಮತ್ತು ಬೆಳೆ ರೋಗನಿರ್ಣಯ ಸೇವೆಗಾಗಿ ನಿಯಮಗಳು ಹಾಗೂ ಗೌಪ್ಯತೆ ನೀತಿಗೆ ನಾನು ಒಪ್ಪುತ್ತೇನೆ *"
            if is_kn
            else "I agree to the Terms of Service and Privacy Policy for my farmer account *"
        )
        submitted = st.form_submit_button(
            "📲 " + ("ಪರಿಶೀಲನಾ ಕೋಡ್ (OTP) ಕಳುಹಿಸಿ" if is_kn else "Send Verification Code (OTP)"),
            use_container_width=True,
            type="primary",
        )

    if submitted:
        cleaned_name = (full_name or "").strip()
        if not cleaned_name:
            st.error("ದಯವಿಟ್ಟು ನಿಮ್ಮ ಪೂರ್ಣ ಹೆಸರನ್ನು ನಮೂದಿಸಿ." if is_kn else "Please enter your full name.")
            return
        ok_mobile, mobile_res = validate_indian_mobile_input(mobile_raw)
        if not ok_mobile:
            st.error(
                "ದಯವಿಟ್ಟು ಮಾನ್ಯವಾದ 10-ಅಂಕಿಯ ಭಾರತೀಯ ಮೊಬೈಲ್ ಸಂಖ್ಯೆಯನ್ನು ನಮೂದಿಸಿ."
                if is_kn
                else "Please enter a valid 10-digit Indian mobile number."
            )
            return
        if not consent_ok:
            st.error(
                "ಮುಂದುವರಿಯಲು ದಯವಿಟ್ಟು ನಿಯಮಗಳು ಮತ್ತು ಗೌಪ್ಯತೆ ಒಪ್ಪಿಗೆಯನ್ನು ಆಯ್ಕೆಮಾಡಿ."
                if is_kn
                else "Please accept the Terms and Privacy consent to continue."
            )
            return

        resp = client.register_farmer_otp(mobile_res)
        if resp["success"] and isinstance(resp.get("data"), dict):
            data = resp["data"]
            st.session_state["reg_challenge_id"] = data.get("challenge_id")
            st.session_state["reg_purpose"] = data.get("purpose")
            st.session_state["reg_expires_in"] = int(data.get("expires_in_seconds") or 0)
            st.session_state["reg_cooldown_seconds"] = int(data.get("resend_cooldown_seconds") or 0)
            st.session_state["reg_delivery_status"] = data.get("delivery_status")
            st.session_state["reg_pending_name"] = cleaned_name
            st.session_state["reg_pending_lang"] = lang_choice
            st.session_state["farmer_auth_step"] = "verify_otp"
            st.rerun()
        else:
            st.error(resp.get("error") or ("OTP ಕಳುಹಿಸಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ." if is_kn else "Unable to send OTP right now."))


def _render_verify_otp_step(is_kn: bool) -> None:
    """Step 2: 6-digit OTP verification (never stores OTP in session state)."""
    challenge_id = st.session_state.get("reg_challenge_id")
    expires_s = int(st.session_state.get("reg_expires_in") or 0)
    cooldown_s = int(st.session_state.get("reg_cooldown_seconds") or 0)
    delivery_status = st.session_state.get("reg_delivery_status")

    if not challenge_id:
        clear_registration_flow()
        st.rerun()
        return

    if expires_s > 0:
        mins = max(1, expires_s // 60)
        st.info(
            f"⏱️ OTP ಕೋಡ್ {mins} ನಿಮಿಷಗಳವರೆಗೆ ಮಾನ್ಯವಾಗಿರುತ್ತದೆ. (ಸ್ಥಿತಿ: {delivery_status})"
            if is_kn
            else f"⏱️ Verification code is valid for {mins} minute(s). (Dispatch status: {delivery_status})"
        )

    with st.form("farmer_verify_otp_form", clear_on_submit=True):
        otp_code = st.text_input(
            "6-ಅಂಕಿಯ OTP ಕೋಡ್ ನಮೂದಿಸಿ *" if is_kn else "Enter 6-Digit Verification Code *",
            max_chars=6,
            type="password",
            key="otp_input_widget",
        )
        verify_clicked = st.form_submit_button(
            "✅ " + ("OTP ಪರಿಶೀಲಿಸಿ" if is_kn else "Verify Code"),
            use_container_width=True,
            type="primary",
        )

    if verify_clicked:
        cleaned_otp = (otp_code or "").strip()
        if not re.fullmatch(r"\d{6}", cleaned_otp):
            st.error("ದಯವಿಟ್ಟು ಸರಿಯಾದ 6-ಅಂಕಿಯ OTP ಸಂಖ್ಯೆಯನ್ನು ನಮೂದಿಸಿ." if is_kn else "Please enter a valid 6-digit numeric OTP.")
        else:
            resp = client.verify_farmer_otp(challenge_id=challenge_id, otp_code=cleaned_otp)
            if resp["success"] and isinstance(resp.get("data"), dict) and resp["data"].get("verified"):
                st.session_state["reg_pin_setup_token"] = resp["data"].get("verification_token")
                st.session_state["farmer_auth_step"] = "set_pin"
                st.rerun()
            else:
                st.error(resp.get("error") or ("OTP ಪರಿಶೀಲನೆ ವಿಫಲವಾಗಿದೆ." if is_kn else "OTP verification failed."))

    col_note, col_reset = st.columns([3, 1])
    with col_note:
        if cooldown_s > 0:
            st.caption(
                f"ಮರುಕಳುಹಿಸುವಿಕೆ ಕಾಯುವ ಅವಧಿ: {cooldown_s} ಸೆಕೆಂಡುಗಳು."
                if is_kn
                else f"Resend cooldown enforced by server: {cooldown_s} seconds."
            )
    with col_reset:
        if st.button("↩️ " + ("ಮತ್ತೆ ಪ್ರಾರಂಭಿಸಿ" if is_kn else "Start Over"), use_container_width=True):
            clear_registration_flow()
            st.rerun()


def _render_set_pin_step(is_kn: bool) -> None:
    """Step 3: 4-digit PIN setup & confirmation (clears PIN inputs immediately after submit)."""
    setup_token = st.session_state.get("reg_pin_setup_token")
    if not setup_token:
        clear_registration_flow()
        st.rerun()
        return

    st.success(
        "✅ ಮೊಬೈಲ್ ಸಂಖ್ಯೆ ಪರಿಶೀಲನೆಯಾಗಿದೆ! ಈಗ ನಿಮ್ಮ 4-ಅಂಕಿಯ ಸುರಕ್ಷಿತ PIN ಅನ್ನು ಹೊಂದಿಸಿ."
        if is_kn
        else "✅ Mobile number verified! Set your 4-digit security PIN to finish registration."
    )

    with st.form("farmer_set_pin_form", clear_on_submit=True):
        pin1 = st.text_input(
            "4-ಅಂಕಿಯ PIN ನಮೂದಿಸಿ *" if is_kn else "Enter 4-Digit PIN *",
            max_chars=4,
            type="password",
            key="pin1_widget",
        )
        pin2 = st.text_input(
            "4-ಅಂಕಿಯ PIN ದೃಢೀಕರಿಸಿ *" if is_kn else "Confirm 4-Digit PIN *",
            max_chars=4,
            type="password",
            key="pin2_widget",
        )
        submit_pin = st.form_submit_button(
            "🔐 " + ("PIN ಹೊಂದಿಸಿ ಮತ್ತು ಖಾತೆ ರಚಿಸಿ" if is_kn else "Set PIN & Complete Registration"),
            use_container_width=True,
            type="primary",
        )

    if submit_pin:
        ok_pins, err_key = validate_pin_inputs(pin1, pin2)
        if not ok_pins:
            if err_key == "pin_mismatch":
                st.error("ಎರಡೂ PIN ಗಳು ಒಂದೇ ಆಗಿರಬೇಕು." if is_kn else "Both PIN entries must match.")
            else:
                st.error("PIN ನಿಖರವಾಗಿ 4 ಅಂಕಿಗಳನ್ನು ಹೊಂದಿರಬೇಕು." if is_kn else "PIN must be exactly 4 numeric digits.")
            return

        pending_name = st.session_state.get("reg_pending_name") or "Farmer"
        pending_lang = st.session_state.get("reg_pending_lang") or "kn"
        resp = client.set_farmer_pin(
            pin_setup_token=setup_token,
            pin=pin1.strip(),
            display_name=pending_name,
            preferred_language=pending_lang,
        )
        if resp["success"] and isinstance(resp.get("data"), dict):
            data = resp["data"]
            token = data.get("access_token")
            user_meta = {
                "user_id": data.get("user_id"),
                "display_name": data.get("display_name", pending_name),
                "preferred_language": data.get("preferred_language", pending_lang),
                "role": data.get("role", "FARMER"),
            }
            clear_registration_flow()
            set_farmer_auth(token, user_meta)
            if user_meta["preferred_language"] in ("en", "kn"):
                set_language(user_meta["preferred_language"])
            st.rerun()
        else:
            status_code = resp.get("status_code")
            st.error(resp.get("error") or ("PIN ಹೊಂದಿಸಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ." if is_kn else "Could not complete PIN setup."))
            if status_code == 401:
                clear_registration_flow()


def render_profile_view() -> None:
    """Renders Screen 8: Farmer Profile, Login, Logout, Registration, OTP Verification, and PIN Setup."""
    lang = get_language()
    is_kn = lang == "kn"

    title = "ರೈತರ ಖಾತೆ — ಲಾಗಿನ್ ಮತ್ತು ನೋಂದಣಿ" if is_kn else "Farmer Account — Sign In & Registration"
    subtitle = (
        "ಮೊಬೈಲ್ ಸಂಖ್ಯೆ ಮತ್ತು 4-ಅಂಕಿಯ PIN ಮೂಲಕ ಸುರಕ್ಷಿತ ರೈತ ಖಾತೆ ಪ್ರವೇಶ"
        if is_kn
        else "Secure farmer account access with mobile number, OTP verification, and 4-digit PIN"
    )
    render_page_header(title, subtitle, badge_type="mode")

    notice = st.session_state.pop("auth_notice", None)
    if notice:
        st.info(notice)

    if is_farmer_authenticated():
        _render_authenticated_profile(is_kn)
        return

    step = st.session_state.get("farmer_auth_step", "register")
    if step == "verify_otp":
        _render_verify_otp_step(is_kn)
        return
    if step == "set_pin":
        _render_set_pin_step(is_kn)
        return

    mode = st.session_state.get("farmer_auth_mode", "login")
    col_login, col_reg = st.columns(2)
    with col_login:
        if st.button(
            "🔐 " + ("ಲಾಗಿನ್ (Sign In)" if is_kn else "Sign In (Existing Farmer)"),
            use_container_width=True,
            type="primary" if mode == "login" else "secondary",
            key="auth_mode_login_btn",
        ):
            st.session_state["farmer_auth_mode"] = "login"
            st.rerun()
    with col_reg:
        if st.button(
            "📲 " + ("ಹೊಸ ನೋಂದಣಿ (Register)" if is_kn else "Register (New Farmer)"),
            use_container_width=True,
            type="primary" if mode == "register" else "secondary",
            key="auth_mode_register_btn",
        ):
            st.session_state["farmer_auth_mode"] = "register"
            st.rerun()

    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)
    current_mode = st.session_state.get("farmer_auth_mode", "login")
    if current_mode == "reset_pin":
        _render_reset_pin_flow(is_kn)
    elif current_mode == "register":
        _render_register_step(is_kn)
    else:
        _render_login_step(is_kn)
