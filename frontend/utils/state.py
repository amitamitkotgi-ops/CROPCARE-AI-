"""
CROPCARE AI — Session State Management (Phase 11.4 Stage 1 Foundation)
Centralized session state initialization, navigation helpers, friendly crop name mapping,
and state accessors.
"""

from typing import Any, Dict, List, Optional
import streamlit as st


# Six Approved Main Farmer Navigation Items:
#   Home, Detect Disease, My Farm, History, AI Assistant, Profile
FARMER_MAIN_NAV: List[str] = [
    "dashboard",      # 1. Home (Main Farmer Home Dashboard)
    "detection",      # 2. Detect Disease
    "plants",         # 3. My Farm
    "progression",    # 4. History (History & Plant Health)
    "assistant",      # 5. AI Assistant (AI Agriculture Assistant & Guides)
    "profile",        # 6. Profile (Profile, Settings & Onboarding)
]

# Complete Registry of All Valid Route Identifiers
# Preserves all 10 existing route keys for full backward-compatibility
# while adding 'welcome' and 'profile' for the 8-screen architecture.
PAGES: List[str] = [
    "home",           # Screen 1 / Legacy Home alias (Welcome & Onboarding)
    "welcome",        # Screen 1: Welcome and Registration (Session Onboarding)
    "dashboard",      # Screen 2: Home Dashboard
    "detection",      # Screen 3: Detect Disease
    "diagnosis",      # Screen 4: Diagnosis Result
    "plants",         # Screen 5: My Farm
    "progression",    # Screen 6: History and Plant Health
    "environmental",  # Sub-route / Legacy Environmental Risk view
    "geospatial",     # Separated Extension Officer / Expert Portal
    "assistant",      # Screen 7: AI Agriculture Assistant
    "library",        # Sub-route / Legacy Agricultural Library view
    "profile",        # Screen 8: Profile and Settings
]


def init_session_state() -> None:
    """
    Initializes all required session state variables with clean defaults.
    Safe to call on every rerun.
    """
    defaults: Dict[str, Any] = {
        "language": "en",                      # "en" or "kn"
        "current_page": "home",                # default page
        "active_plant_id": None,               # currently selected plant
        "active_prediction_id": None,          # currently viewed diagnostic record
        "plant_friendly_labels": {},           # Maps raw plant_id -> friendly display name
        "expert_token": None,                  # Bearer token for expert role
        "expert_user": None,                   # Expert user details
        "farmer_token": None,                  # Bearer api_access token for farmer (session memory only)
        "farmer_user": None,                   # Non-sensitive farmer profile metadata
        "farmer_auth_mode": "login",           # login | register
        "profile_edit_mode": False,            # True when editing farmer profile
        "farm_onboarding_skipped": False,      # True when farmer skips optional farm location setup
        "farm_gps_permission_granted": False,  # Explicit opt-in before requesting/entering GPS
        "auth_notice": None,                   # Safe bilingual session/auth notice
        "farmer_auth_step": "register",        # register | verify_otp | set_pin | authenticated
        "reg_challenge_id": None,              # Active OTP challenge UUID
        "reg_purpose": None,                   # REGISTER
        "reg_expires_in": 0,                   # Backend-reported OTP TTL seconds
        "reg_cooldown_seconds": 0,             # Backend-reported resend cooldown seconds
        "reg_delivery_status": None,           # Backend-reported SMS delivery status
        "reg_pending_name": "",                # Pending display name during registration
        "reg_pending_lang": "kn",              # Pending preferred language ('en' or 'kn')
        "reg_pin_setup_token": None,           # Short-lived pin_setup JWT (cleared after set-pin)
        "reset_auth_step": "request_otp",      # request_otp | verify_otp | confirm_pin
        "reset_challenge_id": None,            # Active RESET_PIN OTP challenge UUID
        "reset_purpose": None,                 # RESET_PIN
        "reset_expires_in": 0,                 # Backend-reported reset OTP TTL seconds
        "reset_cooldown_seconds": 0,           # Backend-reported reset resend cooldown seconds
        "reset_delivery_status": None,         # Backend-reported reset SMS status
        "reset_pin_token": None,               # Short-lived pin_reset JWT (cleared after confirm)
        "backend_online": False,               # Cache of health status
        "backend_model_loaded": False,         # Model state
        "chat_messages": [],                   # Chat history for RAG assistant
        "detection_result": None,              # Temporary store of latest prediction
        "ui_notifications": [],                # In-app toasts/alerts
        # Ephemeral session-only farmer preferences (explicitly not persisted to backend DB yet)
        "session_farmer_name": "",
        "session_farm_note": "",
        "onboarding_dismissed": False,
    }

    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def get_language() -> str:
    """Returns current active language code ('en' or 'kn')."""
    return st.session_state.get("language", "en")


def set_language(lang: str) -> None:
    """Sets language ('en' or 'kn')."""
    if lang in ["en", "kn"]:
        st.session_state["language"] = lang


def get_current_page() -> str:
    """Returns current page identifier."""
    return st.session_state.get("current_page", "home")


def navigate_to(page: str, **kwargs: Any) -> None:
    """
    Transitions to another page, updating state and optional params.
    """
    if page in PAGES:
        st.session_state["current_page"] = page
        for k, v in kwargs.items():
            st.session_state[k] = v


def get_active_plant_id() -> Optional[str]:
    """Returns currently selected plant ID or None."""
    return st.session_state.get("active_plant_id")


def set_active_plant_id(plant_id: Optional[str], friendly_label: Optional[str] = None) -> None:
    """Sets active plant ID and optionally caches its friendly display label."""
    st.session_state["active_plant_id"] = plant_id
    if plant_id and friendly_label:
        labels = dict(st.session_state.get("plant_friendly_labels") or {})
        labels[plant_id] = friendly_label
        st.session_state["plant_friendly_labels"] = labels


def register_plant_friendly_labels(plants: List[Dict[str, Any]], lang: str = "en") -> Dict[str, str]:
    """
    Builds and caches human-friendly crop/plot names for a list of plant records
    so raw database IDs (like PLANT-52F21C8A) are never exposed to farmers.
    """
    is_kn = lang == "kn"
    labels: Dict[str, str] = dict(st.session_state.get("plant_friendly_labels") or {})
    for idx, p in enumerate(plants, start=1):
        pid = p.get("plant_id")
        if not pid:
            continue
        loc = (p.get("location_tag") or p.get("field_plot_id") or "").strip()
        cult = (p.get("cultivar") or ("ಟೊಮೇಟೊ" if is_kn else "Tomato")).strip()
        if loc:
            labels[pid] = f"{loc} — {cult}"
        else:
            plot_word = "ಟೊಮೇಟೊ ಬೆಳೆ" if is_kn else "Tomato Plot"
            labels[pid] = f"{plot_word} #{idx} ({cult})"
    st.session_state["plant_friendly_labels"] = labels
    return labels


def get_active_plant_friendly_name(lang: Optional[str] = None) -> Optional[str]:
    """
    Returns a human-friendly name for the active plant without exposing raw PLANT-XXXX IDs.
    """
    pid = get_active_plant_id()
    if not pid:
        return None
    cur_lang = lang or get_language()
    labels = st.session_state.get("plant_friendly_labels") or {}
    if pid in labels:
        return labels[pid]
    return "ಆಯ್ಕೆಮಾಡಿದ ಟೊಮೇಟೊ ಬೆಳೆ" if cur_lang == "kn" else "Selected Tomato Plot"


def get_active_prediction_id() -> Optional[str]:
    """Returns currently active prediction ID."""
    return st.session_state.get("active_prediction_id")


def set_active_prediction_id(prediction_id: Optional[str]) -> None:
    """Sets active prediction ID."""
    st.session_state["active_prediction_id"] = prediction_id


def is_expert_authenticated() -> bool:
    """Checks if valid expert Bearer token is present in session."""
    return bool(st.session_state.get("expert_token"))


def set_expert_auth(token: Optional[str], user_data: Optional[Dict[str, Any]] = None) -> None:
    """Updates expert authentication state."""
    st.session_state["expert_token"] = token
    st.session_state["expert_user"] = user_data


def clear_expert_auth() -> None:
    """Clears expert authentication state."""
    st.session_state["expert_token"] = None
    st.session_state["expert_user"] = None


def is_farmer_authenticated() -> bool:
    """Checks if a farmer api_access Bearer token is present in session memory."""
    return bool(st.session_state.get("farmer_token"))


def clear_registration_flow() -> None:
    """Clears transient registration & OTP flow state (never stores PINs or OTPs)."""
    st.session_state["reg_challenge_id"] = None
    st.session_state["reg_purpose"] = None
    st.session_state["reg_expires_in"] = 0
    st.session_state["reg_cooldown_seconds"] = 0
    st.session_state["reg_delivery_status"] = None
    st.session_state["reg_pending_name"] = ""
    st.session_state["reg_pending_lang"] = "kn"
    st.session_state["reg_pin_setup_token"] = None
    if not is_farmer_authenticated():
        st.session_state["farmer_auth_step"] = "register"


def set_farmer_auth(token: Optional[str], user_data: Optional[Dict[str, Any]] = None) -> None:
    """Stores farmer session token and non-sensitive profile metadata in session memory."""
    st.session_state["farmer_token"] = token
    st.session_state["farmer_user"] = user_data
    if token:
        st.session_state["farmer_auth_step"] = "authenticated"
        if isinstance(user_data, dict):
            name = (user_data.get("display_name") or "").strip()
            if name:
                st.session_state["session_farmer_name"] = name
            pref_lang = user_data.get("preferred_language")
            if pref_lang in ("en", "kn"):
                st.session_state["language"] = pref_lang
    else:
        st.session_state["farmer_auth_step"] = "register"


def clear_pin_reset_flow() -> None:
    """Clears transient PIN reset & OTP flow state (never stores PINs or OTPs)."""
    st.session_state["reset_auth_step"] = "request_otp"
    st.session_state["reset_challenge_id"] = None
    st.session_state["reset_purpose"] = None
    st.session_state["reset_expires_in"] = 0
    st.session_state["reset_cooldown_seconds"] = 0
    st.session_state["reset_delivery_status"] = None
    st.session_state["reset_pin_token"] = None


def clear_farmer_auth() -> None:
    """Clears farmer authentication state and transient registration/reset flows."""
    st.session_state["farmer_token"] = None
    st.session_state["farmer_user"] = None
    st.session_state["session_farmer_name"] = ""
    st.session_state["farmer_auth_mode"] = "login"
    clear_registration_flow()
    clear_pin_reset_flow()


def handle_farmer_api_auth_error(resp: Optional[Dict[str, Any]], is_kn: bool = False) -> bool:
    """
    Safely clears authenticated farmer session on HTTP 401 (expired/invalid/revoked token)
    without exposing any token or secret values. Returns True if 401 was handled.
    """
    if isinstance(resp, dict) and resp.get("status_code") == 401:
        clear_farmer_auth()
        st.session_state["auth_notice"] = (
            "ನಿಮ್ಮ ಸೆಷನ್ ಅವಧಿ ಮುಗಿದಿದೆ ಅಥವಾ ರದ್ದಾಗಿದೆ. ದಯವಿಟ್ಟು ಮತ್ತೆ ಲಾಗಿನ್ ಮಾಡಿ."
            if is_kn
            else "Your session has expired or was revoked. Please sign in again."
        )
        return True
    return False
