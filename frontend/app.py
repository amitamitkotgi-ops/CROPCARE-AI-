"""
CROPCARE AI — Enterprise Agricultural Technology Platform
Main Streamlit Application Entry Point (Phase 11.4 Stage 1 — Shared Visual Foundation)
Implements:
  - Approved Theme Palette (Forest Green #1B4332, Olive Green #4F5D2F, Off White #FAFBF8, Charcoal #1F2421)
  - Six-Item Main Farmer Navigation (Home, Detect Disease, My Farm, History, AI Assistant, Profile)
  - Separated Extension Officer / Expert Portal outside the main farmer menu
  - Friendly active crop display (zero raw database IDs exposed to farmers)
  - Compact mobile bottom navigation bar
"""

import os
import sys
from pathlib import Path

# 0. Path Resolution & Package Shadowing Prevention
ROOT_DIR = str(Path(__file__).resolve().parent.parent)
FRONTEND_DIR = str(Path(__file__).resolve().parent)

if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
else:
    sys.path.remove(ROOT_DIR)
    sys.path.insert(0, ROOT_DIR)

while FRONTEND_DIR in sys.path:
    sys.path.remove(FRONTEND_DIR)
sys.path.append(FRONTEND_DIR)

import streamlit as st

# 1. Page Configuration (Must be first Streamlit call)
st.set_page_config(
    page_title="CROPCARE AI | Tomato Disease Detection & Advisory",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)


# 2. Inject Design System Stylesheet
def inject_custom_css() -> None:
    """Injects frontend/assets/style.css into Streamlit DOM."""
    css_path = os.path.join(os.path.dirname(__file__), "assets", "style.css")
    if os.path.exists(css_path):
        with open(css_path, "r", encoding="utf-8") as f:
            css_content = f.read()
        st.markdown(f"<style>{css_content}</style>", unsafe_allow_html=True)


inject_custom_css()

# 3. State & Formatting Imports
from frontend.utils.api_client import client as api_client
from frontend.utils.state import (
    get_active_plant_friendly_name,
    get_current_page,
    get_language,
    handle_farmer_api_auth_error,
    init_session_state,
    is_farmer_authenticated,
    navigate_to,
    set_language,
)
from frontend.utils.formatting import render_badge, render_footer, t

# Initialize session state defaults
init_session_state()

# 4. View Imports
from frontend.views.home import render_home_view
from frontend.views.dashboard import render_dashboard_view
from frontend.views.detection import render_detection_view
from frontend.views.diagnosis import render_diagnosis_view
from frontend.views.plants import render_plants_view
from frontend.views.progression import render_progression_view
from frontend.views.environmental import render_environmental_view
from frontend.views.geospatial import render_geospatial_view
from frontend.views.assistant import render_assistant_view
from frontend.views.library import render_library_view
from frontend.views.profile import render_profile_view

# Complete View Router Registry (Supports all 8 approved screens + sub-routes & separated Expert Portal)
VIEW_REGISTRY = {
    "home": render_home_view,               # Screen 1 / Legacy Home alias
    "welcome": render_home_view,            # Screen 1: Welcome & Onboarding
    "dashboard": render_dashboard_view,     # Screen 2: Home Dashboard (Main Farmer Home)
    "detection": render_detection_view,     # Screen 3: Detect Disease
    "diagnosis": render_diagnosis_view,     # Screen 4: Diagnosis Result
    "plants": render_plants_view,           # Screen 5: My Farm
    "progression": render_progression_view, # Screen 6: History & Plant Health
    "environmental": render_environmental_view,
    "geospatial": render_geospatial_view,   # Separated Extension Officer / Expert Portal
    "assistant": render_assistant_view,     # Screen 7: AI Agriculture Assistant
    "library": render_library_view,
    "profile": render_profile_view,         # Screen 8: Farmer Profile & Registration
}

PROTECTED_FARMER_ROUTES = {
    "dashboard",
    "detection",
    "diagnosis",
    "plants",
    "progression",
    "environmental",
    "assistant",
}


def resolve_view_for_route(route: str):
    """
    Resolves the active view callable for a route.
    Unauthenticated farmers are gated from protected farmer screens to the Login/Registration view.
    Expert Portal ('geospatial') keeps its own separate staff authentication.
    """
    if route in PROTECTED_FARMER_ROUTES and not is_farmer_authenticated():
        def _gated_profile():
            is_kn = get_language() == "kn"
            st.warning(
                "🔒 ಈ ವಿಭಾಗವನ್ನು ನೋಡಲು ದಯವಿಟ್ಟು ನಿಮ್ಮ ರೈತ ಖಾತೆಗೆ ಲಾಗಿನ್ ಮಾಡಿ."
                if is_kn
                else "🔒 Please sign in to your farmer account to access this screen."
            )
            render_profile_view()
        return _gated_profile
    return VIEW_REGISTRY.get(route, render_home_view)


def _get_six_farmer_nav_items(lang: str) -> list[tuple[str, str, set[str]]]:
    """
    Returns the 6 approved main farmer navigation items:
      (target_route, display_label, active_route_matches)
    """
    return [
        ("dashboard", "🏠 " + t("nav_home", lang), {"dashboard"}),
        ("detection", "📷 " + t("nav_detect", lang), {"detection", "diagnosis"}),
        ("plants", "🌱 " + t("nav_my_farm", lang), {"plants", "environmental"}),
        ("progression", "📋 " + t("nav_history", lang), {"progression"}),
        ("assistant", "💬 " + t("nav_assistant", lang), {"assistant", "library"}),
        ("profile", "👤 " + t("nav_profile", lang), {"profile", "home", "welcome"}),
    ]


# 5. Desktop Left Sidebar Navigation (Simple 6-Item Farmer Menu + Separated Expert Access)
def render_sidebar() -> None:
    """Renders the simple, farmer-friendly left sidebar navigation."""
    lang = get_language()
    is_kn = lang == "kn"

    with st.sidebar:
        # Branding Header
        st.markdown(
            f"""
            <div class="ag-sidebar-brand">
              <div class="ag-sidebar-title">
                🌿 {t('app_title', lang)}
              </div>
              <div class="ag-sidebar-subtitle">
                {t('app_subtitle', lang)}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Language Selector Toggle (English / ಕನ್ನಡ)
        lang_col1, lang_col2 = st.columns(2)
        with lang_col1:
            if st.button(
                "English",
                key="lang_toggle_en",
                use_container_width=True,
                type="primary" if lang == "en" else "secondary",
            ):
                set_language("en")
                if is_farmer_authenticated():
                    resp = api_client.update_farmer_profile(
                        st.session_state.get("farmer_token") or "",
                        preferred_language="en",
                    )
                    if resp.get("success") and isinstance(resp.get("data"), dict):
                        st.session_state["farmer_user"] = resp["data"]
                    else:
                        handle_farmer_api_auth_error(resp, is_kn=False)
                st.rerun()
        with lang_col2:
            if st.button(
                "ಕನ್ನಡ",
                key="lang_toggle_kn",
                use_container_width=True,
                type="primary" if lang == "kn" else "secondary",
            ):
                set_language("kn")
                if is_farmer_authenticated():
                    resp = api_client.update_farmer_profile(
                        st.session_state.get("farmer_token") or "",
                        preferred_language="kn",
                    )
                    if resp.get("success") and isinstance(resp.get("data"), dict):
                        st.session_state["farmer_user"] = resp["data"]
                    else:
                        handle_farmer_api_auth_error(resp, is_kn=True)
                st.rerun()

        # Friendly Active Crop Pill (Never exposes raw PLANT-XXXX database IDs)
        friendly_crop = get_active_plant_friendly_name(lang)
        if friendly_crop:
            st.markdown(
                f"""
                <div class="ag-active-crop-pill">
                  🌱 {'ಆಯ್ಕೆಮಾಡಿದ ಬೆಳೆ:' if is_kn else 'Selected Crop:'}<br>
                  <strong>{friendly_crop}</strong>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # Six Approved Main Farmer Navigation Items
        cur_page = get_current_page()
        st.markdown(
            f'<div class="ag-nav-cluster-label">{t("farmer_menu_header", lang)}</div>',
            unsafe_allow_html=True,
        )

        for route_key, label, active_set in _get_six_farmer_nav_items(lang):
            is_active = cur_page in active_set
            btn_type = "primary" if is_active else "secondary"
            if st.button(label, key=f"nav_farmer_{route_key}", use_container_width=True, type=btn_type):
                navigate_to(route_key)
                st.rerun()

        # Separated Administrative & Expert Section (Outside Main Farmer Navigation)
        st.markdown(
            f"""
            <div class="ag-sidebar-expert-divider">
              <div class="ag-nav-cluster-label" style="margin-top: 0;">
                {t("expert_section_label", lang)}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        is_expert_page = cur_page == "geospatial"
        if st.button(
            "🔐 " + t("nav_expert_portal", lang),
            key="nav_separated_expert",
            use_container_width=True,
            type="primary" if is_expert_page else "secondary",
        ):
            navigate_to("geospatial")
            st.rerun()


# 6. Compact Bottom Farmer Navigation Bar (Mobile-Friendly Quick Switcher)
def render_compact_bottom_navigation() -> None:
    """
    Renders a compact 6-item bottom navigation bar for smartphone/tablet field use
    so farmers can switch among the 6 main screens without opening the sidebar.
    """
    lang = get_language()
    is_kn = lang == "kn"
    cur_page = get_current_page()

    st.markdown(
        f"""
        <div class="ag-mobile-nav-header">
          {'📱 ಕ್ಷಿಪ್ರ ನ್ಯಾವಿಗೇಷನ್ (Quick Navigation)' if is_kn else '📱 Quick Farmer Navigation'}
        </div>
        """,
        unsafe_allow_html=True,
    )

    nav_items = _get_six_farmer_nav_items(lang)
    cols = st.columns(6)
    for idx, (route_key, label, active_set) in enumerate(nav_items):
        with cols[idx]:
            is_active = cur_page in active_set
            if st.button(
                label,
                key=f"bottom_nav_{route_key}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
            ):
                navigate_to(route_key)
                st.rerun()


render_sidebar()

# 7. Route & Render Active View
current_page = get_current_page()
view_func = resolve_view_for_route(current_page)
view_func()

# 8. Compact Bottom Farmer Navigation & Unified Institutional Footer
st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)
render_compact_bottom_navigation()
render_footer(get_language())
