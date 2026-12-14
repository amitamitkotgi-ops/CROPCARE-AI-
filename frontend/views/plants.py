"""
CROPCARE AI — Screen 5: My Farm (Tomato Plots & Real-Data Weather Risk)
Features:
  - Tab 1: My Tomato Plots (Friendly plot/crop cards, Add New Tomato Plot form)
  - Tab 2: Live Farm Weather & Disease Risk (embeds render_farm_weather_section with real API data only)
  - Never exposes raw database IDs (like PLANT-EC02C43D) to farmers
  - Never writes directly to SQLite from the frontend (zero SessionLocal imports; uses POST /api/plants only)
  - Does not invent unverified Karnataka district/taluk centroid datasets
"""

from datetime import date
from typing import Optional, Tuple
import streamlit as st
from frontend.utils.api_client import client
from frontend.utils.formatting import (
    format_plant_display_name,
    render_badge,
    render_empty_state,
    render_error_state,
    render_page_header,
)
from frontend.utils.state import (
    get_language,
    handle_farmer_api_auth_error,
    is_farmer_authenticated,
    navigate_to,
    register_plant_friendly_labels,
    set_active_plant_id,
)
from frontend.views.environmental import render_farm_weather_section


def skip_farm_onboarding() -> None:
    """Marks optional farm location onboarding as skipped for this session."""
    st.session_state["farm_onboarding_skipped"] = True


def submit_farm_onboarding(
    farm_name: str,
    district: str = "",
    taluk: str = "",
    village: str = "",
    location_consent: bool = False,
    consent_weather_autofill: Optional[bool] = None,
    consent_aggregated_surveillance: Optional[bool] = None,
    lat_approx: Optional[float] = None,
    lon_approx: Optional[float] = None,
    gps_permission_granted: bool = False,
    is_kn: bool = False,
) -> Tuple[bool, str]:
    """
    Validates optional farm location onboarding inputs and submits POST /api/farms.
    Never attaches coordinates unless BOTH location_consent and gps_permission_granted are True.
    """
    cleaned_name = (farm_name or "").strip()
    if not cleaned_name or len(cleaned_name) > 100:
        return False, (
            "ದಯವಿಟ್ಟು 1 ರಿಂದ 100 ಅಕ್ಷರಗಳ ತೋಟದ ಹೆಸರನ್ನು ನಮೂದಿಸಿ."
            if is_kn
            else "Please enter a farm name between 1 and 100 characters."
        )

    c_dist = (district or "").strip() or None
    c_taluk = (taluk or "").strip() or None
    c_village = (village or "").strip() or None
    if c_taluk and not c_dist:
        return False, (
            "ತಾಲ್ಲೂಕು ನಮೂದಿಸುವಾಗ ದಯವಿಟ್ಟು ಜಿಲ್ಲೆಯನ್ನು ಸಹ ನಮೂದಿಸಿ."
            if is_kn
            else "Please enter a district when specifying a taluk."
        )

    payload: dict = {
        "farm_name": cleaned_name,
        "district": c_dist,
        "taluk": c_taluk,
        "village": c_village,
        "location_consent": bool(location_consent),
    }
    if consent_weather_autofill is not None:
        payload["consent_weather_autofill"] = bool(consent_weather_autofill)
    if consent_aggregated_surveillance is not None:
        payload["consent_aggregated_surveillance"] = bool(consent_aggregated_surveillance)
    if location_consent and gps_permission_granted and lat_approx is not None and lon_approx is not None:
        payload["lat_approx"] = float(lat_approx)
        payload["lon_approx"] = float(lon_approx)

    token = st.session_state.get("farmer_token") or ""
    resp = client.create_farm(token, payload)
    if resp.get("success"):
        st.session_state["farm_onboarding_skipped"] = False
        return True, ""

    if handle_farmer_api_auth_error(resp, is_kn=is_kn):
        return False, st.session_state.get("auth_notice") or "Session expired."
    return False, (
        resp.get("error")
        or ("ತೋಟವನ್ನು ಉಳಿಸಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ." if is_kn else "Unable to save farm details.")
    )


def revoke_or_update_farm_consent(
    farm_id: str,
    location_consent: Optional[bool] = None,
    consent_weather_autofill: Optional[bool] = None,
    consent_aggregated_surveillance: Optional[bool] = None,
    is_kn: bool = False,
) -> Tuple[bool, str]:
    """Calls PATCH /api/farms/{farm_id}/consent updating only explicitly supplied consent fields."""
    token = st.session_state.get("farmer_token") or ""
    resp = client.update_farm_consent(
        farmer_token=token,
        farm_id=farm_id,
        location_consent=location_consent,
        consent_weather_autofill=consent_weather_autofill,
        consent_aggregated_surveillance=consent_aggregated_surveillance,
        clear_coordinates_on_revoke=True,
    )
    if resp.get("success"):
        return True, ""
    if handle_farmer_api_auth_error(resp, is_kn=is_kn):
        return False, st.session_state.get("auth_notice") or "Session expired."
    return False, (
        resp.get("error")
        or ("ಒಪ್ಪಿಗೆಯನ್ನು ನವೀಕರಿಸಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ." if is_kn else "Unable to update consent setting.")
    )


def _render_farmer_farms_and_onboarding(is_kn: bool) -> None:
    """Renders authenticated farmer's saved farms & optional location onboarding."""
    if not is_farmer_authenticated():
        return

    token = st.session_state.get("farmer_token") or ""
    farms_resp = client.list_farms(token)
    if not farms_resp.get("success"):
        if handle_farmer_api_auth_error(farms_resp, is_kn=is_kn):
            st.rerun()
            return
        st.warning(farms_resp.get("error") or ("ತೋಟಗಳ ಮಾಹಿತಿ ಲೋಡ್ ಮಾಡಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ." if is_kn else "Could not load farms."))
        farms = []
    else:
        farms = (farms_resp.get("data") or {}).get("farms", [])

    st.markdown(
        f"<h3 style='color: var(--color-primary); font-size: 1.15rem; margin-bottom: 0.5rem;'>🏡 {'ನನ್ನ ನೋಂದಾಯಿತ ತೋಟಗಳು (My Registered Farms)' if is_kn else 'My Registered Farms'}</h3>",
        unsafe_allow_html=True,
    )

    for f in farms:
        fid = f.get("farm_id")
        loc_parts = [p for p in (f.get("village"), f.get("taluk"), f.get("district")) if p]
        loc_label = ", ".join(loc_parts) if loc_parts else ("ಸ್ಥಳ ನಮೂದಿಸಲಾಗಿಲ್ಲ" if is_kn else "Manual location not provided")
        has_gps = bool(f.get("has_approx_location"))
        loc_on = bool(f.get("location_consent"))
        wx_on = bool(f.get("consent_weather_autofill"))
        surv_on = bool(f.get("consent_aggregated_surveillance"))
        gps_text = (
            f"ಅಂದಾಜು GPS: {f.get('lat_approx')}, {f.get('lon_approx')} (~1.1 km)"
            if (is_kn and has_gps)
            else (f"Approx GPS: {f.get('lat_approx')}, {f.get('lon_approx')} (~1.1 km)" if has_gps else ("GPS ಸಂಗ್ರಹಿಸಲಾಗಿಲ್ಲ" if is_kn else "No GPS stored"))
        )
        loc_badge = render_badge(
            "verified" if loc_on else "neutral",
            ("ಸ್ಥಳ: ಸಕ್ರಿಯ" if is_kn else "LOCATION ON") if loc_on else ("ಸ್ಥಳ: ಆಫ್" if is_kn else "LOCATION OFF"),
        )
        wx_badge = render_badge(
            "verified" if wx_on else "neutral",
            ("ಹವಾಮಾನ: ಸಕ್ರಿಯ" if is_kn else "WEATHER ON") if wx_on else ("ಹವಾಮಾನ: ಆಫ್" if is_kn else "WEATHER OFF"),
        )
        surv_badge = render_badge(
            "verified" if surv_on else "neutral",
            ("ಕಣ್ಗಾವಲು: ಸಕ್ರಿಯ" if is_kn else "SURVEILLANCE ON") if surv_on else ("ಕಣ್ಗಾವಲು: ಆಫ್" if is_kn else "SURVEILLANCE OFF"),
        )
        st.markdown(
            f"""
            <div class="ag-card">
              <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:0.5rem;">
                <div>
                  <strong>{f.get('farm_name')}</strong><br>
                  <span style="font-size:0.85rem; color:var(--color-text-secondary);">📍 {loc_label} | 🛰️ {gps_text}</span>
                </div>
                <div style="display:flex; gap:0.35rem; flex-wrap:wrap;">{loc_badge} {wx_badge} {surv_badge}</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c_loc_btn, c_wx_btn, c_surv_btn = st.columns(3)
        with c_loc_btn:
            loc_lbl = (
                ("🚫 ಸ್ಥಳ ಒಪ್ಪಿಗೆ ರದ್ದು" if is_kn else "🚫 Revoke Location")
                if loc_on
                else ("📍 ಸ್ಥಳ ಒಪ್ಪಿಗೆ ನೀಡಿ" if is_kn else "📍 Enable Location")
            )
            if st.button(loc_lbl, key=f"toggle_loc_{fid}", use_container_width=True):
                ok_u, err_u = revoke_or_update_farm_consent(fid, location_consent=not loc_on, is_kn=is_kn)
                if ok_u:
                    st.rerun()
                else:
                    st.error(err_u)
        with c_wx_btn:
            wx_lbl = (
                ("☁️ ಹವಾಮಾನ ಆಫ್" if is_kn else "☁️ Disable Weather")
                if wx_on
                else ("☁️ ಹವಾಮಾನ ಒಪ್ಪಿಗೆ" if is_kn else "☁️ Enable Weather")
            )
            if st.button(wx_lbl, key=f"toggle_wx_{fid}", use_container_width=True):
                ok_u, err_u = revoke_or_update_farm_consent(fid, consent_weather_autofill=not wx_on, is_kn=is_kn)
                if ok_u:
                    st.rerun()
                else:
                    st.error(err_u)
        with c_surv_btn:
            surv_lbl = (
                ("🛡️ ಕಣ್ಗಾವಲು ಆಫ್" if is_kn else "🛡️ Disable Surveillance")
                if surv_on
                else ("🛡️ ಕಣ್ಗಾವಲು ಒಪ್ಪಿಗೆ" if is_kn else "🛡️ Enable Surveillance")
            )
            if st.button(surv_lbl, key=f"toggle_surv_{fid}", use_container_width=True):
                ok_u, err_u = revoke_or_update_farm_consent(fid, consent_aggregated_surveillance=not surv_on, is_kn=is_kn)
                if ok_u:
                    st.rerun()
                else:
                    st.error(err_u)

    skipped = bool(st.session_state.get("farm_onboarding_skipped", False))
    with st.expander(
        "➕ " + ("ಐಚ್ಛಿಕ ತೋಟ ಮತ್ತು ಸ್ಥಳ ಸೇರ್ಪಡೆ (Optional Farm Location Setup)" if is_kn else "Optional Farm & Location Setup"),
        expanded=(len(farms) == 0 and not skipped),
    ):
        st.info(
            "🔒 ಗೌಪ್ಯತೆ ಮಾಹಿತಿ: ಸ್ಥಳದ ಮಾಹಿತಿ ಸಂಪೂರ್ಣವಾಗಿ ಐಚ್ಛಿಕವಾಗಿದೆ. ಜಿಲ್ಲೆ/ತಾಲ್ಲೂಕು/ಗ್ರಾಮ ಕೈಯಾರೆ ನಮೂದಿಸಬಹುದು; ನಿಮ್ಮ ಸ್ಪಷ್ಟ ಅನುಮತಿಯಿಲ್ಲದೆ GPS ಸಂಗ್ರಹಿಸಲಾಗುವುದಿಲ್ಲ. ದುಂಡಾದ (~1.1 km) ನಿರ್ದೇಶಾಂಕಗಳು ಸಂಪೂರ್ಣ ಅನಾಮಧೇಯತೆಯನ್ನು ಖಾತರಿಪಡಿಸುವುದಿಲ್ಲ."
            if is_kn
            else "🔒 Privacy Notice: Farm location is completely optional and never required for disease detection. Manual District/Taluk/Village is separate from GPS, and GPS is never requested without your explicit permission. Note: rounded (~1.1 km) coordinates reduce precision but do not guarantee anonymity."
        )

        gps_perm = st.checkbox(
            "🛰️ ನಾನು ಅಂದಾಜು GPS ಸ್ಥಳವನ್ನು ಸೇರಿಸಲು ಸ್ಪಷ್ಟ ಅನುಮತಿ ನೀಡುತ್ತೇನೆ (ಐಚ್ಛಿಕ)"
            if is_kn
            else "🛰️ Grant explicit permission to enter approximate GPS location (Optional)",
            value=bool(st.session_state.get("farm_gps_permission_granted", False)),
            key="farm_gps_perm_checkbox",
        )
        st.session_state["farm_gps_permission_granted"] = gps_perm

        with st.form("optional_farm_onboarding_form"):
            f_name = st.text_input("ತೋಟದ ಹೆಸರು *" if is_kn else "Farm Name *", max_chars=100, placeholder="ಉದಾ: ಕಾವೇರಿ ತೋಟ" if is_kn else "e.g., Kaveri Tomato Farm")
            c1, c2, c3 = st.columns(3)
            with c1:
                f_dist = st.text_input("ಜಿಲ್ಲೆ (ಐಚ್ಛಿಕ)" if is_kn else "District (Optional)", max_chars=64)
            with c2:
                f_taluk = st.text_input("ತಾಲ್ಲೂಕು (ಐಚ್ಛಿಕ)" if is_kn else "Taluk (Optional)", max_chars=64)
            with c3:
                f_village = st.text_input("ಗ್ರಾಮ (ಐಚ್ಛಿಕ)" if is_kn else "Village (Optional)", max_chars=100)

            lat_val = None
            lon_val = None
            if gps_perm:
                g1, g2 = st.columns(2)
                with g1:
                    lat_val = st.number_input("ಅಂದಾಜು ಅಕ್ಷಾಂಶ (Latitude)", min_value=-90.0, max_value=90.0, value=13.12, format="%.2f")
                with g2:
                    lon_val = st.number_input("ಅಂದಾಜು ರೇಖಾಂಶ (Longitude)", min_value=-180.0, max_value=180.0, value=77.58, format="%.2f")

            consent_loc_chk = st.checkbox(
                "📍 ಅಂದಾಜು GPS ಸ್ಥಳ ಸಂಗ್ರಹಿಸಲು ನಾನು ಒಪ್ಪುತ್ತೇನೆ (ಐಚ್ಛಿಕ)"
                if is_kn
                else "📍 I consent to storing approximate farm GPS coordinates (Optional)"
            )
            consent_wx_chk = st.checkbox(
                "☁️ ಸ್ವಯಂಚಾಲಿತ ಹವಾಮಾನ ರೋಗ ಅಪಾಯ ಮಾಹಿತಿಗೆ ಒಪ್ಪುತ್ತೇನೆ (ಐಚ್ಛಿಕ)"
                if is_kn
                else "☁️ I consent to weather autofill using my consented farm location (Optional)"
            )
            consent_surv_chk = st.checkbox(
                "🛡️ ಅನಾಮಧೇಯ ಪ್ರಾದೇಶಿಕ ರೋಗ ಕಣ್ಗಾವಲಿಗೆ (k>=3) ಒಪ್ಪುತ್ತೇನೆ (ಐಚ್ಛಿಕ)"
                if is_kn
                else "🛡️ I consent to k-anonymous (k>=3) aggregated disease surveillance (Optional)"
            )
            b1, b2 = st.columns(2)
            with b1:
                save_farm = st.form_submit_button("💾 " + ("ತೋಟ ಉಳಿಸಿ" if is_kn else "Save Farm"), use_container_width=True, type="primary")
            with b2:
                skip_farm = st.form_submit_button("⏭️ " + ("ಸದ್ಯಕ್ಕೆ ಬಿಟ್ಟುಬಿಡಿ (Skip for now)" if is_kn else "Skip for now"), use_container_width=True)

        if skip_farm:
            skip_farm_onboarding()
            st.rerun()
        elif save_farm:
            ok_f, err_f = submit_farm_onboarding(
                farm_name=f_name,
                district=f_dist,
                taluk=f_taluk,
                village=f_village,
                location_consent=consent_loc_chk,
                consent_weather_autofill=consent_wx_chk,
                consent_aggregated_surveillance=consent_surv_chk,
                lat_approx=lat_val,
                lon_approx=lon_val,
                gps_permission_granted=gps_perm,
                is_kn=is_kn,
            )
            if ok_f:
                st.success("✅ ತೋಟವನ್ನು ಉಳಿಸಲಾಗಿದೆ." if is_kn else "✅ Farm saved successfully.")
                st.rerun()
            else:
                st.error(err_f)


def render_plants_view() -> None:
    """Renders Screen 5: My Farm (Tomato Plots & Live Weather Risk)."""
    lang = get_language()
    is_kn = lang == "kn"

    # 1. Page Header
    title = "ನನ್ನ ತೋಟ ಮತ್ತು ಟೊಮೇಟೊ ಬೆಳೆಗಳು" if is_kn else "My Farm & Tomato Plots"
    subtitle = (
        "ನಿಮ್ಮ ಟೊಮೇಟೊ ಪ್ಲಾಟ್‌ಗಳ ನಿರ್ವಹಣೆ, ತಳಿಯ ವಿವರಗಳು ಮತ್ತು ಸ್ಥಳೀಯ ಹವಾಮಾನ ರೋಗ ಮುನ್ಸೂಚನೆ"
        if is_kn
        else "Manage your tomato plots, varieties, planting dates, and real-time weather disease risk"
    )
    render_page_header(title, subtitle, badge_type="mode")

    # 2. Fetch Registered Tomato Plots via FastAPI (GET /api/plants)
    plants_resp = client.list_plants(limit=100)
    if not plants_resp["success"]:
        render_error_state(
            "ತೋಟದ ಮಾಹಿತಿ ಲೋಡ್ ಮಾಡಲು ಸಾಧ್ಯವಾಗಿಲ್ಲ" if is_kn else "Could Not Load Your Tomato Plots",
            plants_resp["error"] or "Backend service is offline.",
        )
        return

    plants = plants_resp["data"].get("plants", []) if isinstance(plants_resp.get("data"), dict) else []
    friendly_map = register_plant_friendly_labels(plants, lang)

    # 3. Two Clean Farmer Tabs: My Tomato Plots | Live Farm Weather & Risk
    tab_plots, tab_weather = st.tabs([
        "🌱 " + ("ನನ್ನ ಟೊಮೇಟೊ ಪ್ಲಾಟ್‌ಗಳು" if is_kn else "My Tomato Plots"),
        "☁️ " + ("ನೈಜ ಹವಾಮಾನ ಮತ್ತು ರೋಗ ಅಪಾಯ" if is_kn else "Live Weather & Disease Risk"),
    ])

    with tab_plots:
        _render_farmer_farms_and_onboarding(is_kn)

        # Add New Tomato Plot Form (Uses POST /api/plants; auto-generates backend ID silently)
        with st.expander(
            "➕ " + ("ಹೊಸ ಟೊಮೇಟೊ ಪ್ಲಾಟ್ / ಬೆಳೆ ಸೇರಿಸಿ" if is_kn else "Add a New Tomato Plot / Crop"),
            expanded=(len(plants) == 0),
        ):
            with st.form("register_plant_form"):
                col1, col2 = st.columns(2)
                with col1:
                    plot_name = st.text_input(
                        "ಪ್ಲಾಟ್ ಅಥವಾ ತೋಟದ ಹೆಸರು*" if is_kn else "Plot or Field Name*",
                        value="ಪಾಲಿಹೌಸ್ 1 (Polyhouse 1)" if is_kn else "Polyhouse 1 — North Block",
                        help="ಉದಾ: ಪಾಲಿಹೌಸ್ 1, ಕೊಳವೆಬಾವಿ ತೋಟ, ಉತ್ತರ ಪ್ಲಾಟ್" if is_kn else "Give your plot an easy name you recognize (e.g., Polyhouse 1, Borewell Plot).",
                    )
                    cultivar = st.selectbox(
                        "ಟೊಮೇಟೊ ತಳಿ (Tomato Variety)*" if is_kn else "Tomato Variety (Cultivar)*",
                        ["Arka Rakshak", "Arka Samrat", "Arka Vikas", "Pusa Ruby", "Sankranthi", "Shivam", "Other"],
                    )
                    planting_dt = st.date_input(
                        "ನಾಟಿ ಮಾಡಿದ ದಿನಾಂಕ*" if is_kn else "Planting / Transplanting Date*",
                        value=date.today(),
                    )

                with col2:
                    notes = st.text_input(
                        "ಬೇಸಾಯ ಮತ್ತು ನೀರಾವರಿ ಟಿಪ್ಪಣಿ" if is_kn else "Irrigation & Field Notes",
                        value="ಹನಿ ನೀರಾವರಿ, ಆಸರೆ ನೀಡಲಾಗಿದೆ" if is_kn else "Drip irrigated, staked",
                    )

                    loc_consent = st.checkbox(
                        "☁️ ಹವಾಮಾನ ರೋಗ ಮುನ್ಸೂಚನೆಗಾಗಿ ಸ್ಥಳ ಒಪ್ಪಿಗೆ ನೀಡಿ (~1.1 ಕಿ.ಮೀ ಅಂದಾಜು ಸ್ಥಳ ಮಾತ್ರ)"
                        if is_kn
                        else "☁️ Enable Location Consent for Live Weather Disease Alerts (Coarsened to ~1.1 km)",
                        value=False,
                    )
                    st.caption(
                        "ಸೂಚನೆ: ಹವಾಮಾನ ಮುನ್ಸೂಚನೆ ಬೇಕಾದರೆ ಮಾತ್ರ ಒಪ್ಪಿಗೆ ಆನ್ ಮಾಡಿ ಮತ್ತು ಕೆಳಗೆ ನಿಮ್ಮ ಅಂದಾಜು ಅಕ್ಷಾಂಶ/ರೇಖಾಂಶ ನಮೂದಿಸಿ."
                        if is_kn
                        else "Note: Coordinates are rounded to 2 decimal places (~1.1 km) by the server before storage."
                    )
                    loc_col1, loc_col2 = st.columns(2)
                    with loc_col1:
                        lat_val = st.number_input(
                            "ಅಂದಾಜು ಅಕ್ಷಾಂಶ (Latitude)" if is_kn else "Approx. Latitude (°N)",
                            min_value=8.0,
                            max_value=37.0,
                            value=13.12,
                            format="%.2f",
                        )
                    with loc_col2:
                        lon_val = st.number_input(
                            "ಅಂದಾಜು ರೇಖಾಂಶ (Longitude)" if is_kn else "Approx. Longitude (°E)",
                            min_value=68.0,
                            max_value=97.0,
                            value=77.58,
                            format="%.2f",
                        )

                submitted = st.form_submit_button(
                    "🌱 " + ("ಟೊಮೇಟೊ ಪ್ಲಾಟ್ ಉಳಿಸಿ" if is_kn else "Save Tomato Plot"),
                    use_container_width=True,
                )

                if submitted:
                    clean_plot = plot_name.strip() if plot_name and plot_name.strip() else ("ಟೊಮೇಟೊ ಪ್ಲಾಟ್" if is_kn else "Tomato Plot")
                    payload = {
                        "plant_id": None,  # Backend auto-generates unique ID so farmer never has to type one
                        "cultivar": cultivar,
                        "planting_date": str(planting_dt),
                        "location_tag": clean_plot,
                        "notes": notes.strip() if notes and notes.strip() else None,
                        "lat_approx": round(float(lat_val), 2) if loc_consent else None,
                        "lon_approx": round(float(lon_val), 2) if loc_consent else None,
                        "location_consent": bool(loc_consent),
                    }
                    res = client.create_plant(payload)
                    if res["success"]:
                        st.success(
                            f"'{clean_plot} ({cultivar})' ಯಶಸ್ವಿಯಾಗಿ ಸೇರಿಸಲಾಗಿದೆ!"
                            if is_kn
                            else f"'{clean_plot} ({cultivar})' saved to My Farm!"
                        )
                        st.rerun()
                    else:
                        render_error_state(
                            "ಪ್ಲಾಟ್ ಉಳಿಸಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ" if is_kn else "Could Not Save Plot",
                            str(res.get("error") or "Error communicating with backend."),
                        )

        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

        if len(plants) == 0:
            render_empty_state(
                "ಇನ್ನೂ ಯಾವುದೇ ಟೊಮೇಟೊ ಪ್ಲಾಟ್ ಸೇರಿಸಿಲ್ಲ" if is_kn else "No Tomato Plots Added Yet",
                "ನಿಮ್ಮ ಟೊಮೇಟೊ ಬೆಳೆಯ ಆರೋಗ್ಯ ಮತ್ತು ಹವಾಮಾನ ಅಪಾಯವನ್ನು ಟ್ರ್ಯಾಕ್ ಮಾಡಲು ಮೇಲಿನ ಫಾರ್ಮ್ ಬಳಸಿ ಮೊದಲ ಪ್ಲಾಟ್ ಸೇರಿಸಿ."
                if is_kn
                else "Use the form above to add your first tomato plot for ongoing leaf health and weather tracking.",
                icon="🌱",
            )
        else:
            st.markdown(
                f"<h3 style='color: var(--color-primary); font-size: 1.12rem; margin-bottom: 0.65rem;'>"
                f"🍅 {'ನನ್ನ ಸಕ್ರಿಯ ಟೊಮೇಟೊ ಪ್ಲಾಟ್‌ಗಳು' if is_kn else 'My Active Tomato Plots'} ({len(plants)})</h3>",
                unsafe_allow_html=True,
            )

            for idx, p in enumerate(plants, start=1):
                p_id = p.get("plant_id", "")
                friendly_title = friendly_map.get(p_id, format_plant_display_name(p, idx, lang))
                p_cult = p.get("cultivar", "Tomato")
                p_dt = p.get("planting_date") or "—"
                p_notes = p.get("notes") or ("ಹನಿ ನೀರಾವರಿ" if is_kn else "Standard cultivation")
                has_loc = bool(p.get("location_consent") and (p.get("lat_approx") is not None or p.get("latitude") is not None))

                loc_badge = render_badge(
                    "verified" if has_loc else "neutral",
                    ("☁️ ಹವಾಮಾನ ಒಪ್ಪಿಗೆ ಸಕ್ರಿಯ" if is_kn else "☁️ WEATHER ENABLED")
                    if has_loc
                    else ("ಹವಾಮಾನ ಒಪ್ಪಿಗೆ ಆಫ್" if is_kn else "WEATHER CONSENT OFF"),
                )

                col_info, col_actions = st.columns([3, 2])
                with col_info:
                    st.markdown(
                        f"""
                        <div class="ag-card" style="padding: 1rem 1.2rem; margin-bottom: 0.75rem;">
                          <div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 0.5rem;">
                            <div>
                              <strong style="color: var(--color-primary); font-size: 1.05rem;">🌱 {friendly_title}</strong>
                              <div style="font-size: 0.84rem; color: var(--color-text-secondary); margin-top: 0.3rem; line-height: 1.6;">
                                🍅 <strong>{'ತಳಿ:' if is_kn else 'Variety:'}</strong> {p_cult}
                                &nbsp;|&nbsp;
                                📅 <strong>{'ನಾಟಿ ದಿನಾಂಕ:' if is_kn else 'Planted:'}</strong> {p_dt}<br>
                                📝 {p_notes}
                              </div>
                            </div>
                            <div>{loc_badge}</div>
                          </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                with col_actions:
                    st.markdown("<div style='height: 0.35rem;'></div>", unsafe_allow_html=True)
                    b_col1, b_col2 = st.columns(2)
                    with b_col1:
                        if st.button(
                            "📷 " + ("ಎಲೆ ಪರೀಕ್ಷಿಸಿ" if is_kn else "Check Leaf"),
                            key=f"farm_check_leaf_{idx}",
                            use_container_width=True,
                            type="primary",
                        ):
                            set_active_plant_id(p_id, friendly_title)
                            navigate_to("detection")
                            st.rerun()
                    with b_col2:
                        if st.button(
                            "📋 " + ("ಆರೋಗ್ಯ ಇತಿಹಾಸ" if is_kn else "Health History"),
                            key=f"farm_view_prog_{idx}",
                            use_container_width=True,
                            type="secondary",
                        ):
                            set_active_plant_id(p_id, friendly_title)
                            navigate_to("progression")
                            st.rerun()

            # API Support Note (No direct SQLite writes from frontend)
            st.caption(
                "ℹ️ ಗಮನಿಸಿ: ಈಗಾಗಲೇ ನೋಂದಾಯಿಸಿದ ಪ್ಲಾಟ್‌ನ ಸ್ಥಳ ಒಪ್ಪಿಗೆಯನ್ನು ಬದಲಾಯಿಸಲು ಬ್ಯಾಕೆಂಡ್ PATCH API ಮುಂದಿನ ಹಂತದಲ್ಲಿ ಲಭ್ಯವಾಗಲಿದೆ."
                if is_kn
                else "ℹ️ Note: Updating coordinates or archiving an existing plot after creation requires the planned backend PATCH /api/plants/{id} endpoint and is not performed via direct database writes."
            )

    with tab_weather:
        render_farm_weather_section(plants, lang)
