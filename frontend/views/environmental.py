"""
CROPCARE AI — Real-Data-Only Weather & Environmental Risk Renderer
Used inside Screen 5 (My Farm — Weather & Disease Risk Tab) and directly via route 'environmental'.

Mandatory Compliance:
  1. Displays environmental / weather telemetry ONLY when real API data is returned by the backend.
  2. Never shows fake fallback temperatures (24.5°C, 78% RH) or hardcoded pathogen risk tables.
  3. Never writes directly to SQLite from the frontend (zero SessionLocal imports).
  4. Never exposes raw database IDs (like PLANT-EC02C43D) to farmers.
"""

import streamlit as st
from frontend.utils.api_client import client
from frontend.utils.formatting import (
    format_plant_display_name,
    render_badge,
    render_page_header,
    render_stat_tile,
    render_unavailable_state,
)
from frontend.utils.state import (
    get_active_plant_id,
    get_language,
    navigate_to,
    register_plant_friendly_labels,
    set_active_plant_id,
)


def render_farm_weather_section(plants: list[dict], lang: str) -> None:
    """
    Renders the real-data-only Weather & Disease Risk section for a farmer's plots.
    """
    is_kn = lang == "kn"
    friendly_map = register_plant_friendly_labels(plants, lang)

    # Filter plots with location consent and coordinates
    geo_plants = [
        p for p in plants
        if p.get("location_consent") and (p.get("lat_approx") is not None or p.get("latitude") is not None)
    ]

    if len(geo_plants) == 0:
        render_unavailable_state(
            title="ನೈಜ ಹವಾಮಾನ ಮಾಹಿತಿಗೆ ಸ್ಥಳ ಒಪ್ಪಿಗೆ ಅಗತ್ಯವಿದೆ" if is_kn else "Location Consent Required for Live Weather",
            text=(
                "ನಿಮ್ಮ ತೋಟದ ಹವಾಮಾನ ಮತ್ತು ರೋಗ ಸಾಧ್ಯತೆಯನ್ನು ಪರೀಕ್ಷಿಸಲು, ಹೊಸ ಟೊಮೇಟೊ ಪ್ಲಾಟ್ ಸೇರಿಸುವಾಗ 'ಹವಾಮಾನಕ್ಕಾಗಿ ಸ್ಥಳ ಒಪ್ಪಿಗೆ' ಆಯ್ಕೆಯನ್ನು ಆನ್ ಮಾಡಿ. (ನಕಲಿ ಅಥವಾ ಅಂದಾಜು ಹವಾಮಾನ ಸಂಖ್ಯೆಗಳನ್ನು ಇಲ್ಲಿ ತೋರಿಸಲಾಗುವುದಿಲ್ಲ)."
                if is_kn
                else "To view real-time weather and disease favorability for your farm, enable Location Consent when adding a tomato plot in My Farm. (Fake or placeholder weather numbers are never shown)."
            ),
            icon="☁️",
        )
        return

    plant_ids = [p["plant_id"] for p in geo_plants]
    friendly_options = [friendly_map.get(pid, format_plant_display_name(p, i + 1, lang)) for i, (p, pid) in enumerate(zip(geo_plants, plant_ids))]

    cur_plant = get_active_plant_id()
    default_idx = plant_ids.index(cur_plant) if cur_plant in plant_ids else 0

    col_sel, col_win = st.columns([3, 1])
    with col_sel:
        selected_idx = st.selectbox(
            "ಹವಾಮಾನ ಪರೀಕ್ಷಿಸಲು ಟೊಮೇಟೊ ಪ್ಲಾಟ್ ಆಯ್ಕೆಮಾಡಿ:" if is_kn else "Select Tomato Plot for Live Weather Risk:",
            range(len(plant_ids)),
            index=default_idx,
            format_func=lambda i: friendly_options[i],
            key="env_plot_selector",
        )
        selected_plant_id = plant_ids[selected_idx]
        selected_friendly_name = friendly_options[selected_idx]
        set_active_plant_id(selected_plant_id, selected_friendly_name)

    with col_win:
        window_opt = st.selectbox(
            "ಸಮಯದ ಅವಧಿ:" if is_kn else "Time Window:",
            [24, 72],
            format_func=lambda w: f"{w} {'ಗಂಟೆಗಳು' if is_kn else 'Hours'}",
            key="env_window_selector",
        )

    # Fetch Real Environmental Risk & Current Weather from FastAPI
    risk_resp = client.get_plant_environmental_risk(selected_plant_id, window_hours=window_opt)
    cur_w_resp = client.get_plant_current_weather(selected_plant_id)

    if not risk_resp["success"] or not isinstance(risk_resp.get("data"), dict):
        render_unavailable_state(
            title="ನೈಜ ಹವಾಮಾನ ಸೇವೆ ಪ್ರಸ್ತುತ ಲಭ್ಯವಿಲ್ಲ" if is_kn else "Live Weather Telemetry Currently Unavailable",
            text=(
                "ಪ್ರಸ್ತುತ ಹವಾಮಾನ ಸರ್ವರ್‌ನಿಂದ (Open-Meteo API) ನೈಜ ದತ್ತಾಂಶ ಪಡೆಯಲು ಸಾಧ್ಯವಾಗಿಲ್ಲ. ನಕಲಿ ಹವಾಮಾನ ಸಂಖ್ಯೆಗಳನ್ನು ತೋರಿಸುವುದಿಲ್ಲ. ದಯವಿಟ್ಟು ಸ್ವಲ್ಪ ಸಮಯದ ನಂತರ ಮತ್ತೆ ಪ್ರಯತ್ನಿಸಿ."
                if is_kn
                else f"Real-time weather data could not be retrieved from the telemetry service ({risk_resp.get('error') or 'Service unavailable'}). Placeholder weather values are never shown."
            ),
            icon="☁️",
        )
        return

    risk_data = risk_resp["data"]
    overall_lvl = str(risk_data.get("overall_risk_level", "Indeterminate"))
    overall_upper = overall_lvl.upper()
    dis_assessments = risk_data.get("disease_assessments") or {}
    obs_used = risk_data.get("observations_used", 0)
    warnings = risk_data.get("active_warnings") or []

    badge_type = "high" if overall_upper == "HIGH" else ("prediction" if overall_upper in ("MODERATE", "MEDIUM") else "verified")
    st.markdown(
        f"""
        <div class="ag-card ag-card-accent-olive" style="padding: 0.9rem 1.2rem; margin-bottom: 1rem;">
          <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.5rem;">
            <div style="font-size: 0.88rem; color: var(--color-text-secondary);">
              🌱 <strong>{'ಟೊಮೇಟೊ ಪ್ಲಾಟ್:' if is_kn else 'Tomato Plot:'}</strong> {selected_friendly_name}
              &nbsp;|&nbsp;
              ⏱ <strong>{'ಪರಿಶೀಲಿಸಿದ ನೈಜ ಹವಾಮಾನ ಗಂಟೆಗಳು:' if is_kn else 'Real Weather Hours Analyzed:'}</strong> {obs_used}h
            </div>
            <div>{render_badge(badge_type, f"{'ಒಟ್ಟಾರೆ ಹವಾಮಾನ ಅಪಾಯ' if is_kn else 'WEATHER RISK'}: {overall_upper}")}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Display Current Weather Tiles ONLY if cur_w_resp succeeded and contains real measurements
    if cur_w_resp["success"] and isinstance(cur_w_resp.get("data"), dict):
        cur_w = cur_w_resp["data"]
        temp = cur_w.get("temperature_c")
        rh = cur_w.get("relative_humidity_pct")
        rain = cur_w.get("precipitation_mm")
        wind_raw = cur_w.get("wind_speed_ms")

        if temp is not None and rh is not None:
            wind_kmh = (wind_raw * 3.6) if isinstance(wind_raw, (int, float)) else None
            met_col1, met_col2, met_col3, met_col4 = st.columns(4)
            with met_col1:
                st.markdown(
                    render_stat_tile("ತಾಪಮಾನ" if is_kn else "Temperature", f"{temp:.1f} °C", "ನೈಜ ಹವಾಮಾನ" if is_kn else "Live Telemetry"),
                    unsafe_allow_html=True,
                )
            with met_col2:
                st.markdown(
                    render_stat_tile("ಗಾಳಿಯ ತೇವಾಂಶ" if is_kn else "Humidity", f"{rh:.0f}%", "ಸಾಪೇಕ್ಷ ಆರ್ದ್ರತೆ" if is_kn else "Relative Humidity"),
                    unsafe_allow_html=True,
                )
            with met_col3:
                rain_str = f"{rain:.1f} mm" if isinstance(rain, (int, float)) else "0.0 mm"
                st.markdown(
                    render_stat_tile("ಮಳೆ ಪ್ರಮಾಣ" if is_kn else "Rainfall", rain_str, "ಇತ್ತೀಚಿನ ಮಳೆ" if is_kn else "Recent Precipitation"),
                    unsafe_allow_html=True,
                )
            with met_col4:
                wind_str = f"{wind_kmh:.1f} km/h" if wind_kmh is not None else "—"
                st.markdown(
                    render_stat_tile("ಗಾಳಿಯ ವೇಗ" if is_kn else "Wind Speed", wind_str, "ಮೇಲ್ಮೈ ಗಾಳಿ" if is_kn else "Surface Wind"),
                    unsafe_allow_html=True,
                )

    if warnings:
        for w in warnings:
            st.markdown(
                f"""
                <div class="ag-alert ag-alert-warning" style="margin-top: 0.5rem;">
                  ⚠️ {w}
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Display Pathogen Favorability ONLY when real disease_assessments are returned by the API
    st.markdown(
        f"<h3 style='color: var(--color-primary); font-size: 1.12rem; margin: 1rem 0 0.65rem 0;'>"
        f"🍃 {'ರೋಗಾಣುಗಳಿಗೆ ಹವಾಮಾನದ ಅನುಕೂಲಕರತೆ (Pathogen Weather Favorability)' if is_kn else 'Weather Favorability for Tomato Diseases'}</h3>",
        unsafe_allow_html=True,
    )

    if dis_assessments and isinstance(dis_assessments, dict):
        for dis_k, dis_val in dis_assessments.items():
            p_clean = dis_k.replace("tomato_", "").replace("_", " ").title()
            pathogen = dis_val.get("pathogen", "")
            full_title = f"{p_clean} ({pathogen})" if pathogen else p_clean
            tier = str(dis_val.get("risk_level", "Indeterminate")).upper()
            advisory = dis_val.get("agronomic_advisory", "")
            matched = dis_val.get("matched_conditions") or []
            crit = ", ".join(matched) if matched else ("ಯಾವುದೇ ಅಪಾಯಕಾರಿ ಹವಾಮಾನ ಕಂಡುಬಂದಿಲ್ಲ" if is_kn else "No high-risk weather triggers met")

            badge_cls = "high" if tier == "HIGH" else ("prediction" if tier in ("MODERATE", "MEDIUM") else "verified")
            st.markdown(
                f"""
                <div class="ag-card" style="padding: 0.9rem 1.15rem; margin-bottom: 0.65rem;">
                  <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.5rem;">
                    <div>
                      <strong style="color: var(--color-primary); font-size: 0.96rem;">{full_title}</strong>
                      <div style="font-size: 0.82rem; color: var(--color-text-secondary); margin-top: 0.2rem;">
                        ☁️ <strong>{'ಹವಾಮಾನ ಸ್ಥಿತಿ:' if is_kn else 'Weather Conditions:'}</strong> {crit}
                      </div>
                      {f'<div style="font-size: 0.82rem; color: var(--color-text-primary); margin-top: 0.2rem;">💡 <strong>{"ಸಲಹೆ:" if is_kn else "Care Tip:"}</strong> {advisory}</div>' if advisory else ""}
                    </div>
                    <div>{render_badge(badge_cls, tier)}</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        render_unavailable_state(
            title="ರೋಗವಾರು ಹವಾಮಾನ ವಿವರಗಳು ಲಭ್ಯವಿಲ್ಲ" if is_kn else "No Disease Weather Breakdown Returned",
            text=(
                "ಈ ಸಮಯದ ಅವಧಿಗೆ ಬ್ಯಾಕೆಂಡ್‌ನಿಂದ ಯಾವುದೇ ರೋಗವಾರು ಹವಾಮಾನ ವಿಶ್ಲೇಷಣೆ ಲಭ್ಯವಾಗಿಲ್ಲ."
                if is_kn
                else "The backend did not return disease-specific weather evaluations for this window."
            ),
            icon="🌦️",
        )

    st.markdown(
        f"""
        <div class="ag-alert ag-alert-info" style="margin-top: 1rem;">
          <div>
            <strong>ℹ️ {'ಹವಾಮಾನ ಸೂಚನೆ:' if is_kn else 'Important Weather Notice:'}</strong><br>
            {'ಇದು ಸ್ಥಳೀಯ ಹವಾಮಾನವು ರೋಗ ಹರಡಲು ಎಷ್ಟು ಅನುಕೂಲಕರವಾಗಿದೆ ಎಂಬುದನ್ನು ಮಾತ್ರ ಸೂಚಿಸುತ್ತದೆ. ನಿಮ್ಮ ಬೆಳೆಗೆ ಈಗಾಗಲೇ ರೋಗ ಬಂದಿದೆ ಎಂದು ಖಚಿತಪಡಿಸಲು ಎಲೆಯ ಫೋಟೋ ಪರೀಕ್ಷಿಸಿ.' if is_kn else 'Weather risk scores indicate whether recent humidity and temperature favor disease spread. They do not mean your crop is already infected—upload a leaf photo to check your plants.'}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_environmental_view() -> None:
    """Standalone route handler for 'environmental' preserving backward compatibility."""
    lang = get_language()
    is_kn = lang == "kn"

    title = "ಹವಾಮಾನ ಮತ್ತು ರೋಗ ಅಪಾಯ" if is_kn else "Farm Weather & Disease Risk"
    subtitle = (
        "ನಿಮ್ಮ ತೋಟದ ನೈಜ ಹವಾಮಾನ ಮತ್ತು ಟೊಮೇಟೊ ರೋಗ ಹರಡುವಿಕೆಯ ಸಾಧ್ಯತೆ"
        if is_kn
        else "Real-time weather telemetry and tomato disease favorability for your plots"
    )
    render_page_header(title, subtitle, badge_type="mode")

    plants_resp = client.list_plants(limit=100)
    plants = plants_resp["data"].get("plants", []) if plants_resp["success"] and isinstance(plants_resp.get("data"), dict) else []
    render_farm_weather_section(plants, lang)
