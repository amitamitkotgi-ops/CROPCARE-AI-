"""
CROPCARE AI — Screen 2: Home Dashboard (Main Farmer Home)
Displays:
  - Welcoming Hero Action Card ("Check Tomato Leaf Now")
  - 3 Farmer Summary Stat Tiles (My Tomato Plots, Recent Leaf Checks, Live Weather Disease Risk)
  - Real-data-only weather telemetry (never displays fake fallback temperatures or regional surveillance jargon)
  - Clickable Recent Leaf Checks cards with friendly plot names and zero raw database IDs
"""

import streamlit as st
from frontend.utils.api_client import client
from frontend.utils.formatting import (
    format_date,
    format_disease_name,
    format_severity,
    render_badge,
    render_empty_state,
    render_error_state,
    render_offline_state,
    render_page_header,
    render_stat_tile,
    t,
)
from frontend.utils.state import (
    get_active_plant_id,
    get_language,
    navigate_to,
    register_plant_friendly_labels,
    set_active_prediction_id,
)


def render_dashboard_view() -> None:
    """Renders the farmer-friendly Home Dashboard."""
    lang = get_language()
    is_kn = lang == "kn"

    # 1. Page Header
    farmer_name = (st.session_state.get("session_farmer_name") or "").strip()
    if farmer_name:
        title = (
            f"ನಮಸ್ಕಾರ, {farmer_name}! — ಕ್ರಾಪ್‌ಕೇರ್ ಎಐ ಮುಖಪುಟ"
            if is_kn
            else f"Welcome, {farmer_name}! — Farm Home Dashboard"
        )
    else:
        title = "ಕ್ರಾಪ್‌ಕೇರ್ ಎಐ — ರೈತರ ಮುಖಪುಟ" if is_kn else "CROPCARE AI — Farmer Home Dashboard"

    subtitle = (
        "ನಿಮ್ಮ ಟೊಮೇಟೊ ಬೆಳೆಯ ಆರೋಗ್ಯ, ಇಂದಿನ ನೈಜ ಹವಾಮಾನ ಅಪಾಯ ಮತ್ತು ಇತ್ತೀಚಿನ ಎಲೆ ಪರೀಕ್ಷೆಗಳ ಸರಳ ಅವಲೋಕನ"
        if is_kn
        else "Simple overview of your tomato plots, real-time weather disease risk, and recent leaf checks"
    )
    render_page_header(title, subtitle, badge_type="mode")

    # 2. Check Backend Connection & Fetch Live Data
    health_resp = client.check_health()
    if not health_resp["success"]:
        render_offline_state(lang)

    plants_resp = client.list_plants(limit=100)
    history_resp = client.get_history(limit=10)

    plants_data = plants_resp["data"].get("plants", []) if plants_resp["success"] and isinstance(plants_resp.get("data"), dict) else []
    friendly_map = register_plant_friendly_labels(plants_data, lang)
    plants_count = len(plants_data)

    history_list = history_resp["data"].get("records", []) if history_resp["success"] and isinstance(history_resp.get("data"), dict) else []
    total_checks = history_resp["data"].get("total", len(history_list)) if history_resp["success"] and isinstance(history_resp.get("data"), dict) else 0

    # 3. Hero Action Banner (Primary Farmer CTA)
    st.markdown(
        f"""
        <div class="ag-card ag-card-accent-forest">
          <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 1rem;">
            <div style="max-width: 680px;">
              <h3 style="color: var(--color-primary); margin: 0 0 0.35rem 0; font-size: 1.22rem;">
                🍅 {'ನಿಮ್ಮ ಟೊಮೇಟೊ ಎಲೆಯಲ್ಲಿ ಕಲೆ ಅಥವಾ ರೋಗದ ಲಕ್ಷಣ ಕಾಣುತ್ತಿದೆಯೇ?' if is_kn else 'See Spots or Blight on Your Tomato Leaves?'}
              </h3>
              <p style="color: var(--color-text-secondary); font-size: 0.92rem; margin: 0; line-height: 1.6;">
                {'ಒಂದು ಸ್ಪಷ್ಟವಾದ ಟೊಮೇಟೊ ಎಲೆಯ ಫೋಟೋವನ್ನು ಅಪ್‌ಲೋಡ್ ಮಾಡಿ 5 ಪ್ರಮುಖ ರೋಗಗಳನ್ನು ಪರೀಕ್ಷಿಸಿ ಮತ್ತು ಕೃಷಿ ವಿಶ್ವವಿದ್ಯಾಲಯದ (ICAR-IIHR / UAS) ಆರೈಕೆ ಸಲಹೆಗಳನ್ನು ಪಡೆಯಿರಿ.' if is_kn else 'Upload a clear close-up photo of one tomato leaf to check for 5 major conditions and get research-grounded care steps from ICAR-IIHR and UAS literature.'}
              </p>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    hero_c1, hero_c2, hero_c3 = st.columns(3)
    with hero_c1:
        if st.button("📷 " + ("ಈಗ ಎಲೆ ಫೋಟೋ ಪರೀಕ್ಷಿಸಿ" if is_kn else "Check Leaf Photo Now"), key="home_cta_detect", use_container_width=True, type="primary"):
            navigate_to("detection")
            st.rerun()
    with hero_c2:
        if st.button("🌱 " + ("ನನ್ನ ತೋಟ ಮತ್ತು ಬೆಳೆಗಳು" if is_kn else "View My Farm & Plots"), key="home_cta_farm", use_container_width=True, type="secondary"):
            navigate_to("plants")
            st.rerun()
    with hero_c3:
        if st.button("💬 " + ("ಕನ್ನಡ ಕೃಷಿ ಸಹಾಯಕರಿಗೆ ಕೇಳಿ" if is_kn else "Ask AI Agriculture Assistant"), key="home_cta_assistant", use_container_width=True, type="secondary"):
            navigate_to("assistant")
            st.rerun()

    st.markdown("<div style='height: 0.85rem;'></div>", unsafe_allow_html=True)

    # 4. Determine Real-Data-Only Weather Risk from Active/First Geotagged Plot
    risk_val = "ಅಲಭ್ಯ" if is_kn else "UNAVAILABLE"
    risk_sub = "ನೈಜ ಹವಾಮಾನ ದತ್ತಾಂಶ ಲಭ್ಯವಿಲ್ಲ" if is_kn else "Live weather data unavailable"

    active_pid = get_active_plant_id()
    target_plant = None
    if active_pid:
        target_plant = next(
            (
                p for p in plants_data
                if p.get("plant_id") == active_pid
                and p.get("location_consent")
                and (p.get("lat_approx") is not None or p.get("latitude") is not None)
            ),
            None,
        )
    if not target_plant:
        target_plant = next(
            (
                p for p in plants_data
                if p.get("location_consent")
                and (p.get("lat_approx") is not None or p.get("latitude") is not None)
            ),
            None,
        )

    if target_plant:
        t_pid = target_plant.get("plant_id")
        friendly_plot_name = friendly_map.get(t_pid, "ಟೊಮೇಟೊ ಪ್ಲಾಟ್" if is_kn else "Tomato Plot")
        risk_resp = client.get_plant_environmental_risk(t_pid, window_hours=24)
        if risk_resp["success"] and isinstance(risk_resp.get("data"), dict):
            r_data = risk_resp["data"]
            raw_risk = str(r_data.get("overall_risk_level", "Indeterminate")).upper()
            if is_kn:
                kn_risk_map = {
                    "LOW": "ಕಡಿಮೆ (LOW)",
                    "MODERATE": "ಮಧ್ಯಮ (MODERATE)",
                    "MEDIUM": "ಮಧ್ಯಮ (MEDIUM)",
                    "HIGH": "ತೀವ್ರ (HIGH)",
                    "INDETERMINATE": "ಅನಿರ್ದಿಷ್ಟ",
                }
                risk_val = kn_risk_map.get(raw_risk, raw_risk)
            else:
                risk_val = raw_risk
            risk_sub = f"📍 {friendly_plot_name} ({'24 ಗಂಟೆಗಳ ನೈಜ ಹವಾಮಾನ' if is_kn else 'Last 24h real weather'})"
        elif risk_resp.get("status_code") in (400, 404):
            risk_val = "ಸ್ಥಳ ಮಾಹಿತಿ ಅಗತ್ಯ" if is_kn else "LOCATION NEEDED"
            risk_sub = "ಹವಾಮಾನ ಒಪ್ಪಿಗೆ ಸಕ್ರಿಯಗೊಳಿಸಿ" if is_kn else "Enable weather location consent in My Farm"
        else:
            risk_val = "ಆಫ್‌ಲೈನ್" if is_kn else "OFFLINE"
            risk_sub = "ಹವಾಮಾನ ಸೇವೆ ಪ್ರಸ್ತುತ ಸಂಪರ್ಕದಲ್ಲಿಲ್ಲ" if is_kn else "Weather service currently unreachable"
    else:
        if plants_count == 0:
            risk_val = "ಪ್ಲಾಟ್ ಇಲ್ಲ" if is_kn else "NO PLOTS YET"
            risk_sub = "'ನನ್ನ ತೋಟ'ದಲ್ಲಿ ಬೆಳೆ ಸೇರಿಸಿ" if is_kn else "Add a tomato plot in My Farm"
        else:
            risk_val = "ಸ್ಥಳ ಆಫ್ ಆಗಿದೆ" if is_kn else "CONSENT OFF"
            risk_sub = "ಹವಾಮಾನಕ್ಕಾಗಿ ಸ್ಥಳ ಒಪ್ಪಿಗೆ ನೀಡಿ" if is_kn else "Enable location consent when adding a plot"

    # 5. Three Farmer Summary Stat Tiles (Zero Raw IDs, Zero Administrative Cluster Counts)
    kpi_col1, kpi_col2, kpi_col3 = st.columns(3)
    with kpi_col1:
        st.markdown(
            render_stat_tile(
                "ನನ್ನ ಟೊಮೇಟೊ ಪ್ಲಾಟ್‌ಗಳು" if is_kn else "My Tomato Plots",
                plants_count,
                "ನೋಂದಾಯಿತ ಸಕ್ರಿಯ ಬೆಳೆಗಳು" if is_kn else "Active tracked tomato crops",
            ),
            unsafe_allow_html=True,
        )
    with kpi_col2:
        st.markdown(
            render_stat_tile(
                "ಇತ್ತೀಚಿನ ಎಲೆ ಪರೀಕ್ಷೆಗಳು" if is_kn else "Recent Leaf Checks",
                total_checks,
                "ದಾಖಲಾದ ರೋಗನಿರ್ಣಯ ವರದಿಗಳು" if is_kn else "Saved leaf diagnosis reports",
            ),
            unsafe_allow_html=True,
        )
    with kpi_col3:
        st.markdown(
            render_stat_tile(
                "ಇಂದಿನ ಹವಾಮಾನ ರೋಗ ಅಪಾಯ" if is_kn else "Today's Weather Risk",
                risk_val,
                risk_sub,
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

    # 6. Recent Leaf Checks Feed (With Clickable "View Report" Buttons & Zero Raw UUIDs)
    hdr_c1, hdr_c2 = st.columns([3, 1])
    with hdr_c1:
        st.markdown(
            f"<h3 style='color: var(--color-primary); font-size: 1.15rem; margin-bottom: 0.5rem;'>"
            f"📋 {'ಇತ್ತೀಚಿನ ಎಲೆ ಪರೀಕ್ಷೆಯ ಫಲಿತಾಂಶಗಳು' if is_kn else 'Recent Leaf Check Results'}</h3>",
            unsafe_allow_html=True,
        )
    with hdr_c2:
        if len(history_list) > 0:
            if st.button("📋 " + ("ಎಲ್ಲಾ ಇತಿಹಾಸ ನೋಡಿ" if is_kn else "View All History"), key="dash_view_all_hist", use_container_width=True, type="secondary"):
                navigate_to("progression")
                st.rerun()

    if not history_resp["success"]:
        render_error_state(
            "ಪರೀಕ್ಷಾ ಇತಿಹಾಸ ಲೋಡ್ ಮಾಡಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ" if is_kn else "Could Not Load Recent Leaf Checks",
            history_resp["error"] or "Backend service is offline.",
        )
    elif len(history_list) == 0:
        render_empty_state(
            "ಇನ್ನೂ ಯಾವುದೇ ಎಲೆ ಪರೀಕ್ಷೆ ಮಾಡಿಲ್ಲ" if is_kn else "No Leaf Checks Recorded Yet",
            "ನಿಮ್ಮ ಮೊದಲ ಟೊಮೇಟೊ ಎಲೆಯ ಫೋಟೋವನ್ನು ಅಪ್‌ಲೋಡ್ ಮಾಡಿ ರೋಗ ಪರೀಕ್ಷಿಸಲು ಕೆಳಗಿನ ಬಟನ್ ಒತ್ತಿ."
            if is_kn
            else "Upload your first tomato leaf photo to check for disease and receive care guidance.",
            icon="🍃",
        )
        if st.button("📷 " + ("ಮೊದಲ ಎಲೆ ಪರೀಕ್ಷೆ ಪ್ರಾರಂಭಿಸಿ" if is_kn else "Start First Leaf Check"), key="dash_empty_new_diag", type="primary"):
            navigate_to("detection")
            st.rerun()
    else:
        for idx, rec in enumerate(history_list[:5]):
            pred_id = rec.get("prediction_id", "")
            cls_name = rec.get("predicted_class") or rec.get("disease_class") or rec.get("class_name", "unknown")
            dt_str = format_date(rec.get("created_at"))
            sev = rec.get("severity_percentage")
            rec_plant_id = rec.get("plant_id")
            plot_label = friendly_map.get(rec_plant_id) if rec_plant_id else None

            ver_status = rec.get("verification_status", "UNVERIFIED")
            is_ver = ver_status == "EXPERT_VERIFIED" or rec.get("is_verified", False)

            provenance = render_badge(
                "verified" if is_ver else "prediction",
                t("status_verified", lang) if is_ver else t("status_prediction", lang),
            )
            dis_name = format_disease_name(cls_name, lang)
            sev_str = format_severity(sev, lang) if sev is not None else ("ಆರೋಗ್ಯಕರ / ಇಲ್ಲ" if is_kn else "None (Healthy)")
            plot_html = f" &nbsp;|&nbsp; 🌱 {plot_label}" if plot_label else ""

            card_col, btn_col = st.columns([4, 1])
            with card_col:
                st.markdown(
                    f"""
                    <div class="ag-card" style="padding: 0.95rem 1.2rem; margin-bottom: 0.65rem;">
                      <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.5rem;">
                        <div>
                          <strong style="color: var(--color-primary); font-size: 1rem;">🍃 {dis_name}</strong>
                          <div style="font-size: 0.82rem; color: var(--color-text-secondary); margin-top: 0.25rem;">
                            📅 {dt_str} &nbsp;|&nbsp; 🔍 {'ಪ್ರಾಯೋಗಿಕ ಹಾನಿ:' if is_kn else 'Provisional Damage:'} <strong>{sev_str}</strong>{plot_html}
                          </div>
                        </div>
                        <div>{provenance}</div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with btn_col:
                st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)
                if st.button(
                    "📋 " + ("ವರದಿ ನೋಡಿ" if is_kn else "View Report"),
                    key=f"dash_open_rec_{idx}_{pred_id[:8]}",
                    use_container_width=True,
                    type="secondary",
                ):
                    set_active_prediction_id(pred_id)
                    st.session_state["detection_result"] = rec
                    navigate_to("diagnosis")
                    st.rerun()
