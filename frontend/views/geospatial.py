"""
CROPCARE AI — View 8: GeoDisease Intelligence (Regional Surveillance)
Spatial epidemiological surveillance with pydeck map, k-anonymity (k>=3), and expert audit.
"""

import pandas as pd
import pydeck as pdk
import streamlit as st
from frontend.utils.api_client import client
from frontend.utils.formatting import (
    render_badge,
    render_empty_state,
    render_page_header,
    render_stat_tile,
)
from frontend.utils.state import get_language, is_expert_authenticated, set_expert_auth


def render_geospatial_view() -> None:
    """Renders the GeoDisease Regional Surveillance page."""
    lang = get_language()
    is_kn = lang == "kn"

    # 1. Header
    title = "ಪ್ರಾದೇಶಿಕ ರೋಗ ಕಣ್ಗಾವಲು" if is_kn else "GeoDisease Regional Surveillance"
    subtitle = (
        "ರೈತರ ಗೌಪ್ಯತೆ ರಕ್ಷಿತ (k-anonymity, k>=3) ಪ್ರಾದೇಶಿಕ ರೋಗ ಕ್ಲಸ್ಟರ್‌ಗಳು ಮತ್ತು ತಜ್ಞರ ಪರಿಶೀಲನೆ"
        if is_kn
        else "Aggregated epidemiological surveillance enforcing k-anonymity (k>=3) with expert verification controls"
    )
    render_page_header(title, subtitle, badge_type="mode")

    # 2. Time Window Selector
    col_win, col_auth = st.columns([2, 1])
    with col_win:
        days = st.selectbox(
            "ಕಣ್ಗಾವಲು ಅವಧಿ (Lookback Window):" if is_kn else "Surveillance Lookback Window:",
            [7, 14, 30],
            index=1,
            format_func=lambda d: f"{d} {'ದಿನಗಳು' if is_kn else 'Days'}",
        )
    with col_auth:
        is_auth = is_expert_authenticated()
        auth_badge = render_badge("verified" if is_auth else "neutral", "OFFICER AUTHENTICATED" if is_auth else "VIEW-ONLY MODE")
        st.markdown(
            f"""
            <div style="padding-top: 1.7rem;">{auth_badge}</div>
            """,
            unsafe_allow_html=True,
        )

    # 3. Fetch Geospatial Summary & Reports
    summary_resp = client.get_geospatial_summary(days=days)
    reports_resp = client.get_geospatial_reports(days=days, limit=100)

    sum_data = summary_resp["data"] if summary_resp["success"] else {}
    clusters = reports_resp["data"].get("clusters", []) if reports_resp["success"] else []

    total_reports = sum_data.get("total_consented_reports", 0)
    total_clusters = sum_data.get("total_clusters", len(clusters))
    suppressed_cells = sum_data.get("suppressed_cells_count", 0)
    verification_rate = sum_data.get("expert_verification_rate", 0.0)

    # 4. KPI Summary Strip
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    with kpi1:
        st.markdown(
            render_stat_tile("ಒಪ್ಪಿಗೆ ನೀಡಿದ ವರದಿಗಳು" if is_kn else "Consented Reports", total_reports, "ಗೌಪ್ಯತೆ ಸಮ್ಮತಿಯೊಂದಿಗೆ" if is_kn else "Surveillance opt-ins"),
            unsafe_allow_html=True,
        )
    with kpi2:
        st.markdown(
            render_stat_tile("ಸಕ್ರಿಯ ಕ್ಲಸ್ಟರ್‌ಗಳು" if is_kn else "Active Clusters", total_clusters, "k-ಅನಾಮಧೇಯತೆ (k>=3)" if is_kn else "Qualifying k>=3 clusters"),
            unsafe_allow_html=True,
        )
    with kpi3:
        st.markdown(
            render_stat_tile("ರಕ್ಷಿತ ವಲಯಗಳು" if is_kn else "Suppressed Cells", suppressed_cells, "k<3 ಗೌಪ್ಯತೆ ತಡೆಹಿಡಿಯುವಿಕೆ" if is_kn else "<3 reports withheld"),
            unsafe_allow_html=True,
        )
    with kpi4:
        st.markdown(
            render_stat_tile("ಪರಿಶೀಲನಾ ದರ" if is_kn else "Verification Rate", f"{verification_rate*100:.0f}%", "ತಜ್ಞರ ದೃಢೀಕರಣ" if is_kn else "Pathologist reviewed"),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

    # 5. Interactive PyDeck Spatial Cluster Map
    st.markdown(
        f"<h3 style='color: var(--color-primary); font-size: 1.15rem; margin-bottom: 0.75rem;'>{'ಕರ್ನಾಟಕ ಪ್ರಾದೇಶಿಕ ರೋಗ ಕ್ಲಸ್ಟರ್ ನಕ್ಷೆ (PyDeck Spatial Cluster)' if is_kn else 'Karnataka Regional Cluster Map (PyDeck Visualizer)'}</h3>",
        unsafe_allow_html=True,
    )

    if len(clusters) == 0:
        # Default mock cluster center in Karnataka (Chikkaballapur/Kolar/Bengaluru) for illustration
        map_df = pd.DataFrame([
            {"lat": 13.12, "lon": 77.58, "hsi": "MEDIUM", "count": 4, "disease": "Early Blight"},
            {"lat": 13.34, "lon": 77.12, "hsi": "HIGH", "count": 6, "disease": "Late Blight"},
        ])
    else:
        map_records = []
        for c in clusters:
            map_records.append({
                "lat": c.get("cluster_lat", 13.12),
                "lon": c.get("cluster_lon", 77.58),
                "hsi": c.get("hsi_tier", "MEDIUM"),
                "count": c.get("distinct_plants_count", 3),
                "disease": c.get("primary_disease", "Tomato Pathology"),
            })
        map_df = pd.DataFrame(map_records)

    # Render PyDeck Scatterplot Layer
    layer = pdk.Layer(
        "ScatterplotLayer",
        map_df,
        get_position=["lon", "lat"],
        get_color="[200, 30, 0, 160]",
        get_radius=2500,
        pickable=True,
    )
    view_state = pdk.ViewState(latitude=13.15, longitude=77.55, zoom=9, pitch=0)

    st.pydeck_chart(
        pdk.Deck(
            layers=[layer],
            initial_view_state=view_state,
            tooltip={"text": "Regional Cluster: {disease}\nContributing Plants: {count}\nHSI Tier: {hsi}"},
        )
    )

    # 6. Privacy & Expert Verification Section
    exp_col1, exp_col2 = st.columns([1, 1])

    with exp_col1:
        st.markdown(
            f"""
            <div class="ag-card" style="height: 100%;">
              <div class="ag-card-header">
                🛡️ {'k-ಅನಾಮಧೇಯತೆ ಗೌಪ್ಯತೆ ಖಾತರಿ' if is_kn else 'k-Anonymity Privacy Guarantee'}
              </div>
              <p style="font-size: 0.85rem; color: var(--color-text-secondary); line-height: 1.6;">
                {'ರೈತರ ಸ್ಥಳ ಗೌಪ್ಯತೆಯನ್ನು ರಕ್ಷಿಸಲು ಎಲ್ಲಾ ಜಿಪಿಎಸ್ ನಿರ್ದೇಶಾಂಕಗಳನ್ನು 0.01 ಡಿಗ್ರಿಗಳಿಗೆ (~1.1 ಕಿ.ಮೀ ಗ್ರಿಡ್) ಕತ್ತರಿಸಲಾಗುತ್ತದೆ. ಕನಿಷ್ಠ 3 ಸಸ್ಯಗಳಿಗಿಂತ ಕಡಿಮೆ ದಾಖಲೆಗಳಿರುವ ಪ್ರದೇಶಗಳನ್ನು ನಕ್ಷೆಯಿಂದ ಸಂಪೂರ್ಣವಾಗಿ ತಡೆಹಿಡಿಯಲಾಗುತ್ತದೆ.' if is_kn else 'To protect farmer field boundaries, coordinates are truncated to 0.01° (~1.1 km grid cells). Geographic cells with fewer than 3 contributing plants are strictly withheld from spatial outputs.'}
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with exp_col2:
        with st.expander("🔐 " + ("ಕೃಷಿ ತಜ್ಞರ ಲಾಗಿನ್ ಮತ್ತು ಪರಿಶೀಲನೆ" if is_kn else "Extension Officer Verification Access")):
            if is_expert_authenticated():
                st.success("ಅಧಿಕಾರಿ ಪರಿಶೀಲನೆ ಸಕ್ರಿಯವಾಗಿದೆ (Session Active)" if is_kn else "Officer Session Authenticated")
                if st.button("ಲಾಗ್‌ಔಟ್ (Logout)", use_container_width=True):
                    set_expert_auth(None)
                    st.rerun()
            else:
                with st.form("officer_login", clear_on_submit=True):
                    u = st.text_input(
                        "ಬಳಕೆದಾರ ಹೆಸರು (Username)" if is_kn else "Officer Username",
                        value="",
                        placeholder="Enter authorized username",
                    )
                    p = st.text_input(
                        "ಪಾಸ್‌ವರ್ಡ್ (Password)" if is_kn else "Password",
                        type="password",
                        value="",
                        placeholder="Enter password",
                    )
                    sub_auth = st.form_submit_button("ಲಾಗಿನ್ (Authenticate)", use_container_width=True)
                    if sub_auth:
                        res = client.expert_login(u, p)
                        if res["success"]:
                            tok = res["data"].get("access_token")
                            set_expert_auth(tok, {"username": u})
                            st.success("ಯಶಸ್ವಿಯಾಗಿ ಲಾಗಿನ್ ಆಗಿದೆ!" if is_kn else "Authenticated successfully!")
                            st.rerun()
                        else:
                            st.error(res["error"])

