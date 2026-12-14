"""
CROPCARE AI — View 1: Home / Landing Overview
Demonstrates institutional grounding, live system health, supported pathology, and primary CTAs.
"""

import streamlit as st
from frontend.utils.api_client import client
from frontend.utils.formatting import (
    DISEASE_NAMES,
    render_page_header,
    render_badge,
    t,
)
from frontend.utils.state import get_language, navigate_to


def render_home_view() -> None:
    """Renders the Home / Overview landing page."""
    lang = get_language()
    is_kn = lang == "kn"

    # 1. Page Header
    title = "ಕ್ರಾಪ್‌ಕೇರ್ ಎಐ — ಕೃಷಿ ರೋಗನಿರ್ಣಯ ವ್ಯವಸ್ಥೆ" if is_kn else "CROPCARE AI — Precision Pathology & Advisory"
    subtitle = (
        "ಕರ್ನಾಟಕದ ಟೊಮೇಟೊ ಬೆಳೆಗಾರರಿಗೆ ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆ ಆಧಾರಿತ ರೋಗನಿರ್ಣಯ ಮತ್ತು ಜ್ಞಾನ ಸಲಹಾ ವೇದಿಕೆ"
        if is_kn
        else "AI-Powered Foliar Pathology & Grounded Agricultural Intelligence for Karnataka Tomato Cultivation"
    )
    render_page_header(title, subtitle, badge_type="mode")

    # 2. Live System Status Bar
    health_resp = client.check_health()
    if health_resp["success"]:
        data = health_resp["data"]
        model_loaded = data.get("model_loaded", False)
        status_text = "ಸಿಸ್ಟಮ್ ಸಕ್ರಿಯವಾಗಿದೆ (ಆನ್‌ಲೈನ್)" if is_kn else "System Operational (Online)"
        model_text = "MobileNetV3 ಮಾದರಿ ಲೋಡ್ ಆಗಿದೆ" if is_kn else "MobileNetV3 Loaded (5 Classes)"
        badge_html = f"{render_badge('verified', status_text)} &nbsp; {render_badge('mode', model_text)}"
    else:
        status_text = "ಸ್ಥಳೀಯ ಸರ್ವರ್ ಆಫ್‌ಲೈನ್‌ನಲ್ಲಿದೆ" if is_kn else "Local Backend Offline (FastAPI 8000)"
        badge_html = render_badge("prediction", status_text)

    st.markdown(
        f"""
        <div style="background: #FFFFFF; border: 1px solid #CBD5E1; border-radius: 6px; padding: 0.6rem 1rem; margin-bottom: 1.5rem; display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 0.5rem;">
          <div style="font-size: 0.8rem; font-weight: 600; color: #525A54;">
            {'ಸಿಸ್ಟಮ್ ಸ್ಥಿತಿ' if is_kn else 'Operational Status'}:
          </div>
          <div>{badge_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 3. Hero Action Area
    col1, col2 = st.columns([3, 2])
    with col1:
        st.markdown(
            f"""
            <div class="ag-card" style="height: 100%;">
              <h3 style="color: var(--color-primary); margin-top: 0;">
                {'ನಿಮ್ಮ ಟೊಮೇಟೊ ಎಲೆಯ ಫೋಟೋ ತೆಗೆದು ತಕ್ಷಣ ರೋಗನಿರ್ಣಯ ಮಾಡಿ' if is_kn else 'Diagnose Tomato Foliar Diseases in Seconds'}
              </h3>
              <p style="color: var(--color-text-secondary); font-size: 0.9rem; line-height: 1.6;">
                {'ಮೊಬೈಲ್‌ನಿಂದ ಸ್ಪಷ್ಟವಾದ ಎಲೆಯ ಛಾಯಾಚಿತ್ರವನ್ನು ಅಪ್‌ಲೋಡ್ ಮಾಡುವ ಮೂಲಕ 5 ಪ್ರಮುಖ ರೋಗಗಳನ್ನು ಪತ್ತೆಹಚ್ಚಿ, ಹಾನಿಯ ಪ್ರಾಯೋಗಿಕ ಅಂದಾಜು ಮತ್ತು ICAR-IIHR ಆಧಾರಿತ ಸಂಶೋಧನಾ ನಿರ್ವಹಣಾ ಮಾರ್ಗಸೂಚಿಗಳನ್ನು ಪಡೆಯಿರಿ.' if is_kn else 'Upload a clear leaf photograph to diagnose 5 major conditions, estimate provisional lesion severity, and receive research-grounded advisory guidelines based on ICAR-IIHR and CIBRC references (expert verification pending).'}
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        sub_col1, sub_col2 = st.columns(2)
        with sub_col1:
            if st.button("🌿 " + ("ರೋಗ ಪತ್ತೆಹಚ್ಚಿ" if is_kn else "Diagnose Leaf Now"), use_container_width=True):
                navigate_to("detection")
                st.rerun()
        with sub_col2:
            if st.button("📖 " + ("ಜ್ಞಾನ ಭಂಡಾರ ನೋಡಿ" if is_kn else "Browse Knowledge Library"), use_container_width=True, type="secondary"):
                navigate_to("library")
                st.rerun()

    with col2:
        st.markdown(
            f"""
            <div class="ag-card" style="height: 100%;">
              <div class="ag-card-header">
                {'ವೈಜ್ಞಾನಿಕ ತತ್ವಗಳು' if is_kn else 'Scientific Principles'}
              </div>
              <ul style="padding-left: 1.2rem; font-size: 0.85rem; color: var(--color-text-secondary); line-height: 1.7; margin: 0;">
                <li><strong>{'ಕಂಪ್ಯೂಟರ್ ವಿಷನ್:' if is_kn else 'Calibrated Vision:'}</strong> MobileNetV3 + Grad-CAM explainability</li>
                <li><strong>{'ಸಂಸ್ಥೆಯ ಜ್ಞಾನ:' if is_kn else 'Institutional RAG:'}</strong> ICAR-IIHR, UAS Dharwad & UAS Bangalore</li>
                <li><strong>{'ರೈತರ ಗೌಪ್ಯತೆ:' if is_kn else 'Farmer Privacy:'}</strong> k-anonymity (k>=3) & zero coordinate leakage</li>
                <li><strong>{'ಶಾಸನಬದ್ಧ ಸುರಕ್ಷತೆ:' if is_kn else 'Statutory Safety:'}</strong> CIBRC chemical standards & antibiotic bans</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # 4. Supported Disease Classes Grid
    st.markdown(
        f"<h3 style='color: var(--color-primary); font-size: 1.15rem; margin-bottom: 0.75rem;'>{'ಬೆಂಬಲಿತ 5 ಟೊಮೇಟೊ ರೋಗಗಳು' if is_kn else 'Supported Tomato Pathology Classifications'}</h3>",
        unsafe_allow_html=True,
    )

    cols = st.columns(5)
    for idx, (cls_key, cls_info) in enumerate(DISEASE_NAMES.items()):
        with cols[idx]:
            is_healthy = cls_key == "tomato_healthy"
            badge = render_badge("verified" if is_healthy else "prediction", "Optimal" if is_healthy else "Pathology")
            st.markdown(
                f"""
                <div class="ag-card" style="padding: 1rem; text-align: center; height: 100%;">
                  <div style="margin-bottom: 0.5rem;">{badge}</div>
                  <div style="font-weight: 700; font-size: 0.85rem; color: var(--color-primary); margin-bottom: 0.25rem;">
                    {cls_info.get(lang, cls_info['en'])}
                  </div>
                  <div style="font-size: 0.7rem; font-style: italic; color: var(--color-text-muted);">
                    {cls_info.get('latin', '')}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

