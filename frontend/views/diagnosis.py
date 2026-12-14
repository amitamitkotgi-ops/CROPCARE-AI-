"""
CROPCARE AI — Screen 4: Diagnosis Result
Displays:
  - Clear distinction between AI Prediction (Unverified) and Expert Verified results
  - Provisional severity meter and plain-language explanation that severity is a provisional estimate
  - Friendly plot name & date (zero raw database IDs or debug strings like 'Segmentation: PASSED')
  - 3-panel visual explanation in simple farmer words (Your Leaf Photo, Where AI Focused, Estimated Spot Area)
  - 3-tab care guidance grounded in ICAR-IIHR / UAS extension literature with KVK consultation notice
"""

import streamlit as st
from frontend.utils.api_client import client
from frontend.utils.formatting import (
    format_date,
    format_disease_name,
    format_severity,
    render_badge,
    render_empty_state,
    render_page_header,
    resolve_image_source,
    t,
)
from frontend.utils.state import (
    get_active_prediction_id,
    get_language,
    navigate_to,
    register_plant_friendly_labels,
)


def _severity_bar_color(percentage: float | None) -> str:
    if percentage is None:
        return "#1B4332"
    if percentage <= 10.0:
        return "#B45309"
    if percentage <= 30.0:
        return "#C2410C"
    return "#991B1B"


def render_diagnosis_view() -> None:
    """Renders Screen 4: Diagnosis Result in simple, farmer-friendly language."""
    lang = get_language()
    is_kn = lang == "kn"

    # 1. Top Back Bar & Page Header
    top_c1, top_c2 = st.columns([1, 4])
    with top_c1:
        if st.button("← " + ("ಹೊಸ ಎಲೆ ಪರೀಕ್ಷೆ" if is_kn else "Check Another Leaf"), key="diag_back_btn", use_container_width=True, type="secondary"):
            navigate_to("detection")
            st.rerun()

    title = "ರೋಗನಿರ್ಣಯ ಫಲಿತಾಂಶ ಮತ್ತು ಆರೈಕೆ ಸಲಹೆ" if is_kn else "Leaf Diagnosis Result & Care Guidance"
    subtitle = (
        "ಎಐ ಪರೀಕ್ಷೆಯ ಫಲಿತಾಂಶ, ಎಲೆ ಹಾನಿಯ ಪ್ರಾಯೋಗಿಕ ಅಂದಾಜು ಮತ್ತು ಕೃಷಿ ವಿಶ್ವವಿದ್ಯಾಲಯದ (ICAR/UAS) ನಿರ್ವಹಣಾ ಮಾರ್ಗಸೂಚಿಗಳು"
        if is_kn
        else "AI leaf check result, provisional leaf damage estimate, and ICAR/UAS extension care steps"
    )
    render_page_header(title, subtitle, badge_type="mode")

    # 2. Resolve Active Prediction Record
    pred_id = get_active_prediction_id()
    recent_result = st.session_state.get("detection_result")

    record = None
    if pred_id:
        rec_resp = client.get_diagnostic_record(pred_id)
        if rec_resp["success"] and isinstance(rec_resp.get("data"), dict):
            record = rec_resp["data"]

    if not record and isinstance(recent_result, dict):
        record = recent_result

    if not record:
        render_empty_state(
            "ಯಾವುದೇ ಎಲೆ ಪರೀಕ್ಷೆಯ ವರದಿ ಆಯ್ಕೆಯಾಗಿಲ್ಲ" if is_kn else "No Leaf Diagnosis Selected",
            "ದಯವಿಟ್ಟು 'ರೋಗ ಪತ್ತೆ' ಪುಟದಲ್ಲಿ ಟೊಮೇಟೊ ಎಲೆಯ ಫೋಟೋ ಅಪ್‌ಲೋಡ್ ಮಾಡಿ ಅಥವಾ 'ಇತಿಹಾಸ' ಪುಟದಿಂದ ಹಿಂದಿನ ವರದಿಯನ್ನು ಆಯ್ಕೆಮಾಡಿ."
            if is_kn
            else "Upload a tomato leaf photo on the Detect Disease screen or open a past check from History.",
            icon="🍃",
        )
        c1, c2 = st.columns(2)
        with c1:
            if st.button("📷 " + ("ಎಲೆ ಫೋಟೋ ಪರೀಕ್ಷಿಸಿ" if is_kn else "Check a Leaf Photo Now"), key="diag_empty_detect", use_container_width=True, type="primary"):
                navigate_to("detection")
                st.rerun()
        with c2:
            if st.button("📋 " + ("ಹಿಂದಿನ ಇತಿಹಾಸ ನೋಡಿ" if is_kn else "View Past History"), key="diag_empty_hist", use_container_width=True, type="secondary"):
                navigate_to("progression")
                st.rerun()
        return

    # Ensure friendly plant labels are loaded if record has a plant_id
    rec_plant_id = record.get("plant_id")
    friendly_map = st.session_state.get("plant_friendly_labels") or {}
    if rec_plant_id and rec_plant_id not in friendly_map:
        p_resp = client.list_plants(limit=100)
        if p_resp["success"] and isinstance(p_resp.get("data"), dict):
            friendly_map = register_plant_friendly_labels(p_resp["data"].get("plants", []), lang)
    friendly_plot_name = friendly_map.get(rec_plant_id) if rec_plant_id else None

    # 3. Extract Diagnostic Fields (Zero Raw IDs or CV Debug Strings)
    cls_name = (
        record.get("predicted_class")
        or record.get("disease_class")
        or record.get("class_name")
        or "unknown"
    )
    conf = record.get("confidence", 0.0)
    sev = record.get("severity_percentage")
    ver_status = record.get("verification_status", "UNVERIFIED")
    is_ver = ver_status == "EXPERT_VERIFIED" or record.get("is_verified", False)
    verified_by = record.get("verified_by")
    expert_notes = record.get("expert_notes")

    gradcam_path = record.get("gradcam_visualization") or record.get("gradcam_path")
    mask_path = record.get("severity_visualization") or record.get("severity_mask_path")
    img_path = record.get("leaf_image_path") or record.get("image_path")
    is_provisional = record.get("is_provisional_threshold", True)
    condition = record.get("condition", "")
    created_str = format_date(record.get("created_at"))

    dis_name = format_disease_name(cls_name, lang)
    is_healthy = cls_name == "tomato_healthy" or condition == "Healthy"
    sev_str = (
        ("ಆರೋಗ್ಯಕರ ಎಲೆ (ಹಾನಿ ಇಲ್ಲ)" if is_kn else "None (Healthy Leaf)")
        if is_healthy or sev is None
        else format_severity(sev, lang)
    )
    cond_display = t("condition_healthy", lang) if is_healthy else t("condition_diseased", lang)

    # Clear Provenance Badge: AI Prediction (Unverified) vs Expert Verified
    provenance_badge = render_badge(
        "verified" if is_ver else "prediction",
        t("status_verified", lang) if is_ver else t("status_prediction", lang),
    )

    bar_width = min(100.0, max(4.0, float(sev))) if (sev is not None and not is_healthy) else 0.0
    bar_color = _severity_bar_color(sev)
    plot_meta_html = (
        f" &nbsp;|&nbsp; 🌱 <strong>{'ಟೊಮೇಟೊ ಪ್ಲಾಟ್:' if is_kn else 'Tomato Plot:'}</strong> {friendly_plot_name}"
        if friendly_plot_name
        else ""
    )

    # 4. Primary Diagnosis Summary Card
    st.markdown(
        f"""
        <div class="ag-card ag-card-accent-forest">
          <div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 0.75rem;">
            <div>
              <span style="font-size: 0.76rem; text-transform: uppercase; font-weight: 700; color: var(--color-secondary); letter-spacing: 0.04em;">
                {'ರೋಗನಿರ್ಣಯ ಫಲಿತಾಂಶ' if is_kn else 'Leaf Check Result'}
              </span>
              <h2 style="color: var(--color-primary); margin: 0.25rem 0 0.35rem 0; font-size: 1.5rem;">🍃 {dis_name}</h2>
              <div style="font-size: 0.88rem; color: var(--color-text-secondary); line-height: 1.75;">
                🩺 <strong>{'ಬೆಳೆಯ ಸ್ಥಿತಿ:' if is_kn else 'Leaf Condition:'}</strong> {cond_display}
                &nbsp;|&nbsp;
                📅 <strong>{'ದಿನಾಂಕ:' if is_kn else 'Checked On:'}</strong> {created_str}{plot_meta_html}
              </div>
            </div>
            <div>{provenance_badge}</div>
          </div>

          <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 1rem; margin-top: 1rem; padding-top: 1rem; border-top: 1px solid var(--color-border);">
            <div style="background: #F8FAFC; border: 1px solid var(--color-border); border-radius: 8px; padding: 0.85rem 1rem;">
              <div style="font-size: 0.76rem; font-weight: 700; color: var(--color-secondary); text-transform: uppercase;">
                🎯 {t('confidence', lang)}
              </div>
              <div style="font-size: 1.35rem; font-weight: 700; color: var(--color-primary); margin-top: 0.2rem;">
                {conf*100:.1f}%
              </div>
              <div style="font-size: 0.78rem; color: var(--color-text-secondary); margin-top: 0.15rem;">
                {'ಕಂಪ್ಯೂಟರ್ ಮಾದರಿಯ ಹೊಂದಾಣಿಕೆ' if is_kn else 'Algorithmic visual match score'}
              </div>
            </div>
            <div style="background: #F8FAFC; border: 1px solid var(--color-border); border-radius: 8px; padding: 0.85rem 1rem;">
              <div style="font-size: 0.76rem; font-weight: 700; color: var(--color-secondary); text-transform: uppercase;">
                🔍 {t('severity', lang)}
              </div>
              <div style="font-size: 1.35rem; font-weight: 700; color: {bar_color}; margin-top: 0.2rem;">
                {sev_str}
              </div>
              <div class="ag-severity-meter">
                <div class="ag-severity-fill" style="width: {bar_width:.1f}%; background-color: {bar_color};"></div>
              </div>
              <div style="font-size: 0.78rem; color: var(--color-text-secondary);">
                {'ಪ್ರಾಯೋಗಿಕ ಕಂಪ್ಯೂಟರ್ ಅಂದಾಜು (Provisional)' if is_kn else 'Provisional surface area estimate'}
              </div>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 5. Clear Distinction: AI Unverified vs Expert Verified Banner + Provisional Severity Explanation
    if is_ver:
        st.markdown(
            f"""
            <div class="ag-alert ag-alert-info">
              <div>
                <strong>✅ {'ಕೃಷಿ ತಜ್ಞರಿಂದ ದೃಢೀಕರಿಸಲ್ಪಟ್ಟ ವರದಿ (Expert Verified Diagnosis)' if is_kn else 'Expert Verified Diagnosis'}</strong><br>
                <span>
                  {'ಈ ಎಲೆ ಪರೀಕ್ಷೆಯ ಫಲಿತಾಂಶವನ್ನು ಕೃಷಿ ತಜ್ಞರು ಪರಿಶೀಲಿಸಿ ದೃಢೀಕರಿಸಿದ್ದಾರೆ.' if is_kn else 'This diagnosis has been reviewed and verified by an agricultural specialist.'}
                  {f" ({verified_by})" if verified_by else ""}
                  {f"<br>📝 <em>{expert_notes}</em>" if expert_notes else ""}
                </span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f"""
            <div class="ag-alert ag-alert-warning">
              <div>
                <strong>⚠️ {'ಇದು ಎಐ ಅಂದಾಜು ಮಾತ್ರ — ಇನ್ನೂ ಕೃಷಿ ತಜ್ಞರಿಂದ ಪರಿಶೀಲಿಸಲ್ಪಟ್ಟಿಲ್ಲ (AI Prediction — Unverified)' if is_kn else 'AI Prediction (Not Yet Verified by an Agricultural Expert)'}</strong><br>
                <span>
                  {'ಈ ರೋಗನಿರ್ಣಯವನ್ನು ಎಐ ಕಂಪ್ಯೂಟರ್ ಮಾದರಿ ಸ್ವಯಂಚಾಲಿತವಾಗಿ ರಚಿಸಿದೆ. ಯಾವುದೇ ರಾಸಾಯನಿಕ ಸಿಂಪಡಣೆ ಮಾಡುವ ಮೊದಲು ನಿಮ್ಮ ಹತ್ತಿರದ ಕೃಷಿ ವಿಜ್ಞಾನ ಕೇಂದ್ರ (KVK) ಅಥವಾ ಕೃಷಿ ವಿಸ್ತರಣಾಧಿಕಾರಿಯೊಂದಿಗೆ ದೃಢೀಕರಿಸಿ.' if is_kn else 'This result was generated automatically by our AI vision model and has not yet been reviewed by an agronomist. Always confirm with your local Krishi Vigyan Kendra (KVK) or extension officer before applying treatments.'}
                </span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if is_provisional:
        st.markdown(
            f"""
            <div class="ag-alert ag-alert-info" style="margin-top: -0.35rem;">
              <div>
                {t("severity_provisional", lang)}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 6. Three-Panel Visual Explanation in Plain Farmer Words
    st.markdown(
        f"<h3 style='color: var(--color-primary); font-size: 1.15rem; margin: 1.25rem 0 0.75rem 0;'>"
        f"🔍 {t('explainability_triad', lang)}</h3>",
        unsafe_allow_html=True,
    )

    resolved_gradcam = resolve_image_source(gradcam_path)
    resolved_mask = resolve_image_source(mask_path)
    resolved_img = resolve_image_source(img_path)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            f"""
            <div class="ag-card" style="text-align: center; padding: 0.9rem;">
              <strong style="font-size: 0.88rem; color: var(--color-primary);">{t('original_leaf', lang)}</strong>
              <p style="font-size: 0.78rem; color: var(--color-text-secondary); margin: 0.25rem 0 0 0;">
                {'ನೀವು ಸಲ್ಲಿಸಿದ ಮೂಲ ಟೊಮೇಟೊ ಎಲೆ' if is_kn else 'The tomato leaf photo you uploaded'}
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if resolved_img:
            st.image(resolved_img, use_container_width=True)
        elif st.session_state.get("uploaded_image_bytes"):
            st.image(st.session_state["uploaded_image_bytes"], use_container_width=True)
        else:
            st.info(t("visualization_unavailable", lang))

    with col2:
        st.markdown(
            f"""
            <div class="ag-card" style="text-align: center; padding: 0.9rem;">
              <strong style="font-size: 0.88rem; color: var(--color-primary);">{t('gradcam_label', lang)}</strong>
              <p style="font-size: 0.78rem; color: var(--color-text-secondary); margin: 0.25rem 0 0 0;">
                {'ಕೆಂಪು/ಹಳದಿ ಬಣ್ಣವು ಎಐ ಗಮನಿಸಿದ ಕಲೆಗಳ ಭಾಗವನ್ನು ತೋರಿಸುತ್ತದೆ' if is_kn else 'Warm colors highlight the leaf areas the AI examined closely'}
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if resolved_gradcam:
            st.image(resolved_gradcam, use_container_width=True)
        else:
            st.info("ಗಮನ ನಕ್ಷೆ ಲಭ್ಯವಿಲ್ಲ" if is_kn else "AI focus map not available for this record")

    with col3:
        st.markdown(
            f"""
            <div class="ag-card" style="text-align: center; padding: 0.9rem;">
              <strong style="font-size: 0.88rem; color: var(--color-primary);">{t('severity_mask_label', lang)}</strong>
              <p style="font-size: 0.78rem; color: var(--color-text-secondary); margin: 0.25rem 0 0 0;">
                {'ರೋಗದಿಂದ ಹಾನಿಗೊಳಗಾದ ಎಲೆ ಭಾಗದ ಪ್ರಾಯೋಗಿಕ ಗುರುತು' if is_kn else 'Provisional computer estimate of damaged leaf tissue'}
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if resolved_mask:
            st.image(resolved_mask, use_container_width=True)
        else:
            st.info("ಹಾನಿ ಮಾಸ್ಕ್ ಲಭ್ಯವಿಲ್ಲ" if is_kn else "Spot area map not available for this record")

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # 7. Grounded Three-Step Care & Management Reference (ICAR-IIHR / UAS / CIBRC)
    st.markdown(
        f"<h3 style='color: var(--color-primary); font-size: 1.15rem; margin-bottom: 0.65rem;'>"
        f"🌱 {'ಕೃಷಿ ವಿಶ್ವವಿದ್ಯಾಲಯದ (ICAR-IIHR / UAS) ಉಲ್ಲೇಖಿತ ನಿರ್ವಹಣಾ ಕ್ರಮಗಳು' if is_kn else 'ICAR-IIHR & UAS Reference Care Guidelines'}</h3>",
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3 = st.tabs([
        "🌱 " + ("1. ತೋಟದ ಸ್ವಚ್ಛತೆ ಮತ್ತು ತಡೆಗಟ್ಟುವಿಕೆ" if is_kn else "1. Field Care & Prevention"),
        "🦠 " + ("2. ಜೈವಿಕ ನಿಯಂತ್ರಣ (Organic)" if is_kn else "2. Biological Care"),
        "📜 " + ("3. ನೋಂದಾಯಿತ ಶಿಲೀಂಧ್ರನಾಶಕ ಉಲ್ಲೇಖ (KVK ಸಲಹೆಯೊಂದಿಗೆ)" if is_kn else "3. CIBRC Reference & KVK Verification"),
    ])

    with tab1:
        st.markdown(
            f"""
            <div class="ag-card">
              <h4 style="color: var(--color-primary); margin-top: 0;">
                {'ತೋಟದ ಆರೈಕೆ ಮತ್ತು ರೋಗ ಹರಡುವಿಕೆ ತಡೆಯುವ ಕ್ರಮಗಳು' if is_kn else 'Cultural & Field Sanitation Steps'}
              </h4>
              <ul style="font-size: 0.9rem; color: var(--color-text-secondary); line-height: 1.75;">
                <li>{'ರೋಗಬಾಧಿತ ಕೆಳಭಾಗದ ಹಳೆಯ ಎಲೆಗಳನ್ನು ಕತ್ತರಿಸಿ ತೋಟದಿಂದ ಹೊರಗೆ ತೆಗೆದುಕೊಂಡು ಹೋಗಿ ಸುರಕ್ಷಿತವಾಗಿ ನಾಶಪಡಿಸಿ.' if is_kn else 'Prune heavily spotted lower leaves and remove them from the field to prevent spore spread.'}</li>
                <li>{'ಹನಿ ನೀರಾವರಿ (Drip Irrigation) ಬಳಸಿ; ಎಲೆಗಳ ಮೇಲೆ ನೀರು ಸಿಂಪಡಿಸುವುದನ್ನು ತಪ್ಪಿಸಿ.' if is_kn else 'Use drip irrigation at the root zone; avoid overhead watering that keeps leaves wet overnight.'}</li>
                <li>{'ಗಾಳಿ ಮತ್ತು ಬಿಸಿಲು ಸರಾಗವಾಗಿ ಆಡಲು ಗಿಡಗಳಿಗೆ ಸರಿಯಾದ ಆಸರೆ (Staking) ನೀಡಿ.' if is_kn else 'Stake tomato plants upright so air circulates freely through the canopy.'}</li>
              </ul>
              <div style="font-size: 0.78rem; color: var(--color-secondary); font-weight: 600;">
                🏛️ {'ಆಧಾರ: ICAR-IIHR ಬೆಂಗಳೂರು ಮತ್ತು ಕೃಷಿ ವಿವಿ (UAS) ಟೊಮೇಟೊ ಬೇಸಾಯ ಪದ್ಧತಿಗಳು' if is_kn else 'Source: ICAR-IIHR Bengaluru & UAS Package of Practices for Tomato'}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tab2:
        st.markdown(
            f"""
            <div class="ag-card">
              <h4 style="color: var(--color-primary); margin-top: 0;">
                {'ICAR-IIHR ದಾಖಲಿತ ಜೈವಿಕ ನಿಯಂತ್ರಣ ವಿಧಾನಗಳು' if is_kn else 'Documented Biological & Organic Options (ICAR-IIHR)'}
              </h4>
              <ul style="font-size: 0.9rem; color: var(--color-text-secondary); line-height: 1.75;">
                <li><strong>Trichoderma harzianum:</strong> {'ತಡೆಗಟ್ಟುವ ಜೈವಿಕ ನಿರ್ವಹಣೆಗಾಗಿ ಕೊಟ್ಟಿಗೆ ಗೊಬ್ಬರದೊಂದಿಗೆ ಮಣ್ಣಿಗೆ ಸೇರಿಸುವುದು ಅಥವಾ ಕೃಷಿ ತಜ್ಞರ ಸಲಹೆಯಂತೆ ಎಲೆ ಸಿಂಪಡಣೆ.' if is_kn else 'Documented in ICAR-IIHR guidelines for preventive soil enrichment with farmyard manure or preventive foliar application.'}</li>
                <li><strong>Pseudomonas fluorescens:</strong> {'ಬೀಜೋಪಚಾರ ಮತ್ತು ಸಸ್ಯದ ರೋಗನಿರೋಧಕ ಶಕ್ತಿ ಹೆಚ್ಚಿಸಲು ಕೃಷಿ ವಿವಿ ಶಿಫಾರಸು ಮಾಡಿದ ಜೈವಿಕ ದ್ರಾವಣ.' if is_kn else 'Documented in UAS extension bulletins for seed/seedling protection and induced systemic resistance.'}</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tab3:
        st.markdown(
            f"""
            <div class="ag-card">
              <h4 style="color: var(--color-primary); margin-top: 0;">
                {'CIBRC ನೋಂದಾಯಿತ ಉಲ್ಲೇಖ ಮತ್ತು ಕಡ್ಡಾಯ KVK ತಜ್ಞರ ದೃಢೀಕರಣ' if is_kn else 'CIBRC Registered Reference & Mandatory KVK Consultation'}
              </h4>
              <p style="font-size: 0.88rem; color: var(--color-text-secondary); line-height: 1.65;">
                {'ಈ ಎಐ ವರದಿಯು ಸ್ವಯಂಚಾಲಿತ ಪ್ರಾಯೋಗಿಕ ಅಂದಾಜು ಆಗಿರುವುದರಿಂದ, ನಿಮ್ಮ ಬೆಳೆಗೆ ಯಾವುದೇ ರಾಸಾಯನಿಕ ಔಷಧ ಅಥವಾ ಪ್ರಮಾಣವನ್ನು (Dosage) ನೇರವಾಗಿ ಶಿಫಾರಸು ಮಾಡುವುದಿಲ್ಲ. ನಿಮ್ಮ ಹತ್ತಿರದ ಕೃಷಿ ವಿಜ್ಞಾನ ಕೇಂದ್ರ (KVK) ಅಥವಾ ರೈತ ಸಂಪರ್ಕ ಕೇಂದ್ರದ ಅಧಿಕಾರಿಗಳಿಗೆ ಈ ವರದಿಯನ್ನು ತೋರಿಸಿ ದೃಢೀಕೃತ ಸಲಹೆ ಪಡೆಯಿರಿ.' if is_kn else 'Because this AI diagnosis is an unverified computer estimate, direct pesticide prescriptions are withheld until verified by an agronomist. Present this report to your local Krishi Vigyan Kendra (KVK) or Raitha Samparka Kendra officer for certified chemical guidance and Pre-Harvest Interval (PHI) compliance.'}
              </p>
              <div class="ag-alert ag-alert-warning" style="margin-top: 0.65rem;">
                <div>
                  <strong>⚠️ {'ಶಾಸನಬದ್ಧ ಸುರಕ್ಷತಾ ಸೂಚನೆ:' if is_kn else 'Statutory Safety & Antibiotic Prohibition:'}</strong><br>
                  {'ಟೊಮೇಟೊ ಬೆಳೆಗೆ ಆ್ಯಂಟಿಬಯೋಟಿಕ್ (ಉದಾ: ಸ್ಟ್ರೆಪ್ಟೊಮೈಸಿನ್) ಬಳಕೆ ಕಾನೂನುಬಾಹಿರ ಮತ್ತು ಕಡ್ಡಾಯವಾಗಿ ನಿಷೇಧಿಸಲಾಗಿದೆ. ಯಾವುದೇ ನೋಂದಾಯಿತ ಶಿಲೀಂಧ್ರನಾಶಕ ಬಳಸುವಾಗ ಕಟಾವಿಗೆ ಮುನ್ನ ಕಾಯುವ ಅವಧಿ (PHI) ಮತ್ತು ಸುರಕ್ಷತಾ ಕವಚಗಳನ್ನು (PPE) ಕಡ್ಡಾಯವಾಗಿ ಪಾಲಿಸಿ.' if is_kn else 'Agricultural antibiotic use (e.g., Streptomycin) on tomato crops is strictly prohibited under national regulations. Always follow certified Pre-Harvest Intervals (PHI) and wear protective gear (PPE) when advised by an extension officer.'}
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 8. Follow-Up Action Buttons
    act_col1, act_col2, act_col3 = st.columns(3)
    with act_col1:
        if st.button(
            "💬 " + ("ಕನ್ನಡ ಕೃಷಿ ಸಹಾಯಕನಲ್ಲಿ ಪ್ರಶ್ನೆ ಕೇಳಿ" if is_kn else "Ask AI Assistant About This"),
            key="diag_btn_ask_ai",
            use_container_width=True,
            type="primary",
        ):
            navigate_to("assistant")
            st.rerun()
    with act_col2:
        if st.button(
            "📋 " + ("ಬೆಳೆ ಆರೋಗ್ಯ ಇತಿಹಾಸ ನೋಡಿ" if is_kn else "View History & Plant Health"),
            key="diag_btn_view_prog",
            use_container_width=True,
            type="secondary",
        ):
            navigate_to("progression")
            st.rerun()
    with act_col3:
        if st.button(
            "📷 " + ("ಮತ್ತೊಂದು ಎಲೆ ಪರೀಕ್ಷಿಸಿ" if is_kn else "Check Another Leaf"),
            key="diag_btn_new_scan",
            use_container_width=True,
            type="secondary",
        ):
            navigate_to("detection")
            st.rerun()
