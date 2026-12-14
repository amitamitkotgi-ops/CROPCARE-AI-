"""
CROPCARE AI — Screen 3: Detect Disease (Farmer-Friendly Leaf Upload & Diagnosis)
Features:
  - 3 simple visual photo rules (Single leaf, Daylight, Sharp focus)
  - Upload leaf image (JPG/PNG/WEBP, max 15 MB) with client-side PIL validation
  - Friendly Tomato Plot selector (maps internal plant_id to human-readable plot names; zero raw PLANT-XXXX IDs shown)
  - Clear privacy & photo storage consent explanation
  - Real MobileNetV3 inference via POST /api/predict
  - Seamless transition to Screen 4 (Diagnosis Result) or inline summary with zero raw UUIDs

Safety: All results are explicitly labelled AI PREDICTION (UNVERIFIED) and severity is labelled PROVISIONAL.
"""

import io
import sys
import streamlit as st
from PIL import Image, UnidentifiedImageError

from frontend.utils.api_client import client
from frontend.utils.formatting import (
    format_disease_name,
    format_severity,
    render_badge,
    render_empty_state,
    render_error_state,
    render_page_header,
    resolve_image_source,
    t,
)
from frontend.utils.state import (
    get_language,
    navigate_to,
    set_active_prediction_id,
    get_active_prediction_id,
)

# Resolve formatting and state modules via sys.modules so both the real Streamlit
# runtime and isolated test stubs (tests/test_disease_detection.py) work seamlessly.
_fmt_mod = sys.modules.get("frontend.utils.formatting")
_state_mod = sys.modules.get("frontend.utils.state")


def _safe_format_plant_display_name(plant: dict, index: int, lang: str) -> str:
    """Uses format_plant_display_name from formatting module if available, else clean fallback."""
    fn = getattr(_fmt_mod, "format_plant_display_name", None)
    if callable(fn):
        return fn(plant, index=index, lang=lang)
    is_kn = lang == "kn"
    loc = (plant.get("location_tag") or plant.get("field_plot_id") or "").strip()
    cult = (plant.get("cultivar") or ("ಟೊಮೇಟೊ" if is_kn else "Tomato")).strip()
    if loc:
        return f"{loc} — {cult}"
    prefix = "ಟೊಮೇಟೊ ಬೆಳೆ" if is_kn else "Tomato Plot"
    return f"{prefix} #{index} ({cult})"


def _safe_register_plant_friendly_labels(plants: list[dict], lang: str) -> dict:
    """Uses register_plant_friendly_labels from state module if available, else session fallback."""
    fn = getattr(_state_mod, "register_plant_friendly_labels", None)
    if callable(fn):
        return fn(plants, lang)
    labels = dict(st.session_state.get("plant_friendly_labels") or {})
    for idx, p in enumerate(plants, start=1):
        pid = p.get("plant_id")
        if pid:
            labels[pid] = _safe_format_plant_display_name(p, idx, lang)
    st.session_state["plant_friendly_labels"] = labels
    return labels


def _safe_get_active_plant_id() -> str | None:
    """Uses get_active_plant_id from state module if available, else session_state lookup."""
    fn = getattr(_state_mod, "get_active_plant_id", None)
    if callable(fn):
        return fn()
    return st.session_state.get("active_plant_id")


def _safe_set_active_plant_id(plant_id: str | None, friendly_label: str | None = None) -> None:
    """Uses set_active_plant_id from state module if available, else session_state update."""
    fn = getattr(_state_mod, "set_active_plant_id", None)
    if callable(fn):
        try:
            fn(plant_id, friendly_label)
            return
        except TypeError:
            fn(plant_id)
            return
    st.session_state["active_plant_id"] = plant_id

# ─────────────────────────────────────────────────────────
# Constants (Must remain MAX_FILE_BYTES=15MB, MIN_DIM=224 for test contract)
# ─────────────────────────────────────────────────────────
MAX_FILE_BYTES = 15 * 1024 * 1024   # 15 MB
MIN_DIM = 224                        # MobileNetV3 minimum input size


# ─────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────

def _validate_image(file_bytes: bytes, filename: str, lang: str) -> tuple[bool, str]:
    """
    Validates uploaded image bytes.
    Returns (ok: bool, message: str).
    """
    if len(file_bytes) > MAX_FILE_BYTES:
        return False, t("validation_fail_size", lang)

    try:
        img = Image.open(io.BytesIO(file_bytes))
        img.verify()
    except (UnidentifiedImageError, Exception):
        return False, t("validation_fail_corrupt", lang)

    try:
        img2 = Image.open(io.BytesIO(file_bytes))
        w, h = img2.size
    except Exception:
        return False, t("validation_fail_corrupt", lang)

    if w < MIN_DIM or h < MIN_DIM:
        return False, t("validation_fail_dim", lang)

    return True, t("validation_pass", lang)


def _severity_color(tier: str | None) -> str:
    """Returns a CSS hex color for a severity tier label."""
    if tier == "High":
        return "#991B1B"
    if tier == "Medium":
        return "#C2410C"
    return "#1B4332"


def _build_plant_options(lang: str) -> tuple[list[str], list]:
    """
    Fetches plant list and builds friendly dropdown options.
    Never exposes raw database IDs (like PLANT-52F21C8A) in the farmer dropdown label.
    """
    no_link_label = t("no_plant_link", lang)
    plant_options = [no_link_label]
    plant_ids = [None]

    resp = client.list_plants(limit=50)
    if resp["success"] and isinstance(resp.get("data"), dict):
        plants = resp["data"].get("plants", [])
        _safe_register_plant_friendly_labels(plants, lang)
        for idx, p in enumerate(plants, start=1):
            pid = p.get("plant_id", "")
            friendly_label = _safe_format_plant_display_name(p, index=idx, lang=lang)
            plant_options.append(friendly_label)
            plant_ids.append(pid)

    return plant_options, plant_ids


# ─────────────────────────────────────────────────────────
# Result card renderer (Zero Raw Database IDs Exposed)
# ─────────────────────────────────────────────────────────

def _render_result_card(pred: dict, lang: str, friendly_plot_label: str | None = None) -> None:
    """Renders the provisional diagnostic result card without raw UUIDs or database IDs."""
    is_kn = lang == "kn"

    cls_name = pred.get("predicted_class", "unknown")
    conf = pred.get("confidence", 0.0)
    sev = pred.get("severity_percentage")
    sev_tier = pred.get("severity_tier")
    condition = pred.get("condition", "")
    is_provisional = pred.get("is_provisional_threshold", True)
    ver_status = pred.get("verification_status", "UNVERIFIED")
    is_ver = ver_status == "EXPERT_VERIFIED" or pred.get("is_verified", False)

    dis_name = format_disease_name(cls_name, lang)
    sev_str = format_severity(sev, lang) if sev is not None else ("ಆರೋಗ್ಯಕರ / ಇಲ್ಲ" if is_kn else "None (Healthy)")
    tier_color = _severity_color(sev_tier)

    provenance_html = render_badge(
        "verified" if is_ver else "prediction",
        t("status_verified", lang) if is_ver else t("status_prediction", lang),
    )
    cond_label = t("condition_healthy", lang) if condition == "Healthy" else t("condition_diseased", lang)
    plot_line = (
        f'<div style="font-size: 0.84rem; color: var(--color-secondary); margin-top: 0.35rem; font-weight: 600;">'
        f'🌱 {"ಟೊಮೇಟೊ ಪ್ಲಾಟ್:" if is_kn else "Tomato Plot:"} {friendly_plot_label}</div>'
        if friendly_plot_label
        else ""
    )

    st.markdown(
        f"""
        <div class="ag-card ag-card-accent-forest" style="margin-top: 1rem;">
          <div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 0.75rem;">
            <div>
              <span style="font-size: 0.75rem; text-transform: uppercase; font-weight: 700; color: var(--color-secondary); letter-spacing: 0.05em;">
                {t('result_title', lang)}
              </span>
              <h2 style="color: var(--color-primary); margin: 0.3rem 0 0.25rem 0; font-size: 1.45rem;">🍃 {dis_name}</h2>
              <div style="font-size: 0.88rem; color: var(--color-text-secondary); line-height: 1.8;">
                <span>🩺 <strong>{'ಬೆಳೆಯ ಸ್ಥಿತಿ' if is_kn else 'Leaf Status'}:</strong> {cond_label}</span><br>
                <span>🎯 <strong>{t('confidence', lang)}:</strong> {conf*100:.1f}% ({'ಎಐ ಅಂದಾಜು' if is_kn else 'AI Estimate'})</span>
                &nbsp;|&nbsp;
                <span>🔍 <strong>{t('severity', lang)}:</strong>
                  <span style="color: {tier_color}; font-weight: 700;">{sev_str}</span>
                </span>
              </div>
              {plot_line}
            </div>
            <div style="text-align: right;">
              {provenance_html}
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if is_provisional:
        st.markdown(
            f"""
            <div class="ag-alert ag-alert-warning" style="margin-top: 0.65rem;">
              {t("severity_provisional", lang)}
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        f"""
        <div class="ag-alert ag-alert-info" style="margin-top: 0.65rem;">
          {t("safety_disclaimer", lang)}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_explainability_triad(pred: dict, lang: str) -> None:
    """
    Renders the 3-panel visual explanation in simple farmer-friendly language.
    """
    is_kn = lang == "kn"
    gradcam_raw = pred.get("gradcam_visualization")
    mask_raw = pred.get("severity_visualization")
    img_raw = pred.get("leaf_image_path")

    resolved_gradcam = resolve_image_source(gradcam_raw)
    resolved_mask = resolve_image_source(mask_raw)
    resolved_img = resolve_image_source(img_raw)

    unavail_msg = t("visualization_unavailable", lang)

    st.markdown(
        f"<h3 style='color: var(--color-primary); font-size: 1.15rem; margin: 1.25rem 0 0.75rem 0;'>"
        f"🔍 {t('explainability_triad', lang)}</h3>",
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            f"""
            <div class="ag-card" style="text-align: center; padding: 0.9rem;">
              <strong style="font-size: 0.88rem; color: var(--color-primary);">{t('original_leaf', lang)}</strong>
              <p style="font-size: 0.78rem; color: var(--color-text-secondary); margin: 0.25rem 0 0 0;">
                {'ನೀವು ಅಪ್‌ಲೋಡ್ ಮಾಡಿದ ಟೊಮೇಟೊ ಎಲೆ' if is_kn else 'Your uploaded tomato leaf photo'}
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if resolved_img:
            st.image(resolved_img, use_container_width=True)
        elif "uploaded_image_bytes" in st.session_state and st.session_state["uploaded_image_bytes"]:
            st.image(st.session_state["uploaded_image_bytes"], use_container_width=True)
        else:
            st.info(unavail_msg)

    with col2:
        st.markdown(
            f"""
            <div class="ag-card" style="text-align: center; padding: 0.9rem;">
              <strong style="font-size: 0.88rem; color: var(--color-primary);">{t('gradcam_label', lang)}</strong>
              <p style="font-size: 0.78rem; color: var(--color-text-secondary); margin: 0.25rem 0 0 0;">
                {'ಕೆಂಪು/ಹಳದಿ ಬಣ್ಣವು ಎಐ ಗಮನಿಸಿದ ರೋಗದ ಭಾಗವನ್ನು ತೋರಿಸುತ್ತದೆ' if is_kn else 'Red/yellow highlights show where the AI detected symptoms'}
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if resolved_gradcam:
            st.image(resolved_gradcam, use_container_width=True)
        else:
            st.info(unavail_msg)

    with col3:
        st.markdown(
            f"""
            <div class="ag-card" style="text-align: center; padding: 0.9rem;">
              <strong style="font-size: 0.88rem; color: var(--color-primary);">{t('severity_mask_label', lang)}</strong>
              <p style="font-size: 0.78rem; color: var(--color-text-secondary); margin: 0.25rem 0 0 0;">
                {'ಹಾನಿಗೊಳಗಾದ ಎಲೆಯ ಪ್ರದೇಶದ ಪ್ರಾಯೋಗಿಕ ಅಂದಾಜು' if is_kn else 'Provisional computer estimate of affected leaf area'}
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if resolved_mask:
            st.image(resolved_mask, use_container_width=True)
        else:
            st.info(unavail_msg)


# ─────────────────────────────────────────────────────────
# Main view
# ─────────────────────────────────────────────────────────

def render_detection_view() -> None:
    """
    Renders Screen 3: Detect Disease (Farmer-friendly upload & diagnosis workflow).
    """
    lang = get_language()
    is_kn = lang == "kn"

    # ── Page header ──────────────────────────────────────
    render_page_header(
        title=t("upload_title", lang),
        subtitle=t("upload_subtitle", lang),
        badge_type="mode",
    )

    # ── 3 Simple Visual Photo Rules ──────────────────────
    tip1, tip2, tip3 = st.columns(3)
    with tip1:
        st.markdown(
            f"""
            <div class="ag-card" style="padding: 0.95rem 1.1rem; height: 100%;">
              <strong style="color: var(--color-primary); font-size: 0.92rem;">
                ✅ {'1. ಒಂದೇ ಎಲೆಯ ಫೋಟೋ' if is_kn else '1. Single Clear Leaf'}
              </strong>
              <p style="font-size: 0.82rem; color: var(--color-text-secondary); margin: 0.3rem 0 0 0;">
                {'ಫೋಟೋದ ಮಧ್ಯದಲ್ಲಿ ಒಂದೇ ಟೊಮೇಟೊ ಎಲೆ ಸ್ಪಷ್ಟವಾಗಿ ಕಾಣುವಂತೆ ಹತ್ತಿರದಿಂದ ಫೋಟೋ ತೆಗೆಯಿರಿ.' if is_kn else 'Hold your camera close to one tomato leaf so it fills most of the photo.'}
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with tip2:
        st.markdown(
            f"""
            <div class="ag-card" style="padding: 0.95rem 1.1rem; height: 100%;">
              <strong style="color: var(--color-primary); font-size: 0.92rem;">
                ☀️ {'2. ಉತ್ತಮ ಹಗಲು ಬೆಳಕು' if is_kn else '2. Good Natural Light'}
              </strong>
              <p style="font-size: 0.82rem; color: var(--color-text-secondary); margin: 0.3rem 0 0 0;">
                {'ನೈಸರ್ಗಿಕ ಬೆಳಕಿನಲ್ಲಿ ಎಲೆಯ ಮೇಲಿನ ಕಲೆಗಳು ಸ್ಪಷ್ಟವಾಗಿ ಕಾಣುವಂತೆ ಫೋಟೋ ತೆಗೆಯಿರಿ.' if is_kn else 'Take the photo in even daylight so spots and leaf color are clearly visible.'}
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with tip3:
        st.markdown(
            f"""
            <div class="ag-card" style="padding: 0.95rem 1.1rem; height: 100%;">
              <strong style="color: #991B1B; font-size: 0.92rem;">
                ❌ {'3. ಮಸುಕು ಅಥವಾ ದೂರದ ಫೋಟೋ ಬೇಡ' if is_kn else '3. Avoid Blurry or Distant Shots'}
              </strong>
              <p style="font-size: 0.82rem; color: var(--color-text-secondary); margin: 0.3rem 0 0 0;">
                {'ಮಸುಕಾದ ಫೋಟೋ ಅಥವಾ ಇಡೀ ತೋಟದ ದೂರದ ಫೋಟೋವನ್ನು ಅಪ್‌ಲೋಡ್ ಮಾಡಬೇಡಿ.' if is_kn else 'Avoid shaky, blurry photos or wide shots of the whole bush or field.'}
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ── Upload & Friendly Plot Selection Panel ───────────
    col_upload, col_options = st.columns([1, 1])

    with col_upload:
        st.markdown(
            f"""
            <div class="ag-card">
              <div class="ag-card-header">
                📷 {t('select_leaf', lang)}
              </div>
              <p style="font-size: 0.82rem; color: var(--color-text-secondary); margin: 0 0 0.5rem 0;">
                {t('upload_formats', lang)}
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        uploaded_file = st.file_uploader(
            t("select_leaf", lang),
            type=["jpg", "jpeg", "png", "webp"],
            label_visibility="collapsed",
            key="detection_uploader",
        )

    with col_options:
        st.markdown(
            f"""
            <div class="ag-card">
              <div class="ag-card-header">
                🌱 {'ಬೆಳೆ ಆಯ್ಕೆ ಮತ್ತು ಫೋಟೋ ಒಪ್ಪಿಗೆ' if is_kn else 'Plot Selection & Photo Consent'}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        plant_options, plant_ids = _build_plant_options(lang)
        cur_active_pid = _safe_get_active_plant_id()
        default_sel_idx = plant_ids.index(cur_active_pid) if cur_active_pid in plant_ids else 0

        selected_idx = st.selectbox(
            t("link_plant", lang),
            range(len(plant_options)),
            index=default_sel_idx,
            format_func=lambda i: plant_options[i],
            key="detection_plant_select",
        )
        selected_plant_id = plant_ids[selected_idx]
        selected_plot_friendly = plant_options[selected_idx] if selected_plant_id else None

        consent = st.checkbox(
            t("privacy_consent", lang),
            value=True,
            key="detection_consent",
        )

    # ── Pre-flight section appears after upload ───────────
    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        file_size_kb = len(file_bytes) / 1024

        st.session_state["uploaded_image_bytes"] = file_bytes

        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

        col_prev, col_act = st.columns([1, 2])

        with col_prev:
            st.image(
                file_bytes,
                caption="ಆಯ್ಕೆಮಾಡಿದ ಎಲೆಯ ಫೋಟೋ" if is_kn else "Selected Leaf Photo",
                use_container_width=True,
            )

        with col_act:
            val_ok, val_msg = _validate_image(file_bytes, uploaded_file.name, lang)
            val_color = "#1B4332" if val_ok else "#991B1B"
            val_icon = "✅" if val_ok else "❌"

            display_plot = selected_plot_friendly or ("ಯಾವುದೇ ಪ್ಲಾಟ್ ಆಯ್ಕೆಮಾಡಿಲ್ಲ (ಸಾಮಾನ್ಯ ಪರೀಕ್ಷೆ)" if is_kn else "General Check (No plot selected)")
            consent_txt = (
                "ಹೌದು — ಬೆಳೆ ಆರೋಗ್ಯ ಪ್ರಗತಿ ಹೋಲಿಕೆಗಾಗಿ ಫೋಟೋ ಉಳಿಸಲಾಗುತ್ತದೆ"
                if (consent and is_kn)
                else (
                    "Yes — Photo will be saved for plant health progress tracking"
                    if consent
                    else ("ಇಲ್ಲ — ಈ ಫೋಟೋವನ್ನು ಸರ್ವರ್‌ನಲ್ಲಿ ಉಳಿಸುವುದಿಲ್ಲ" if is_kn else "No — Photo will not be saved after analysis")
                )
            )

            st.markdown(
                f"""
                <div class="ag-card">
                  <div class="ag-card-header">🔍 {t('pre_flight', lang)}</div>
                  <div style="font-size: 0.88rem; color: var(--color-text-secondary); line-height: 1.8;">
                    <div>📄 <strong>{'ಫೋಟೋ ಹೆಸರು' if is_kn else 'Photo File'}:</strong> {uploaded_file.name} ({file_size_kb:.0f} KB)</div>
                    <div>🌱 <strong>{'ಟೊಮೇಟೊ ಪ್ಲಾಟ್' if is_kn else 'Selected Plot'}:</strong> {display_plot}</div>
                    <div>🛡️ <strong>{'ಫೋಟೋ ಉಳಿಸುವಿಕೆ' if is_kn else 'Photo Storage'}:</strong> {consent_txt}</div>
                    <div style="margin-top: 0.45rem; color: {val_color}; font-weight: 600;">
                      {val_icon} {val_msg}
                    </div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if val_ok:
                btn_label = "🔍 " + t("run_diagnosis", lang)
                if st.button(btn_label, use_container_width=True, type="primary", key="detection_submit"):
                    with st.spinner(t("diagnosing", lang)):
                        res = client.predict_leaf(
                            file_bytes=file_bytes,
                            filename=uploaded_file.name,
                            crop="tomato",
                            plant_id=selected_plant_id,
                            store_consent=consent,
                        )

                    if res["success"]:
                        pred_data = res["data"]
                        pred_id = pred_data.get("prediction_id")
                        st.session_state["detection_result"] = pred_data
                        set_active_prediction_id(pred_id)
                        if selected_plant_id:
                            _safe_set_active_plant_id(selected_plant_id, selected_plot_friendly)
                        # Navigate directly to Screen 4 (Diagnosis Result) for a clean step-by-step farmer experience
                        navigate_to("diagnosis")
                        st.rerun()
                    else:
                        render_error_state(
                            t("diagnosis_failed", lang),
                            res["error"] or "Could not connect to the diagnostic service.",
                        )
            else:
                st.markdown(
                    f"""
                    <div class="ag-alert ag-alert-warning" style="margin-top: 0.5rem;">
                      {val_msg}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # ── Optional Latest Result Summary (If Returning to Screen 3) ──────
    pred_result = st.session_state.get("detection_result")

    if pred_result is not None and uploaded_file is None:
        st.markdown("<hr style='margin: 1.5rem 0; border-color: #CBD5E1;'>", unsafe_allow_html=True)
        res_pid = pred_result.get("plant_id")
        friendly_lbl = (st.session_state.get("plant_friendly_labels") or {}).get(res_pid) if res_pid else None
        _render_result_card(pred_result, lang, friendly_plot_label=friendly_lbl)

        nav_col1, nav_col2, nav_col3 = st.columns(3)
        with nav_col1:
            if st.button("📋 " + t("view_diagnosis", lang), use_container_width=True, type="primary", key="det_goto_diagnosis"):
                navigate_to("diagnosis")
                st.rerun()
        with nav_col2:
            if st.button("💬 " + t("ask_assistant", lang), use_container_width=True, type="secondary", key="det_goto_assistant"):
                navigate_to("assistant")
                st.rerun()
        with nav_col3:
            if st.button("🔁 " + t("diagnose_another", lang), use_container_width=True, type="secondary", key="det_reset"):
                st.session_state["detection_result"] = None
                st.session_state["uploaded_image_bytes"] = None
                st.rerun()

    elif uploaded_file is None:
        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
        render_empty_state(
            title="ಟೊಮೇಟೊ ಎಲೆಯ ಫೋಟೋ ಆಯ್ಕೆಮಾಡಿ" if is_kn else "Choose a Tomato Leaf Photo to Start",
            text=(
                "ಮೇಲಿನ ಬಾಕ್ಸ್‌ನಲ್ಲಿ ನಿಮ್ಮ ಟೊಮೇಟೊ ಎಲೆಯ ಸ್ಪಷ್ಟವಾದ JPG, PNG ಅಥವಾ WEBP ಫೋಟೋವನ್ನು ಆಯ್ಕೆಮಾಡಿ."
                if is_kn
                else "Select a clear JPG, PNG, or WEBP photo of a tomato leaf in the upload box above."
            ),
            icon="🍃",
        )
