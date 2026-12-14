"""
CROPCARE AI — Screen 6: History & Plant Health
Combines:
  - Tab 1: Past Leaf Checks (filterable list of all past leaf diagnoses with friendly plot names,
           clear AI Prediction vs. Expert Verified badges, provisional severity, and 1-tap "View Report")
  - Tab 2: Plant Health Progress (longitudinal multi-temporal trajectory comparison for a plot
           showing Improving / Stable / Worsening without exposing raw PLANT-XXXX or prediction UUIDs)
"""

import streamlit as st
from frontend.utils.api_client import client
from frontend.utils.formatting import (
    DISEASE_NAMES,
    format_date,
    format_disease_name,
    format_plant_display_name,
    format_severity,
    render_badge,
    render_empty_state,
    render_error_state,
    render_page_header,
    t,
)
from frontend.utils.state import (
    get_active_plant_id,
    get_language,
    navigate_to,
    register_plant_friendly_labels,
    set_active_plant_id,
    set_active_prediction_id,
)


def render_progression_view() -> None:
    """Renders Screen 6: History & Plant Health."""
    lang = get_language()
    is_kn = lang == "kn"

    # 1. Header
    title = "ಪರೀಕ್ಷಾ ಇತಿಹಾಸ ಮತ್ತು ಬೆಳೆ ಆರೋಗ್ಯ ಪ್ರಗತಿ" if is_kn else "Leaf Check History & Plant Health Progress"
    subtitle = (
        "ನಿಮ್ಮ ಹಿಂದಿನ ಎಲ್ಲಾ ಎಲೆ ಪರೀಕ್ಷೆಗಳ ವರದಿಗಳು ಮತ್ತು ಕಾಲಾನಂತರದಲ್ಲಿ ಬೆಳೆ ಚೇತರಿಕೆಯ ಹೋಲಿಕೆ"
        if is_kn
        else "Review all your past leaf checks and track how your tomato plots are healing over time"
    )
    render_page_header(title, subtitle, badge_type="mode")

    # 2. Fetch Plots & Diagnostic History from FastAPI
    plants_resp = client.list_plants(limit=100)
    plants = plants_resp["data"].get("plants", []) if plants_resp["success"] and isinstance(plants_resp.get("data"), dict) else []
    friendly_map = register_plant_friendly_labels(plants, lang)

    history_resp = client.get_history(limit=50)
    history_records = history_resp["data"].get("records", []) if history_resp["success"] and isinstance(history_resp.get("data"), dict) else []

    # 3. Two Clean Farmer Tabs
    tab_history, tab_progress = st.tabs([
        "📋 " + ("ಹಿಂದಿನ ಎಲೆ ಪರೀಕ್ಷೆಗಳು (Past Leaf Checks)" if is_kn else "Past Leaf Checks"),
        "📈 " + ("ಬೆಳೆ ಆರೋಗ್ಯ ಪ್ರಗತಿ (Plant Health Progress)" if is_kn else "Plant Health Progress"),
    ])

    # ── TAB 1: PAST LEAF CHECKS FEED ──────────────────────
    with tab_history:
        if not history_resp["success"]:
            render_error_state(
                "ಇತಿಹಾಸ ಲೋಡ್ ಮಾಡಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ" if is_kn else "Could Not Load Leaf Check History",
                history_resp["error"] or "Backend service is offline.",
            )
        elif len(history_records) == 0:
            render_empty_state(
                "ಯಾವುದೇ ಎಲೆ ಪರೀಕ್ಷೆಯ ದಾಖಲೆಗಳಿಲ್ಲ" if is_kn else "No Past Leaf Checks Found",
                "ನಿಮ್ಮ ಮೊದಲ ಟೊಮೇಟೊ ಎಲೆಯ ಫೋಟೋ ಪರೀಕ್ಷಿಸಲು ಕೆಳಗಿನ ಬಟನ್ ಒತ್ತಿ."
                if is_kn
                else "Check your first tomato leaf photo to start building your farm history.",
                icon="📋",
            )
            if st.button("📷 " + ("ಈಗ ಎಲೆ ಪರೀಕ್ಷಿಸಿ" if is_kn else "Check Leaf Photo Now"), key="hist_empty_detect", type="primary"):
                navigate_to("detection")
                st.rerun()
        else:
            # Simple Disease Filter Dropdown
            all_label = "ಎಲ್ಲಾ ಪರೀಕ್ಷೆಗಳು (All Conditions)" if is_kn else "All Conditions"
            disease_keys = ["ALL"] + list(DISEASE_NAMES.keys())
            disease_labels = [all_label] + [DISEASE_NAMES[k].get(lang, DISEASE_NAMES[k]["en"]) for k in DISEASE_NAMES]

            f_col1, f_col2 = st.columns([2, 2])
            with f_col1:
                sel_dis_idx = st.selectbox(
                    "ರೋಗದ ಪ್ರಕಾರ ಫಿಲ್ಟರ್ ಮಾಡಿ:" if is_kn else "Filter by Condition:",
                    range(len(disease_keys)),
                    format_func=lambda i: disease_labels[i],
                    key="hist_disease_filter",
                )
            selected_dis_key = disease_keys[sel_dis_idx]

            filtered_records = [
                r for r in history_records
                if selected_dis_key == "ALL" or r.get("predicted_class") == selected_dis_key
            ]

            with f_col2:
                st.markdown(
                    f"<div style='padding-top: 1.85rem; font-size: 0.88rem; color: var(--color-text-secondary); font-weight: 600;'>"
                    f"📊 {'ಒಟ್ಟು ತೋರಿಸುತ್ತಿರುವ ವರದಿಗಳು:' if is_kn else 'Showing Checks:'} {len(filtered_records)}</div>",
                    unsafe_allow_html=True,
                )

            if len(filtered_records) == 0:
                render_empty_state(
                    "ಈ ವಿಭಾಗದಲ್ಲಿ ಯಾವುದೇ ವರದಿಗಳಿಲ್ಲ" if is_kn else "No Matching Leaf Checks",
                    "ಬೇರೆ ರೋಗದ ಫಿಲ್ಟರ್ ಆಯ್ಕೆಮಾಡಿ." if is_kn else "Try selecting 'All Conditions' above.",
                    icon="🔍",
                )
            else:
                for idx, rec in enumerate(filtered_records):
                    pred_id = rec.get("prediction_id", "")
                    cls_name = rec.get("predicted_class") or "unknown"
                    dt_str = format_date(rec.get("created_at"))
                    sev = rec.get("severity_percentage")
                    conf = rec.get("confidence", 0.0)
                    rec_pid = rec.get("plant_id")
                    plot_lbl = friendly_map.get(rec_pid) if rec_pid else None

                    ver_status = rec.get("verification_status", "UNVERIFIED")
                    is_ver = ver_status == "EXPERT_VERIFIED" or rec.get("is_verified", False)
                    provenance = render_badge(
                        "verified" if is_ver else "prediction",
                        t("status_verified", lang) if is_ver else t("status_prediction", lang),
                    )
                    dis_name = format_disease_name(cls_name, lang)
                    sev_str = format_severity(sev, lang) if sev is not None else ("ಆರೋಗ್ಯಕರ / ಇಲ್ಲ" if is_kn else "None (Healthy)")
                    plot_html = f" &nbsp;|&nbsp; 🌱 {plot_lbl}" if plot_lbl else ""

                    c_card, c_btn = st.columns([4, 1])
                    with c_card:
                        st.markdown(
                            f"""
                            <div class="ag-card" style="padding: 0.95rem 1.2rem; margin-bottom: 0.65rem;">
                              <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.5rem;">
                                <div>
                                  <strong style="color: var(--color-primary); font-size: 1rem;">🍃 {dis_name}</strong>
                                  <div style="font-size: 0.82rem; color: var(--color-text-secondary); margin-top: 0.25rem;">
                                    📅 {dt_str} &nbsp;|&nbsp; 🎯 {conf*100:.0f}% &nbsp;|&nbsp;
                                    🔍 {'ಪ್ರಾಯೋಗಿಕ ಹಾನಿ:' if is_kn else 'Provisional Damage:'} <strong>{sev_str}</strong>{plot_html}
                                  </div>
                                </div>
                                <div>{provenance}</div>
                              </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                    with c_btn:
                        st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)
                        if st.button(
                            "📋 " + ("ವರದಿ ನೋಡಿ" if is_kn else "View Report"),
                            key=f"hist_open_{idx}_{pred_id[:8]}",
                            use_container_width=True,
                            type="secondary",
                        ):
                            set_active_prediction_id(pred_id)
                            st.session_state["detection_result"] = rec
                            navigate_to("diagnosis")
                            st.rerun()

    # ── TAB 2: PLANT HEALTH PROGRESS (LONGITUDINAL TRAJECTORY) ──────
    with tab_progress:
        if len(plants) == 0:
            render_empty_state(
                "ಯಾವುದೇ ಟೊಮೇಟೊ ಪ್ಲಾಟ್ ನೋಂದಾಯಿಸಿಲ್ಲ" if is_kn else "No Tomato Plots Added Yet",
                "ಬೆಳೆಯ ಆರೋಗ್ಯ ಪ್ರಗತಿಯನ್ನು ಕಾಲಾನಂತರದಲ್ಲಿ ಹೋಲಿಸಲು ಮೊದಲು 'ನನ್ನ ತೋಟ' ಪುಟದಲ್ಲಿ ನಿಮ್ಮ ಟೊಮೇಟೊ ಪ್ಲಾಟ್ ಸೇರಿಸಿ."
                if is_kn
                else "Add a tomato plot in My Farm first so you can compare leaf checks over time.",
                icon="🌱",
            )
            if st.button("🌱 " + ("ನನ್ನ ತೋಟಕ್ಕೆ ಹೋಗಿ" if is_kn else "Go to My Farm"), key="prog_goto_farm", type="primary"):
                navigate_to("plants")
                st.rerun()
            return

        plant_ids = [p["plant_id"] for p in plants]
        friendly_options = [friendly_map.get(pid, format_plant_display_name(p, i + 1, lang)) for i, (p, pid) in enumerate(zip(plants, plant_ids))]
        cur_plant = get_active_plant_id()
        default_idx = plant_ids.index(cur_plant) if cur_plant in plant_ids else 0

        sel_idx = st.selectbox(
            "ಆರೋಗ್ಯ ಪ್ರಗತಿ ನೋಡಲು ಟೊಮೇಟೊ ಪ್ಲಾಟ್ ಆಯ್ಕೆಮಾಡಿ:" if is_kn else "Select Tomato Plot to Check Health Progress:",
            range(len(plant_ids)),
            index=default_idx,
            format_func=lambda i: friendly_options[i],
            key="prog_plot_selector",
        )
        selected_plant_id = plant_ids[sel_idx]
        selected_friendly_name = friendly_options[sel_idx]
        set_active_plant_id(selected_plant_id, selected_friendly_name)

        prog_resp = client.get_plant_progression(selected_plant_id)
        evaluations = prog_resp["data"].get("evaluations", []) if prog_resp["success"] and isinstance(prog_resp.get("data"), dict) else []

        if len(evaluations) == 0:
            render_empty_state(
                "ಪ್ರಗತಿ ಹೋಲಿಕೆಗೆ ಕನಿಷ್ಠ 2 ಎಲೆ ಪರೀಕ್ಷೆಗಳು ಬೇಕು" if is_kn else "At Least 2 Leaf Checks Needed for Progress Comparison",
                (
                    f"'{selected_friendly_name}' ಪ್ಲಾಟ್‌ನ ಆರೋಗ್ಯವು ಸುಧಾರಿಸುತ್ತಿದೆಯೇ ಎಂದು ಹೋಲಿಸಲು ಕನಿಷ್ಠ ಎರಡು ಬಾರಿ ಎಲೆಯ ಫೋಟೋ ಪರೀಕ್ಷಿಸಬೇಕು. ಈಗ ಹೊಸ ಎಲೆ ಫೋಟೋ ಪರೀಕ್ಷಿಸಲು ಕೆಳಗಿನ ಬಟನ್ ಒತ್ತಿ."
                    if is_kn
                    else f"To see whether '{selected_friendly_name}' is improving or worsening over time, at least 2 leaf checks linked to this plot are needed."
                ),
                icon="📈",
            )
            if st.button("📷 " + ("ಈ ಪ್ಲಾಟ್‌ನ ಎಲೆ ಪರೀಕ್ಷಿಸಿ" if is_kn else "Check a Leaf for This Plot Now"), key="prog_run_new_check", type="primary"):
                navigate_to("detection")
                st.rerun()
            return

        latest_eval = evaluations[0]
        traj = (
            latest_eval.get("progression_status")
            or latest_eval.get("trajectory")
            or "STABLE"
        ).upper()
        delta_sev = (
            latest_eval.get("delta_severity_percentage")
            if latest_eval.get("delta_severity_percentage") is not None
            else latest_eval.get("delta_severity", 0.0)
        )
        daily_rate = (
            latest_eval.get("daily_progression_rate")
            if latest_eval.get("daily_progression_rate") is not None
            else latest_eval.get("daily_rate", 0.0)
        )
        days_elapsed = latest_eval.get("elapsed_days") or latest_eval.get("days_elapsed", 0.0)
        rel_score = latest_eval.get("capture_reliability_score", 1.0)
        eval_date_str = format_date(latest_eval.get("created_at"))

        is_imp = "IMPROV" in traj
        is_wors = "WORS" in traj or "INCREAS" in traj
        badge_type = "verified" if is_imp else ("high" if is_wors else "prediction")

        if is_kn:
            traj_label = (
                "🟢 ಬೆಳೆ ಗುಣಮುಖವಾಗುತ್ತಿದೆ (Improving)"
                if is_imp
                else ("🔴 ರೋಗ ಹೆಚ್ಚಾಗುತ್ತಿದೆ — ಗಮನಿಸಿ (Worsening)" if is_wors else "🟡 ಸ್ಥಿತಿ ಸ್ಥಿರವಾಗಿದೆ (Stable)")
            )
        else:
            traj_label = (
                "🟢 Plant Health Improving"
                if is_imp
                else ("🔴 Leaf Damage Increasing — Needs Attention" if is_wors else "🟡 Leaf Condition Stable")
            )

        delta_val = float(delta_sev) if isinstance(delta_sev, (int, float)) else 0.0
        rate_val = float(daily_rate) if isinstance(daily_rate, (int, float)) else 0.0

        st.markdown(
            f"""
            <div class="ag-card ag-card-accent-forest">
              <div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 0.75rem;">
                <div>
                  <span style="font-size: 0.76rem; text-transform: uppercase; font-weight: 700; color: var(--color-secondary);">
                    🌱 {selected_friendly_name} • {'ಪ್ರಾಯೋಗಿಕ ಆರೋಗ್ಯ ಪ್ರಗತಿ ವರದಿ' if is_kn else 'Provisional Health Progress Report'}
                  </span>
                  <h2 style="color: var(--color-primary); margin: 0.25rem 0 0.35rem 0; font-size: 1.4rem;">{traj_label}</h2>
                  <div style="font-size: 0.88rem; color: var(--color-text-secondary); line-height: 1.75;">
                    ⏱️ <strong>{'ಎರಡು ಪರೀಕ್ಷೆಗಳ ನಡುವಿನ ಅಂತರ:' if is_kn else 'Time Between Checks:'}</strong> {days_elapsed:.1f} {'ದಿನಗಳು' if is_kn else 'days'}
                    &nbsp;|&nbsp;
                    🍃 <strong>{'ಪ್ರಾಯೋಗಿಕ ಹಾನಿ ಬದಲಾವಣೆ:' if is_kn else 'Provisional Damage Change:'}</strong> {delta_val:+.1f}%
                    &nbsp;|&nbsp;
                    🎯 <strong>{'ಫೋಟೋ ಹೋಲಿಕೆ ಗುಣಮಟ್ಟ:' if is_kn else 'Photo Comparability:'}</strong> {rel_score*100:.0f}%
                  </div>
                </div>
                <div>{render_badge(badge_type, traj)}</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Pairwise Comparison Cards (Zero Raw UUIDs Exposed)
        pair_col1, pair_col2 = st.columns(2)
        with pair_col1:
            st.markdown(
                f"""
                <div class="ag-card">
                  <strong style="color: var(--color-primary);">1️⃣ {'ಮೊದಲ ಪರೀಕ್ಷೆ (Baseline Leaf Check)' if is_kn else 'Earlier Leaf Check (Baseline)'}</strong>
                  <div style="font-size: 0.85rem; color: var(--color-text-secondary); margin-top: 0.45rem; line-height: 1.6;">
                    <div>🌱 <strong>{'ಟೊಮೇಟೊ ಪ್ಲಾಟ್:' if is_kn else 'Tomato Plot:'}</strong> {selected_friendly_name}</div>
                    <div>📋 <strong>{'ದಾಖಲೆ ಸ್ಥಿತಿ:' if is_kn else 'Record Status:'}</strong> {'ಆರಂಭಿಕ ಎಲೆ ಪರೀಕ್ಷೆ ದಾಖಲಾಗಿದೆ' if is_kn else 'Baseline leaf photograph recorded'}</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with pair_col2:
            st.markdown(
                f"""
                <div class="ag-card">
                  <strong style="color: var(--color-primary);">2️⃣ {'ಇತ್ತೀಚಿನ ಪರೀಕ್ಷೆ (Follow-Up Leaf Check)' if is_kn else 'Latest Leaf Check (Follow-Up)'}</strong>
                  <div style="font-size: 0.85rem; color: var(--color-text-secondary); margin-top: 0.45rem; line-height: 1.6;">
                    <div>📅 <strong>{'ಹೋಲಿಕೆ ದಿನಾಂಕ:' if is_kn else 'Evaluated On:'}</strong> {eval_date_str}</div>
                    <div>📈 <strong>{'ದೈನಂದಿನ ಬದಲಾವಣೆ ದರ (ಪ್ರಾಯೋಗಿಕ):' if is_kn else 'Estimated Daily Change (Provisional):'}</strong> {rate_val:+.2f}% / {'ದಿನ' if is_kn else 'day'}</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown(
            f"""
            <div class="ag-alert ag-alert-info">
              <div>
                {t("severity_provisional", lang)}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
