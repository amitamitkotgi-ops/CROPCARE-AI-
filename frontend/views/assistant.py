"""
CROPCARE AI — Screen 7: AI Agriculture Assistant
Combines:
  - Tab 1: Ask AI Assistant (Bilingual Kannada/English RAG chat grounded in ICAR-IIHR/UAS literature,
           with friendly crop context attachment that never exposes raw PLANT-XXXX or prediction UUIDs)
  - Tab 2: Crop Care Guides (Embeds the searchable Knowledge Library from library.py)
"""

import logging
import traceback
import streamlit as st

from frontend.utils.api_client import client
from frontend.utils.formatting import render_page_header
from frontend.utils.state import (
    get_active_plant_friendly_name,
    get_active_plant_id,
    get_active_prediction_id,
    get_language,
    set_active_plant_id,
    set_active_prediction_id,
)
from frontend.views.library import render_knowledge_guides_section

logger = logging.getLogger("cropcare.assistant")


def render_assistant_view() -> None:
    """Renders Screen 7: AI Agriculture Assistant & Crop Care Guides."""
    lang = get_language()
    is_kn = lang == "kn"

    # 1. Header
    title = "ಎಐ ಕೃಷಿ ಸಹಾಯಕ ಮತ್ತು ಬೇಸಾಯ ಮಾರ್ಗದರ್ಶಿ" if is_kn else "AI Agriculture Assistant & Crop Care Guides"
    subtitle = (
        "ಕೃಷಿ ವಿಶ್ವವಿದ್ಯಾಲಯಗಳ (ICAR-IIHR / UAS) ಸಾಹಿತ್ಯಾಧಾರಿತ ಕನ್ನಡ ಕೃಷಿ ಪ್ರಶ್ನೋತ್ತರ ಮತ್ತು ರೋಗ ನಿರ್ವಹಣಾ ಮಾರ್ಗದರ್ಶಿಗಳು"
        if is_kn
        else "Ask questions in Kannada or English grounded in ICAR-IIHR and UAS literature, or search crop care guides"
    )
    render_page_header(title, subtitle, badge_type="mode")

    # 2. Two Clean Farmer Tabs: Ask AI Assistant | Crop Care Guides
    tab_chat, tab_guides = st.tabs([
        "💬 " + ("ಕೃಷಿ ಸಹಾಯಕರಿಗೆ ಪ್ರಶ್ನೆ ಕೇಳಿ (Ask AI Assistant)" if is_kn else "Ask AI Assistant"),
        "📖 " + ("ಕೃಷಿ ಮಾರ್ಗದರ್ಶಿಗಳು (Crop Care Guides)" if is_kn else "Crop Care Guides"),
    ])

    with tab_chat:
        # Active Farm Context Association Bar (Friendly Crop Name — Zero Raw Database IDs)
        active_plant = get_active_plant_id()
        active_pred = get_active_prediction_id()
        friendly_crop = get_active_plant_friendly_name(lang)
        chat_history = st.session_state.get("chat_messages", [])

        col_ctx, col_detach = st.columns([3, 2])
        with col_ctx:
            if active_plant or active_pred:
                ctx_items = []
                if friendly_crop:
                    ctx_items.append(f"🌱 <strong>{'ಟೊಮೇಟೊ ಪ್ಲಾಟ್:' if is_kn else 'Tomato Plot:'}</strong> {friendly_crop}")
                if active_pred:
                    ctx_items.append(f"🍃 <strong>{'ಇತ್ತೀಚಿನ ಎಲೆ ಪರೀಕ್ಷೆ ಜೋಡಿಸಲಾಗಿದೆ' if is_kn else 'Latest Leaf Check Attached'}</strong>")
                st.markdown(
                    f"""
                    <div class="ag-active-crop-pill" style="margin: 0 0 0.5rem 0;">
                      {'ಸಕ್ರಿಯ ಬೆಳೆ ಮಾಹಿತಿ ಜೋಡಿಸಲಾಗಿದೆ:' if is_kn else 'Active Crop Context Attached:'} {' &nbsp;|&nbsp; '.join(ctx_items)}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div style="font-size: 0.84rem; color: var(--color-text-secondary); padding: 0.25rem 0;">
                      💡 {'ಸಾಮಾನ್ಯ ಕೃಷಿ ಸಲಹಾ ವಿಧಾನ (ಯಾವುದೇ ನಿರ್ದಿಷ್ಟ ಪ್ಲಾಟ್ ಆಯ್ಕೆಯಾಗಿಲ್ಲ).' if is_kn else 'General advisory mode (no specific tomato plot selected).'}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with col_detach:
            act_col1, act_col2 = st.columns(2)
            with act_col1:
                if (active_plant or active_pred) and st.button(
                    "ಪ್ಲಾಟ್ ಬೇರ್ಪಡಿಸಿ" if is_kn else "Clear Plot Link",
                    key="asst_btn_detach_ctx",
                    use_container_width=True,
                    type="secondary",
                ):
                    set_active_plant_id(None)
                    set_active_prediction_id(None)
                    st.rerun()
            with act_col2:
                if chat_history and st.button(
                    "ಸಂಭಾಷಣೆ ಅಳಿಸಿ" if is_kn else "Clear Chat",
                    key="asst_btn_clear_chat",
                    use_container_width=True,
                    type="secondary",
                ):
                    st.session_state["chat_messages"] = []
                    st.rerun()

        st.markdown("<div style='height: 0.35rem;'></div>", unsafe_allow_html=True)

        # Quick Question Suggestion Buttons
        st.markdown(
            f"<span style='font-size:0.82rem; font-weight:700; color:var(--color-secondary);'>"
            f"{'ತ್ವರಿತ ಪ್ರಶ್ನೆಗಳು (ಒತ್ತಿ ಕೇಳಿ):' if is_kn else 'Quick Questions (Tap to Ask):'}</span>",
            unsafe_allow_html=True,
        )

        q_col1, q_col2, q_col3 = st.columns(3)
        preset_q = None

        with q_col1:
            q1_label = "🍃 ಟೊಮೇಟೊ ಲೇಟ್ ಬ್ಲೈಟ್ ಲಕ್ಷಣಗಳೇನು?" if is_kn else "🍃 What are Late Blight symptoms?"
            if st.button(q1_label, key="asst_btn_preset_lb", use_container_width=True, type="secondary"):
                preset_q = (
                    "ಟೊಮೇಟೊ ಲೇಟ್ ಬ್ಲೈಟ್ ಲಕ್ಷಣಗಳೇನು ಮತ್ತು ತಡೆಗಟ್ಟುವುದು ಹೇಗೆ?"
                    if is_kn
                    else "What are the symptoms of Tomato Late Blight and how can I prevent it?"
                )
        with q_col2:
            q2_label = "🌱 ಟ್ರೈಕೋಡರ್ಮಾ ಹೇಗೆ ಬಳಸಬೇಕು?" if is_kn else "🌱 How to use Trichoderma bio-agent?"
            if st.button(q2_label, key="asst_btn_preset_tr", use_container_width=True, type="secondary"):
                preset_q = (
                    "ಟ್ರೈಕೋಡರ್ಮಾ ಜೈವಿಕ ಶಿಲೀಂಧ್ರನಾಶಕವನ್ನು ಟೊಮೇಟೊ ಬೆಳೆಗೆ ಹೇಗೆ ಬಳಸಬೇಕು?"
                    if is_kn
                    else "How should Trichoderma bio-fungicide be used for tomato crop protection?"
                )
        with q_col3:
            q3_label = "💧 ಹನಿ ನೀರಾವರಿ ಏಕೆ ಮುಖ್ಯ?" if is_kn else "💧 How does drip irrigation reduce blight?"
            if st.button(q3_label, key="asst_btn_preset_phi", use_container_width=True, type="secondary"):
                preset_q = (
                    "ಟೊಮೇಟೊ ಎಲೆ ರೋಗಗಳನ್ನು ತಡೆಯಲು ಹನಿ ನೀರಾವರಿ ಮತ್ತು ಸವರುವಿಕೆ ಹೇಗೆ ಸಹಾಯ ಮಾಡುತ್ತದೆ?"
                    if is_kn
                    else "How do drip irrigation and lower leaf pruning help prevent tomato foliar diseases?"
                )

        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)

        # Chat History Rendering
        if len(chat_history) == 0:
            st.markdown(
                f"""
                <div class="ag-card" style="padding: 1.4rem; text-align: center;">
                  <h4 style="color: var(--color-primary); margin-top: 0;">
                    💬 {'ಕ್ರಾಪ್‌ಕೇರ್ ಎಐ ಕೃಷಿ ಸಹಾಯಕಕ್ಕೆ ಸ್ವಾಗತ' if is_kn else 'Welcome to Your AI Agriculture Assistant'}
                  </h4>
                  <p style="font-size: 0.88rem; color: var(--color-text-secondary); max-width: 620px; margin: 0.45rem auto; line-height: 1.6;">
                    {'ನಿಮ್ಮ ಟೊಮೇಟೊ ಬೆಳೆಯ ಎಲೆ ರೋಗದ ಲಕ್ಷಣಗಳು, ತೋಟದ ಸ್ವಚ್ಛತೆ, ಜೈವಿಕ ನಿಯಂತ್ರಣ (ಟ್ರೈಕೋಡರ್ಮಾ) ಅಥವಾ ರೋಗ ತಡೆಗಟ್ಟುವ ಕ್ರಮಗಳ ಬಗ್ಗೆ ಕನ್ನಡ ಅಥವಾ ಇಂಗ್ಲಿಷ್‌ನಲ್ಲಿ ಪ್ರಶ್ನೆ ಕೇಳಿ.' if is_kn else 'Ask questions in Kannada or English about tomato leaf symptoms, field sanitation, organic bio-agents (Trichoderma), or preventive care.'}
                  </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        for msg in chat_history:
            role = msg.get("role")
            content = msg.get("content", "")
            if role == "user":
                st.markdown(
                    f"""
                    <div style="display: flex; justify-content: flex-end; margin-bottom: 0.75rem;">
                      <div style="background: var(--color-primary); color: #FFFFFF; border-radius: 10px; padding: 0.75rem 1.1rem; max-width: 80%; font-size: 0.92rem; line-height: 1.55;">
                        {content}
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div style="display: flex; justify-content: flex-start; margin-bottom: 1rem;">
                      <div style="background: #FFFFFF; border: 1px solid #CBD5E1; border-left: 4px solid var(--color-primary); border-radius: 10px; padding: 1rem 1.25rem; max-width: 88%; font-size: 0.92rem; line-height: 1.65;">
                        {content}
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        # Question Input & Response Dispatch
        user_query = st.chat_input(
            "ನಿಮ್ಮ ಟೊಮೇಟೊ ಬೆಳೆ ಅಥವಾ ರೋಗದ ಬಗ್ಗೆ ಇಲ್ಲಿ ಪ್ರಶ್ನೆ ಟೈಪ್ ಮಾಡಿ..." if is_kn else "Type your question about tomato crop care here...",
            key="asst_chat_input",
        )
        query_to_send = preset_q or user_query

        if query_to_send:
            st.session_state["chat_messages"].append({"role": "user", "content": query_to_send})

            with st.spinner("ಕೃಷಿ ವಿಶ್ವವಿದ್ಯಾಲಯದ ಮಾಹಿತಿ ಭಂಡಾರದಿಂದ ಉತ್ತರ ಸಿದ್ಧಪಡಿಸಲಾಗುತ್ತಿದೆ..." if is_kn else "Preparing grounded agricultural guidance..."):
                try:
                    clean_q_lower = query_to_send.strip().lower().rstrip("?!.,")
                    greetings = {"hi", "hii", "hiii", "hello", "hey", "namaskara", "namaste", "ನಮಸ್ಕಾರ", "ನಮಸ್ತೆ", "ಹಲೋ"}

                    if clean_q_lower in greetings:
                        if is_kn:
                            ans_text = (
                                "ನಮಸ್ಕಾರ! ನಾನು ಕ್ರಾಪ್‌ಕೇರ್ ಎಐ ಕೃಷಿ ಸಲಹಾ ಸಹಾಯಕ.\n\n"
                                "ನಿಮ್ಮ ಟೊಮೇಟೊ ಬೆಳೆಯ ಎಲೆ ರೋಗದ ಲಕ್ಷಣಗಳು (ಲೇಟ್ ಬ್ಲೈಟ್, ಅರ್ಲಿ ಬ್ಲೈಟ್, ಸೆಪ್ಟೋರಿಯಾ, ಬ್ಯಾಕ್ಟೀರಿಯಲ್ ಸ್ಪಾಟ್), "
                                "ಜೈವಿಕ ನಿಯಂತ್ರಣ ಕ್ರಮಗಳು (ಟ್ರೈಕೋಡರ್ಮಾ), ಹನಿ ನೀರಾವರಿ ಅಥವಾ ತೋಟದ ಆರೈಕೆಯ ಬಗ್ಗೆ ಪ್ರಶ್ನೆಗಳನ್ನು ಕೇಳಬಹುದು.\n\n"
                                "ನಾನು ನಿಮಗೆ ಹೇಗೆ ಸಹಾಯ ಮಾಡಲಿ?"
                            )
                        else:
                            ans_text = (
                                "Hello! I am the CROPCARE AI Agricultural Assistant.\n\n"
                                "You can ask me questions about tomato leaf diseases (Late Blight, Early Blight, Septoria Leaf Spot, Bacterial Spot), "
                                "organic biological practices (Trichoderma), drip irrigation, or preventive field sanitation.\n\n"
                                "How can I help with your tomato crop today?"
                            )
                    else:
                        api_resp = client.query_assistant(
                            query=query_to_send,
                            plant_id=active_plant or None,
                        )
                        if not api_resp.get("success") or not isinstance(api_resp.get("data"), dict):
                            err_detail = api_resp.get("error") or (
                                "ಸಲಹಾ ಸೇವೆಯನ್ನು ಸಂಪರ್ಕಿಸಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ."
                                if is_kn
                                else "Unable to reach the agricultural assistant service."
                            )
                            ans_text = err_detail
                        else:
                            res_data = api_resp["data"]
                            ans_text = res_data.get("advisory_kannada", "")

                            # Format institutional citations cleanly without cryptic internal IDs when title/org exist
                            citations = res_data.get("citations") or []
                            if citations:
                                citation_lines = []
                                for c in citations:
                                    if isinstance(c, dict):
                                        cid = c.get("id") or "Source"
                                        ctitle = c.get("title", "")
                                        corg = c.get("org", "")
                                        cyear = c.get("year", "")
                                        parts = [p for p in [ctitle, corg, str(cyear) if cyear else ""] if p]
                                        desc = " — ".join(parts)
                                        if desc:
                                            citation_lines.append(f"**{corg or cid}**: {desc}")
                                        else:
                                            citation_lines.append(f"**{cid}**")
                                    elif isinstance(c, str):
                                        citation_lines.append(c)

                                if citation_lines:
                                    header = "### 🏛️ ಆಧಾರಿತ ಕೃಷಿ ಸಂಶೋಧನಾ ಮೂಲಗಳು:" if is_kn else "### 🏛️ Verified Agricultural Sources:"
                                    ans_text += f"\n\n---\n{header}\n" + "\n".join(f"- {c}" for c in citation_lines)

                            prov_info = res_data.get("provider_info") or {}
                            prov_name = prov_info.get("provider", "unknown")
                            prov_model = prov_info.get("model", "")
                            if res_data.get("status") == "ERROR":
                                err_note = (
                                    f"\n\n*⚠️ ಸೇವಾ ಸ್ಥಿತಿ: {prov_name} ತಾತ್ಕಾಲಿಕವಾಗಿ ಲಭ್ಯವಿಲ್ಲ.*"
                                    if is_kn
                                    else f"\n\n*⚠️ Provider status: `{prov_name}` unavailable ({res_data.get('status')}).*"
                                )
                                ans_text += err_note
                            elif prov_name:
                                model_suffix = f" (`{prov_model}`)" if prov_model else ""
                                ans_text += f"\n\n*AI Provider: `{prov_name}`{model_suffix}*"

                except Exception as exc:
                    logger.exception(f"Assistant execution error: {traceback.format_exc()}")
                    if is_kn:
                        ans_text = (
                            f"ಕ್ಷಮಿಸಿ, ಸಲಹಾ ಸೇವೆಯಲ್ಲಿ ತಾತ್ಕಾಲಿಕ ತಾಂತ್ರಿಕ ದೋಷ ಕಂಡುಬಂದಿದೆ ({type(exc).__name__}). "
                            "ದಯವಿಟ್ಟು ಸ್ವಲ್ಪ ಸಮಯದ ನಂತರ ಪುನಃ ಪ್ರಯತ್ನಿಸಿ."
                        )
                    else:
                        ans_text = (
                            f"Sorry, an unexpected error occurred while processing your query ({type(exc).__name__}). "
                            "Please try again."
                        )

            st.session_state["chat_messages"].append({"role": "assistant", "content": ans_text})
            st.rerun()

    with tab_guides:
        render_knowledge_guides_section(lang)
