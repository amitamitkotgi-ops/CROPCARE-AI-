"""
CROPCARE AI — Crop Care Guides & Agricultural Knowledge Library
Used inside Screen 7 (AI Agriculture Assistant — Tab 2: Crop Care Guides) and directly via route 'library'.

Features:
  - Functional real-time search filter (filters disease guides and agronomy practices in Kannada & English)
  - Hides raw internal document codes (like DOC-KB-001, SRC-ICAR-IIHR-01) from farmer cards
  - Enforces safety: Withholds unverified chemical prescriptions and highlights mandatory KVK consultation & antibiotic prohibition
"""

import streamlit as st
from frontend.utils.formatting import render_empty_state, render_page_header
from frontend.utils.state import get_language


def render_knowledge_guides_section(lang: str) -> None:
    """
    Renders the searchable Crop Care Guides & Institutional Source section.
    """
    is_kn = lang == "kn"

    search_q = st.text_input(
        "🔍 ರೋಗ ಅಥವಾ ಬೇಸಾಯ ವಿಷಯವನ್ನು ಹುಡುಕಿ:" if is_kn else "🔍 Search Disease or Crop Care Topic:",
        placeholder=(
            "ಉದಾ: ಲೇಟ್ ಬ್ಲೈಟ್, ಟ್ರೈಕೋಡರ್ಮಾ, ಹನಿ ನೀರಾವರಿ, Late Blight, Trichoderma, Drip..."
            if is_kn
            else "e.g. Late Blight, Early Blight, Trichoderma, Drip Irrigation, Staking..."
        ),
        key="lib_search_input",
    )
    query_norm = (search_q or "").strip().lower()

    st.markdown("<div style='height: 0.65rem;'></div>", unsafe_allow_html=True)

    tab_dis, tab_agro, tab_sources = st.tabs([
        "🍃 " + ("ಟೊಮೇಟೊ ರೋಗಗಳ ಪರಿಚಯ (Disease Guides)" if is_kn else "Tomato Disease Guides"),
        "🌱 " + ("ಬೇಸಾಯ ಮತ್ತು ತಡೆಗಟ್ಟುವ ಕ್ರಮಗಳು (Farm Practices)" if is_kn else "Preventive Farm Practices"),
        "🏛️ " + ("ಕೃಷಿ ವಿಶ್ವವಿದ್ಯಾಲಯದ ಮೂಲಗಳು (Verified Sources)" if is_kn else "Institutional Sources"),
    ])

    with tab_dis:
        monographs = [
            {
                "en_title": "Tomato Late Blight (Phytophthora infestans)",
                "kn_title": "ತಡವಾದ ಕರಗು ರೋಗ — ಲೇಟ್ ಬ್ಲೈಟ್ (Late Blight)",
                "en_weather": "Cool temperatures (12–20°C), high relative humidity (>90%), persistent fog or rain.",
                "kn_weather": "ತಂಪಾದ ಹವಾಮಾನ (12–20°C), ಹೆಚ್ಚಿನ ಗಾಳಿ ತೇವಾಂಶ (>90%), ಸತತ ಮಳೆ ಅಥವಾ ಇಬ್ಬನಿ.",
                "en_care": "Prune and destroy infected lower leaves outside the field. Avoid overhead watering. Consult your local KVK officer for CIBRC-registered preventive fungicide guidance and PHI compliance.",
                "kn_care": "ರೋಗಬಾಧಿತ ಕೆಳಭಾಗದ ಎಲೆಗಳನ್ನು ಕತ್ತರಿಸಿ ತೋಟದಿಂದ ಹೊರಗೆ ಹಾಕಿ ನಾಶಪಡಿಸಿ. ಎಲೆಗಳ ಮೇಲೆ ನೀರು ಸಿಂಪಡಿಸಬೇಡಿ. CIBRC ನೋಂದಾಯಿತ ಶಿಲೀಂಧ್ರನಾಶಕ ಮತ್ತು ಕಾಯುವ ಅವಧಿ (PHI) ಸಲಹೆಗಾಗಿ ನಿಮ್ಮ ಸ್ಥಳೀಯ KVK ಅಧಿಕಾರಿಯನ್ನು ಸಂಪರ್ಕಿಸಿ.",
            },
            {
                "en_title": "Tomato Early Blight (Alternaria solani)",
                "kn_title": "ಮುಂಚಿನ ಕರಗು ರೋಗ — ಅರ್ಲಿ ಬ್ಲೈಟ್ (Early Blight)",
                "en_weather": "Warm humid weather (24–30°C) with alternating wet and dry periods.",
                "kn_weather": "ಬೆಚ್ಚಗಿನ ಮತ್ತು ತೇವಾಂಶವುಳ್ಳ ಹವಾಮಾನ (24–30°C) ಹಾಗೂ ಬಿಟ್ಟು ಬಿಟ್ಟು ಬರುವ ಮಳೆ.",
                "en_care": "Remove older spotted basal leaves, maintain balanced nutrition, and use ICAR-IIHR documented Trichoderma harzianum bio-agent or seek KVK guidance.",
                "kn_care": "ಕೆಳಭಾಗದ ಹಳೆಯ ಚುಕ್ಕೆ ಎಲೆಗಳನ್ನು ತೆಗೆದುಹಾಕಿ, ಸಮತೋಲಿತ ಪೋಷಕಾಂಶ ನೀಡಿ ಮತ್ತು ICAR-IIHR ದಾಖಲಿತ ಟ್ರೈಕೋಡರ್ಮಾ ಜೈವಿಕ ಶಿಲೀಂಧ್ರನಾಶಕ ಬಳಸಿ ಅಥವಾ KVK ಸಲಹೆ ಪಡೆಯಿರಿ.",
            },
            {
                "en_title": "Bacterial Spot (Xanthomonas campestris)",
                "kn_title": "ಬ್ಯಾಕ್ಟೀರಿಯಾ ಕಲೆ ರೋಗ (Bacterial Spot)",
                "en_weather": "Warm temperatures (25–30°C) combined with wind-driven rain splash.",
                "kn_weather": "ಬೆಚ್ಚಗಿನ ತಾಪಮಾನ (25–30°C) ಮತ್ತು ಗಾಳಿಯೊಂದಿಗೆ ಬೀಳುವ ಮಳೆಯ ಹನಿಗಳು.",
                "en_care": "Use certified disease-free seeds, use drip irrigation, and consult KVK for copper-based protection. Agricultural antibiotics (Streptomycin) are strictly prohibited by law.",
                "kn_care": "ರೋಗಮುಕ್ತ ದೃಢೀಕೃತ ಬೀಜಗಳನ್ನು ಬಳಸಿ, ಹನಿ ನೀರಾವರಿ ಅಳವಡಿಸಿ ಮತ್ತು KVK ಸಲಹೆ ಪಡೆಯಿರಿ. ಟೊಮೇಟೊ ಬೆಳೆಗೆ ಆ್ಯಂಟಿಬಯೋಟಿಕ್ (ಸ್ಟ್ರೆಪ್ಟೊಮೈಸಿನ್) ಬಳಕೆ ಕಾನೂನುಬಾಹಿರ.",
            },
            {
                "en_title": "Septoria Leaf Spot (Septoria lycopersici)",
                "kn_title": "ಸೆಪ್ಟೋರಿಯಾ ಎಲೆ ಚುಕ್ಕೆ ರೋಗ (Septoria Leaf Spot)",
                "en_weather": "Moderate temperatures (20–25°C) with prolonged leaf wetness.",
                "kn_weather": "ಮಧ್ಯಮ ತಾಪಮಾನ (20–25°C) ಮತ್ತು ಎಲೆಗಳ ಮೇಲೆ ದೀರ್ಘಕಾಲ ಇರುವ ತೇವಾಂಶ.",
                "en_care": "Stake plants for airflow, keep lower 30 cm foliage clean, rotate with non-solanaceous crops, and consult KVK extension specialists.",
                "kn_care": "ಗಾಳಿಯಾಡಲು ಗಿಡಗಳಿಗೆ ಆಸರೆ ನೀಡಿ, ಕೆಳಭಾಗದ 30 ಸೆಂ.ಮೀ ಎಲೆಗಳನ್ನು ಸ್ವಚ್ಛವಾಗಿಡಿ ಮತ್ತು ಬೆಳೆ ಪರಿವರ್ತನೆ ಅನುಸರಿಸಿ.",
            },
            {
                "en_title": "Healthy Tomato Crop Care (Solanum lycopersicum)",
                "kn_title": "ಆರೋಗ್ಯಕರ ಟೊಮೇಟೊ ಬೆಳೆ ಪೋಷಣೆ (Healthy Crop Care)",
                "en_weather": "Well-drained red loamy soil, warm sunlight, and low canopy humidity.",
                "kn_weather": "ನೀರು ಬಸಿದು ಹೋಗುವ ಕೆಂಪು ಗೋಡು ಮಣ್ಣು, ಉತ್ತಮ ಬಿಸಿಲು ಮತ್ತು ಕಡಿಮೆ ತೇವಾಂಶ.",
                "en_care": "Irrigate via drip in morning hours, apply farmyard manure enriched with Trichoderma, and inspect leaves weekly.",
                "kn_care": "ಬೆಳಿಗ್ಗೆ ಸಮಯದಲ್ಲಿ ಹನಿ ನೀರಾವರಿ ನೀಡಿ, ಟ್ರೈಕೋಡರ್ಮಾ ಬೆರೆಸಿದ ಕೊಟ್ಟಿಗೆ ಗೊಬ್ಬರ ಬಳಸಿ ಮತ್ತು ವಾರಕ್ಕೊಮ್ಮೆ ಎಲೆಗಳನ್ನು ಪರೀಕ್ಷಿಸಿ.",
            },
        ]

        filtered_monographs = [
            m for m in monographs
            if not query_norm
            or query_norm in m["en_title"].lower()
            or query_norm in m["kn_title"].lower()
            or query_norm in m["en_weather"].lower()
            or query_norm in m["kn_weather"].lower()
            or query_norm in m["en_care"].lower()
            or query_norm in m["kn_care"].lower()
        ]

        if len(filtered_monographs) == 0:
            render_empty_state(
                "ಯಾವುದೇ ರೋಗ ಮಾಹಿತಿ ಕಂಡುಬಂದಿಲ್ಲ" if is_kn else "No Matching Disease Guides Found",
                f"'{search_q}' ಪದಕ್ಕೆ ಹೊಂದುವ ಮಾಹಿತಿ ಇಲ್ಲ. ದಯವಿಟ್ಟು ಬೇರೆ ಪದವನ್ನು ಹುಡುಕಿ."
                if is_kn
                else f"No disease guide matched '{search_q}'. Try clearing the search box.",
                icon="🔍",
            )
        else:
            for m in filtered_monographs:
                title_txt = m["kn_title"] if is_kn else m["en_title"]
                weather_txt = m["kn_weather"] if is_kn else m["en_weather"]
                care_txt = m["kn_care"] if is_kn else m["en_care"]
                with st.expander(f"🍃 {title_txt}", expanded=bool(query_norm)):
                    st.markdown(
                        f"""
                        <div style="font-size: 0.88rem; color: var(--color-text-secondary); line-height: 1.65;">
                          <div>☁️ <strong>{'ರೋಗ ಹರಡುವ ಹವಾಮಾನ:' if is_kn else 'Favorable Weather:'}</strong> {weather_txt}</div>
                          <div style="margin-top: 0.45rem;">🌱 <strong>{'ತಡೆಗಟ್ಟುವಿಕೆ ಮತ್ತು ಆರೈಕೆ:' if is_kn else 'Prevention & Care Guidance:'}</strong> {care_txt}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    with tab_agro:
        guides = [
            {
                "en_title": "Drip Irrigation & Canopy Moisture Management",
                "kn_title": "ಹನಿ ನೀರಾವರಿ ಮತ್ತು ತೇವಾಂಶ ನಿಯಂತ್ರಣ",
                "en_body": "Avoid overhead sprinkler watering. Schedule drip irrigation during morning hours so the topsoil dries before nightfall, keeping canopy humidity below fungal infection levels.",
                "kn_body": "ಎಲೆಗಳ ಮೇಲೆ ನೀರು ಬೀಳುವ ಸ್ಪ್ರಿಂಕ್ಲರ್ ನೀರಾವರಿ ತಪ್ಪಿಸಿ. ಬೆಳಿಗ್ಗೆ ಸಮಯದಲ್ಲಿ ಹನಿ ನೀರಾವರಿ ನೀಡುವುದರಿಂದ ರಾತ್ರಿಯ ವೇಳೆಗೆ ಮಣ್ಣಿನ ಮೇಲ್ಭಾಗ ಒಣಗಿ ಶಿಲೀಂಧ್ರ ರೋಗಗಳ ಅಪಾಯ ಕಡಿಮೆಯಾಗುತ್ತದೆ.",
            },
            {
                "en_title": "Vine Staking, Pruning & Crop Rotation",
                "kn_title": "ಬಳ್ಳಿಗೆ ಆಸರೆ ನೀಡುವುದು, ಸವರುವಿಕೆ ಮತ್ತು ಬೆಳೆ ಪರಿವರ್ತನೆ",
                "en_body": "Stake tomato vines 3–4 weeks after transplanting. Keep the bottom 30 cm foliage pruned for air circulation. Do not plant tomatoes immediately after potato, chili, or brinjal.",
                "kn_body": "ನಾಟಿ ಮಾಡಿದ 3–4 ವಾರಗಳ ನಂತರ ಟೊಮೇಟೊ ಗಿಡಗಳಿಗೆ ಆಸರೆ (Staking) ನೀಡಿ. ಗಾಳಿಯಾಡಲು ಕೆಳಭಾಗದ 30 ಸೆಂ.ಮೀ ಎಲೆಗಳನ್ನು ಕತ್ತರಿಸಿ. ಆಲೂಗಡ್ಡೆ, ಮೆಣಸಿನಕಾಯಿ ಅಥವಾ ಬದನೆ ಬೆಳೆದ ತಕ್ಷಣ ಟೊಮೇಟೊ ಬೆಳೆಯಬೇಡಿ.",
            },
            {
                "en_title": "Field Safety, Personal Protective Gear (PPE) & PHI Compliance",
                "kn_title": "ಸಿಂಪಡಣಾ ಸುರಕ್ಷತೆ (PPE) ಮತ್ತು ಕಟಾವಿಗೆ ಮುನ್ನ ಕಾಯುವ ಅವಧಿ (PHI)",
                "en_body": "Always wear protective gloves, mask, and eye protection when applying any KVK-recommended product. Strictly observe the Pre-Harvest Interval (PHI) before harvesting tomatoes for market.",
                "kn_body": "ಕೃಷಿ ಅಧಿಕಾರಿಗಳು ಶಿಫಾರಸು ಮಾಡಿದ ಯಾವುದೇ ದ್ರಾವಣ ಸಿಂಪಡಿಸುವಾಗ ಕೈಗವಸು, ಮಾಸ್ಕ್ ಮತ್ತು ಕನ್ನಡಕ ಧರಿಸಿ. ಮಾರುಕಟ್ಟೆಗೆ ಟೊಮೇಟೊ ಕಟಾವು ಮಾಡುವ ಮೊದಲು ಕಾಯುವ ಅವಧಿಯನ್ನು (PHI) ಕಡ್ಡಾಯವಾಗಿ ಪಾಲಿಸಿ.",
            },
        ]

        filtered_guides = [
            g for g in guides
            if not query_norm
            or query_norm in g["en_title"].lower()
            or query_norm in g["kn_title"].lower()
            or query_norm in g["en_body"].lower()
            or query_norm in g["kn_body"].lower()
        ]

        if len(filtered_guides) == 0:
            render_empty_state(
                "ಯಾವುದೇ ಬೇಸಾಯ ಮಾರ್ಗದರ್ಶಿ ಕಂಡುಬಂದಿಲ್ಲ" if is_kn else "No Matching Farm Guides Found",
                f"'{search_q}' ಪದಕ್ಕೆ ಹೊಂದುವ ಬೇಸಾಯ ಮಾರ್ಗದರ್ಶಿ ಇಲ್ಲ."
                if is_kn
                else f"No farm practice guide matched '{search_q}'.",
                icon="🔍",
            )
        else:
            for g in filtered_guides:
                g_title = g["kn_title"] if is_kn else g["en_title"]
                g_body = g["kn_body"] if is_kn else g["en_body"]
                with st.expander(f"📘 {g_title}", expanded=bool(query_norm)):
                    st.markdown(
                        f"""
                        <div style="font-size: 0.88rem; color: var(--color-text-secondary); line-height: 1.65;">
                          {g_body}
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

    with tab_sources:
        st.markdown(
            f"""
            <div class="ag-card">
              <h4 style="color: var(--color-primary); margin-top: 0;">
                🏛️ {'ಅಧಿಕೃತ ಕೃಷಿ ವಿಶ್ವವಿದ್ಯಾಲಯ ಮತ್ತು ಸಂಶೋಧನಾ ಸಂಸ್ಥೆಗಳ ಮೂಲಗಳು' if is_kn else 'Verified Agricultural Research & University Sources'}
              </h4>
              <p style="font-size: 0.88rem; color: var(--color-text-secondary); margin-bottom: 0.85rem;">
                {'ಕ್ರಾಪ್‌ಕೇರ್ ಎಐ ವೇದಿಕೆಯ ಎಲ್ಲಾ ಬೇಸಾಯ ಮಾರ್ಗಸೂಚಿಗಳು ಕೆಳಗಿನ ಅಧಿಕೃತ ಕೃಷಿ ಸಂಸ್ಥೆಗಳ ಪ್ರಕಟಣೆಗಳನ್ನು ಆಧರಿಸಿವೆ:' if is_kn else 'All crop care guidelines in CROPCARE AI are grounded in published bulletins from these institutions:'}
              </p>
              <div style="font-size: 0.86rem; line-height: 1.85; color: var(--color-text-primary);">
                <div>🏛️ <strong>ICAR-IIHR Bengaluru:</strong> Indian Institute of Horticultural Research — Tomato Package of Practices</div>
                <div>🏛️ <strong>UAS Dharwad:</strong> University of Agricultural Sciences, Dharwad — Krishiplaza / Tomato Crop Protection Guide</div>
                <div>🏛️ <strong>UAS Bangalore (GKVK):</strong> University of Agricultural Sciences, Bengaluru — Integrated Pest & Disease Management</div>
                <div>📜 <strong>CIBRC Directory:</strong> Central Insecticides Board & Registration Committee — Registered Formulations & PHI Standards</div>
                <div>☁️ <strong>Open-Meteo Agro API:</strong> Hourly Agro-Meteorological Telemetry Service</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_library_view() -> None:
    """Standalone route handler for 'library' preserving backward compatibility."""
    lang = get_language()
    is_kn = lang == "kn"

    title = "ಕೃಷಿ ಮಾರ್ಗದರ್ಶಿಗಳು ಮತ್ತು ಜ್ಞಾನ ಭಂಡಾರ" if is_kn else "Crop Care Guides & Knowledge Library"
    subtitle = (
        "ICAR-IIHR ಮತ್ತು ಕೃಷಿ ವಿಶ್ವವಿದ್ಯಾಲಯಗಳ ಆಧಾರಿತ ಟೊಮೇಟೊ ರೋಗ ಮತ್ತು ಬೇಸಾಯ ಮಾರ್ಗದರ್ಶಿಗಳು"
        if is_kn
        else "Searchable tomato disease guides and preventive practices grounded in ICAR-IIHR and UAS literature"
    )
    render_page_header(title, subtitle, badge_type="mode")
    render_knowledge_guides_section(lang)
