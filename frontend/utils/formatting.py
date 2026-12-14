"""
CROPCARE AI — Formatting, Localization & Reusable UI Components (Phase 11.4 Stage 1)
Bilingual translations (English & Kannada), friendly crop formatters (zero raw IDs),
status badge renderers, metric cards, and empty/error/offline/unavailable state helpers.
"""

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional
import streamlit as st
from frontend.utils.state import get_language


# =============================================================================
# Bilingual Localization Dictionary
# =============================================================================

TRANSLATIONS: Dict[str, Dict[str, str]] = {
    # Brand & Navigation
    "app_title": {
        "en": "CROPCARE AI",
        "kn": "ಕ್ರಾಪ್‌ಕೇರ್ ಎಐ",
    },
    "app_subtitle": {
        "en": "Tomato Disease Detection & Agricultural Advisory",
        "kn": "ಟೊಮೇಟೊ ಎಲೆ ರೋಗ ಪತ್ತೆ ಮತ್ತು ಕೃಷಿ ಸಲಹಾ ಸಹಾಯಕ",
    },
    "operating_mode": {
        "en": "Local Single-Farm Mode",
        "kn": "ಸ್ಥಳೀಯ ತೋಟ ನಿರ್ವಹಣಾ ವಿಧಾನ",
    },
    "farmer_menu_header": {
        "en": "Farmer Navigation",
        "kn": "ರೈತರ ಮುಖ್ಯ ಮೆನು",
    },
    # Six Approved Main Farmer Navigation Items:
    # Home, Detect Disease, My Farm, History, AI Assistant, Profile
    "nav_home": {
        "en": "Home",
        "kn": "ಮುಖಪುಟ",
    },
    "nav_detect": {
        "en": "Detect Disease",
        "kn": "ರೋಗ ಪತ್ತೆ",
    },
    "nav_my_farm": {
        "en": "My Farm",
        "kn": "ನನ್ನ ತೋಟ",
    },
    "nav_history": {
        "en": "History",
        "kn": "ಇತಿಹಾಸ",
    },
    "nav_assistant": {
        "en": "AI Assistant",
        "kn": "ಎಐ ಸಹಾಯಕ",
    },
    "nav_profile": {
        "en": "Profile",
        "kn": "ಪ್ರೊಫೈಲ್",
    },
    # Separated Administrative / Expert Portal Navigation Label
    "nav_expert_portal": {
        "en": "Extension Officer / Expert Portal",
        "kn": "ಕೃಷಿ ಅಧಿಕಾರಿ / ತಜ್ಞರ ವಿಭಾಗ",
    },
    "expert_section_label": {
        "en": "Administrative & Expert Access",
        "kn": "ಕೃಷಿ ತಜ್ಞರ ವಿಭಾಗ (ಪ್ರತ್ಯೇಕ)",
    },
    # Legacy Cluster & Page Keys (Preserved for 100% Backward Compatibility)
    "cluster_core": {
        "en": "Core Operations",
        "kn": "ಮುಖ್ಯ ಕಾರ್ಯಾಚರಣೆಗಳು",
    },
    "cluster_crop": {
        "en": "Crop Management",
        "kn": "ಬೆಳೆ ನಿರ್ವಹಣೆ",
    },
    "cluster_field": {
        "en": "Field Intelligence",
        "kn": "ಕ್ಷೇತ್ರ ಗುಪ್ತಚರ ಮತ್ತು ಹವಾಮಾನ",
    },
    "cluster_advisory": {
        "en": "Advisory & Knowledge",
        "kn": "ಸಲಹೆ ಮತ್ತು ಜ್ಞಾನ ಭಂಡಾರ",
    },
    "page_home": {
        "en": "Welcome & Onboarding",
        "kn": "ಸ್ವಾಗತ ಮತ್ತು ಪರಿಚಯ",
    },
    "page_dashboard": {
        "en": "Home Dashboard",
        "kn": "ಮುಖಪುಟ ಡ್ಯಾಶ್‌ಬೋರ್ಡ್",
    },
    "page_detection": {
        "en": "Detect Disease",
        "kn": "ಎಲೆ ರೋಗ ಪತ್ತೆ",
    },
    "page_diagnosis": {
        "en": "Diagnosis Result",
        "kn": "ರೋಗನಿರ್ಣಯ ಫಲಿತಾಂಶ",
    },
    "page_plants": {
        "en": "My Farm",
        "kn": "ನನ್ನ ತೋಟ",
    },
    "page_progression": {
        "en": "History & Plant Health",
        "kn": "ಇತಿಹಾಸ ಮತ್ತು ಬೆಳೆ ಆರೋಗ್ಯ",
    },
    "page_environmental": {
        "en": "Weather & Disease Risk",
        "kn": "ಹವಾಮಾನ ರೋಗ ಅಪಾಯ",
    },
    "page_geospatial": {
        "en": "Expert Outbreak Surveillance",
        "kn": "ತಜ್ಞರ ಪ್ರಾದೇಶಿಕ ರೋಗ ಕಣ್ಗಾವಲು",
    },
    "page_assistant": {
        "en": "AI Agriculture Assistant",
        "kn": "ಎಐ ಕೃಷಿ ಸಹಾಯಕ",
    },
    "page_library": {
        "en": "Crop Care Guides",
        "kn": "ಕೃಷಿ ಮಾರ್ಗದರ್ಶಿಗಳು",
    },
    "page_profile": {
        "en": "Profile & Settings",
        "kn": "ಪ್ರೊಫೈಲ್ ಮತ್ತು ಸೆಟ್ಟಿಂಗ್ಸ್",
    },
    # Status & Provenance
    "status_verified": {
        "en": "EXPERT VERIFIED",
        "kn": "ತಜ್ಞರಿಂದ ದೃಢೀಕರಿಸಲಾಗಿದೆ",
    },
    "status_prediction": {
        "en": "AI PREDICTION (UNVERIFIED)",
        "kn": "ಎಐ ಅಂದಾಜು (ಪರಿಶೀಲಿಸಿಲ್ಲ)",
    },
    "status_healthy": {
        "en": "HEALTHY",
        "kn": "ಆರೋಗ್ಯಕರ",
    },
    "status_stable": {
        "en": "STABLE",
        "kn": "ಸ್ಥಿರವಾಗಿದೆ",
    },
    "status_improving": {
        "en": "IMPROVING",
        "kn": "ಗುಣಮುಖವಾಗುತ್ತಿದೆ",
    },
    "status_worsening": {
        "en": "WORSENING",
        "kn": "ಹೆಚ್ಚಾಗುತ್ತಿದೆ",
    },
    # Detection workflow (Phase 11.3 / 11.4 keys)
    "upload_title": {
        "en": "Detect Tomato Leaf Disease",
        "kn": "ಟೊಮೇಟೊ ಎಲೆ ರೋಗ ಪತ್ತೆ",
    },
    "upload_subtitle": {
        "en": "Upload a clear close-up photo of one tomato leaf to check for disease and get care guidance",
        "kn": "ರೋಗ ಪತ್ತೆಹಚ್ಚಲು ಮತ್ತು ಆರೈಕೆ ಸಲಹೆ ಪಡೆಯಲು ಒಂದು ಟೊಮೇಟೊ ಎಲೆಯ ಸ್ಪಷ್ಟ ಫೋಟೋವನ್ನು ಅಪ್‌ಲೋಡ್ ಮಾಡಿ",
    },
    "photo_guidelines": {
        "en": "How to Take a Good Leaf Photo",
        "kn": "ಉತ್ತಮ ಎಲೆಯ ಫೋಟೋ ತೆಗೆಯುವ ವಿಧಾನ",
    },
    "select_leaf": {
        "en": "Select Leaf Photograph",
        "kn": "ಎಲೆಯ ಫೋಟೋ ಆಯ್ಕೆಮಾಡಿ",
    },
    "upload_formats": {
        "en": "Accepted: JPG, PNG, WEBP · Max 15 MB",
        "kn": "ಸ್ವೀಕೃತ: JPG, PNG, WEBP · ಗರಿಷ್ಠ 15 MB",
    },
    "link_plant": {
        "en": "Select Your Tomato Plot / Crop (Optional):",
        "kn": "ನಿಮ್ಮ ಟೊಮೇಟೊ ಬೆಳೆ / ಪ್ಲಾಟ್ ಆಯ್ಕೆಮಾಡಿ (ಐಚ್ಛಿಕ):",
    },
    "no_plant_link": {
        "en": "— General Leaf Check (Not linked to a plot) —",
        "kn": "— ಸಾಮಾನ್ಯ ಎಲೆ ಪರೀಕ್ಷೆ (ಯಾವುದೇ ಪ್ಲಾಟ್‌ಗೆ ಲಿಂಕ್ ಮಾಡಬೇಡಿ) —",
    },
    "privacy_consent": {
        "en": "Save this leaf photo to track plant health progress over time and allow anonymous disease research (exact GPS is never shared)",
        "kn": "ಬೆಳೆಯ ಆರೋಗ್ಯ ಪ್ರಗತಿಯನ್ನು ಹೋಲಿಸಲು ಮತ್ತು ಅನಾಮಧೇಯ ರೋಗ ಸಂಶೋಧನೆಗಾಗಿ ಈ ಎಲೆಯ ಫೋಟೋ ಉಳಿಸಲು ಒಪ್ಪುತ್ತೇನೆ (ನಿಖರ GPS ಹಂಚಿಕೊಳ್ಳಲಾಗುವುದಿಲ್ಲ)",
    },
    "pre_flight": {
        "en": "Photo Quality Check",
        "kn": "ಫೋಟೋ ಗುಣಮಟ್ಟದ ಪರಿಶೀಲನೆ",
    },
    "run_diagnosis": {
        "en": "Check Leaf for Disease Now",
        "kn": "ಈಗ ಎಲೆ ರೋಗ ಪರೀಕ್ಷಿಸಿ",
    },
    "diagnosing": {
        "en": "Checking your tomato leaf photo... Please wait a few seconds.",
        "kn": "ನಿಮ್ಮ ಟೊಮೇಟೊ ಎಲೆಯ ಫೋಟೋವನ್ನು ಪರಿಶೀಲಿಸಲಾಗುತ್ತಿದೆ... ದಯವಿಟ್ಟು ಕೆಲವು ಸೆಕೆಂಡು ಕಾಯಿರಿ.",
    },
    "diagnosis_complete": {
        "en": "Leaf check complete! Opening your diagnosis report...",
        "kn": "ಎಲೆ ಪರೀಕ್ಷೆ ಪೂರ್ಣಗೊಂಡಿದೆ! ನಿಮ್ಮ ರೋಗನಿರ್ಣಯ ವರದಿಯನ್ನು ತೆರೆಯಲಾಗುತ್ತಿದೆ...",
    },
    "diagnosis_failed": {
        "en": "Could Not Complete Leaf Check",
        "kn": "ಎಲೆ ಪರೀಕ್ಷೆ ಪೂರ್ಣಗೊಳಿಸಲು ಸಾಧ್ಯವಾಗಲಿಲ್ಲ",
    },
    "view_diagnosis": {
        "en": "View Full Diagnosis Report",
        "kn": "ಸಂಪೂರ್ಣ ರೋಗನಿರ್ಣಯ ವರದಿ ನೋಡಿ",
    },
    "ask_assistant": {
        "en": "Ask AI Agriculture Assistant",
        "kn": "ಎಐ ಕೃಷಿ ಸಹಾಯಕರಿಗೆ ಕೇಳಿ",
    },
    "diagnose_another": {
        "en": "Check Another Leaf",
        "kn": "ಮತ್ತೊಂದು ಎಲೆ ಪರೀಕ್ಷಿಸಿ",
    },
    "validation_pass": {
        "en": "Photo quality check passed — Ready to analyze",
        "kn": "ಫೋಟೋ ಗುಣಮಟ್ಟ ಸರಿಯಾಗಿದೆ — ಪರೀಕ್ಷೆಗೆ ಸಿದ್ಧವಾಗಿದೆ",
    },
    "validation_fail_size": {
        "en": "Image exceeds 15 MB limit. Please choose a smaller photo.",
        "kn": "ಚಿತ್ರ 15 MB ಮಿತಿ ಮೀರಿದೆ. ದಯವಿಟ್ಟು ಸಣ್ಣ ಫೋಟೋ ಬಳಸಿ.",
    },
    "validation_fail_dim": {
        "en": "Photo is too small (minimum 224×224 pixels). Please take a clearer, closer photo.",
        "kn": "ಫೋಟೋ ತುಂಬಾ ಚಿಕ್ಕದಾಗಿದೆ (ಕನಿಷ್ಠ 224×224 ಪಿಕ್ಸೆಲ್). ದಯವಿಟ್ಟು ಹತ್ತಿರದಿಂದ ಸ್ಪಷ್ಟ ಫೋಟೋ ತೆಗೆಯಿರಿ.",
    },
    "validation_fail_corrupt": {
        "en": "Cannot read this image file. Please select a valid JPG, PNG, or WEBP photo.",
        "kn": "ಈ ಚಿತ್ರ ಫೈಲ್ ಓದಲಾಗುತ್ತಿಲ್ಲ. ದಯವಿಟ್ಟು ಸರಿಯಾದ JPG, PNG ಅಥವಾ WEBP ಫೋಟೋ ಆಯ್ಕೆಮಾಡಿ.",
    },
    "safety_disclaimer": {
        "en": "⚠️ AI prediction is unverified decision support — not a certified agricultural diagnosis. Always consult your local Krishi Vigyan Kendra (KVK) or agricultural extension officer before applying any treatment.",
        "kn": "⚠️ ಎಐ ಅಂದಾಜು ಇನ್ನೂ ತಜ್ಞರಿಂದ ದೃಢೀಕರಿಸದ ನಿರ್ಧಾರ ಬೆಂಬಲ ಮಾತ್ರ — ಪ್ರಮಾಣೀಕೃತ ಕೃಷಿ ರೋಗನಿರ್ಣಯವಲ್ಲ. ಯಾವುದೇ ಚಿಕಿತ್ಸೆ ಅಥವಾ ಸಿಂಪಡಣೆ ಮಾಡುವ ಮೊದಲು ನಿಮ್ಮ ಕೃಷಿ ವಿಜ್ಞಾನ ಕೇಂದ್ರ (KVK) ಅಥವಾ ಕೃಷಿ ಅಧಿಕಾರಿಯ ಸಲಹೆ ಪಡೆಯಿರಿ.",
    },
    "result_title": {
        "en": "Provisional Leaf Check Result",
        "kn": "ಪ್ರಾಯೋಗಿಕ ಎಲೆ ಪರೀಕ್ಷೆಯ ಫಲಿತಾಂಶ",
    },
    "confidence": {
        "en": "AI Match Level",
        "kn": "ಎಐ ಹೊಂದಾಣಿಕೆ ಮಟ್ಟ",
    },
    "severity": {
        "en": "Estimated Leaf Damage (Provisional)",
        "kn": "ಎಲೆ ಹಾನಿಯ ಪ್ರಾಯೋಗಿಕ ಅಂದಾಜು",
    },
    "processing_time": {
        "en": "Analysis Time",
        "kn": "ಪರೀಕ್ಷಾ ಸಮಯ",
    },
    "explainability_triad": {
        "en": "How the AI Checked Your Leaf",
        "kn": "ಎಐ ನಿಮ್ಮ ಎಲೆಯನ್ನು ಹೇಗೆ ಪರೀಕ್ಷಿಸಿತು",
    },
    "original_leaf": {
        "en": "1. Your Leaf Photo",
        "kn": "1. ನೀವು ನೀಡಿದ ಎಲೆಯ ಫೋಟೋ",
    },
    "gradcam_label": {
        "en": "2. Where AI Focused (Heatmap)",
        "kn": "2. ಎಐ ಗುರುತಿಸಿದ ರೋಗದ ಭಾಗ",
    },
    "severity_mask_label": {
        "en": "3. Estimated Spot Area (Provisional)",
        "kn": "3. ಹಾನಿಗೊಳಗಾದ ಎಲೆ ಭಾಗ (ಪ್ರಾಯೋಗಿಕ)",
    },
    "visualization_unavailable": {
        "en": "Image not saved (photo storage consent was not enabled for this check)",
        "kn": "ಚಿತ್ರ ಉಳಿಸಲಾಗಿಲ್ಲ (ಈ ಪರೀಕ್ಷೆಗೆ ಫೋಟೋ ಸಂಗ್ರಹಣಾ ಒಪ್ಪಿಗೆ ನೀಡಿರಲಿಲ್ಲ)",
    },
    "condition_healthy": {
        "en": "Healthy",
        "kn": "ಆರೋಗ್ಯಕರ",
    },
    "condition_diseased": {
        "en": "Needs Attention (Disease Detected)",
        "kn": "ರೋಗದ ಲಕ್ಷಣ ಕಂಡುಬಂದಿದೆ",
    },
    "severity_provisional": {
        "en": "ℹ️ Provisional Severity Estimate: The affected leaf percentage and severity level (Low / Medium / High) are provisional computer estimates, not certified laboratory measurements.",
        "kn": "ℹ️ ಪ್ರಾಯೋಗಿಕ ತೀವ್ರತೆಯ ಅಂದಾಜು: ಎಲೆ ಹಾನಿಯ ಶೇಕಡಾವಾರು ಮತ್ತು ತೀವ್ರತೆಯ ಮಟ್ಟ (ಕಡಿಮೆ / ಮಧ್ಯಮ / ತೀವ್ರ) ಕಂಪ್ಯೂಟರ್ ಮಾದರಿಯ ಪ್ರಾಯೋಗಿಕ ಅಂದಾಜು ಮಾತ್ರ, ಪ್ರಯೋಗಾಲಯದ ದೃಢೀಕೃತ ಅಳತೆಯಲ್ಲ.",
    },
}

DISEASE_NAMES: Dict[str, Dict[str, str]] = {
    "tomato_healthy": {
        "en": "Healthy Tomato Leaf",
        "kn": "ಆರೋಗ್ಯಕರ ಟೊಮೇಟೊ ಎಲೆ",
        "latin": "Solanum lycopersicum",
    },
    "tomato_early_blight": {
        "en": "Early Blight",
        "kn": "ಅರ್ಲಿ ಬ್ಲೈಟ್ (ಮುಂಚಿನ ಕರಗು ರೋಗ)",
        "latin": "Alternaria solani",
    },
    "tomato_late_blight": {
        "en": "Late Blight",
        "kn": "ಲೇಟ್ ಬ್ಲೈಟ್ (ತಡವಾದ ಕರಗು ರೋಗ)",
        "latin": "Phytophthora infestans",
    },
    "tomato_septoria_leaf_spot": {
        "en": "Septoria Leaf Spot",
        "kn": "ಸೆಪ್ಟೋರಿಯಾ ಎಲೆ ಚುಕ್ಕೆ ರೋಗ",
        "latin": "Septoria lycopersici",
    },
    "tomato_bacterial_spot": {
        "en": "Bacterial Spot",
        "kn": "ಬ್ಯಾಕ್ಟೀರಿಯಾ ಕಲೆ ರೋಗ",
        "latin": "Xanthomonas campestris pv. vesicatoria",
    },
}


def t(key: str, lang: Optional[str] = None) -> str:
    """Translates a key into the active language, falling back to English."""
    cur_lang = lang or get_language()
    item = TRANSLATIONS.get(key, {})
    return item.get(cur_lang, item.get("en", key))


def format_disease_name(class_name: str, lang: Optional[str] = None) -> str:
    """Returns formatted bilingual disease name."""
    cur_lang = lang or get_language()
    info = DISEASE_NAMES.get(class_name, {})
    name = info.get(cur_lang, info.get("en", class_name.replace("_", " ").title()))
    latin = info.get("latin", "")
    if latin:
        return f"{name} ({latin})"
    return name


def format_plant_display_name(
    plant: Dict[str, Any],
    index: Optional[int] = None,
    lang: Optional[str] = None,
) -> str:
    """
    Formats a plant record into a friendly farmer-readable label
    (e.g. 'Block-A-South — Arka Rakshak' or 'Tomato Plot #1 — Arka Rakshak')
    without EVER exposing raw database IDs like 'PLANT-EC02C43D'.
    """
    cur_lang = lang or get_language()
    is_kn = cur_lang == "kn"
    loc = (plant.get("location_tag") or plant.get("field_plot_id") or "").strip()
    cult = (plant.get("cultivar") or ("ಟೊಮೇಟೊ" if is_kn else "Tomato")).strip()
    if loc:
        return f"{loc} — {cult}"
    num_suffix = f" #{index}" if index is not None else ""
    prefix = "ಟೊಮೇಟೊ ಬೆಳೆ" if is_kn else "Tomato Plot"
    return f"{prefix}{num_suffix} ({cult})"


def format_severity(percentage: Optional[float], lang: Optional[str] = None) -> str:
    """Formats severity percentage into a clear display string with tier."""
    if percentage is None:
        return "N/A"
    cur_lang = lang or get_language()
    pct_str = f"{percentage:.1f}%"
    if percentage <= 10.0:
        tier = "Low" if cur_lang == "en" else "ಕಡಿಮೆ"
    elif percentage <= 30.0:
        tier = "Medium" if cur_lang == "en" else "ಮಧ್ಯಮ"
    else:
        tier = "High" if cur_lang == "en" else "ತೀವ್ರ"
    return f"{pct_str} ({tier})"


def format_date(iso_str: Optional[str]) -> str:
    """Converts ISO timestamp into clean human-readable string."""
    if not iso_str:
        return "—"
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return dt.strftime("%d %b %Y, %H:%M")
    except Exception:
        return str(iso_str)[:16]


# =============================================================================
# Reusable HTML Component Renderers
# =============================================================================

def render_badge(badge_type: str, text: str) -> str:
    """Generates an HTML status badge string."""
    css_class = f"ag-badge ag-badge-{badge_type}"
    return f'<span class="{css_class}">{text}</span>'


def render_page_header(
    title: str,
    subtitle: str,
    badge_type: str = "mode",
    badge_text: Optional[str] = None,
) -> None:
    """
    Renders the consistent CROPCARE AI page header banner.
    """
    badge_html = ""
    if badge_text:
        badge_html = f'<div class="ag-page-header-meta">{render_badge(badge_type, badge_text)}</div>'
    elif badge_type == "mode":
        badge_html = f'<div class="ag-page-header-meta">{render_badge("mode", t("operating_mode"))}</div>'

    html = f"""
    <div class="ag-page-header">
      <div class="ag-page-header-text">
        <h1 class="ag-page-title">{title}</h1>
        <p class="ag-page-subtitle">{subtitle}</p>
      </div>
      {badge_html}
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def render_stat_tile(label: str, value: Any, subtext: Optional[str] = None) -> str:
    """Returns HTML for a single metric tile."""
    sub_html = f'<span class="ag-stat-subtext">{subtext}</span>' if subtext else ""
    return f"""
    <div class="ag-stat-tile">
      <span class="ag-stat-label">{label}</span>
      <span class="ag-stat-value">{value}</span>
      {sub_html}
    </div>
    """


def render_empty_state(
    title: str,
    text: str,
    icon: str = "🌱",
    action_label: Optional[str] = None,
) -> None:
    """
    Renders a friendly, high-contrast empty state container.
    """
    html = f"""
    <div class="ag-empty-state">
      <div class="ag-empty-icon">{icon}</div>
      <div class="ag-empty-title">{title}</div>
      <div class="ag-empty-text">{text}</div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def render_unavailable_state(
    title: str,
    text: str,
    icon: str = "☁️",
) -> None:
    """
    Renders a honest, clear unavailable state when real API telemetry or backend persistence
    is unavailable or disabled (ensuring fake fallback data is never displayed).
    """
    html = f"""
    <div class="ag-empty-state" style="background: #F8FAFC; border-style: solid;">
      <div class="ag-empty-icon">{icon}</div>
      <div class="ag-empty-title">{title}</div>
      <div class="ag-empty-text">{text}</div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def render_offline_state(lang: Optional[str] = None) -> None:
    """
    Renders a clear offline / backend unreachable banner without crashing the UI.
    """
    cur_lang = lang or get_language()
    is_kn = cur_lang == "kn"
    title = "🔌 ಸ್ಥಳೀಯ ಸರ್ವರ್ ಸಂಪರ್ಕದಲ್ಲಿಲ್ಲ (ಆಫ್‌ಲೈನ್)" if is_kn else "🔌 Local Server Currently Offline"
    text = (
        "ಬ್ಯಾಕೆಂಡ್ ಸೇವೆಯೊಂದಿಗೆ (FastAPI) ಸಂಪರ್ಕ ಸಾಧಿಸಲು ಸಾಧ್ಯವಾಗುತ್ತಿಲ್ಲ. ದಯವಿಟ್ಟು ಸ್ಥಳೀಯ ಸರ್ವರ್ ಚಾಲನೆಯಲ್ಲಿದೆಯೇ ಎಂದು ಪರಿಶೀಲಿಸಿ."
        if is_kn
        else "Could not connect to the local FastAPI diagnostic server. Please verify the backend service is running."
    )
    html = f"""
    <div class="ag-alert ag-alert-warning">
      <div>
        <strong>{title}</strong><br>
        <span>{text}</span>
      </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def render_error_state(
    title: str,
    text: str,
    details: Optional[str] = None,
) -> None:
    """
    Renders an error banner with optional technical details.
    """
    details_html = f"<pre style='margin-top:0.5rem;font-size:0.75rem;'>{details}</pre>" if details else ""
    html = f"""
    <div class="ag-alert ag-alert-danger">
      <div>
        <strong>{title}</strong><br>
        <span>{text}</span>
        {details_html}
      </div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def render_footer(lang: Optional[str] = None) -> None:
    """
    Renders the unified institutional attribution footer with citations.
    """
    cur_lang = lang or get_language()
    is_kn = cur_lang == "kn"

    heading = "ಸಂಸ್ಥೆಯ ಉಲ್ಲೇಖಗಳು ಮತ್ತು ಸುರಕ್ಷತಾ ಸೂಚನೆ" if is_kn else "Institutional Knowledge Grounding & Safety Notice"
    disclaimer = (
        "ಗಮನಿಸಿ: ಕ್ರಾಪ್‌ಕೇರ್ ಎಐ ಕೃಷಿ ನಿರ್ಧಾರ ಬೆಂಬಲ ಸಂಶೋಧನಾ ಮಾದರಿಯಾಗಿದ್ದು, ಪ್ರಾಯೋಗಿಕ ಹಂತದಲ್ಲಿದೆ. ಎಐ ರೋಗನಿರ್ಣಯ ಮತ್ತು ಹಾನಿಯ ಶೇಕಡಾವಾರು ಅಂದಾಜುಗಳು ತಜ್ಞರಿಂದ ಪರಿಶೀಲಿಸಲ್ಪಡುವವರೆಗೆ ಪ್ರಾಯೋಗಿಕವಾಗಿರುತ್ತವೆ. ಯಾವುದೇ ರಾಸಾಯನಿಕ ಕ್ರಮಗಳನ್ನು ಕೈಗೊಳ್ಳುವ ಮೊದಲು ಕೃಷಿ ವಿಜ್ಞಾನ ಕೇಂದ್ರ (KVK) ಅಥವಾ ಕೃಷಿ ವಿಸ್ತರಣಾಧಿಕಾರಿಗಳನ್ನು ಸಂಪರ್ಕಿಸಿ. ಟೊಮೇಟೊ ಬೆಳೆಗೆ ಆ್ಯಂಟಿಬಯೋಟಿಕ್ ಬಳಕೆ ಶಾಸನಬದ್ಧವಾಗಿ ನಿಷೇಧಿಸಲಾಗಿದೆ."
        if is_kn
        else "Notice: CROPCARE AI is an agricultural decision-support research prototype. AI disease predictions are unverified until reviewed by an agricultural expert, and severity ratios are provisional estimates. Verify all management steps with your local Krishi Vigyan Kendra (KVK) or State Agricultural University extension officer before chemical application. Agricultural antibiotic use is strictly prohibited by law."
    )

    html = f"""
    <div class="ag-footer">
      <div style="font-weight: 600; margin-bottom: 0.5rem; color: var(--color-text-secondary);">{heading}</div>
      <div class="ag-footer-institutions">
        <span>🏛️ ICAR-IIHR Bengaluru</span>
        <span>🏛️ UAS Dharwad</span>
        <span>🏛️ UAS Bangalore (GKVK)</span>
        <span>📜 CIBRC Registered Reference</span>
        <span>☁️ Open-Meteo Agro API</span>
      </div>
      <div class="ag-footer-disclaimer">{disclaimer}</div>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def resolve_image_source(uri_or_path: Optional[str]) -> Optional[str]:
    """
    Resolves an image URI (e.g. '/static/predictions/xyz.png') or relative/absolute path
    to a valid local filesystem path or HTTP URL that Streamlit can display.
    """
    if not uri_or_path:
        return None

    # Check if string is already an existing local filesystem file
    try:
        p = Path(uri_or_path)
        if p.exists() and p.is_file():
            return str(p.resolve())
    except Exception:
        pass

    # Handle backend static URI like '/static/predictions/...' or '/static/predictions/leaf_captures/...'
    if uri_or_path.startswith("/static/"):
        rel_subpath = uri_or_path[len("/static/"):]
        project_root = Path(__file__).resolve().parent.parent.parent

        # 1. Check in project_root / models / rel_subpath
        disk_candidate = project_root / "models" / rel_subpath
        if disk_candidate.exists() and disk_candidate.is_file():
            return str(disk_candidate.resolve())

        # 2. Check in current working directory / models / rel_subpath
        cwd_candidate = Path("models") / rel_subpath
        if cwd_candidate.exists() and cwd_candidate.is_file():
            return str(cwd_candidate.resolve())

        # 3. Fallback to full HTTP URL served by configured FastAPI backend
        import os
        backend_url = os.getenv("BACKEND_URL")
        if not backend_url:
            try:
                import streamlit as st
                backend_url = st.secrets.get("BACKEND_URL")
            except Exception:
                backend_url = None
        base = (backend_url or "http://127.0.0.1:8000").rstrip("/")
        return f"{base}{uri_or_path}"

    # If it is already a network URL
    if uri_or_path.startswith("http://") or uri_or_path.startswith("https://"):
        return uri_or_path

    # Check relative to models directory
    cand = Path("models") / uri_or_path
    if cand.exists() and cand.is_file():
        return str(cand.resolve())

    return None
