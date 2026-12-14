"""
CROPCARE AI — Phase 11.3 Disease Detection Tests (15 cases)
Isolation strategy:
  - TC-01..07: Import _validate_image directly from the source file via
    importlib.util, with minimal stubs for its dependencies (streamlit, etc.)
  - TC-08..14: Instantiate BackendAPIClient directly from api_client.py
    with a mocked requests.Session — no Streamlit needed.
  - TC-15: Import formatting.py directly and inspect TRANSLATIONS dict.
"""

import importlib.util
import io
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock

ROOT = Path(__file__).parent.parent  # CROPCARE_AI/

# ─────────────────────────────────────────────────────────
# PIL helpers
# ─────────────────────────────────────────────────────────
from PIL import Image


def _make_image_bytes(width: int = 300, height: int = 300, fmt: str = "JPEG") -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(34, 85, 50)).save(buf, format=fmt)
    return buf.getvalue()


def _make_large_bytes(mb: int = 16) -> bytes:
    return b"\x00" * (mb * 1024 * 1024)


# ─────────────────────────────────────────────────────────
# Load a source file as an isolated module (no package pollution)
# ─────────────────────────────────────────────────────────
def _load_module(relative_path: str, module_name: str, extra_stubs: dict | None = None):
    """
    Load a Python source file into an isolated module without touching
    sys.modules package hierarchy.
    """
    path = ROOT / relative_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    mod = importlib.util.module_from_spec(spec)

    # Install minimal stubs the module depends on
    stubs = _build_stubs()
    if extra_stubs:
        stubs.update(extra_stubs)

    # Temporarily inject stubs, load, then restore
    saved = {}
    for name, stub in stubs.items():
        saved[name] = sys.modules.get(name)
        sys.modules[name] = stub

    try:
        spec.loader.exec_module(mod)
    finally:
        for name, orig in saved.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig

    return mod


def _build_stubs() -> dict:
    """Minimal stubs for Streamlit and frontend utility sub-modules."""
    # Streamlit
    st = types.ModuleType("streamlit")
    st.session_state = {}
    for attr in ("markdown", "image", "info", "warning", "error",
                 "success", "rerun", "spinner"):
        setattr(st, attr, MagicMock(return_value=None))
    st.button = lambda *a, **kw: False
    st.columns = lambda n, **kw: [MagicMock() for _ in range(
        n if isinstance(n, int) else len(n)
    )]
    st.selectbox = lambda *a, **kw: 0
    st.file_uploader = lambda *a, **kw: None
    st.checkbox = lambda *a, **kw: False
    st.tabs = lambda labels: [MagicMock() for _ in labels]
    _sp = MagicMock()
    _sp.__enter__ = lambda s: s
    _sp.__exit__ = lambda s, *a: False
    st.spinner = lambda *a, **kw: _sp

    # Formatting stub
    fmt = types.ModuleType("frontend.utils.formatting")
    fmt.t = lambda key, lang="en": key
    fmt.format_disease_name = lambda cls, lang="en": cls
    fmt.format_severity = lambda pct, lang="en": f"{pct}%"
    fmt.render_badge = lambda bt, text: text
    fmt.render_page_header = lambda *a, **kw: None
    fmt.render_empty_state = lambda *a, **kw: None
    fmt.render_error_state = lambda *a, **kw: None
    fmt.render_footer = lambda *a, **kw: None
    fmt.resolve_image_source = lambda p: p

    # State stub
    state = types.ModuleType("frontend.utils.state")
    state.get_language = lambda: "en"
    state.navigate_to = lambda page: None
    state.set_active_prediction_id = lambda pid: None
    state.get_active_prediction_id = lambda: None

    # API client stub (overridden in TC-08..14)
    api = types.ModuleType("frontend.utils.api_client")
    api.client = MagicMock()

    return {
        "streamlit": st,
        "frontend.utils.formatting": fmt,
        "frontend.utils.state": state,
        "frontend.utils.api_client": api,
    }


# ─────────────────────────────────────────────────────────
# TC-01..07  —  Image validation
# ─────────────────────────────────────────────────────────
# Load detection.py in isolation once
_det = _load_module("frontend/views/detection.py", "_detection_isolated")
_validate_image = _det._validate_image
MAX_FILE_BYTES = _det.MAX_FILE_BYTES
MIN_DIM = _det.MIN_DIM


class TestDetectionValidation(unittest.TestCase):
    """TC-01 to TC-07: image file validation logic"""

    def test_tc01_valid_jpg_passes(self):
        ok, msg = _validate_image(_make_image_bytes(300, 300, "JPEG"), "leaf.jpg", "en")
        self.assertTrue(ok, msg)

    def test_tc02_valid_png_passes(self):
        ok, msg = _validate_image(_make_image_bytes(400, 400, "PNG"), "leaf.png", "en")
        self.assertTrue(ok, msg)

    def test_tc03_valid_webp_passes(self):
        ok, msg = _validate_image(_make_image_bytes(256, 256, "WEBP"), "leaf.webp", "en")
        self.assertTrue(ok, msg)

    def test_tc04_pdf_bytes_rejected(self):
        ok, msg = _validate_image(b"%PDF-1.4 corrupted binary", "doc.pdf", "en")
        self.assertFalse(ok)

    def test_tc05_empty_bytes_rejected(self):
        ok, msg = _validate_image(b"", "leaf.jpg", "en")
        self.assertFalse(ok)

    def test_tc06_below_min_dim_rejected(self):
        ok, msg = _validate_image(_make_image_bytes(100, 100, "JPEG"), "tiny.jpg", "en")
        self.assertFalse(ok)

    def test_tc07_above_15mb_rejected(self):
        ok, msg = _validate_image(_make_large_bytes(16), "big.jpg", "en")
        self.assertFalse(ok)

    def test_min_dim_is_224(self):
        self.assertEqual(MIN_DIM, 224)

    def test_max_file_bytes_is_15mb(self):
        self.assertEqual(MAX_FILE_BYTES, 15 * 1024 * 1024)


# ─────────────────────────────────────────────────────────
# TC-08..14  —  BackendAPIClient form fields & error handling
# ─────────────────────────────────────────────────────────
# Load api_client.py in isolation (no Streamlit dependency)
import requests as _requests_pkg  # noqa: E402  needed for stubs

_api_mod = _load_module(
    "frontend/utils/api_client.py",
    "_api_isolated",
    extra_stubs={"requests": _requests_pkg},
)
BackendAPIClient = _api_mod.BackendAPIClient


def _make_client():
    c = BackendAPIClient(base_url="http://mock.local", timeout=1.0)
    c.session = MagicMock()
    return c


def _mock_200(payload: dict) -> MagicMock:
    r = MagicMock()
    r.status_code = 200
    r.json.return_value = payload
    return r


class TestAPIClientPredictForm(unittest.TestCase):
    """TC-08 to TC-14: form fields & error handling"""

    def _sent_data(self, client_obj):
        kw = client_obj.session.request.call_args
        return kw.kwargs.get("data") or kw[1].get("data", {})

    def test_tc08_offline_returns_error(self):
        c = _make_client()
        c.session.request.side_effect = _requests_pkg.exceptions.ConnectionError("refused")
        res = c.predict_leaf(b"\xff\xd8\xff", "leaf.jpg")
        self.assertFalse(res["success"])
        self.assertIn("Cannot connect", res["error"])

    def test_tc09_timeout_returns_408(self):
        c = _make_client()
        c.session.request.side_effect = _requests_pkg.exceptions.Timeout()
        res = c.predict_leaf(b"\xff\xd8\xff", "leaf.jpg")
        self.assertFalse(res["success"])
        self.assertEqual(res["status_code"], 408)

    def test_tc10_success_200_parsed(self):
        c = _make_client()
        c.session.request.return_value = _mock_200({
            "prediction_id": "uuid-1234",
            "predicted_class": "tomato_early_blight",
            "confidence": 0.92,
            "severity_percentage": 18.5,
            "severity_tier": "Medium",
            "condition": "Diseased",
        })
        res = c.predict_leaf(_make_image_bytes(), "leaf.jpg")
        self.assertTrue(res["success"])
        self.assertEqual(res["data"]["predicted_class"], "tomato_early_blight")
        self.assertAlmostEqual(res["data"]["confidence"], 0.92)

    def test_tc11_none_visualization_paths_handled(self):
        c = _make_client()
        c.session.request.return_value = _mock_200({
            "prediction_id": "uuid-no-vis",
            "predicted_class": "tomato_healthy",
            "confidence": 0.98,
            "gradcam_visualization": None,
            "severity_visualization": None,
            "leaf_image_path": None,
        })
        res = c.predict_leaf(_make_image_bytes(), "healthy.jpg")
        self.assertTrue(res["success"])
        self.assertIsNone(res["data"]["gradcam_visualization"])

    def test_tc12_plant_id_in_form_when_provided(self):
        c = _make_client()
        c.session.request.return_value = _mock_200({
            "prediction_id": "pid", "plant_id": "PLANT-001",
            "predicted_class": "tomato_late_blight", "confidence": 0.85
        })
        c.predict_leaf(_make_image_bytes(), "leaf.jpg", plant_id="PLANT-001")
        data = self._sent_data(c)
        self.assertIn("plant_id", data)
        self.assertEqual(data["plant_id"], "PLANT-001")

    def test_tc13_plant_id_absent_when_none(self):
        c = _make_client()
        c.session.request.return_value = _mock_200({
            "prediction_id": "pid2", "plant_id": None,
            "predicted_class": "tomato_healthy", "confidence": 0.99
        })
        c.predict_leaf(_make_image_bytes(), "leaf.jpg", plant_id=None)
        data = self._sent_data(c)
        self.assertNotIn("plant_id", data)

    def test_tc14_consent_field_is_consent_store_leaf(self):
        """Backend field must be 'consent_store_leaf', NOT 'store_consent'."""
        c = _make_client()
        c.session.request.return_value = _mock_200({
            "prediction_id": "pid3",
            "predicted_class": "tomato_bacterial_spot",
            "confidence": 0.77
        })
        c.predict_leaf(_make_image_bytes(), "leaf.jpg", store_consent=True)
        data = self._sent_data(c)
        self.assertIn("consent_store_leaf", data,
                      "Form field must be 'consent_store_leaf' (matches backend Form param)")
        self.assertNotIn("store_consent", data,
                         "Old field name 'store_consent' must NOT be present")


# ─────────────────────────────────────────────────────────
# TC-15  —  Bilingual translation keys
# ─────────────────────────────────────────────────────────
# Load formatting.py directly with its only dep: streamlit (via stub)
_fmt_mod = _load_module("frontend/utils/formatting.py", "_formatting_isolated")

PHASE_11_3_KEYS = [
    "upload_title", "upload_subtitle", "photo_guidelines", "select_leaf",
    "upload_formats", "link_plant", "no_plant_link", "privacy_consent",
    "pre_flight", "run_diagnosis", "diagnosing", "diagnosis_complete",
    "diagnosis_failed", "view_diagnosis", "ask_assistant", "diagnose_another",
    "validation_pass", "validation_fail_size", "validation_fail_dim",
    "validation_fail_corrupt", "safety_disclaimer", "result_title",
    "confidence", "severity", "processing_time", "explainability_triad",
    "original_leaf", "gradcam_label", "severity_mask_label",
    "visualization_unavailable", "condition_healthy", "condition_diseased",
    "severity_provisional",
]


class TestLocalizationKeys(unittest.TestCase):
    """TC-15: English and Kannada translations for all Phase 11.3 UI keys"""

    def test_tc15_all_phase_113_keys_bilingual(self):
        """Every new key must have non-empty 'en' and 'kn' strings."""
        translations = _fmt_mod.TRANSLATIONS
        missing = []
        for key in PHASE_11_3_KEYS:
            entry = translations.get(key)
            if not entry:
                missing.append(f"MISSING: {key}")
                continue
            if not entry.get("en"):
                missing.append(f"NO_EN: {key}")
            if not entry.get("kn"):
                missing.append(f"NO_KN: {key}")
        self.assertEqual(missing, [], f"Translation problems: {missing}")

    def test_tc15_t_function_returns_string(self):
        """t() must return a non-empty string for all Phase 11.3 keys."""
        for key in PHASE_11_3_KEYS:
            for lang in ("en", "kn"):
                val = _fmt_mod.t(key, lang)
                self.assertIsInstance(val, str, f"t('{key}', '{lang}') not a string")
                self.assertGreater(len(val), 0, f"t('{key}', '{lang}') is empty")


if __name__ == "__main__":
    unittest.main(verbosity=2)
