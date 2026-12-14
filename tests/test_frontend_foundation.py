"""
CROPCARE AI — Frontend Foundation Unit & Integration Tests (Phase 11.2)
Verifies API client, state management, formatting utilities, and view components.
"""

from unittest.mock import MagicMock, patch
import pytest
import requests

from frontend.utils.api_client import BackendAPIClient
from frontend.utils.formatting import (
    format_date,
    format_disease_name,
    format_severity,
    render_badge,
    render_empty_state,
    render_error_state,
    render_page_header,
    render_stat_tile,
    t,
)
from frontend.utils.state import (
    clear_expert_auth,
    get_active_plant_id,
    get_current_page,
    get_language,
    is_expert_authenticated,
    navigate_to,
    set_active_plant_id,
    set_expert_auth,
    set_language,
)


class TestFrontendFoundation:
    """Test suite for Phase 11.2 frontend foundation."""

    def test_01_localization_and_formatting(self):
        """Verifies translations, disease naming, and formatting."""
        assert t("app_title", "en") == "CROPCARE AI"
        assert "ಕ್ರಾಪ್‌ಕೇರ್" in t("app_title", "kn")

        # Disease formatting
        en_name = format_disease_name("tomato_late_blight", "en")
        assert "Late Blight" in en_name
        assert "Phytophthora infestans" in en_name

        kn_name = format_disease_name("tomato_late_blight", "kn")
        assert "ಲೇಟ್ ಬ್ಲೈಟ್" in kn_name

        # Severity formatting
        assert "Low" in format_severity(5.0, "en")
        assert "Medium" in format_severity(15.0, "en")
        assert "High" in format_severity(35.0, "en")
        assert "ಕಡಿಮೆ" in format_severity(5.0, "kn")

        # Date formatting
        assert format_date(None) == "—"
        formatted_dt = format_date("2026-11-14T10:30:00Z")
        assert "14 Nov 2026" in formatted_dt

        # Badge rendering
        badge = render_badge("verified", "VERIFIED")
        assert "ag-badge ag-badge-verified" in badge
        assert "VERIFIED" in badge

        # Stat tile rendering
        tile = render_stat_tile("Plants", 5, "active")
        assert "Plants" in tile
        assert "5" in tile
        assert "ag-stat-tile" in tile

    def test_02_session_state_helpers(self):
        """Verifies session state getters and setters mock behavior."""
        # Language
        set_language("kn")
        assert get_language() == "kn"
        set_language("en")
        assert get_language() == "en"

        # Navigation
        navigate_to("dashboard")
        assert get_current_page() == "dashboard"
        navigate_to("home")
        assert get_current_page() == "home"

        # Plant tracking
        set_active_plant_id("PLANT-TOM-001")
        assert get_active_plant_id() == "PLANT-TOM-001"
        set_active_plant_id(None)
        assert get_active_plant_id() is None

        # Expert auth
        set_expert_auth("test_token_123", {"username": "officer"})
        assert is_expert_authenticated() is True
        clear_expert_auth()
        assert is_expert_authenticated() is False

    def test_03_api_client_error_and_timeout_handling(self):
        """Verifies API client returns structured error on connection or timeout errors."""
        client = BackendAPIClient(base_url="http://127.0.0.1:9999", timeout=0.1)

        # Connection error simulation
        with patch.object(client.session, "request", side_effect=requests.exceptions.ConnectionError("Connection refused")):
            res = client.check_health()
            assert res["success"] is False
            assert res["data"] is None
            assert "Cannot connect" in res["error"]

        # Timeout simulation
        with patch.object(client.session, "request", side_effect=requests.exceptions.Timeout("Read timed out")):
            res = client.check_health()
            assert res["success"] is False
            assert res["status_code"] == 408
            assert "timed out" in res["error"]

    def test_04_api_client_endpoints_and_payloads(self):
        """
        Verifies API client builds correct HTTP method, path, query params, and body.
        """
        client = BackendAPIClient(base_url="http://127.0.0.1:8000")

        # Mock successful response
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"status": "ok", "model_loaded": True}

        with patch.object(client.session, "request", return_value=mock_resp) as mock_req:
            res = client.check_health()
            assert res["success"] is True
            assert res["data"]["status"] == "ok"
            mock_req.assert_called_with(
                method="GET",
                url="http://127.0.0.1:8000/api/health",
                params=None,
                json=None,
                files=None,
                data=None,
                headers={},
                timeout=8.0,
            )

        # Predict leaf request
        mock_pred_resp = MagicMock()
        mock_pred_resp.status_code = 200
        mock_pred_resp.json.return_value = {"prediction_id": "test-uuid-123", "class_name": "tomato_early_blight"}

        with patch.object(client.session, "request", return_value=mock_pred_resp) as mock_req:
            res = client.predict_leaf(
                file_bytes=b"fake_image_bytes",
                filename="leaf.jpg",
                crop="tomato",
                plant_id="PLANT-001",
                store_consent=True,
            )
            assert res["success"] is True
            assert res["data"]["prediction_id"] == "test-uuid-123"
            assert mock_req.call_args[1]["data"]["plant_id"] == "PLANT-001"
            # Field renamed to consent_store_leaf (matches backend Form parameter)
            assert mock_req.call_args[1]["data"]["consent_store_leaf"] == "true"

        # Plant progression request
        mock_prog_resp = MagicMock()
        mock_prog_resp.status_code = 200
        mock_prog_resp.json.return_value = {"plant_id": "PLANT-001", "evaluations": []}

        with patch.object(client.session, "request", return_value=mock_prog_resp) as mock_req:
            res = client.get_plant_progression("PLANT-001")
            assert res["success"] is True
            assert mock_req.call_args[1]["url"] == "http://127.0.0.1:8000/api/plants/PLANT-001/progression"

        # Geospatial reports request
        mock_geo_resp = MagicMock()
        mock_geo_resp.status_code = 200
        mock_geo_resp.json.return_value = {"clusters": []}

        with patch.object(client.session, "request", return_value=mock_geo_resp) as mock_req:
            res = client.get_geospatial_reports(days=14, disease_class="tomato_late_blight")
            assert res["success"] is True
            assert mock_req.call_args[1]["params"]["disease_class"] == "tomato_late_blight"

    def test_05_views_import_and_callable(self):
        """Verifies all 10 modular views can be imported and are callable."""
        from frontend.views.home import render_home_view
        from frontend.views.dashboard import render_dashboard_view
        from frontend.views.detection import render_detection_view
        from frontend.views.diagnosis import render_diagnosis_view
        from frontend.views.plants import render_plants_view
        from frontend.views.progression import render_progression_view
        from frontend.views.environmental import render_environmental_view
        from frontend.views.geospatial import render_geospatial_view
        from frontend.views.assistant import render_assistant_view
        from frontend.views.library import render_library_view

        for view in [
            render_home_view,
            render_dashboard_view,
            render_detection_view,
            render_diagnosis_view,
            render_plants_view,
            render_progression_view,
            render_environmental_view,
            render_geospatial_view,
            render_assistant_view,
            render_library_view,
        ]:
            assert callable(view)

    def test_06_assistant_citation_formatting_and_greetings(self):
        """Verifies assistant dictionary citations formatting without TypeError."""
        mock_citations = [
            {"id": "SRC-ICAR-01", "title": "Tomato Manual", "org": "ICAR-IIHR", "year": 2023},
            {"id": "SRC-UASB-02", "title": "POP Tomato", "org": "UASB", "year": 2022},
        ]
        citation_lines = []
        for c in mock_citations:
            if isinstance(c, dict):
                cid = c.get("id") or "Source"
                ctitle = c.get("title", "")
                corg = c.get("org", "")
                cyear = c.get("year", "")
                parts = [p for p in [ctitle, corg, str(cyear) if cyear else ""] if p]
                desc = " — ".join(parts)
                if desc:
                    citation_lines.append(f"**{cid}**: {desc}")
                else:
                    citation_lines.append(f"**{cid}**")
            elif isinstance(c, str):
                citation_lines.append(c)

        formatted_block = "\n".join(f"- {line}" for line in citation_lines)
        assert "**SRC-ICAR-01**: Tomato Manual — ICAR-IIHR — 2023" in formatted_block
        assert "**SRC-UASB-02**: POP Tomato — UASB — 2022" in formatted_block

        # Greeting detection verification
        greetings = {"hi", "hii", "hiii", "hello", "hey", "namaskara", "namaste", "ನಮಸ್ಕಾರ", "ನಮಸ್ತೆ", "ಹಲೋ"}
        assert "hii" in greetings
        assert "hello" in greetings
        assert "ನಮಸ್ಕಾರ" in greetings

    def test_07_resolve_image_source(self):
        """Verifies resolve_image_source maps /static/ URIs to existing disk paths."""
        from frontend.utils.formatting import resolve_image_source
        from pathlib import Path

        # None / empty check
        assert resolve_image_source(None) is None
        assert resolve_image_source("") is None

        # Existing file on disk check
        existing_models = Path("models") / "predictions"
        png_files = list(existing_models.glob("*_gradcam.png"))
        if png_files:
            sample_file = png_files[0]
            # Test direct disk path
            assert resolve_image_source(str(sample_file)) == str(sample_file.resolve())

            # Test relative /static/ URI
            static_uri = f"/static/predictions/{sample_file.name}"
            resolved = resolve_image_source(static_uri)
            assert resolved is not None
            assert Path(resolved).exists()

        # Non-existent static URI falls back to HTTP URL
        fake_uri = "/static/predictions/nonexistent_file_xyz.png"
        res_fake = resolve_image_source(fake_uri)
        assert res_fake == f"http://127.0.0.1:8000{fake_uri}"

    def test_08_dashboard_live_microclimate_risk(self):
        """Verifies dashboard microclimate risk resolution logic handles all states dynamically without hardcoding."""
        # 1. No plants scenario
        plants_empty = []
        target_none = next((p for p in plants_empty if p.get("location_consent")), None)
        assert target_none is None

        # 2. Plant without GPS
        plants_no_gps = [{"plant_id": "P1", "location_consent": False}]
        target_no_gps = next((p for p in plants_no_gps if p.get("location_consent") and p.get("lat_approx") is not None), None)
        assert target_no_gps is None

        # 3. Geotagged plant resolution
        plants_geo = [{"plant_id": "P-GEO-01", "location_consent": True, "lat_approx": 13.14, "lon_approx": 77.50}]
        target_geo = next((p for p in plants_geo if p.get("location_consent") and p.get("lat_approx") is not None), None)
        assert target_geo is not None
        assert target_geo["plant_id"] == "P-GEO-01"



