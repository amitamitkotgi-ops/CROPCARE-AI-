"""
CROPCARE AI — Frontend API Client
Type-safe, robust HTTP client communicating with the FastAPI backend.
Follows docs/phase11_ui_ux_design_plan.md verified API truth table.
"""

import os
from typing import Any, Dict, List, Optional
import requests


class BackendAPIClient:
    """
    Robust HTTP client for CROPCARE AI FastAPI endpoints.
    Provides safe defaults, timeout protections, and structured responses.
    """

    def __init__(self, base_url: Optional[str] = None, timeout: float = 8.0):
        resolved_url = base_url or os.getenv("BACKEND_URL")
        if not resolved_url:
            try:
                import streamlit as st
                resolved_url = st.secrets.get("BACKEND_URL")
            except Exception:
                resolved_url = None
        self.base_url = (resolved_url or "http://127.0.0.1:8000").rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()

    def _request(
        self,
        method: str,
        path: str,
        params: Optional[Dict[str, Any]] = None,
        json_data: Optional[Dict[str, Any]] = None,
        files: Optional[Dict[str, Any]] = None,
        data: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """
        Unified request handler returning a predictable response dictionary:
        {
            "success": bool,
            "data": Any,
            "error": Optional[str],
            "status_code": Optional[int]
        }
        """
        url = f"{self.base_url}{path}"
        req_headers = headers or {}

        try:
            resp = self.session.request(
                method=method,
                url=url,
                params=params,
                json=json_data,
                files=files,
                data=data,
                headers=req_headers,
                timeout=self.timeout,
            )

            if resp.status_code >= 200 and resp.status_code < 300:
                try:
                    payload = resp.json()
                except Exception:
                    payload = resp.text
                return {
                    "success": True,
                    "data": payload,
                    "error": None,
                    "status_code": resp.status_code,
                }
            else:
                try:
                    err_payload = resp.json()
                    if isinstance(err_payload, dict):
                        err_msg = err_payload.get("detail") or err_payload.get("message") or str(err_payload)
                    else:
                        err_msg = str(err_payload)
                except Exception:
                    err_msg = resp.text or f"HTTP {resp.status_code} Error"
                return {
                    "success": False,
                    "data": None,
                    "error": str(err_msg),
                    "status_code": resp.status_code,
                }

        except requests.exceptions.ConnectionError:
            return {
                "success": False,
                "data": None,
                "error": f"Cannot connect to backend at {self.base_url}. Ensure FastAPI is running.",
                "status_code": None,
            }
        except requests.exceptions.Timeout:
            return {
                "success": False,
                "data": None,
                "error": f"Request to {path} timed out after {self.timeout}s.",
                "status_code": 408,
            }
        except Exception as ex:
            return {
                "success": False,
                "data": None,
                "error": f"Unexpected client error: {str(ex)}",
                "status_code": None,
            }

    # =========================================================================
    # 1. System & Health Endpoints
    # =========================================================================

    def check_health(self) -> Dict[str, Any]:
        """GET /api/health"""
        return self._request("GET", "/api/health")

    def get_supported_classes(self) -> Dict[str, Any]:
        """GET /api/classes"""
        return self._request("GET", "/api/classes")

    # =========================================================================
    # 2. Diagnostic & Prediction Endpoints
    # =========================================================================

    def predict_leaf(
        self,
        file_bytes: bytes,
        filename: str = "leaf.jpg",
        crop: str = "tomato",
        plant_id: Optional[str] = None,
        store_consent: bool = True,
    ) -> Dict[str, Any]:
        """
        POST /api/predict
        Multipart form upload for leaf pathology inference.
        Backend form fields:
          - file: image bytes
          - plant_id: Optional[str]
          - consent_store_leaf: bool (True/False as string)
        """
        # Determine MIME type from filename extension
        ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else "jpg"
        mime_map = {"jpg": "image/jpeg", "jpeg": "image/jpeg",
                    "png": "image/png", "webp": "image/webp"}
        mime = mime_map.get(ext, "image/jpeg")

        files = {"file": (filename, file_bytes, mime)}
        # Backend Form field is `consent_store_leaf` (bool), not `store_consent`
        data: Dict[str, Any] = {
            "consent_store_leaf": "true" if store_consent else "false",
        }
        if plant_id:
            data["plant_id"] = plant_id

        return self._request("POST", "/api/predict", files=files, data=data)

    def get_history(self, limit: int = 20, offset: int = 0) -> Dict[str, Any]:
        """GET /api/history"""
        return self._request("GET", "/api/history", params={"limit": limit, "offset": offset})

    def get_diagnostic_record(self, prediction_id: str) -> Dict[str, Any]:
        """GET /api/history/{prediction_id}"""
        return self._request("GET", f"/api/history/{prediction_id}")

    # =========================================================================
    # 3. Plant Profile & Progression Endpoints
    # =========================================================================

    def list_plants(
        self,
        status: Optional[str] = None,
        cultivar: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Dict[str, Any]:
        """GET /api/plants"""
        params: Dict[str, Any] = {"limit": limit, "offset": offset}
        if status:
            params["status"] = status
        if cultivar:
            params["cultivar"] = cultivar
        return self._request("GET", "/api/plants", params=params)

    def get_plant(self, plant_id: str) -> Dict[str, Any]:
        """GET /api/plants/{plant_id}"""
        return self._request("GET", f"/api/plants/{plant_id}")

    def create_plant(self, plant_data: Dict[str, Any]) -> Dict[str, Any]:
        """POST /api/plants"""
        return self._request("POST", "/api/plants", json_data=plant_data)

    def get_plant_history(self, plant_id: str, limit: int = 20) -> Dict[str, Any]:
        """GET /api/plants/{plant_id}/history"""
        return self._request("GET", f"/api/plants/{plant_id}/history", params={"limit": limit})

    def get_plant_progression(self, plant_id: str, limit: int = 10) -> Dict[str, Any]:
        """GET /api/plants/{plant_id}/progression"""
        return self._request("GET", f"/api/plants/{plant_id}/progression", params={"limit": limit})

    # =========================================================================
    # 4. Agro-Meteorological & Environmental Risk Endpoints
    # =========================================================================

    def get_plant_current_weather(self, plant_id: str, persist: bool = True) -> Dict[str, Any]:
        """GET /api/plants/{plant_id}/weather/current"""
        return self._request(
            "GET",
            f"/api/plants/{plant_id}/weather/current",
            params={"persist": persist},
        )

    def get_plant_weather_forecast(self, plant_id: str, days: int = 3) -> Dict[str, Any]:
        """GET /api/plants/{plant_id}/weather/forecast"""
        return self._request(
            "GET",
            f"/api/plants/{plant_id}/weather/forecast",
            params={"days": days},
        )

    def get_plant_environmental_risk(
        self,
        plant_id: str,
        window_hours: int = 24,
        persist: bool = True,
    ) -> Dict[str, Any]:
        """GET /api/plants/{plant_id}/environmental-risk"""
        return self._request(
            "GET",
            f"/api/plants/{plant_id}/environmental-risk",
            params={"window_hours": window_hours, "persist": persist},
        )

    # =========================================================================
    # 5. GeoDisease Surveillance & Expert Verification Endpoints
    # =========================================================================

    def get_geospatial_summary(self, days: int = 14) -> Dict[str, Any]:
        """GET /api/geospatial/summary"""
        return self._request("GET", "/api/geospatial/summary", params={"days": days})

    def get_geospatial_reports(
        self,
        days: int = 14,
        disease_class: Optional[str] = None,
        min_hsi: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Dict[str, Any]:
        """GET /api/geospatial/reports"""
        params: Dict[str, Any] = {"days": days, "limit": limit, "offset": offset}
        if disease_class:
            params["disease_class"] = disease_class
        if min_hsi:
            params["min_hsi"] = min_hsi
        return self._request("GET", "/api/geospatial/reports", params=params)

    def get_geospatial_hotspots(self, min_hsi: str = "MEDIUM", days: int = 14) -> Dict[str, Any]:
        """GET /api/geospatial/hotspots"""
        return self._request(
            "GET",
            "/api/geospatial/hotspots",
            params={"min_hsi": min_hsi, "days": days},
        )

    def expert_login(self, username: str, password: str) -> Dict[str, Any]:
        """POST /api/auth/token"""
        return self._request("POST", "/api/auth/token", json_data={"username": username, "password": password})

    def verify_diagnostic_record(
        self,
        prediction_id: str,
        expert_token: str,
        verification_data: Dict[str, Any],
    ) -> Dict[str, Any]:
        """POST /api/geospatial/verify/{prediction_id}"""
        headers = {"Authorization": f"Bearer {expert_token}"}
        return self._request(
            "POST",
            f"/api/geospatial/verify/{prediction_id}",
            json_data=verification_data,
            headers=headers,
        )

    # =========================================================================
    # 6. Farmer Authentication & OTP Registration Endpoints (Stage 3D.2)
    # =========================================================================

    def _ensure_https_in_production(self) -> Optional[Dict[str, Any]]:
        """Refuses sending sensitive PIN/token payloads over plaintext HTTP in production."""
        active_env = os.getenv("CROPCARE_ENV", "development").strip().lower()
        if active_env == "production" and not self.base_url.lower().startswith("https://"):
            return {
                "success": False,
                "data": None,
                "error": "Secure HTTPS connection is required for authentication in production.",
                "status_code": None,
            }
        return None

    def register_farmer_otp(self, mobile_number: str) -> Dict[str, Any]:
        """POST /api/auth/farmer/register"""
        return self._request(
            "POST",
            "/api/auth/farmer/register",
            json_data={"mobile_number": mobile_number},
        )

    def verify_farmer_otp(self, challenge_id: str, otp_code: str) -> Dict[str, Any]:
        """POST /api/auth/farmer/verify-otp"""
        return self._request(
            "POST",
            "/api/auth/farmer/verify-otp",
            json_data={"challenge_id": challenge_id, "otp_code": otp_code},
        )

    def set_farmer_pin(
        self,
        pin_setup_token: str,
        pin: str,
        display_name: str = "Farmer",
        preferred_language: str = "kn",
    ) -> Dict[str, Any]:
        """POST /api/auth/farmer/set-pin"""
        https_err = self._ensure_https_in_production()
        if https_err is not None:
            return https_err
        headers = {"Authorization": f"Bearer {pin_setup_token}"}
        return self._request(
            "POST",
            "/api/auth/farmer/set-pin",
            json_data={
                "pin": pin,
                "display_name": display_name,
                "preferred_language": preferred_language,
            },
            headers=headers,
        )

    def login_farmer(self, mobile_number: str, pin: str) -> Dict[str, Any]:
        """POST /api/auth/farmer/login"""
        https_err = self._ensure_https_in_production()
        if https_err is not None:
            return https_err
        return self._request(
            "POST",
            "/api/auth/farmer/login",
            json_data={"mobile_number": mobile_number, "pin": pin},
        )

    def get_demo_mode_status(self) -> Dict[str, Any]:
        """GET /api/auth/farmer/demo-status"""
        return self._request("GET", "/api/auth/farmer/demo-status")

    def demo_login_farmer(self, user_id: str, password: str) -> Dict[str, Any]:
        """POST /api/auth/farmer/demo-login (local development only)"""
        https_err = self._ensure_https_in_production()
        if https_err is not None:
            return https_err
        return self._request(
            "POST",
            "/api/auth/farmer/demo-login",
            json_data={"user_id": user_id, "password": password},
        )

    def logout_farmer(self, farmer_token: str) -> Dict[str, Any]:
        """POST /api/auth/farmer/logout"""
        if not farmer_token:
            return {
                "success": False,
                "data": None,
                "error": "No active session token.",
                "status_code": 401,
            }
        headers = {"Authorization": f"Bearer {farmer_token}"}
        return self._request(
            "POST",
            "/api/auth/farmer/logout",
            headers=headers,
        )

    def request_pin_reset_otp(self, mobile_number: str) -> Dict[str, Any]:
        """POST /api/auth/farmer/reset-pin/request-otp"""
        return self._request(
            "POST",
            "/api/auth/farmer/reset-pin/request-otp",
            json_data={"mobile_number": mobile_number},
        )

    def verify_pin_reset_otp(self, challenge_id: str, otp_code: str) -> Dict[str, Any]:
        """POST /api/auth/farmer/reset-pin/verify-otp"""
        return self._request(
            "POST",
            "/api/auth/farmer/reset-pin/verify-otp",
            json_data={"challenge_id": challenge_id, "otp_code": otp_code},
        )

    def confirm_pin_reset(self, reset_token: str, new_pin: str) -> Dict[str, Any]:
        """POST /api/auth/farmer/reset-pin/confirm"""
        https_err = self._ensure_https_in_production()
        if https_err is not None:
            return https_err
        headers = {"Authorization": f"Bearer {reset_token}"}
        return self._request(
            "POST",
            "/api/auth/farmer/reset-pin/confirm",
            json_data={"new_pin": new_pin},
            headers=headers,
        )

    def get_farmer_profile(self, farmer_token: str) -> Dict[str, Any]:
        """GET /api/auth/farmer/me"""
        if not farmer_token:
            return {"success": False, "data": None, "error": "Authentication required.", "status_code": 401}
        return self._request(
            "GET",
            "/api/auth/farmer/me",
            headers={"Authorization": f"Bearer {farmer_token}"},
        )

    def update_farmer_profile(
        self,
        farmer_token: str,
        full_name: Optional[str] = None,
        preferred_language: Optional[str] = None,
    ) -> Dict[str, Any]:
        """PATCH /api/auth/farmer/profile"""
        if not farmer_token:
            return {"success": False, "data": None, "error": "Authentication required.", "status_code": 401}
        payload: Dict[str, Any] = {}
        if full_name is not None:
            payload["full_name"] = full_name
        if preferred_language is not None:
            payload["preferred_language"] = preferred_language
        return self._request(
            "PATCH",
            "/api/auth/farmer/profile",
            json_data=payload,
            headers={"Authorization": f"Bearer {farmer_token}"},
        )

    # =========================================================================
    # 7. Farmer Farm & Optional Location Onboarding Endpoints (Stage 3D.6)
    # =========================================================================

    def list_farms(self, farmer_token: str) -> Dict[str, Any]:
        """GET /api/farms"""
        if not farmer_token:
            return {"success": False, "data": None, "error": "Authentication required.", "status_code": 401}
        return self._request(
            "GET",
            "/api/farms",
            headers={"Authorization": f"Bearer {farmer_token}"},
        )

    def create_farm(self, farmer_token: str, farm_payload: Dict[str, Any]) -> Dict[str, Any]:
        """POST /api/farms"""
        if not farmer_token:
            return {"success": False, "data": None, "error": "Authentication required.", "status_code": 401}
        return self._request(
            "POST",
            "/api/farms",
            json_data=farm_payload,
            headers={"Authorization": f"Bearer {farmer_token}"},
        )

    def update_farm_consent(
        self,
        farmer_token: str,
        farm_id: str,
        location_consent: Optional[bool] = None,
        consent_weather_autofill: Optional[bool] = None,
        consent_aggregated_surveillance: Optional[bool] = None,
        clear_coordinates_on_revoke: bool = True,
    ) -> Dict[str, Any]:
        """PATCH /api/farms/{farm_id}/consent (sends only explicitly provided consent fields)."""
        if not farmer_token:
            return {"success": False, "data": None, "error": "Authentication required.", "status_code": 401}
        payload: Dict[str, Any] = {"clear_coordinates_on_revoke": bool(clear_coordinates_on_revoke)}
        if location_consent is not None:
            payload["location_consent"] = bool(location_consent)
        if consent_weather_autofill is not None:
            payload["consent_weather_autofill"] = bool(consent_weather_autofill)
        if consent_aggregated_surveillance is not None:
            payload["consent_aggregated_surveillance"] = bool(consent_aggregated_surveillance)
        if len(payload) == 1:
            return {
                "success": False,
                "data": None,
                "error": "At least one consent field must be explicitly provided.",
                "status_code": 422,
            }
        return self._request(
            "PATCH",
            f"/api/farms/{farm_id}/consent",
            json_data=payload,
            headers={"Authorization": f"Bearer {farmer_token}"},
        )

    def query_assistant(
        self,
        query: str,
        plant_id: Optional[str] = None,
        target_class: Optional[str] = None,
    ) -> Dict[str, Any]:
        """POST /api/assistant/query (uses extended timeout for RAG + Cloud LLM)."""
        payload: Dict[str, Any] = {"query": query}
        if plant_id:
            payload["plant_id"] = plant_id
        if target_class:
            payload["target_class"] = target_class
        prev_timeout = self.timeout
        try:
            self.timeout = max(prev_timeout, 35.0)
            return self._request("POST", "/api/assistant/query", json_data=payload)
        finally:
            self.timeout = prev_timeout


# Singleton instance for application-wide use
client = BackendAPIClient()

