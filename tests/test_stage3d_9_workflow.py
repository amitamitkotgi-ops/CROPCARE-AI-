"""
CROPCARE AI — Stage 3D.9 End-to-End Farmer & Expert Workflow Integration Tests
Runs against an isolated staging copy of cropcare_ai_stage3d62.db.
Never touches live cropcare_ai.db.
"""

import asyncio
import io
import json
import os
import shutil
from pathlib import Path
from typing import Optional
from unittest.mock import patch

import pytest
from PIL import Image
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from app.core.config import settings
from app.database.session import Base, get_db
from app.main import app
from app.services.cropcare_context_service import CROPCAREContextService
from app.services.llm_provider import get_llm_provider
from app.services.rag_service import GroundedRAGService
from app.services.sms_service import SMSDeliveryResult
from tests.test_geospatial_endpoints import asgi_request


def _make_leaf_png_bytes() -> bytes:
    """Generates a valid 256x256 green-textured leaf PNG for real MobileNetV3 inference."""
    img = Image.new("RGB", (256, 256), color=(34, 139, 34))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _request(
    method: str,
    path: str,
    payload: Optional[dict] = None,
    token: Optional[str] = None,
    files: Optional[dict] = None,
    data: Optional[dict] = None,
) -> tuple[int, dict]:
    headers = []
    if token is not None:
        headers.append(("Authorization", f"Bearer {token}"))
    if payload is not None:
        headers.append(("Content-Type", "application/json"))
        body = json.dumps(payload).encode("utf-8")
        return asyncio.run(asgi_request(app, method=method, path=path, headers=headers, body=body))
    if files is not None:
        boundary = "----CropCareBoundary3D9"
        parts = []
        for field_name, field_val in (data or {}).items():
            parts.append(
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{field_name}"\r\n\r\n'
                f"{field_val}\r\n".encode("utf-8")
            )
        for field_name, (fname, fbytes, fmime) in files.items():
            parts.append(
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{field_name}"; filename="{fname}"\r\n'
                f"Content-Type: {fmime}\r\n\r\n".encode("utf-8")
                + fbytes
                + b"\r\n"
            )
        parts.append(f"--{boundary}--\r\n".encode("utf-8"))
        body = b"".join(parts)
        headers.append(("Content-Type", f"multipart/form-data; boundary={boundary}"))
        return asyncio.run(asgi_request(app, method=method, path=path, headers=headers, body=body))
    return asyncio.run(asgi_request(app, method=method, path=path, headers=headers, body=b""))


@pytest.fixture()
def staging_workflow_env(tmp_path: Path):
    stg_src = Path("D:/CROPCARE_AI/staging/cropcare_ai_stage3d62.db")
    db_path = tmp_path / "stage3d9_workflow.db"
    rl_path = tmp_path / "stage3d9_rl.db"
    shutil.copy2(stg_src, db_path)

    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False, "timeout": 15})

    @event.listens_for(engine, "connect")
    def _set_pragma(dbapi_conn, _conn_record):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON;")
        cur.execute("PRAGMA journal_mode=WAL;")
        cur.close()

    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    def _override_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_db
    with patch.object(settings, "RATE_LIMIT_DB_PATH", rl_path):
        yield SessionLocal

    app.dependency_overrides.clear()
    engine.dispose()


class _CaptureSMS:
    def __init__(self):
        self.otps = []

    def send_otp(self, mobile_number: str, message_text: str) -> SMSDeliveryResult:
        import re

        m = re.search(r"(\d{6})", message_text)
        if m:
            self.otps.append(m.group(1))
        return SMSDeliveryResult(status="mock", provider="mock", message_id="m-1")


def test_01_full_farmer_workflow_and_error_cases_on_staging(staging_workflow_env):
    SessionLocal = staging_workflow_env
    sms = _CaptureSMS()
    mobile = "+919845077111"

    # 1. Register + OTP + Set PIN
    with patch("app.services.otp_service.get_sms_provider", return_value=sms):
        c_reg, b_reg = _request("POST", "/api/auth/farmer/register", {"mobile_number": mobile})
    assert c_reg == 200
    cid = b_reg["challenge_id"]
    otp_code = sms.otps[-1]

    c_ver, b_ver = _request("POST", "/api/auth/farmer/verify-otp", {"challenge_id": cid, "otp_code": otp_code})
    assert c_ver == 200
    c_pin, b_pin = _request(
        "POST",
        "/api/auth/farmer/set-pin",
        {"pin": "4927", "display_name": "Stage 3D9 Farmer", "preferred_language": "en"},
        token=b_ver["verification_token"],
    )
    assert c_pin == 201
    token = b_pin["access_token"]

    # 2. Invalid login (wrong PIN) & logout/login
    c_bad_login, _ = _request("POST", "/api/auth/farmer/login", {"mobile_number": mobile, "pin": "8371"})
    assert c_bad_login == 401
    c_out, _ = _request("POST", "/api/auth/farmer/logout", token=token)
    assert c_out == 200
    c_in, b_in = _request("POST", "/api/auth/farmer/login", {"mobile_number": mobile, "pin": "4927"})
    assert c_in == 200
    token = b_in["access_token"]

    # 3. Profile update (Kannada)
    c_prof, b_prof = _request("PATCH", "/api/auth/farmer/profile", {"preferred_language": "kn"}, token=token)
    assert c_prof == 200
    assert b_prof["preferred_language"] == "kn"

    # 4. Create farm with optional details + 3 independent consents
    c_farm, b_farm = _request(
        "POST",
        "/api/farms",
        {
            "farm_name": "Kaveri Staging Farm",
            "district": "Kolar",
            "location_consent": True,
            "consent_weather_autofill": True,
            "consent_aggregated_surveillance": False,
            "lat_approx": 13.12,
            "lon_approx": 77.58,
        },
        token=token,
    )
    assert c_farm == 201
    fid = b_farm["farm_id"]

    # Toggle surveillance independently & revoke location consent
    c_s, b_s = _request("PATCH", f"/api/farms/{fid}/consent", {"consent_aggregated_surveillance": True}, token=token)
    assert c_s == 200 and b_s["location_consent"] is True and b_s["consent_weather_autofill"] is True
    c_r, b_r = _request("PATCH", f"/api/farms/{fid}/consent", {"location_consent": False}, token=token)
    assert c_r == 200 and b_r["lat_approx"] is None and b_r["consent_weather_autofill"] is True

    # 5. Real MobileNetV3 prediction + staging persistence + history + progression + invalid/corrupted upload
    from app.services.model_service import model_service
    from app.core.config import settings as app_settings

    if not model_service.is_loaded:
        model_service.load_model(app_settings.MODEL_CHECKPOINT_PATH)

    c_pred, b_pred = _request(
        "POST",
        "/api/predict",
        files={"file": ("leaf.png", _make_leaf_png_bytes(), "image/png")},
        data={"consent_store_leaf": "false"},
    )
    assert c_pred == 200
    pred_id = b_pred["prediction_id"]

    c_hist, b_hist = _request("GET", "/api/history?limit=10")
    assert c_hist == 200
    assert any(r["prediction_id"] == pred_id for r in b_hist["records"])

    # Invalid / corrupted upload rejected cleanly
    c_bad_img, _ = _request(
        "POST",
        "/api/predict",
        files={"file": ("bad.txt", b"not-an-image", "text/plain")},
    )
    assert c_bad_img in (400, 415, 422)

    # Progression endpoint works on existing staging plant
    c_plants, b_plants = _request("GET", "/api/plants")
    assert c_plants == 200 and len(b_plants["plants"]) >= 1
    first_plant_id = b_plants["plants"][0]["plant_id"]
    c_prog, _ = _request("GET", f"/api/plants/{first_plant_id}/progression")
    assert c_prog == 200

    # 6. AI Assistant grounded RAG response
    with SessionLocal() as db:
        ctx_svc = CROPCAREContextService(db=db)
        ctx = ctx_svc.get_context_for_plant(plant_id=first_plant_id)
        rag = GroundedRAGService(llm_provider=get_llm_provider())
        rag_res = rag.answer_farmer_query(query="What are early blight symptoms in tomato?", cropcare_context=ctx)
        assert rag_res.advisory_kannada
        assert len(rag_res.citations) >= 1

    # 7. Expert Portal separation: farmer denied verification (403), expert allowed
    c_exp_login, b_exp = _request("POST", "/api/auth/token", {"username": "dr_sharma", "password": "ExpertPassword2026!"})
    assert c_exp_login == 200
    c_farmer_forb, _ = _request(
        "POST",
        f"/api/geospatial/verify/{pred_id}",
        {"verification_status": "EXPERT_VERIFIED", "expert_notes": "Denied"},
        token=token,
    )
    assert c_farmer_forb == 403
    c_exp_ver, _ = _request(
        "POST",
        f"/api/geospatial/verify/{pred_id}",
        {
            "verification_status": "EXPERT_VERIFIED",
            "verified_by": "Dr. Ananya Sharma",
            "expert_notes": "Staging smoke verification",
        },
        token=b_exp["access_token"],
    )
    assert c_exp_ver == 200
