"""
CROPCARE AI — Stage 3D.6.2 Consent Independence Remediation & Staging Migration Tests
Uses disposable SQLite databases and staging copies. Never modifies live cropcare_ai.db.
"""

import asyncio
import json
import os
import shutil
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from app.core.config import settings
from app.database.auth_models import Farm, OTPChallenge
from app.database.migrate_stage3d_6_2_consent import migrate_farms_consent_columns
from app.database.session import Base, get_db
from app.main import app
from app.services.farmer_auth_service import set_farmer_pin
from app.services.otp_service import PURPOSE_REGISTER, hash_otp, verify_registration_otp
from tests.test_geospatial_endpoints import asgi_request


def _utc_now() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)


def _request(method: str, path: str, payload: Optional[dict] = None, token: Optional[str] = None) -> tuple[int, dict]:
    headers = [("Content-Type", "application/json")]
    if token is not None:
        headers.append(("Authorization", f"Bearer {token}"))
    body = json.dumps(payload).encode("utf-8") if payload is not None else b""
    return asyncio.run(asgi_request(app, method=method, path=path, headers=headers, body=body))


@pytest.fixture()
def isolated_consent_env(tmp_path: Path):
    db_path = tmp_path / "stage3d62_consent.db"
    rl_path = tmp_path / "stage3d62_rl.db"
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
        yield SessionLocal, db_path

    app.dependency_overrides.clear()
    engine.dispose()


def _register_farmer(SessionLocal, mobile: str, name: str = "Farmer") -> tuple[str, str]:
    with SessionLocal() as db:
        salt, otp_hash = hash_otp("482910")
        cid = f"cid-{os.urandom(4).hex()}"
        now = _utc_now()
        db.add(
            OTPChallenge(
                challenge_id=cid,
                mobile_number=mobile,
                purpose=PURPOSE_REGISTER,
                otp_hash=otp_hash,
                otp_salt=salt,
                expires_at=now + timedelta(minutes=5),
                verify_attempts=0,
                is_consumed=False,
                created_at=now,
            )
        )
        db.commit()
        ver = verify_registration_otp(db, cid, "482910")
        res = set_farmer_pin(db, ver["verification_token"], "4927", display_name=name, preferred_language="kn")
        return res["access_token"], res["user_id"]


def test_01_to_08_and_10_11_independent_consents_and_partial_patch(isolated_consent_env):
    SessionLocal, _ = isolated_consent_env
    tok1, _ = _register_farmer(SessionLocal, "+919845011111", "Farmer One")
    tok2, _ = _register_farmer(SessionLocal, "+919845022222", "Farmer Two")

    # Create farm with location_consent=False, weather=True, surveillance=True
    c_cr, b_cr = _request(
        "POST",
        "/api/farms",
        {
            "farm_name": "Kaveri Plot",
            "district": "Kolar",
            "taluk": "Malur",
            "village": "Tekal",
            "location_consent": False,
            "consent_weather_autofill": True,
            "consent_aggregated_surveillance": True,
        },
        token=tok1,
    )
    assert c_cr == 201
    fid = b_cr["farm_id"]
    assert b_cr["location_consent"] is False
    assert b_cr["consent_weather_autofill"] is True
    assert b_cr["consent_aggregated_surveillance"] is True
    assert b_cr["district"] == "Kolar"

    # 7. Empty PATCH rejected (422)
    c_empty, _ = _request("PATCH", f"/api/farms/{fid}/consent", {}, token=tok1)
    assert c_empty == 422

    # 1, 3, 4. Grant location consent independently -> weather & surveillance remain True
    c_loc_on, b_loc_on = _request("PATCH", f"/api/farms/{fid}/consent", {"location_consent": True}, token=tok1)
    assert c_loc_on == 200
    assert b_loc_on["location_consent"] is True
    assert b_loc_on["consent_weather_autofill"] is True
    assert b_loc_on["consent_aggregated_surveillance"] is True

    # 5. Change weather consent independently -> location & surveillance unchanged
    c_wx_off, b_wx_off = _request("PATCH", f"/api/farms/{fid}/consent", {"consent_weather_autofill": False}, token=tok1)
    assert c_wx_off == 200
    assert b_wx_off["consent_weather_autofill"] is False
    assert b_wx_off["location_consent"] is True
    assert b_wx_off["consent_aggregated_surveillance"] is True

    # 6. Change surveillance consent independently -> location & weather unchanged
    c_surv_off, b_surv_off = _request("PATCH", f"/api/farms/{fid}/consent", {"consent_aggregated_surveillance": False}, token=tok1)
    assert c_surv_off == 200
    assert b_surv_off["consent_aggregated_surveillance"] is False
    assert b_surv_off["location_consent"] is True
    assert b_surv_off["consent_weather_autofill"] is False

    # 2, 8, 10. Create GPS farm, revoke location_consent -> clears coords, preserves manual location & other consents
    c_gps, b_gps = _request(
        "POST",
        "/api/farms",
        {
            "farm_name": "GPS Farm",
            "district": "Chikkaballapur",
            "taluk": "Gauribidanur",
            "location_consent": True,
            "lat_approx": 13.612,
            "lon_approx": 77.518,
            "consent_weather_autofill": True,
        },
        token=tok1,
    )
    assert c_gps == 201
    gps_fid = b_gps["farm_id"]
    assert b_gps["has_approx_location"] is True

    c_rev, b_rev = _request("PATCH", f"/api/farms/{gps_fid}/consent", {"location_consent": False}, token=tok1)
    assert c_rev == 200
    assert b_rev["location_consent"] is False
    assert b_rev["has_approx_location"] is False
    assert b_rev["lat_approx"] is None
    assert b_rev["lon_approx"] is None
    assert b_rev["district"] == "Chikkaballapur"
    assert b_rev["consent_weather_autofill"] is True
    assert b_rev["location_consent_updated_at"] is not None

    # 11. Cross-user access remains blocked (403)
    c_cross, _ = _request("PATCH", f"/api/farms/{gps_fid}/consent", {"location_consent": True}, token=tok2)
    assert c_cross == 403


def test_09_existing_coordinates_not_treated_as_consented(isolated_consent_env):
    SessionLocal, _ = isolated_consent_env
    tok, uid = _register_farmer(SessionLocal, "+919845033333", "Legacy Farm User")

    # Simulate legacy/migrated farm row with coordinates present but location_consent=False
    with SessionLocal() as db:
        db.add(
            Farm(
                farm_id="legacy-farm-1",
                user_id=uid,
                farm_name="Legacy Farm",
                district="Mysuru",
                lat_approx=12.30,
                lon_approx=76.65,
                location_consent=False,
            )
        )
        db.commit()

    c_list, b_list = _request("GET", "/api/farms", token=tok)
    assert c_list == 200
    assert b_list["total"] == 1
    farm = b_list["farms"][0]
    assert farm["location_consent"] is False
    assert farm["has_approx_location"] is False
    assert farm["lat_approx"] is None
    assert farm["lon_approx"] is None
    assert farm["district"] == "Mysuru"


def test_12_and_13_staging_migration_idempotency_and_rollback(tmp_path: Path):
    # Copy pre-migration backup to disposable staging DB for migration & rollback verification
    backup_src = Path("D:/CROPCARE_AI/backups/cropcare_ai_pre_3d62.db")
    assert backup_src.exists()
    pre_copy = tmp_path / "pre_mig.db"
    shutil.copy2(backup_src, pre_copy)

    # 13. Run migration & verify existing records and relationships preserved
    res1 = migrate_farms_consent_columns(pre_copy)
    assert "location_consent" in res1["added_columns"]
    assert "location_consent_updated_at" in res1["added_columns"]
    assert res1["integrity_check"] == "ok"
    assert res1["foreign_key_violations"] == 0

    # Idempotent re-run succeeds with 0 new columns
    res2 = migrate_farms_consent_columns(pre_copy)
    assert res2["added_columns"] == []
    assert res2["integrity_check"] == "ok"

    # Verify historical counts preserved
    conn = sqlite3.connect(str(pre_copy))
    assert conn.execute("SELECT COUNT(*) FROM plants").fetchone()[0] == 14
    assert conn.execute("SELECT COUNT(*) FROM diagnostic_records").fetchone()[0] == 56
    conn.close()

    # 12. Rollback via backup restoration restores exact pre-migration schema
    restored = tmp_path / "restored.db"
    shutil.copy2(backup_src, restored)
    r_conn = sqlite3.connect(str(restored))
    cols = {r[1] for r in r_conn.execute("PRAGMA table_info(farms)").fetchall()}
    r_conn.close()
    assert "location_consent" not in cols
