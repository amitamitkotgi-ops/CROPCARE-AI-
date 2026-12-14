"""
CROPCARE AI — Stage 3D.6.4 Final Consent Enforcement Remediation Tests
Covers:
  - Migration physical clearing of unconsented farm coordinates & preservation of manual fields/relations
  - Weather autofill enforcement of Farm.location_consent AND User.consent_weather_autofill
  - Aggregated surveillance enforcement of Farm.location_consent AND User.consent_aggregated_surveillance
  - Revocation blocking future weather & surveillance processing
  - Never touches live cropcare_ai.db
"""

import shutil
import sqlite3
from pathlib import Path
from unittest.mock import patch

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from app.database.auth_models import Farm, User
from app.database.geospatial_repository import aggregate_spatial_clusters
from app.database.migrate_stage3d_6_2_consent import migrate_farms_consent_columns
from app.database.models import DiagnosticRecord, Plant
from app.database.session import Base
from app.services.weather_service import LocationConsentRequiredError, WeatherService


@pytest.fixture()
def isolated_db(tmp_path: Path):
    db_path = tmp_path / "stage3d64.db"
    engine = create_engine(f"sqlite:///{db_path}", connect_args={"check_same_thread": False, "timeout": 15})

    @event.listens_for(engine, "connect")
    def _set_pragma(dbapi_conn, _conn_record):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON;")
        cur.close()

    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    yield SessionLocal, db_path
    engine.dispose()


def test_01_migration_physically_clears_unconsented_coords_and_preserves_manual_fields(tmp_path: Path):
    backup_src = Path("D:/CROPCARE_AI/backups/cropcare_ai_pre_3d62.db")
    stg = tmp_path / "mig_privacy.db"
    shutil.copy2(backup_src, stg)

    # Seed an existing user + farm with legacy coordinates BEFORE migration
    conn = sqlite3.connect(str(stg))
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.execute(
        "INSERT INTO users (user_id, mobile_number, display_name, pin_hash, pin_salt) "
        "VALUES ('u-mig-1', '+919845012345', 'Ramesh', 'h', 's')"
    )
    conn.execute(
        "INSERT INTO farms (farm_id, user_id, farm_name, district, taluk, village, lat_approx, lon_approx) "
        "VALUES ('f-mig-1', 'u-mig-1', 'Legacy Farm', 'Mysuru', 'Nanjangud', 'Hullahalli', 12.34, 76.54)"
    )
    conn.commit()
    conn.close()

    res = migrate_farms_consent_columns(stg)
    assert res["cleared_unconsented_coordinate_rows"] == 1
    assert res["integrity_check"] == "ok"
    assert res["foreign_key_violations"] == 0

    # Verify directly in SQLite that coordinates are physically NULL while manual fields & ownership remain
    conn2 = sqlite3.connect(str(stg))
    row = conn2.execute(
        "SELECT user_id, farm_name, district, taluk, village, lat_approx, lon_approx, location_consent "
        "FROM farms WHERE farm_id = 'f-mig-1'"
    ).fetchone()
    conn2.close()
    assert row == ("u-mig-1", "Legacy Farm", "Mysuru", "Nanjangud", "Hullahalli", None, None, 0)

    # Idempotent rerun & rollback
    res2 = migrate_farms_consent_columns(stg)
    assert res2["added_columns"] == []
    assert res2["cleared_unconsented_coordinate_rows"] == 0


def test_02_weather_autofill_requires_both_farm_location_and_user_weather_consent():
    ws = WeatherService()
    owner_no_wx = User(user_id="u1", mobile_number="+919845011111", display_name="A", pin_hash="h", pin_salt="s", consent_weather_autofill=False)
    owner_yes_wx = User(user_id="u1", mobile_number="+919845011111", display_name="A", pin_hash="h", pin_salt="s", consent_weather_autofill=True)

    farm_no_loc = Farm(farm_id="f1", user_id="u1", farm_name="F1", location_consent=False, lat_approx=13.12, lon_approx=77.58)
    farm_yes_loc = Farm(farm_id="f1", user_id="u1", farm_name="F1", location_consent=True, lat_approx=13.124, lon_approx=77.586)

    with patch.object(ws, "fetch_open_meteo_raw", return_value={"ok": True}) as m_fetch:
        # 1. Farm location consent false -> no weather request
        with pytest.raises(LocationConsentRequiredError):
            ws.fetch_weather_for_farm(farm_no_loc, owner_yes_wx)
        m_fetch.assert_not_called()

        # 2. User weather consent false -> no weather request
        with pytest.raises(LocationConsentRequiredError):
            ws.fetch_weather_for_farm(farm_yes_loc, owner_no_wx)
        m_fetch.assert_not_called()

        # 3. Both true -> permitted weather request with rounded coords
        res = ws.fetch_weather_for_farm(farm_yes_loc, owner_yes_wx)
        assert res == {"ok": True}
        m_fetch.assert_called_once()
        assert m_fetch.call_args.kwargs["lat"] == 13.12
        assert m_fetch.call_args.kwargs["lon"] == 77.59

        # 4. Revoked consent blocks future weather processing
        farm_yes_loc.location_consent = False
        with pytest.raises(LocationConsentRequiredError):
            ws.fetch_weather_for_farm(farm_yes_loc, owner_yes_wx)
        assert m_fetch.call_count == 1


def test_03_aggregated_surveillance_requires_both_farm_location_and_user_surveillance_consent(isolated_db):
    SessionLocal, _ = isolated_db
    with SessionLocal() as db:
        # Create 3 distinct farmers + farms in the same cell (13.12, 77.58) for k=3 anonymity
        for i in range(1, 4):
            uid = f"u-surv-{i}"
            fid = f"f-surv-{i}"
            pid = f"PLANT-SURV-{i}"
            db.add(
                User(
                    user_id=uid,
                    mobile_number=f"+91984500000{i}",
                    display_name=f"Farmer {i}",
                    pin_hash="h",
                    pin_salt="s",
                    consent_aggregated_surveillance=True,
                    is_active=True,
                )
            )
            db.add(
                Farm(
                    farm_id=fid,
                    user_id=uid,
                    farm_name=f"Farm {i}",
                    location_consent=True,
                    lat_approx=13.12,
                    lon_approx=77.58,
                    is_archived=False,
                )
            )
            # Note: Plant.location_consent=False proves Plant.location_consent is NOT substituted!
            db.add(Plant(plant_id=pid, cultivar="Arka Rakshak", location_consent=False, lat_approx=13.12, lon_approx=77.58))
            db.add(
                DiagnosticRecord(
                    prediction_id=f"PRED-SURV-{i}",
                    plant_id=pid,
                    user_id=uid,
                    farm_id=fid,
                    condition="Diseased",
                    predicted_class="tomato_early_blight",
                    confidence=0.9,
                    classification_status="SUCCESS",
                    segmentation_quality_status="PASSED",
                    processing_time_ms=12.5,
                )
            )
        db.commit()

        # Both true -> eligible and meets k=3
        res_all = aggregate_spatial_clusters(db, k_min=3)
        assert res_all.total_consented_reports == 3
        assert len(res_all.clusters) == 1

        # Farm 1 location_consent=False -> excluded (drops cell below k=3)
        f1 = db.query(Farm).filter(Farm.farm_id == "f-surv-1").first()
        f1.location_consent = False
        db.commit()
        res_no_loc = aggregate_spatial_clusters(db, k_min=3)
        assert res_no_loc.total_consented_reports == 2
        assert len(res_no_loc.clusters) == 0

        # Restore Farm 1 location_consent=True, set User 2 surveillance consent=False -> excluded
        f1.location_consent = True
        u2 = db.query(User).filter(User.user_id == "u-surv-2").first()
        u2.consent_aggregated_surveillance = False
        db.commit()
        res_no_surv = aggregate_spatial_clusters(db, k_min=3)
        assert res_no_surv.total_consented_reports == 2
        assert len(res_no_surv.clusters) == 0
