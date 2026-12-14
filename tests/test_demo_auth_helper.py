"""
Focused tests for scripts/demo_auth_helper.py.
Uses an isolated in-memory SQLite DB only; never touches cropcare_ai.db.
"""

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.core.auth import verify_pin
from app.database.auth_models import OTPChallenge, User
from app.database.session import Base
from app.services.otp_service import verify_otp_hash
from scripts.demo_auth_helper import seed_demo_farmer, set_latest_demo_otp


def _make_session():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    return Session(), engine


def test_demo_helper_blocked_in_production(monkeypatch):
    monkeypatch.setenv("CROPCARE_ENV", "production")
    db, engine = _make_session()
    try:
        with pytest.raises(RuntimeError, match="disabled in production"):
            seed_demo_farmer(db, "9845099002", "4829")
    finally:
        db.close()
        engine.dispose()


def test_seed_demo_farmer_and_set_latest_otp(monkeypatch):
    monkeypatch.setenv("CROPCARE_ENV", "development")
    monkeypatch.setenv("CROPCARE_PIN_PEPPER", "test-pin-pepper-for-demo-helper-123456")
    monkeypatch.setenv("CROPCARE_OTP_PEPPER", "test-otp-pepper-for-demo-helper-123456")
    db, engine = _make_session()
    try:
        norm = seed_demo_farmer(db, "9845099002", "4829", display_name="Academic Demo", preferred_language="kn")
        assert norm == "+919845099002"
        user = db.query(User).filter(User.mobile_number == norm).first()
        assert user is not None
        assert user.preferred_language == "kn"
        assert verify_pin("4829", user.pin_salt, user.pin_hash)

        ch = OTPChallenge(
            challenge_id="ch-demo-1",
            mobile_number=norm,
            purpose="REGISTER",
            otp_hash="placeholder",
            otp_salt="placeholder",
            expires_at=user.created_at,
            is_consumed=False,
        )
        db.add(ch)
        db.commit()

        cid = set_latest_demo_otp(db, "9845099002", "654321")
        assert cid == "ch-demo-1"
        db.refresh(ch)
        assert verify_otp_hash("654321", ch.otp_salt, ch.otp_hash)
    finally:
        db.close()
        engine.dispose()


def test_register_otp_returns_503_when_auth_secrets_missing(monkeypatch):
    from types import SimpleNamespace
    from fastapi import HTTPException
    from app.api.auth_endpoints import FarmerRegisterOTPRequest, register_farmer_otp

    monkeypatch.delenv("CROPCARE_AUTH_SECRET_KEY", raising=False)
    monkeypatch.delenv("CROPCARE_OTP_PEPPER", raising=False)
    monkeypatch.setattr(
        "app.api.auth_endpoints.request_registration_otp",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("CROPCARE_AUTH_SECRET_KEY is not configured.")),
    )

    fake_req = SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"))
    db, engine = _make_session()
    try:
        with pytest.raises(HTTPException) as exc_info:
            register_farmer_otp(
                payload=FarmerRegisterOTPRequest(mobile_number="9632250481"),
                request=fake_req,
                db=db,
            )
        assert exc_info.value.status_code == 503
        assert "CROPCARE_AUTH_SECRET_KEY" in exc_info.value.detail
    finally:
        db.close()
        engine.dispose()
