"""
Focused unit tests for Fast2SMSOTPProvider using mocked HTTP requests.
Never sends real SMS messages and never logs or exposes API keys or OTP codes.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import requests

from app.services.sms_service import Fast2SMSOTPProvider, MockSMSProvider, get_sms_provider


def test_fast2sms_provider_selection_and_missing_config(monkeypatch):
    monkeypatch.setenv("CROPCARE_SMS_PROVIDER", "mock")
    assert isinstance(get_sms_provider(), MockSMSProvider)

    monkeypatch.setenv("CROPCARE_SMS_PROVIDER", "fast2sms")
    monkeypatch.delenv("CROPCARE_FAST2SMS_API_KEY", raising=False)
    monkeypatch.delenv("FAST2SMS_API_KEY", raising=False)
    monkeypatch.delenv("CROPCARE_SMS_API_KEY", raising=False)
    monkeypatch.delenv("CROPCARE_FAST2SMS_OTP_ID", raising=False)
    with pytest.raises(RuntimeError, match="API key is missing"):
        get_sms_provider()


def test_fast2sms_send_otp_passes_local_otp_and_auth_header(monkeypatch):
    captured = {}

    def fake_post(url, headers=None, json=None, timeout=None):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        captured["timeout"] = timeout
        return SimpleNamespace(
            status_code=200,
            json=lambda: {"return": True, "request_id": "req-f2s-123"},
        )

    monkeypatch.setattr("app.services.sms_service.requests.post", fake_post)
    monkeypatch.setenv("CROPCARE_SMS_PROVIDER", "fast2sms")
    monkeypatch.setenv("CROPCARE_FAST2SMS_API_KEY", "fake-fast2sms-key-xyz")
    monkeypatch.setenv("CROPCARE_FAST2SMS_OTP_ID", "12345")

    provider = get_sms_provider()
    assert isinstance(provider, Fast2SMSOTPProvider)

    res = provider.send_otp("+919632250481", "Your CROPCARE AI verification code is 654321. Valid for 5 minutes.")
    assert res.status == "queued"
    assert res.provider == "fast2sms"
    assert res.message_id == "req-f2s-123"

    assert captured["url"] == "https://www.fast2sms.com/dev/otp/send"
    assert captured["headers"]["authorization"] == "fake-fast2sms-key-xyz"
    assert "Bearer" not in captured["headers"]["authorization"]
    assert captured["json"] == {
        "mobile": "9632250481",
        "otp_id": "12345",
        "otp": "654321",
        "otp_expiry": 5,
    }


def test_fast2sms_timeout_and_error_handling_never_exposes_secret(monkeypatch):
    secret = "fake-fast2sms-secret-999"
    provider = Fast2SMSOTPProvider(api_key=secret, otp_id="999", timeout_seconds=5.0)

    monkeypatch.setattr(
        "app.services.sms_service.requests.post",
        MagicMock(side_effect=requests.Timeout("timed out")),
    )
    res_timeout = provider.send_otp("+919632250481", "Your CROPCARE AI verification code is 123456. Valid for 5 minutes.")
    assert res_timeout.status == "failed"
    assert "timed out" in (res_timeout.detail or "").lower()
    assert secret not in (res_timeout.detail or "")

    monkeypatch.setattr(
        "app.services.sms_service.requests.post",
        MagicMock(return_value=SimpleNamespace(status_code=401, json=lambda: {"return": False})),
    )
    res_401 = provider.send_otp("+919632250481", "Your CROPCARE AI verification code is 123456. Valid for 5 minutes.")
    assert res_401.status == "failed"
    assert "401" in (res_401.detail or "")
    assert secret not in (res_401.detail or "")
