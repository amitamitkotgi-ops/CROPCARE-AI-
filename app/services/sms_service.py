"""
CROPCARE AI — Provider-Independent SMS Delivery Abstraction
Module: app.services.sms_service

Supports pluggable SMS providers without hardcoding vendor credentials.
- Development / Test: MockSMSProvider (never logs plaintext OTPs).
- Production: Requires configured HTTPS external SMS provider credentials;
  strictly rejects mock delivery, HTTP/malformed/credential-embedded URLs,
  invalid timeouts, and fails closed when unwired or missing credentials.
"""

import math
import os
import re
import secrets
from dataclasses import dataclass
from typing import Literal, Optional, Protocol
from urllib.parse import urlsplit

import requests

from app.core.config import settings

SMSDeliveryStatus = Literal["queued", "delivered", "failed", "mock"]
DEFAULT_SMS_TIMEOUT_SECONDS = 10.0
MAX_SMS_TIMEOUT_SECONDS = 60.0


@dataclass(frozen=True)
class SMSDeliveryResult:
    status: SMSDeliveryStatus
    provider: str
    message_id: Optional[str] = None
    detail: Optional[str] = None


class SMSProvider(Protocol):
    def send_otp(self, mobile_number: str, message_text: str) -> SMSDeliveryResult:
        ...


class MockSMSProvider:
    """
    Development/test-only mock SMS adapter.
    Strictly prohibited in production and never logs OTP values.
    """

    def send_otp(self, mobile_number: str, message_text: str) -> SMSDeliveryResult:
        active_env = os.getenv("CROPCARE_ENV", settings.APP_ENV).strip().lower()
        if active_env == "production":
            raise RuntimeError("Mock SMS provider is strictly prohibited in production.")
        return SMSDeliveryResult(
            status="mock",
            provider="mock",
            message_id=f"mock-{secrets.token_hex(8)}",
            detail="Mock SMS dispatch (development/test only).",
        )


def validate_sms_api_url(api_url: str) -> str:
    """Enforces HTTPS, valid hostname, and prohibits embedded URL credentials."""
    if not isinstance(api_url, str) or not api_url.strip():
        raise RuntimeError("SMS provider configuration error: CROPCARE_SMS_API_URL is missing.")
    cleaned = api_url.strip()
    parsed = urlsplit(cleaned)
    if parsed.scheme.lower() != "https":
        raise RuntimeError("SMS provider configuration error: CROPCARE_SMS_API_URL must use HTTPS.")
    if not parsed.hostname:
        raise RuntimeError("SMS provider configuration error: CROPCARE_SMS_API_URL must contain a valid hostname.")
    if parsed.username is not None or parsed.password is not None:
        raise RuntimeError("SMS provider configuration error: embedded credentials in URL are prohibited.")
    return cleaned


def validate_sms_timeout(timeout_seconds: float) -> float:
    """Validates SMS HTTP timeout in (0, 60] seconds."""
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)):
        raise RuntimeError("SMS provider configuration error: timeout must be numeric.")
    val = float(timeout_seconds)
    if not math.isfinite(val) or val <= 0.0 or val > MAX_SMS_TIMEOUT_SECONDS:
        raise RuntimeError(
            f"SMS provider configuration error: timeout must be > 0 and <= {MAX_SMS_TIMEOUT_SECONDS} seconds."
        )
    return val


class ConfiguredHTTPSMSProvider:
    """
    Production SMS provider adapter requiring explicit HTTPS URL, API key, and bounded timeout.
    Fails closed if configuration is invalid or transport is unwired.
    """

    def __init__(
        self,
        api_url: str,
        api_key: str,
        sender_id: Optional[str] = None,
        timeout_seconds: float = DEFAULT_SMS_TIMEOUT_SECONDS,
    ) -> None:
        self.api_url = validate_sms_api_url(api_url)
        if not isinstance(api_key, str) or not api_key.strip():
            raise RuntimeError("SMS provider configuration error: CROPCARE_SMS_API_KEY is missing.")
        self.api_key = api_key.strip()
        self.sender_id = sender_id.strip() if sender_id else None
        self.timeout_seconds = validate_sms_timeout(timeout_seconds)

    def _dispatch_http(self, mobile_number: str, message_text: str) -> SMSDeliveryResult:
        """Isolated transport hook; unwired stub fails closed rather than returning fake success."""
        return SMSDeliveryResult(
            status="failed",
            provider="configured_http",
            message_id=None,
            detail="External SMS gateway transport not configured.",
        )

    def send_otp(self, mobile_number: str, message_text: str) -> SMSDeliveryResult:
        try:
            return self._dispatch_http(mobile_number, message_text)
        except TimeoutError:
            return SMSDeliveryResult(
                status="failed",
                provider="configured_http",
                message_id=None,
                detail="SMS provider request timed out.",
            )
        except Exception:
            return SMSDeliveryResult(
                status="failed",
                provider="configured_http",
                message_id=None,
                detail="SMS provider delivery error.",
            )


class Fast2SMSOTPProvider:
    """
    Fast2SMS Smart OTP Send API provider (POST https://www.fast2sms.com/dev/otp/send).
    Passes the locally generated 6-digit OTP via the optional 'otp' parameter so
    the SMS code matches CROPCARE AI's locally hashed OTPChallenge.
    Never logs or exposes the API key or plaintext OTP.
    """

    DEFAULT_API_URL = "https://www.fast2sms.com/dev/otp/send"

    def __init__(
        self,
        api_key: str,
        otp_id: str,
        api_url: str = DEFAULT_API_URL,
        timeout_seconds: float = DEFAULT_SMS_TIMEOUT_SECONDS,
    ) -> None:
        self.api_url = validate_sms_api_url(api_url)
        if not isinstance(api_key, str) or not api_key.strip():
            raise RuntimeError("Fast2SMS configuration error: API key is missing.")
        if not isinstance(otp_id, str) or not otp_id.strip():
            raise RuntimeError("Fast2SMS configuration error: CROPCARE_FAST2SMS_OTP_ID is missing.")
        self.api_key = api_key.strip()
        self.otp_id = otp_id.strip()
        self.timeout_seconds = validate_sms_timeout(timeout_seconds)

    @staticmethod
    def _extract_10_digit_mobile(mobile_number: str) -> str:
        digits = re.sub(r"\D+", "", mobile_number or "")
        if len(digits) == 12 and digits.startswith("91"):
            digits = digits[2:]
        elif len(digits) == 11 and digits.startswith("0"):
            digits = digits[1:]
        if not re.fullmatch(r"[6-9]\d{9}", digits):
            raise ValueError("Invalid 10-digit Indian mobile number for Fast2SMS.")
        return digits

    @staticmethod
    def _extract_otp_code(message_text: str) -> str:
        match = re.search(r"\b(\d{6})\b", message_text or "")
        if not match:
            raise ValueError("6-digit OTP code not found in dispatch payload.")
        return match.group(1)

    def send_otp(self, mobile_number: str, message_text: str) -> SMSDeliveryResult:
        try:
            mobile_10 = self._extract_10_digit_mobile(mobile_number)
            otp_code = self._extract_otp_code(message_text)
        except ValueError as err:
            return SMSDeliveryResult(
                status="failed",
                provider="fast2sms",
                message_id=None,
                detail=str(err),
            )

        headers = {
            "authorization": self.api_key,
            "Content-Type": "application/json",
        }
        payload = {
            "mobile": mobile_10,
            "otp_id": self.otp_id,
            "otp": otp_code,
            "otp_expiry": 5,
        }
        try:
            resp = requests.post(
                self.api_url,
                headers=headers,
                json=payload,
                timeout=self.timeout_seconds,
            )
        except requests.Timeout:
            return SMSDeliveryResult(
                status="failed",
                provider="fast2sms",
                message_id=None,
                detail="Fast2SMS request timed out.",
            )
        except requests.RequestException:
            return SMSDeliveryResult(
                status="failed",
                provider="fast2sms",
                message_id=None,
                detail="Fast2SMS connection error.",
            )

        if resp.status_code != 200:
            return SMSDeliveryResult(
                status="failed",
                provider="fast2sms",
                message_id=None,
                detail=f"Fast2SMS returned HTTP {resp.status_code}.",
            )

        try:
            data = resp.json()
        except ValueError:
            return SMSDeliveryResult(
                status="failed",
                provider="fast2sms",
                message_id=None,
                detail="Fast2SMS returned invalid JSON response.",
            )

        if not isinstance(data, dict) or not data.get("return"):
            return SMSDeliveryResult(
                status="failed",
                provider="fast2sms",
                message_id=None,
                detail="Fast2SMS rejected OTP dispatch.",
            )

        request_id = data.get("request_id")
        return SMSDeliveryResult(
            status="queued",
            provider="fast2sms",
            message_id=str(request_id) if request_id else None,
            detail="Fast2SMS Smart OTP dispatch accepted.",
        )


def get_sms_provider() -> SMSProvider:
    """
    Resolves the active SMS provider based on CROPCARE_ENV and CROPCARE_SMS_PROVIDER.
    Production always rejects 'mock' and requires valid HTTPS provider credentials.
    """
    active_env = os.getenv("CROPCARE_ENV", settings.APP_ENV).strip().lower()
    provider_name = os.getenv("CROPCARE_SMS_PROVIDER", settings.SMS_PROVIDER).strip().lower()

    if active_env == "production" and provider_name == "mock":
        raise RuntimeError("Mock SMS provider cannot be used in production.")

    if provider_name == "mock":
        return MockSMSProvider()

    raw_timeout = os.getenv("CROPCARE_SMS_TIMEOUT_SECONDS")
    timeout_val = float(raw_timeout) if raw_timeout is not None else settings.SMS_TIMEOUT_SECONDS

    if provider_name == "fast2sms":
        api_key = (
            os.getenv("CROPCARE_FAST2SMS_API_KEY")
            or os.getenv("FAST2SMS_API_KEY")
            or os.getenv("CROPCARE_SMS_API_KEY")
            or settings.SMS_API_KEY
            or ""
        )
        otp_id = (
            os.getenv("CROPCARE_FAST2SMS_OTP_ID")
            or os.getenv("FAST2SMS_OTP_ID")
            or os.getenv("CROPCARE_SMS_SENDER_ID")
            or settings.SMS_SENDER_ID
            or ""
        )
        api_url = (
            os.getenv("CROPCARE_SMS_API_URL")
            or settings.SMS_API_URL
            or Fast2SMSOTPProvider.DEFAULT_API_URL
        )
        return Fast2SMSOTPProvider(
            api_key=api_key,
            otp_id=otp_id,
            api_url=api_url,
            timeout_seconds=timeout_val,
        )

    api_url = os.getenv("CROPCARE_SMS_API_URL") or settings.SMS_API_URL or ""
    api_key = os.getenv("CROPCARE_SMS_API_KEY") or settings.SMS_API_KEY or ""
    sender_id = os.getenv("CROPCARE_SMS_SENDER_ID") or settings.SMS_SENDER_ID
    return ConfiguredHTTPSMSProvider(
        api_url=api_url,
        api_key=api_key,
        sender_id=sender_id,
        timeout_seconds=timeout_val,
    )
