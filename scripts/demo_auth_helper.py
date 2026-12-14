"""
CROPCARE AI — Local Academic Demo Authentication Helper
Strictly disabled when CROPCARE_ENV == "production".

Supports two safe local-demo workflows without exposing OTPs in the UI or logs:
1. seed-farmer: Create or reset a local demo farmer account (Mobile + 4-digit PIN)
   for direct Sign In during an academic demonstration.
2. set-latest-otp: Assign a known 6-digit test code hash to the latest pending
   OTPChallenge for a mobile number so the 3-step OTP registration/reset UI
   can be demonstrated offline without a real SMS gateway.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from sqlalchemy.orm import Session

from app.core.auth import hash_pin, validate_pin_policy
from app.core.config import settings
from app.database.auth_models import OTPChallenge, User
from app.database.session import SessionLocal
from app.services.otp_service import hash_otp, normalize_mobile_number


def assert_non_production() -> None:
    """Blocks demo helper execution whenever CROPCARE_ENV is production."""
    active_env = os.getenv("CROPCARE_ENV", settings.APP_ENV).strip().lower()
    if active_env == "production":
        raise RuntimeError("Demo auth helper is strictly disabled in production.")


def seed_demo_farmer(
    db: Session,
    mobile: str,
    pin: str,
    display_name: str = "Demo Farmer",
    preferred_language: str = "en",
) -> str:
    """Creates or updates a local demo farmer account using existing PIN hashing."""
    assert_non_production()
    norm_mobile = normalize_mobile_number(mobile)
    validate_pin_policy(pin, mobile_number=norm_mobile)
    pin_salt, pin_hash = hash_pin(pin)
    lang = preferred_language if preferred_language in ("en", "kn") else "en"

    user = db.query(User).filter(User.mobile_number == norm_mobile).first()
    if user is None:
        user = User(
            user_id=str(uuid.uuid4()),
            mobile_number=norm_mobile,
            display_name=display_name.strip() or "Demo Farmer",
            preferred_language=lang,
            pin_hash=pin_hash,
            pin_salt=pin_salt,
            role="farmer",
            is_active=True,
        )
        db.add(user)
    else:
        user.display_name = display_name.strip() or user.display_name
        user.preferred_language = lang
        user.pin_salt = pin_salt
        user.pin_hash = pin_hash
        user.failed_pin_attempts = 0
        user.locked_until = None
        user.is_active = True
    db.commit()
    return norm_mobile


def set_latest_demo_otp(db: Session, mobile: str, otp_code: str) -> str:
    """Updates the latest unconsumed OTPChallenge for a mobile number with a known test code hash."""
    assert_non_production()
    if not re.fullmatch(r"\d{6}", otp_code.strip()):
        raise ValueError("OTP must be exactly 6 numeric digits.")
    norm_mobile = normalize_mobile_number(mobile)

    challenge = (
        db.query(OTPChallenge)
        .filter(
            OTPChallenge.mobile_number == norm_mobile,
            OTPChallenge.is_consumed.is_(False),
        )
        .order_by(OTPChallenge.created_at.desc())
        .first()
    )
    if challenge is None:
        raise LookupError("No pending unconsumed OTP challenge found for this mobile number.")

    otp_salt, otp_hash = hash_otp(otp_code.strip())
    challenge.otp_salt = otp_salt
    challenge.otp_hash = otp_hash
    challenge.verify_attempts = 0
    challenge.expires_at = datetime.now(timezone.utc).replace(tzinfo=None) + timedelta(minutes=10)
    db.commit()
    return challenge.challenge_id


def main() -> int:
    parser = argparse.ArgumentParser(description="CROPCARE AI Local Academic Demo Auth Helper")
    sub = parser.add_subparsers(dest="command", required=True)

    p_seed = sub.add_parser("seed-farmer", help="Create/reset a local demo farmer account")
    p_seed.add_argument("--mobile", required=True, help="10-digit Indian mobile number")
    p_seed.add_argument("--pin", required=True, help="4-digit numeric PIN (avoid weak patterns)")
    p_seed.add_argument("--name", default="Demo Farmer", help="Farmer display name")
    p_seed.add_argument("--lang", default="en", choices=["en", "kn"], help="Preferred language")

    p_otp = sub.add_parser("set-latest-otp", help="Set test OTP hash on latest pending challenge")
    p_otp.add_argument("--mobile", required=True, help="10-digit Indian mobile number")
    p_otp.add_argument("--otp", required=True, help="6-digit numeric OTP code")

    args = parser.parse_args()
    assert_non_production()

    with SessionLocal() as db:
        if args.command == "seed-farmer":
            norm = seed_demo_farmer(db, args.mobile, args.pin, args.name, args.lang)
            print(f"Demo farmer ready: {norm} (role=farmer)")
        elif args.command == "set-latest-otp":
            cid = set_latest_demo_otp(db, args.mobile, args.otp)
            print(f"Pending OTP challenge updated for {args.mobile} (challenge_id={cid})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
