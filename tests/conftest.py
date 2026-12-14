"""
Pytest configuration and isolated test-only staff fixture environment setup.
Ensures production code contains zero hardcoded demo credentials while keeping
existing geospatial endpoint/E2E tests compatible during isolated test runs.
"""

import json
import os
import secrets

from app.core.auth import (
    ROLE_EXPERT_AGRONOMIST,
    ROLE_EXTENSION_OFFICER,
    ROLE_SYSTEM_ADMIN,
    hash_password,
)

# Inject ephemeral test-only staff credentials if not already provided
if not os.getenv("CROPCARE_STAFF_CREDENTIALS_JSON"):
    _s_exp, _h_exp = hash_password("ExpertPassword2026!", "f8e7d6c5b4a39281")
    _s_off, _h_off = hash_password("OfficerPassword2026!", "1234567890abcdef")
    _s_adm, _h_adm = hash_password("AdminPassword2026!", "fedcba0987654321")
    os.environ["CROPCARE_STAFF_CREDENTIALS_JSON"] = json.dumps({
        "dr_sharma": {
            "user_id": "EXPERT-AG-01",
            "role": ROLE_EXPERT_AGRONOMIST,
            "display_name": "Dr. Ananya Sharma",
            "organization": "ICAR-IARI Plant Pathology Division",
            "salt": _s_exp,
            "hash": _h_exp,
        },
        "officer_mehta": {
            "user_id": "EXT-OFF-01",
            "role": ROLE_EXTENSION_OFFICER,
            "display_name": "Kavita Mehta",
            "organization": "Maharashtra State Agri Extension Dept",
            "salt": _s_off,
            "hash": _h_off,
        },
        "admin_user": {
            "user_id": "SYS-ADM-01",
            "role": ROLE_SYSTEM_ADMIN,
            "display_name": "CropCare System Administrator",
            "organization": "CROPCARE AI Central Infrastructure",
            "salt": _s_adm,
            "hash": _h_adm,
        },
    })

if not os.getenv("CROPCARE_PIN_PEPPER"):
    os.environ["CROPCARE_PIN_PEPPER"] = secrets.token_hex(32)

if not os.getenv("CROPCARE_OTP_PEPPER"):
    os.environ["CROPCARE_OTP_PEPPER"] = secrets.token_hex(32)
