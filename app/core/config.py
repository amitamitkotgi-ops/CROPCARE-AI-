"""
CROPCARE AI - Application Configuration & Settings
Module: app.core.config

Defines environment-driven application settings, security validation,
CORS origin validation, model checkpoint locations, and upload constraints.
"""

import os
import sys
from pathlib import Path
from typing import List, Optional, Set

from dotenv import load_dotenv

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

# Load local .env if present without overriding explicit process environment variables
load_dotenv(project_root / ".env", override=False)

from pydantic import BaseModel, Field

_KNOWN_WEAK_SECRETS: Set[str] = {
    "cropcare-ai-geodisease-rbac-secret-key-2026-v2.0-secure",
    "cropcare_phase9_geodisease_local_secret_key_2026",
    "REPLACE_WITH_32_PLUS_BYTE_RANDOM_HEX_SECRET",
    "REPLACE_WITH_32_PLUS_BYTE_RANDOM_HEX_PEPPER",
    "REPLACE_WITH_32_PLUS_BYTE_RANDOM_HEX_OTP_PEPPER",
    "changeme",
    "secret",
}

_SUPPORTED_JWT_ALGORITHMS: Set[str] = {"HS256"}


def _parse_cors_origins(raw: Optional[str]) -> List[str]:
    if not raw or not raw.strip():
        return ["http://localhost:8501", "http://127.0.0.1:8501"]
    return [item.strip() for item in raw.split(",") if item.strip()]


class Settings(BaseModel):
    """Application settings for CROPCARE AI FastAPI service."""

    # Environment & Project metadata
    APP_ENV: str = Field(default_factory=lambda: os.getenv("CROPCARE_ENV", "development").strip().lower())
    LOCAL_DEMO_MODE: bool = Field(
        default_factory=lambda: os.getenv("CROPCARE_LOCAL_DEMO_MODE", "false").strip().lower() in ("1", "true", "yes")
    )
    PROJECT_NAME: str = "CROPCARE AI"
    VERSION: str = "0.1.0"
    API_PREFIX: str = "/api"
    DEBUG: bool = False

    # Security & Authentication (strictly environment-driven; NO hardcoded secret fallback)
    AUTH_SECRET_KEY: Optional[str] = Field(
        default_factory=lambda: os.getenv("CROPCARE_AUTH_SECRET_KEY") or os.getenv("AUTH_SECRET_KEY")
    )
    PIN_PEPPER: Optional[str] = Field(
        default_factory=lambda: os.getenv("CROPCARE_PIN_PEPPER")
    )
    OTP_PEPPER: Optional[str] = Field(
        default_factory=lambda: os.getenv("CROPCARE_OTP_PEPPER")
    )
    JWT_ALGORITHM: str = Field(
        default_factory=lambda: os.getenv("CROPCARE_JWT_ALGORITHM", "HS256").strip().upper()
    )
    ACCESS_TOKEN_EXPIRE_MINUTES: int = Field(
        default_factory=lambda: int(os.getenv("CROPCARE_ACCESS_TOKEN_EXPIRE_MINUTES", "720"))
    )
    CORS_ALLOWED_ORIGINS: List[str] = Field(
        default_factory=lambda: _parse_cors_origins(os.getenv("CROPCARE_CORS_ORIGINS"))
    )
    CORS_ALLOW_CREDENTIALS: bool = True

    # Stage 3C.2: Provider-Independent SMS & Isolated IP Rate-Limit Store
    SMS_PROVIDER: str = Field(
        default_factory=lambda: os.getenv("CROPCARE_SMS_PROVIDER", "mock").strip().lower()
    )
    SMS_API_URL: Optional[str] = Field(default_factory=lambda: os.getenv("CROPCARE_SMS_API_URL"))
    SMS_API_KEY: Optional[str] = Field(default_factory=lambda: os.getenv("CROPCARE_SMS_API_KEY"))
    SMS_SENDER_ID: Optional[str] = Field(default_factory=lambda: os.getenv("CROPCARE_SMS_SENDER_ID"))
    SMS_TIMEOUT_SECONDS: float = Field(
        default_factory=lambda: float(os.getenv("CROPCARE_SMS_TIMEOUT_SECONDS", "10.0"))
    )
    RATE_LIMIT_DB_PATH: Path = Field(
        default_factory=lambda: Path(
            os.getenv("CROPCARE_RATE_LIMIT_DB_PATH", str(project_root / "otp_ip_ratelimits.db"))
        )
    )

    # Paths (overridable for Render persistent disk /data while preserving local defaults)
    PROJECT_ROOT: Path = project_root
    MODEL_CHECKPOINT_PATH: Path = Field(
        default_factory=lambda: Path(
            os.getenv("CROPCARE_MODEL_PATH", str(project_root / "models" / "best_model.pth"))
        )
    )
    RAG_KNOWLEDGE_DIR: Path = Field(
        default_factory=lambda: Path(
            os.getenv("CROPCARE_RAG_KNOWLEDGE_DIR", str(project_root / "data" / "knowledge" / "processed"))
        )
    )
    RAG_FTS_DB_PATH: Path = Field(
        default_factory=lambda: Path(
            os.getenv(
                "CROPCARE_RAG_FTS_DB_PATH",
                str(
                    Path(os.getenv("CROPCARE_RAG_KNOWLEDGE_DIR", str(project_root / "data" / "knowledge" / "processed")))
                    / "knowledge_fts.db"
                ),
            )
        )
    )
    RAG_SEMANTIC_INDEX_PATH: Path = Field(
        default_factory=lambda: Path(
            os.getenv(
                "CROPCARE_RAG_SEMANTIC_INDEX_PATH",
                str(
                    Path(os.getenv("CROPCARE_RAG_KNOWLEDGE_DIR", str(project_root / "data" / "knowledge" / "processed")))
                    / "semantic_index.npz"
                ),
            )
        )
    )
    RAG_EMBEDDING_MODEL_PATH: Path = Field(
        default_factory=lambda: Path(
            os.getenv(
                "CROPCARE_RAG_EMBEDDING_MODEL_PATH",
                str(
                    Path(os.getenv("CROPCARE_RAG_KNOWLEDGE_DIR", str(project_root / "data" / "knowledge" / "processed")))
                    / "embedding_model.joblib"
                ),
            )
        )
    )
    SEVERITY_CONFIG_PATH: Path = project_root / "app" / "ml" / "severity_config.json"
    PROGRESSION_CONFIG_PATH: Path = project_root / "app" / "ml" / "progression_config.json"
    ENVIRONMENTAL_CONFIG_PATH: Path = project_root / "app" / "ml" / "environmental_config.json"
    GEOSPATIAL_CONFIG_PATH: Path = project_root / "app" / "ml" / "geospatial_config.json"
    PREDICTIONS_DIR: Path = project_root / "models" / "predictions"
    LEAF_CAPTURES_DIR: Path = project_root / "models" / "predictions" / "leaf_captures"
    EXPLAINABILITY_DIR: Path = project_root / "models" / "explainability"
    SEVERITY_DIR: Path = project_root / "models" / "severity"

    # Upload validation constraints
    MAX_UPLOAD_SIZE_BYTES: int = 15 * 1024 * 1024  # 15 MB
    MIN_IMAGE_DIMENSION: int = 224  # Minimum pixel width & height
    ALLOWED_EXTENSIONS: Set[str] = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    ALLOWED_MIME_TYPES: Set[str] = {
        "image/jpeg",
        "image/png",
        "image/webp",
        "image/bmp",
        "application/octet-stream"  # For binary upload clients
    }

    # Phase 9: Cloud LLM & Grounded RAG Configuration
    LLM_PROVIDER: str = Field(
        default_factory=lambda: os.getenv("LLM_PROVIDER", "mock").strip().lower()
    )  # "mock" | "openai" | "gemini" | "generic_http"
    LLM_API_KEY: str = Field(
        default_factory=lambda: (
            os.getenv("OPENAI_API_KEY")
            if os.getenv("LLM_PROVIDER", "mock").strip().lower() == "openai"
            else (os.getenv("GEMINI_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY") or "")
        ).strip()
        if os.getenv("LLM_PROVIDER", "mock").strip().lower() == "openai"
        and os.getenv("OPENAI_API_KEY")
        else (os.getenv("GEMINI_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY") or "").strip()
    )
    LLM_MODEL_NAME: str = Field(
        default_factory=lambda: (
            os.getenv("OPENAI_MODEL", "").strip()
            or os.getenv("LLM_MODEL_NAME", "").strip()
            or "gpt-4o-mini"
        )
        if os.getenv("LLM_PROVIDER", "mock").strip().lower() == "openai"
        else (
            os.getenv("LLM_MODEL_NAME", "").strip()
            or (
                "gemini-3.8-flash"
                if os.getenv("LLM_PROVIDER", "mock").strip().lower() == "gemini"
                else "mock-kannada-llm-v1"
            )
        )
    )
    LLM_API_BASE_URL: str = Field(
        default_factory=lambda: os.getenv("LLM_API_BASE_URL", "https://generativelanguage.googleapis.com/v1beta").strip()
    )
    LLM_TIMEOUT_SECONDS: float = Field(
        default_factory=lambda: float(os.getenv("LLM_TIMEOUT_SECONDS", "30.0"))
    )
    LLM_TEMPERATURE: float = Field(
        default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.2"))
    )
    LLM_MAX_OUTPUT_TOKENS: int = Field(
        default_factory=lambda: int(os.getenv("LLM_MAX_OUTPUT_TOKENS", "1024"))
    )
    RAG_TOP_K: int = Field(
        default_factory=lambda: int(os.getenv("RAG_TOP_K", "3"))
    )

    def is_local_demo_enabled(self) -> bool:
        """Returns True only when CROPCARE_LOCAL_DEMO_MODE is enabled outside production."""
        active_env = os.getenv("CROPCARE_ENV", self.APP_ENV).strip().lower()
        if active_env == "production":
            return False
        raw_flag = os.getenv("CROPCARE_LOCAL_DEMO_MODE")
        if raw_flag is not None:
            return raw_flag.strip().lower() in ("1", "true", "yes")
        return bool(self.LOCAL_DEMO_MODE)

    def validate_cors_origins(
        self,
        origins: Optional[List[str]] = None,
        allow_credentials: Optional[bool] = None,
    ) -> List[str]:
        """Validates trusted CORS origins and rejects wildcard '*' when credentials are enabled."""
        target_origins = self.CORS_ALLOWED_ORIGINS if origins is None else origins
        creds = self.CORS_ALLOW_CREDENTIALS if allow_credentials is None else allow_credentials

        if not target_origins:
            raise ValueError("CORS configuration error: at least one trusted origin is required.")

        for origin in target_origins:
            cleaned = origin.strip()
            if creds and "*" in cleaned:
                raise ValueError(
                    "CORS security error: wildcard origin '*' is prohibited when allow_credentials=True."
                )
            if not (cleaned.startswith("http://") or cleaned.startswith("https://")):
                raise ValueError(
                    f"CORS configuration error: invalid origin scheme '{cleaned}'."
                )
        return [o.strip() for o in target_origins]

    def validate_auth_security_config(
        self,
        env: Optional[str] = None,
        auth_secret: Optional[str] = None,
        pin_pepper: Optional[str] = None,
        otp_pepper: Optional[str] = None,
        jwt_algorithm: Optional[str] = None,
        require_otp_pepper: bool = False,
    ) -> None:
        """
        Validates authentication secrets and algorithms.
        In production, missing or weak (<32 chars or placeholder) secrets fail closed.
        """
        active_env = (self.APP_ENV if env is None else env).strip().lower()
        secret = self.AUTH_SECRET_KEY if auth_secret is None else auth_secret
        pepper = self.PIN_PEPPER if pin_pepper is None else pin_pepper
        o_pepper = self.OTP_PEPPER if otp_pepper is None else otp_pepper
        alg = (self.JWT_ALGORITHM if jwt_algorithm is None else jwt_algorithm).strip().upper()

        if alg not in _SUPPORTED_JWT_ALGORITHMS:
            raise RuntimeError(f"Unsupported JWT algorithm '{alg}'. Allowed: {sorted(_SUPPORTED_JWT_ALGORITHMS)}")

        if not secret or not secret.strip():
            raise RuntimeError("Missing required authentication secret: CROPCARE_AUTH_SECRET_KEY.")

        if secret.strip() in _KNOWN_WEAK_SECRETS or len(secret.strip()) < 32:
            if active_env == "production":
                raise RuntimeError(
                    "Weak or placeholder CROPCARE_AUTH_SECRET_KEY rejected in production (minimum 32 characters)."
                )

        if active_env == "production":
            if not pepper or not pepper.strip():
                raise RuntimeError("Missing required PIN pepper in production: CROPCARE_PIN_PEPPER.")
            if pepper.strip() in _KNOWN_WEAK_SECRETS or len(pepper.strip()) < 32:
                raise RuntimeError(
                    "Weak or placeholder CROPCARE_PIN_PEPPER rejected in production (minimum 32 characters)."
                )
            if require_otp_pepper:
                if not o_pepper or not o_pepper.strip():
                    raise RuntimeError("Missing required OTP pepper in production: CROPCARE_OTP_PEPPER.")
                if o_pepper.strip() in _KNOWN_WEAK_SECRETS or len(o_pepper.strip()) < 32:
                    raise RuntimeError(
                        "Weak or placeholder CROPCARE_OTP_PEPPER rejected in production (minimum 32 characters)."
                    )

    def validate_startup_security(self) -> None:
        """
        Startup security gate executed during FastAPI lifespan.
        Validates CORS and JWT algorithm in all environments, and fails closed
        in production when required auth secrets, PIN pepper, or OTP pepper are missing or weak.
        Never includes secret values in error messages.
        """
        active_env = os.getenv("CROPCARE_ENV", self.APP_ENV).strip().lower()
        auth_secret = os.getenv("CROPCARE_AUTH_SECRET_KEY") or os.getenv("AUTH_SECRET_KEY") or self.AUTH_SECRET_KEY
        pin_pepper = os.getenv("CROPCARE_PIN_PEPPER") or self.PIN_PEPPER
        otp_pepper = os.getenv("CROPCARE_OTP_PEPPER") or self.OTP_PEPPER
        jwt_alg = os.getenv("CROPCARE_JWT_ALGORITHM", self.JWT_ALGORITHM).strip().upper()
        cors_raw = os.getenv("CROPCARE_CORS_ORIGINS")
        origins = _parse_cors_origins(cors_raw) if cors_raw is not None else self.CORS_ALLOWED_ORIGINS

        self.validate_cors_origins(origins=origins, allow_credentials=self.CORS_ALLOW_CREDENTIALS)

        if jwt_alg not in _SUPPORTED_JWT_ALGORITHMS:
            raise RuntimeError(f"Unsupported JWT algorithm '{jwt_alg}'. Allowed: {sorted(_SUPPORTED_JWT_ALGORITHMS)}")

        if active_env == "production":
            self.validate_auth_security_config(
                env=active_env,
                auth_secret=auth_secret,
                pin_pepper=pin_pepper,
                otp_pepper=otp_pepper,
                jwt_algorithm=jwt_alg,
                require_otp_pepper=True,
            )


settings = Settings()
# Ensure output directories exist
settings.PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
settings.LEAF_CAPTURES_DIR.mkdir(parents=True, exist_ok=True)
settings.EXPLAINABILITY_DIR.mkdir(parents=True, exist_ok=True)
settings.SEVERITY_DIR.mkdir(parents=True, exist_ok=True)
