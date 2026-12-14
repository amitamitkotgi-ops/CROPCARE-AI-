"""
CROPCARE AI — Production Asset Integrity & Safe Readiness Diagnostics
Validates required ML/RAG assets by existence, size, and optional SHA-256 checksum.
Never downloads untrusted files and never exposes secrets, URLs, or personal data.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Dict, Optional

from app.core.config import settings

# Baseline SHA-256 checksums for verified Stage 2/3 production assets
KNOWN_ASSET_SHA256: Dict[str, str] = {
    "model_checkpoint": "c5cbbb412e34db649afdf391378ab9ee2b107e0d7c6304625fdc6daaa6b34640",
    "rag_fts_db": "646959ae31686dedd1df5fd690aa67367816fe2c0b7226c1f62d727434784962",
    "rag_semantic_index": "dfb8d46e0789e35fe313cee039d450b61cf7e2c48248223ad9a4f78296849f2e",
    "rag_embedding_model": "d560e936861ad3a800892cb5ba3bf7fe9d7205fb34bfb59f245da1922e276caa",
}


def compute_sha256(file_path: Path) -> str:
    """Computes lowercase SHA-256 hex digest of a local file."""
    h = hashlib.sha256()
    with Path(file_path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_file_sha256(file_path: Path, expected_sha256: str) -> bool:
    """Returns True iff file exists, is non-empty, and matches expected SHA-256."""
    p = Path(file_path)
    if not p.exists() or not p.is_file() or p.stat().st_size == 0:
        return False
    return compute_sha256(p).lower() == expected_sha256.strip().lower()


def resolve_asset_paths() -> Dict[str, Path]:
    """Resolves active ML & RAG asset paths from current environment/settings."""
    base_dir = Path(os.getenv("CROPCARE_RAG_KNOWLEDGE_DIR", str(settings.RAG_KNOWLEDGE_DIR)))
    return {
        "model_checkpoint": Path(os.getenv("CROPCARE_MODEL_PATH", str(settings.MODEL_CHECKPOINT_PATH))),
        "rag_fts_db": Path(os.getenv("CROPCARE_RAG_FTS_DB_PATH", str(base_dir / "knowledge_fts.db"))),
        "rag_semantic_index": Path(os.getenv("CROPCARE_RAG_SEMANTIC_INDEX_PATH", str(base_dir / "semantic_index.npz"))),
        "rag_embedding_model": Path(os.getenv("CROPCARE_RAG_EMBEDDING_MODEL_PATH", str(base_dir / "embedding_model.joblib"))),
    }


def check_asset_readiness(paths: Optional[Dict[str, Path]] = None) -> Dict[str, Any]:
    """
    Returns safe, secret-free readiness diagnostics distinguishing required core
    ML/RAG asset availability from optional external AI/SMS service configuration.
    """
    resolved = paths or resolve_asset_paths()
    assets_status: Dict[str, Dict[str, Any]] = {}
    missing_assets = []
    for name, path in resolved.items():
        exists = path.exists() and path.is_file()
        size_bytes = path.stat().st_size if exists else 0
        ok = exists and size_bytes > 0
        assets_status[name] = {"available": ok, "size_bytes": size_bytes}
        if not ok:
            missing_assets.append(name)

    llm_provider = os.getenv("LLM_PROVIDER", settings.LLM_PROVIDER).strip().lower()
    if llm_provider == "openai":
        llm_configured = bool((os.getenv("OPENAI_API_KEY") or "").strip())
    elif llm_provider == "gemini":
        llm_configured = bool((os.getenv("GEMINI_API_KEY") or "").strip())
    elif llm_provider == "mock":
        llm_configured = True
    else:
        llm_configured = bool((os.getenv("LLM_API_KEY") or "").strip())

    sms_provider = os.getenv("CROPCARE_SMS_PROVIDER", settings.SMS_PROVIDER).strip().lower()
    return {
        "required_assets_ready": len(missing_assets) == 0,
        "missing_assets": missing_assets,
        "assets": assets_status,
        "optional_services": {
            "llm_provider": llm_provider,
            "llm_key_configured": llm_configured,
            "sms_provider": sms_provider,
        },
    }
