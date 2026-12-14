"""
Stage 4 Production Asset Configuration & Diagnostics Tests:
- Local default asset paths & /data env overrides
- SHA-256 verification (match & mismatch)
- Missing-asset readiness detection (no secrets leaked)
- HybridRetrievalEngine honors env overrides
- OpenAI provider config check without silent mock fallback
"""

from pathlib import Path

import pytest

from app.core.asset_verifier import (
    KNOWN_ASSET_SHA256,
    check_asset_readiness,
    resolve_asset_paths,
    verify_file_sha256,
)
from app.services.hybrid_retrieval_service import HybridRetrievalEngine
from app.services.llm_provider import LLMConfigurationError, OpenAICloudProvider


def test_local_default_assets_exist_and_match_sha256(monkeypatch):
    for var in (
        "CROPCARE_MODEL_PATH",
        "CROPCARE_RAG_KNOWLEDGE_DIR",
        "CROPCARE_RAG_FTS_DB_PATH",
        "CROPCARE_RAG_SEMANTIC_INDEX_PATH",
        "CROPCARE_RAG_EMBEDDING_MODEL_PATH",
    ):
        monkeypatch.delenv(var, raising=False)

    paths = resolve_asset_paths()
    readiness = check_asset_readiness(paths)
    assert readiness["required_assets_ready"] is True
    assert readiness["missing_assets"] == []

    for name, expected_hash in KNOWN_ASSET_SHA256.items():
        assert verify_file_sha256(paths[name], expected_hash) is True


def test_env_overrides_resolve_production_data_paths(monkeypatch, tmp_path):
    monkeypatch.setenv("CROPCARE_MODEL_PATH", "/data/models/best_model.pth")
    monkeypatch.setenv("CROPCARE_RAG_KNOWLEDGE_DIR", "/data/knowledge/processed")
    monkeypatch.delenv("CROPCARE_RAG_FTS_DB_PATH", raising=False)
    monkeypatch.delenv("CROPCARE_RAG_SEMANTIC_INDEX_PATH", raising=False)
    monkeypatch.delenv("CROPCARE_RAG_EMBEDDING_MODEL_PATH", raising=False)

    paths = resolve_asset_paths()
    assert paths["model_checkpoint"] == Path("/data/models/best_model.pth")
    assert paths["rag_fts_db"] == Path("/data/knowledge/processed/knowledge_fts.db")
    assert paths["rag_semantic_index"] == Path("/data/knowledge/processed/semantic_index.npz")
    assert paths["rag_embedding_model"] == Path("/data/knowledge/processed/embedding_model.joblib")

    rag_dir = tmp_path / "rag_override"
    monkeypatch.setenv("CROPCARE_RAG_KNOWLEDGE_DIR", str(rag_dir))
    eng = HybridRetrievalEngine()
    assert eng.db_path == rag_dir / "knowledge_fts.db"
    assert eng.index_path == rag_dir / "semantic_index.npz"
    assert eng.model_path == rag_dir / "embedding_model.joblib"


def test_missing_file_and_bad_checksum_detection(tmp_path):
    fake_file = tmp_path / "missing.pth"
    assert verify_file_sha256(fake_file, "0" * 64) is False

    bad_file = tmp_path / "bad.bin"
    bad_file.write_bytes(b"corrupted-content")
    assert verify_file_sha256(bad_file, "0" * 64) is False

    res = check_asset_readiness({"model_checkpoint": fake_file})
    assert res["required_assets_ready"] is False
    assert "model_checkpoint" in res["missing_assets"]


def test_readiness_diagnostics_never_expose_secrets(monkeypatch):
    secret = "sk-super-secret-do-not-expose-12345"
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    res = check_asset_readiness()
    assert secret not in str(res)
    assert res["optional_services"]["llm_provider"] == "openai"
    assert res["optional_services"]["llm_key_configured"] is True


def test_openai_provider_never_falls_back_silently_to_mock(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setattr("app.services.llm_provider.settings.LLM_API_KEY", "")
    provider = OpenAICloudProvider(api_key="")
    provider._api_key = ""
    with pytest.raises(LLMConfigurationError, match="OPENAI_API_KEY"):
        provider.generate(prompt="Test prompt")
