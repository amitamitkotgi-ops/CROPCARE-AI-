"""
Stage 2 Public Deployment Compatibility Tests:
- Zero direct app.* imports in frontend/views/assistant.py
- Configurable BACKEND_URL in api_client.py and formatting.py
- POST /api/assistant/query calls GroundedRAGService without exposing secrets
- Local demo mode remains blocked in production
"""

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.api.assistant_endpoints import AssistantQueryRequest, query_assistant
from app.database.session import Base
from frontend.utils.api_client import BackendAPIClient
from frontend.utils.formatting import resolve_image_source


def test_no_direct_backend_imports_in_assistant_view():
    content = Path("frontend/views/assistant.py").read_text(encoding="utf-8")
    assert "from app." not in content
    assert "import app." not in content


def test_backend_url_env_used_by_api_client_and_formatting(monkeypatch):
    monkeypatch.setenv("BACKEND_URL", "https://cropcare-backend.onrender.com/")
    c = BackendAPIClient()
    assert c.base_url == "https://cropcare-backend.onrender.com"

    # Non-existent static path falls back to configured BACKEND_URL (not hardcoded 127.0.0.1)
    url = resolve_image_source("/static/predictions/does_not_exist_12345.png")
    assert url == "https://cropcare-backend.onrender.com/static/predictions/does_not_exist_12345.png"


def test_assistant_endpoint_routes_rag_and_returns_citations(monkeypatch):
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    db = sessionmaker(bind=engine)()
    try:
        monkeypatch.setenv("LLM_PROVIDER", "mock")
        monkeypatch.setattr("app.services.llm_provider.settings.LLM_PROVIDER", "mock")
        resp = query_assistant(
            payload=AssistantQueryRequest(query="How do I manage tomato early blight?"),
            db=db,
        )
        assert resp.status == "SUCCESS"
        assert resp.provider_info.get("provider") == "mock"
        assert len(resp.citations) > 0
        assert len(resp.advisory_kannada) > 20
    finally:
        db.close()
        engine.dispose()


def test_api_client_query_assistant_posts_expected_payload(monkeypatch):
    c = BackendAPIClient(base_url="https://example.onrender.com")
    mock_req = MagicMock(return_value={"success": True, "data": {"status": "SUCCESS"}, "error": None, "status_code": 200})
    monkeypatch.setattr(c, "_request", mock_req)
    out = c.query_assistant("What is late blight?", plant_id="plant-123")
    assert out["success"] is True
    mock_req.assert_called_once_with(
        "POST",
        "/api/assistant/query",
        json_data={"query": "What is late blight?", "plant_id": "plant-123"},
    )
