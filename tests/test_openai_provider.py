"""
Focused tests for OpenAICloudProvider and GroundedRAGService integration.
Uses mocked OpenAI SDK responses only; never sends paid API requests or exposes secrets.
"""

import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx2 as httpx
import pytest
from openai import APITimeoutError, AuthenticationError, RateLimitError

from app.services.llm_provider import (
    LLMConfigurationError,
    LLMProviderError,
    LLMTimeoutError,
    OpenAICloudProvider,
    get_llm_provider,
)
from app.services.rag_service import GroundedRAGService


def _fake_httpx_request() -> httpx.Request:
    return httpx.Request("POST", "https://api.openai.com/v1/chat/completions")


def _fake_httpx_response(status_code: int) -> httpx.Response:
    return httpx.Response(status_code=status_code, request=_fake_httpx_request())


def test_openai_missing_api_key_raises_config_error(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setattr("app.services.llm_provider.settings.LLM_API_KEY", "")
    provider = OpenAICloudProvider(api_key="")
    provider._api_key = ""
    with pytest.raises(LLMConfigurationError, match="OPENAI_API_KEY"):
        provider.generate(prompt="Test prompt")


def test_openai_invalid_api_key_graceful_and_never_logged(monkeypatch, caplog):
    secret = "sk-fake-invalid-secret-key-987654"
    mock_completions = MagicMock()
    mock_completions.create.side_effect = AuthenticationError(
        message=f"Incorrect API key provided: {secret}",
        response=_fake_httpx_response(401),
        body=None,
    )
    mock_client = SimpleNamespace(chat=SimpleNamespace(completions=mock_completions))
    monkeypatch.setattr("app.services.llm_provider.OpenAI", MagicMock(return_value=mock_client))

    provider = OpenAICloudProvider(api_key=secret, model_name="gpt-4o-mini")
    with caplog.at_level(logging.DEBUG):
        with pytest.raises(LLMConfigurationError) as exc_info:
            provider.generate(prompt="What is early blight?")
    assert secret not in str(exc_info.value)
    assert secret not in caplog.text


def test_openai_timeout_and_quota_error_handling(monkeypatch):
    secret = "sk-fake-secret-timeout-123456"
    mock_completions = MagicMock()
    mock_client = SimpleNamespace(chat=SimpleNamespace(completions=mock_completions))
    monkeypatch.setattr("app.services.llm_provider.OpenAI", MagicMock(return_value=mock_client))

    provider = OpenAICloudProvider(api_key=secret, timeout_seconds=5.0)

    mock_completions.create.side_effect = APITimeoutError(request=_fake_httpx_request())
    with pytest.raises(LLMTimeoutError, match="timed out"):
        provider.generate(prompt="Test timeout")

    mock_completions.create.side_effect = RateLimitError(
        message="You exceeded your current quota.",
        response=_fake_httpx_response(429),
        body=None,
    )
    with pytest.raises(LLMProviderError, match="quota"):
        provider.generate(prompt="Test quota")


def test_openai_rag_english_and_kannada_responses_without_key_leak(monkeypatch, caplog):
    secret = "sk-fake-valid-test-key-654321"
    captured_messages = []

    def fake_create(**kwargs):
        captured_messages.append(kwargs["messages"])
        user_msg = kwargs["messages"][-1]["content"]
        if "ಕನ್ನಡ" in user_msg or "ಟೊಮೇಟೊ" in user_msg:
            text = "ಟೊಮೇಟೊ ಅರ್ಲಿ ಬ್ಲೈಟ್ ನಿರ್ವಹಣೆಗೆ ಸೋಂಕಿತ ಕೆಳ ಎಲೆಗಳನ್ನು ತೆಗೆದುಹಾಕಿ ಮತ್ತು ತೋಟದ ನೈರ್ಮಲ್ಯ ಕಾಪಾಡಿ."
        else:
            text = "For tomato early blight, remove infected lower leaves and maintain field sanitation."
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=110, completion_tokens=28),
        )

    mock_completions = MagicMock()
    mock_completions.create.side_effect = fake_create
    mock_client = SimpleNamespace(chat=SimpleNamespace(completions=mock_completions))
    monkeypatch.setattr("app.services.llm_provider.OpenAI", MagicMock(return_value=mock_client))
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    monkeypatch.setenv("OPENAI_MODEL", "gpt-4o-mini")

    provider = get_llm_provider("openai")
    assert isinstance(provider, OpenAICloudProvider)
    assert provider.model_name == "gpt-4o-mini"

    rag = GroundedRAGService(llm_provider=provider)
    with caplog.at_level(logging.DEBUG):
        res_en = rag.answer_farmer_query("How do I manage tomato early blight safely?")
        res_kn = rag.answer_farmer_query("ಟೊಮೇಟೊ ಅರ್ಲಿ ಬ್ಲೈಟ್ ರೋಗಕ್ಕೆ ಸಲಹೆ ನೀಡಿ")

    assert res_en.status == "SUCCESS"
    assert res_en.provider_info["provider"] == "openai"
    assert res_en.provider_info["model"] == "gpt-4o-mini"
    assert len(res_en.citations) > 0
    assert "early blight" in res_en.advisory_kannada.lower()

    assert res_kn.status == "SUCCESS"
    assert res_kn.provider_info["provider"] == "openai"
    assert "ಟೊಮೇಟೊ" in res_kn.advisory_kannada

    # Verify RAG context was passed to OpenAI and secret never leaked
    assert len(captured_messages) == 2
    assert "[Document 1]" in captured_messages[0][-1]["content"]
    assert secret not in res_en.advisory_kannada
    assert secret not in res_kn.advisory_kannada
    assert secret not in str(res_en.provider_info)
    assert secret not in caplog.text
