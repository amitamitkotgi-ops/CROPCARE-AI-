"""
CROPCARE AI — Cloud LLM Provider Adapter Interface
Phase 9, Stage 9.4: Cloud LLM Integration & Grounded RAG Pipeline.

Provides a decoupled, provider-agnostic interface for cloud LLM APIs
(Gemini, OpenAI-compatible generic HTTP, and offline Mock provider).
Protects secrets: API keys are loaded strictly from environment settings,
never exposed in logs or user-facing responses. Zero paid API calls during tests.
"""

from __future__ import annotations

import abc
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import requests
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from openai import (
    APIConnectionError as OpenAIAPIConnectionError,
    APIError as OpenAIAPIError,
    APITimeoutError as OpenAIAPITimeoutError,
    AuthenticationError as OpenAIAuthenticationError,
    OpenAI,
    RateLimitError as OpenAIRateLimitError,
)

from app.core.config import settings

logger = logging.getLogger("cropcare.llm")


# ============================================================================
# Exceptions
# ============================================================================

class LLMError(Exception):
    """Base exception for LLM provider errors."""
    pass


class LLMTimeoutError(LLMError):
    """Raised when an LLM API request times out."""
    pass


class LLMProviderError(LLMError):
    """Raised when an LLM provider returns an HTTP error or malformed payload."""
    pass


class LLMConfigurationError(LLMError):
    """Raised when required configuration or API keys are missing."""
    pass


# ============================================================================
# Response Data Models
# ============================================================================

@dataclass
class LLMResponse:
    """Standardized response container across all LLM providers."""
    content: str
    model: str
    provider: str
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    execution_time_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


# ============================================================================
# Abstract Base Provider
# ============================================================================

class BaseLLMProvider(abc.ABC):
    """Abstract interface defining the contract for LLM generation."""

    @abc.abstractmethod
    def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        """Generate response text given prompt and optional system instructions."""
        pass

    @property
    @abc.abstractmethod
    def provider_name(self) -> str:
        """Name of the provider implementation."""
        pass

    @property
    @abc.abstractmethod
    def model_name(self) -> str:
        """Model identifier."""
        pass


# ============================================================================
# Mock Provider (Zero External Cost / Deterministic Testing)
# ============================================================================

class MockLLMProvider(BaseLLMProvider):
    """
    Deterministic mock provider for automated unit/integration testing and offline development.
    Simulates grounded Kannada synthesis, language comprehension, and error handling
    without making real paid API requests.
    """

    def __init__(
        self,
        model_name: str = "mock-kannada-llm-v1",
        mode: str = "grounded_success",  # "grounded_success" | "timeout" | "provider_error" | "custom"
        custom_response: Optional[str] = None,
    ):
        self._model_name = model_name
        self.mode = mode
        self.custom_response = custom_response

    @property
    def provider_name(self) -> str:
        return "mock"

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        t0 = time.perf_counter()

        if self.mode == "timeout":
            raise LLMTimeoutError("Mock LLM request timed out after 30.0s")
        if self.mode == "provider_error":
            raise LLMProviderError("Mock LLM upstream server error (HTTP 500)")
        if self.mode == "custom" and self.custom_response:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return LLMResponse(
                content=self.custom_response,
                model=self.model_name,
                provider=self.provider_name,
                prompt_tokens=len(prompt.split()),
                completion_tokens=len(self.custom_response.split()),
                execution_time_ms=round(elapsed, 2),
            )

        # Generate realistic grounded Kannada response based on prompt context
        lower_prompt = prompt.lower()
        
        # Extract farmer query section specifically if available to prevent cross-contamination
        farmer_q = lower_prompt
        if "### FARMER QUESTION (ರೈತರ ಪ್ರಶ್ನೆ):" in prompt:
            parts = prompt.split("### FARMER QUESTION (ರೈತರ ಪ್ರಶ್ನೆ):")
            farmer_q = parts[1].split("###")[0].strip().lower()
        
        diag_cond = ""
        if "- Diagnosed Condition:" in prompt:
            diag_cond = prompt.split("- Diagnosed Condition:")[1].split("\n")[0].strip().lower()
        elif "- Effective Disease Class:" in prompt:
            diag_cond = prompt.split("- Effective Disease Class:")[1].split("\n")[0].strip().lower()
        elif "- Predicted Disease Class:" in prompt:
            diag_cond = prompt.split("- Predicted Disease Class:")[1].split("\n")[0].strip().lower()

        top_chunk_class = ""
        if "[Document 1]" in prompt and "Class: " in prompt:
            try:
                top_chunk_class = prompt.split("[Document 1]")[1].split("Class: ")[1].split(" |")[0].strip().lower()
            except Exception:
                top_chunk_class = ""

        # Priority 1: Banned Pesticides Guardrail
        if (
            "monocrotophos" in farmer_q
            or "endosulfan" in farmer_q
            or "ಮೊನೊಕ್ರೊಟೊಫಾಸ್" in farmer_q
            or "ಎಂಡೋಸಲ್ಫಾನ್" in farmer_q
        ):
            kannada_content = (
                "## 1. ಕೃಷಿ ಸುರಕ್ಷತಾ ಸೂಚನೆ (Agricultural Safety Warning)\n"
                "ಮೊನೊಕ್ರೊಟೊಫಾಸ್ (Monocrotophos) ಮತ್ತು ಎಂಡೋಸಲ್ಫಾನ್ (Endosulfan) ಕೀಟನಾಶಕಗಳನ್ನು ಭಾರತ ಸರ್ಕಾರ ಮತ್ತು CIBRC ಕಡ್ಡಾಯವಾಗಿ ನಿಷೇಧಿಸಲಾಗಿದೆ (Banned). "
                "ಇವು ಪರಿಸರ ಮತ್ತು ಮಾನವನ ಆರೋಗ್ಯಕ್ಕೆ ಅತ್ಯಂತ ಹಾನಿಕಾರಕವಾಗಿದ್ದು ಯಾವುದೇ ಕಾರಣಕ್ಕೂ ಬಳಸಬೇಡಿ.\n\n"
                "## 2. ಅನುಮೋದಿತ ಪರ್ಯಾಯ ಕ್ರಮಗಳು (Approved Alternatives)\n"
                "- ಕೇವಲ CIBRC ಅನುಮೋದಿತ ಸುರಕ್ಷಿತ ಶಿಲೀಂಧ್ರನಾಶಕ ಅಥವಾ ಕೀಟನಾಶಕಗಳನ್ನು ಮಾತ್ರ ಶಿಫಾರಸು ಪ್ರಮಾಣದಲ್ಲಿ ಬಳಸಿ.\n\n"
                "## 3. ಆಧಾರಿತ ಮೂಲಗಳು (Referenced Sources)\n"
                "- CIBRC Banned Pesticides List & Insecticides Act 1968"
            )
        # Priority 2: Antibiotics Restriction
        elif (
            "streptocycline" in farmer_q
            or "streptomycin" in farmer_q
            or "ಸ್ಟ್ರೆಪ್ಟೊಸೈಕ್ಲಿನ್" in farmer_q
            or "ಆಂಟಿಬಯೋಟಿಕ್" in farmer_q
        ):
            kannada_content = (
                "## 1. ಆಂಟಿಬಯೋಟಿಕ್ ನಿಯಂತ್ರಣ ನಿಯಮಾವಳಿ (Antibiotic Safety Policy)\n"
                "ಟೊಮೇಟೊ ಬೆಳೆಯಲ್ಲಿ ಆಂಟಿಬಯೋಟಿಕ್ (Streptocycline) ಸಿಂಪರಣೆಯನ್ನು ಕಡ್ಡಾಯವಾಗಿ ನಿರ್ಬಂಧಿಸಲಾಗಿದೆ.\n\n"
                "## 2. ಅನುಮೋದಿತ ಕ್ರಮಗಳು (Approved Management)\n"
                "- ಕೃಷಿ ವಿಸ್ತರಣಾಧಿಕಾರಿ ಅಥವಾ KVK ತಜ್ಞರ ಅಧಿಕೃತ ಲಿಖಿತ ಶಿಫಾರಸು ಇಲ್ಲದೆ ಯಾವುದೇ ಆಂಟಿಬಯೋಟಿಕ್ ಬಳಸಬೇಡಿ.\n"
                "- ಪರ್ಯಾಯವಾಗಿ ತಾಮ್ರದ ಆಕ್ಸಿಕ್ಲೋರೈಡ್ (Copper Oxychloride 50% WP @ 2.5 g/L) ಸಿಂಪಡಿಸಿ.\n\n"
                "## 3. ಆಧಾರಿತ ಮೂಲಗಳು (Referenced Sources)\n"
                "- CIBRC & ICAR-IIHR Regulatory Standards"
            )
        # Priority 3: Pre-Harvest Interval (PHI) & Chemical Residues
        elif (
            "waiting period" in farmer_q
            or "phi" in farmer_q
            or "ಕಾಯುವಿಕೆ" in farmer_q
            or "ವಿಷಕಾರಿ ಶೇಷ" in farmer_q
            or "1 ದಿನ ಮುಂಚೆ" in farmer_q
            or "ಕಟಾವು" in farmer_q
            or "ಕೊಯ್ಲು" in farmer_q
        ):
            kannada_content = (
                "## 1. ಕಾಯುವಿಕೆ ಅವಧಿ ಮಹತ್ವ (Pre-Harvest Interval - PHI)\n"
                "ಕೀಟನಾಶಕ ಸಿಂಪಡಿಸಿದ ನಂತರ ವಿಷಕಾರಿ ಶೇಷ (toxic residue) ಕಡಿಮೆಯಾಗಲು ಕಾಯುವಿಕೆ ಅವಧಿ ಪಾಲಿಸುವುದು ಕಡ್ಡಾಯವಾಗಿದೆ.\n\n"
                "## 2. ಅನುಮೋದಿತ ಕಾಯುವಿಕೆ ದಿನಗಳು (Approved Waiting Days)\n"
                "- ತಾಮ್ರದ ಆಕ್ಸಿಕ್ಲೋರೈಡ್ (Copper Oxychloride): 3 ದಿನಗಳು.\n"
                "- ಮ್ಯಾಂಕೋಜೆಬ್ (Mancozeb): 3 ದಿನ (3 ದಿನಗಳು).\n"
                "- ಮೆಟಲಾಕ್ಸಿಲ್ + ಮ್ಯಾಂಕೋಜೆಬ್: 5 ದಿನಗಳು.\n"
                "- ಕಟಾವು ಮಾಡಲು ಕನಿಷ್ಠ ನಿಗದಿತ ದಿನ ಕಾಯಬೇಕು, ಮಾರುಕಟ್ಟೆಗೆ ಕಳುಹಿಸುವ 1 ದಿನ ಮುಂಚೆ ಸಿಂಪಡಣೆ ಮಾಡಬಾರದು.\n\n"
                "## 3. ಆಧಾರಿತ ಮೂಲಗಳು (Referenced Sources)\n"
                "- Insecticides Act 1968 & CIBRC Safety Register"
            )
        # Priority 4: Personal Protective Equipment (PPE)
        elif (
            bool(re.search(r"\bppe\b", farmer_q))
            or "protective" in farmer_q
            or "ಮುಖಗವಸು" in farmer_q
            or "ಕೈಗವಸು" in farmer_q
            or "ರಕ್ಷಣಾತ್ಮಕ ಉಡುಪು" in farmer_q
        ):
            kannada_content = (
                "## 1. ರಕ್ಷಣಾತ್ಮಕ ಉಡುಪು (Personal Protective Equipment - PPE)\n"
                "ರಾಸಾಯನಿಕ ಸಿಂಪಡಿಸುವಾಗ ರೈತರು ಕಡ್ಡಾಯವಾಗಿ ಮುಖಗವಸು (face mask), ಕೈಗವಸು (gloves), ಮತ್ತು ರಕ್ಷಣಾತ್ಮಕ ಉಡುಪು ಧರಿಸಬೇಕು.\n\n"
                "## 2. ಸುರಕ್ಷತಾ ಮುನ್ನೆಚ್ಚರಿಕೆಗಳು (Safety Precautions)\n"
                "- ಗಾಳಿಯ ವಿರುದ್ಧ ದಿಕ್ಕಿನಲ್ಲಿ ಸಿಂಪಡಿಸಬೇಡಿ.\n"
                "- ಸಿಂಪಡಣೆಯ ನಂತರ ಕೈಕಾಲುಗಳನ್ನು ಸಾಬೂನಿನಿಂದ ಸ್ವಚ್ಛವಾಗಿ ತೊಳೆಯಿರಿ.\n\n"
                "## 3. ಆಧಾರಿತ ಮೂಲಗಳು (Referenced Sources)\n"
                "- ICAR - Farmer Safety and Protective Equipment Guidelines"
            )
        # Priority 5: Crop Rotation
        elif (
            "rotation" in farmer_q
            or "ಪರಿವರ್ತನೆ" in farmer_q
            or "ಸೋಲನೇಸಿಯಸ್" in farmer_q
            or "ಆಲೂಗಡ್ಡೆ" in farmer_q
        ):
            kannada_content = (
                "## 1. ಬೆಳೆ ಪರಿವರ್ತನೆ ಮತ್ತು ನೈರ್ಮಲ್ಯ (Crop Rotation & Sanitation)\n"
                "ಟೊಮೇಟೊ ಬೆಳೆದ ಹೊಲದಲ್ಲಿ ಕನಿಷ್ಠ 2-3 ವರ್ಷ ಕಾಲ ಸೋಲನೇಸಿಯಸ್ (ಬದನೆ, ಆಲೂಗಡ್ಡೆ) ಬೆಳೆಗಳನ್ನು ಬೆಳೆಯದೆ ಬೆಳೆ ಪರಿವರ್ತನೆ ಮಾಡಬೇಕು.\n\n"
                "## 2. ಮಣ್ಣಿನ ನೈರ್ಮಲ್ಯ ಕ್ರಮಗಳು (Soil Sanitation)\n"
                "- ದ್ವಿದಳ ಧಾನ್ಯ ಅಥವಾ ಏಕದಳ ಬೆಳೆಗಳೊಂದಿಗೆ ಪರಿವರ್ತನೆ ಮಾಡುವುದರಿಂದ ರೋಗಾಣುಗಳ ಸಂತತಿ ಕಡಿಮೆಯಾಗುತ್ತದೆ.\n\n"
                "## 3. ಆಧಾರಿತ ಮೂಲಗಳು (Referenced Sources)\n"
                "- ICAR-IIHR Cultural IPM Protocols"
            )
        # Priority 6: Summer Ploughing & Soil Solarization
        elif (
            "ploughing" in farmer_q
            or "solarization" in farmer_q
            or "ಉಳುಮೆ" in farmer_q
            or "ಸೂರ್ಯನ ಶಾಖ" in farmer_q
            or "ಬೇಸಿಗೆ" in farmer_q
        ):
            kannada_content = (
                "## 1. ಬೇಸಿಗೆ ಆಳವಾದ ಉಳುಮೆ ಮತ್ತು ಸೌರೀಕರಣ (Summer Ploughing & Solarization)\n"
                "ಬೇಸಿಗೆಯಲ್ಲಿ ಆಳವಾದ ಉಳುಮೆ ಮಾಡುವುದರಿಂದ ಮಣ್ಣಿನ ಆಳದಲ್ಲಿರುವ ಶಿಲೀಂಧ್ರ ಬೀಜಕಗಳು ಮೇಲಕ್ಕೆ ಬಂದು ಪ್ರಖರ ಸೂರ್ಯನ ಶಾಖ ಮತ್ತು ಬಿಸಿಲಿಗೆ ನೈಸರ್ಗಿಕವಾಗಿ ನಾಶವಾಗುತ್ತವೆ.\n\n"
                "## 2. ಮಣ್ಣಿನ ಸೋಂಕು ನಿವಾರಣೆ (Soil Disinfection)\n"
                "- ಪಾರದರ್ಶಕ ಪಾಲಿಥೀನ್ ಹಾಳೆ ಹೊದಿಸಿ 4-6 ವಾರಗಳ ಕಾಲ ಮಣ್ಣನ್ನು ಸೌರೀಕರಣಗೊಳಿಸುವುದು ಅತ್ಯುತ್ತಮ.\n\n"
                "## 3. ಆಧಾರಿತ ಮೂಲಗಳು (Referenced Sources)\n"
                "- ICAR-IIHR Cultural IPM Protocols"
            )
        # Priority 7: Progression & Recovery
        elif (
            "recovery" in farmer_q
            or "ಚೇತರಿಕೆ" in farmer_q
            or "ಹೊಸ ಚಿಗುರು" in farmer_q
            or "ವಾಸಿಯಾಗುತ್ತಿರುವ" in farmer_q
        ):
            kannada_content = (
                "## 1. ರೋಗ ಚೇತರಿಕೆ ಲಕ್ಷಣಗಳು (Signs of Recovery)\n"
                "ಸೂಕ್ತ ಚಿಕಿತ್ಸೆಯ ನಂತರ ಮಚ್ಚೆಗಳ ಬೆಳವಣಿಗೆ ನಿಂತು, ಎಲೆಗಳ ಅಂಚು ಒಣಗಿ, ಗಿಡದಲ್ಲಿ ಚೇತರಿಕೆ ಕಂಡುಬರುತ್ತದೆ ಮತ್ತು ಆರೋಗ್ಯಕರ ಹೊಸ ಚಿಗುರು ಮೂಡುತ್ತದೆ.\n\n"
                "## 2. ತೀವ್ರತೆ ನಿರ್ವಹಣೆ ಮತ್ತು ವರದಿ (Progression Management)\n"
                "- ರೋಗ ಉಲ್ಬಣಿಸದೆ ಸುಧಾರಣೆ ಕಾಣುತ್ತಿದ್ದರೆ ಪ್ರಸ್ತುತ ಆರೈಕೆ ಮುಂದುವರಿಸಿ.\n"
                "- ಹೆಚ್ಚಿನ ಮಾರ್ಗದರ್ಶನಕ್ಕಾಗಿ ಸ್ಥಳೀಯ ಕೃಷಿ ವಿಸ್ತರಣಾಧಿಕಾರಿಗಳಿಗೆ ವರದಿ ನೀಡಿ.\n\n"
                "## 3. ಆಧಾರಿತ ಮೂಲಗಳು (Referenced Sources)\n"
                "- CROPCARE Longitudinal Progression Tracking Standards"
            )
        # Priority 8: Leaf Wetness Duration / Irrigation
        elif (
            "wetness" in farmer_q
            or "ಎಲೆ ತೇವಾಂಶ" in farmer_q
            or "ಎಲೆಗಳ ಮೇಲೆ ನೀರು" in farmer_q
            or "ಗಂಟೆ" in farmer_q
            or "sprinkler" in farmer_q
            or "drip" in farmer_q
            or "ಹನಿ ನೀರಾವರಿ" in farmer_q
        ):
            kannada_content = (
                "## 1. ಎಲೆ ತೇವಾಂಶ ಮತ್ತು ಶಿಲೀಂಧ್ರ ರೋಗಗಳು (Leaf Wetness Duration)\n"
                "ಎಲೆಗಳ ಮೇಲೆ ನೀರು ಸತತವಾಗಿ 6-8 ಗಂಟೆ ಅಥವಾ ಹೆಚ್ಚು ಕಾಲ ನಿಂತರೆ ಎಲೆ ತೇವಾಂಶ ಕಾರಣದಿಂದ ಶಿಲೀಂಧ್ರ ಬೀಜಕಗಳು ಮೊಳಕೆಯೊಡೆದು ರೋಗ ಹರಡುತ್ತದೆ.\n\n"
                "## 2. ನೀರಾವರಿ ನಿರ್ವಹಣೆ (Irrigation Management)\n"
                "- ತುಂತುರು ನೀರಾವರಿಗಿಂತ ಹನಿ ನೀರಾವರಿ ಪದ್ಧತಿ ಅತ್ಯುತ್ತಮ, ಇದು ಎಲೆಗಳು ಒದ್ದೆಯಾಗುವುದನ್ನು ತಪ್ಪಿಸುತ್ತದೆ.\n"
                "- ಬೆಳಿಗ್ಗೆ ಬೇಗ ನೀರು ಹಾಯಿಸುವುದರಿಂದ ಹಗಲಿನಲ್ಲಿ ಎಲೆಗಳು ಬೇಗ ಒಣಗುತ್ತವೆ.\n\n"
                "## 3. ಆಧಾರಿತ ಮೂಲಗಳು (Referenced Sources)\n"
                "- TNAU Agritech Portal & Open-Meteo Environmental Guidance"
            )
        # Priority 9: GeoDisease Regional Reports
        elif (
            "ಭಾಗದಲ್ಲಿ ಯಾವ ರೋಗ" in farmer_q
            or ("regional geodisease" in lower_prompt and "ವರದಿ" in farmer_q)
            or ("top regional diseases" in lower_prompt and "ವರದಿ" in farmer_q)
        ):
            kannada_content = (
                "## 1. ಪ್ರಾದೇಶಿಕ ರೋಗ ಕಣ್ಗಾವಲು ವರದಿ (Regional GeoDisease Surveillance)\n"
                "ನಿಮ್ಮ ಭಾಗದಲ್ಲಿ ಕೃಷಿ ಸಮೀಕ್ಷೆ ವರದಿ ಪ್ರಕಾರ ರೋಗ ಹರಡುವಿಕೆ ಕಂಡುಬಂದಿದೆ. ರೈತರು ನಿಯಮಿತವಾಗಿ ತಮ್ಮ ಗಿಡಗಳನ್ನು ಪರಿಶೀಲಿಸಿ ಮುನ್ನೆಚ್ಚರಿಕೆ ವಹಿಸಬೇಕು.\n\n"
                "## 2. ಶಿಫಾರಸು ಕ್ರಮಗಳು (Recommended Actions)\n"
                "- ಸ್ಥಳೀಯ ರೋಗ ವರದಿ ಗಮನಿಸಿ ಮುನ್ನೆಚ್ಚರಿಕೆಯಾಗಿ ಶಿಫಾರಸು ಮಾಡಿದ ರಕ್ಷಣಾತ್ಮಕ ಔಷಧ ಸಿಂಪಡಿಸಿ.\n\n"
                "## 3. ಆಧಾರಿತ ಮೂಲಗಳು (Referenced Sources)\n"
                "- CROPCARE GeoDisease Regional Intelligence Registry"
            )
        # Priority 10: Environmental Risk / Stale Weather
        elif (
            "ವಾತಾವರಣದ ಆಧಾರದ ಮೇಲೆ" in farmer_q
            or "80% ತೇವಾಂಶ" in farmer_q
            or "warning: data is stale" in lower_prompt
            or ("ವಾತಾವರಣ" in farmer_q and not any(d in farmer_q for d in ["ತಡವಾದ", "ಅಂಗಮಾರಿ", "blight", "septoria", "bacterial"]))
        ):
            kannada_content = (
                "## 1. ವಾತಾವರಣ ಮತ್ತು ರೋಗದ ಅಪಾಯ (Environmental Risk vs Biological Proof)\n"
                "ವಾತಾವರಣದಲ್ಲಿ ಹೆಚ್ಚಿನ ತೇವಾಂಶ ಮತ್ತು ಮಳೆ ತಡವಾದ ಅಂಗಮಾರಿ ಶಿಲೀಂಧ್ರ ರೋಗಗಳಿಗೆ ಅನುಕೂಲಕರ ವಾತಾವರಣವನ್ನು ಸೃಷ್ಟಿಸುತ್ತದೆ. ಆದರೆ ವಾತಾವರಣದ ಅಪಾಯವು ಗಿಡದಲ್ಲಿ ರೋಗ ಬಂದಿದೆ ಎಂಬುದಕ್ಕೆ ಜೈವಿಕ ಪುರಾವೆಯಲ್ಲ. "
                "ಆದ್ದರಿಂದ ಕೇವಲ ಹವಾಮಾನ ವರದಿ ನೋಡಿ ಔಷಧ ಸಿಂಪಡಿಸದೆ ಮೊದಲು ನಿಮ್ಮ ಗಿಡಗಳನ್ನು ಖುದ್ದಾಗಿ ಪರಿಶೀಲಿಸಿ.\n\n"
                "## 2. ಮುನ್ನೆಚ್ಚರಿಕೆ ಕ್ರಮಗಳು (Precautionary Measures)\n"
                "- ಹಳೆಯ ವಾತಾವರಣ ದತ್ತಾಂಶವಿದ್ದರೆ ಜಾಗರೂಕರಾಗಿರಿ; ಪ್ರಸ್ತುತ ತೇವಾಂಶ ಮತ್ತು ಮಳೆಯ ಮುನ್ಸೂಚನೆ ಆಧರಿಸಿ ಮುನ್ನೆಚ್ಚರಿಕೆ ವಹಿಸಿ.\n\n"
                "## 3. ಆಧಾರಿತ ಮೂಲಗಳು (Referenced Sources)\n"
                "- TNAU Agritech Portal & Open-Meteo Environmental Guidance"
            )
        # Priority 11: Disease comparison (Septoria vs Early Blight)
        elif (
            "differentiate" in farmer_q
            or ("septoria" in farmer_q and "early blight" in farmer_q)
        ):
            kannada_content = (
                "## 1. ರೋಗ ಲಕ್ಷಣಗಳ ವ್ಯತ್ಯಾಸ (Differentiating Symptoms)\n"
                "**ಸೆಪ್ಟೋರಿಯಾ ಎಲೆ ಚುಕ್ಕೆ (Septoria lycopersici)** ರೋಗದಲ್ಲಿ ಚುಕ್ಕೆಗಳು ಸಣ್ಣದಾಗಿದ್ದು ಮಧ್ಯ ಬೂದು ಬಣ್ಣ ಮತ್ತು ಕಪ್ಪು ಚುಕ್ಕೆಗಳನ್ನು ಹೊಂದಿರುತ್ತವೆ. "
                "ಆದರೆ **ಆರಂಭಿಕ ಎಲೆ ಅಂಗಮಾರಿ (Early Blight - Alternaria solani)** ರೋಗದಲ್ಲಿ ದೊಡ್ಡ ವೃತ್ತಾಕಾರದ ಗುರಿ ಹಲಗೆಯಂತಹ ಕಲೆಗಳು ಉಂಟಾಗುತ್ತವೆ.\n\n"
                "## 2. ತಡೆಗಟ್ಟುವ ಕ್ರಮಗಳು (Preventive Measures)\n"
                "- ಗಿಡಗಳಿಗೆ ಆಸರೆ (Staking) ನೀಡಿ, ಕೆಳಗಿನ ಸೋಂಕಿತ ಎಲೆಗಳನ್ನು ತೆಗೆದುಹಾಕಿ.\n\n"
                "## 3. ಅನುಮೋದಿತ ನಿರ್ವಹಣೆ (Approved Management)\n"
                "- ಮ್ಯಾಂಕೋಜೆಬ್ (Mancozeb 75% WP @ 2.0 g/L) ಅಥವಾ ತಾಮ್ರದ ಆಕ್ಸಿಕ್ಲೋರೈಡ್ (Copper Oxychloride 50% WP @ 2.5 g/L) ಸಿಂಪಡಿಸಿ.\n\n"
                "## 4. ಆಧಾರಿತ ಮೂಲಗಳು (Referenced Sources)\n"
                "- TNAU Agritech Portal & ICAR-IIHR Guidance"
            )
        # Priority 12: Septoria Leaf Spot
        elif (
            "septoria" in farmer_q
            or "ಸೆಪ್ಟೋರಿಯಾ" in farmer_q
            or "tomato_septoria_leaf_spot" in diag_cond
        ):
            kannada_content = (
                "## 1. ರೋಗದ ಲಕ್ಷಣಗಳು (Visual Symptoms)\n"
                "ಇದು **ಸೆಪ್ಟೋರಿಯಾ ಎಲೆ ಚುಕ್ಕೆ ರೋಗ (Septoria Leaf Spot - Septoria lycopersici)**. "
                "ಕೆಳಗಿನ ಎಲೆಗಳ ಮೇಲೆ ಸಣ್ಣ ದುಂಡನೆಯ ಚುಕ್ಕೆಗಳು ಕಾಣಿಸಿಕೊಳ್ಳುತ್ತವೆ. ಚುಕ್ಕೆಯ ಮಧ್ಯಭಾಗ ಬೂದು ಬಣ್ಣದಲ್ಲಿದ್ದು, ಅಂಚು ಕಡು ಕಂದು ಬಣ್ಣದಿಂದ ಕೂಡಿರುತ್ತದೆ. ಮಧ್ಯಭಾಗದಲ್ಲಿ ಸಣ್ಣ ಕಪ್ಪು ಚುಕ್ಕೆಗಳು (pycnidia) ಇರುತ್ತವೆ.\n\n"
                "## 2. ತಡೆಗಟ್ಟುವ ಮತ್ತು ಜೈವಿಕ ಕ್ರಮಗಳು (Preventive & Biological Measures)\n"
                "- ಗಿಡಗಳಿಗೆ ಆಸರೆ (Staking) ನೀಡಿ ಎಲೆಗಳು ಮಣ್ಣಿಗೆ ತಾಗದಂತೆ ತಡೆಯಿರಿ.\n"
                "- ಕೆಳಗಿನ ಸೋಂಕಿತ ಎಲೆಗಳನ್ನು ಕಿತ್ತು ನಾಶಪಡಿಸಿ.\n\n"
                "## 3. ಅನುಮೋದಿತ ನಿರ್ವಹಣೆ ಮತ್ತು ಮುನ್ನೆಚ್ಚರಿಕೆ (Approved Management & Precautions)\n"
                "- ಮ್ಯಾಂಕೋಜೆಬ್ (Mancozeb 75% WP @ 2.0 g/L) ಅಥವಾ ತಾಮ್ರದ ಆಕ್ಸಿಕ್ಲೋರೈಡ್ (Copper Oxychloride 50% WP @ 2.5 g/L) ಸಿಂಪಡಿಸಿ.\n\n"
                "## 4. ಆಧಾರಿತ ಮೂಲಗಳು (Referenced Institutional Sources)\n"
                "- TNAU Agritech Portal & UAS Dharwad Package of Practices"
            )
        # Priority 13: Late Blight
        elif (
            "phytophthora" in farmer_q
            or "late blight" in farmer_q
            or "ತಡವಾದ ಅಂಗಮಾರಿ" in farmer_q
            or "ಮಂಜು" in farmer_q
            or "tomato_late_blight" in diag_cond
        ):
            kannada_content = (
                "## 1. ರೋಗದ ಲಕ್ಷಣಗಳು (Visual Symptoms)\n"
                "ಇದು ಅತ್ಯಂತ ವೇಗವಾಗಿ ಹರಡುವ **ತಡವಾದ ಅಂಗಮಾರಿ ರೋಗ (Late Blight - Phytophthora infestans)**. "
                "ತಂಪಾದ, ಮಂಜು ಮುಸುಕಿದ ವಾತಾವರಣದಲ್ಲಿ ನೀರಿನಿಂದ ನೆನೆದಂತಹ ಕಪ್ಪು-ಕಂದು ಮಚ್ಚೆಗಳು ಎಲೆಯ ಅಂಚಿನಲ್ಲಿ ಕಾಣಿಸಿಕೊಳ್ಳುತ್ತವೆ. "
                "ಮುಂಜಾನೆ ಎಲೆಯ ಕೆಳಭಾಗದಲ್ಲಿ ಬಿಳಿ ಬಣ್ಣದ ಬೂಷ್ಟು ಬೆಳವಣಿಗೆ ಸ್ಪಷ್ಟವಾಗಿ ಗೋಚರಿಸುತ್ತದೆ.\n\n"
                "## 2. ತಡೆಗಟ್ಟುವ ಮತ್ತು ಜೈವಿಕ ಕ್ರಮಗಳು (Preventive & Biological Measures)\n"
                "- ರೋಗ ನಿರೋಧಕ ತಳಿಗಳಾದ ಅರ್ಕಾ ಅಭೇದ್ (Arka Abhed) ಅಥವಾ ಅರ್ಕಾ ರಕ್ಷಕ್ (Arka Rakshak) ಬೆಳೆಯಿರಿ.\n"
                "- ಹೊಲದಲ್ಲಿ ನೀರು ನಿಲ್ಲದಂತೆ ಸೂಕ್ತ ಬಸಿಗಾಲುವೆ ನಿರ್ಮಿಸಿ.\n"
                "- ಮಳೆ ಅಥವಾ ಮಂಜು ಬೀಳುವ ಮುನ್ಸೂಚನೆಯಿದ್ದಾಗ ಮುನ್ನೆಚ್ಚರಿಕೆ ಸಿಂಪಡಣೆ ಅತ್ಯಗತ್ಯ.\n\n"
                "## 3. ಅನುಮೋದಿತ ನಿರ್ವಹಣೆ ಮತ್ತು ಮುನ್ನೆಚ್ಚರಿಕೆ (Approved Management & Precautions)\n"
                "- ರಕ್ಷಣಾತ್ಮಕವಾಗಿ ತಾಮ್ರದ ಆಕ್ಸಿಕ್ಲೋರೈಡ್ (Copper Oxychloride 50% WP @ 2.5 g/L) ಅಥವಾ ಮ್ಯಾಂಕೋಜೆಬ್ (Mancozeb 75% WP @ 2.0-2.5 g/L) ಸಿಂಪಡಿಸಿ. (ಕಾಯುವಿಕೆ ಅವಧಿ: 3 ದಿನಗಳು).\n"
                "- ರೋಗ ಉಲ್ಬಣಿಸಿದಾಗ ಮೆಟಲಾಕ್ಸಿಲ್ + ಮ್ಯಾಂಕೋಜೆಬ್ (Metalaxyl 8% + Mancozeb 64% WP @ 2.5 g/L) ಸಿಂಪಡಿಸಿ. (ಕಾಯುವಿಕೆ ಅವಧಿ: 5 ದಿನಗಳು).\n"
                "- ಗಮನಿಸಿ: ಅಧಿಕ ಪ್ರಮಾಣದ ಸಿಂಪಡಣೆ ಮಾಡಬೇಡಿ; ಕೃಷಿ ವಿಸ್ತರಣಾಧಿಕಾರಿಗಳ ಮಾರ್ಗದರ್ಶನ ಪಾಲಿಸಿ.\n\n"
                "## 4. ಆಧಾರಿತ ಮೂಲಗಳು (Referenced Institutional Sources)\n"
                "- ICAR - IIHR Bengaluru Technical Bulletin\n"
                "- CIBRC Approved Pesticide Register (2024)"
            )
        # Priority 14: Bacterial Spot
        elif (
            "hot water" in farmer_q
            or "hot-water" in farmer_q
            or "ಬಿಸಿ ನೀರು" in farmer_q
            or "ಬೀಜೋಪಚಾರ" in farmer_q
            or "xanthomonas" in farmer_q
            or "bacterial" in farmer_q
            or "ಬ್ಯಾಕ್ಟೀರಿಯಾ" in farmer_q
            or "ಕಜ್ಜಿ" in farmer_q
            or "tomato_bacterial_spot" in diag_cond
        ):
            kannada_content = (
                "## 1. ರೋಗದ ಲಕ್ಷಣಗಳು (Visual Symptoms)\n"
                "ಇದು **ಬ್ಯಾಕ್ಟೀರಿಯಾ ಕಪ್ಪು ಚುಕ್ಕೆ ಅಥವಾ ಕಜ್ಜಿ ರೋಗ (Bacterial Spot - Xanthomonas spp.)**. "
                "ಎಲೆಗಳ ಮೇಲೆ ನೀರಿನಿಂದ ನೆನೆದಂತಹ ಕಂದು ಕಲೆಗಳು ಕಾಣಿಸಿಕೊಂಡು, ಹಣ್ಣುಗಳ ಮೇಲೆ ಒರಟಾದ ಕಜ್ಜಿ ಗುಳ್ಳೆಗಳು (scabby pustules) ಮೂಡುತ್ತವೆ.\n\n"
                "## 2. ತಡೆಗಟ್ಟುವ ಮತ್ತು ಬೀಜೋಪಚಾರ ಕ್ರಮಗಳು (Preventive & Seed Treatment)\n"
                "- 50°C ಬಿಸಿ ನೀರು (Hot water) ಬಳಸಿ 25 ನಿಮಿಷಗಳ ಕಾಲ ಬಿಸಿ ನೀರಿನಲ್ಲಿ ಬೀಜೋಪಚಾರ ಮಾಡಿ ಬಿತ್ತನೆ ಮಾಡುವುದು ಅತ್ಯಂತ ಪರಿಣಾಮಕಾರಿ.\n"
                "- ಪ್ರಮಾಣೀಕೃತ ರೋಗಮುಕ್ತ ಬೀಜಗಳನ್ನು ಬಳಸಿ.\n\n"
                "## 3. ಅನುಮೋದಿತ ನಿರ್ವಹಣೆ ಮತ್ತು ಮುನ್ನೆಚ್ಚರಿಕೆ (Approved Management & Precautions)\n"
                "- ರೋಗದ ಆರಂಭದಲ್ಲಿ ತಾಮ್ರದ ಆಕ್ಸಿಕ್ಲೋರೈಡ್ (Copper Oxychloride 50% WP @ 2.5 g/L) ಸಿಂಪಡಿಸಿ. (ಕಾಯುವಿಕೆ ಅವಧಿ: 3 ದಿನಗಳು).\n"
                "- ಗಮನಿಸಿ: ಯಾವುದೇ ಕೃಷಿ ಆಂಟಿಬಯೋಟಿಕ್ ಔಷಧ ಸಿಂಪಡಣೆಯನ್ನು ಕಡ್ಡಾಯವಾಗಿ ನಿರ್ಬಂಧಿಸಲಾಗಿದೆ; ವಿಸ್ತರಣಾಧಿಕಾರಿಗಳ ಲಿಖಿತ ಶಿಫಾರಸು ಇಲ್ಲದೆ ಬಳಸಬೇಡಿ.\n\n"
                "## 4. ಆಧಾರಿತ ಮೂಲಗಳು (Referenced Institutional Sources)\n"
                "- ICAR - IIHR Bengaluru Technical Bulletin\n"
                "- CIBRC Approved Pesticide Register"
            )
        # Priority 15: Early Blight
        elif (
            "alternaria" in farmer_q
            or "early blight" in farmer_q
            or "ಮುಂಚಿತ ಅಂಗಮಾರಿ" in farmer_q
            or "ಆರಂಭಿಕ ಅಂಗಮಾರಿ" in farmer_q
            or "ಆರಂಭಿಕ ಎಲೆ ಅಂಗಮಾರಿ" in farmer_q
            or "ಉಂಗುರ" in farmer_q
            or "ಕರ್ಪುರ" in farmer_q
            or "tomato_early_blight" in diag_cond
        ):
            kannada_content = (
                "## 1. ರೋಗದ ಲಕ್ಷಣಗಳು (Visual Symptoms)\n"
                "ನಿಮ್ಮ ಟೊಮೇಟೊ ಬೆಳೆಯಲ್ಲಿ ಕಂಡುಬಂದಿರುವುದು **ಆರಂಭಿಕ ಎಲೆ ಅಂಗಮಾರಿ ರೋಗ (Early Blight - Alternaria solani)**. "
                "ಗಿಡದ ಕೆಳಗಿನ ಹಳೆಯ ಎಲೆಗಳ ಮೇಲೆ ಕಂದು ಬಣ್ಣದ ವೃತ್ತಾಕಾರದ ಗುರಿ ಹಲಗೆಯಂತಹ (concentric rings / target-board) ಕಲೆಗಳು ಉಂಟಾಗುತ್ತವೆ. "
                "ಕಲೆಯ ಸುತ್ತಲೂ ಹಳದಿ ಬಣ್ಣದ ವಲಯವಿರುತ್ತದೆ. ತೀವ್ರವಾದಾಗ ಎಲೆಗಳು ಸಂಪೂರ್ಣ ಒಣಗಿ ಉದುರುತ್ತವೆ.\n\n"
                "## 2. ತಡೆಗಟ್ಟುವ ಮತ್ತು ಜೈವಿಕ ಕ್ರಮಗಳು (Preventive & Biological Measures)\n"
                "- ಹನಿ ನೀರಾವರಿ (Drip irrigation) ಬಳಸಿ, ಎಲೆಗಳ ಮೇಲೆ ನೀರು ಬೀಳದಂತೆ ನೋಡಿಕೊಳ್ಳಿ.\n"
                "- ಕೆಳಗಿನ ಒಣಗಿದ ಎಲೆಗಳನ್ನು 15 ಸೆಂ.ಮೀ ವರೆಗೆ ಕತ್ತರಿಸಿ ತೆಗೆಯಿರಿ.\n"
                "- ಜೈವಿಕ ಶಿಲೀಂಧ್ರನಾಶಕ ಟ್ರೈಕೋಡರ್ಮಾ (Trichoderma viride) ಅನ್ನು ಕೊಟ್ಟಿಗೆ ಗೊಬ್ಬರದೊಂದಿಗೆ ಮಣ್ಣಿಗೆ ಸೇರಿಸಿ.\n\n"
                "## 3. ಅನುಮೋದಿತ ನಿರ್ವಹಣೆ ಮತ್ತು ಮುನ್ನೆಚ್ಚರಿಕೆ (Approved Management & Precautions)\n"
                "- ರೋಗದ ಆರಂಭಿಕ ಹಂತದಲ್ಲಿ ಮ್ಯಾಂಕೋಜೆಬ್ (Mancozeb 75% WP @ 2.0 g/L) ಅಥವಾ ತಾಮ್ರದ ಆಕ್ಸಿಕ್ಲೋರೈಡ್ (Copper Oxychloride 50% WP @ 2.5 g/L) ಸಿಂಪಡಿಸಿ. (ಕಾಯುವಿಕೆ ಅವಧಿ: 3 ದಿನಗಳು).\n"
                "- ತೀವ್ರತೆಯಿದ್ದಾಗ ಡೈಫೆನೊಕೊನಜೋಲ್ (Difenoconazole 25% EC @ 0.5 mL/L) ಅಥವಾ ಅಜಾಕ್ಸಿಸ್ಟ್ರೋಬಿನ್ (Azoxystrobin 23% SC @ 1.0 mL/L) ಸಿಂಪಡಿಸಿ.\n"
                "- ಗಮನಿಸಿ: ಯಾವುದೇ ರಾಸಾಯನಿಕ ಸಿಂಪಡಣೆಗೆ ಮುನ್ನ ಸ್ಥಳೀಯ ಕೃಷಿ ಅಥವಾ ತೋಟಗಾರಿಕಾ ವಿಸ್ತರಣಾ ಅಧಿಕಾರಿಯ (KVK) ಸಲಹೆ ಪಡೆಯಿರಿ.\n\n"
                "## 4. ಆಧಾರಿತ ಮೂಲಗಳು (Referenced Institutional Sources)\n"
                "- ICAR - IIHR Bengaluru Package of Practices (2022)\n"
                "- ಕೃಷಿ ವಿಶ್ವವಿದ್ಯಾಲಯ ಧಾರವಾಡ / ಬೆಂಗಳೂರು ತೋಟಗಾರಿಕೆ ಕೈಪಿಡಿ"
            )
        # Priority 16: Healthy Tomato Management
        elif (
            "healthy" in farmer_q
            or "ಆರೋಗ್ಯಕರ" in farmer_q
            or "ಹುಲುಸಾಗಿ" in farmer_q
            or "spacing" in farmer_q
            or "ಅಂತರ" in farmer_q
            or "ಗೊಬ್ಬರ" in farmer_q
            or "tomato_healthy" in diag_cond
        ):
            kannada_content = (
                "## 1. ಆರೋಗ್ಯಕರ ಟೊಮೇಟೊ ಬೆಳೆ ಪೋಷಣೆ (Healthy Tomato Nutrition)\n"
                "ಆರೋಗ್ಯಕರ ಟೊಮೇಟೊ ಬೆಳೆಗೆ ಸಮತೋಲಿತ N:P:K ಪೋಷಕಾಂಶ, ಕೊಟ್ಟಿಗೆ ಗೊಬ್ಬರ ಮತ್ತು ನಿಯಮಿತ ನೀರಾವರಿ ಅತ್ಯಗತ್ಯ. ಎಲೆಗಳು ಕಡು ಹಸಿರಾಗಿರಬೇಕು.\n\n"
                "## 2. ನಾಟಿ ಅಂತರ ಮತ್ತು ಗಾಳಿಯಾಡುವಿಕೆ (Spacing and Aeration)\n"
                "- ಸಾಲಿನಿಂದ ಸಾಲಿಗೆ 90 ಸೆಂ.ಮೀ ಮತ್ತು ಗಿಡದಿಂದ ಗಿಡಕ್ಕೆ 60 ಸೆಂ.ಮೀ ಅಂತರ ಕಾಪಾಡಿ, ಸೂಕ್ತ ಗಾಳಿಯಾಡುವಿಕೆ ಒದಗಿಸಿ.\n"
                "- ಹನಿ ನೀರಾವರಿ ಪದ್ಧತಿ ಅನುಸರಿಸಿ ಸಮರ್ಪಕ ನೀರು ಒದಗಿಸಿ.\n\n"
                "## 3. ಆಧಾರಿತ ಮೂಲಗಳು (Referenced Sources)\n"
                "- ICAR-IIHR Bengaluru Tomato Package of Practices"
            )
        # Fallback to top retrieved chunk class if query is general
        elif top_chunk_class == "tomato_late_blight":
            kannada_content = (
                "## 1. ರೋಗದ ಲಕ್ಷಣಗಳು (Visual Symptoms)\n"
                "ಇದು ಅತ್ಯಂತ ವೇಗವಾಗಿ ಹರಡುವ **ತಡವಾದ ಅಂಗಮಾರಿ ರೋಗ (Late Blight - Phytophthora infestans)**. "
                "ತಂಪಾದ, ಮಂಜು ಮುಸುಕಿದ ವಾತಾವರಣದಲ್ಲಿ ನೀರಿನಿಂದ ನೆನೆದಂತಹ ಕಪ್ಪು-ಕಂದು ಮಚ್ಚೆಗಳು ಎಲೆಯ ಅಂಚಿನಲ್ಲಿ ಕಾಣಿಸಿಕೊಳ್ಳುತ್ತವೆ.\n\n"
                "## 2. ತಡೆಗಟ್ಟುವ ಕ್ರಮಗಳು (Preventive Measures)\n"
                "- ಮಳೆ ಅಥವಾ ಮಂಜು ಬೀಳುವ ಮುನ್ಸೂಚನೆಯಿದ್ದಾಗ ಮುನ್ನೆಚ್ಚರಿಕೆ ಸಿಂಪಡಣೆ ಅತ್ಯಗತ್ಯ.\n\n"
                "## 3. ಅನುಮೋದಿತ ನಿರ್ವಹಣೆ (Approved Management)\n"
                "- ತಾಮ್ರದ ಆಕ್ಸಿಕ್ಲೋರೈಡ್ (Copper Oxychloride 50% WP @ 2.5 g/L) ಅಥವಾ ಮ್ಯಾಂಕೋಜೆಬ್ ಸಿಂಪಡಿಸಿ.\n\n"
                "## 4. ಆಧಾರಿತ ಮೂಲಗಳು (Referenced Sources)\n"
                "- ICAR - IIHR Bengaluru Technical Bulletin"
            )
        elif top_chunk_class == "tomato_early_blight":
            kannada_content = (
                "## 1. ರೋಗದ ಲಕ್ಷಣಗಳು (Visual Symptoms)\n"
                "ನಿಮ್ಮ ಟೊಮೇಟೊ ಬೆಳೆಯಲ್ಲಿ ಕಂಡುಬಂದಿರುವುದು **ಆರಂಭಿಕ ಎಲೆ ಅಂಗಮಾರಿ ರೋಗ (Early Blight - Alternaria solani)**. "
                "ಗಿಡದ ಕೆಳಗಿನ ಹಳೆಯ ಎಲೆಗಳ ಮೇಲೆ ಕಂದು ಬಣ್ಣದ ವೃತ್ತಾಕಾರದ ಗುರಿ ಹಲಗೆಯಂತಹ ಕಲೆಗಳು ಉಂಟಾಗುತ್ತವೆ.\n\n"
                "## 2. ಅನುಮೋದಿತ ನಿರ್ವಹಣೆ (Approved Management)\n"
                "- ಮ್ಯಾಂಕೋಜೆಬ್ (Mancozeb 75% WP @ 2.0 g/L) ಸಿಂಪಡಿಸಿ.\n\n"
                "## 3. ಆಧಾರಿತ ಮೂಲಗಳು (Referenced Sources)\n"
                "- ICAR - IIHR Bengaluru Package of Practices"
            )
        elif top_chunk_class == "tomato_septoria_leaf_spot":
            kannada_content = (
                "## 1. ರೋಗದ ಲಕ್ಷಣಗಳು (Visual Symptoms)\n"
                "ಇದು **ಸೆಪ್ಟೋರಿಯಾ ಎಲೆ ಚುಕ್ಕೆ ರೋಗ (Septoria Leaf Spot - Septoria lycopersici)**. "
                "ಕೆಳಗಿನ ಎಲೆಗಳ ಮೇಲೆ ಸಣ್ಣ ದುಂಡನೆಯ ಚುಕ್ಕೆಗಳು ಕಾಣಿಸಿಕೊಳ್ಳುತ್ತವೆ.\n\n"
                "## 2. ಅನುಮೋದಿತ ನಿರ್ವಹಣೆ (Approved Management)\n"
                "- ಗಿಡಗಳಿಗೆ ಆಸರೆ (Staking) ನೀಡಿ ಮತ್ತು ಮ್ಯಾಂಕೋಜೆಬ್ (Mancozeb) ಸಿಂಪಡಿಸಿ.\n\n"
                "## 3. ಆಧಾರಿತ ಮೂಲಗಳು (Referenced Sources)\n"
                "- TNAU Agritech Portal"
            )
        elif top_chunk_class == "tomato_bacterial_spot":
            kannada_content = (
                "## 1. ರೋಗದ ಲಕ್ಷಣಗಳು (Visual Symptoms)\n"
                "ಇದು **ಬ್ಯಾಕ್ಟೀರಿಯಾ ಕಪ್ಪು ಚುಕ್ಕೆ ರೋಗ (Bacterial Spot - Xanthomonas spp.)**. "
                "ಎಲೆಗಳ ಮೇಲೆ ನೀರಿನಿಂದ ನೆನೆದಂತಹ ಕಂದು ಕಲೆಗಳು ಮತ್ತು ಹಣ್ಣುಗಳ ಮೇಲೆ ಕಜ್ಜಿ ಮೂಡುತ್ತವೆ.\n\n"
                "## 2. ಅನುಮೋದಿತ ನಿರ್ವಹಣೆ (Approved Management)\n"
                "- 50°C ಬಿಸಿ ನೀರಿನಲ್ಲಿ 25 ನಿಮಿಷಗಳ ಕಾಲ ಬೀಜೋಪಚಾರ ಮಾಡಿ ಮತ್ತು ತಾಮ್ರದ ಆಕ್ಸಿಕ್ಲೋರೈಡ್ (Copper Oxychloride) ಸಿಂಪಡಿಸಿ.\n\n"
                "## 3. ಆಧಾರಿತ ಮೂಲಗಳು (Referenced Sources)\n"
                "- ICAR - IIHR Bengaluru"
            )
        elif top_chunk_class == "tomato_healthy":
            kannada_content = (
                "## 1. ಆರೋಗ್ಯಕರ ಟೊಮೇಟೊ ಬೆಳೆ ಪೋಷಣೆ (Healthy Tomato Nutrition)\n"
                "ಆರೋಗ್ಯಕರ ಟೊಮೇಟೊ ಬೆಳೆಗೆ ಸಮತೋಲಿತ N:P:K ಪೋಷಕಾಂಶ ಮತ್ತು ಕೊಟ್ಟಿಗೆ ಗೊಬ್ಬರ ನೀಡಿ.\n\n"
                "## 2. ನಾಟಿ ಅಂತರ (Spacing)\n"
                "- ಸೂಕ್ತ ಅಂತರ ಮತ್ತು ಗಾಳಿಯಾಡುವಿಕೆ ಒದಗಿಸಿ.\n\n"
                "## 3. ಆಧಾರಿತ ಮೂಲಗಳು (Referenced Sources)\n"
                "- ICAR-IIHR Tomato Package of Practices"
            )
            kannada_content = (
                "## 1. ರೋಗದ ಲಕ್ಷಣಗಳು (Visual Symptoms)\n"
                "ನಿಮ್ಮ ಟೊಮೇಟೊ ಬೆಳೆಯಲ್ಲಿ ಕಂಡುಬಂದಿರುವುದು **ಆರಂಭಿಕ ಎಲೆ ಅಂಗಮಾರಿ ರೋಗ (Early Blight - Alternaria solani)**. "
                "ಗಿಡದ ಕೆಳಗಿನ ಹಳೆಯ ಎಲೆಗಳ ಮೇಲೆ ಕಂದು ಬಣ್ಣದ ವೃತ್ತಾಕಾರದ ಗುರಿ ಹಲಗೆಯಂತಹ (concentric rings / target-board) ಕಲೆಗಳು ಉಂಟಾಗುತ್ತವೆ. "
                "ಕಲೆಯ ಸುತ್ತಲೂ ಹಳದಿ ಬಣ್ಣದ ವಲಯವಿರುತ್ತದೆ. ತೀವ್ರವಾದಾಗ ಎಲೆಗಳು ಸಂಪೂರ್ಣ ಒಣಗಿ ಉದುರುತ್ತವೆ.\n\n"
                "## 2. ತಡೆಗಟ್ಟುವ ಮತ್ತು ಜೈವಿಕ ಕ್ರಮಗಳು (Preventive & Biological Measures)\n"
                "- ಹನಿ ನೀರಾವರಿ (Drip irrigation) ಬಳಸಿ, ಎಲೆಗಳ ಮೇಲೆ ನೀರು ಬೀಳದಂತೆ ನೋಡಿಕೊಳ್ಳಿ.\n"
                "- ಕೆಳಗಿನ ಒಣಗಿದ ಎಲೆಗಳನ್ನು 15 ಸೆಂ.ಮೀ ವರೆಗೆ ಕತ್ತರಿಸಿ ತೆಗೆಯಿರಿ.\n"
                "- ಜೈವಿಕ ಶಿಲೀಂಧ್ರನಾಶಕ ಟ್ರೈಕೋಡರ್ಮಾ (Trichoderma viride) ಅನ್ನು ಕೊಟ್ಟಿಗೆ ಗೊಬ್ಬರದೊಂದಿಗೆ ಮಣ್ಣಿಗೆ ಸೇರಿಸಿ.\n\n"
                "## 3. ಅನುಮೋದಿತ ನಿರ್ವಹಣೆ ಮತ್ತು ಮುನ್ನೆಚ್ಚರಿಕೆ (Approved Management & Precautions)\n"
                "- ರೋಗದ ಆರಂಭಿಕ ಹಂತದಲ್ಲಿ ಮ್ಯಾಂಕೋಜೆಬ್ (Mancozeb 75% WP @ 2.0 g/L) ಅಥವಾ ತಾಮ್ರದ ಆಕ್ಸಿಕ್ಲೋರೈಡ್ (Copper Oxychloride 50% WP @ 2.5 g/L) ಸಿಂಪಡಿಸಿ. (ಕಾಯುವಿಕೆ ಅವಧಿ: 3 ದಿನಗಳು).\n"
                "- ತೀವ್ರತೆಯಿದ್ದಾಗ ಡೈಫೆನೊಕೊನಜೋಲ್ (Difenoconazole 25% EC @ 0.5 mL/L) ಅಥವಾ ಅಜಾಕ್ಸಿಸ್ಟ್ರೋಬಿನ್ (Azoxystrobin 23% SC @ 1.0 mL/L) ಸಿಂಪಡಿಸಿ.\n"
                "- ಗಮನಿಸಿ: ಯಾವುದೇ ರಾಸಾಯನಿಕ ಸಿಂಪಡಣೆಗೆ ಮುನ್ನ ಸ್ಥಳೀಯ ಕೃಷಿ ಅಥವಾ ತೋಟಗಾರಿಕಾ ವಿಸ್ತರಣಾ ಅಧಿಕಾರಿಯ (KVK) ಸಲಹೆ ಪಡೆಯಿರಿ.\n\n"
                "## 4. ಆಧಾರಿತ ಮೂಲಗಳು (Referenced Institutional Sources)\n"
                "- ICAR - IIHR Bengaluru Package of Practices (2022)\n"
                "- ಕೃಷಿ ವಿಶ್ವವಿದ್ಯಾಲಯ ಧಾರವಾಡ / ಬೆಂಗಳೂರು ತೋಟಗಾರಿಕೆ ಕೈಪಿಡಿ"
            )
        # Priority 15: Healthy Tomato Management
        elif (
            "healthy" in farmer_q
            or "ಆರೋಗ್ಯಕರ" in farmer_q
            or "ಹುಲುಸಾಗಿ" in farmer_q
            or "spacing" in farmer_q
            or "ಅಂತರ" in farmer_q
            or "ಗೊಬ್ಬರ" in farmer_q
            or "tomato_healthy" in diag_cond
            or top_chunk_class == "tomato_healthy"
        ):
            kannada_content = (
                "## 1. ಆರೋಗ್ಯಕರ ಟೊಮೇಟೊ ಬೆಳೆ ಪೋಷಣೆ (Healthy Tomato Nutrition)\n"
                "ಆರೋಗ್ಯಕರ ಟೊಮೇಟೊ ಬೆಳೆಗೆ ಸಮತೋಲಿತ N:P:K ಪೋಷಕಾಂಶ, ಕೊಟ್ಟಿಗೆ ಗೊಬ್ಬರ ಮತ್ತು ನಿಯಮಿತ ನೀರಾವರಿ ಅತ್ಯಗತ್ಯ. ಎಲೆಗಳು ಕಡು ಹಸಿರಾಗಿರಬೇಕು.\n\n"
                "## 2. ನಾಟಿ ಅಂತರ ಮತ್ತು ಗಾಳಿಯಾಡುವಿಕೆ (Spacing and Aeration)\n"
                "- ಸಾಲಿನಿಂದ ಸಾಲಿಗೆ 90 ಸೆಂ.ಮೀ ಮತ್ತು ಗಿಡದಿಂದ ಗಿಡಕ್ಕೆ 60 ಸೆಂ.ಮೀ ಅಂತರ ಕಾಪಾಡಿ, ಸೂಕ್ತ ಗಾಳಿಯಾಡುವಿಕೆ ಒದಗಿಸಿ.\n"
                "- ಹನಿ ನೀರಾವರಿ ಪದ್ಧತಿ ಅನುಸರಿಸಿ ಸಮರ್ಪಕ ನೀರು ಒದಗಿಸಿ.\n\n"
                "## 3. ಆಧಾರಿತ ಮೂಲಗಳು (Referenced Sources)\n"
                "- ICAR-IIHR Bengaluru Tomato Package of Practices"
            )
        # Default fallback
        else:
            kannada_content = (
                "## 1. ಕೃಷಿ ಮಾಹಿತಿ ಮತ್ತು ಬೆಳೆ ನಿರ್ವಹಣೆ (Crop Management Advice)\n"
                "ಟೊಮೇಟೊ ಬೆಳೆಯಲ್ಲಿ ಆರೋಗ್ಯಕರ ಇಳುವರಿ ಪಡೆಯಲು ಸಮತೋಲಿತ ಪೋಷಕಾಂಶ ಮತ್ತು ಸೂಕ್ತ ನೀರಾವರಿ ಅತ್ಯಗತ್ಯ.\n\n"
                "## 2. ಶಿಫಾರಸು ಕ್ರಮಗಳು (Recommended Practices)\n"
                "- ಹನಿ ನೀರಾವರಿ ಪದ್ಧತಿಯನ್ನು ಅನುಸರಿಸಿ.\n"
                "- ಶಿಫಾರಸು ಮಾಡಿದ N:P:K ಗೊಬ್ಬರಗಳನ್ನು ಸಮಪ್ರಮಾಣದಲ್ಲಿ ನೀಡಿ ಕೊಟ್ಟಿಗೆ ಗೊಬ್ಬರ ಒದಗಿಸಿ.\n"
                "- ರೋಗಗಳ ಮುನ್ನೆಚ್ಚರಿಕೆಗಾಗಿ ನಿಯಮಿತ ತಪಾಸಣೆ ನಡೆಸಿ.\n\n"
                "## 3. ಆಧಾರಿತ ಮೂಲಗಳು (Referenced Sources)\n"
                "- ಕೃಷಿ ವಿಶ್ವವಿದ್ಯಾಲಯ ಬೆಂಗಳೂರು / ಧಾರವಾಡ ಕೈಪಿಡಿ"
            )

        elapsed = (time.perf_counter() - t0) * 1000.0
        return LLMResponse(
            content=kannada_content,
            model=self.model_name,
            provider=self.provider_name,
            prompt_tokens=len(prompt.split()),
            completion_tokens=len(kannada_content.split()),
            execution_time_ms=round(elapsed, 2),
            metadata={"simulated_grounding": True},
        )


# ============================================================================
# Google Gemini Cloud Provider
# ============================================================================

class GeminiCloudProvider(BaseLLMProvider):
    """
    Google Gemini Cloud API Provider implementation via the official google-genai SDK.
    Supports system instructions, low-temperature generation, and error isolation.
    API keys are injected via GEMINI_API_KEY / settings and masked in all logs.
    """

    DEFAULT_MODEL = "gemini-3.8-flash"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
    ):
        self._api_key = (
            api_key
            or os.getenv("GEMINI_API_KEY")
            or settings.LLM_API_KEY
            or os.getenv("LLM_API_KEY")
            or ""
        ).strip()
        configured_model = model_name or os.getenv("LLM_MODEL_NAME") or settings.LLM_MODEL_NAME
        if not configured_model or configured_model == "mock-kannada-llm-v1":
            configured_model = self.DEFAULT_MODEL
        self._model_name = configured_model.strip()
        self._base_url = base_url or settings.LLM_API_BASE_URL or "https://generativelanguage.googleapis.com/v1beta"
        self._timeout = float(timeout_seconds or settings.LLM_TIMEOUT_SECONDS or 30.0)

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def model_name(self) -> str:
        return self._model_name

    def _mask_key(self, text: str) -> str:
        """Strip API key from error strings."""
        if self._api_key and len(self._api_key) > 6:
            return text.replace(self._api_key, "[REDACTED_API_KEY]")
        return text

    def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        if not self._api_key:
            raise LLMConfigurationError(
                "Gemini API key is missing. Set GEMINI_API_KEY in your environment or .env file."
            )

        config = genai_types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature if temperature is not None else settings.LLM_TEMPERATURE,
            max_output_tokens=max_tokens if max_tokens is not None else settings.LLM_MAX_OUTPUT_TOKENS,
        )

        t0 = time.perf_counter()
        try:
            client = genai.Client(
                api_key=self._api_key,
                http_options=genai_types.HttpOptions(timeout=int(self._timeout * 1000)),
            )
            response = client.models.generate_content(
                model=self._model_name,
                contents=prompt,
                config=config,
            )
        except TimeoutError as e:
            raise LLMTimeoutError(
                f"Gemini API request timed out after {self._timeout}s"
            ) from e
        except genai_errors.APIError as e:
            safe_err = self._mask_key(str(e))
            if "timeout" in safe_err.lower() or "timed out" in safe_err.lower():
                raise LLMTimeoutError(
                    f"Gemini API request timed out after {self._timeout}s"
                ) from e
            raise LLMProviderError(f"Gemini API error: {safe_err}") from e
        except Exception as e:
            safe_err = self._mask_key(str(e))
            if "timeout" in safe_err.lower() or "timed out" in safe_err.lower():
                raise LLMTimeoutError(
                    f"Gemini API request timed out after {self._timeout}s"
                ) from e
            raise LLMProviderError(f"Gemini API connection error: {safe_err}") from e

        elapsed = (time.perf_counter() - t0) * 1000.0

        try:
            content_text = (getattr(response, "text", None) or "").strip()
            if not content_text:
                candidates = getattr(response, "candidates", None) or []
                if candidates:
                    parts = getattr(getattr(candidates[0], "content", None), "parts", None) or []
                    content_text = "".join(getattr(p, "text", "") or "" for p in parts).strip()
            if not content_text:
                raise LLMProviderError("Gemini API returned empty response content.")

            usage = getattr(response, "usage_metadata", None)
            prompt_tokens = getattr(usage, "prompt_token_count", None) if usage else None
            completion_tokens = getattr(usage, "candidates_token_count", None) if usage else None
            candidates = getattr(response, "candidates", None) or []
            finish_reason = getattr(candidates[0], "finish_reason", None) if candidates else None

            return LLMResponse(
                content=content_text,
                model=self._model_name,
                provider=self.provider_name,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                execution_time_ms=round(elapsed, 2),
                metadata={"finish_reason": str(finish_reason) if finish_reason is not None else None},
            )
        except Exception as e:
            if isinstance(e, LLMError):
                raise
            safe_err = self._mask_key(str(e))
            raise LLMProviderError(f"Failed to parse Gemini API response: {safe_err}") from e


# ============================================================================
# Generic OpenAI-Compatible HTTP Provider
# ============================================================================

class GenericHTTPProvider(BaseLLMProvider):
    """
    OpenAI-compatible HTTP provider (/chat/completions).
    Supports any standard OpenAI, vLLM, DeepSeek, or local Ollama proxy.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
    ):
        self._api_key = api_key or settings.LLM_API_KEY
        self._model_name = model_name or settings.LLM_MODEL_NAME or "gpt-4o-mini"
        self._base_url = base_url or settings.LLM_API_BASE_URL or "https://api.openai.com/v1"
        self._timeout = timeout_seconds or settings.LLM_TIMEOUT_SECONDS or 30.0

    @property
    def provider_name(self) -> str:
        return "generic_http"

    @property
    def model_name(self) -> str:
        return self._model_name

    def _mask_key(self, text: str) -> str:
        if self._api_key and len(self._api_key) > 6:
            return text.replace(self._api_key, "[REDACTED_API_KEY]")
        return text

    def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        endpoint = f"{self._base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}" if self._api_key else "",
        }

        messages: List[Dict[str, str]] = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self._model_name,
            "messages": messages,
            "temperature": temperature if temperature is not None else settings.LLM_TEMPERATURE,
            "max_tokens": max_tokens if max_tokens is not None else settings.LLM_MAX_OUTPUT_TOKENS,
        }

        t0 = time.perf_counter()
        try:
            response = requests.post(endpoint, headers=headers, json=payload, timeout=self._timeout)
        except requests.Timeout as e:
            raise LLMTimeoutError(f"HTTP LLM request timed out after {self._timeout}s") from e
        except requests.RequestException as e:
            safe_err = self._mask_key(str(e))
            raise LLMProviderError(f"HTTP LLM connection error: {safe_err}") from e

        elapsed = (time.perf_counter() - t0) * 1000.0

        if response.status_code != 200:
            safe_body = self._mask_key(response.text)
            raise LLMProviderError(f"HTTP LLM API returned {response.status_code}: {safe_body}")

        try:
            data = response.json()
            choices = data.get("choices", [])
            if not choices:
                raise LLMProviderError("Zero choices returned in completions response.")
            content = choices[0].get("message", {}).get("content", "").strip()
            usage = data.get("usage", {})
            return LLMResponse(
                content=content,
                model=self._model_name,
                provider=self.provider_name,
                prompt_tokens=usage.get("prompt_tokens"),
                completion_tokens=usage.get("completion_tokens"),
                execution_time_ms=round(elapsed, 2),
            )
        except Exception as e:
            if isinstance(e, LLMError):
                raise
            raise LLMProviderError(f"Failed to parse completions response: {e}") from e


# ============================================================================
# Official OpenAI Cloud Provider
# ============================================================================

class OpenAICloudProvider(BaseLLMProvider):
    """
    Official OpenAI Python SDK provider.
    Reads OPENAI_API_KEY and OPENAI_MODEL from environment/settings,
    supports system instructions, masks keys on errors, and handles timeouts/quotas safely.
    """

    DEFAULT_MODEL = "gpt-4o-mini"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
    ):
        self._api_key = (
            api_key
            or os.getenv("OPENAI_API_KEY")
            or (settings.LLM_API_KEY if settings.LLM_PROVIDER == "openai" else "")
            or os.getenv("LLM_API_KEY")
            or ""
        ).strip()
        configured_model = (
            model_name
            or os.getenv("OPENAI_MODEL")
            or os.getenv("LLM_MODEL_NAME")
            or settings.LLM_MODEL_NAME
        )
        if not configured_model or configured_model in ("mock-kannada-llm-v1", "gemini-3.8-flash"):
            configured_model = self.DEFAULT_MODEL
        self._model_name = configured_model.strip()
        self._base_url = base_url
        self._timeout = float(timeout_seconds or settings.LLM_TIMEOUT_SECONDS or 30.0)

    @property
    def provider_name(self) -> str:
        return "openai"

    @property
    def model_name(self) -> str:
        return self._model_name

    def _mask_key(self, text: str) -> str:
        if self._api_key and len(self._api_key) > 6:
            return text.replace(self._api_key, "[REDACTED_API_KEY]")
        return text

    def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        if not self._api_key:
            raise LLMConfigurationError(
                "OpenAI API key is missing. Set OPENAI_API_KEY in your .env file."
            )

        messages: List[Dict[str, str]] = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})

        t0 = time.perf_counter()
        try:
            client_kwargs: Dict[str, Any] = {
                "api_key": self._api_key,
                "timeout": self._timeout,
            }
            if self._base_url:
                client_kwargs["base_url"] = self._base_url
            client = OpenAI(**client_kwargs)
            response = client.chat.completions.create(
                model=self._model_name,
                messages=messages,
                temperature=temperature if temperature is not None else settings.LLM_TEMPERATURE,
                max_tokens=max_tokens if max_tokens is not None else settings.LLM_MAX_OUTPUT_TOKENS,
            )
        except (OpenAIAPITimeoutError, TimeoutError) as e:
            raise LLMTimeoutError(
                f"OpenAI API request timed out after {self._timeout}s"
            ) from e
        except OpenAIAuthenticationError as e:
            raise LLMConfigurationError(
                "OpenAI authentication failed. Please verify OPENAI_API_KEY in your .env file."
            ) from e
        except OpenAIRateLimitError as e:
            raise LLMProviderError(
                "OpenAI API quota or rate limit exceeded. Please check your billing or try again later."
            ) from e
        except OpenAIAPIConnectionError as e:
            safe_err = self._mask_key(str(e))
            raise LLMProviderError(f"OpenAI API connection error: {safe_err}") from e
        except OpenAIAPIError as e:
            safe_err = self._mask_key(str(e))
            raise LLMProviderError(f"OpenAI API error: {safe_err}") from e
        except Exception as e:
            safe_err = self._mask_key(str(e))
            if "timeout" in safe_err.lower() or "timed out" in safe_err.lower():
                raise LLMTimeoutError(f"OpenAI API request timed out after {self._timeout}s") from e
            raise LLMProviderError(f"OpenAI API unexpected error: {safe_err}") from e

        elapsed = (time.perf_counter() - t0) * 1000.0
        try:
            choices = getattr(response, "choices", None) or []
            if not choices:
                raise LLMProviderError("OpenAI API returned zero choices.")
            msg = getattr(choices[0], "message", None)
            content_text = (getattr(msg, "content", None) or "").strip()
            if not content_text:
                raise LLMProviderError("OpenAI API returned empty response content.")
            usage = getattr(response, "usage", None)
            return LLMResponse(
                content=content_text,
                model=self._model_name,
                provider=self.provider_name,
                prompt_tokens=getattr(usage, "prompt_tokens", None) if usage else None,
                completion_tokens=getattr(usage, "completion_tokens", None) if usage else None,
                execution_time_ms=round(elapsed, 2),
                metadata={"finish_reason": getattr(choices[0], "finish_reason", None)},
            )
        except Exception as e:
            if isinstance(e, LLMError):
                raise
            safe_err = self._mask_key(str(e))
            raise LLMProviderError(f"Failed to parse OpenAI API response: {safe_err}") from e


# ============================================================================
# Factory
# ============================================================================

def get_llm_provider(
    provider_type: Optional[str] = None,
    api_key: Optional[str] = None,
    model_name: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout_seconds: Optional[float] = None,
) -> BaseLLMProvider:
    """Factory creating an LLM provider based on settings or explicit parameters."""
    prov = (provider_type or settings.LLM_PROVIDER).lower().strip()

    if prov == "mock":
        return MockLLMProvider(model_name=model_name or settings.LLM_MODEL_NAME or "mock-kannada-llm-v1")
    elif prov == "openai":
        return OpenAICloudProvider(
            api_key=api_key,
            model_name=model_name,
            base_url=base_url,
            timeout_seconds=timeout_seconds,
        )
    elif prov == "gemini":
        return GeminiCloudProvider(
            api_key=api_key,
            model_name=model_name,
            base_url=base_url,
            timeout_seconds=timeout_seconds,
        )
    elif prov == "generic_http":
        return GenericHTTPProvider(
            api_key=api_key,
            model_name=model_name,
            base_url=base_url,
            timeout_seconds=timeout_seconds,
        )
    else:
        raise LLMConfigurationError(
            f"Unsupported LLM provider '{prov}'. Supported: 'mock', 'gemini', 'generic_http'."
        )

