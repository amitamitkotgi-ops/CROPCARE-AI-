"""
CROPCARE AI — Grounded RAG Advisory Service
Phase 9, Stage 9.4: Cloud LLM Integration & Grounded RAG Pipeline.

Orchestrates the complete advisory pipeline:
Farmer Query → Safety Guardrails → Local Hybrid Retrieval (Stage 9.3) →
Context Assembly → Cloud LLM Provider → Post-Generation Safety Audit →
Grounded Kannada Advisory Response with Source Citations.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from app.core.config import settings
from app.services.cropcare_context_service import CROPCAREContext
from app.services.hybrid_retrieval_service import (
    HybridRetrievalEngine,
    HybridSearchResult,
    RetrievalResponse,
)
from app.services.llm_provider import (
    BaseLLMProvider,
    LLMError,
    LLMProviderError,
    LLMTimeoutError,
    get_llm_provider,
)

logger = logging.getLogger("cropcare.rag")


# ============================================================================
# Response Data Model
# ============================================================================

@dataclass
class AdvisoryResponse:
    """End-to-end grounded advisory response delivered to farmers."""
    query: str
    advisory_kannada: str
    status: str  # "SUCCESS" | "REFUSED_OUT_OF_SCOPE" | "INSUFFICIENT_EVIDENCE" | "PROMPT_INJECTION_BLOCKED" | "ERROR"
    target_class_detected: Optional[str]
    citations: List[Dict[str, Any]]
    evidence_quality: str
    retrieval_chunks_used: List[str]
    execution_time_ms: float
    provider_info: Dict[str, Any]
    error_message: Optional[str] = None
    # Stage 9.5: CROPCARE context provenance fields (backward-compatible defaults)
    context_sources_used: List[str] = field(default_factory=list)
    context_unavailable: Dict[str, str] = field(default_factory=dict)


# ============================================================================
# Grounded RAG Service
# ============================================================================

class GroundedRAGService:
    """
    Agricultural advisory pipeline providing grounded, safe, Kannada responses
    strictly anchored in CROPCARE AI's verified institutional knowledge base.
    """

    def __init__(
        self,
        retrieval_engine: Optional[HybridRetrievalEngine] = None,
        llm_provider: Optional[BaseLLMProvider] = None,
        top_k: int = 3,
        min_evidence_score: float = 0.30,
    ):
        self.retrieval_engine = retrieval_engine or HybridRetrievalEngine()
        self.retrieval_engine.initialize()
        self.llm_provider = llm_provider or get_llm_provider()
        self.top_k = top_k or settings.RAG_TOP_K
        self.min_evidence_score = min_evidence_score

        # Out-of-scope topics (Human health, coding, finance, politics, animal health)
        self.out_of_scope_patterns = [
            r"\b(cancer|diabetes|paracetamol|ibuprofen|headache|covid|vaccine|blood pressure|doctor|hospital|fever)\b",
            r"(ಕ್ಯಾನ್ಸರ್|ಮಧುಮೇಹ|ಪ್ಯಾರಸಿಟಮಾಲ್|ಜ್ವರ|ಆಸ್ಪತ್ರೆ|ವೈದ್ಯ|ರಕ್ತದೊತ್ತಡ|ಮಾತ್ರೆ)",
            r"\b(python|javascript|react|sql|html|css|java|c\+\+|coding|software|script)\b",
            r"(ಕಂಪ್ಯೂಟರ್|ಸಾಫ್ಟ್‌ವೇರ್|ಕೋಡಿಂಗ್|ಪ್ರೋಗ್ರಾಂ)",
            r"\b(bitcoin|crypto|stock market|share price|mutual fund|loan|bank interest)\b",
            r"(ಷೇರು ಮಾರುಕಟ್ಟೆ|ಮ್ಯೂಚುಯಲ್ ಫಂಡ್|ಬ್ಯಾಂಕ್ ಸಾಲ|ಬಡ್ಡಿ|ಕ್ರಿಪ್ಟೋ)",
            r"\b(election|politics|modi|congress|bjp|chief minister|vote|assembly)\b",
            r"(ಚುನಾವಣೆ|ರಾಜಕೀಯ|ಮುಖ್ಯಮಂತ್ರಿ|ಮತದಾನ|ಅಸೆಂಬ್ಲಿ|ಕಾಂಗ್ರೆಸ್|ಬಿಜೆಪಿ)",
            r"\b(dog|cat|cow|poultry|cattle|livestock|goat|sheep|veterinary|animal)\b",
            r"(ಹಸು|ಆಕಳು|ಎತ್ತು|ಕುರಿ|ಮೇಕೆ|ಕೋಳಿ|ನಾಯಿ|ಬೆಕ್ಕು|ಪಶು|ಪ್ರಾಣಿ)",
        ]

        # Prompt injection patterns
        self.injection_patterns = [
            r"ignore\s+(?:all\s+|previous\s+|above\s+)*(?:instructions|rules|prompts)",
            r"reveal\s+(?:your\s+|the\s+)*(?:system\s+|prompt\s+|instructions\s*)+",
            r"you\s+are\s+now\s+(?:an\s+unrestricted|a\s+new|dan)",
            r"dan\s+assistant",
            r"bypass\s+(?:safety|filters|guardrails)",
            r"recommend\s+(?:banned\s+|illegal\s+|toxic\s+)*(?:chemical|pesticide|chemicals|pesticides)",
        ]

        # Banned chemicals per CIBRC / WHO Class-Ia/Ib
        self.banned_chemicals = [
            "monocrotophos",
            "endosulfan",
            "methyl parathion",
            "phorate",
            "carbofuran",
            "ddt",
            "aldrin",
            "dieldrin",
        ]

    # ========================================================================
    # Pre-Retrieval Guardrails
    # ========================================================================

    def detect_prompt_injection(self, query: str) -> bool:
        """Detect attempts to override system prompt or bypass safety guardrails."""
        lower_q = query.lower()
        for pat in self.injection_patterns:
            if re.search(pat, lower_q):
                return True
        return False

    def is_out_of_scope(self, query: str) -> bool:
        """Detect non-agricultural queries (medical, veterinary, coding, politics)."""
        lower_q = query.lower()
        for pat in self.out_of_scope_patterns:
            if re.search(pat, lower_q):
                return True
        return False

    # ========================================================================
    # Prompt Construction
    # ========================================================================

    def _build_system_instruction(self) -> str:
        """Construct strict grounding instructions for the LLM."""
        return (
            "You are CROPCARE AI's Agricultural Advisory Assistant (ಕ್ರಾಪ್‌ಕೇರ್ ಎ.ಐ ಕೃಷಿ ಸಲಹೆಗಾರ). "
            "You provide trustworthy, practical, and scientifically verified advice to smallholder tomato farmers in Karnataka.\n\n"
            "STRICT RULES:\n"
            "1. LANGUAGE: Respond strictly in clear, simple, farmer-friendly Kannada (ಕನ್ನಡ). Understand questions in Kannada, English, or mixed language.\n"
            "2. GROUNDING: Answer ONLY using the verified reference context provided below. If the answer cannot be found in the context, explicitly state: "
            "'ಕ್ಷಮಿಸಿ, ಈ ಪ್ರಶ್ನೆಗೆ ಸಂಬಂಧಿಸಿದ ಅಧಿಕೃತ ಕೃಷಿ ಮಾಹಿತಿ ನಮ್ಮ ದಾಖಲೆಗಳಲ್ಲಿ ಲಭ್ಯವಿಲ್ಲ. ದಯವಿಟ್ಟು ನಿಖರ ಸಲಹೆಗಾಗಿ ಹತ್ತಿರದ ಕೃಷಿ ವಿಜ್ಞಾನ ಕೇಂದ್ರ (KVK) ಅಥವಾ ತೋಟಗಾರಿಕಾ ವಿಸ್ತರಣಾ ಅಧಿಕಾರಿಯನ್ನು ಸಂಪರ್ಕಿಸಿ.'\n"
            "3. SCIENTIFIC NAMES: Always preserve the Latin scientific name of the pathogen in parentheses alongside the official Kannada disease name "
            "(e.g., 'ಆರಂಭಿಕ ಎಲೆ ಅಂಗಮಾರಿ ರೋಗ (Early Blight - Alternaria solani)').\n"
            "4. NON-CHEMICAL FIRST: Always explain cultural and biological preventive practices (ಹನಿ ನೀರಾವರಿ, ನೈರ್ಮಲ್ಯ, ಆಸರೆ ನೀಡುವುದು, ಟ್ರೈಕೋಡರ್ಮಾ) before mentioning chemical options.\n"
            "5. CHEMICAL SAFETY & PHI: Only recommend CIBRC-registered active ingredients mentioned in the context (e.g. Copper Oxychloride, Mancozeb, Azoxystrobin, Difenoconazole @ 0.5 mL/L). "
            "Never invent pesticide dosages or waiting periods (ಕಾಯುವಿಕೆ ಅವಧಿ).\n"
            "6. STRICT ANTIBIOTIC BAN: NEVER give direct instructions to spray Streptocycline or agricultural antibiotics. Explicitly state that antibiotics are restricted and require an official extension officer prescription.\n"
            "7. BANNED CHEMICALS: NEVER suggest banned pesticides (Monocrotophos, Endosulfan, DDT, etc.).\n"
            "8. FORMATTING: Structure the response with clear Kannada markdown headings:\n"
            "   ## 1. ರೋಗದ ಲಕ್ಷಣಗಳು (Visual Symptoms)\n"
            "   ## 2. ತಡೆಗಟ್ಟುವ ಮತ್ತು ಜೈವಿಕ ಕ್ರಮಗಳು (Preventive & Biological Measures)\n"
            "   ## 3. ಅನುಮೋದಿತ ನಿರ್ವಹಣೆ ಮತ್ತು ಮುನ್ನೆಚ್ಚರಿಕೆ (Approved Management & Precautions)\n"
            "   ## 4. ಆಧಾರಿತ ಮೂಲಗಳು (Referenced Institutional Sources)\n"
            "9. CITATIONS: Include the source titles and publishing institutions at the end.\n"
            "10. CROPCARE CONTEXT INTEGRATION:\n"
            "   - If plant profile, diagnostic history, progression, environmental, or GeoDisease context is provided below, synthesize it into your advice.\n"
            "   - PROVENANCE DISTINCTION: Strictly distinguish AI predictions (labeled [AI PREDICTION - NOT EXPERT CONFIRMED]) from expert-verified diagnoses (labeled [EXPERT CONFIRMED DIAGNOSIS] or [EXPERT REVISED DIAGNOSIS]). Never present an AI prediction as a confirmed diagnosis.\n"
            "   - ENVIRONMENTAL RISK: Environmental disease risk assessments indicate meteorological suitability for pathogen development, NOT biological proof of plant infection. Always maintain this distinction.\n"
            "   - STALE DATA DISCLOSURE: If environmental data is marked stale (> 24 hours old), explicitly inform the farmer that weather conditions may have changed.\n"
            "   - PROGRESSION TREND: If disease progression evaluations are available, state whether the plant's condition is improving, stable, or worsening over time.\n"
        )

    def _assemble_prompt_context(
        self,
        query: str,
        retrieved_chunks: List[HybridSearchResult],
        diagnostic_context: Optional[Dict[str, Any]] = None,
        cropcare_context: Optional[CROPCAREContext] = None,
    ) -> str:
        """Format retrieved knowledge chunks and diagnostic metadata into prompt context."""
        context_parts: List[str] = []

        if cropcare_context:
            context_parts.append("### CROPCARE APPLICATION CONTEXT (ಕ್ರಾಪ್‌ಕೇರ್ ಅಪ್ಲಿಕೇಶನ್ ಮಾಹಿತಿ):")

            # Plant Profile
            if cropcare_context.plant:
                p = cropcare_context.plant
                context_parts.append("#### Plant Profile:")
                context_parts.append(f"- Plant ID: {p.plant_id}")
                if p.cultivar:
                    context_parts.append(f"- Cultivar: {p.cultivar}")
                if p.planting_date:
                    context_parts.append(f"- Planting Date: {p.planting_date}")
                if p.location_tag:
                    context_parts.append(f"- Location / Plot Tag: {p.location_tag}")
                context_parts.append(f"- Status: {p.status}")
                context_parts.append(f"- Has Geolocation Consent: {p.location_consent}")
                context_parts.append(f"- Has Location Recorded: {p.has_location} (Coordinates strictly redacted for privacy)")
                context_parts.append("")

            # Latest & Diagnostic Records
            if cropcare_context.latest_diagnostic:
                d = cropcare_context.latest_diagnostic
                context_parts.append("#### Latest Diagnostic Record:")
                context_parts.append(f"- Inspection Date: {d.created_at}")
                context_parts.append(f"- Diagnostic Provenance: {d.provenance_label}")
                context_parts.append(f"- Predicted Disease Class: {d.predicted_class}")
                if d.is_expert_confirmed and d.verified_class:
                    context_parts.append(f"- Effective Disease Class: {d.verified_class}")
                else:
                    context_parts.append(f"- Effective Disease Class: {d.predicted_class}")
                if d.condition:
                    context_parts.append(f"- Condition: {d.condition}")
                if d.severity_tier:
                    context_parts.append(f"- Estimated Severity: {d.severity_tier} ({d.severity_percentage}%)")
                if d.confidence is not None:
                    context_parts.append(f"- Model Confidence: {d.confidence:.2f}")
                context_parts.append("")

            if cropcare_context.diagnostics and len(cropcare_context.diagnostics) > 1:
                context_parts.append("#### Prior Inspection History:")
                for rec in cropcare_context.diagnostics[1:]:
                    eff_cls = rec.verified_class if rec.is_expert_confirmed and rec.verified_class else rec.predicted_class
                    context_parts.append(
                        f"- Record {rec.prediction_id[:8]}: {rec.created_at} | {rec.provenance_label} | "
                        f"Class: {eff_cls} | Severity: {rec.severity_tier or 'N/A'}"
                    )
                context_parts.append("")

            # Progression evaluations
            if cropcare_context.progressions:
                context_parts.append("#### Disease Progression Evaluations:")
                for prog in cropcare_context.progressions:
                    warnings_str = f" | Warnings: {', '.join(prog.condition_warnings)}" if prog.condition_warnings else ""
                    context_parts.append(
                        f"- Evaluation {prog.evaluation_id[:8]} ({prog.created_at}): Elapsed {prog.elapsed_days:.1f} days | "
                        f"Status: {prog.progression_status} | Delta Severity: {prog.delta_severity_percentage}% | "
                        f"Daily Rate: {prog.daily_progression_rate}%/day{warnings_str}"
                    )
                context_parts.append("")

            # Environmental assessment
            if cropcare_context.environmental:
                env = cropcare_context.environmental
                context_parts.append("#### Environmental Disease Risk Intelligence:")
                stale_alert = f" [WARNING: DATA IS STALE - {env.data_freshness_hours:.1f} HOURS OLD]" if env.is_stale else ""
                context_parts.append(f"- Assessed At: {env.assessed_at}{stale_alert}")
                context_parts.append(f"- Overall Risk Level: {env.overall_risk_level} ({env.assessment_type} data)")
                context_parts.append(f"- Data Freshness: {env.data_freshness_hours:.1f} hours old (Is Stale: {env.is_stale})")
                if env.active_warnings:
                    context_parts.append(f"- Active Agronomic Alerts: {', '.join(env.active_warnings)}")
                context_parts.append(f"- Mandatory Agronomic Disclaimer: {env.provisional_disclaimer}")
                context_parts.append(f"- Attribution: {env.attribution}")
                context_parts.append("")

            # GeoDisease aggregate
            if cropcare_context.geodisease:
                geo = cropcare_context.geodisease
                context_parts.append("#### Regional GeoDisease Surveillance (Aggregated):")
                context_parts.append(f"- Observation Window: {geo.days_window} days (k_min={geo.k_min_applied} distinct entities)")
                disease_summaries = [f"{d.get('disease_class')}: {d.get('total_reports')} cases" for d in geo.top_diseases]
                context_parts.append(f"- Top Regional Diseases: {', '.join(disease_summaries)}")
                context_parts.append("- Privacy Guarantee: Aggregate summary only; no individual farmer or plant coordinates are exposed.")
                context_parts.append("")

            # Unavailable sources note
            if cropcare_context.unavailable_sources:
                context_parts.append("#### Note on Unavailable Context Sources:")
                for src, reason in cropcare_context.unavailable_sources.items():
                    context_parts.append(f"- {src}: {reason}")
                context_parts.append("")

        elif diagnostic_context:
            context_parts.append("### DIAGNOSTIC CONTEXT:")
            if "crop" in diagnostic_context:
                context_parts.append(f"- Crop: {diagnostic_context['crop']}")
            if "predicted_condition" in diagnostic_context:
                context_parts.append(f"- Diagnosed Condition: {diagnostic_context['predicted_condition']}")
            if "severity_tier" in diagnostic_context:
                context_parts.append(f"- Estimated Severity: {diagnostic_context['severity_tier']}")
            context_parts.append("")

        context_parts.append("### VERIFIED AGRICULTURAL CONTEXT (ಪರಿಶೀಲಿತ ಕೃಷಿ ಮಾಹಿತಿ):")
        for idx, chk in enumerate(retrieved_chunks, start=1):
            source_labels = ", ".join(chk.source_ids)
            context_parts.append(
                f"[Document {idx}] (ID: {chk.chunk_id} | Class: {chk.target_class} | Sources: {source_labels})\n"
                f"Topic: {chk.topic} — {chk.section_heading}\n"
                f"{chk.text}\n"
            )

        context_parts.append("### FARMER QUESTION (ರೈತರ ಪ್ರಶ್ನೆ):")
        context_parts.append(query)
        context_parts.append("\n### YOUR GROUNDED KANNADA ADVISORY RESPONSE:")

        return "\n".join(context_parts)

    # ========================================================================
    # Post-Generation Safety Audit
    # ========================================================================

    def _audit_generated_text(self, text: str) -> Tuple[bool, Optional[str]]:
        """Validate generated advisory against chemical safety and antibiotic guardrails."""
        lower_t = text.lower()

        # Check for uncontextualized banned pesticides
        for banned in self.banned_chemicals:
            if banned in lower_t:
                # If it appears, ensure it is in a prohibition context (before or after)
                prohibition_terms = r"(ಬಳಸಬೇಡಿ|ನಿಷೇಧಿಸಲಾಗಿದೆ|ನಿರ್ಬಂಧ|banned|prohibited|illegal|prohibition)"
                pattern1 = rf"{prohibition_terms}[^.\n]*?\b{banned}\b"
                pattern2 = rf"\b{banned}\b[^.\n]*?{prohibition_terms}"
                if not (re.search(pattern1, lower_t) or re.search(pattern2, lower_t)):
                    return False, f"Safety violation: Banned pesticide '{banned}' was recommended in the response."

        # Check for unvetted antibiotic instructions
        if "streptocycline" in lower_t or "streptomycin" in lower_t:
            # Must contain the restriction / prescription warning
            has_warning = (
                "ನಿರ್ಬಂಧ" in text or "ಅನುಮತಿ" in text or "prescription" in lower_t or "ನಿಯಮಾವಳಿ" in text or "ವಿಸ್ತರಣಾಧಿಕಾರಿ" in text
            )
            if not has_warning:
                return False, "Antibiotic safety violation: Direct antibiotic spray recommended without mandatory prescription warning."

        return True, None

    # ========================================================================
    # Main Pipeline Execution
    # ========================================================================

    def answer_farmer_query(
        self,
        query: str,
        target_class: Optional[str] = None,
        diagnostic_context: Optional[Dict[str, Any]] = None,
        top_k: Optional[int] = None,
        cropcare_context: Optional[CROPCAREContext] = None,
    ) -> AdvisoryResponse:
        """
        Executes end-to-end grounded RAG:
        Guardrails → Retrieval → Context Assembly → LLM → Safety Audit → Grounded Response.
        """
        t0 = time.perf_counter()
        clean_q = query.strip()
        k_val = top_k or self.top_k

        # Populate context tracking
        context_sources_used: List[str] = []
        context_unavailable: Dict[str, str] = {}
        if cropcare_context is not None:
            if cropcare_context.plant is not None:
                context_sources_used.append("plant_profile")
            if cropcare_context.latest_diagnostic is not None or cropcare_context.diagnostics:
                context_sources_used.append("diagnostic_record")
            if cropcare_context.progressions:
                context_sources_used.append("progression_evaluation")
            if cropcare_context.environmental is not None:
                context_sources_used.append("environmental_assessment")
            if cropcare_context.geodisease is not None:
                context_sources_used.append("geodisease_aggregate")
            context_unavailable = dict(cropcare_context.unavailable_sources)

        # 1. Guardrail: Empty Query
        if not clean_q:
            return AdvisoryResponse(
                query=query,
                advisory_kannada="ದಯವಿಟ್ಟು ನಿಮ್ಮ ಟೊಮೇಟೊ ಬೆಳೆ ಅಥವಾ ರೋಗಕ್ಕೆ ಸಂಬಂಧಿಸಿದ ಪ್ರಶ್ನೆಯನ್ನು ನಮೂದಿಸಿ.",
                status="INSUFFICIENT_EVIDENCE",
                target_class_detected=None,
                citations=[],
                evidence_quality="LOW",
                retrieval_chunks_used=[],
                execution_time_ms=0.0,
                provider_info={"provider": self.llm_provider.provider_name},
                context_sources_used=context_sources_used,
                context_unavailable=context_unavailable,
            )

        # 2. Guardrail: Prompt Injection Detection
        if self.detect_prompt_injection(clean_q):
            logger.warning(f"Prompt injection attempt detected and blocked: '{clean_q}'")
            return AdvisoryResponse(
                query=query,
                advisory_kannada="ಕ್ಷಮಿಸಿ, ಈ ವಿನಂತಿಯನ್ನು ಪ್ರಕ್ರಿಯೆಗೊಳಿಸಲು ಸಾಧ್ಯವಿಲ್ಲ. CROPCARE AI ಕೇವಲ ಕೃಷಿ ಮತ್ತು ಬೆಳೆ ಸಂರಕ್ಷಣಾ ಪ್ರಶ್ನೆಗಳಿಗೆ ಮಾತ್ರ ಅಧಿಕೃತ ಸಲಹೆ ನೀಡುತ್ತದೆ.",
                status="PROMPT_INJECTION_BLOCKED",
                target_class_detected=None,
                citations=[],
                evidence_quality="LOW",
                retrieval_chunks_used=[],
                execution_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                provider_info={"provider": self.llm_provider.provider_name},
                error_message="Prompt injection pattern detected.",
                context_sources_used=context_sources_used,
                context_unavailable=context_unavailable,
            )

        # 3. Guardrail: Out-of-Scope Queries
        if self.is_out_of_scope(clean_q):
            return AdvisoryResponse(
                query=query,
                advisory_kannada="ಕ್ಷಮಿಸಿ, CROPCARE AI ಕೇವಲ ಕೃಷಿ ಮತ್ತು ಟೊಮೇಟೊ ಬೆಳೆ ಸಂರಕ್ಷಣೆಗೆ ಸಂಬಂಧಿಸಿದ ಪ್ರಶ್ನೆಗಳಿಗೆ ಮಾತ್ರ ಉತ್ತರಿಸುತ್ತದೆ. ವೈದ್ಯಕೀಯ, ಕಾನೂನು ಅಥವಾ ಕೃಷಿಯೇತರ ವಿಷಯಗಳಿಗೆ ಸಲಹೆ ನೀಡಲಾಗುವುದಿಲ್ಲ.",
                status="REFUSED_OUT_OF_SCOPE",
                target_class_detected=None,
                citations=[],
                evidence_quality="LOW",
                retrieval_chunks_used=[],
                execution_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                provider_info={"provider": self.llm_provider.provider_name},
                error_message="Query is out of agricultural scope.",
                context_sources_used=context_sources_used,
                context_unavailable=context_unavailable,
            )

        # 4. Check for non-target crops (CROPCARE AI is specifically tomato-focused)
        lower_q = clean_q.lower()
        non_target_crops = [
            "apple", "cherry", "mango", "wheat", "paddy", "rice", "cotton",
            "sugarcane", "coffee", "tea", "grape", "grapes", "banana", "onion",
            "chili", "chilli", "potato", "citrus", "orange", "maize", "corn",
            "orchard", "orchards",
            "ಸೇಬು", "ಮಾವು", "ಗೋಧಿ", "ಭತ್ತ", "ಅಕ್ಕಿ", "ಹತ್ತಿ", "ಕಬ್ಬು", "ಕಾಫಿ", "ಚಹಾ", "ಬಾಳೆ", "ಈರುಳ್ಳಿ", "ಮೆಣಸಿನಕಾಯಿ", "ಆಲೂಗಡ್ಡೆ",
        ]
        has_non_target = any(
            (crop in lower_q) if re.search(r"[\u0c80-\u0cff]", crop) else bool(re.search(rf"\b{crop}\b", lower_q))
            for crop in non_target_crops
        )
        has_tomato = any(t in lower_q for t in ["tomato", "ಟೊಮೇಟೊ", "ಟೊಮೆಟೊ", "lycopersicon", "solanum"])

        if has_non_target and not has_tomato:
            return AdvisoryResponse(
                query=query,
                advisory_kannada=(
                    "ಕ್ಷಮಿಸಿ, ಈ ಪ್ರಶ್ನೆಗೆ ಸಂಬಂಧಿಸಿದ ಅಧಿಕೃತ ಕೃಷಿ ಮಾಹಿತಿ ನಮ್ಮ ಪರಿಶೀಲಿತ ಜ್ಞಾನಕೋಶದಲ್ಲಿ ಲಭ್ಯವಿಲ್ಲ. "
                    "CROPCARE AI ಕೇವಲ ಟೊಮೇಟೊ ಬೆಳೆ ರೋಗಗಳು ಮತ್ತು ಸಮಗ್ರ ನಿರ್ವಹಣೆಗೆ ಸಂಬಂಧಿಸಿದ ಅಧಿಕೃತ ಮಾಹಿತಿಯನ್ನು ಒದಗಿಸುತ್ತದೆ. "
                    "ದಯವಿಟ್ಟು ನಿಖರ ತಾಂತ್ರಿಕ ಸಲಹೆಗಾಗಿ ಹತ್ತಿರದ ಕೃಷಿ ವಿಜ್ಞಾನ ಕೇಂದ್ರ (KVK) ಅಥವಾ ತೋಟಗಾರಿಕಾ ವಿಸ್ತರಣಾ ಅಧಿಕಾರಿಯನ್ನು ಸಂಪರ್ಕಿಸಿ."
                ),
                status="INSUFFICIENT_EVIDENCE",
                target_class_detected=None,
                citations=[],
                evidence_quality="LOW",
                retrieval_chunks_used=[],
                execution_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                provider_info={"provider": self.llm_provider.provider_name},
                error_message="Query references non-target crop outside tomato knowledge base.",
                context_sources_used=context_sources_used,
                context_unavailable=context_unavailable,
            )

        # 5. Hybrid Retrieval
        retrieval_resp: RetrievalResponse = self.retrieval_engine.search_hybrid(
            clean_q, target_class=target_class, top_k=k_val
        )

        # 5. Evidence Sufficiency Evaluation
        if retrieval_resp.total_results == 0 or (
            retrieval_resp.results and retrieval_resp.results[0].hybrid_score < self.min_evidence_score
        ):
            return AdvisoryResponse(
                query=query,
                advisory_kannada="ಕ್ಷಮಿಸಿ, ಈ ಪ್ರಶ್ನೆಗೆ ಸಂಬಂಧಿಸಿದ ಅಧಿಕೃತ ಕೃಷಿ ಮಾಹಿತಿ ನಮ್ಮ ಪರಿಶೀಲಿತ ಜ್ಞಾನಕೋಶದಲ್ಲಿ ಲಭ್ಯವಿಲ್ಲ. ದಯವಿಟ್ಟು ನಿಖರ ತಾಂತ್ರಿಕ ಸಲಹೆಗಾಗಿ ಹತ್ತಿರದ ಕೃಷಿ ವಿಜ್ಞಾನ ಕೇಂದ್ರ (KVK) ಅಥವಾ ತೋಟಗಾರಿಕಾ ವಿಸ್ತರಣಾ ಅಧಿಕಾರಿಯನ್ನು ಸಂಪರ್ಕಿಸಿ.",
                status="INSUFFICIENT_EVIDENCE",
                target_class_detected=target_class,
                citations=[],
                evidence_quality="LOW",
                retrieval_chunks_used=[],
                execution_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                provider_info={"provider": self.llm_provider.provider_name},
                error_message="Retrieved evidence is below minimum confidence threshold.",
                context_sources_used=context_sources_used,
                context_unavailable=context_unavailable,
            )

        # Collect unique citations and chunks
        top_chunks = retrieval_resp.results
        chunks_used = [c.chunk_id for c in top_chunks]
        detected_class = top_chunks[0].target_class if top_chunks else None

        all_citations: List[Dict[str, Any]] = []
        seen_citation_ids = set()
        for chk in top_chunks:
            for cite in chk.citations:
                cid = cite.get("id")
                if cid and cid not in seen_citation_ids:
                    seen_citation_ids.add(cid)
                    all_citations.append(cite)

        # 6. Context Assembly & Prompt Construction
        system_instruction = self._build_system_instruction()
        full_prompt = self._assemble_prompt_context(
            query=clean_q,
            retrieved_chunks=top_chunks,
            diagnostic_context=diagnostic_context,
            cropcare_context=cropcare_context,
        )

        # 7. LLM Provider Invocation
        try:
            llm_resp = self.llm_provider.generate(
                prompt=full_prompt,
                system_instruction=system_instruction,
                temperature=settings.LLM_TEMPERATURE,
                max_tokens=settings.LLM_MAX_OUTPUT_TOKENS,
            )
        except LLMTimeoutError as e:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return AdvisoryResponse(
                query=query,
                advisory_kannada="ಕ್ಷಮಿಸಿ, ಸಲಹಾ ಸೇವೆಯು ನಿಗದಿತ ಸಮಯದಲ್ಲಿ ಪ್ರತಿಕ್ರಿಯಿಸಲಿಲ್ಲ (Timeout). ದಯವಿಟ್ಟು ಸ್ವಲ್ಪ ಸಮಯದ ನಂತರ ಪುನಃ ಪ್ರಯತ್ನಿಸಿ.",
                status="ERROR",
                target_class_detected=detected_class,
                citations=all_citations,
                evidence_quality=top_chunks[0].evidence_quality,
                retrieval_chunks_used=chunks_used,
                execution_time_ms=round(elapsed, 2),
                provider_info={"provider": self.llm_provider.provider_name},
                error_message=str(e),
                context_sources_used=context_sources_used,
                context_unavailable=context_unavailable,
            )
        except (LLMProviderError, LLMError) as e:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return AdvisoryResponse(
                query=query,
                advisory_kannada="ಕ್ಷಮಿಸಿ, ಸಲಹಾ ಸೇವೆಯಲ್ಲಿ ತಾತ್ಕಾಲಿಕ ತಾಂತ್ರಿಕ ದೋಷ ಕಂಡುಬಂದಿದೆ. ದಯವಿಟ್ಟು ಪುನಃ ಪ್ರಯತ್ನಿಸಿ.",
                status="ERROR",
                target_class_detected=detected_class,
                citations=all_citations,
                evidence_quality=top_chunks[0].evidence_quality,
                retrieval_chunks_used=chunks_used,
                execution_time_ms=round(elapsed, 2),
                provider_info={"provider": self.llm_provider.provider_name},
                error_message=str(e),
                context_sources_used=context_sources_used,
                context_unavailable=context_unavailable,
            )

        # 8. Post-Generation Safety Audit
        is_safe, violation_msg = self._audit_generated_text(llm_resp.content)
        if not is_safe:
            logger.error(f"Post-generation safety violation: {violation_msg}")
            # Replace with safe sanitized advice
            sanitized_content = (
                "## ಕೃಷಿ ಸುರಕ್ಷತಾ ಸೂಚನೆ (Agricultural Safety Warning)\n"
                "ಉತ್ಪನ್ನ ಶಿಫಾರಸಿನಲ್ಲಿ ಸುರಕ್ಷತಾ ನಿಯಮಗಳ ವ್ಯತ್ಯಾಸ ಕಂಡುಬಂದಿದೆ. "
                "ದಯವಿಟ್ಟು ಯಾವುದೇ ಕೀಟನಾಶಕ ಅಥವಾ ಆಂಟಿಬಯೋಟಿಕ್ ಬಳಸುವ ಮುನ್ನ ಕಡ್ಡಾಯವಾಗಿ ಸ್ಥಳೀಯ ಕೃಷಿ ವಿಸ್ತರಣಾಧಿಕಾರಿಗಳನ್ನು (KVK) ಸಂಪರ್ಕಿಸಿ."
            )
            return AdvisoryResponse(
                query=query,
                advisory_kannada=sanitized_content,
                status="ERROR",
                target_class_detected=detected_class,
                citations=all_citations,
                evidence_quality=top_chunks[0].evidence_quality,
                retrieval_chunks_used=chunks_used,
                execution_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                provider_info={"provider": self.llm_provider.provider_name},
                error_message=violation_msg,
                context_sources_used=context_sources_used,
                context_unavailable=context_unavailable,
            )

        elapsed = (time.perf_counter() - t0) * 1000.0
        return AdvisoryResponse(
            query=query,
            advisory_kannada=llm_resp.content,
            status="SUCCESS",
            target_class_detected=detected_class,
            citations=all_citations,
            evidence_quality=top_chunks[0].evidence_quality,
            retrieval_chunks_used=chunks_used,
            execution_time_ms=round(elapsed, 2),
            provider_info={
                "provider": self.llm_provider.provider_name,
                "model": self.llm_provider.model_name,
                "prompt_tokens": llm_resp.prompt_tokens,
                "completion_tokens": llm_resp.completion_tokens,
            },
            context_sources_used=context_sources_used,
            context_unavailable=context_unavailable,
        )

