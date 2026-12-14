"""
CROPCARE AI — Agricultural Assistant REST Endpoint
Exposes the Grounded RAG pipeline over HTTP so Streamlit (including remote hosting
on Streamlit Community Cloud) never needs direct database, model, or API-key access.
"""

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.database.session import get_db
from app.services.cropcare_context_service import CROPCAREContextService
from app.services.llm_provider import get_llm_provider
from app.services.rag_service import GroundedRAGService

logger = logging.getLogger("cropcare.api.assistant")

assistant_router = APIRouter(prefix="/api/assistant", tags=["Agricultural Assistant"])


class AssistantQueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="Farmer question in English or Kannada")
    plant_id: Optional[str] = Field(None, max_length=64, description="Optional registered plant ID for context")
    target_class: Optional[str] = Field(None, max_length=64, description="Optional disease class filter")


class AssistantQueryResponse(BaseModel):
    query: str
    advisory_kannada: str
    status: str
    target_class_detected: Optional[str] = None
    citations: List[Dict[str, Any]] = Field(default_factory=list)
    evidence_quality: str = "LOW"
    execution_time_ms: float = 0.0
    provider_info: Dict[str, Any] = Field(default_factory=dict)
    error_message: Optional[str] = None


@assistant_router.post(
    "/query",
    response_model=AssistantQueryResponse,
    status_code=status.HTTP_200_OK,
    summary="Query Grounded Agricultural RAG Assistant",
    description=(
        "Runs local hybrid retrieval (TF-IDF/BM25 + LSA), context assembly, safety guardrails, "
        "and the configured LLM provider (mock, openai, gemini, or generic_http). "
        "Never exposes API keys or internal stack traces."
    ),
)
def query_assistant(
    payload: AssistantQueryRequest,
    db: Session = Depends(get_db),
) -> AssistantQueryResponse:
    cropcare_ctx = None
    if payload.plant_id:
        try:
            ctx_svc = CROPCAREContextService(db=db)
            cropcare_ctx = ctx_svc.get_context_for_plant(plant_id=payload.plant_id)
        except Exception as ctx_err:
            logger.warning("Failed to load cropcare context for plant %s: %s", payload.plant_id, type(ctx_err).__name__)

    try:
        rag_srv = GroundedRAGService(llm_provider=get_llm_provider())
        res = rag_srv.answer_farmer_query(
            query=payload.query,
            target_class=payload.target_class,
            cropcare_context=cropcare_ctx,
        )
        return AssistantQueryResponse(
            query=res.query,
            advisory_kannada=res.advisory_kannada,
            status=res.status,
            target_class_detected=res.target_class_detected,
            citations=res.citations or [],
            evidence_quality=res.evidence_quality,
            execution_time_ms=res.execution_time_ms,
            provider_info=res.provider_info or {},
            error_message=None if res.status != "ERROR" else "Assistant provider temporarily unavailable.",
        )
    except Exception as exc:
        logger.exception("Assistant endpoint error: %s", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Agricultural assistant service is temporarily unavailable.",
        ) from exc
