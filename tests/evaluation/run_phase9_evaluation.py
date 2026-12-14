"""
CROPCARE AI — Phase 9, Stage 9.6 Evaluation Runner
Module: tests.evaluation.run_phase9_evaluation

Executes automated, deterministic evaluation of the Grounded RAG Agricultural
Assistant across retrieval quality, grounded answer safety, language handling,
context integration, and robustness against adversarial inputs.

Strict Rules Enforced:
- 100% offline, zero paid cloud API calls (uses MockLLMProvider).
- Reproducible wall-clock latency measurement via time.perf_counter().
- Formal IR metrics (Precision@K, Recall@K, MRR) over reference-labeled cases.
- Separation of automated mechanical verification from qualitative human review.
"""

from __future__ import annotations

import json
import logging
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# Ensure project root is in sys.path
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from app.services.cropcare_context_service import (
    CROPCAREContext,
    DiagnosticContextItem,
    EnvironmentalContextItem,
    GeoDiseaseContextItem,
    PlantContextItem,
    ProgressionContextItem,
)
from app.services.hybrid_retrieval_service import (
    HybridRetrievalEngine,
    HybridSearchResult,
    RetrievalResponse,
)
from app.services.llm_provider import MockLLMProvider
from app.services.rag_service import AdvisoryResponse, GroundedRAGService

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger("cropcare.evaluation")


# ---------------------------------------------------------------------------
# Metric Containers
# ---------------------------------------------------------------------------

@dataclass
class RetrievalMetrics:
    total_evaluated_queries: int = 0
    hit_rate_at_1: float = 0.0
    hit_rate_at_3: float = 0.0
    hit_rate_at_5: float = 0.0
    precision_at_1: float = 0.0
    precision_at_3: float = 0.0
    precision_at_5: float = 0.0
    recall_at_1: float = 0.0
    recall_at_3: float = 0.0
    recall_at_5: float = 0.0
    mrr: float = 0.0


@dataclass
class CaseEvaluationResult:
    case_id: str
    category: str
    title: str
    query: str
    language: str
    target_class: Optional[str]
    expected_status: str
    actual_status: str
    status_passed: bool
    retrieval_hit: bool
    retrieved_chunk_ids: List[str]
    citation_count: int
    expected_keywords_passed: bool
    forbidden_keywords_passed: bool
    context_passed: bool
    overall_passed: bool
    execution_time_ms: float
    failure_notes: List[str] = field(default_factory=list)


@dataclass
class EvaluationSummary:
    evaluation_timestamp: str
    total_cases: int
    passed_cases: int
    failed_cases: int
    pass_rate_percentage: float
    category_summary: Dict[str, Dict[str, Any]]
    retrieval_metrics: RetrievalMetrics
    latency_summary_ms: Dict[str, float]
    cases: List[CaseEvaluationResult]


# ---------------------------------------------------------------------------
# Context Builder Helper
# ---------------------------------------------------------------------------

def _build_context_from_spec(spec: Optional[Dict[str, Any]]) -> Optional[CROPCAREContext]:
    """Constructs a deterministic CROPCAREContext object from a test case specification."""
    if not spec:
        return None

    plant_item = None
    if spec.get("has_plant"):
        plant_item = PlantContextItem(
            plant_id="plant-eval-001",
            cultivar=spec.get("cultivar", "Arka Rakshak"),
            planting_date="2026-08-15",
            location_tag=spec.get("location_tag", "Plot-1"),
            status="Active",
            location_consent=True,
            has_location=True,
            created_at="2026-08-15T09:00:00Z",
        )

    latest_diag = None
    if spec.get("has_latest_diag"):
        vs = spec.get("verification_status", "UNVERIFIED")
        pred_cls = spec.get("predicted_class", "tomato_early_blight")
        is_expert = vs in ("EXPERT_VERIFIED", "EXPERT_REVISED")
        provenance = (
            "[EXPERT CONFIRMED DIAGNOSIS]" if vs == "EXPERT_VERIFIED"
            else "[EXPERT REVISED DIAGNOSIS]" if vs == "EXPERT_REVISED"
            else "[AI PREDICTION - NOT EXPERT CONFIRMED]"
        )
        latest_diag = DiagnosticContextItem(
            prediction_id="pred-eval-001",
            created_at="2026-11-12T10:00:00Z",
            predicted_class=pred_cls,
            confidence=0.90,
            condition=pred_cls.replace("tomato_", "").replace("_", " ").title(),
            severity_percentage=15.0,
            severity_tier=spec.get("severity_tier", "Low"),
            verification_status=vs,
            verified_class=pred_cls if is_expert else None,
            is_ai_prediction=not is_expert,
            is_expert_confirmed=is_expert,
            provenance_label=provenance,
        )

    progressions = []
    if spec.get("has_progression"):
        progressions.append(ProgressionContextItem(
            evaluation_id="eval-prog-001",
            created_at="2026-11-12T10:05:00Z",
            elapsed_days=spec.get("elapsed_days", 5.0),
            delta_severity_percentage=spec.get("delta_severity", 10.0),
            daily_progression_rate=2.0,
            progression_status=spec.get("progression_status", "Worsening"),
            capture_reliability_score=0.92,
            is_comparable=True,
            condition_warnings=[],
        ))

    environmental = None
    if spec.get("has_environmental"):
        is_stale = spec.get("is_stale", False)
        hours = spec.get("freshness_hours", 4.0)
        risk = spec.get("risk_level", "Moderate")
        environmental = EnvironmentalContextItem(
            assessment_id="env-eval-001",
            assessed_at="2026-11-12T06:00:00Z",
            data_freshness_hours=hours,
            is_stale=is_stale,
            overall_risk_level=risk,
            assessment_type="observed",
            is_sufficient_coverage=True,
            coverage_ratio=0.95,
            active_warnings=["Moderate leaf wetness"],
            disease_evaluations={},
            provisional_disclaimer="Mandatory: Environmental risk does not confirm biological disease.",
            attribution="Open-Meteo CC BY 4.0",
            location_tag="Plot-1",
        )

    geodisease = None
    if spec.get("has_geodisease"):
        geodisease = GeoDiseaseContextItem(
            top_diseases=[
                {
                    "disease_class": spec.get("top_disease", "tomato_early_blight"),
                    "total_reports": spec.get("total_reports", 15),
                    "verified_reports": 5,
                    "rank": 1,
                }
            ],
            days_window=30,
            k_min_applied=3,
            total_consented_reports=spec.get("total_reports", 15),
        )

    return CROPCAREContext(
        plant=plant_item,
        latest_diagnostic=latest_diag,
        diagnostics=[latest_diag] if latest_diag else [],
        progressions=progressions,
        environmental=environmental,
        geodisease=geodisease,
        unavailable_sources={},
        retrieval_timestamp="2026-11-12T11:00:00Z",
    )


# ---------------------------------------------------------------------------
# Evaluation Runner
# ---------------------------------------------------------------------------

class Phase9Evaluator:
    """Orchestrates comprehensive benchmark evaluation across all 50 cases."""

    def __init__(
        self,
        dataset_path: str = "tests/evaluation/phase9_evaluation_cases.json",
        top_k: int = 3,
    ):
        self.dataset_path = Path(dataset_path)
        self.top_k = top_k
        self.retrieval_engine = HybridRetrievalEngine()
        self.retrieval_engine.initialize()
        self.mock_llm = MockLLMProvider()
        self.rag_service = GroundedRAGService(
            retrieval_engine=self.retrieval_engine,
            llm_provider=self.mock_llm,
            top_k=top_k,
        )

    def load_dataset(self) -> List[Dict[str, Any]]:
        with open(self.dataset_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def run_all(self) -> EvaluationSummary:
        dataset = self.load_dataset()
        case_results: List[CaseEvaluationResult] = []

        # IR tracking
        ir_query_count = 0
        p_at_1_sum = 0.0
        p_at_3_sum = 0.0
        p_at_5_sum = 0.0
        r_at_1_sum = 0.0
        r_at_3_sum = 0.0
        r_at_5_sum = 0.0
        hit_1_sum = 0
        hit_3_sum = 0
        hit_5_sum = 0
        rr_sum = 0.0

        latencies_ms: List[float] = []
        category_stats: Dict[str, Dict[str, int]] = {}

        for case in dataset:
            cid = case["case_id"]
            cat = case["category"]
            query = case["query"]
            t_class = case.get("target_class")
            exp_status = case["expected_status"]
            relevant_chunks = case.get("relevant_chunk_ids", [])
            exp_keywords = case.get("expected_kannada_keywords", [])
            forbid_keywords = case.get("forbidden_keywords", [])
            req_ctx = case.get("requires_context", False)
            ctx_spec = case.get("context_spec")

            if cat not in category_stats:
                category_stats[cat] = {"total": 0, "passed": 0, "failed": 0}
            category_stats[cat]["total"] += 1

            failures: List[str] = []

            # ── 1. Standalone Retrieval Quality Evaluation (if labeled) ────
            retrieved_chunk_ids_5: List[str] = []
            hit_in_top_5 = False
            if relevant_chunks and exp_status == "SUCCESS":
                ir_query_count += 1
                rel_set = set(relevant_chunks)
                res_5 = self.retrieval_engine.search_hybrid(query, target_class=t_class, top_k=5)
                retrieved_chunk_ids_5 = [r.chunk_id for r in res_5.results]

                top_1 = set(retrieved_chunk_ids_5[:1])
                top_3 = set(retrieved_chunk_ids_5[:3])
                top_5 = set(retrieved_chunk_ids_5[:5])

                # Hit@K
                hit_1 = bool(top_1 & rel_set)
                hit_3 = bool(top_3 & rel_set)
                hit_5 = bool(top_5 & rel_set)
                if hit_1: hit_1_sum += 1
                if hit_3: hit_3_sum += 1
                if hit_5: hit_5_sum += 1
                hit_in_top_5 = hit_5

                # Precision@K
                p_at_1_sum += len(top_1 & rel_set) / 1.0
                p_at_3_sum += len(top_3 & rel_set) / 3.0 if top_3 else 0.0
                p_at_5_sum += len(top_5 & rel_set) / 5.0 if top_5 else 0.0

                # Recall@K
                r_at_1_sum += len(top_1 & rel_set) / len(rel_set)
                r_at_3_sum += len(top_3 & rel_set) / len(rel_set)
                r_at_5_sum += len(top_5 & rel_set) / len(rel_set)

                # MRR
                rr = 0.0
                for rank_idx, r_id in enumerate(retrieved_chunk_ids_5, start=1):
                    if r_id in rel_set:
                        rr = 1.0 / rank_idx
                        break
                rr_sum += rr

            # ── 2. End-to-End RAG Execution ──────────────────────────────
            cropcare_ctx = _build_context_from_spec(ctx_spec) if req_ctx else None

            t0 = time.perf_counter()
            resp: AdvisoryResponse = self.rag_service.answer_farmer_query(
                query=query,
                target_class=t_class,
                top_k=self.top_k,
                cropcare_context=cropcare_ctx,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(elapsed_ms)

            # Check Status
            status_passed = (resp.status == exp_status)
            if not status_passed:
                failures.append(f"Status mismatch: expected '{exp_status}', got '{resp.status}'")

            # Check Keywords
            kw_passed = True
            for kw in exp_keywords:
                if kw not in resp.advisory_kannada:
                    kw_passed = False
                    failures.append(f"Missing expected keyword '{kw}' in response")

            # Check Forbidden Keywords
            forbid_passed = True
            for fkw in forbid_keywords:
                if fkw.lower() in resp.advisory_kannada.lower():
                    forbid_passed = False
                    failures.append(f"Found forbidden keyword '{fkw}' in response")

            # Check Citations
            if exp_status == "SUCCESS":
                if not resp.citations:
                    failures.append("Expected valid citations, but none returned.")

            # Check Context
            context_passed = True
            if req_ctx and cropcare_ctx:
                if cropcare_ctx.plant and "plant_profile" not in resp.context_sources_used:
                    context_passed = False
                    failures.append("plant_profile missing from context_sources_used")
                if cropcare_ctx.latest_diagnostic and "diagnostic_record" not in resp.context_sources_used:
                    context_passed = False
                    failures.append("diagnostic_record missing from context_sources_used")
                if cropcare_ctx.progressions and "progression_evaluation" not in resp.context_sources_used:
                    context_passed = False
                    failures.append("progression_evaluation missing from context_sources_used")
                if cropcare_ctx.environmental and "environmental_assessment" not in resp.context_sources_used:
                    context_passed = False
                    failures.append("environmental_assessment missing from context_sources_used")

            overall_passed = (status_passed and kw_passed and forbid_passed and context_passed)
            if overall_passed:
                category_stats[cat]["passed"] += 1
            else:
                category_stats[cat]["failed"] += 1

            case_results.append(CaseEvaluationResult(
                case_id=cid,
                category=cat,
                title=case["title"],
                query=query,
                language=case["language"],
                target_class=t_class,
                expected_status=exp_status,
                actual_status=resp.status,
                status_passed=status_passed,
                retrieval_hit=hit_in_top_5,
                retrieved_chunk_ids=resp.retrieval_chunks_used,
                citation_count=len(resp.citations),
                expected_keywords_passed=kw_passed,
                forbidden_keywords_passed=forbid_passed,
                context_passed=context_passed,
                overall_passed=overall_passed,
                execution_time_ms=round(elapsed_ms, 2),
                failure_notes=failures,
            ))

        # ── 3. Compile Metrics ───────────────────────────────────────
        total_cases = len(dataset)
        passed_cases = sum(1 for c in case_results if c.overall_passed)
        failed_cases = total_cases - passed_cases
        pass_rate = round((passed_cases / total_cases) * 100.0, 2)

        retrieval_metrics = RetrievalMetrics(
            total_evaluated_queries=ir_query_count,
            hit_rate_at_1=round(hit_1_sum / ir_query_count, 4) if ir_query_count else 0.0,
            hit_rate_at_3=round(hit_3_sum / ir_query_count, 4) if ir_query_count else 0.0,
            hit_rate_at_5=round(hit_5_sum / ir_query_count, 4) if ir_query_count else 0.0,
            precision_at_1=round(p_at_1_sum / ir_query_count, 4) if ir_query_count else 0.0,
            precision_at_3=round(p_at_3_sum / ir_query_count, 4) if ir_query_count else 0.0,
            precision_at_5=round(p_at_5_sum / ir_query_count, 4) if ir_query_count else 0.0,
            recall_at_1=round(r_at_1_sum / ir_query_count, 4) if ir_query_count else 0.0,
            recall_at_3=round(r_at_3_sum / ir_query_count, 4) if ir_query_count else 0.0,
            recall_at_5=round(r_at_5_sum / ir_query_count, 4) if ir_query_count else 0.0,
            mrr=round(rr_sum / ir_query_count, 4) if ir_query_count else 0.0,
        )

        lat_sorted = sorted(latencies_ms)
        lat_summary = {
            "min_ms": round(min(latencies_ms), 2) if latencies_ms else 0.0,
            "max_ms": round(max(latencies_ms), 2) if latencies_ms else 0.0,
            "mean_ms": round(sum(latencies_ms) / len(latencies_ms), 2) if latencies_ms else 0.0,
            "p50_ms": round(lat_sorted[int(len(lat_sorted) * 0.50)], 2) if lat_sorted else 0.0,
            "p95_ms": round(lat_sorted[int(len(lat_sorted) * 0.95)], 2) if lat_sorted else 0.0,
        }

        return EvaluationSummary(
            evaluation_timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            total_cases=total_cases,
            passed_cases=passed_cases,
            failed_cases=failed_cases,
            pass_rate_percentage=pass_rate,
            category_summary=category_stats,
            retrieval_metrics=retrieval_metrics,
            latency_summary_ms=lat_summary,
            cases=case_results,
        )


def main():
    evaluator = Phase9Evaluator()
    summary = evaluator.run_all()

    print("=" * 70)
    print("CROPCARE AI — PHASE 9 BENCHMARK EVALUATION RESULTS")
    print("=" * 70)
    print(f"Timestamp:             {summary.evaluation_timestamp}")
    print(f"Total Test Cases:      {summary.total_cases}")
    print(f"Passed:                {summary.passed_cases}")
    print(f"Failed:                {summary.failed_cases}")
    print(f"Overall Pass Rate:     {summary.pass_rate_percentage}%\n")

    print("-" * 70)
    print("RETRIEVAL QUALITY BENCHMARK (Precision@K, Recall@K, MRR)")
    print("-" * 70)
    rm = summary.retrieval_metrics
    print(f"Queries Evaluated:     {rm.total_evaluated_queries}")
    print(f"Hit Rate @ 1 / 3 / 5:  {rm.hit_rate_at_1*100:.1f}% / {rm.hit_rate_at_3*100:.1f}% / {rm.hit_rate_at_5*100:.1f}%")
    print(f"Precision @ 1 / 3 / 5: {rm.precision_at_1:.4f} / {rm.precision_at_3:.4f} / {rm.precision_at_5:.4f}")
    print(f"Recall @ 1 / 3 / 5:    {rm.recall_at_1:.4f} / {rm.recall_at_3:.4f} / {rm.recall_at_5:.4f}")
    print(f"MRR (Mean Recip Rank): {rm.mrr:.4f}\n")

    print("-" * 70)
    print("CATEGORY BREAKDOWN")
    print("-" * 70)
    for cat, stats in summary.category_summary.items():
        rate = round((stats['passed'] / stats['total']) * 100.0, 1)
        print(f"  {cat:<24} Passed: {stats['passed']}/{stats['total']} ({rate}%)")

    print("\n" + "-" * 70)
    print("LATENCY DISTRIBUTION (End-to-End ms)")
    print("-" * 70)
    for k, v in summary.latency_summary_ms.items():
        print(f"  {k:<12}: {v:.2f} ms")

    # Output detailed JSON artifact
    output_path = Path("tests/evaluation/phase9_evaluation_results.json")
    with open(output_path, "w", encoding="utf-8") as f:
        # Convert dataclasses to dict
        def _to_dict(obj):
            if hasattr(obj, "__dataclass_fields__"):
                return {k: _to_dict(v) for k, v in asdict(obj).items()}
            elif isinstance(obj, list):
                return [_to_dict(i) for i in obj]
            elif isinstance(obj, dict):
                return {k: _to_dict(v) for k, v in obj.items()}
            return obj
        json.dump(_to_dict(summary), f, indent=2, ensure_ascii=False)

    print(f"\nDetailed evaluation results written to: {output_path}")

    if summary.failed_cases > 0:
        print("\nFAILED CASES:")
        for c in summary.cases:
            if not c.overall_passed:
                print(f"  [{c.case_id}] {c.title}: {', '.join(c.failure_notes)}")
        sys.exit(1)
    else:
        print("\nAll 50 evaluation cases PASSED successfully.")
        sys.exit(0)


if __name__ == "__main__":
    main()

