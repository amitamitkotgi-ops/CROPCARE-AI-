"""
Unit and integration tests for CROPCARE AI Local Hybrid Retrieval Engine
Phase 9, Stage 9.3: Local Hybrid Retrieval Engine.
"""

from pathlib import Path
import pytest

from app.services.hybrid_retrieval_service import (
    BaseEmbeddingProvider,
    HybridRetrievalEngine,
    HybridSearchResult,
    KeywordSearchEngine,
    LocalDenseEmbeddingProvider,
    RetrievalResponse,
    SemanticSearchEngine,
)


@pytest.fixture(scope="module")
def retrieval_engine() -> HybridRetrievalEngine:
    engine = HybridRetrievalEngine(
        processed_dir="data/knowledge/processed",
        embedding_dim=128,
        keyword_weight=0.5,
        semantic_weight=0.5,
        rrf_k=60,
    )
    engine.initialize()
    return engine


class TestLocalHybridRetrieval:
    """Test suite verifying FTS5 keyword, dense semantic, and RRF hybrid retrieval."""

    def test_01_index_initialization_and_manifest(
        self, retrieval_engine: HybridRetrievalEngine
    ):
        """Verify that FTS5 database, vector index, and metadata manifest are initialized."""
        assert retrieval_engine.db_path.exists()
        assert retrieval_engine.index_path.exists()
        assert retrieval_engine.model_path.exists()
        assert retrieval_engine.metadata_path.exists()

        assert len(retrieval_engine._chunks) == 49
        assert retrieval_engine.embedding_provider.dimension == 128
        assert (
            retrieval_engine.embedding_provider.model_name
            == "cropcare-local-dense-lsa-v1"
        )

    def test_02_keyword_search_english_terms(
        self, retrieval_engine: HybridRetrievalEngine
    ):
        """Verify SQLite FTS5 BM25 search for English phytopathological queries."""
        results = retrieval_engine.keyword_engine.search(
            "Alternaria solani concentric rings bull's-eye", top_k=5
        )
        assert len(results) > 0
        top_result = results[0]
        assert top_result.target_class == "tomato_early_blight"
        assert "Alternaria" in top_result.text or "early blight" in top_result.topic.lower()
        assert top_result.score > 0.0
        assert top_result.rank == 1

    def test_03_keyword_search_kannada_unicode(
        self, retrieval_engine: HybridRetrievalEngine
    ):
        """Verify SQLite FTS5 search with native Kannada Unicode characters."""
        results = retrieval_engine.keyword_engine.search(
            "ಹನಿ ನೀರಾವರಿ ಸೂಕ್ಷ್ಮ ಹವಾಮಾನ", top_k=5
        )
        assert len(results) > 0
        assert any("ಹನಿ ನೀರಾವರಿ" in r.text for r in results)
        assert any(r.doc_id == "DOC-KB-006" for r in results)

    def test_04_semantic_search_dense_similarity(
        self, retrieval_engine: HybridRetrievalEngine
    ):
        """Verify dense semantic cosine similarity retrieval."""
        results = retrieval_engine.semantic_engine.search(
            "managing foliar damage with certified fungicides and waiting periods",
            top_k=5,
        )
        assert len(results) > 0
        for r in results:
            assert 0.0 <= r.score <= 1.0
            assert r.retrieval_method == "semantic"

    def test_05_hybrid_rrf_scoring_and_ranking(
        self, retrieval_engine: HybridRetrievalEngine
    ):
        """Verify Reciprocal Rank Fusion combines keyword and semantic rankings."""
        resp = retrieval_engine.search_hybrid(
            "Late blight Phytophthora cool wet weather", top_k=5
        )
        assert resp.total_results > 0
        assert resp.retrieval_method == "hybrid_rrf"
        assert resp.execution_time_ms >= 0.0

        for r in resp.results:
            assert 0.0 <= r.hybrid_score <= 1.0
            assert r.target_class in ["tomato_late_blight", "all_classes"]
            assert r.evidence_quality in ["HIGH", "MODERATE", "LOW"]

        # First result should be tomato_late_blight
        assert resp.results[0].target_class == "tomato_late_blight"

    def test_06_target_class_filtering(self, retrieval_engine: HybridRetrievalEngine):
        """Verify that passing target_class restricts results to that disease class or all_classes."""
        resp = retrieval_engine.search_hybrid(
            "symptoms and management", target_class="tomato_septoria_leaf_spot", top_k=5
        )
        assert resp.total_results > 0
        for r in resp.results:
            assert r.target_class in ["tomato_septoria_leaf_spot", "all_classes"]
            assert r.target_class != "tomato_early_blight"
            assert r.target_class != "tomato_late_blight"

    def test_07_all_five_disease_classes_queryable(
        self, retrieval_engine: HybridRetrievalEngine
    ):
        """Verify that specific queries for all five classes return matching results."""
        class_queries = [
            ("tomato_healthy", "DOC-KB-001", "healthy plant spacing nutrient management fertilizer NPK"),
            ("tomato_early_blight", "DOC-KB-002", "Alternaria solani target concentric rings early blight"),
            ("tomato_late_blight", "DOC-KB-003", "Phytophthora infestans water-soaked white downy mildew late blight"),
            ("tomato_septoria_leaf_spot", "DOC-KB-004", "Septoria lycopersici pycnidia grey center dark margin"),
            ("tomato_bacterial_spot", "DOC-KB-005", "Xanthomonas water-soaked yellow halo raised scabby fruit bacterial spot"),
        ]

        for expected_class, expected_doc_id, query_text in class_queries:
            # Test without target_class filter
            resp = retrieval_engine.search_hybrid(query_text, top_k=3)
            assert resp.total_results > 0
            doc_ids = [r.doc_id for r in resp.results]
            assert (
                expected_doc_id in doc_ids
            ), f"Expected {expected_doc_id} in top results for query '{query_text}', got {doc_ids}"

            # Test with targeted diagnostic filter
            filtered_resp = retrieval_engine.search_hybrid(
                query_text, target_class=expected_class, top_k=3
            )
            assert filtered_resp.total_results > 0
            assert filtered_resp.results[0].target_class in [expected_class, "all_classes"]
            assert expected_doc_id in [r.doc_id for r in filtered_resp.results]

    def test_08_mixed_kannada_english_query(
        self, retrieval_engine: HybridRetrievalEngine
    ):
        """Verify hybrid retrieval handles mixed Kannada and English queries seamlessly."""
        resp = retrieval_engine.search_hybrid(
            "Early blight ರೋಗಕ್ಕೆ Mancozeb ಸಿಂಪಡಣೆ ಪ್ರಮಾಣ", top_k=5
        )
        assert resp.total_results > 0
        top_hit = resp.results[0]
        assert top_hit.target_class in ["tomato_early_blight", "all_classes"]
        assert any(
            "Mancozeb" in r.text or "ಮ್ಯಾಂಕೋಜೆಬ್" in r.text for r in resp.results
        )

    def test_09_vernacular_colloquial_mapping(
        self, retrieval_engine: HybridRetrievalEngine
    ):
        """Verify that colloquial Kannada farmer terms retrieve corresponding scientific topics."""
        vernacular_cases = [
            ("ಕರ್ಪುರ ರೋಗ", "tomato_early_blight"),  # Karpura roga -> Early blight
            ("ಮಂಜು ರೋಗ", "tomato_late_blight"),   # Manju roga -> Late blight
            ("ಕಜ್ಜಿ ರೋಗ", "tomato_bacterial_spot"), # Kajji roga -> Bacterial spot
        ]

        for dialect_term, expected_class in vernacular_cases:
            resp = retrieval_engine.search_hybrid(dialect_term, top_k=3)
            assert resp.total_results > 0
            matching = [
                r
                for r in resp.results
                if r.target_class == expected_class or r.doc_id == "DOC-KB-010"
            ]
            assert (
                len(matching) > 0
            ), f"Failed to retrieve {expected_class} for dialect term '{dialect_term}'"

    def test_10_missing_results_and_empty_query(
        self, retrieval_engine: HybridRetrievalEngine
    ):
        """Verify that empty queries or complete nonsense queries return graceful empty results."""
        # Empty query
        resp_empty = retrieval_engine.search_hybrid("")
        assert resp_empty.total_results == 0
        assert len(resp_empty.results) == 0

        # Nonsense query with no matching keywords or in-vocabulary tokens
        resp_nonsense = retrieval_engine.search_hybrid("xyzqwe999randomnonexistentgibberish")
        assert resp_nonsense.total_results == 0

    def test_11_source_attribution_and_citations_preserved(
        self, retrieval_engine: HybridRetrievalEngine
    ):
        """Verify all retrieved chunks preserve full citations and licensing metadata."""
        resp = retrieval_engine.search_hybrid("bacterial spot management copper", top_k=5)
        assert resp.total_results > 0

        for r in resp.results:
            assert len(r.source_ids) > 0
            assert len(r.citations) > 0
            for cite in r.citations:
                assert "id" in cite
                assert "title" in cite
                assert "org" in cite
                assert "url" in cite
            assert r.licence_status in [
                "SYNTHETIC_SUMMARY_ONLY",
                "PUBLIC_DOMAIN_AND_SYNTHETIC",
            ]
            assert r.expert_review_status in [
                "VERIFIED",
                "REQUIRES_EXPERT_REVIEW",
            ]
            assert len(r.kannada_term_status) > 0

    def test_12_deduplication_integrity(self, retrieval_engine: HybridRetrievalEngine):
        """Verify that returned hybrid results contain zero duplicate chunk_ids."""
        resp = retrieval_engine.search_hybrid("tomato disease symptoms", top_k=10)
        cids = [r.chunk_id for r in resp.results]
        assert len(cids) == len(set(cids)), "Duplicate chunk IDs found in hybrid results"

    def test_13_evidence_quality_tiering(self, retrieval_engine: HybridRetrievalEngine):
        """Verify that high-scoring results receive HIGH evidence quality tiers."""
        resp = retrieval_engine.search_hybrid(
            "Alternaria solani concentric rings early blight", top_k=5
        )
        assert resp.total_results > 0
        top_result = resp.results[0]
        assert top_result.hybrid_score >= 0.65
        assert top_result.evidence_quality == "HIGH"
